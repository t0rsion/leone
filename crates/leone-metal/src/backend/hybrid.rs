use super::draft::check_extent;
use super::*;
use leone::backend::{
    HeadDirection, HeadLayout, HeadNormRopeShape, HeadOrder, MropePosition, QueryGateShape,
    RecurrentGateInputs,
};
use leone::{CausalConvShape, GatedDeltaShape, GatedDeltaStep};

pub(super) fn check_buffers(
    backend: &MetalBackend,
    buffers: &[(&MetalBuffer, usize, &'static str)],
) -> Result<(), BackendError> {
    for (buffer, elements, name) in buffers {
        backend.check_typed_buffer(buffer, BufferStorage::F32, name)?;
        MetalBackend::check_elements(buffer, *elements, name)?;
        as_u32(name, *elements)?;
    }
    Ok(())
}

pub(super) fn bindings<'a>(buffers: &[(usize, &'a MetalBuffer)]) -> [Option<&'a MetalBuffer>; 12] {
    let mut result = [None; 12];
    for (index, buffer) in buffers {
        result[*index] = Some(*buffer);
    }
    result
}

pub(super) fn prepare_status(backend: &mut MetalBackend) -> Result<(), BackendError> {
    if backend.hybrid_status.is_none() {
        let buffer =
            backend.allocate_classified(BufferLayout::u32(1)?, MemoryClass::BackendScratch)?;
        buffer
            .handle
            .write(&0_u32.to_le_bytes())
            .map_err(|error| BackendError::operation("initialize Metal hybrid status", error))?;
        backend.hybrid_status = Some(buffer);
    }
    Ok(())
}

fn transition_previous<'a>(
    backend: &MetalBackend,
    previous: Option<&'a MetalBuffer>,
    elements: usize,
    operation: &'static str,
) -> Result<Option<&'a MetalBuffer>, BackendError> {
    if let Some(buffer) = previous {
        check_buffers(backend, &[(buffer, elements, operation)])?;
        if backend.hybrid_status.is_none() {
            return Err(BackendError::operation(
                operation,
                "numerical status is not prepared",
            ));
        }
    }
    Ok(previous)
}

pub(super) fn dispatch(
    backend: &mut MetalBackend,
    mut args: DispatchArgs,
    buffers: [Option<&MetalBuffer>; 12],
    validation_elements: Option<usize>,
) -> Result<(), BackendError> {
    backend.check_dispatch_owners(&buffers)?;
    prepare_status(backend)?;
    let buffers = std::array::from_fn(|index| {
        if index == 8 {
            backend.hybrid_status.as_ref()
        } else {
            buffers[index]
        }
    });
    args.format = 1;
    let Some(elements) = validation_elements else {
        return backend.dispatch(args, buffers);
    };
    let mut validation = args;
    validation.format = 0;
    validation.threads = as_u32("hybrid validation threads", elements)?;
    backend.dispatch_sequence(&[(validation, buffers), (args, buffers)])
}

pub(super) fn finish_status(backend: &MetalBackend) -> Result<(), BackendError> {
    let Some(buffer) = &backend.hybrid_status else {
        return Ok(());
    };
    let mut status = [0_u32];
    buffer
        .handle
        .read_u32(&mut status)
        .map_err(|error| BackendError::operation("read Metal hybrid status", error))?;
    if status[0] == 0 {
        return Ok(());
    }
    buffer
        .handle
        .write(&0_u32.to_le_bytes())
        .map_err(|error| BackendError::operation("clear Metal hybrid status", error))?;
    Err(numerical_error(status[0]))
}

fn numerical_error(status: u32) -> BackendError {
    let cases = [
        (
            1,
            "gated delta update",
            "log decay entries must be nonpositive",
        ),
        (2, "gated delta update", "beta entries must lie in [0, 1]"),
        (
            4,
            "hybrid activation validation",
            "arithmetic inputs must be finite",
        ),
        (
            8,
            "form recurrent gates",
            "negative exponential entries must be nonpositive",
        ),
        (
            16,
            "form recurrent gates",
            "computed log decay contains NaN",
        ),
        (32, "hybrid head norm rotary", "rotary phase must be finite"),
        (
            64,
            "hybrid activation validation",
            "arithmetic output must be finite",
        ),
        (
            128,
            "draft activation validation",
            "arithmetic inputs must be finite",
        ),
        (
            256,
            "draft activation validation",
            "arithmetic output must be finite",
        ),
        (512, "apply draft rotary", "rotary phase must be finite"),
        (
            1024,
            "prepare draft rotary",
            "frequencies must be finite and positive",
        ),
        (
            2048,
            "draft block attention",
            "attention scores must be finite",
        ),
    ];
    let (_, operation, reason) = cases
        .into_iter()
        .find(|(mask, _, _)| status & mask != 0)
        .unwrap_or((
            0,
            "hybrid activation validation",
            "unknown device error status",
        ));
    BackendError::operation(operation, reason)
}

pub(super) fn split_query_gate(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    query: &mut MetalBuffer,
    gate: &mut MetalBuffer,
    shape: QueryGateShape,
) -> Result<(), BackendError> {
    check_extent(
        backend,
        input,
        shape.packed_elements(),
        "split query gate input",
    )?;
    check_extent(backend, query, shape.elements(), "split query gate query")?;
    check_extent(backend, gate, shape.elements(), "split query gate gate")?;
    let mut args = MetalBackend::args(OP_SPLIT_QUERY_GATE, shape.elements())?;
    args.columns = as_u32("query gate head width", shape.head_dim())?;
    dispatch(
        backend,
        args,
        bindings(&[(1, input), (2, query), (4, gate)]),
        None,
    )
}

pub(super) fn sigmoid_gate(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    gate: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: VectorShape,
) -> Result<(), BackendError> {
    let count = shape.elements()?;
    check_extent(backend, input, count, "sigmoid gate input")?;
    check_extent(backend, gate, count, "sigmoid gate gate")?;
    check_extent(backend, output, count, "sigmoid gate output")?;
    let args = MetalBackend::args(OP_SIGMOID_GATE, count)?;
    dispatch(
        backend,
        args,
        bindings(&[(1, input), (2, output), (3, gate)]),
        Some(count),
    )
}

fn norm_args(op: u32, shape: VectorShape, epsilon: f32) -> Result<DispatchArgs, BackendError> {
    let threads = batch_elements(
        shape.rows(),
        REDUCTION_LANES,
        "hybrid norm dispatch threads",
    )?;
    let mut args = MetalBackend::args(op, threads)?;
    args.rows = as_u32("hybrid norm rows", shape.rows())?;
    args.columns = as_u32("hybrid norm columns", shape.columns())?;
    args.epsilon = epsilon;
    Ok(args)
}

fn rope_position<'a>(
    backend: &MetalBackend,
    args: &mut DispatchArgs,
    position: MropePosition<'a, MetalBuffer>,
) -> Result<Option<&'a MetalBuffer>, BackendError> {
    match position {
        MropePosition::Text(Position::Device(buffer)) => {
            backend.check_owner(buffer, "hybrid rotary position")?;
            MetalBackend::check_storage(buffer, BufferStorage::U32, "hybrid rotary position")?;
            MetalBackend::check_elements(buffer, 1, "hybrid rotary position")?;
            args.hybrid_device_position = 1;
            Ok(Some(buffer))
        }
        MropePosition::Text(Position::Host(value)) => {
            args.hybrid_position = [value as f32; 3];
            Ok(None)
        }
        MropePosition::Axes(values) => {
            args.hybrid_position = values.map(|value| value as f32);
            Ok(None)
        }
    }
}

pub(super) fn head_norm_rope(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    weights: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: HeadNormRopeShape,
    position: MropePosition<'_, MetalBuffer>,
) -> Result<(), BackendError> {
    let count = shape.vectors().elements()?;
    check_buffers(
        backend,
        &[
            (input, count, "hybrid head norm input"),
            (weights, shape.head_dim(), "hybrid head norm weights"),
            (output, count, "hybrid head norm output"),
        ],
    )?;
    let mut args = head_norm_args(shape.vectors(), shape)?;
    let position = rope_position(backend, &mut args, position)?;
    let mut buffers = bindings(&[(1, input), (2, output), (3, weights)]);
    buffers[0] = position;
    dispatch(backend, args, buffers, Some(count))
}

/// Returns the arguments of `leone_head_norm_rope` over `vectors` head vectors.
pub(super) fn head_norm_args(
    vectors: VectorShape,
    shape: HeadNormRopeShape,
) -> Result<DispatchArgs, BackendError> {
    let mut args = norm_args(OP_HEAD_NORM_ROPE, vectors, shape.epsilon())?;
    args.theta = shape.theta();
    args.hybrid_rotary_dim = as_u32("hybrid rotary width", shape.rotary_dim())?;
    for (target, section) in args.hybrid_sections.iter_mut().zip(shape.sections()) {
        *target = as_u32("hybrid rotary section", section)?;
    }
    Ok(args)
}

fn delta_args(
    op: u32,
    shape: GatedDeltaShape,
    threads: usize,
) -> Result<DispatchArgs, BackendError> {
    let mut args = MetalBackend::args(op, threads)?;
    args.n_head = as_u32("recurrent value heads", shape.value_heads())?;
    args.n_head_kv = as_u32("recurrent key heads", shape.key_heads())?;
    args.head_dim = as_u32("recurrent key width", shape.key_dim())?;
    args.columns = as_u32("recurrent value width", shape.value_dim())?;
    args.table_rows = as_u32("recurrent query elements", shape.query_elements())?;
    Ok(args)
}

pub(super) fn layout_args(
    op: u32,
    layout: HeadLayout,
    threads: usize,
) -> Result<DispatchArgs, BackendError> {
    let mut args = delta_args(op, layout.delta(), threads)?;
    args.pairing = u32::from(layout.order() == HeadOrder::GgufTiled);
    Ok(args)
}

pub(super) fn unpack_recurrent_qkv(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    query: &mut MetalBuffer,
    key: &mut MetalBuffer,
    value: &mut MetalBuffer,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    let shape = layout.delta();
    check_buffers(
        backend,
        &[
            (input, layout.packed_qkv_elements(), "recurrent packed QKV"),
            (query, shape.query_elements(), "recurrent unpacked query"),
            (key, shape.query_elements(), "recurrent unpacked key"),
            (value, shape.value_elements(), "recurrent unpacked value"),
        ],
    )?;
    let threads = shape.query_elements().max(shape.value_elements());
    let args = layout_args(OP_UNPACK_RECURRENT_QKV, layout, threads)?;
    dispatch(
        backend,
        args,
        bindings(&[(1, input), (2, query), (4, key), (11, value)]),
        None,
    )
}

pub(super) fn reorder_recurrent_values(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    output: &mut MetalBuffer,
    layout: HeadLayout,
    direction: HeadDirection,
) -> Result<(), BackendError> {
    let count = layout.delta().value_elements();
    check_buffers(
        backend,
        &[
            (input, count, "recurrent reorder input"),
            (output, count, "recurrent reorder output"),
        ],
    )?;
    let mut args = layout_args(OP_REORDER_RECURRENT_VALUES, layout, count)?;
    args.row = u32::from(direction == HeadDirection::GroupedToStored);
    dispatch(backend, args, bindings(&[(1, input), (2, output)]), None)
}

pub(super) fn recurrent_gates(
    backend: &mut MetalBackend,
    inputs: RecurrentGateInputs<'_, MetalBuffer>,
    log_decay: &mut MetalBuffer,
    beta: &mut MetalBuffer,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    let count = layout.delta().value_heads();
    check_buffers(
        backend,
        &[
            (inputs.alpha, count, "recurrent alpha input"),
            (inputs.beta, count, "recurrent beta input"),
            (
                inputs.negative_exp_a,
                count,
                "recurrent negative exponential",
            ),
            (inputs.dt_bias, count, "recurrent time bias"),
            (log_decay, count, "recurrent log decay output"),
            (beta, count, "recurrent beta output"),
        ],
    )?;
    let args = layout_args(OP_RECURRENT_GATES, layout, count)?;
    dispatch(
        backend,
        args,
        bindings(&[
            (1, inputs.alpha),
            (3, inputs.beta),
            (9, inputs.negative_exp_a),
            (10, inputs.dt_bias),
            (2, log_decay),
            (4, beta),
        ]),
        Some(count),
    )
}

pub(super) fn gated_rms_norm(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    gate: &MetalBuffer,
    weights: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: VectorShape,
    epsilon: f32,
) -> Result<(), BackendError> {
    validate_positive("hybrid RMSNorm epsilon", epsilon)?;
    let count = shape.elements()?;
    check_extent(backend, input, count, "gated norm input")?;
    check_extent(backend, gate, count, "gated norm gate")?;
    check_buffers(backend, &[(weights, shape.columns(), "gated norm weights")])?;
    check_extent(backend, output, count, "gated norm output")?;
    let args = norm_args(OP_GATED_RMS_NORM, shape, epsilon)?;
    dispatch(
        backend,
        args,
        bindings(&[(1, input), (3, gate), (9, weights), (2, output)]),
        Some(count),
    )
}

pub(super) fn gated_delta(
    backend: &mut MetalBackend,
    step: GatedDeltaStep<'_, MetalBuffer>,
    previous: Option<&MetalBuffer>,
    state: &mut MetalBuffer,
    output: &mut MetalBuffer,
    shape: GatedDeltaShape,
) -> Result<(), BackendError> {
    check_buffers(
        backend,
        &[
            (step.query, shape.query_elements(), "gated delta query"),
            (step.key, shape.query_elements(), "gated delta key"),
            (step.value, shape.value_elements(), "gated delta value"),
            (step.log_decay, shape.value_heads(), "gated delta decay"),
            (step.beta, shape.value_heads(), "gated delta beta"),
            (state, shape.state_elements(), "gated delta state"),
            (output, shape.value_elements(), "gated delta output"),
        ],
    )?;
    let threads = batch_elements(shape.value_heads(), REDUCTION_LANES, "gated delta threads")?;
    let mut args = delta_args(OP_GATED_DELTA, shape, threads)?;
    let previous = transition_previous(
        backend,
        previous,
        shape.state_elements(),
        "gated delta transition",
    )?;
    args.row = u32::from(previous.is_some());
    let mut buffers = bindings(&[
        (1, step.query),
        (3, step.key),
        (9, step.value),
        (10, step.log_decay),
        (11, step.beta),
        (4, state),
        (2, output),
    ]);
    buffers[5] = previous;
    dispatch(backend, args, buffers, Some(shape.value_heads()))
}

pub(super) fn causal_conv(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    weights: &MetalBuffer,
    previous: Option<&MetalBuffer>,
    history: &mut MetalBuffer,
    output: &mut MetalBuffer,
    shape: CausalConvShape,
) -> Result<(), BackendError> {
    check_buffers(
        backend,
        &[
            (input, shape.channels(), "causal convolution input"),
            (
                weights,
                shape.state_elements(),
                "causal convolution weights",
            ),
            (
                history,
                shape.state_elements(),
                "causal convolution history",
            ),
            (output, shape.channels(), "causal convolution output"),
        ],
    )?;
    let mut args = MetalBackend::args(OP_CAUSAL_CONV, shape.channels())?;
    args.columns = as_u32("causal convolution width", shape.kernel_width())?;
    let previous = transition_previous(
        backend,
        previous,
        shape.state_elements(),
        "causal SiLU transition",
    )?;
    args.row = u32::from(previous.is_some());
    let mut buffers = bindings(&[(1, input), (3, weights), (4, history), (2, output)]);
    buffers[5] = previous;
    dispatch(backend, args, buffers, None)
}
