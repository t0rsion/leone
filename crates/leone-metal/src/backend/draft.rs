use super::*;
use leone::backend::{BlockAttentionMask, DraftKvSpan};

type Plan = DraftExecutionPlan<MetalBuffer>;

pub(super) fn verify_matrix(shape: QuantMatrix, positions: usize) -> Result<(), BackendError> {
    check_nonzero_tokens(positions, "Metal verifier positions")?;
    if positions > RESEARCH_BATCH_SIZE {
        return Err(BackendError::operation(
            "run Metal verifier matrix",
            "position count exceeds the verifier limit",
        ));
    }
    let weights = batch_elements(
        shape.rows(),
        shape.columns(),
        "verifier weight scalar index",
    )?;
    let inputs = batch_elements(positions, shape.columns(), "verifier input scalar index")?;
    check_u32_index_range(weights, "verifier weight scalar index")?;
    check_u32_index_range(inputs, "verifier input scalar index")?;
    gemv_dispatch_threads(shape.rows(), positions)?;
    Ok(())
}

fn check_buffer(
    backend: &MetalBackend,
    buffer: &MetalBuffer,
    layout: BufferLayout,
    name: &'static str,
) -> Result<(), BackendError> {
    backend.check_typed_buffer(buffer, layout.storage(), name)?;
    MetalBackend::check_elements(buffer, layout.elements(), name)?;
    as_u32(name, layout.elements())?;
    Ok(())
}

fn foreign_plan() -> BackendError {
    BackendError::operation(
        "draft execution",
        "execution plan belongs to a different backend",
    )
}

fn validate_plan(backend: &MetalBackend, plan: &Plan) -> Result<(), BackendError> {
    let status = backend.hybrid_status.as_ref().ok_or_else(foreign_plan)?;
    if plan.validation().owner != backend.owner
        || plan.frequencies().owner != backend.owner
        || plan.validation().allocation.identity() != status.allocation.identity()
    {
        return Err(foreign_plan());
    }
    check_buffer(
        backend,
        plan.validation(),
        BufferLayout::u32(1)?,
        "draft validation binding",
    )?;
    check_buffer(
        backend,
        plan.frequencies(),
        plan.spec().frequency_layout(),
        "draft frequencies",
    )
}

pub(super) fn prepare(
    backend: &mut MetalBackend,
    spec: DraftExecutionSpec,
) -> Result<Plan, BackendError> {
    as_u32("draft rotary width", spec.head_dim())?;
    as_u32("draft maximum rows", spec.max_rows())?;
    as_u32("draft maximum position", spec.max_position())?;
    let values = spec.inverse_frequencies()?;
    let frequencies =
        backend.allocate_classified(spec.frequency_layout(), MemoryClass::ModelWeight)?;
    frequencies
        .handle
        .write(&MetalBackend::as_f32_bytes(&values))
        .map_err(|error| BackendError::operation("prepare draft rotary", error))?;
    hybrid::prepare_status(backend)?;
    let validation = backend
        .hybrid_status
        .as_ref()
        .expect("prepared numerical status")
        .shared_handle();
    Ok(DraftExecutionPlan::from_buffers(
        spec,
        frequencies,
        validation,
    ))
}

fn dispatch<'a>(
    backend: &MetalBackend,
    plan: &'a Plan,
    mut args: DispatchArgs,
    mut buffers: [Option<&'a MetalBuffer>; 12],
    validation_elements: usize,
) -> Result<(), BackendError> {
    buffers[8] = Some(plan.validation());
    args.format = 1;
    let mut validation = args;
    validation.format = 0;
    validation.threads = as_u32("draft validation threads", validation_elements)?;
    backend.dispatch_sequence(&[(validation, buffers), (args, buffers)])
}

pub(super) fn dense_project(
    backend: &mut MetalBackend,
    plan: &Plan,
    weights: &MetalBuffer,
    input: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: DenseProjection,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    plan.validate_rows(shape.batch_rows())?;
    check_projection_buffers(backend, weights, input, output, shape)?;
    let threads =
        reduction_dispatch_threads(shape.output_layout().elements(), "dense draft threads")?;
    let mut args = MetalBackend::args(OP_DENSE, threads)?;
    args.rows = as_u32("draft matrix rows", shape.matrix().rows())?;
    args.columns = as_u32("draft matrix columns", shape.matrix().columns())?;
    args.tokens = as_u32("draft projection rows", shape.batch_rows())?;
    let validation = shape
        .matrix()
        .layout()
        .elements()
        .max(shape.input_layout().elements());
    dispatch(
        backend,
        plan,
        args,
        hybrid::bindings(&[(0, weights), (1, input), (2, output)]),
        validation,
    )
}

fn check_projection_buffers(
    backend: &MetalBackend,
    weights: &MetalBuffer,
    input: &MetalBuffer,
    output: &MetalBuffer,
    shape: DenseProjection,
) -> Result<(), BackendError> {
    check_buffer(
        backend,
        weights,
        shape.matrix().layout(),
        "draft BF16 matrix",
    )?;
    check_buffer(
        backend,
        input,
        shape.input_layout(),
        "draft projection input",
    )?;
    check_buffer(
        backend,
        output,
        shape.output_layout(),
        "draft projection output",
    )
}

pub(super) fn rotary(
    backend: &mut MetalBackend,
    values: &mut MetalBuffer,
    plan: &Plan,
    batch: DraftRotaryBatch,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    batch.validate_plan(plan)?;
    check_buffer(backend, values, batch.layout(), "draft rotary values")?;
    let mut args = MetalBackend::args(OP_ROTARY, batch.layout().elements() / 2)?;
    args.head_dim = as_u32("draft rotary width", batch.spec().head_dim())?;
    args.n_head = as_u32("draft rotary heads", batch.heads())?;
    args.tokens = as_u32("draft rotary rows", batch.rows())?;
    args.start_position = as_u32("draft rotary position", batch.start())?;
    dispatch(
        backend,
        plan,
        args,
        hybrid::bindings(&[(2, values), (3, plan.frequencies())]),
        batch.layout().elements(),
    )
}

pub(super) fn check_extent(
    backend: &MetalBackend,
    buffer: &MetalBuffer,
    elements: usize,
    name: &'static str,
) -> Result<(), BackendError> {
    backend.check_extent(buffer, BufferStorage::F32, elements, name)
}

pub(super) fn copy_rows(
    backend: &mut MetalBackend,
    source: &MetalBuffer,
    destination: &mut MetalBuffer,
    copy: F32RowCopy,
) -> Result<(), BackendError> {
    check_extent(
        backend,
        source,
        copy.source_elements(),
        "draft row copy source",
    )?;
    check_extent(
        backend,
        destination,
        copy.destination_elements(),
        "draft row copy destination",
    )?;
    let args = copy_args(copy)?;
    backend.dispatch(args, hybrid::bindings(&[(1, source), (2, destination)]))
}

fn copy_args(copy: F32RowCopy) -> Result<DispatchArgs, BackendError> {
    let count = batch_elements(copy.rows(), copy.width(), "draft row copy threads")?;
    let mut args = MetalBackend::args(OP_COPY, count)?;
    args.columns = as_u32("draft row copy width", copy.width())?;
    args.position = as_u32("draft row copy source offset", copy.source_offset())?;
    args.start_position = as_u32(
        "draft row copy destination offset",
        copy.destination_offset(),
    )?;
    args.gather_stride = as_u32("draft row copy source stride", copy.source_stride())?;
    args.max_context = as_u32(
        "draft row copy destination stride",
        copy.destination_stride(),
    )?;
    Ok(args)
}

fn attention_args(shape: BlockAttentionShape) -> Result<DispatchArgs, BackendError> {
    let mut args = MetalBackend::args(OP_ATTENTION, attention_threads(shape)?)?;
    args.n_head = as_u32("draft query heads", shape.query_heads())?;
    args.n_head_kv = as_u32("draft KV heads", shape.kv_heads())?;
    args.head_dim = as_u32("draft head width", shape.head_dim())?;
    args.start_position = as_u32("draft query position", shape.query_start())?;
    args.tokens = as_u32("draft attention rows", shape.rows())?;
    configure_mask(&mut args, shape.mask())?;
    Ok(args)
}

fn attention_threads(shape: BlockAttentionShape) -> Result<usize, BackendError> {
    let heads = batch_elements(shape.rows(), shape.query_heads(), "draft attention heads")?;
    let tiles = batch_elements(
        heads,
        shape.head_dim().div_ceil(REDUCTION_LANES),
        "draft attention tiles",
    )?;
    reduction_dispatch_threads(tiles, "draft attention threads")
}

fn configure_mask(args: &mut DispatchArgs, mask: BlockAttentionMask) -> Result<(), BackendError> {
    let causal = match mask {
        BlockAttentionMask::Full { causal } => causal,
        BlockAttentionMask::Sliding { causal, window } => {
            args.draft_window = as_u32("draft attention window", window.get())?;
            causal
        }
    };
    args.draft_causal = u32::from(causal);
    Ok(())
}

fn check_attention_buffers(
    backend: &MetalBackend,
    input: &BlockAttentionInputs<'_, MetalBuffer>,
    output: &MetalBuffer,
    shape: BlockAttentionShape,
) -> Result<(), BackendError> {
    check_buffer(
        backend,
        input.query,
        shape.query_layout(),
        "draft attention query",
    )?;
    check_buffer(
        backend,
        input.noise_keys,
        shape.noise_layout(),
        "draft attention noise keys",
    )?;
    check_buffer(
        backend,
        input.noise_values,
        shape.noise_layout(),
        "draft attention noise values",
    )?;
    check_buffer(
        backend,
        output,
        shape.query_layout(),
        "draft attention output",
    )
}

fn bind_span<'a>(
    backend: &MetalBackend,
    span: DraftKvSpan<'a, MetalBuffer>,
    shape: BlockAttentionShape,
    index: usize,
    args: &mut DispatchArgs,
    buffers: &mut [Option<&'a MetalBuffer>; 12],
) -> Result<usize, BackendError> {
    let range = span.range();
    let layout = range.layout(shape)?;
    check_buffer(backend, span.keys(), layout, "draft feature keys")?;
    check_buffer(backend, span.values(), layout, "draft feature values")?;
    args.draft_span_start[index] = as_u32("draft feature position", range.start())?;
    args.draft_span_rows[index] = as_u32("draft feature rows", range.rows())?;
    args.draft_span_offset[index] = as_u32("draft feature offset", range.offset())?;
    let (key, value) = [(5, 6), (7, 9)][index];
    buffers[key] = Some(span.keys());
    buffers[value] = Some(span.values());
    batch_elements(range.rows(), shape.kv_width(), "draft feature elements")
}

pub(super) fn block_attention(
    backend: &mut MetalBackend,
    plan: &Plan,
    input: BlockAttentionInputs<'_, MetalBuffer>,
    output: &mut MetalBuffer,
    shape: BlockAttentionShape,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    plan.validate_attention(shape)?;
    input.features.validate(shape)?;
    check_attention_buffers(backend, &input, output, shape)?;
    let mut args = attention_args(shape)?;
    let mut buffers = hybrid::bindings(&[
        (1, input.query),
        (2, output),
        (3, input.noise_keys),
        (4, input.noise_values),
    ]);
    let validation = bind_features(backend, &input, shape, &mut args, &mut buffers)?;
    dispatch(backend, plan, args, buffers, validation)
}

fn bind_features<'a>(
    backend: &MetalBackend,
    input: &BlockAttentionInputs<'a, MetalBuffer>,
    shape: BlockAttentionShape,
    args: &mut DispatchArgs,
    buffers: &mut [Option<&'a MetalBuffer>; 12],
) -> Result<usize, BackendError> {
    let mut validation = shape
        .query_layout()
        .elements()
        .max(shape.noise_layout().elements());
    for (index, span) in input.features.spans().into_iter().enumerate() {
        if let Some(span) = span {
            validation = validation.max(bind_span(backend, span, shape, index, args, buffers)?);
        }
    }
    Ok(validation)
}
