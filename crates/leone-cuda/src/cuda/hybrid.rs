use super::{activate_device, check, exact_len, ffi, same_devices, DeviceBuffer, Stream};
use crate::{Error, Result};
use leone::backend::RecurrentShape;
use leone::GatedDeltaShape;

pub(super) fn check_buffers(
    stream: &Stream,
    buffers: &[(&DeviceBuffer<f32>, usize, &'static str)],
) -> Result<()> {
    for (buffer, expected, name) in buffers {
        exact_len(name, *expected, buffer.len())?;
        same_devices(stream.device, &[buffer.device])?;
    }
    Ok(())
}

use leone::backend::{
    HeadLayout, HeadNormRopeShape, HeadOrder, MropePosition, Position, QueryGateShape, VectorShape,
};

fn tiled(layout: HeadLayout) -> i32 {
    i32::from(layout.order() == HeadOrder::GgufTiled)
}

fn launch_grid(stream: &Stream, elements: usize) -> Result<()> {
    crate::shape::validate_element_grid(elements, "hybrid activation elements")?;
    activate_device(stream.device)
}

fn row_grid(rows: usize) -> Result<()> {
    if rows > i32::MAX as usize {
        return Err(Error::TooLarge {
            field: "hybrid activation rows",
            value: rows,
            maximum: i32::MAX as usize,
        });
    }
    Ok(())
}

pub(super) fn check_status(stream: &Stream, status: &DeviceBuffer<u32>) -> Result<()> {
    exact_len("hybrid numerical status", 1, status.len())?;
    same_devices(stream.device, &[status.device])
}

pub(crate) fn split_query_gate(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    query: &mut DeviceBuffer<f32>,
    gate: &mut DeviceBuffer<f32>,
    shape: QueryGateShape,
) -> Result<()> {
    check_buffers(
        stream,
        &[
            (input, shape.packed_elements(), "packed query gate"),
            (query, shape.elements(), "split query"),
            (gate, shape.elements(), "split gate"),
        ],
    )?;
    launch_grid(stream, shape.elements())?;
    // SAFETY: The checked input contains two head_dim rows for each output head.
    check(
        unsafe {
            ffi::ie_launch_split_query_gate(
                input.const_ptr(),
                query.mut_ptr(),
                gate.mut_ptr(),
                shape.elements(),
                shape.head_dim(),
                stream.raw(),
            )
        },
        "split query gate",
    )
}

pub(crate) fn sigmoid_gate(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    gate: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    elements: usize,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    check_buffers(
        stream,
        &[
            (input, elements, "sigmoid input"),
            (gate, elements, "sigmoid gate"),
            (output, elements, "sigmoid output"),
        ],
    )?;
    check_status(stream, status)?;
    launch_grid(stream, elements)?;
    // SAFETY: All elementwise buffers and the numerical status have checked lengths and devices.
    check(
        unsafe {
            ffi::ie_launch_sigmoid_gate(
                input.const_ptr(),
                gate.const_ptr(),
                output.mut_ptr(),
                elements,
                status.mut_ptr(),
                stream.raw(),
            )
        },
        "sigmoid attention gate",
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_rms_norm(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    gate: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    epsilon: f32,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    let elements = checked_vector_elements(shape)?;
    check_buffers(
        stream,
        &[
            (input, elements, "gated norm input"),
            (gate, elements, "gated norm gate"),
            (weights, shape.columns(), "gated norm weights"),
            (output, elements, "gated norm output"),
        ],
    )?;
    check_status(stream, status)?;
    super::validate_positive("gated norm epsilon", epsilon)?;
    row_grid(shape.rows())?;
    activate_device(stream.device)?;
    // SAFETY: Each row and the shared weight vector match the checked FP32 shape.
    check(
        unsafe {
            ffi::ie_launch_gated_rms_norm(
                input.const_ptr(),
                gate.const_ptr(),
                weights.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                epsilon,
                status.mut_ptr(),
                stream.raw(),
            )
        },
        "gated head RMSNorm",
    )
}

fn checked_vector_elements(shape: VectorShape) -> Result<usize> {
    shape
        .rows()
        .checked_mul(shape.columns())
        .ok_or(Error::SizeOverflow {
            field: "hybrid activation elements",
        })
}

pub(crate) fn head_norm_rope(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: HeadNormRopeShape,
    position: MropePosition<'_, DeviceBuffer<u32>>,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    launch_head_norm_rope(
        stream, input, weights, output, shape, position, None, 1, status,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn head_norm_rope_rows(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: HeadNormRopeShape,
    positions: &DeviceBuffer<u32>,
    rows: usize,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    super::capacity("head norm rotary positions", rows, positions.len())?;
    same_devices(stream.device, &[positions.device])?;
    launch_head_norm_rope(
        stream,
        input,
        weights,
        output,
        shape,
        MropePosition::Axes([0; 3]),
        Some(positions),
        rows,
        status,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_head_norm_rope(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: HeadNormRopeShape,
    position: MropePosition<'_, DeviceBuffer<u32>>,
    positions: Option<&DeviceBuffer<u32>>,
    rows: usize,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    check_head_norm_rope_rows(stream, input, weights, output, shape, rows)?;
    check_status(stream, status)?;
    let (axes, device_position) = rope_position(stream, position)?;
    activate_device(stream.device)?;
    // SAFETY: Checked buffers cover all rows and positions on the stream device.
    // The C wrapper copies host axes and orders validation before output writes.
    check(
        unsafe {
            ffi::ie_launch_head_norm_rope(
                input.const_ptr(),
                weights.const_ptr(),
                output.mut_ptr(),
                rows,
                shape.heads(),
                shape.head_dim(),
                shape.rotary_dim(),
                shape.sections()[1],
                shape.sections()[2],
                axes.as_ptr(),
                device_position,
                positions.map_or(std::ptr::null(), DeviceBuffer::const_ptr),
                shape.theta(),
                shape.epsilon(),
                status.mut_ptr(),
                stream.raw(),
            )
        },
        "hybrid head norm rotary",
    )
}

fn check_head_norm_rope_rows(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weights: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    shape: HeadNormRopeShape,
    rows: usize,
) -> Result<()> {
    let heads = super::checked_product(rows, shape.heads(), "head norm rotary heads")?;
    let elements = super::checked_product(heads, shape.head_dim(), "head norm rotary elements")?;
    crate::shape::validate_element_grid(elements, "head norm rotary elements")?;
    super::capacity("head norm rotary input", elements, input.len())?;
    super::capacity("head norm rotary output", elements, output.len())?;
    exact_len("head norm rotary weights", shape.head_dim(), weights.len())?;
    same_devices(
        stream.device,
        &[input.device, weights.device, output.device],
    )?;
    row_grid(heads)
}

fn rope_position(
    stream: &Stream,
    position: MropePosition<'_, DeviceBuffer<u32>>,
) -> Result<([usize; 3], *const u32)> {
    match position {
        MropePosition::Axes(axes) => Ok((axes, std::ptr::null())),
        MropePosition::Text(Position::Host(position)) => Ok(([position; 3], std::ptr::null())),
        MropePosition::Text(Position::Device(position)) => {
            exact_len("hybrid rotary device position", 1, position.len())?;
            same_devices(stream.device, &[position.device])?;
            Ok(([0; 3], position.const_ptr()))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RecurrentWorkspaceLayout {
    pub rows: usize,
    pub shape: RecurrentShape,
    pub convolved: usize,
    pub decay: usize,
    pub gate_beta: usize,
    pub query_scale: usize,
    pub key_scale: usize,
    pub staged_window: usize,
    pub elements: usize,
}

impl RecurrentWorkspaceLayout {
    pub(crate) fn new(rows: usize, shape: RecurrentShape) -> Result<Self> {
        let delta = shape.delta();
        let mut end = 0;
        let convolved = workspace_region(&mut end, rows, shape.convolution().channels())?;
        let decay = workspace_region(&mut end, rows, delta.value_heads())?;
        let gate_beta = workspace_region(&mut end, rows, delta.value_heads())?;
        let query_scale = workspace_region(&mut end, rows, delta.key_heads())?;
        let key_scale = workspace_region(&mut end, rows, delta.key_heads())?;
        let staged_window = workspace_region(&mut end, 8, shape.convolution().state_elements())?;
        end.checked_mul(size_of::<f32>())
            .ok_or(Error::SizeOverflow {
                field: "recurrent row workspace",
            })?;
        Ok(Self {
            rows,
            shape,
            convolved,
            decay,
            gate_beta,
            query_scale,
            key_scale,
            staged_window,
            elements: end,
        })
    }
}

fn workspace_region(end: &mut usize, count: usize, width: usize) -> Result<usize> {
    let start = *end;
    *end = count
        .checked_mul(width)
        .and_then(|elements| end.checked_add(elements))
        .ok_or(Error::SizeOverflow {
            field: "recurrent row workspace",
        })?;
    Ok(start)
}

pub(crate) struct RecurrentSequence<'a> {
    pub slab: &'a mut DeviceBuffer<f32>,
    pub matrix_offset: usize,
    pub window_offset: usize,
    pub first_row: usize,
    pub rows: usize,
}

pub(crate) struct RecurrentRowCall<'a, 's> {
    pub qkv: &'a DeviceBuffer<f32>,
    pub alpha: &'a DeviceBuffer<f32>,
    pub beta: &'a DeviceBuffer<f32>,
    pub convolution: &'a DeviceBuffer<f32>,
    pub negative_exp_a: &'a DeviceBuffer<f32>,
    pub dt_bias: &'a DeviceBuffer<f32>,
    pub output: &'a mut DeviceBuffer<f32>,
    pub sequences: &'a mut [RecurrentSequence<'s>],
    pub rows: usize,
    pub shape: RecurrentShape,
    pub layout: HeadLayout,
}

pub(crate) struct RecurrentRowArgs<'a, 's> {
    pub call: RecurrentRowCall<'a, 's>,
    pub workspace: &'a mut DeviceBuffer<f32>,
    pub regions: RecurrentWorkspaceLayout,
    pub status: &'a mut DeviceBuffer<u32>,
}

fn recurrent_capacity(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual < expected {
        exact_len(name, expected, actual)?;
    }
    Ok(())
}

fn recurrent_extent(offset: usize, elements: usize) -> Result<usize> {
    offset.checked_add(elements).ok_or(Error::SizeOverflow {
        field: "recurrent row region",
    })
}

fn check_recurrent_sequences(stream: &Stream, call: &RecurrentRowCall<'_, '_>) -> Result<()> {
    if call.sequences.is_empty() {
        return Err(Error::Zero {
            field: "recurrent sequences",
        });
    }
    if call.sequences.len() > 8 {
        return Err(Error::TooLarge {
            field: "recurrent sequences",
            value: call.sequences.len(),
            maximum: 8,
        });
    }
    let mut end = 0;
    for (index, sequence) in call.sequences.iter().enumerate() {
        exact_len("recurrent first row", end, sequence.first_row)?;
        check_recurrent_sequence(stream, sequence, call.shape)?;
        end = recurrent_extent(end, sequence.rows)?;
        recurrent_capacity("recurrent active rows", end, call.rows)?;
        for previous in &call.sequences[..index] {
            if previous.slab.identity() == sequence.slab.identity() {
                return Err(Error::SizeMismatch {
                    name: "distinct recurrent slabs",
                    expected: index + 1,
                    actual: index,
                });
            }
        }
    }
    exact_len("recurrent covered rows", call.rows, end)
}

fn check_recurrent_sequence(
    stream: &Stream,
    sequence: &RecurrentSequence<'_>,
    shape: RecurrentShape,
) -> Result<()> {
    if sequence.rows == 0 {
        return Err(Error::Zero {
            field: "recurrent sequence rows",
        });
    }
    let matrix_end = recurrent_extent(sequence.matrix_offset, shape.delta().state_elements())?;
    let window_end =
        recurrent_extent(sequence.window_offset, shape.convolution().state_elements())?;
    recurrent_capacity("recurrent matrix", matrix_end, sequence.slab.len())?;
    recurrent_capacity("recurrent window", window_end, sequence.slab.len())?;
    recurrent_capacity(
        "recurrent window offset",
        matrix_end,
        sequence.window_offset,
    )?;
    check_recurrent_alignment(sequence, shape.delta())?;
    same_devices(stream.device, &[sequence.slab.device])
}

fn check_recurrent_alignment(
    sequence: &RecurrentSequence<'_>,
    shape: GatedDeltaShape,
) -> Result<()> {
    if shape.key_dim() != 128 || !shape.value_dim().is_multiple_of(64) {
        return Ok(());
    }
    for (field, value) in [
        ("recurrent matrix offset", sequence.matrix_offset),
        ("recurrent window offset", sequence.window_offset),
    ] {
        if !value.is_multiple_of(4) {
            return Err(Error::NotDivisible {
                field,
                value,
                divisor: 4,
            });
        }
    }
    Ok(())
}

pub(crate) fn validate_recurrent_call(
    stream: &Stream,
    call: &RecurrentRowCall<'_, '_>,
) -> Result<()> {
    let shape = call.shape.delta();
    check_recurrent_dimensions(call)?;
    RecurrentWorkspaceLayout::new(call.rows, call.shape)?;
    let channels = call.shape.convolution().channels();
    for (buffer, elements, name) in [
        (call.qkv, call.rows * channels, "recurrent QKV"),
        (
            call.alpha,
            call.rows * shape.value_heads(),
            "recurrent alpha",
        ),
        (call.beta, call.rows * shape.value_heads(), "recurrent beta"),
        (
            &*call.output,
            call.rows * shape.value_elements(),
            "recurrent output",
        ),
    ] {
        recurrent_capacity(name, elements, buffer.len())?;
        same_devices(stream.device, &[buffer.device])?;
    }
    check_buffers(
        stream,
        &[
            (
                call.convolution,
                call.shape.convolution().state_elements(),
                "recurrent convolution",
            ),
            (
                call.negative_exp_a,
                shape.value_heads(),
                "recurrent negative exponential",
            ),
            (call.dt_bias, shape.value_heads(), "recurrent time bias"),
        ],
    )?;
    check_recurrent_sequences(stream, call)
}

fn check_recurrent_dimensions(call: &RecurrentRowCall<'_, '_>) -> Result<()> {
    let shape = call.shape.delta();
    if call.rows == 0 {
        return Err(Error::Zero {
            field: "recurrent rows",
        });
    }
    for (field, value, maximum) in [
        ("recurrent rows", call.rows, u32::MAX as usize),
        ("recurrent key heads", shape.key_heads(), u32::MAX as usize),
        (
            "recurrent value heads",
            shape.value_heads(),
            u32::MAX as usize,
        ),
        ("recurrent key dimension", shape.key_dim(), 128),
        (
            "recurrent value dimension",
            shape.value_dim(),
            u32::MAX as usize,
        ),
        (
            "recurrent kernel width",
            call.shape.convolution().kernel_width(),
            4,
        ),
    ] {
        if value > maximum {
            return Err(Error::TooLarge {
                field,
                value,
                maximum,
            });
        }
    }
    check_recurrent_grid(call)
}

fn check_recurrent_grid(call: &RecurrentRowCall<'_, '_>) -> Result<()> {
    let shape = call.shape.delta();
    let gates = call
        .rows
        .checked_mul(shape.value_heads())
        .ok_or(Error::SizeOverflow {
            field: "recurrent gate grid",
        })?;
    let norms = call
        .rows
        .checked_mul(shape.key_heads())
        .ok_or(Error::SizeOverflow {
            field: "recurrent norm grid",
        })?;
    row_grid(recurrent_extent(gates.div_ceil(32), norms)?)?;
    row_grid(shape.value_heads() * shape.value_dim().div_ceil(32))?;
    row_grid(call.shape.convolution().channels().div_ceil(256))
}

fn recurrent_ffi_sequences(sources: &mut [RecurrentSequence<'_>]) -> [ffi::RecurrentSequence; 8] {
    let mut sequences = [ffi::RecurrentSequence::default(); 8];
    for (target, source) in sequences.iter_mut().zip(sources) {
        *target = ffi::RecurrentSequence {
            matrix: source.slab.mut_ptr().wrapping_add(source.matrix_offset),
            window: source.slab.mut_ptr().wrapping_add(source.window_offset),
            first_row: source.first_row as u32,
            rows: source.rows as u32,
        };
    }
    sequences
}

pub(crate) fn recurrent_rows(stream: &Stream, args: RecurrentRowArgs<'_, '_>) -> Result<()> {
    validate_recurrent_call(stream, &args.call)?;
    check_status(stream, args.status)?;
    let regions = RecurrentWorkspaceLayout::new(args.regions.rows, args.call.shape)?;
    recurrent_capacity("recurrent workspace rows", args.call.rows, regions.rows)?;
    recurrent_capacity(
        "recurrent workspace",
        regions.elements,
        args.workspace.len(),
    )?;
    same_devices(stream.device, &[args.workspace.device])?;
    let sequences = recurrent_ffi_sequences(args.call.sequences);
    let shape = args.call.shape.delta();
    let workspace = args.workspace.mut_ptr();
    let launch = ffi::RecurrentRowsLaunch {
        sequences,
        sequence_count: args.call.sequences.len() as u32,
        rows: args.call.rows as u32,
        key_heads: shape.key_heads() as u32,
        value_heads: shape.value_heads() as u32,
        key_dim: shape.key_dim() as u32,
        value_dim: shape.value_dim() as u32,
        width: args.call.shape.convolution().kernel_width() as u32,
        tiled: tiled(args.call.layout) as u32,
        qkv: args.call.qkv.const_ptr(),
        alpha: args.call.alpha.const_ptr(),
        beta: args.call.beta.const_ptr(),
        conv: args.call.convolution.const_ptr(),
        negative_exp_a: args.call.negative_exp_a.const_ptr(),
        dt_bias: args.call.dt_bias.const_ptr(),
        output: args.call.output.mut_ptr(),
        convolved: workspace.wrapping_add(regions.convolved),
        staged_window: workspace.wrapping_add(regions.staged_window),
        decay: workspace.wrapping_add(regions.decay),
        gate_beta: workspace.wrapping_add(regions.gate_beta),
        query_scale: workspace.wrapping_add(regions.query_scale),
        key_scale: workspace.wrapping_add(regions.key_scale),
        status: args.status.mut_ptr(),
    };
    activate_device(stream.device)?;
    // SAFETY: Lengths and regions match the checked shape and row counts. All buffers
    // belong to the stream device, status holds one u32, and distinct sequences use
    // distinct slab allocations. Workspace regions are disjoint and cover every row.
    check(
        unsafe { ffi::ie_launch_recurrent_rows(&launch, stream.raw()) },
        "launch recurrent rows",
    )
}

pub(crate) fn logit_digest_rows(
    stream: &Stream,
    logits: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<u32>,
    output_offset: usize,
    shape: VectorShape,
) -> Result<()> {
    const MAXIMUM_WIDTH: usize = 1536 * 1024;
    if shape.columns() > MAXIMUM_WIDTH {
        return Err(Error::TooLarge {
            field: "logit digest width",
            value: shape.columns(),
            maximum: MAXIMUM_WIDTH,
        });
    }
    let elements = checked_vector_elements(shape)?;
    let entries = super::checked_product(shape.rows(), 8, "logit digest output")?;
    let output_end = output_offset
        .checked_add(entries)
        .ok_or(Error::SizeOverflow {
            field: "logit digest output range",
        })?;
    super::capacity("logit digest input", elements, logits.len())?;
    super::capacity("logit digest output", output_end, output.len())?;
    same_devices(stream.device, &[logits.device, output.device])?;
    row_grid(shape.rows())?;
    activate_device(stream.device)?;
    // SAFETY: Both buffers cover the checked row shape on the stream device.
    // Width bounds shared memory to 48 KiB, and rows fit the CUDA grid.
    check(
        unsafe {
            ffi::ie_launch_logit_digest_rows(
                logits.const_ptr(),
                shape.columns(),
                shape.rows(),
                output.mut_ptr(),
                output_offset,
                stream.raw(),
            )
        },
        "launch logit digest rows",
    )
}
