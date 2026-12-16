use super::hybrid::{check_buffers, check_status};
use super::{
    activate_device, check, checked_product, exact_len, ffi, same_devices, DeviceBuffer, Stream,
};
use crate::{Error, Result};
use leone::backend::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DenseProjection, DraftKvSpan,
    DraftRotaryBatch, F32RowCopy,
};

pub(crate) fn dense_project(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: DenseProjection,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    exact_len(
        "draft BF16 matrix bytes",
        shape.matrix().layout().bytes(),
        weights.len(),
    )?;
    same_devices(stream.device, &[weights.device])?;
    check_buffers(
        stream,
        &[
            (
                input,
                shape.input_layout().elements(),
                "draft projection input",
            ),
            (
                output,
                shape.output_layout().elements(),
                "draft projection output",
            ),
        ],
    )?;
    check_status(stream, status)?;
    check_blocks(shape.output_layout().elements().div_ceil(8))?;
    launch_grid(stream, shape.matrix().layout().elements().max(input.len()))?;
    // SAFETY: BF16 and FP32 extents match the checked projection. Validation
    // precedes every output write on the same device stream.
    check(
        unsafe {
            ffi::ie_launch_draft_dense_project(
                weights.const_ptr(),
                input.const_ptr(),
                output.mut_ptr(),
                shape.matrix().rows(),
                shape.matrix().columns(),
                shape.batch_rows(),
                status.mut_ptr(),
                stream.raw(),
            )
        },
        "launch draft projection",
    )
}

pub(crate) fn copy_rows(
    stream: &Stream,
    source: &DeviceBuffer<f32>,
    destination: &mut DeviceBuffer<f32>,
    copy: F32RowCopy,
) -> Result<()> {
    minimum_len(
        "draft row copy source",
        copy.source_elements(),
        source.len(),
    )?;
    minimum_len(
        "draft row copy destination",
        copy.destination_elements(),
        destination.len(),
    )?;
    same_devices(stream.device, &[source.device, destination.device])?;
    launch_grid(
        stream,
        checked_product(copy.rows(), copy.width(), "draft row copy elements")?,
    )?;
    // SAFETY: Each strided row lies within its checked extent. The kernel
    // copies u32 words so every FP32 payload bit survives.
    check(
        unsafe {
            ffi::ie_launch_draft_copy_rows(
                source.const_ptr(),
                destination.mut_ptr(),
                copy.rows(),
                copy.width(),
                copy.source_offset(),
                copy.source_stride(),
                copy.destination_offset(),
                copy.destination_stride(),
                stream.raw(),
            )
        },
        "copy draft FP32 rows",
    )
}

pub(crate) fn rotary(
    stream: &Stream,
    values: &mut DeviceBuffer<f32>,
    frequencies: &DeviceBuffer<f32>,
    batch: DraftRotaryBatch,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    check_buffers(
        stream,
        &[
            (values, batch.layout().elements(), "draft rotary values"),
            (
                frequencies,
                batch.spec().frequency_layout().elements(),
                "draft rotary frequencies",
            ),
        ],
    )?;
    check_status(stream, status)?;
    launch_grid(stream, values.len())?;
    // SAFETY: The batch bounds every token, head, and half-pair. The plan
    // frequencies and status remain live through this stream launch.
    check(
        unsafe {
            ffi::ie_launch_draft_rope(
                values.mut_ptr(),
                frequencies.const_ptr(),
                batch.rows(),
                batch.heads(),
                batch.spec().head_dim(),
                batch.start(),
                status.mut_ptr(),
                stream.raw(),
            )
        },
        "apply draft rotary",
    )
}

pub(crate) fn block_attention(
    stream: &Stream,
    input: BlockAttentionInputs<'_, DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    shape: BlockAttentionShape,
    status: &mut DeviceBuffer<u32>,
) -> Result<()> {
    check_attention_buffers(stream, &input, output, shape)?;
    check_status(stream, status)?;
    let spans = attention_spans(stream, &input, shape)?;
    let maximum = validation_elements(input.query.len(), &spans, shape);
    check_blocks(attention_blocks(shape)?)?;
    launch_grid(stream, maximum)?;
    let (window, causal) = attention_mask(shape.mask());
    let args = ffi::DraftAttention {
        query: input.query.const_ptr(),
        spans,
        output: output.mut_ptr(),
        heads: shape.query_heads(),
        kv_heads: shape.kv_heads(),
        head_dim: shape.head_dim(),
        start: shape.query_start(),
        rows: shape.rows(),
        window,
        causal,
    };
    // SAFETY: All spans have checked physical extents. The backend checks
    // logical coverage before this call. Validation runs before output writes.
    check(
        unsafe { ffi::ie_launch_draft_attention(args, maximum, status.mut_ptr(), stream.raw()) },
        "launch draft block attention",
    )
}

fn check_attention_buffers(
    stream: &Stream,
    input: &BlockAttentionInputs<'_, DeviceBuffer<f32>>,
    output: &DeviceBuffer<f32>,
    shape: BlockAttentionShape,
) -> Result<()> {
    check_buffers(
        stream,
        &[
            (
                input.query,
                shape.query_layout().elements(),
                "draft attention query",
            ),
            (
                input.noise_keys,
                shape.noise_layout().elements(),
                "draft noise keys",
            ),
            (
                input.noise_values,
                shape.noise_layout().elements(),
                "draft noise values",
            ),
            (
                output,
                shape.query_layout().elements(),
                "draft attention output",
            ),
        ],
    )
}

fn attention_spans(
    stream: &Stream,
    input: &BlockAttentionInputs<'_, DeviceBuffer<f32>>,
    shape: BlockAttentionShape,
) -> Result<[ffi::DraftKvRows; 3]> {
    let empty = ffi::DraftKvRows {
        keys: std::ptr::null(),
        values: std::ptr::null(),
        start: 0,
        rows: 0,
        offset: 0,
    };
    let mut spans = [empty; 3];
    for (slot, span) in spans.iter_mut().zip(input.features.spans()) {
        if let Some(span) = span {
            *slot = feature_span(stream, span, shape)?;
        }
    }
    spans[2] = ffi::DraftKvRows {
        keys: input.noise_keys.const_ptr(),
        values: input.noise_values.const_ptr(),
        start: shape.query_start(),
        rows: shape.rows(),
        offset: 0,
    };
    Ok(spans)
}

fn feature_span(
    stream: &Stream,
    span: DraftKvSpan<'_, DeviceBuffer<f32>>,
    shape: BlockAttentionShape,
) -> Result<ffi::DraftKvRows> {
    let range = span.range();
    let elements = checked_product(range.capacity(), shape.kv_width(), "draft feature elements")?;
    check_buffers(
        stream,
        &[
            (span.keys(), elements, "draft feature keys"),
            (span.values(), elements, "draft feature values"),
        ],
    )?;
    Ok(ffi::DraftKvRows {
        keys: span.keys().const_ptr(),
        values: span.values().const_ptr(),
        start: range.start(),
        rows: range.rows(),
        offset: range.offset(),
    })
}

fn validation_elements(
    query: usize,
    spans: &[ffi::DraftKvRows; 3],
    shape: BlockAttentionShape,
) -> usize {
    spans.iter().fold(query, |maximum, span| {
        maximum.max(span.rows * shape.kv_width())
    })
}

fn attention_mask(mask: BlockAttentionMask) -> (usize, i32) {
    match mask {
        BlockAttentionMask::Full { causal } => (0, i32::from(causal)),
        BlockAttentionMask::Sliding { causal, window } => (window.get(), i32::from(causal)),
    }
}

fn attention_blocks(shape: BlockAttentionShape) -> Result<usize> {
    let heads = checked_product(shape.rows(), shape.query_heads(), "draft attention rows")?;
    checked_product(
        heads,
        shape.head_dim().div_ceil(256),
        "draft attention blocks",
    )
}

fn launch_grid(stream: &Stream, elements: usize) -> Result<()> {
    crate::shape::validate_element_grid(elements, "draft activation elements")?;
    activate_device(stream.device)
}

fn check_blocks(blocks: usize) -> Result<()> {
    if blocks > i32::MAX as usize {
        return Err(Error::TooLarge {
            field: "draft kernel blocks",
            value: blocks,
            maximum: i32::MAX as usize,
        });
    }
    Ok(())
}

fn minimum_len(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual < expected {
        return Err(Error::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}
