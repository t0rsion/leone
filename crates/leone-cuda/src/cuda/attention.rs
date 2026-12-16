use super::*;

/// Head dimension covered by the fused attention q8_1 epilogue.
///
/// Another head dimension runs attention without the epilogue. The caller
/// must not treat the scratch as a prepared GEMV input.
pub const PREPARED_ATTENTION_HEAD_DIM: usize = 128;

/// Device scratch for partial online-softmax states.
#[derive(Debug)]
pub struct AttentionScratch {
    partial_max: DeviceBuffer<f32>,
    partial_sum: DeviceBuffer<f32>,
    partial_output: DeviceBuffer<f32>,
    shape: AttentionShape,
    positions: usize,
}

impl AttentionScratch {
    pub(crate) fn required_bytes(shape: AttentionShape, positions: usize) -> Result<usize> {
        validate_verifier_positions(positions)?;
        let rows = checked_product(
            shape.partial_rows()?,
            positions,
            "verifier attention partial rows",
        )?;
        checked_product3(
            rows,
            shape.head_dim() + 2,
            std::mem::size_of::<f32>(),
            "verifier attention scratch bytes",
        )
    }

    pub(crate) fn graph_owners(&self) -> [DeviceAllocationKeepalive; 3] {
        [
            self.partial_max.keepalive(),
            self.partial_sum.keepalive(),
            self.partial_output.keepalive(),
        ]
    }

    /// Allocates one partial state per 192-position tile, capped at 64 splits.
    pub fn new(context: &Context, shape: AttentionShape) -> Result<Self> {
        Self::new_multi(context, shape, 1)
    }

    /// Allocates independent partial states for consecutive verifier queries.
    pub fn new_multi(context: &Context, shape: AttentionShape, positions: usize) -> Result<Self> {
        let partial_rows = checked_product(
            shape.partial_rows()?,
            positions,
            "verifier attention partial rows",
        )?;
        let partial_elements = checked_product(
            shape.partial_elements()?,
            positions,
            "verifier attention partial elements",
        )?;
        Ok(Self {
            partial_max: context.alloc_class(partial_rows, MemoryClass::BackendScratch)?,
            partial_sum: context.alloc_class(partial_rows, MemoryClass::BackendScratch)?,
            partial_output: context.alloc_class(partial_elements, MemoryClass::BackendScratch)?,
            shape,
            positions,
        })
    }
}

/// Shared key and value caches with one storage format.
pub enum KvCacheRef<'a> {
    F32(&'a DeviceBuffer<f32>, &'a DeviceBuffer<f32>),
    F16(&'a DeviceBuffer<u16>, &'a DeviceBuffer<u16>),
    Q8(&'a DeviceBuffer<u8>, &'a DeviceBuffer<u8>),
}

type AttentionLaunch<Cache, Offset> = unsafe extern "C" fn(
    *const f32,
    *const Cache,
    *const Cache,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut u32,
    usize,
    usize,
    usize,
    usize,
    Offset,
    *mut c_void,
) -> i32;

struct AttentionKernels<Cache> {
    host: AttentionLaunch<Cache, usize>,
    device: AttentionLaunch<Cache, *const u32>,
    layout: KvCacheLayout,
    host_operation: &'static str,
    device_operation: &'static str,
}

const ATTENTION_F32: AttentionKernels<f32> = AttentionKernels {
    host: ffi::ie_launch_attention_decode,
    device: ffi::ie_launch_attention_decode_device_position,
    layout: KvCacheLayout::Dense,
    host_operation: "launch decode attention",
    device_operation: "launch device-position decode attention",
};
const ATTENTION_F16: AttentionKernels<u16> = AttentionKernels {
    host: ffi::ie_launch_attention_decode_f16,
    device: ffi::ie_launch_attention_decode_f16_device_position,
    layout: KvCacheLayout::Dense,
    host_operation: "launch f16 decode attention",
    device_operation: "launch device-position f16 decode attention",
};
const ATTENTION_Q8: AttentionKernels<u8> = AttentionKernels {
    host: ffi::ie_launch_attention_decode_q8,
    device: ffi::ie_launch_attention_decode_q8_device_position,
    layout: KvCacheLayout::Q8,
    host_operation: "launch q8 decode attention",
    device_operation: "launch device-position q8 decode attention",
};

/// Runs batch-1 GQA decode attention over one contiguous KV cache pair.
///
/// Position is zero-based and stays below `shape.max_context()`. A host
/// position becomes the context length `position + 1`. A device position
/// remains on the ordered stream. Q8 head dimensions are divisible by 32.
/// The caller supplies attention scratch and optional q8_1 output scratch.
/// Split boundaries depend only on the shape and KV format. SM count and occupancy do not
/// change the reduction order.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    cache: KvCacheRef<'_>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
) -> Result<()> {
    match cache {
        KvCacheRef::F32(keys, values) => attention_decode_checked(
            stream,
            query,
            (keys, values),
            output,
            scratch,
            prepared_output,
            shape,
            position,
            &ATTENTION_F32,
        ),
        KvCacheRef::F16(keys, values) => attention_decode_checked(
            stream,
            query,
            (keys, values),
            output,
            scratch,
            prepared_output,
            shape,
            position,
            &ATTENTION_F16,
        ),
        KvCacheRef::Q8(keys, values) => attention_decode_checked(
            stream,
            query,
            (keys, values),
            output,
            scratch,
            prepared_output,
            shape,
            position,
            &ATTENTION_Q8,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_decode_checked<Cache: DeviceCopy>(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    cache: (&DeviceBuffer<Cache>, &DeviceBuffer<Cache>),
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
    kernels: &AttentionKernels<Cache>,
) -> Result<()> {
    check_attention_buffers(stream, query, cache, output, scratch, shape, kernels.layout)?;
    let (quantized_output, quantized_sums) = attention_q8_outputs(stream, prepared_output, shape)?;
    activate_device(stream.device)?;
    let (code, operation) = match position {
        Position::Host(position) => {
            let context_length = checked_attention_context_length(shape, position)?;
            // SAFETY: All buffers match the checked layout and stream device.
            // The typed launch reads exactly the bounded live context.
            let code = unsafe {
                (kernels.host)(
                    query.const_ptr(),
                    cache.0.const_ptr(),
                    cache.1.const_ptr(),
                    output.mut_ptr(),
                    scratch.partial_max.mut_ptr(),
                    scratch.partial_sum.mut_ptr(),
                    scratch.partial_output.mut_ptr(),
                    quantized_output,
                    quantized_sums,
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    context_length,
                    stream.raw(),
                )
            };
            (code, kernels.host_operation)
        }
        Position::Device(position) => {
            exact_len("attention position", 1, position.len())?;
            same_device(stream.device, position.device)?;
            // SAFETY: All buffers match the checked layout and stream device.
            // The runtime keeps the live device position below max_context.
            let code = unsafe {
                (kernels.device)(
                    query.const_ptr(),
                    cache.0.const_ptr(),
                    cache.1.const_ptr(),
                    output.mut_ptr(),
                    scratch.partial_max.mut_ptr(),
                    scratch.partial_sum.mut_ptr(),
                    scratch.partial_output.mut_ptr(),
                    quantized_output,
                    quantized_sums,
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    position.const_ptr(),
                    stream.raw(),
                )
            };
            (code, kernels.device_operation)
        }
    };
    check(code, operation)
}

fn checked_attention_context_length(shape: AttentionShape, position: usize) -> Result<usize> {
    let context_length = position.checked_add(1).ok_or(Error::SizeOverflow {
        field: "attention context length",
    })?;
    if context_length > shape.max_context() {
        return Err(Error::ContextLength {
            context_length,
            max_context: shape.max_context(),
        });
    }
    Ok(context_length)
}

fn check_attention_buffers<Cache: DeviceCopy>(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    cache: (&DeviceBuffer<Cache>, &DeviceBuffer<Cache>),
    output: &DeviceBuffer<f32>,
    scratch: &AttentionScratch,
    shape: AttentionShape,
    layout: KvCacheLayout,
) -> Result<()> {
    if scratch.shape != shape {
        return Err(Error::SizeMismatch {
            name: "attention scratch query elements",
            expected: shape.query_elements(),
            actual: scratch.shape.query_elements(),
        });
    }
    exact_len("attention query", shape.query_elements(), query.len())?;
    let (elements, key_name, value_name) = match layout {
        KvCacheLayout::Dense => (
            shape.cache_elements(),
            "attention key cache",
            "attention value cache",
        ),
        KvCacheLayout::Q8 => (
            checked_q8_cache_bytes(shape)?,
            "q8 attention key cache",
            "q8 attention value cache",
        ),
    };
    exact_len(key_name, elements, cache.0.len())?;
    exact_len(value_name, elements, cache.1.len())?;
    exact_len("attention output", shape.query_elements(), output.len())?;
    same_devices(
        stream.device,
        &[
            query.device,
            cache.0.device,
            cache.1.device,
            output.device,
            scratch.partial_max.device,
            scratch.partial_sum.device,
            scratch.partial_output.device,
        ],
    )
}

fn check_attention_spans(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    scratch: &AttentionScratch,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
) -> Result<()> {
    if scratch.shape != shape {
        return Err(Error::SizeMismatch {
            name: "span attention scratch query elements",
            expected: shape.query_elements(),
            actual: scratch.shape.query_elements(),
        });
    }
    if spans.is_empty() {
        return Err(Error::Zero {
            field: "span attention descriptors",
        });
    }
    exact_len("span attention query", shape.query_elements(), query.len())?;
    exact_len(
        "span attention output",
        shape.query_elements(),
        output.len(),
    )?;
    same_devices(
        stream.device,
        &[
            query.device,
            output.device,
            scratch.partial_max.device,
            scratch.partial_sum.device,
            scratch.partial_output.device,
            spans.device,
        ],
    )
}

/// Launches native FP16 KV attention for rows grouped by shared spans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode_batch_spans_f16(
    stream: &Stream,
    rows: &DeviceBuffer<BatchDecodeRow>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    row_ids: &DeviceBuffer<u32>,
    groups: &DeviceBuffer<BatchDecodeGroup>,
    shape: AttentionShape,
    tile_tokens: usize,
    fixed_reduction: bool,
) -> Result<()> {
    if rows.is_empty() {
        return Err(Error::Zero {
            field: "batch attention rows",
        });
    }
    if groups.is_empty() {
        return Err(Error::Zero {
            field: "batch attention groups",
        });
    }
    if spans.is_empty() || row_ids.is_empty() {
        return Err(Error::Zero {
            field: "batch attention descriptors",
        });
    }
    if !(1..=32).contains(&tile_tokens) {
        return Err(Error::SizeMismatch {
            name: "batch attention tile tokens",
            expected: 32,
            actual: tile_tokens,
        });
    }
    if shape.head_dim() > 128 {
        return Err(Error::SizeMismatch {
            name: "batch attention head dimension",
            expected: 128,
            actual: shape.head_dim(),
        });
    }
    same_devices(
        stream.device,
        &[rows.device, spans.device, row_ids.device, groups.device],
    )?;
    activate_device(stream.device)?;
    check(
        unsafe {
            ffi::ie_launch_attention_decode_batch_spans_f16(
                rows.const_ptr(),
                rows.len(),
                spans.const_ptr(),
                spans.len(),
                row_ids.const_ptr(),
                row_ids.len(),
                groups.const_ptr(),
                groups.len(),
                shape.n_head(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                tile_tokens,
                i32::from(fixed_reduction),
                stream.raw(),
            )
        },
        "launch batched span FP16 decode attention",
    )
}

pub(crate) fn validate_device_position(
    stream: &Stream,
    position: &DeviceBuffer<u32>,
    max_context: usize,
    mapped_tokens: usize,
    error: &mut DeviceBuffer<u32>,
) -> Result<()> {
    exact_len("span attention position", 1, position.len())?;
    exact_len("span attention error state", SPAN_ERROR_WORDS, error.len())?;
    same_devices(stream.device, &[position.device, error.device])?;
    activate_device(stream.device)?;
    check(
        unsafe {
            ffi::ie_validate_device_position(
                position.const_ptr(),
                max_context,
                mapped_tokens,
                error.mut_ptr(),
                stream.raw(),
            )
        },
        "validate device-position span attention",
    )
}

pub(crate) fn validate_device_span_position(
    stream: &Stream,
    position: &DeviceBuffer<u32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    max_context: usize,
    error: &mut DeviceBuffer<u32>,
) -> Result<()> {
    exact_len("span append position", 1, position.len())?;
    exact_len("span append target descriptors", 1, target.len())?;
    exact_len("span attention error state", SPAN_ERROR_WORDS, error.len())?;
    same_devices(
        stream.device,
        &[position.device, target.device, error.device],
    )?;
    activate_device(stream.device)?;
    check(
        unsafe {
            ffi::ie_validate_device_span_position(
                position.const_ptr(),
                target.const_ptr(),
                max_context,
                error.mut_ptr(),
                stream.raw(),
            )
        },
        "validate device-position KV span",
    )
}

type SpanAttentionLaunch<Offset> = unsafe extern "C" fn(
    *const f32,
    *const KvSpanDescriptor,
    usize,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut u32,
    usize,
    usize,
    usize,
    usize,
    Offset,
    *mut c_void,
) -> i32;

struct SpanAttentionKernels {
    host: (SpanAttentionLaunch<usize>, &'static str),
    device: (SpanAttentionLaunch<*const u32>, &'static str),
}

fn span_attention_kernels(storage: leone::BufferStorage) -> SpanAttentionKernels {
    match storage {
        leone::BufferStorage::F32 => SpanAttentionKernels {
            host: (
                ffi::ie_launch_attention_decode_spans,
                "launch span decode attention",
            ),
            device: (
                ffi::ie_launch_attention_decode_spans_device_position,
                "launch device-position span decode attention",
            ),
        },
        leone::BufferStorage::F16 => SpanAttentionKernels {
            host: (
                ffi::ie_launch_attention_decode_spans_f16,
                "launch span f16 decode attention",
            ),
            device: (
                ffi::ie_launch_attention_decode_spans_f16_device_position,
                "launch device-position span f16 decode attention",
            ),
        },
        leone::BufferStorage::Q8Kv => SpanAttentionKernels {
            host: (
                ffi::ie_launch_attention_decode_spans_q8,
                "launch span q8 decode attention",
            ),
            device: (
                ffi::ie_launch_attention_decode_spans_q8_device_position,
                "launch device-position span q8 decode attention",
            ),
        },
        _ => unreachable!("span attention storage is checked before launch"),
    }
}

pub(crate) enum SpanAttentionPosition<'a> {
    Host {
        context_length: usize,
    },
    Device {
        position: &'a DeviceBuffer<u32>,
        mapped_tokens: usize,
        error: &'a mut DeviceBuffer<u32>,
    },
}

struct SpanAttentionArgs<'a> {
    stream: &'a Stream,
    query: &'a DeviceBuffer<f32>,
    spans: &'a DeviceBuffer<KvSpanDescriptor>,
    output: &'a mut DeviceBuffer<f32>,
    scratch: &'a mut AttentionScratch,
    prepared_output: Option<&'a mut GemvScratch>,
    shape: AttentionShape,
}

/// Runs scalar decode attention over retained KV spans of one storage format.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode_spans(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    storage: leone::BufferStorage,
    position: SpanAttentionPosition<'_>,
) -> Result<()> {
    let kernels = span_attention_kernels(storage);
    if let SpanAttentionPosition::Host { context_length } = position {
        if !(1..=shape.max_context()).contains(&context_length) {
            return Err(Error::ContextLength {
                context_length,
                max_context: shape.max_context(),
            });
        }
    }
    check_attention_spans(stream, query, output, scratch, spans, shape)?;
    let args = SpanAttentionArgs {
        stream,
        query,
        spans,
        output,
        scratch,
        prepared_output,
        shape,
    };
    match position {
        SpanAttentionPosition::Host { context_length } => {
            launch_span_attention(args, context_length, kernels.host)
        }
        SpanAttentionPosition::Device {
            position,
            mapped_tokens,
            error,
        } => {
            validate_device_position(stream, position, shape.max_context(), mapped_tokens, error)?;
            launch_span_attention(args, position.const_ptr(), kernels.device)
        }
    }
}

fn launch_span_attention<Offset>(
    args: SpanAttentionArgs<'_>,
    offset: Offset,
    (launch, operation): (SpanAttentionLaunch<Offset>, &'static str),
) -> Result<()> {
    let SpanAttentionArgs {
        stream,
        query,
        spans,
        output,
        scratch,
        prepared_output,
        shape,
    } = args;
    let (quantized_output, quantized_sums) = attention_q8_outputs(stream, prepared_output, shape)?;
    activate_device(stream.device)?;
    // SAFETY: The retained descriptors match the selected KV layout, and the
    // checked query, output, and scratch share the stream device. Host context
    // length is bounded by the mapped prefix. Device position uses a checked
    // scalar buffer, and the kernel bounds its reads by the descriptor table.
    check(
        unsafe {
            launch(
                query.const_ptr(),
                spans.const_ptr(),
                spans.len(),
                output.mut_ptr(),
                scratch.partial_max.mut_ptr(),
                scratch.partial_sum.mut_ptr(),
                scratch.partial_output.mut_ptr(),
                quantized_output,
                quantized_sums,
                shape.n_head(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                offset,
                stream.raw(),
            )
        },
        operation,
    )
}

pub(crate) enum VerifierStorage {
    F32,
    F16,
}

pub(crate) enum VerifierCache<'a> {
    F32(&'a DeviceBuffer<f32>, &'a DeviceBuffer<f32>),
    F16(&'a DeviceBuffer<u16>, &'a DeviceBuffer<u16>),
    Spans(&'a DeviceBuffer<KvSpanDescriptor>, VerifierStorage),
}

/// Runs decode-identical attention for consecutive verifier queries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_attention(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    cache: VerifierCache<'_>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<()> {
    match cache {
        VerifierCache::F32(keys, values) => verify_attention_inner(
            stream,
            query,
            keys,
            values,
            output,
            scratch,
            prepared_output,
            shape,
            start_position,
            positions,
            ffi::ie_launch_verify_attention,
        ),
        VerifierCache::F16(keys, values) => verify_attention_inner(
            stream,
            query,
            keys,
            values,
            output,
            scratch,
            prepared_output,
            shape,
            start_position,
            positions,
            ffi::ie_launch_verify_attention_f16,
        ),
        VerifierCache::Spans(spans, storage) => verify_attention_spans_inner(
            stream,
            query,
            spans,
            output,
            scratch,
            prepared_output,
            shape,
            start_position,
            positions,
            match storage {
                VerifierStorage::F32 => ffi::ie_launch_verify_attention_spans,
                VerifierStorage::F16 => ffi::ie_launch_verify_attention_spans_f16,
            },
        ),
    }
}

type VerifySpanAttentionLaunch = unsafe extern "C" fn(
    *const f32,
    *const KvSpanDescriptor,
    usize,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut u32,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    *mut c_void,
) -> i32;

#[allow(clippy::too_many_arguments)]
fn verify_attention_spans_inner(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
    launch: VerifySpanAttentionLaunch,
) -> Result<()> {
    validate_verify_attention_spans(
        stream,
        query,
        spans,
        output,
        scratch,
        shape,
        start_position,
        positions,
    )?;
    let (quantized_output, quantized_sums) =
        attention_q8_outputs_multi(stream, prepared_output, shape, positions)?;
    activate_device(stream.device)?;
    // SAFETY: The retained spans cover the requested positions. Each
    // checked query has a distinct output and scratch range.
    check(
        unsafe {
            launch(
                query.const_ptr(),
                spans.const_ptr(),
                spans.len(),
                output.mut_ptr(),
                scratch.partial_max.mut_ptr(),
                scratch.partial_sum.mut_ptr(),
                scratch.partial_output.mut_ptr(),
                quantized_output,
                quantized_sums,
                shape.n_head(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                start_position,
                positions,
                stream.raw(),
            )
        },
        "launch span verifier attention",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_verify_attention_spans(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &DeviceBuffer<f32>,
    scratch: &AttentionScratch,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<()> {
    let query_elements = checked_product(
        shape.query_elements(),
        positions,
        "span verifier attention elements",
    )?;
    if spans.is_empty() {
        return Err(Error::Zero {
            field: "verifier KV span descriptors",
        });
    }
    exact_len("span verifier attention query", query_elements, query.len())?;
    exact_len(
        "span verifier attention output",
        query_elements,
        output.len(),
    )?;
    validate_verify_attention_position(shape, start_position, positions)?;
    if scratch.shape != shape || scratch.positions != positions {
        return Err(Error::SizeMismatch {
            name: "span verifier attention scratch query elements",
            expected: query_elements,
            actual: scratch.shape.query_elements() * scratch.positions,
        });
    }
    same_devices(
        stream.device,
        &[
            query.device,
            spans.device,
            output.device,
            scratch.partial_max.device,
            scratch.partial_sum.device,
            scratch.partial_output.device,
        ],
    )
}

type VerifyAttentionLaunch<Cache> = unsafe extern "C" fn(
    *const f32,
    *const Cache,
    *const Cache,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut u32,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    *mut c_void,
) -> i32;

#[allow(clippy::too_many_arguments)]
fn verify_attention_inner<Cache: DeviceCopy>(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<Cache>,
    value_cache: &DeviceBuffer<Cache>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
    launch: VerifyAttentionLaunch<Cache>,
) -> Result<()> {
    validate_verify_attention(
        stream,
        query,
        key_cache,
        value_cache,
        output,
        scratch,
        shape,
        start_position,
        positions,
    )?;
    let (quantized_output, quantized_sums) =
        attention_q8_outputs_multi(stream, prepared_output, shape, positions)?;
    activate_device(stream.device)?;
    // SAFETY: Each query position has a distinct checked scratch range. The
    // launch reads and writes only the buffers and ranges validated above.
    check(
        unsafe {
            launch(
                query.const_ptr(),
                key_cache.const_ptr(),
                value_cache.const_ptr(),
                output.mut_ptr(),
                scratch.partial_max.mut_ptr(),
                scratch.partial_sum.mut_ptr(),
                scratch.partial_output.mut_ptr(),
                quantized_output,
                quantized_sums,
                shape.n_head(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                start_position,
                positions,
                stream.raw(),
            )
        },
        "launch verifier attention",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_verify_attention<Cache: DeviceCopy>(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<Cache>,
    value_cache: &DeviceBuffer<Cache>,
    output: &DeviceBuffer<f32>,
    scratch: &AttentionScratch,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<usize> {
    let query_elements = checked_product(
        shape.query_elements(),
        positions,
        "verifier attention elements",
    )?;
    validate_verify_attention_lengths(
        query,
        key_cache,
        value_cache,
        output,
        query_elements,
        shape.cache_elements(),
    )?;
    validate_verify_attention_position(shape, start_position, positions)?;
    if scratch.shape != shape || scratch.positions != positions {
        return Err(Error::SizeMismatch {
            name: "verifier attention scratch query elements",
            expected: query_elements,
            actual: scratch.shape.query_elements() * scratch.positions,
        });
    }
    same_devices(
        stream.device,
        &[
            query.device,
            key_cache.device,
            value_cache.device,
            output.device,
            scratch.partial_max.device,
            scratch.partial_sum.device,
            scratch.partial_output.device,
        ],
    )?;
    Ok(query_elements)
}

fn validate_verify_attention_lengths<Cache: DeviceCopy>(
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<Cache>,
    value_cache: &DeviceBuffer<Cache>,
    output: &DeviceBuffer<f32>,
    query_elements: usize,
    cache_elements: usize,
) -> Result<()> {
    exact_len("verifier attention query", query_elements, query.len())?;
    exact_len("verifier attention output", query_elements, output.len())?;
    exact_len(
        "verifier attention key cache",
        cache_elements,
        key_cache.len(),
    )?;
    exact_len(
        "verifier attention value cache",
        cache_elements,
        value_cache.len(),
    )
}

fn validate_verify_attention_position(
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<()> {
    if start_position
        .checked_add(positions)
        .ok_or(Error::SizeOverflow {
            field: "verifier attention end position",
        })?
        > shape.max_context()
    {
        return Err(Error::ContextLength {
            context_length: start_position + positions,
            max_context: shape.max_context(),
        });
    }
    Ok(())
}

fn attention_q8_outputs_multi(
    stream: &Stream,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
    positions: usize,
) -> Result<(*mut u8, *mut u32)> {
    let Some(scratch) = prepared_output else {
        return Ok((ptr::null_mut(), ptr::null_mut()));
    };
    if shape.head_dim() != PREPARED_ATTENTION_HEAD_DIM {
        return Err(Error::SizeMismatch {
            name: "prepared verifier attention head dimension",
            expected: PREPARED_ATTENTION_HEAD_DIM,
            actual: shape.head_dim(),
        });
    }
    if scratch.columns != shape.query_elements() {
        return Err(Error::SizeMismatch {
            name: "prepared verifier attention q8_1 columns",
            expected: shape.query_elements(),
            actual: scratch.columns,
        });
    }
    let blocks = checked_product(
        shape.query_elements() / Q8_1_BLOCK_ELEMENTS,
        positions,
        "prepared verifier attention q8_1 blocks",
    )?;
    exact_len(
        "prepared verifier attention q8_1 bytes",
        checked_product(
            blocks,
            Q8_1_BLOCK_BYTES,
            "prepared verifier attention q8_1 bytes",
        )?,
        scratch.quantized_input.len(),
    )?;
    exact_len(
        "prepared verifier attention q8_1 sums",
        blocks,
        scratch.quantized_sums.len(),
    )?;
    same_devices(
        stream.device,
        &[
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    Ok((
        scratch.quantized_input.mut_ptr(),
        scratch.quantized_sums.mut_ptr().cast(),
    ))
}

pub(crate) fn verifier_attention_prepares_output(shape: AttentionShape) -> bool {
    shape.head_dim() == PREPARED_ATTENTION_HEAD_DIM
        && shape.query_elements().is_multiple_of(Q8_1_BLOCK_ELEMENTS)
}

fn attention_q8_outputs(
    stream: &Stream,
    prepared_output: Option<&mut GemvScratch>,
    shape: AttentionShape,
) -> Result<(*mut u8, *mut u32)> {
    let Some(scratch) = prepared_output else {
        return Ok((ptr::null_mut(), ptr::null_mut()));
    };
    if shape.head_dim() != PREPARED_ATTENTION_HEAD_DIM {
        return Err(Error::SizeMismatch {
            name: "prepared attention head dimension",
            expected: PREPARED_ATTENTION_HEAD_DIM,
            actual: shape.head_dim(),
        });
    }
    if scratch.columns != shape.query_elements() {
        return Err(Error::SizeMismatch {
            name: "prepared attention q8_1 columns",
            expected: shape.query_elements(),
            actual: scratch.columns,
        });
    }
    same_devices(
        stream.device,
        &[
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    Ok((
        scratch.quantized_input.mut_ptr(),
        scratch.quantized_sums.mut_ptr(),
    ))
}
