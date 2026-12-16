use super::*;
use leone::BufferStorage;
use std::ffi::c_int;

/// Appends one token-major position block to FP32 KV storage.
#[allow(clippy::too_many_arguments)]
pub fn kv_append_chunk(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<f32>,
    value_cache: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<()> {
    check_prefill_kv(
        stream,
        key,
        value,
        key_cache,
        value_cache,
        shape,
        start_position,
        tokens,
        shape.cache_elements(),
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked source block and head-major cache cover the launch.
    check(
        unsafe {
            ffi::ie_launch_kv_append_chunk(
                key.const_ptr(),
                value.const_ptr(),
                key_cache.mut_ptr(),
                value_cache.mut_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                start_position,
                tokens,
                stream.raw(),
            )
        },
        "launch prefill FP32 KV append",
    )
}

/// Appends one token-major position block to FP16 KV storage.
#[allow(clippy::too_many_arguments)]
pub fn kv_append_chunk_f16(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<u16>,
    value_cache: &mut DeviceBuffer<u16>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<()> {
    check_prefill_kv(
        stream,
        key,
        value,
        key_cache,
        value_cache,
        shape,
        start_position,
        tokens,
        shape.cache_elements(),
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked source block and FP16 cache cover the launch.
    check(
        unsafe {
            ffi::ie_launch_kv_append_chunk_f16(
                key.const_ptr(),
                value.const_ptr(),
                key_cache.mut_ptr(),
                value_cache.mut_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                start_position,
                tokens,
                stream.raw(),
            )
        },
        "launch prefill FP16 KV append",
    )
}

/// Appends one token-major position block to `q8` KV storage.
#[allow(clippy::too_many_arguments)]
pub fn kv_append_chunk_q8(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<u8>,
    value_cache: &mut DeviceBuffer<u8>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<()> {
    let cache_bytes =
        checked_product(shape.cache_elements() / 32, 34, "q8 prefill KV cache bytes")?;
    check_prefill_kv(
        stream,
        key,
        value,
        key_cache,
        value_cache,
        shape,
        start_position,
        tokens,
        cache_bytes,
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked token-major inputs and q8 cache cover every warp.
    check(
        unsafe {
            ffi::ie_launch_kv_append_chunk_q8(
                key.const_ptr(),
                value.const_ptr(),
                key_cache.mut_ptr(),
                value_cache.mut_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                shape.max_context(),
                start_position,
                tokens,
                stream.raw(),
            )
        },
        "launch prefill q8 KV append",
    )
}

#[allow(clippy::too_many_arguments)]
fn check_prefill_kv<T: DeviceCopy>(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<T>,
    value_cache: &DeviceBuffer<T>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    cache_elements: usize,
) -> Result<()> {
    let end = start_position
        .checked_add(tokens)
        .ok_or(Error::SizeOverflow {
            field: "prefill KV end position",
        })?;
    if end > shape.max_context() {
        return Err(Error::ContextLength {
            context_length: end,
            max_context: shape.max_context(),
        });
    }
    let block_elements = checked_product(
        tokens,
        shape.projected_kv_elements()?,
        "prefill projected KV elements",
    )?;
    exact_len("prefill projected key", block_elements, key.len())?;
    exact_len("prefill projected value", block_elements, value.len())?;
    exact_len("prefill key cache", cache_elements, key_cache.len())?;
    exact_len("prefill value cache", cache_elements, value_cache.len())?;
    same_devices(
        stream.device,
        &[
            key.device,
            value.device,
            key_cache.device,
            value_cache.device,
        ],
    )
}

pub(super) fn check_span_target(
    stream: &Stream,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
) -> Result<()> {
    exact_len("KV append target descriptors", 1, target.len())?;
    if shape.n_head_kv() == 0 || shape.head_dim() == 0 {
        return Err(Error::Zero {
            field: "KV append shape",
        });
    }
    same_device(stream.device, target.device)
}

fn check_span_source(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
) -> Result<()> {
    check_span_target(stream, target, shape)?;
    let elements = shape.projected_kv_elements()?;
    exact_len("span projected key", elements, key.len())?;
    exact_len("span projected value", elements, value.len())?;
    same_devices(stream.device, &[key.device, value.device, target.device])
}

type KvSpanAppend = unsafe extern "C" fn(
    key: *const f32,
    value: *const f32,
    target: *const KvSpanDescriptor,
    n_head_kv: usize,
    head_dim: usize,
    position: usize,
    stream: *mut c_void,
) -> c_int;

type KvSpanAppendAtDevicePosition = unsafe extern "C" fn(
    key: *const f32,
    value: *const f32,
    target: *const KvSpanDescriptor,
    n_head_kv: usize,
    head_dim: usize,
    position: *const u32,
    stream: *mut c_void,
) -> c_int;

/// Appends one projected row into a checked KV write span.
pub(crate) fn kv_append_span(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
    storage: BufferStorage,
    position: usize,
) -> Result<()> {
    let (launch, operation): (KvSpanAppend, _) = match storage {
        BufferStorage::F32 => (ffi::ie_launch_kv_append_span, "launch span KV append"),
        BufferStorage::F16 => (
            ffi::ie_launch_kv_append_span_f16,
            "launch span FP16 KV append",
        ),
        BufferStorage::Q8Kv => (ffi::ie_launch_kv_append_span_q8, "launch span q8 KV append"),
        _ => unreachable!("KV span storage is checked"),
    };
    check_span_source(stream, key, value, target, shape)?;
    activate_device(stream.device)?;
    // SAFETY: The checked buffers cover both projected rows. The retained table
    // holds the write span for the selected storage.
    check(
        unsafe {
            launch(
                key.const_ptr(),
                value.const_ptr(),
                target.const_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                position,
                stream.raw(),
            )
        },
        operation,
    )
}

/// Appends one projected row into a checked KV write span at a device position.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_append_span_device_position(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
    storage: BufferStorage,
    position: &DeviceBuffer<u32>,
    error: &mut DeviceBuffer<u32>,
) -> Result<()> {
    let (launch, operation): (KvSpanAppendAtDevicePosition, _) = match storage {
        BufferStorage::F32 => (
            ffi::ie_launch_kv_append_span_device_position,
            "launch device-position span KV append",
        ),
        BufferStorage::F16 => (
            ffi::ie_launch_kv_append_span_f16_device_position,
            "launch device-position span FP16 KV append",
        ),
        BufferStorage::Q8Kv => (
            ffi::ie_launch_kv_append_span_q8_device_position,
            "launch device-position span q8 KV append",
        ),
        _ => unreachable!("KV span storage is checked"),
    };
    check_span_source(stream, key, value, target, shape)?;
    exact_len("span KV append position", 1, position.len())?;
    same_device(stream.device, position.device)?;
    validate_device_span_position(stream, position, target, shape.max_context(), error)?;
    activate_device(stream.device)?;
    // SAFETY: The checked buffers cover both projected rows and the position.
    // The retained write span uses the selected storage.
    check(
        unsafe {
            launch(
                key.const_ptr(),
                value.const_ptr(),
                target.const_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                position.const_ptr(),
                stream.raw(),
            )
        },
        operation,
    )
}

fn check_span_chunk_source(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
    tokens: usize,
) -> Result<()> {
    if tokens == 0 {
        return Err(Error::Zero {
            field: "span chunk tokens",
        });
    }
    check_span_target(stream, target, shape)?;
    let elements = checked_product(
        tokens,
        shape.projected_kv_elements()?,
        "span projected KV elements",
    )?;
    exact_len("span chunk projected key", elements, key.len())?;
    exact_len("span chunk projected value", elements, value.len())?;
    same_devices(stream.device, &[key.device, value.device, target.device])
}

type KvSpanChunkAppend = unsafe extern "C" fn(
    key: *const f32,
    value: *const f32,
    target: *const KvSpanDescriptor,
    n_head_kv: usize,
    head_dim: usize,
    start_position: usize,
    tokens: usize,
    stream: *mut c_void,
) -> c_int;

/// Appends a block of token rows into a checked KV write span.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_append_chunk_span(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    shape: AttentionShape,
    storage: BufferStorage,
    start_position: usize,
    tokens: usize,
) -> Result<()> {
    let (launch, operation): (KvSpanChunkAppend, _) = match storage {
        BufferStorage::F32 => (
            ffi::ie_launch_kv_append_chunk_span,
            "launch span prefill FP32 KV append",
        ),
        BufferStorage::F16 => (
            ffi::ie_launch_kv_append_chunk_span_f16,
            "launch span prefill FP16 KV append",
        ),
        BufferStorage::Q8Kv => (
            ffi::ie_launch_kv_append_chunk_span_q8,
            "launch span prefill q8 KV append",
        ),
        _ => unreachable!("KV span storage is checked"),
    };
    check_span_chunk_source(stream, key, value, target, shape, tokens)?;
    activate_device(stream.device)?;
    // SAFETY: The checked buffers cover the token block. The retained write
    // span uses the selected storage and the caller checks the position range.
    check(
        unsafe {
            launch(
                key.const_ptr(),
                value.const_ptr(),
                target.const_ptr(),
                shape.n_head_kv(),
                shape.head_dim(),
                start_position,
                tokens,
                stream.raw(),
            )
        },
        operation,
    )
}

/// Mutable key and value caches with one storage format.
pub enum KvCacheMut<'a> {
    F32(&'a mut DeviceBuffer<f32>, &'a mut DeviceBuffer<f32>),
    F16(&'a mut DeviceBuffer<u16>, &'a mut DeviceBuffer<u16>),
    Q8(&'a mut DeviceBuffer<u8>, &'a mut DeviceBuffer<u8>),
}

#[derive(Clone, Copy)]
pub(super) enum KvCacheLayout {
    Dense,
    Q8,
}

type KvAppendLaunch<Cache, Offset> = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *mut Cache,
    *mut Cache,
    usize,
    usize,
    usize,
    Offset,
    *mut c_void,
) -> i32;

struct KvAppendKernels<Cache> {
    host: KvAppendLaunch<Cache, usize>,
    device: KvAppendLaunch<Cache, *const u32>,
    layout: KvCacheLayout,
    host_operation: &'static str,
    device_operation: &'static str,
}

const KV_APPEND_F32: KvAppendKernels<f32> = KvAppendKernels {
    host: ffi::ie_launch_kv_append,
    device: ffi::ie_launch_kv_append_device_position,
    layout: KvCacheLayout::Dense,
    host_operation: "launch KV append",
    device_operation: "launch device-position KV append",
};
const KV_APPEND_F16: KvAppendKernels<u16> = KvAppendKernels {
    host: ffi::ie_launch_kv_append_f16,
    device: ffi::ie_launch_kv_append_f16_device_position,
    layout: KvCacheLayout::Dense,
    host_operation: "launch f16 KV append",
    device_operation: "launch device-position f16 KV append",
};
const KV_APPEND_Q8: KvAppendKernels<u8> = KvAppendKernels {
    host: ffi::ie_launch_kv_append_q8,
    device: ffi::ie_launch_kv_append_q8_device_position,
    layout: KvCacheLayout::Q8,
    host_operation: "launch q8 KV append",
    device_operation: "launch device-position q8 KV append",
};

/// Appends one projected KV row to a head-major cache pair.
///
/// F16 caches contain binary16 bits. Q8 caches contain q8_0 blocks and
/// require a head dimension divisible by 32.
/// A device position contains one `u32` and stays below `shape.max_context()`.
/// The launch does not read the position on the host or synchronize the stream.
pub fn kv_append(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    cache: KvCacheMut<'_>,
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
) -> Result<()> {
    match cache {
        KvCacheMut::F32(keys, values) => kv_append_checked(
            stream,
            key,
            value,
            (keys, values),
            shape,
            position,
            &KV_APPEND_F32,
        ),
        KvCacheMut::F16(keys, values) => kv_append_checked(
            stream,
            key,
            value,
            (keys, values),
            shape,
            position,
            &KV_APPEND_F16,
        ),
        KvCacheMut::Q8(keys, values) => kv_append_checked(
            stream,
            key,
            value,
            (keys, values),
            shape,
            position,
            &KV_APPEND_Q8,
        ),
    }
}

fn kv_append_checked<Cache: DeviceCopy>(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    cache: (&mut DeviceBuffer<Cache>, &mut DeviceBuffer<Cache>),
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
    kernels: &KvAppendKernels<Cache>,
) -> Result<()> {
    check_kv_append_position(stream, shape, position)?;
    check_kv_append_buffers(
        stream,
        key,
        value,
        (&*cache.0, &*cache.1),
        shape,
        kernels.layout,
    )?;
    activate_device(stream.device)?;
    let (key_cache, value_cache) = cache;
    let (code, operation) = match position {
        Position::Host(position) => {
            // SAFETY: Rows and caches match the checked layout. The typed
            // kernel pair uses these cache elements and a bounded host position.
            let code = unsafe {
                (kernels.host)(
                    key.const_ptr(),
                    value.const_ptr(),
                    key_cache.mut_ptr(),
                    value_cache.mut_ptr(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    position,
                    stream.raw(),
                )
            };
            (code, kernels.host_operation)
        }
        Position::Device(position) => {
            // SAFETY: All buffers have checked lengths and share the stream
            // device. The runtime keeps the live device position inside the cache.
            let code = unsafe {
                (kernels.device)(
                    key.const_ptr(),
                    value.const_ptr(),
                    key_cache.mut_ptr(),
                    value_cache.mut_ptr(),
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

fn check_kv_append_position(
    stream: &Stream,
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
) -> Result<()> {
    match position {
        Position::Host(position) if position < shape.max_context() => Ok(()),
        Position::Host(position) => Err(Error::ContextLength {
            context_length: position.checked_add(1).ok_or(Error::SizeOverflow {
                field: "KV position context length",
            })?,
            max_context: shape.max_context(),
        }),
        Position::Device(position) => {
            exact_len("KV position", 1, position.len())?;
            same_device(stream.device, position.device)
        }
    }
}

fn check_kv_append_buffers<Cache: DeviceCopy>(
    stream: &Stream,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    cache: (&DeviceBuffer<Cache>, &DeviceBuffer<Cache>),
    shape: AttentionShape,
    layout: KvCacheLayout,
) -> Result<()> {
    let projected = shape.projected_kv_elements()?;
    exact_len("projected key", projected, key.len())?;
    exact_len("projected value", projected, value.len())?;
    let (elements, key_name, value_name) = match layout {
        KvCacheLayout::Dense => (shape.cache_elements(), "key cache", "value cache"),
        KvCacheLayout::Q8 => (
            checked_q8_cache_bytes(shape)?,
            "q8 key cache",
            "q8 value cache",
        ),
    };
    exact_len(key_name, elements, cache.0.len())?;
    exact_len(value_name, elements, cache.1.len())?;
    same_devices(
        stream.device,
        &[key.device, value.device, cache.0.device, cache.1.device],
    )
}

pub(super) fn checked_q8_cache_bytes(shape: AttentionShape) -> Result<usize> {
    if !shape.head_dim().is_multiple_of(32) {
        return Err(Error::NotDivisible {
            field: "q8 KV head dimension",
            value: shape.head_dim(),
            divisor: 32,
        });
    }
    checked_product(shape.cache_elements() / 32, 34, "q8 KV cache bytes")
}
