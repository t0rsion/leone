use super::*;
use leone::BufferStorage;
use std::ffi::c_int;

/// Applies RMSNorm and RoPE to all query and key heads in one launch.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &mut DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &mut DeviceBuffer<f32>,
    key_shape: VectorShape,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    check_qk_norm_rope(
        stream,
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        scratch,
        epsilon,
    )?;
    activate_device(stream.device)?;
    // SAFETY: Both checked row sets use the same even head dimension. Each
    // output covers its input row count.
    check(
        unsafe {
            ffi::ie_launch_qk_norm_rope(
                query.const_ptr(),
                query_weight.const_ptr(),
                query_output.mut_ptr(),
                query_shape.rows(),
                key.const_ptr(),
                key_weight.const_ptr(),
                key_output.mut_ptr(),
                key_shape.rows(),
                query_shape.columns(),
                scratch.table.const_ptr(),
                epsilon,
                stream.raw(),
            )
        },
        "launch QK RMSNorm RoPE",
    )
}

/// Applies QK normalization and RoPE, then appends to f32 KV caches.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &mut DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &mut DeviceBuffer<f32>,
    key_shape: VectorShape,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<f32>,
    value_cache: &mut DeviceBuffer<f32>,
    attention_shape: AttentionShape,
    position: usize,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    qk_norm_rope_kv_append_contiguous(
        stream,
        QkAppendInputs {
            query: QkNormInputs {
                input: query,
                weight: query_weight,
                output: query_output,
                shape: query_shape,
            },
            key: QkNormInputs {
                input: key,
                weight: key_weight,
                output: key_output,
                shape: key_shape,
            },
            value,
            cache: QkAppendCache::F32(key_cache, value_cache),
            shape: attention_shape,
        },
        Position::Host(position),
        scratch,
        epsilon,
    )
}

/// Applies QK normalization and RoPE, then appends to f16 KV caches.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append_f16(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &mut DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &mut DeviceBuffer<f32>,
    key_shape: VectorShape,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<u16>,
    value_cache: &mut DeviceBuffer<u16>,
    attention_shape: AttentionShape,
    position: usize,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    qk_norm_rope_kv_append_contiguous(
        stream,
        QkAppendInputs {
            query: QkNormInputs {
                input: query,
                weight: query_weight,
                output: query_output,
                shape: query_shape,
            },
            key: QkNormInputs {
                input: key,
                weight: key_weight,
                output: key_output,
                shape: key_shape,
            },
            value,
            cache: QkAppendCache::F16(key_cache, value_cache),
            shape: attention_shape,
        },
        Position::Host(position),
        scratch,
        epsilon,
    )
}

/// Applies QK normalization and RoPE, then appends at a device position.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append_device_position(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &mut DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &mut DeviceBuffer<f32>,
    key_shape: VectorShape,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<f32>,
    value_cache: &mut DeviceBuffer<f32>,
    attention_shape: AttentionShape,
    position: &DeviceBuffer<u32>,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    qk_norm_rope_kv_append_contiguous(
        stream,
        QkAppendInputs {
            query: QkNormInputs {
                input: query,
                weight: query_weight,
                output: query_output,
                shape: query_shape,
            },
            key: QkNormInputs {
                input: key,
                weight: key_weight,
                output: key_output,
                shape: key_shape,
            },
            value,
            cache: QkAppendCache::F32(key_cache, value_cache),
            shape: attention_shape,
        },
        Position::Device(position),
        scratch,
        epsilon,
    )
}

/// Applies QK normalization and RoPE, then appends to f16 at a device position.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append_f16_device_position(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &mut DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &mut DeviceBuffer<f32>,
    key_shape: VectorShape,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<u16>,
    value_cache: &mut DeviceBuffer<u16>,
    attention_shape: AttentionShape,
    position: &DeviceBuffer<u32>,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    qk_norm_rope_kv_append_contiguous(
        stream,
        QkAppendInputs {
            query: QkNormInputs {
                input: query,
                weight: query_weight,
                output: query_output,
                shape: query_shape,
            },
            key: QkNormInputs {
                input: key,
                weight: key_weight,
                output: key_output,
                shape: key_shape,
            },
            value,
            cache: QkAppendCache::F16(key_cache, value_cache),
            shape: attention_shape,
        },
        Position::Device(position),
        scratch,
        epsilon,
    )
}

pub(crate) struct QkNormInputs<'a> {
    pub(crate) input: &'a DeviceBuffer<f32>,
    pub(crate) weight: &'a DeviceBuffer<f32>,
    pub(crate) output: &'a mut DeviceBuffer<f32>,
    pub(crate) shape: VectorShape,
}

pub(crate) enum QkAppendCache<'a> {
    F32(&'a mut DeviceBuffer<f32>, &'a mut DeviceBuffer<f32>),
    F16(&'a mut DeviceBuffer<u16>, &'a mut DeviceBuffer<u16>),
}

pub(crate) struct QkAppendInputs<'a> {
    pub(crate) query: QkNormInputs<'a>,
    pub(crate) key: QkNormInputs<'a>,
    pub(crate) value: &'a DeviceBuffer<f32>,
    pub(crate) cache: QkAppendCache<'a>,
    pub(crate) shape: AttentionShape,
}

type QkAppendLaunch<Cache, Offset> = unsafe extern "C" fn(
    query: *const f32,
    query_weight: *const f32,
    query_output: *mut f32,
    query_rows: usize,
    key: *const f32,
    key_weight: *const f32,
    key_output: *mut f32,
    key_rows: usize,
    value: *const f32,
    key_cache: *mut Cache,
    value_cache: *mut Cache,
    columns: usize,
    max_context: usize,
    position: Offset,
    rope_table: *const f32,
    epsilon: f32,
    stream: *mut c_void,
) -> c_int;

struct QkAppendKernels<Cache> {
    host: QkAppendLaunch<Cache, usize>,
    host_operation: &'static str,
    device: QkAppendLaunch<Cache, *const u32>,
    device_operation: &'static str,
}

const QK_APPEND_F32: QkAppendKernels<f32> = QkAppendKernels {
    host: ffi::ie_launch_qk_norm_rope_kv_append,
    host_operation: "launch QK RMSNorm RoPE with KV append",
    device: ffi::ie_launch_qk_norm_rope_kv_append_device_position,
    device_operation: "launch device-position QK RMSNorm RoPE with KV append",
};

const QK_APPEND_F16: QkAppendKernels<u16> = QkAppendKernels {
    host: ffi::ie_launch_qk_norm_rope_kv_append_f16,
    host_operation: "launch QK RMSNorm RoPE with f16 KV append",
    device: ffi::ie_launch_qk_norm_rope_kv_append_f16_device_position,
    device_operation: "launch device-position QK RMSNorm RoPE with f16 KV append",
};

pub(crate) fn qk_norm_rope_kv_append_contiguous(
    stream: &Stream,
    inputs: QkAppendInputs<'_>,
    position: Position<'_, DeviceBuffer<u32>>,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    let QkAppendInputs {
        query,
        key,
        value,
        cache,
        shape,
    } = inputs;
    match cache {
        QkAppendCache::F32(keys, values) => qk_append_checked(
            stream,
            query,
            key,
            value,
            (keys, values),
            shape,
            position,
            scratch,
            epsilon,
            &QK_APPEND_F32,
        ),
        QkAppendCache::F16(keys, values) => qk_append_checked(
            stream,
            query,
            key,
            value,
            (keys, values),
            shape,
            position,
            scratch,
            epsilon,
            &QK_APPEND_F16,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn qk_append_checked<Cache: DeviceCopy>(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    cache: (&mut DeviceBuffer<Cache>, &mut DeviceBuffer<Cache>),
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
    scratch: &RopeScratch,
    epsilon: f32,
    kernels: &QkAppendKernels<Cache>,
) -> Result<()> {
    check_qk_norm_rope(
        stream,
        query.input,
        query.weight,
        query.output,
        query.shape,
        key.input,
        key.weight,
        key.output,
        key.shape,
        scratch,
        epsilon,
    )?;
    validate_kv_append_shape(key.shape, shape)?;
    validate_kv_append_position(stream, shape, position)?;
    validate_kv_append_buffers(value, cache.0, cache.1, shape)?;
    same_devices(
        stream.device,
        &[value.device, cache.0.device, cache.1.device],
    )?;
    activate_device(stream.device)?;
    match position {
        Position::Host(position) => launch_qk_append(
            stream,
            query,
            key,
            value,
            cache,
            shape,
            position,
            scratch,
            epsilon,
            kernels.host,
            kernels.host_operation,
        ),
        Position::Device(position) => launch_qk_append(
            stream,
            query,
            key,
            value,
            cache,
            shape,
            position.const_ptr(),
            scratch,
            epsilon,
            kernels.device,
            kernels.device_operation,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_qk_append<Cache: DeviceCopy, Offset>(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    cache: (&mut DeviceBuffer<Cache>, &mut DeviceBuffer<Cache>),
    shape: AttentionShape,
    position: Offset,
    scratch: &RopeScratch,
    epsilon: f32,
    launch: QkAppendLaunch<Cache, Offset>,
    operation: &'static str,
) -> Result<()> {
    // SAFETY: The checked tensors and typed head-major caches match the
    // selected kernel. Device positions use a live scalar in the stream
    // context and the caller keeps its value below max_context.
    check(
        unsafe {
            launch(
                query.input.const_ptr(),
                query.weight.const_ptr(),
                query.output.mut_ptr(),
                query.shape.rows(),
                key.input.const_ptr(),
                key.weight.const_ptr(),
                key.output.mut_ptr(),
                key.shape.rows(),
                value.const_ptr(),
                cache.0.mut_ptr(),
                cache.1.mut_ptr(),
                query.shape.columns(),
                shape.max_context(),
                position,
                scratch.table.const_ptr(),
                epsilon,
                stream.raw(),
            )
        },
        operation,
    )
}

type QkSpanAppend<P> = unsafe extern "C" fn(
    query: *const f32,
    query_weight: *const f32,
    query_output: *mut f32,
    query_rows: usize,
    key: *const f32,
    key_weight: *const f32,
    key_output: *mut f32,
    key_rows: usize,
    value: *const f32,
    target: *const KvSpanDescriptor,
    columns: usize,
    position: P,
    rope_table: *const f32,
    epsilon: f32,
    stream: *mut c_void,
) -> c_int;

/// Applies QK normalization and RoPE, then appends to a checked FP32 or FP16 KV span.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_append_span(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    attention_shape: AttentionShape,
    storage: BufferStorage,
    position: Position<'_, DeviceBuffer<u32>>,
    scratch: &RopeScratch,
    epsilon: f32,
    error: &mut DeviceBuffer<u32>,
) -> Result<()> {
    check_qk_norm_rope_kv_append_span(
        stream,
        &query,
        &key,
        value,
        target,
        attention_shape,
        position,
        scratch,
        epsilon,
    )?;
    let (launch_host, host_operation, launch_device, device_operation): (
        QkSpanAppend<usize>,
        _,
        QkSpanAppend<*const u32>,
        _,
    ) = match storage {
        BufferStorage::F32 => (
            ffi::ie_launch_qk_norm_rope_kv_append_span,
            "launch span QK RMSNorm RoPE with KV append",
            ffi::ie_launch_qk_norm_rope_kv_append_span_device_position,
            "launch device-position span QK RMSNorm RoPE with KV append",
        ),
        BufferStorage::F16 => (
            ffi::ie_launch_qk_norm_rope_kv_append_span_f16,
            "launch span QK RMSNorm RoPE with f16 KV append",
            ffi::ie_launch_qk_norm_rope_kv_append_span_f16_device_position,
            "launch device-position span QK RMSNorm RoPE with f16 KV append",
        ),
        _ => unreachable!("span fused QK storage is checked"),
    };
    match position {
        Position::Host(position) => launch_qk_span(
            stream,
            query,
            key,
            value,
            target,
            position,
            scratch,
            epsilon,
            launch_host,
            host_operation,
        ),
        Position::Device(position) => {
            validate_device_span_position(
                stream,
                position,
                target,
                attention_shape.max_context(),
                error,
            )?;
            launch_qk_span(
                stream,
                query,
                key,
                value,
                target,
                position.const_ptr(),
                scratch,
                epsilon,
                launch_device,
                device_operation,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_qk_span<P>(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    position: P,
    scratch: &RopeScratch,
    epsilon: f32,
    launch: QkSpanAppend<P>,
    operation: &'static str,
) -> Result<()> {
    activate_device(stream.device)?;
    // SAFETY: The checked tensors and retained write span cover the selected
    // kernel. A device position is checked in stream order before the launch.
    check(
        unsafe {
            launch(
                query.input.const_ptr(),
                query.weight.const_ptr(),
                query.output.mut_ptr(),
                query.shape.rows(),
                key.input.const_ptr(),
                key.weight.const_ptr(),
                key.output.mut_ptr(),
                key.shape.rows(),
                value.const_ptr(),
                target.const_ptr(),
                query.shape.columns(),
                position,
                scratch.table.const_ptr(),
                epsilon,
                stream.raw(),
            )
        },
        operation,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_qk_norm_rope_kv_append_span(
    stream: &Stream,
    query: &QkNormInputs<'_>,
    key: &QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    attention_shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    check_qk_norm_rope(
        stream,
        query.input,
        query.weight,
        query.output,
        query.shape,
        key.input,
        key.weight,
        key.output,
        key.shape,
        scratch,
        epsilon,
    )?;
    check_span_target(stream, target, attention_shape)?;
    validate_kv_append_shape(key.shape, attention_shape)?;
    exact_len(
        "span KV append value",
        attention_shape.projected_kv_elements()?,
        value.len(),
    )?;
    validate_span_position(stream, attention_shape, position)?;
    same_devices(stream.device, &[value.device, target.device])
}

fn validate_span_position(
    stream: &Stream,
    shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
) -> Result<()> {
    match position {
        Position::Host(position) if position >= shape.max_context() => Err(Error::ContextLength {
            context_length: position + 1,
            max_context: shape.max_context(),
        }),
        Position::Host(_) => Ok(()),
        Position::Device(position) => {
            exact_len("span KV append position", 1, position.len())?;
            same_device(stream.device, position.device)
        }
    }
}

pub(crate) fn verify_qk_norm_rope_kv_append_contiguous(
    stream: &Stream,
    inputs: QkAppendInputs<'_>,
    start_position: usize,
    positions: usize,
    scratch: &mut RopeScratch,
    epsilon: f32,
) -> Result<()> {
    let QkAppendInputs {
        query,
        key,
        value,
        cache,
        shape,
    } = inputs;
    match cache {
        QkAppendCache::F32(keys, values) => verify_qk_norm_rope_kv_append_inner(
            stream,
            query,
            key,
            value,
            keys,
            values,
            shape,
            start_position,
            positions,
            scratch,
            epsilon,
            ffi::ie_launch_verify_qk_norm_rope_kv_append,
        ),
        QkAppendCache::F16(keys, values) => verify_qk_norm_rope_kv_append_inner(
            stream,
            query,
            key,
            value,
            keys,
            values,
            shape,
            start_position,
            positions,
            scratch,
            epsilon,
            ffi::ie_launch_verify_qk_norm_rope_kv_append_f16,
        ),
    }
}

type VerifyQkSpanLaunch = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *mut f32,
    usize,
    *const f32,
    *const f32,
    *mut f32,
    usize,
    *const f32,
    *const KvSpanDescriptor,
    usize,
    usize,
    usize,
    *const f64,
    *mut f32,
    f32,
    *mut c_void,
) -> i32;

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_qk_norm_rope_kv_append_span(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    attention_shape: AttentionShape,
    storage: VerifierStorage,
    start_position: usize,
    positions: usize,
    scratch: &mut RopeScratch,
    epsilon: f32,
) -> Result<()> {
    let launch: VerifyQkSpanLaunch = match storage {
        VerifierStorage::F32 => ffi::ie_launch_verify_qk_norm_rope_kv_append_span,
        VerifierStorage::F16 => ffi::ie_launch_verify_qk_norm_rope_kv_append_span_f16,
    };
    validate_verify_qk_norm_rope_kv_append_span(
        stream,
        &query,
        &key,
        value,
        target,
        attention_shape,
        start_position,
        positions,
        scratch,
        epsilon,
    )?;
    activate_device(stream.device)?;
    // SAFETY: Checked rows and RoPE scratch cover every position.
    // The retained span covers the write range in the selected KV format.
    check(
        unsafe {
            launch(
                query.input.const_ptr(),
                query.weight.const_ptr(),
                query.output.mut_ptr(),
                query.shape.rows(),
                key.input.const_ptr(),
                key.weight.const_ptr(),
                key.output.mut_ptr(),
                key.shape.rows(),
                value.const_ptr(),
                target.const_ptr(),
                query.shape.columns(),
                start_position,
                positions,
                scratch.inverse_frequencies.const_ptr(),
                scratch.table.mut_ptr(),
                epsilon,
                stream.raw(),
            )
        },
        "launch span verifier QK RMSNorm RoPE with KV append",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_verify_qk_norm_rope_kv_append_span(
    stream: &Stream,
    query: &QkNormInputs<'_>,
    key: &QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    target: &DeviceBuffer<KvSpanDescriptor>,
    attention_shape: AttentionShape,
    start_position: usize,
    positions: usize,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    validate_verify_qk_positions(attention_shape, start_position, positions)?;
    validate_verify_qk_shapes(query.shape, key.shape, attention_shape)?;
    validate_verify_span_qk_lengths(query, key, value, positions)?;
    scratch.check(stream, query.shape.columns())?;
    check_span_target(stream, target, attention_shape)?;
    same_devices(
        stream.device,
        &[
            query.input.device,
            query.weight.device,
            query.output.device,
            key.input.device,
            key.weight.device,
            key.output.device,
            value.device,
            target.device,
            scratch.inverse_frequencies.device,
            scratch.table.device,
        ],
    )
}

fn validate_verify_span_qk_lengths(
    query: &QkNormInputs<'_>,
    key: &QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    positions: usize,
) -> Result<()> {
    let (query_elements, key_elements) = verify_qk_elements(query.shape, key.shape, positions)?;
    exact_len("verifier span query", query_elements, query.input.len())?;
    exact_len(
        "verifier span query output",
        query_elements,
        query.output.len(),
    )?;
    exact_len("verifier span key", key_elements, key.input.len())?;
    exact_len("verifier span key output", key_elements, key.output.len())?;
    exact_len("verifier span value", key_elements, value.len())?;
    exact_len(
        "verifier span query weight",
        query.shape.columns(),
        query.weight.len(),
    )?;
    exact_len(
        "verifier span key weight",
        key.shape.columns(),
        key.weight.len(),
    )
}

fn validate_verify_qk_shapes(
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: AttentionShape,
) -> Result<()> {
    check_shape_value(
        "verifier query heads",
        query_shape.rows(),
        attention_shape.n_head(),
    )?;
    check_shape_value(
        "verifier key heads",
        key_shape.rows(),
        attention_shape.n_head_kv(),
    )?;
    check_shape_value(
        "verifier query head dimension",
        query_shape.columns(),
        attention_shape.head_dim(),
    )?;
    check_shape_value(
        "verifier key head dimension",
        key_shape.columns(),
        attention_shape.head_dim(),
    )
}

fn check_shape_value(name: &'static str, actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::SizeMismatch {
            name,
            expected,
            actual,
        })
    }
}

type VerifyQkLaunch<Cache> = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *mut f32,
    usize,
    *const f32,
    *const f32,
    *mut f32,
    usize,
    *const f32,
    *mut Cache,
    *mut Cache,
    usize,
    usize,
    usize,
    usize,
    *const f64,
    *mut f32,
    f32,
    *mut c_void,
) -> i32;

#[allow(clippy::too_many_arguments)]
fn verify_qk_norm_rope_kv_append_inner<Cache: DeviceCopy>(
    stream: &Stream,
    query: QkNormInputs<'_>,
    key: QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    key_cache: &mut DeviceBuffer<Cache>,
    value_cache: &mut DeviceBuffer<Cache>,
    attention_shape: AttentionShape,
    start_position: usize,
    positions: usize,
    scratch: &mut RopeScratch,
    epsilon: f32,
    launch: VerifyQkLaunch<Cache>,
) -> Result<()> {
    validate_verify_qk_norm_rope_kv_append(
        stream,
        &query,
        &key,
        value,
        key_cache,
        value_cache,
        attention_shape,
        start_position,
        positions,
        scratch,
        epsilon,
    )?;
    activate_device(stream.device)?;
    // SAFETY: Each dense position row, cache, and RoPE scratch range was
    // checked above. The launcher serializes positions on this stream.
    check(
        unsafe {
            launch(
                query.input.const_ptr(),
                query.weight.const_ptr(),
                query.output.mut_ptr(),
                query.shape.rows(),
                key.input.const_ptr(),
                key.weight.const_ptr(),
                key.output.mut_ptr(),
                key.shape.rows(),
                value.const_ptr(),
                key_cache.mut_ptr(),
                value_cache.mut_ptr(),
                query.shape.columns(),
                attention_shape.max_context(),
                start_position,
                positions,
                scratch.inverse_frequencies.const_ptr(),
                scratch.table.mut_ptr(),
                epsilon,
                stream.raw(),
            )
        },
        "launch verifier QK RMSNorm RoPE with KV append",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_verify_qk_norm_rope_kv_append<Cache: DeviceCopy>(
    stream: &Stream,
    query: &QkNormInputs<'_>,
    key: &QkNormInputs<'_>,
    value: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<Cache>,
    value_cache: &DeviceBuffer<Cache>,
    attention_shape: AttentionShape,
    start_position: usize,
    positions: usize,
    scratch: &mut RopeScratch,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    validate_verify_qk_positions(attention_shape, start_position, positions)?;
    validate_verify_qk_shapes(query.shape, key.shape, attention_shape)?;
    let (query_elements, key_elements) = verify_qk_elements(query.shape, key.shape, positions)?;
    validate_verify_qk_lengths(
        query.input,
        query.weight,
        query.output,
        query.shape,
        query_elements,
        key.input,
        key.weight,
        key.output,
        key.shape,
        key_elements,
        value,
        key_cache,
        value_cache,
        attention_shape,
    )?;
    scratch.check(stream, query.shape.columns())?;
    same_devices(
        stream.device,
        &[
            query.input.device,
            query.weight.device,
            query.output.device,
            key.input.device,
            key.weight.device,
            key.output.device,
            value.device,
            key_cache.device,
            value_cache.device,
            scratch.inverse_frequencies.device,
            scratch.table.device,
        ],
    )
}

fn validate_verify_qk_positions(
    attention_shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<()> {
    if positions == 0 || positions > 8 {
        return Err(Error::TooLarge {
            field: "verifier positions",
            value: positions,
            maximum: 8,
        });
    }
    let end = start_position
        .checked_add(positions)
        .ok_or(Error::SizeOverflow {
            field: "verifier KV end position",
        })?;
    if end > attention_shape.max_context() {
        return Err(Error::ContextLength {
            context_length: end,
            max_context: attention_shape.max_context(),
        });
    }
    Ok(())
}

fn verify_qk_elements(
    query_shape: VectorShape,
    key_shape: VectorShape,
    positions: usize,
) -> Result<(usize, usize)> {
    let launch_rows =
        query_shape
            .rows()
            .checked_add(key_shape.rows())
            .ok_or(Error::SizeOverflow {
                field: "verifier QK launch rows",
            })?;
    let launch_blocks = checked_product(launch_rows, positions, "verifier QK launch blocks")?;
    if launch_blocks > i32::MAX as usize {
        return Err(Error::TooLarge {
            field: "verifier QK launch blocks",
            value: launch_blocks,
            maximum: i32::MAX as usize,
        });
    }
    Ok((
        checked_product(query_shape.elements(), positions, "verifier query elements")?,
        checked_product(key_shape.elements(), positions, "verifier key elements")?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn validate_verify_qk_lengths<Cache: DeviceCopy>(
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &DeviceBuffer<f32>,
    query_shape: VectorShape,
    query_elements: usize,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &DeviceBuffer<f32>,
    key_shape: VectorShape,
    key_elements: usize,
    value: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<Cache>,
    value_cache: &DeviceBuffer<Cache>,
    attention_shape: AttentionShape,
) -> Result<()> {
    exact_len("verifier query", query_elements, query.len())?;
    exact_len("verifier query output", query_elements, query_output.len())?;
    exact_len("verifier key", key_elements, key.len())?;
    exact_len("verifier key output", key_elements, key_output.len())?;
    exact_len("verifier value", key_elements, value.len())?;
    exact_len(
        "verifier query weight",
        query_shape.columns(),
        query_weight.len(),
    )?;
    exact_len("verifier key weight", key_shape.columns(), key_weight.len())?;
    exact_len(
        "verifier key cache",
        attention_shape.cache_elements(),
        key_cache.len(),
    )?;
    exact_len(
        "verifier value cache",
        attention_shape.cache_elements(),
        value_cache.len(),
    )?;
    Ok(())
}

fn validate_kv_append_shape(key_shape: VectorShape, attention_shape: AttentionShape) -> Result<()> {
    if key_shape.rows() != attention_shape.n_head_kv()
        || key_shape.columns() != attention_shape.head_dim()
    {
        return Err(Error::SizeMismatch {
            name: "QK rows for KV append",
            expected: attention_shape.projected_kv_elements()?,
            actual: key_shape.elements(),
        });
    }
    Ok(())
}

fn validate_kv_append_position(
    stream: &Stream,
    attention_shape: AttentionShape,
    position: Position<'_, DeviceBuffer<u32>>,
) -> Result<()> {
    match position {
        Position::Host(position) => {
            if position >= attention_shape.max_context() {
                return Err(Error::ContextLength {
                    context_length: position + 1,
                    max_context: attention_shape.max_context(),
                });
            }
            Ok(())
        }
        Position::Device(position) => {
            exact_len("KV position", 1, position.len())?;
            same_device(stream.device, position.device)
        }
    }
}

fn validate_kv_append_buffers<T: DeviceCopy>(
    value: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<T>,
    value_cache: &DeviceBuffer<T>,
    attention_shape: AttentionShape,
) -> Result<()> {
    exact_len(
        "projected value",
        attention_shape.projected_kv_elements()?,
        value.len(),
    )?;
    exact_len(
        "key cache",
        attention_shape.cache_elements(),
        key_cache.len(),
    )?;
    exact_len(
        "value cache",
        attention_shape.cache_elements(),
        value_cache.len(),
    )
}

#[allow(clippy::too_many_arguments)]
fn check_qk_norm_rope(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &DeviceBuffer<f32>,
    key_shape: VectorShape,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    validate_qk_norm_rope_shapes(query_shape, key_shape)?;
    validate_qk_norm_rope_buffers(
        stream,
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        scratch,
    )
}

fn validate_qk_norm_rope_shapes(query_shape: VectorShape, key_shape: VectorShape) -> Result<()> {
    if query_shape.columns() != key_shape.columns() {
        return Err(Error::SizeMismatch {
            name: "QK RMSNorm RoPE columns",
            expected: query_shape.columns(),
            actual: key_shape.columns(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_qk_norm_rope_buffers(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    query_weight: &DeviceBuffer<f32>,
    query_output: &DeviceBuffer<f32>,
    query_shape: VectorShape,
    key: &DeviceBuffer<f32>,
    key_weight: &DeviceBuffer<f32>,
    key_output: &DeviceBuffer<f32>,
    key_shape: VectorShape,
    scratch: &RopeScratch,
) -> Result<()> {
    if !query_shape.columns().is_multiple_of(2) {
        return Err(Error::NotDivisible {
            field: "QK RMSNorm RoPE columns",
            value: query_shape.columns(),
            divisor: 2,
        });
    }
    if query_shape.columns() > 512 {
        return Err(Error::TooLarge {
            field: "QK RMSNorm RoPE columns",
            value: query_shape.columns(),
            maximum: 512,
        });
    }
    exact_len("query norm input", query_shape.elements(), query.len())?;
    exact_len(
        "query norm weight",
        query_shape.columns(),
        query_weight.len(),
    )?;
    exact_len(
        "query norm output",
        query_shape.elements(),
        query_output.len(),
    )?;
    exact_len("key norm input", key_shape.elements(), key.len())?;
    exact_len("key norm weight", key_shape.columns(), key_weight.len())?;
    exact_len("key norm output", key_shape.elements(), key_output.len())?;
    scratch.check(stream, query_shape.columns())?;
    same_devices(
        stream.device,
        &[
            query.device,
            query_weight.device,
            query_output.device,
            key.device,
            key_weight.device,
            key_output.device,
        ],
    )
}
