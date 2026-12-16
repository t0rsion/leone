use super::*;
use crate::cuda::QkNormInputs;
use crate::cuda::{
    qk_norm_rope_kv_append_contiguous, verify_qk_norm_rope_kv_append_contiguous, QkAppendCache,
    QkAppendInputs,
};

pub(super) fn validate_fused_kv_value(
    value: &CudaBuffer,
    shape: AttentionShape,
    device: i32,
) -> Result<(), BackendError> {
    if value.layout.storage() != BufferStorage::F32 {
        return Err(storage_error(
            "launch fused QK KV append",
            value.layout.storage(),
        ));
    }
    let expected = shape.projected_kv_elements()?;
    if value.layout.elements() != expected {
        return Err(BackendError::SizeMismatch {
            name: "fused QK KV value",
            expected,
            actual: value.layout.elements(),
        });
    }
    if cuda_storage_device(&value.storage) != device {
        return Err(BackendError::operation(
            "launch fused QK KV append",
            "value uses a different CUDA device",
        ));
    }
    Ok(())
}

fn validate_fused_cache_buffer(
    cache: &CudaBuffer,
    name: &'static str,
    expected: usize,
    device: i32,
) -> Result<(), BackendError> {
    if cache.layout.elements() != expected {
        return Err(BackendError::SizeMismatch {
            name,
            expected,
            actual: cache.layout.elements(),
        });
    }
    if cuda_storage_device(&cache.storage) != device {
        return Err(BackendError::operation(
            "launch fused QK KV append",
            "KV cache uses a different CUDA device",
        ));
    }
    Ok(())
}

fn validate_fused_kv_cache_layout(
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    shape: AttentionShape,
    device: i32,
) -> Result<BufferStorage, BackendError> {
    let storage = matching_span_storage("launch fused QK KV append", key_cache, value_cache)?;
    validate_q8_span_shape(storage, shape)?;
    let expected = shape.cache_elements()?;
    validate_fused_cache_buffer(key_cache, "fused QK key cache", expected, device)?;
    validate_fused_cache_buffer(value_cache, "fused QK value cache", expected, device)?;
    Ok(storage)
}

fn validate_fused_kv_position(
    position: Position<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
) -> Result<(), BackendError> {
    match position {
        Position::Host(position) if position >= shape.max_context() => {
            Err(BackendError::PositionOutOfBounds {
                position,
                max_context: shape.max_context(),
            })
        }
        Position::Device(position) => {
            let position = position.u32()?;
            if position.len() != 1 {
                return Err(BackendError::SizeMismatch {
                    name: "fused QK KV position",
                    expected: 1,
                    actual: position.len(),
                });
            }
            if position.device() != device {
                return Err(BackendError::operation(
                    "launch fused QK KV append",
                    "position uses a different CUDA device",
                ));
            }
            Ok(())
        }
        Position::Host(_) => Ok(()),
    }
}

pub(super) fn validate_fused_kv_cache(
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
    device: i32,
) -> Result<BufferStorage, BackendError> {
    let storage = validate_fused_kv_cache_layout(key_cache, value_cache, shape, device)?;
    validate_fused_kv_position(position, shape, device)?;
    Ok(storage)
}

pub(super) fn validate_fused_qk_shape(
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: AttentionShape,
) -> Result<(), BackendError> {
    if query_shape.rows() != attention_shape.n_head() {
        return Err(BackendError::SizeMismatch {
            name: "fused QK query rows",
            expected: attention_shape.n_head(),
            actual: query_shape.rows(),
        });
    }
    if key_shape.rows() != attention_shape.n_head_kv() {
        return Err(BackendError::SizeMismatch {
            name: "fused QK key rows",
            expected: attention_shape.n_head_kv(),
            actual: key_shape.rows(),
        });
    }
    if query_shape.columns() != attention_shape.head_dim() {
        return Err(BackendError::SizeMismatch {
            name: "fused QK query columns",
            expected: attention_shape.head_dim(),
            actual: query_shape.columns(),
        });
    }
    if key_shape.columns() != attention_shape.head_dim() {
        return Err(BackendError::SizeMismatch {
            name: "fused QK key columns",
            expected: attention_shape.head_dim(),
            actual: key_shape.columns(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_span_qk_append(
    stream: &Stream,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    table: &DeviceBuffer<KvSpanDescriptor>,
    shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    position: Position<'_, CudaBuffer>,
    scratch: &RopeScratch,
    epsilon: f32,
    error: &mut DeviceBuffer<u32>,
) -> Result<(), BackendError> {
    let value = value.f32()?;
    let (position, operation) = match position {
        Position::Host(position) => (Position::Host(position), "launch span fused QK append"),
        Position::Device(position) => (
            Position::Device(position.u32()?),
            "launch device-position span fused QK append",
        ),
    };
    qk_norm_rope_kv_append_span(
        stream,
        qk_norm_inputs(query, query_weight, query_output, query_shape)?,
        qk_norm_inputs(key, key_weight, key_output, key_shape)?,
        value,
        table,
        shape,
        cache_kind,
        position,
        scratch,
        epsilon,
        error,
    )
    .map_err(|error| cuda_error(operation, error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_backend_verify_span_qk(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    shape: crate::AttentionShape,
    cache_kind: VerifierStorage,
    start_position: usize,
    positions: usize,
    table_index: usize,
    epsilon: f32,
) -> Result<(), BackendError> {
    let scratch = backend.rope_scratch.as_mut().ok_or_else(|| {
        BackendError::operation(
            "launch span verifier fused QK append",
            "RoPE is not configured",
        )
    })?;
    let table = span_table_from_parts(
        backend.graph_capture_active,
        &backend.graph_span_tables,
        &backend.eager_span_tables,
        table_index,
    )?;
    verify_qk_norm_rope_kv_append_span(
        &backend.stream,
        qk_norm_inputs(query, query_weight, query_output, query_shape)?,
        qk_norm_inputs(key, key_weight, key_output, key_shape)?,
        value.f32()?,
        table,
        shape,
        cache_kind,
        start_position,
        positions,
        scratch,
        epsilon,
    )
    .map_err(|error| cuda_error("launch span verifier fused QK append", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_non_q8_fused_span(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    table_index: usize,
    shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    position: Position<'_, CudaBuffer>,
    epsilon: f32,
) -> Result<(), BackendError> {
    let (table, span_error) = retained_span_table_with_error(
        backend.graph_capture_active,
        &backend.graph_span_tables,
        &backend.eager_span_tables,
        &mut backend.span_error,
        table_index,
    )?;
    let scratch = backend.rope_scratch.as_ref().ok_or_else(|| {
        BackendError::operation("launch span fused QK append", "RoPE is not configured")
    })?;
    launch_span_qk_append(
        &backend.stream,
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        value,
        table,
        shape,
        cache_kind,
        position,
        scratch,
        epsilon,
        span_error,
    )
}

pub(super) fn prepare_verify_qk_span(
    backend: &mut CudaBackend,
    target: KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    start_position: usize,
    positions: usize,
) -> Result<(crate::AttentionShape, VerifierStorage, usize), BackendError> {
    let cuda_shape = attention_shape(shape)?;
    validate_span_range(
        &target,
        shape,
        start_position,
        positions,
        "verifier KV append positions",
    )?;
    let (descriptor, allocation, owners, key_cache, value_cache) =
        write_span_descriptor(target, shape)?;
    let cache_kind = matching_span_storage(
        "launch span verifier fused QK append",
        key_cache,
        value_cache,
    )?;
    let cache_kind = verifier_storage("launch span verifier fused QK append", cache_kind)?;
    let table_index = backend.retain_span_table(
        std::slice::from_ref(&descriptor),
        std::slice::from_ref(&allocation),
        std::slice::from_ref(&owners),
    )?;
    owners.mark_f32_written();
    Ok((cuda_shape, cache_kind, table_index))
}

pub(super) fn prepare_fused_span_append(
    backend: &mut CudaBackend,
    target: KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(crate::AttentionShape, BufferStorage, usize, usize), BackendError> {
    let cuda_shape = attention_shape(shape)?;
    validate_span_host_position(&target, shape, position)?;
    let (descriptor, allocation, owners, key_cache, value_cache) =
        write_span_descriptor(target, shape)?;
    let cache_kind = matching_span_storage("launch span fused QK append", key_cache, value_cache)?;
    validate_q8_span_shape(cache_kind, shape)?;
    let table_index = backend.retain_span_table(
        std::slice::from_ref(&descriptor),
        std::slice::from_ref(&allocation),
        std::slice::from_ref(&owners),
    )?;
    owners.mark_f32_written();
    Ok((cuda_shape, cache_kind, table_index, shape.max_context()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_q8_fused_span(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    table_index: usize,
    shape: crate::AttentionShape,
    position: Position<'_, CudaBuffer>,
    epsilon: f32,
    theta: f32,
) -> Result<(), BackendError> {
    backend.qk_norm_rope(
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        position,
        epsilon,
        theta,
    )?;
    backend.profile_launches(1);
    let (table, span_error) = retained_span_table_with_error(
        backend.graph_capture_active,
        &backend.graph_span_tables,
        &backend.eager_span_tables,
        &mut backend.span_error,
        table_index,
    )?;
    launch_kv_span(
        &backend.stream,
        key_output,
        value,
        table,
        shape,
        BufferStorage::Q8Kv,
        position,
        span_error,
        "launch span fused q8 KV append",
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qk_norm_rope_q8_fallback(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    key_cache: &mut CudaBuffer,
    value_cache: &mut CudaBuffer,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
    epsilon: f32,
    theta: f32,
) -> Result<(), BackendError> {
    backend.qk_norm_rope(
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        position,
        epsilon,
        theta,
    )?;
    backend.kv_append(key_output, value, key_cache, value_cache, shape, position)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_qk_norm_rope_kv_append(
    stream: &Stream,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    key_cache: &mut CudaBuffer,
    value_cache: &mut CudaBuffer,
    shape: crate::AttentionShape,
    position: Position<'_, CudaBuffer>,
    scratch: &RopeScratch,
    epsilon: f32,
) -> Result<(), BackendError> {
    let inputs = qk_append_inputs(
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        value,
        key_cache,
        value_cache,
        shape,
        "write KV cache",
    )?;
    let position = match position {
        Position::Host(position) => Position::Host(position),
        Position::Device(position) => Position::Device(position.u32()?),
    };
    map_cuda_result(
        qk_norm_rope_kv_append_contiguous(stream, inputs, position, scratch, epsilon),
        "launch QK RMSNorm RoPE with KV append",
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_verify_qk_norm_rope_kv_append(
    stream: &Stream,
    query: &CudaBuffer,
    query_weight: &CudaBuffer,
    query_output: &mut CudaBuffer,
    query_shape: VectorShape,
    key: &CudaBuffer,
    key_weight: &CudaBuffer,
    key_output: &mut CudaBuffer,
    key_shape: VectorShape,
    value: &CudaBuffer,
    key_cache: &mut CudaBuffer,
    value_cache: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    positions: usize,
    scratch: &mut RopeScratch,
    epsilon: f32,
) -> Result<(), BackendError> {
    let inputs = qk_append_inputs(
        query,
        query_weight,
        query_output,
        query_shape,
        key,
        key_weight,
        key_output,
        key_shape,
        value,
        key_cache,
        value_cache,
        shape,
        "write verifier KV cache",
    )?;
    map_cuda_result(
        verify_qk_norm_rope_kv_append_contiguous(
            stream,
            inputs,
            start_position,
            positions,
            scratch,
            epsilon,
        ),
        "launch verifier QK RMSNorm RoPE",
    )
}

#[allow(clippy::too_many_arguments)]
fn qk_append_inputs<'a>(
    query: &'a CudaBuffer,
    query_weight: &'a CudaBuffer,
    query_output: &'a mut CudaBuffer,
    query_shape: VectorShape,
    key: &'a CudaBuffer,
    key_weight: &'a CudaBuffer,
    key_output: &'a mut CudaBuffer,
    key_shape: VectorShape,
    value: &'a CudaBuffer,
    key_cache: &'a mut CudaBuffer,
    value_cache: &'a mut CudaBuffer,
    shape: crate::AttentionShape,
    operation: &'static str,
) -> Result<QkAppendInputs<'a>, BackendError> {
    let storage = key_cache.layout.storage();
    if !matches!(storage, BufferStorage::F32 | BufferStorage::F16) {
        return Err(storage_error(operation, storage));
    }
    let query = qk_norm_inputs(query, query_weight, query_output, query_shape)?;
    let key = qk_norm_inputs(key, key_weight, key_output, key_shape)?;
    let value = value.f32()?;
    let cache = match storage {
        BufferStorage::F32 => QkAppendCache::F32(key_cache.f32_mut()?, value_cache.f32_mut()?),
        BufferStorage::F16 => QkAppendCache::F16(key_cache.f16_mut()?, value_cache.f16_mut()?),
        _ => unreachable!("fused QK cache storage is checked above"),
    };
    Ok(QkAppendInputs {
        query,
        key,
        value,
        cache,
        shape,
    })
}

pub(super) fn qk_norm_inputs<'a>(
    input: &'a CudaBuffer,
    weight: &'a CudaBuffer,
    output: &'a mut CudaBuffer,
    shape: VectorShape,
) -> Result<QkNormInputs<'a>, BackendError> {
    Ok(QkNormInputs {
        input: input.f32()?,
        weight: weight.f32()?,
        output: output.f32_mut()?,
        shape: vector_shape(shape)?,
    })
}
