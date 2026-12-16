use super::*;

pub(super) fn launch_kv_append(
    stream: &Stream,
    key: &CudaBuffer,
    value: &CudaBuffer,
    key_cache: &mut CudaBuffer,
    value_cache: &mut CudaBuffer,
    shape: crate::AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    let cache = kv_append_cache_pair(key_cache, value_cache)?;
    let position = match position {
        Position::Host(position) => Position::Host(position),
        Position::Device(position) => Position::Device(position.u32()?),
    };
    kv_append(stream, key.f32()?, value.f32()?, cache, shape, position)
        .map_err(|error| cuda_error("launch KV append", error))
}

fn kv_append_cache_pair<'a>(
    key: &'a mut CudaBuffer,
    value: &'a mut CudaBuffer,
) -> Result<KvCacheMut<'a>, BackendError> {
    if key.layout.storage() != value.layout.storage() {
        return Err(storage_error(
            "write KV value cache",
            value.layout.storage(),
        ));
    }
    match (key.layout.storage(), &mut key.storage, &mut value.storage) {
        (BufferStorage::F32, CudaStorage::F32(key), CudaStorage::F32(value)) => {
            Ok(KvCacheMut::F32(key, value))
        }
        (BufferStorage::F16, CudaStorage::F16(key), CudaStorage::F16(value)) => {
            Ok(KvCacheMut::F16(key, value))
        }
        (BufferStorage::Q8Kv, CudaStorage::Bytes(key), CudaStorage::Bytes(value)) => {
            Ok(KvCacheMut::Q8(key, value))
        }
        _ => Err(BackendError::operation(
            "write KV cache",
            "key and value buffers require one KV storage format",
        )),
    }
}

pub(super) struct KvAppendChunk<'a> {
    pub(super) stream: &'a Stream,
    pub(super) key: &'a CudaBuffer,
    pub(super) value: &'a CudaBuffer,
    pub(super) key_cache: &'a mut CudaBuffer,
    pub(super) value_cache: &'a mut CudaBuffer,
    pub(super) shape: crate::AttentionShape,
    pub(super) start_position: usize,
    pub(super) tokens: usize,
}

pub(super) fn launch_kv_append_chunk(operation: KvAppendChunk<'_>) -> Result<(), BackendError> {
    let storage = operation.key_cache.layout.storage();
    match storage {
        BufferStorage::F32 => launch_kv_append_chunk_f32(operation),
        BufferStorage::F16 => launch_kv_append_chunk_f16(operation),
        BufferStorage::Q8Kv => launch_kv_append_chunk_q8(operation),
        storage => Err(storage_error("write prefill KV cache", storage)),
    }
}

fn launch_kv_append_chunk_f32(operation: KvAppendChunk<'_>) -> Result<(), BackendError> {
    kv_append_chunk(
        operation.stream,
        operation.key.f32()?,
        operation.value.f32()?,
        operation.key_cache.f32_mut()?,
        operation.value_cache.f32_mut()?,
        operation.shape,
        operation.start_position,
        operation.tokens,
    )
    .map_err(|error| cuda_error("launch prefill KV append", error))
}

fn launch_kv_append_chunk_f16(operation: KvAppendChunk<'_>) -> Result<(), BackendError> {
    kv_append_chunk_f16(
        operation.stream,
        operation.key.f32()?,
        operation.value.f32()?,
        operation.key_cache.f16_mut()?,
        operation.value_cache.f16_mut()?,
        operation.shape,
        operation.start_position,
        operation.tokens,
    )
    .map_err(|error| cuda_error("launch prefill KV append", error))
}

fn launch_kv_append_chunk_q8(operation: KvAppendChunk<'_>) -> Result<(), BackendError> {
    kv_append_chunk_q8(
        operation.stream,
        operation.key.f32()?,
        operation.value.f32()?,
        operation.key_cache.bytes_mut()?,
        operation.value_cache.bytes_mut()?,
        operation.shape,
        operation.start_position,
        operation.tokens,
    )
    .map_err(|error| cuda_error("launch prefill KV append", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_kv_span(
    stream: &Stream,
    key: &CudaBuffer,
    value: &CudaBuffer,
    table: &DeviceBuffer<KvSpanDescriptor>,
    shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    position: Position<'_, CudaBuffer>,
    error: &mut DeviceBuffer<u32>,
    operation: &'static str,
) -> Result<(), BackendError> {
    let key = key.f32()?;
    let value = value.f32()?;
    let result = match position {
        Position::Host(position) => {
            kv_append_span(stream, key, value, table, shape, cache_kind, position)
        }
        Position::Device(position) => kv_append_span_device_position(
            stream,
            key,
            value,
            table,
            shape,
            cache_kind,
            position.u32()?,
            error,
        ),
    };
    result.map_err(|error| cuda_error(operation, error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_kv_chunk_span(
    stream: &Stream,
    key: &CudaBuffer,
    value: &CudaBuffer,
    table: &DeviceBuffer<KvSpanDescriptor>,
    shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    start_position: usize,
    tokens: usize,
) -> Result<(), BackendError> {
    kv_append_chunk_span(
        stream,
        key.f32()?,
        value.f32()?,
        table,
        shape,
        cache_kind,
        start_position,
        tokens,
    )
    .map_err(|error| cuda_error("append KV span chunk", error))
}
