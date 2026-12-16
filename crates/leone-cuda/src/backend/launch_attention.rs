use super::*;

struct AttentionDecodeArgs<'a> {
    stream: &'a Stream,
    query: &'a CudaBuffer,
    key_cache: &'a CudaBuffer,
    value_cache: &'a CudaBuffer,
    output: &'a mut CudaBuffer,
    scratch: &'a mut AttentionScratch,
    prepared_output: Option<&'a mut GemvScratch>,
    shape: crate::AttentionShape,
}

pub(super) fn attention_prepares_output(shape: AttentionShape) -> bool {
    shape.head_dim() == PREPARED_ATTENTION_HEAD_DIM
}

pub(super) fn prepare_scalar_attention_scratch(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    cuda_shape: crate::AttentionShape,
) -> Result<(bool, usize), BackendError> {
    ensure_attention_scratch(backend, shape, cuda_shape)?;
    let prepared = attention_prepares_output(shape);
    let output_key = shape.query_elements()?;
    ensure_attention_output_scratch(backend, prepared, output_key)?;
    Ok((prepared, output_key))
}

pub(super) fn ensure_attention_scratch(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    cuda_shape: crate::AttentionShape,
) -> Result<(), BackendError> {
    if !backend.attention_scratch.contains_key(&shape) {
        let scratch = AttentionScratch::new(&backend.context, cuda_shape)
            .map_err(|error| cuda_error("allocate attention scratch", error))?;
        backend.attention_scratch.insert(shape, scratch);
    }
    Ok(())
}

fn ensure_attention_output_scratch(
    backend: &mut CudaBackend,
    prepared: bool,
    output_key: usize,
) -> Result<(), BackendError> {
    if prepared && !backend.gemv_scratch.contains_key(&output_key) {
        let scratch = GemvScratch::new_multi(&backend.context, output_key, 1)
            .map_err(|error| cuda_error("allocate attention q8_1 scratch", error))?;
        backend.gemv_scratch.insert(output_key, scratch);
    }
    Ok(())
}

pub(super) fn ensure_verify_attention_scratch(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    cuda_shape: crate::AttentionShape,
    positions: usize,
) -> Result<(), BackendError> {
    let key = (shape, positions);
    if !backend.verify_attention_scratch.contains_key(&key) {
        let scratch = AttentionScratch::new_multi(&backend.context, cuda_shape, positions)
            .map_err(|error| cuda_error("allocate verifier attention scratch", error))?;
        backend.verify_attention_scratch.insert(key, scratch);
    }
    Ok(())
}

pub(super) fn verify_attention_bytes(
    shape: AttentionShape,
    dtype: leone::KvCacheDtype,
    positions: usize,
) -> Result<usize, BackendError> {
    if dtype == leone::KvCacheDtype::Q8 {
        return Err(BackendError::operation(
            "plan verifier attention",
            "CUDA verifier attention requires FP32 or FP16 KV",
        ));
    }
    let shape = attention_shape(shape)?;
    let attention = AttentionScratch::required_bytes(shape, positions)
        .map_err(|error| cuda_error("bound verifier attention scratch", error))?;
    BufferLayout::f32(VectorShape::new(positions, shape.query_elements())?.elements()?)?;
    attention
        .checked_add(verify_attention_epilogue_bytes(shape, positions)?)
        .ok_or(BackendError::SizeOverflow {
            field: "verifier attention scratch bytes",
        })
}

fn verify_attention_epilogue_bytes(
    shape: crate::AttentionShape,
    positions: usize,
) -> Result<usize, BackendError> {
    if !crate::cuda::verifier_attention_prepares_output(shape) {
        return Ok(0);
    }
    GemvScratch::required_bytes(shape.query_elements(), positions)
        .map_err(|error| cuda_error("bound verifier attention output scratch", error))
}

pub(super) fn prepare_verify_attention_output(
    backend: &mut CudaBackend,
    prepares_output: bool,
    shape: AttentionShape,
    positions: usize,
) -> Result<(), BackendError> {
    if !prepares_output {
        return Ok(());
    }
    let output_key = shape.query_elements()?;
    let gemv_key = (output_key, positions);
    if !backend.gemm_rows_scratch.contains_key(&gemv_key) {
        let gemv_scratch = GemvScratch::new_multi(&backend.context, output_key, positions)
            .map_err(|error| cuda_error("allocate verifier attention q8_1 scratch", error))?;
        backend.gemm_rows_scratch.insert(gemv_key, gemv_scratch);
    }
    Ok(())
}

pub(super) fn verifier_output_scratch<'a>(
    scratches: &'a mut BTreeMap<(usize, usize), GemvScratch>,
    shape: AttentionShape,
    positions: usize,
    prepares_output: bool,
    operation: &'static str,
) -> Result<Option<&'a mut GemvScratch>, BackendError> {
    if !prepares_output {
        return Ok(None);
    }
    scratches
        .get_mut(&(shape.query_elements()?, positions))
        .map(Some)
        .ok_or_else(|| BackendError::operation(operation, "missing entry"))
}

pub(super) fn verifier_storage(
    operation: &'static str,
    storage: BufferStorage,
) -> Result<VerifierStorage, BackendError> {
    match storage {
        BufferStorage::F32 => Ok(VerifierStorage::F32),
        BufferStorage::F16 => Ok(VerifierStorage::F16),
        _ => Err(storage_error(operation, storage)),
    }
}

pub(super) fn verifier_attention_inputs<'a>(
    query: &'a CudaBuffer,
    key_cache: &'a CudaBuffer,
    value_cache: &'a CudaBuffer,
) -> Result<(&'a DeviceBuffer<f32>, VerifierCache<'a>), BackendError> {
    let storage = verifier_storage("read verifier KV cache", key_cache.layout.storage())?;
    let query = query.f32()?;
    let cache = match storage {
        VerifierStorage::F32 => VerifierCache::F32(key_cache.f32()?, value_cache.f32()?),
        VerifierStorage::F16 => VerifierCache::F16(key_cache.f16()?, value_cache.f16()?),
    };
    Ok((query, cache))
}

fn launch_attention_decode(
    args: AttentionDecodeArgs<'_>,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    let cache = attention_cache_pair(args.key_cache, args.value_cache)?;
    let position = match position {
        Position::Host(position) => Position::Host(position),
        Position::Device(position) => Position::Device(position.u32()?),
    };
    attention_decode(
        args.stream,
        args.query.f32()?,
        cache,
        args.output.f32_mut()?,
        args.scratch,
        args.prepared_output,
        args.shape,
        position,
    )
    .map_err(|error| match error {
        crate::Error::SizeOverflow { field } => BackendError::SizeOverflow { field },
        error => cuda_error("launch attention", error),
    })
}

fn attention_cache_pair<'a>(
    key: &'a CudaBuffer,
    value: &'a CudaBuffer,
) -> Result<KvCacheRef<'a>, BackendError> {
    if key.layout.storage() != value.layout.storage() {
        return Err(storage_error("read KV value cache", value.layout.storage()));
    }
    match (key.layout.storage(), &key.storage, &value.storage) {
        (BufferStorage::F32, CudaStorage::F32(key), CudaStorage::F32(value)) => {
            Ok(KvCacheRef::F32(key, value))
        }
        (BufferStorage::F16, CudaStorage::F16(key), CudaStorage::F16(value)) => {
            Ok(KvCacheRef::F16(key, value))
        }
        (BufferStorage::Q8Kv, CudaStorage::Bytes(key), CudaStorage::Bytes(value)) => {
            Ok(KvCacheRef::Q8(key, value))
        }
        _ => Err(BackendError::operation(
            "read KV cache",
            "key and value buffers require one KV storage format",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_attention_prefill(
    handle: &CublasLt,
    stream: &Stream,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<(), BackendError> {
    match key_cache.layout.storage() {
        BufferStorage::F32 => launch_attention_prefill_f32(
            handle,
            stream,
            query,
            key_cache,
            value_cache,
            output,
            shape,
            start_position,
            tokens,
            scratch,
        ),
        BufferStorage::F16 => launch_attention_prefill_f16(
            handle,
            stream,
            query,
            key_cache,
            value_cache,
            output,
            shape,
            start_position,
            tokens,
            scratch,
        ),
        BufferStorage::Q8Kv => launch_attention_prefill_q8(
            handle,
            stream,
            query,
            key_cache,
            value_cache,
            output,
            shape,
            start_position,
            tokens,
            scratch,
        ),
        storage => Err(storage_error("read prefill KV cache", storage)),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_attention_prefill_f32(
    handle: &CublasLt,
    stream: &Stream,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<(), BackendError> {
    attention_prefill_f32(
        handle,
        stream,
        query.f32()?,
        key_cache.f32()?,
        value_cache.f32()?,
        output.f32_mut()?,
        shape,
        start_position,
        tokens,
        scratch,
    )
    .map_err(|error| cuda_error("run prefill attention", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_attention_prefill_f16(
    handle: &CublasLt,
    stream: &Stream,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<(), BackendError> {
    attention_prefill_f16(
        handle,
        stream,
        query.f32()?,
        key_cache.f16()?,
        value_cache.f16()?,
        output.f32_mut()?,
        shape,
        start_position,
        tokens,
        scratch,
    )
    .map_err(|error| cuda_error("run prefill attention", error))
}

#[allow(clippy::too_many_arguments)]
fn launch_attention_prefill_q8(
    handle: &CublasLt,
    stream: &Stream,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<(), BackendError> {
    attention_prefill_q8(
        handle,
        stream,
        query.f32()?,
        key_cache.bytes()?,
        value_cache.bytes()?,
        output.f32_mut()?,
        shape,
        start_position,
        tokens,
        scratch,
    )
    .map_err(|error| cuda_error("run prefill attention", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_backend_attention_prefill_span(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::AttentionShape,
    start_position: usize,
    tokens: usize,
    cache_kind: BufferStorage,
    table_index: usize,
) -> Result<(), BackendError> {
    let handle = backend.cublaslt.as_ref().ok_or_else(|| {
        BackendError::operation("run span prefill attention", "cuBLASLt is not prepared")
    })?;
    let table = span_table_from_parts(
        backend.graph_capture_active,
        &backend.graph_span_tables,
        &backend.eager_span_tables,
        table_index,
    )?;
    let scratch = backend.prefill_scratch.as_mut().ok_or_else(|| {
        BackendError::operation(
            "run span prefill attention",
            "prefill workspace is not prepared",
        )
    })?;
    map_cuda_result(
        crate::cuda::attention_rows::attention_prefill_spans(
            handle,
            &backend.stream,
            query.f32()?,
            table,
            output.f32_mut()?,
            shape,
            start_position,
            tokens,
            scratch,
            cache_kind,
        ),
        "run span prefill attention",
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_backend_verify_attention_span(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: AttentionShape,
    positions: usize,
    prepares_output: bool,
    cuda_shape: crate::AttentionShape,
    cache_kind: VerifierStorage,
    table_index: usize,
    start_position: usize,
) -> Result<(), BackendError> {
    let CudaBackend {
        stream,
        gemm_rows_scratch,
        verify_attention_scratch,
        eager_span_tables,
        graph_span_tables,
        graph_capture_active,
        ..
    } = backend;
    let scratch = verify_attention_scratch
        .get_mut(&(shape, positions))
        .ok_or_else(|| {
            BackendError::operation("find span verifier attention scratch", "missing entry")
        })?;
    let prepared_output = verifier_output_scratch(
        gemm_rows_scratch,
        shape,
        positions,
        prepares_output,
        "find span verifier attention q8_1 scratch",
    )?;
    let table = span_table_from_parts(
        *graph_capture_active,
        graph_span_tables,
        eager_span_tables,
        table_index,
    )?;
    map_cuda_result(
        crate::cuda::verify_attention(
            stream,
            query.f32()?,
            VerifierCache::Spans(table, cache_kind),
            output.f32_mut()?,
            scratch,
            prepared_output,
            cuda_shape,
            start_position,
            positions,
        ),
        "launch span verifier attention",
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_backend_attention_decode_span(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: AttentionShape,
    output_key: usize,
    prepared: bool,
    cuda_shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    table_index: usize,
    position: Position<'_, CudaBuffer>,
    mapped_tokens: usize,
) -> Result<(), BackendError> {
    let CudaBackend {
        stream,
        gemv_scratch,
        prepared_gemv_inputs,
        attention_scratch,
        eager_span_tables,
        graph_span_tables,
        graph_capture_active,
        span_error,
        ..
    } = backend;
    let scratch = attention_scratch
        .get_mut(&shape)
        .ok_or_else(|| BackendError::operation("find span attention scratch", "missing entry"))?;
    let prepared_output = if prepared {
        prepared_gemv_inputs.remove(&output_key);
        gemv_scratch.get_mut(&output_key)
    } else {
        None
    };
    let table = span_table_from_parts(
        *graph_capture_active,
        graph_span_tables,
        eager_span_tables,
        table_index,
    )?;
    run_attention_decode_spans(
        stream,
        query,
        table,
        output,
        scratch,
        prepared_output,
        cuda_shape,
        cache_kind,
        position,
        mapped_tokens,
        span_error,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_attention_decode_spans(
    stream: &Stream,
    query: &CudaBuffer,
    table: &DeviceBuffer<KvSpanDescriptor>,
    output: &mut CudaBuffer,
    scratch: &mut AttentionScratch,
    prepared_output: Option<&mut GemvScratch>,
    shape: crate::AttentionShape,
    cache_kind: BufferStorage,
    position: Position<'_, CudaBuffer>,
    mapped_tokens: usize,
    span_error: &mut DeviceBuffer<u32>,
) -> Result<(), BackendError> {
    let query = query.f32()?;
    let output = output.f32_mut()?;
    let position = match position {
        Position::Host(position) => SpanAttentionPosition::Host {
            context_length: attention_context_length(position)?,
        },
        Position::Device(position) => SpanAttentionPosition::Device {
            position: position.u32()?,
            mapped_tokens,
            error: span_error,
        },
    };
    attention_decode_spans(
        stream,
        query,
        table,
        output,
        scratch,
        prepared_output,
        shape,
        cache_kind,
        position,
    )
    .map_err(|error| cuda_error("launch span attention", error))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_attention_decode(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    key_cache: &CudaBuffer,
    value_cache: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: AttentionShape,
    output_key: usize,
    prepared: bool,
    cuda_shape: crate::AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    let scratch = backend
        .attention_scratch
        .get_mut(&shape)
        .ok_or_else(|| BackendError::operation("find attention scratch", "missing entry"))?;
    let prepared_output = if prepared {
        backend.prepared_gemv_inputs.remove(&output_key);
        backend.gemv_scratch.get_mut(&output_key)
    } else {
        None
    };
    launch_attention_decode(
        AttentionDecodeArgs {
            stream: &backend.stream,
            query,
            key_cache,
            value_cache,
            output,
            scratch,
            prepared_output,
            shape: cuda_shape,
        },
        position,
    )?;
    if prepared {
        backend.mark_prepared_input(output_key, output)?;
    }
    Ok(())
}
