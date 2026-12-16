use super::*;

pub(super) fn u32_range(
    name: &'static str,
    offset: usize,
    count: usize,
    capacity: usize,
) -> Result<std::ops::Range<usize>, BackendError> {
    let end = offset
        .checked_add(count)
        .ok_or(BackendError::SizeOverflow { field: name })?;
    at_least_len(name, end, capacity)?;
    Ok(offset..end)
}

pub(super) fn active_f32_rows(rows: Rows<'_, CpuBuffer>) -> Result<&[f32], BackendError> {
    let source = rows.buffer().f32()?;
    at_least_len("row buffer", rows.elements(), source.len())?;
    Ok(&source[..rows.elements()])
}

pub(super) fn finite_argmax(input: &[f32]) -> u32 {
    let mut best_index = u32::MAX;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in input.iter().copied().enumerate() {
        if value.is_finite() && value > best_value {
            best_index = index as u32;
            best_value = value;
        }
    }
    best_index
}

pub(super) fn gemm_rows(
    input: &[f32],
    output: &mut [f32],
    weights: &[u8],
    shape: QuantMatrix,
    row_bytes: usize,
) -> Result<(), BackendError> {
    output
        .par_chunks_exact_mut(shape.rows())
        .enumerate()
        .try_for_each(|(token, output_row)| {
            let input_row = &input[token * shape.columns()..(token + 1) * shape.columns()];
            for (row, destination) in output_row.iter_mut().enumerate() {
                let row_start = row * row_bytes;
                *destination = dot_quantized_row(
                    input_row,
                    &weights[row_start..row_start + row_bytes],
                    shape.columns(),
                    shape.format(),
                );
            }
            Ok::<(), BackendError>(())
        })
}

pub(super) fn prefill_gemm_buffers<'a>(
    weights: &CpuBuffer,
    input: &'a CpuBuffer,
    output: &'a mut CpuBuffer,
    shape: QuantMatrix,
    tokens: usize,
) -> Result<(&'a [f32], &'a mut [f32]), BackendError> {
    check_layout("prefill GEMM weights", shape.layout()?, weights.layout)?;
    let input = input.f32()?;
    let output = output.f32_mut()?;
    let input_elements = tokens
        .checked_mul(shape.columns())
        .ok_or(BackendError::SizeOverflow {
            field: "prefill GEMM input elements",
        })?;
    let output_elements = tokens
        .checked_mul(shape.rows())
        .ok_or(BackendError::SizeOverflow {
            field: "prefill GEMM output elements",
        })?;
    at_least_len("prefill GEMM input", input_elements, input.len())?;
    at_least_len("prefill GEMM output", output_elements, output.len())?;
    Ok((&input[..input_elements], &mut output[..output_elements]))
}

pub(super) fn gemv_buffers<'a>(
    weights: &CpuBuffer,
    input: &'a CpuBuffer,
    output: &'a mut CpuBuffer,
    shape: QuantMatrix,
) -> Result<(&'a [f32], &'a mut [f32]), BackendError> {
    check_layout("GEMV weights", shape.layout()?, weights.layout)?;
    let input = input.f32()?;
    let output = output.f32_mut()?;
    exact_len("GEMV input", shape.columns(), input.len())?;
    exact_len("GEMV output", shape.rows(), output.len())?;
    Ok((input, output))
}

pub(super) struct RmsResidualBuffers<'a> {
    pub(super) left: &'a [f32],
    pub(super) right: &'a [f32],
    pub(super) weight: &'a [f32],
    pub(super) output: &'a mut [f32],
}

pub(super) struct RmsResidualStoreBuffers<'a> {
    pub(super) left: &'a [f32],
    pub(super) right: &'a [f32],
    pub(super) weight: &'a [f32],
    pub(super) residual: &'a mut [f32],
    pub(super) output: &'a mut [f32],
}

pub(super) struct EmbedBatchBuffers<'a> {
    pub(super) rows: &'a [u32],
    pub(super) table: &'a [u8],
    pub(super) output: &'a mut [f32],
    pub(super) row_bytes: usize,
}

pub(super) fn rms_residual_buffers<'a>(
    left: &'a CpuBuffer,
    right: &'a CpuBuffer,
    weight: &'a CpuBuffer,
    output: &'a mut CpuBuffer,
) -> Result<RmsResidualBuffers<'a>, BackendError> {
    Ok(RmsResidualBuffers {
        left: left.f32()?,
        right: right.f32()?,
        weight: weight.f32()?,
        output: output.f32_mut()?,
    })
}

pub(super) fn validate_rms_residual_lengths(
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    output: &[f32],
    shape: VectorShape,
) -> Result<(), BackendError> {
    let elements = shape.elements()?;
    exact_len("residual left", elements, left.len())?;
    exact_len("residual right", elements, right.len())?;
    exact_len("RMSNorm weight", shape.columns(), weight.len())?;
    exact_len("RMSNorm output", elements, output.len())?;
    Ok(())
}

pub(super) fn rms_residual_store_buffers<'a>(
    left: &'a CpuBuffer,
    right: &'a CpuBuffer,
    weight: &'a CpuBuffer,
    residual: &'a mut CpuBuffer,
    output: &'a mut CpuBuffer,
) -> Result<RmsResidualStoreBuffers<'a>, BackendError> {
    Ok(RmsResidualStoreBuffers {
        left: left.f32()?,
        right: right.f32()?,
        weight: weight.f32()?,
        residual: residual.f32_mut()?,
        output: output.f32_mut()?,
    })
}

pub(super) fn validate_rms_residual_store_lengths(
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    residual: &[f32],
    output: &[f32],
    shape: VectorShape,
) -> Result<(), BackendError> {
    let elements = shape.elements()?;
    exact_len("residual left", elements, left.len())?;
    exact_len("residual right", elements, right.len())?;
    exact_len("RMSNorm weight", shape.columns(), weight.len())?;
    exact_len("stored residual", elements, residual.len())?;
    exact_len("RMSNorm output", elements, output.len())?;
    Ok(())
}

pub(super) fn validate_kv_position(
    position: usize,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    if position >= shape.max_context() {
        return Err(BackendError::PositionOutOfBounds {
            position,
            max_context: shape.max_context(),
        });
    }
    Ok(())
}

pub(super) fn kv_append_buffers<'a>(
    key: &'a CpuBuffer,
    value: &'a CpuBuffer,
    shape: AttentionShape,
) -> Result<(&'a [f32], &'a [f32], usize), BackendError> {
    let key = key.f32()?;
    let value = value.f32()?;
    let projected = shape.projected_kv_elements()?;
    let cached = shape.cache_elements()?;
    exact_len("projected key", projected, key.len())?;
    exact_len("projected value", projected, value.len())?;
    Ok((key, value, cached))
}

pub(super) fn validate_kv_chunk_position(
    start_position: usize,
    tokens: usize,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    validate_attention_range(
        start_position,
        tokens,
        &[shape.max_context()],
        "prefill KV end position",
    )
    .map(|_| ())
}

pub(super) fn kv_append_chunk_buffers<'a>(
    key: &'a CpuBuffer,
    value: &'a CpuBuffer,
    shape: AttentionShape,
    tokens: usize,
) -> Result<(&'a [f32], &'a [f32], usize), BackendError> {
    let key = key.f32()?;
    let value = value.f32()?;
    let projected =
        shape
            .projected_kv_elements()?
            .checked_mul(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "prefill projected KV elements",
            })?;
    exact_len("prefill projected key", projected, key.len())?;
    exact_len("prefill projected value", projected, value.len())?;
    let cached = shape.cache_elements()?;
    Ok((key, value, cached))
}

pub(super) fn embed_batch_buffers<'a>(
    table: &'a CpuBuffer,
    rows: &'a CpuBuffer,
    output: &'a mut CpuBuffer,
    shape: QuantMatrix,
    tokens: usize,
) -> Result<EmbedBatchBuffers<'a>, BackendError> {
    let rows = rows.u32()?;
    exact_len("prefill embedding rows", tokens, rows.len())?;
    check_layout("prefill embedding table", shape.layout()?, table.layout)?;
    let table = table.bytes()?;
    let output = output.f32_mut()?;
    let output_elements =
        tokens
            .checked_mul(shape.columns())
            .ok_or(BackendError::SizeOverflow {
                field: "prefill embedding output elements",
            })?;
    exact_len("prefill embedding output", output_elements, output.len())?;
    let row_bytes = shape.row_bytes()?;
    Ok(EmbedBatchBuffers {
        rows,
        table,
        output,
        row_bytes,
    })
}

pub(super) fn gemv_rows(
    input: &[f32],
    output: &mut [f32],
    weights: &[u8],
    shape: QuantMatrix,
    row_bytes: usize,
) -> Result<(), BackendError> {
    weights
        .par_chunks_exact(row_bytes)
        .zip(output.par_iter_mut())
        .try_for_each(|(row_data, destination)| {
            *destination = dot_quantized_row(input, row_data, shape.columns(), shape.format());
            Ok::<(), BackendError>(())
        })
}

fn dot_quantized_row(input: &[f32], row_data: &[u8], columns: usize, format: QuantFormat) -> f32 {
    let block_elements = format.block_elements();
    let mut decoded = [0.0_f32; 256];
    let mut sum = 0.0_f32;
    for (block_index, block) in row_data.chunks_exact(format.block_bytes()).enumerate() {
        super::verify_ops::decode_block(format, block, &mut decoded);
        let start = block_index * block_elements;
        sum = decoded[..block_elements]
            .iter()
            .zip(&input[start..start + block_elements])
            .fold(sum, |sum, (weight, value)| weight.mul_add(*value, sum));
    }
    debug_assert_eq!(
        columns,
        row_data.len() / format.block_bytes() * block_elements
    );
    sum
}

pub(super) fn rms_norm_rows(
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
    shape: VectorShape,
    epsilon: f32,
) {
    for (input_row, output_row) in input
        .chunks_exact(shape.columns())
        .zip(output.chunks_exact_mut(shape.columns()))
    {
        let square_sum = input_row
            .iter()
            .fold(0.0_f32, |sum, value| value.mul_add(*value, sum));
        let inverse_rms = (square_sum / shape.columns() as f32 + epsilon)
            .sqrt()
            .recip();
        for ((destination, value), scale) in output_row.iter_mut().zip(input_row).zip(weight) {
            *destination = *value * *scale * inverse_rms;
        }
    }
}

pub(super) fn rms_residual_rows(
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    output: &mut [f32],
    shape: VectorShape,
    epsilon: f32,
) {
    for row in 0..shape.rows() {
        let start = row * shape.columns();
        let end = start + shape.columns();
        let square_sum =
            left[start..end]
                .iter()
                .zip(&right[start..end])
                .fold(0.0_f32, |sum, (left, right)| {
                    let value = left + right;
                    value.mul_add(value, sum)
                });
        let inverse_rms = (square_sum / shape.columns() as f32 + epsilon)
            .sqrt()
            .recip();
        for column in 0..shape.columns() {
            output[start + column] =
                (left[start + column] + right[start + column]) * weight[column] * inverse_rms;
        }
    }
}

pub(super) fn rms_residual_store_rows(
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    residual: &mut [f32],
    output: &mut [f32],
    shape: VectorShape,
    epsilon: f32,
) {
    for ((destination, left), right) in residual.iter_mut().zip(left).zip(right) {
        *destination = left + right;
    }
    rms_norm_rows(residual, weight, output, shape, epsilon);
}

pub(super) fn build_rope_inverse_frequencies(
    head_dim: usize,
    theta: f32,
    frequency_factors: Option<&[f32]>,
) -> Result<Vec<f64>, BackendError> {
    validate_positive("RoPE theta", theta)?;
    let half = head_dim / 2;
    if let Some(factors) = frequency_factors {
        exact_len("RoPE frequency factors", half, factors.len())?;
        for &factor in factors {
            validate_positive("RoPE frequency factor", factor)?;
        }
    }
    let mut inverse = Vec::new();
    inverse
        .try_reserve_exact(half)
        .map_err(|error| BackendError::operation("allocate RoPE inverse frequencies", error))?;
    for pair in 0..half {
        let factor = frequency_factors
            .map(|factors| f64::from(factors[pair]))
            .unwrap_or(1.0);
        inverse.push(math::rope_pow64(theta, -2.0 * pair as f64 / head_dim as f64) / factor);
    }
    Ok(inverse)
}

pub(super) fn rope_values(
    values: &mut [f32],
    position: usize,
    shape: RopeShape,
    half: usize,
    frequencies: &[f64],
    pairing: RopePairing,
) -> Result<(), BackendError> {
    for token in 0..shape.tokens() {
        for head in 0..shape.heads() {
            let base = (token * shape.heads() + head) * shape.head_dim();
            for (pair, frequency) in frequencies.iter().take(half).copied().enumerate() {
                let token_position =
                    position
                        .checked_add(token)
                        .ok_or(BackendError::SizeOverflow {
                            field: "RoPE position",
                        })?;
                let angle = token_position as f64 * frequency;
                let (sine, cosine) = math::sin_cos64(angle);
                let (first_index, second_index) = match pairing {
                    RopePairing::HalfSplit => (base + pair, base + pair + half),
                    RopePairing::Adjacent => (base + pair * 2, base + pair * 2 + 1),
                };
                let first = f64::from(values[first_index]);
                let second = f64::from(values[second_index]);
                values[first_index] = (first * cosine - second * sine) as f32;
                values[second_index] = (first * sine + second * cosine) as f32;
            }
        }
    }
    Ok(())
}

pub(super) fn append_kv_by_storage(
    key: &[f32],
    value: &[f32],
    key_cache: &mut CpuBuffer,
    value_cache: &mut CpuBuffer,
    spec: KvChunkSpec,
    operation: &'static str,
) -> Result<(), BackendError> {
    match key_cache.layout.storage() {
        BufferStorage::F32 => append_kv_chunk_f32(key, value, key_cache, value_cache, spec),
        BufferStorage::F16 => append_kv_chunk_f16(key, value, key_cache, value_cache, spec),
        BufferStorage::Q8Kv => append_kv_chunk_q8(key, value, key_cache, value_cache, spec),
        storage => Err(storage_error(operation, storage)),
    }
}

#[derive(Clone, Copy)]
pub(super) struct KvChunkSpec {
    cached: usize,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
}

impl KvChunkSpec {
    pub(super) fn new(
        cached: usize,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Self {
        Self {
            cached,
            shape,
            start_position,
            tokens,
        }
    }
}

fn for_each_kv_row(
    key: &[f32],
    value: &[f32],
    spec: KvChunkSpec,
    mut store: impl FnMut(usize, &[f32], &[f32]),
) {
    let KvChunkSpec {
        shape,
        start_position,
        tokens,
        ..
    } = spec;
    let head_dim = shape.head_dim();
    for token in 0..tokens {
        for head in 0..shape.n_head_kv() {
            let source = (token * shape.n_head_kv() + head) * head_dim;
            let target = (head * shape.max_context() + start_position + token) * head_dim;
            store(
                target,
                &key[source..source + head_dim],
                &value[source..source + head_dim],
            );
        }
    }
}

fn append_kv_chunk_f32(
    key: &[f32],
    value: &[f32],
    key_cache: &mut CpuBuffer,
    value_cache: &mut CpuBuffer,
    spec: KvChunkSpec,
) -> Result<(), BackendError> {
    let key_cache = key_cache.f32_mut()?;
    let value_cache = value_cache.f32_mut()?;
    exact_len("key cache", spec.cached, key_cache.len())?;
    exact_len("value cache", spec.cached, value_cache.len())?;
    for_each_kv_row(key, value, spec, |target, key_row, value_row| {
        key_cache[target..target + key_row.len()].copy_from_slice(key_row);
        value_cache[target..target + value_row.len()].copy_from_slice(value_row);
    });
    Ok(())
}

fn append_kv_chunk_f16(
    key: &[f32],
    value: &[f32],
    key_cache: &mut CpuBuffer,
    value_cache: &mut CpuBuffer,
    spec: KvChunkSpec,
) -> Result<(), BackendError> {
    let key_cache = key_cache.f16_mut()?;
    let value_cache = value_cache.f16_mut()?;
    exact_len("key cache", spec.cached, key_cache.len())?;
    exact_len("value cache", spec.cached, value_cache.len())?;
    for_each_kv_row(key, value, spec, |target, key_row, value_row| {
        for (dimension, (key, value)) in key_row.iter().zip(value_row).enumerate() {
            key_cache[target + dimension] = f16::from_f32(*key);
            value_cache[target + dimension] = f16::from_f32(*value);
        }
    });
    Ok(())
}

fn append_kv_chunk_q8(
    key: &[f32],
    value: &[f32],
    key_cache: &mut CpuBuffer,
    value_cache: &mut CpuBuffer,
    spec: KvChunkSpec,
) -> Result<(), BackendError> {
    let key_cache = key_cache.bytes_mut()?;
    let value_cache = value_cache.bytes_mut()?;
    let bytes = spec.cached / 32 * 34;
    exact_len("Q8 key cache", bytes, key_cache.len())?;
    exact_len("Q8 value cache", bytes, value_cache.len())?;
    for_each_kv_row(key, value, spec, |target, key_row, value_row| {
        q8_kv_store(key_cache, target, key_row);
        q8_kv_store(value_cache, target, value_row);
    });
    Ok(())
}

pub(super) fn validate_attention_range(
    start_position: usize,
    tokens: usize,
    bounds: &[usize],
    overflow_field: &'static str,
) -> Result<usize, BackendError> {
    let end_position = start_position
        .checked_add(tokens)
        .ok_or(BackendError::SizeOverflow {
            field: overflow_field,
        })?;
    for &max_context in bounds {
        if end_position > max_context {
            return Err(BackendError::PositionOutOfBounds {
                position: end_position - 1,
                max_context,
            });
        }
    }
    Ok(end_position)
}

pub(super) fn validate_attention_buffers(
    query: &[f32],
    output: &[f32],
    key_cache: &CpuBuffer,
    value_cache: &CpuBuffer,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    let query_elements = shape.query_elements()?;
    let cache_elements = shape.cache_elements()?;
    exact_len("attention query", query_elements, query.len())?;
    exact_len(
        "attention key cache",
        cache_elements,
        key_cache.layout.elements(),
    )?;
    exact_len(
        "attention value cache",
        cache_elements,
        value_cache.layout.elements(),
    )?;
    exact_len("attention output", query_elements, output.len())
}

pub(super) fn validate_prefill_attention_buffers(
    query: &[f32],
    output: &[f32],
    key_cache: &CpuBuffer,
    value_cache: &CpuBuffer,
    shape: AttentionShape,
    tokens: usize,
) -> Result<(), BackendError> {
    let block_elements =
        tokens
            .checked_mul(shape.query_elements()?)
            .ok_or(BackendError::SizeOverflow {
                field: "prefill attention block elements",
            })?;
    exact_len("prefill attention query", block_elements, query.len())?;
    exact_len("prefill attention output", block_elements, output.len())?;
    let cache_elements = shape.cache_elements()?;
    exact_len(
        "prefill attention key cache",
        cache_elements,
        key_cache.layout.elements(),
    )?;
    exact_len(
        "prefill attention value cache",
        cache_elements,
        value_cache.layout.elements(),
    )
}

pub(super) fn prepare_kv_chunk_span(
    target: &KvWriteSpan<'_, CpuBuffer>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<(AttentionShape, usize), BackendError> {
    validate_kv_chunk_position(start_position, tokens, shape)?;
    let local_start = target.local_range(start_position, tokens)?.start;
    let physical_shape = shape.with_max_context(target.capacity_token_count())?;
    Ok((physical_shape, local_start))
}

pub(super) fn validate_kv_span_buffers(
    key_cache: &CpuBuffer,
    value_cache: &CpuBuffer,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    if key_cache.layout.storage() != value_cache.layout.storage() {
        return Err(BackendError::operation(
            "write KV span",
            "key and value storage differ",
        ));
    }
    let expected = expected_kv_span_layout(key_cache.layout.storage(), shape)?;
    check_layout("KV span key", expected, key_cache.layout)?;
    check_layout("KV span value", expected, value_cache.layout)
}

fn expected_kv_span_layout(
    storage: BufferStorage,
    shape: AttentionShape,
) -> Result<BufferLayout, BackendError> {
    let elements = shape.cache_elements()?;
    match storage {
        BufferStorage::F32 => BufferLayout::f32(elements),
        BufferStorage::F16 => BufferLayout::f16(elements),
        BufferStorage::Q8Kv if !shape.head_dim().is_multiple_of(32) => {
            Err(BackendError::NotDivisible {
                field: "KV head_dim",
                value: shape.head_dim(),
                divisor: 32,
            })
        }
        BufferStorage::Q8Kv => BufferLayout::q8_kv(elements),
        storage => Err(storage_error("write KV span", storage)),
    }
}

pub(super) fn prefill_span_buffers<'a>(
    query: &'a [f32],
    output: &'a mut [f32],
    shape: AttentionShape,
    tokens: usize,
) -> Result<(&'a [f32], &'a mut [f32]), BackendError> {
    let elements =
        tokens
            .checked_mul(shape.query_elements()?)
            .ok_or(BackendError::SizeOverflow {
                field: "prefill span attention elements",
            })?;
    at_least_len("span prefill attention query", elements, query.len())?;
    at_least_len("span prefill attention output", elements, output.len())?;
    Ok((&query[..elements], &mut output[..elements]))
}

pub(super) fn validate_span_attention_buffers(
    query: &[f32],
    output: &[f32],
    cache: &KvReadView<'_, CpuBuffer>,
    shape: AttentionShape,
    tokens: usize,
) -> Result<(), BackendError> {
    let query_elements =
        tokens
            .checked_mul(shape.query_elements()?)
            .ok_or(BackendError::SizeOverflow {
                field: "span attention query elements",
            })?;
    exact_len("span attention query", query_elements, query.len())?;
    exact_len("span attention output", query_elements, output.len())?;
    validate_span_cache_buffers(cache, shape)?;
    Ok(())
}

fn validate_span_cache_buffers(
    cache: &KvReadView<'_, CpuBuffer>,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    let first = cache
        .spans()
        .first()
        .ok_or_else(|| BackendError::operation("read KV spans", "the view has no spans"))?;
    let storage = first.key().layout.storage();
    validate_kv_span_buffers(
        first.key(),
        first.value(),
        shape.with_max_context(first.capacity_token_count())?,
    )?;
    for span in cache.spans().iter().skip(1) {
        if span.key().layout.storage() != storage {
            return Err(BackendError::operation(
                "read KV spans",
                "span storage differs",
            ));
        }
        validate_kv_span_buffers(
            span.key(),
            span.value(),
            shape.with_max_context(span.capacity_token_count())?,
        )?;
    }
    Ok(())
}

fn cache_value(
    buffer: &CpuBuffer,
    index: usize,
    operation: &'static str,
) -> Result<f32, BackendError> {
    match &buffer.storage {
        CpuStorage::F32(values) => Ok(values[index]),
        CpuStorage::F16(values) => Ok(values[index].to_f32()),
        CpuStorage::Bytes(values) if buffer.layout.storage() == BufferStorage::Q8Kv => {
            Ok(q8_kv_load(values, index))
        }
        _ => Err(storage_error(operation, buffer.layout.storage())),
    }
}

fn span_cache_value(
    cache: &KvReadView<'_, CpuBuffer>,
    kv_head: usize,
    position: usize,
    dimension: usize,
    shape: AttentionShape,
    key: bool,
) -> Result<f32, BackendError> {
    let (span, local_position) =
        cache
            .span_for_position(position)
            .ok_or(BackendError::PositionOutOfBounds {
                position,
                max_context: cache.mapped_tokens(),
            })?;
    let row = kv_head
        .checked_mul(span.capacity_token_count())
        .and_then(|value| value.checked_add(local_position))
        .ok_or(BackendError::SizeOverflow {
            field: "KV span row index",
        })?;
    let index = row
        .checked_mul(shape.head_dim())
        .and_then(|value| value.checked_add(dimension))
        .ok_or(BackendError::SizeOverflow {
            field: "KV span element index",
        })?;
    let buffer = if key { span.key() } else { span.value() };
    cache_value(
        buffer,
        index,
        if key {
            "read span attention key cache"
        } else {
            "read span attention value cache"
        },
    )
}

pub(super) fn attention_span_rows(
    query: &[f32],
    cache: &KvReadView<'_, CpuBuffer>,
    output: &mut [f32],
    shape: AttentionShape,
    positions: Range<usize>,
) -> Result<(), BackendError> {
    online_softmax_attention(
        query,
        output,
        shape,
        positions,
        |kv_head, position, dimension, key| {
            span_cache_value(cache, kv_head, position, dimension, shape, key)
        },
    )
}

pub(super) fn attention_rows(
    query: &[f32],
    key_cache: &CpuBuffer,
    value_cache: &CpuBuffer,
    output: &mut [f32],
    shape: AttentionShape,
    positions: Range<usize>,
    (key_operation, value_operation): (&'static str, &'static str),
) -> Result<(), BackendError> {
    online_softmax_attention(
        query,
        output,
        shape,
        positions,
        |kv_head, position, dimension, key| {
            let index = (kv_head * shape.max_context() + position) * shape.head_dim() + dimension;
            if key {
                cache_value(key_cache, index, key_operation)
            } else {
                cache_value(value_cache, index, value_operation)
            }
        },
    )
}

/// Online-softmax attention over `positions`. `load(kv_head, position,
/// dimension, key)` reads one key (`key == true`) or value element.
fn online_softmax_attention(
    query: &[f32],
    output: &mut [f32],
    shape: AttentionShape,
    positions: Range<usize>,
    mut load: impl FnMut(usize, usize, usize, bool) -> Result<f32, BackendError>,
) -> Result<(), BackendError> {
    let group_size = shape.n_head() / shape.n_head_kv();
    let scale = (shape.head_dim() as f32).sqrt().recip();
    let mut numerator = vec![0.0_f32; shape.head_dim()];
    for (token, query_position) in positions.enumerate() {
        let context_length = query_position + 1;
        for query_head in 0..shape.n_head() {
            numerator.fill(0.0);
            let query_base = (token * shape.n_head() + query_head) * shape.head_dim();
            let kv_head = query_head / group_size;
            let mut running_max = f32::NEG_INFINITY;
            let mut running_sum = 0.0_f32;
            for position in 0..context_length {
                let mut dot = 0.0_f32;
                for dimension in 0..shape.head_dim() {
                    dot = query[query_base + dimension]
                        .mul_add(load(kv_head, position, dimension, true)?, dot);
                }
                let score = dot * scale;
                let next_max = running_max.max(score);
                let previous_scale = if running_sum == 0.0 {
                    0.0
                } else {
                    math::exp(running_max - next_max)
                };
                let score_scale = math::exp(score - next_max);
                running_sum = running_sum * previous_scale + score_scale;
                for (dimension, numerator) in numerator.iter_mut().enumerate() {
                    *numerator = *numerator * previous_scale
                        + score_scale * load(kv_head, position, dimension, false)?;
                }
                running_max = next_max;
            }
            for (destination, numerator) in output[query_base..query_base + shape.head_dim()]
                .iter_mut()
                .zip(&numerator)
            {
                *destination = *numerator / running_sum;
            }
        }
    }
    Ok(())
}

pub(super) fn embedding_row(rows: &[u32], row_count: usize) -> Result<usize, BackendError> {
    exact_len("embedding row", 1, rows.len())?;
    let row = usize::try_from(rows[0]).map_err(|_| BackendError::SizeOverflow {
        field: "embedding row",
    })?;
    if row >= row_count {
        return Err(BackendError::RowOutOfBounds {
            row,
            rows: row_count,
        });
    }
    Ok(row)
}

pub(super) fn embed_rows_batch(
    rows: &[u32],
    table: &[u8],
    output: &mut [f32],
    shape: QuantMatrix,
    row_bytes: usize,
    tokens: usize,
) -> Result<(), BackendError> {
    for (token, row) in rows.iter().copied().enumerate().take(tokens) {
        let row = usize::try_from(row).map_err(|_| BackendError::SizeOverflow {
            field: "prefill embedding row",
        })?;
        if row >= shape.rows() {
            return Err(BackendError::RowOutOfBounds {
                row,
                rows: shape.rows(),
            });
        }
        let start = row * row_bytes;
        let decoded = dequant(
            &table[start..start + row_bytes],
            shape.columns(),
            shape.format(),
        )?;
        let output_start = token * shape.columns();
        output[output_start..output_start + shape.columns()].copy_from_slice(&decoded);
    }
    Ok(())
}
