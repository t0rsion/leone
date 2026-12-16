use super::*;

struct F16KvResults {
    actual: Vec<f32>,
    prepared_output: Vec<f32>,
    standalone_projection: Vec<f32>,
    prepared_projection: Vec<f32>,
}

struct F16DownstreamBuffers {
    weights: DeviceBuffer<u8>,
    prepared_output: DeviceBuffer<f32>,
    standalone_projection: DeviceBuffer<f32>,
    prepared_projection: DeviceBuffer<f32>,
    prepared_scratch: GemvScratch,
    standalone_scratch: GemvScratch,
}

struct Q8ChunkedPrefillResults {
    chunk_key_bytes: Vec<u8>,
    chunk_value_bytes: Vec<u8>,
    scalar_key_bytes: Vec<u8>,
    scalar_value_bytes: Vec<u8>,
    actual: Vec<f32>,
}

struct Q8ChunkedCache {
    chunk_key_bytes: Vec<u8>,
    chunk_value_bytes: Vec<u8>,
    scalar_key_bytes: Vec<u8>,
    scalar_value_bytes: Vec<u8>,
    chunk_keys: DeviceBuffer<u8>,
    chunk_values: DeviceBuffer<u8>,
}

struct Q8ChunkedCacheBuffers {
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    chunk_keys: DeviceBuffer<u8>,
    chunk_values: DeviceBuffer<u8>,
    scalar_keys: DeviceBuffer<u8>,
    scalar_values: DeviceBuffer<u8>,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn f16_kv_append_and_attention_match_rounded_oracle() -> TestResult {
    let shape = leone_cuda::AttentionShape::new(4, 2, 128, 17)?;
    let query = random_f32(shape.query_elements(), 0x6631_365f_7175_6572, -0.5..0.5);
    let keys = random_f32(shape.cache_elements(), 0x6631_365f_6b65_7973, -0.5..0.5);
    let values = random_f32(shape.cache_elements(), 0x6631_365f_7661_6c73, -0.5..0.5);
    let F16KvResults {
        actual,
        prepared_output,
        standalone_projection,
        prepared_projection,
    } = run_f16_kv_device(&query, &keys, &values, shape)?;
    let rounded_keys = keys
        .iter()
        .map(|value| f16::from_f32(*value).to_f32())
        .collect::<Vec<_>>();
    let rounded_values = values
        .iter()
        .map(|value| f16::from_f32(*value).to_f32())
        .collect::<Vec<_>>();
    let expected = attention_oracle(
        &query,
        &rounded_keys,
        &rounded_values,
        shape,
        shape.max_context(),
    );
    let errors = assert_close("f16 KV attention", &actual, &expected, 3e-5, 3e-4);
    for (index, (prepared, standalone)) in prepared_output.iter().zip(&actual).enumerate() {
        assert_eq!(
            prepared.to_bits(),
            standalone.to_bits(),
            "prepared attention value {index}"
        );
    }
    for (index, (prepared, standalone)) in prepared_projection
        .iter()
        .zip(&standalone_projection)
        .enumerate()
    {
        assert_eq!(
            prepared.to_bits(),
            standalone.to_bits(),
            "prepared attention GEMV row {index}"
        );
    }
    eprintln!("f16 KV attention {errors}; q8_1 epilogue matches bitwise");
    Ok(())
}

fn run_f16_kv_device(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
) -> TestResult<F16KvResults> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let (d_query, mut d_keys, mut d_values) = f16_kv_buffers(&context, query, shape)?;
    append_f16_kv_positions(
        &context,
        &stream,
        keys,
        values,
        &mut d_keys,
        &mut d_values,
        shape,
    )?;
    stream.synchronize()?;
    let (mut d_output, mut attention_scratch, actual) =
        run_f16_initial_attention(&context, &stream, &d_query, &d_keys, &d_values, shape)?;
    let (prepared_output, standalone_projection, prepared_projection) =
        run_f16_downstream_attention(
            &context,
            &stream,
            &d_query,
            &d_keys,
            &d_values,
            &mut d_output,
            &mut attention_scratch,
            shape,
        )?;
    Ok(F16KvResults {
        actual,
        prepared_output,
        standalone_projection,
        prepared_projection,
    })
}

fn run_f16_initial_attention(
    context: &Context,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    keys: &DeviceBuffer<u16>,
    values: &DeviceBuffer<u16>,
    shape: leone_cuda::AttentionShape,
) -> TestResult<(DeviceBuffer<f32>, AttentionScratch, Vec<f32>)> {
    let mut output = context.alloc(shape.query_elements())?;
    let mut scratch = AttentionScratch::new(context, shape)?;
    run_f16_attention_into(
        stream,
        query,
        keys,
        values,
        &mut output,
        &mut scratch,
        None,
        shape,
    )?;
    stream.synchronize()?;
    let actual = copy_f32_buffer(&output, shape.query_elements())?;
    Ok((output, scratch, actual))
}

#[allow(clippy::too_many_arguments)]
fn run_f16_downstream_attention(
    context: &Context,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    keys: &DeviceBuffer<u16>,
    values: &DeviceBuffer<u16>,
    output: &mut DeviceBuffer<f32>,
    attention_scratch: &mut AttentionScratch,
    shape: leone_cuda::AttentionShape,
) -> TestResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let downstream_shape = QuantizedMatrixShape::new(37, shape.query_elements(), QuantFormat::Q4K)?;
    let weights = quantized_bytes(downstream_shape, 0x6174_746e_5f71_385f);
    let F16DownstreamBuffers {
        weights: d_weights,
        prepared_output: mut d_prepared_output,
        standalone_projection: mut d_standalone_projection,
        prepared_projection: mut d_prepared_projection,
        mut prepared_scratch,
        mut standalone_scratch,
    } = f16_downstream_buffers(context, &weights, downstream_shape, shape.query_elements())?;
    run_f16_attention_into(
        stream,
        query,
        keys,
        values,
        &mut d_prepared_output,
        attention_scratch,
        Some(&mut prepared_scratch),
        shape,
    )?;
    run_f16_downstream_projections(
        stream,
        &d_weights,
        output,
        &mut d_standalone_projection,
        &mut standalone_scratch,
        &d_prepared_output,
        &mut d_prepared_projection,
        &mut prepared_scratch,
        downstream_shape,
    )?;
    stream.synchronize()?;
    let prepared_output = copy_f32_buffer(&d_prepared_output, shape.query_elements())?;
    let standalone_projection = copy_f32_buffer(&d_standalone_projection, downstream_shape.rows())?;
    let prepared_projection = copy_f32_buffer(&d_prepared_projection, downstream_shape.rows())?;
    Ok((prepared_output, standalone_projection, prepared_projection))
}

fn f16_kv_buffers(
    context: &Context,
    query: &[f32],
    shape: leone_cuda::AttentionShape,
) -> TestResult<(DeviceBuffer<f32>, DeviceBuffer<u16>, DeviceBuffer<u16>)> {
    Ok((
        context.copy_to_device(query)?,
        context.alloc(shape.cache_elements())?,
        context.alloc(shape.cache_elements())?,
    ))
}

fn append_f16_kv_positions(
    context: &Context,
    stream: &Stream,
    keys: &[f32],
    values: &[f32],
    d_keys: &mut DeviceBuffer<u16>,
    d_values: &mut DeviceBuffer<u16>,
    shape: leone_cuda::AttentionShape,
) -> TestResult {
    for position in 0..shape.max_context() {
        let (projected_key, projected_value) =
            projected_kv_position(keys, values, shape, position)?;
        let d_key = context.copy_to_device(&projected_key)?;
        let d_value = context.copy_to_device(&projected_value)?;
        kv_append(
            stream,
            &d_key,
            &d_value,
            KvCacheMut::F16(d_keys, d_values),
            shape,
            Position::Host(position),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_f16_attention_into(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    keys: &DeviceBuffer<u16>,
    values: &DeviceBuffer<u16>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    prepared: Option<&mut GemvScratch>,
    shape: leone_cuda::AttentionShape,
) -> TestResult {
    attention_decode(
        stream,
        query,
        KvCacheRef::F16(keys, values),
        output,
        scratch,
        prepared,
        shape,
        Position::Host(shape.max_context() - 1),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn f16_downstream_buffers(
    context: &Context,
    weights: &[u8],
    shape: QuantizedMatrixShape,
    query_elements: usize,
) -> TestResult<F16DownstreamBuffers> {
    let device_weights = device_weight_bytes(weights, shape)?;
    Ok(F16DownstreamBuffers {
        weights: context.copy_to_device(&device_weights)?,
        prepared_output: context.alloc(query_elements)?,
        standalone_projection: context.alloc(shape.rows())?,
        prepared_projection: context.alloc(shape.rows())?,
        prepared_scratch: GemvScratch::new(context, shape)?,
        standalone_scratch: GemvScratch::new(context, shape)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_f16_downstream_projections(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    standalone_input: &DeviceBuffer<f32>,
    standalone_output: &mut DeviceBuffer<f32>,
    standalone_scratch: &mut GemvScratch,
    prepared_input: &DeviceBuffer<f32>,
    prepared_output: &mut DeviceBuffer<f32>,
    prepared_scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> TestResult {
    gemv_q4_k(
        stream,
        weights,
        standalone_input,
        standalone_output,
        standalone_scratch,
        shape,
    )?;
    gemv_q4_k_residual(
        stream,
        weights,
        prepared_input,
        None,
        prepared_output,
        prepared_scratch,
        shape,
        true,
    )?;
    Ok(())
}

pub(super) fn copy_f32_buffer(buffer: &DeviceBuffer<f32>, len: usize) -> TestResult<Vec<f32>> {
    let mut values = vec![0.0; len];
    buffer.copy_to(&mut values)?;
    Ok(values)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_kv_append_and_attention_match_scalar_oracle() -> TestResult {
    let shape = leone_cuda::AttentionShape::new(4, 2, 128, 17)?;
    let query = random_f32(shape.query_elements(), 0x7138_5f71_7565_7279, -0.5..0.5);
    let keys = random_f32(shape.cache_elements(), 0x7138_5f6b_6579_7300, -0.5..0.5);
    let values = random_f32(shape.cache_elements(), 0x7138_5f76_616c_7565, -0.5..0.5);
    let cache_bytes = shape.cache_elements() / 32 * 34;
    let expected_keys = q8_kv_encode(&keys, shape);
    let expected_values = q8_kv_encode(&values, shape);
    let (actual_keys, actual_values, actual) =
        run_q8_kv_device(&query, &keys, &values, shape, cache_bytes)?;
    assert_eq!(actual_keys, expected_keys, "q8 key cache bytes");
    assert_eq!(actual_values, expected_values, "q8 value cache bytes");
    let decoded_keys = q8_kv_decode(&expected_keys, shape);
    let decoded_values = q8_kv_decode(&expected_values, shape);
    let expected = attention_oracle(
        &query,
        &decoded_keys,
        &decoded_values,
        shape,
        shape.max_context(),
    );
    let errors = assert_close("q8 KV attention", &actual, &expected, 3e-5, 3e-4);
    eprintln!("q8 KV attention {errors}");
    Ok(())
}

fn run_q8_kv_device(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    cache_bytes: usize,
) -> TestResult<(Vec<u8>, Vec<u8>, Vec<f32>)> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let (d_query, mut d_keys, mut d_values) = q8_kv_device_buffers(&context, query, cache_bytes)?;
    append_q8_kv_positions(
        &context,
        &stream,
        keys,
        values,
        &mut d_keys,
        &mut d_values,
        shape,
    )?;
    stream.synchronize()?;
    let mut actual_keys = vec![0_u8; cache_bytes];
    let mut actual_values = vec![0_u8; cache_bytes];
    d_keys.copy_to(&mut actual_keys)?;
    d_values.copy_to(&mut actual_values)?;
    let actual = run_q8_attention(&context, &stream, &d_query, &d_keys, &d_values, shape)?;
    Ok((actual_keys, actual_values, actual))
}

fn q8_kv_device_buffers(
    context: &Context,
    query: &[f32],
    cache_bytes: usize,
) -> TestResult<(DeviceBuffer<f32>, DeviceBuffer<u8>, DeviceBuffer<u8>)> {
    Ok((
        context.copy_to_device(query)?,
        context.alloc::<u8>(cache_bytes)?,
        context.alloc::<u8>(cache_bytes)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn append_q8_kv_positions(
    context: &Context,
    stream: &Stream,
    keys: &[f32],
    values: &[f32],
    d_keys: &mut DeviceBuffer<u8>,
    d_values: &mut DeviceBuffer<u8>,
    shape: leone_cuda::AttentionShape,
) -> TestResult {
    for position in 0..shape.max_context() {
        let (projected_key, projected_value) =
            projected_kv_position(keys, values, shape, position)?;
        let d_key = context.copy_to_device(&projected_key)?;
        let d_value = context.copy_to_device(&projected_value)?;
        kv_append(
            stream,
            &d_key,
            &d_value,
            KvCacheMut::Q8(d_keys, d_values),
            shape,
            Position::Host(position),
        )?;
    }
    Ok(())
}

fn projected_kv_position(
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    position: usize,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let mut projected_key = Vec::with_capacity(shape.projected_kv_elements()?);
    let mut projected_value = Vec::with_capacity(shape.projected_kv_elements()?);
    for head in 0..shape.n_head_kv() {
        let base = (head * shape.max_context() + position) * shape.head_dim();
        projected_key.extend_from_slice(&keys[base..base + shape.head_dim()]);
        projected_value.extend_from_slice(&values[base..base + shape.head_dim()]);
    }
    Ok((projected_key, projected_value))
}

fn run_q8_attention(
    context: &Context,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    keys: &DeviceBuffer<u8>,
    values: &DeviceBuffer<u8>,
    shape: leone_cuda::AttentionShape,
) -> TestResult<Vec<f32>> {
    let mut d_output = context.alloc(shape.query_elements())?;
    let mut scratch = AttentionScratch::new(context, shape)?;
    attention_decode(
        stream,
        query,
        KvCacheRef::Q8(keys, values),
        &mut d_output,
        &mut scratch,
        None,
        shape,
        Position::Host(shape.max_context() - 1),
    )?;
    stream.synchronize()?;
    let mut actual = vec![0.0; shape.query_elements()];
    d_output.copy_to(&mut actual)?;
    Ok(actual)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_chunked_prefill_matches_scalar_cache_and_attention_oracles() -> TestResult {
    let tokens = 17;
    let shape = leone_cuda::AttentionShape::new(4, 2, 128, 33)?;
    let projected = shape.projected_kv_elements()?;
    let keys = random_f32(tokens * projected, 0x7138_5f63_6875_6e6b, -0.5..0.5);
    let values = random_f32(tokens * projected, 0x7138_5f70_7265_6669, -0.5..0.5);
    let query = random_f32(
        tokens * shape.query_elements(),
        0x7138_5f61_7474_6e00,
        -0.5..0.5,
    );
    let cache_bytes = shape.cache_elements() / 32 * 34;
    let Q8ChunkedPrefillResults {
        chunk_key_bytes,
        chunk_value_bytes,
        scalar_key_bytes,
        scalar_value_bytes,
        actual,
    } = run_q8_chunked_prefill_device(
        &query,
        &keys,
        &values,
        shape,
        tokens,
        projected,
        cache_bytes,
    )?;
    assert_eq!(chunk_key_bytes, scalar_key_bytes, "chunked q8 key cache");
    assert_eq!(
        chunk_value_bytes, scalar_value_bytes,
        "chunked q8 value cache"
    );

    let decoded_keys = q8_kv_decode(&chunk_key_bytes, shape)
        .into_iter()
        .map(|value| f16::from_f32(value).to_f32())
        .collect::<Vec<_>>();
    let decoded_values = q8_kv_decode(&chunk_value_bytes, shape)
        .into_iter()
        .map(|value| f16::from_f32(value).to_f32())
        .collect::<Vec<_>>();
    let expected =
        prefill_attention_oracle(&query, &decoded_keys, &decoded_values, shape, 0, tokens);
    let errors = assert_close("q8 chunked prefill", &actual, &expected, 4e-4, 4e-4);
    eprintln!("q8 chunked prefill {errors}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_q8_chunked_prefill_device(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    tokens: usize,
    projected: usize,
    cache_bytes: usize,
) -> TestResult<Q8ChunkedPrefillResults> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let handle = CublasLt::new(&context)?;
    let Q8ChunkedCache {
        chunk_key_bytes,
        chunk_value_bytes,
        scalar_key_bytes,
        scalar_value_bytes,
        chunk_keys,
        chunk_values,
    } = run_q8_chunked_cache(
        &context,
        &stream,
        keys,
        values,
        shape,
        tokens,
        projected,
        cache_bytes,
    )?;
    let actual = run_q8_prefill_attention(
        &context,
        &stream,
        &handle,
        query,
        &chunk_keys,
        &chunk_values,
        shape,
        tokens,
    )?;
    Ok(Q8ChunkedPrefillResults {
        chunk_key_bytes,
        chunk_value_bytes,
        scalar_key_bytes,
        scalar_value_bytes,
        actual,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_q8_chunked_cache(
    context: &Context,
    stream: &Stream,
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    tokens: usize,
    projected: usize,
    cache_bytes: usize,
) -> TestResult<Q8ChunkedCache> {
    let Q8ChunkedCacheBuffers {
        key: d_key,
        value: d_value,
        mut chunk_keys,
        mut chunk_values,
        mut scalar_keys,
        mut scalar_values,
    } = q8_chunked_cache_buffers(context, keys, values, cache_bytes)?;
    kv_append_chunk_q8(
        stream,
        &d_key,
        &d_value,
        &mut chunk_keys,
        &mut chunk_values,
        shape,
        0,
        tokens,
    )?;
    append_q8_scalar_positions(
        context,
        stream,
        keys,
        values,
        &mut scalar_keys,
        &mut scalar_values,
        shape,
        tokens,
        projected,
    )?;
    stream.synchronize()?;
    let (chunk_key_bytes, chunk_value_bytes) =
        copy_q8_cache_pair(&chunk_keys, &chunk_values, cache_bytes)?;
    let (scalar_key_bytes, scalar_value_bytes) =
        copy_q8_cache_pair(&scalar_keys, &scalar_values, cache_bytes)?;
    Ok(Q8ChunkedCache {
        chunk_key_bytes,
        chunk_value_bytes,
        scalar_key_bytes,
        scalar_value_bytes,
        chunk_keys,
        chunk_values,
    })
}

fn q8_chunked_cache_buffers(
    context: &Context,
    keys: &[f32],
    values: &[f32],
    cache_bytes: usize,
) -> TestResult<Q8ChunkedCacheBuffers> {
    let empty = vec![0_u8; cache_bytes];
    Ok(Q8ChunkedCacheBuffers {
        key: context.copy_to_device(keys)?,
        value: context.copy_to_device(values)?,
        chunk_keys: context.copy_to_device(&empty)?,
        chunk_values: context.copy_to_device(&empty)?,
        scalar_keys: context.copy_to_device(&empty)?,
        scalar_values: context.copy_to_device(&empty)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_q8_scalar_positions(
    context: &Context,
    stream: &Stream,
    keys: &[f32],
    values: &[f32],
    scalar_keys: &mut DeviceBuffer<u8>,
    scalar_values: &mut DeviceBuffer<u8>,
    shape: leone_cuda::AttentionShape,
    tokens: usize,
    projected: usize,
) -> TestResult {
    for position in 0..tokens {
        let start = position * projected;
        let end = start + projected;
        let key = context.copy_to_device(&keys[start..end])?;
        let value = context.copy_to_device(&values[start..end])?;
        kv_append(
            stream,
            &key,
            &value,
            KvCacheMut::Q8(scalar_keys, scalar_values),
            shape,
            Position::Host(position),
        )?;
    }
    Ok(())
}

fn copy_q8_cache_pair(
    keys: &DeviceBuffer<u8>,
    values: &DeviceBuffer<u8>,
    cache_bytes: usize,
) -> TestResult<(Vec<u8>, Vec<u8>)> {
    let mut key_bytes = vec![0_u8; cache_bytes];
    let mut value_bytes = vec![0_u8; cache_bytes];
    keys.copy_to(&mut key_bytes)?;
    values.copy_to(&mut value_bytes)?;
    Ok((key_bytes, value_bytes))
}

#[allow(clippy::too_many_arguments)]
fn run_q8_prefill_attention(
    context: &Context,
    stream: &Stream,
    handle: &CublasLt,
    query: &[f32],
    keys: &DeviceBuffer<u8>,
    values: &DeviceBuffer<u8>,
    shape: leone_cuda::AttentionShape,
    tokens: usize,
) -> TestResult<Vec<f32>> {
    let d_query = context.copy_to_device(query)?;
    let mut d_output = context.alloc(tokens * shape.query_elements())?;
    let plan = PrefillPlan::new(tokens, shape.max_context(), 4, 2, 128, 512, 512, 512)?;
    let mut scratch = PrefillScratch::new(context, plan)?;
    attention_prefill_q8(
        handle,
        stream,
        &d_query,
        keys,
        values,
        &mut d_output,
        shape,
        0,
        tokens,
        &mut scratch,
    )?;
    stream.synchronize()?;
    copy_f32_buffer(&d_output, tokens * shape.query_elements())
}
