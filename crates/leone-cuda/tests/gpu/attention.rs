use super::*;

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn attention_decode_matches_f64_oracle_at_split_boundaries() -> TestResult {
    // Online f32 softmax changes the addition order from the brute-force f64
    // oracle. The bound is 3e-5 absolute plus 3e-4 relative.
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = leone_cuda::AttentionShape::new(4, 2, 128, 8_000)?;
    let query = random_f32(shape.query_elements(), 0x6174_746e_5f71_7565, -0.5..0.5);
    let keys = random_f32(shape.cache_elements(), 0x6174_746e_5f6b_6579, -0.5..0.5);
    let values = random_f32(shape.cache_elements(), 0x6174_746e_5f76_616c, -0.5..0.5);
    let d_query = context.copy_to_device(&query)?;
    let d_keys = context.copy_to_device(&keys)?;
    let d_values = context.copy_to_device(&values)?;
    let mut d_output = context.alloc(shape.query_elements())?;
    let mut scratch = AttentionScratch::new(&context, shape)?;
    check_attention_decode_cases(
        &stream,
        &d_query,
        &d_keys,
        &d_values,
        &mut d_output,
        &mut scratch,
        &query,
        &keys,
        &values,
        shape,
        &[1, 17, 256, 2_048, 8_000],
        "decode attention",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_attention_decode_cases(
    stream: &Stream,
    query_device: &DeviceBuffer<f32>,
    keys_device: &DeviceBuffer<f32>,
    values_device: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut AttentionScratch,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    context_lengths: &[usize],
    label: &str,
) -> TestResult {
    for &context_length in context_lengths {
        attention_decode(
            stream,
            query_device,
            KvCacheRef::F32(keys_device, values_device),
            output,
            scratch,
            None,
            shape,
            Position::Host(context_length - 1),
        )?;
        stream.synchronize()?;
        let actual = copy_f32_buffer(output, shape.query_elements())?;
        let expected = attention_oracle(query, keys, values, shape, context_length);
        let errors = assert_close(label, &actual, &expected, 3e-5, 3e-4);
        eprintln!("attention context {context_length}: {errors}");
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn f16_attention_covers_strided_tile_tail() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = leone_cuda::AttentionShape::new(2, 1, 128, 16_384)?;
    let query = random_f32(shape.query_elements(), 0x7461_696c_7175_6572, -0.5..0.5);
    let keys = rounded_f16_values(shape.cache_elements(), 0x7461_696c_6b65_7973);
    let values = rounded_f16_values(shape.cache_elements(), 0x7461_696c_7661_6c73);
    let mut buffers = f16_decode_buffers(&context, &query, &keys, &values)?;
    let mut scratch = AttentionScratch::new(&context, shape)?;
    let splits = context.attention_split_count(shape, KvCacheDtype::F16)?;
    // The graph bucket selects the 128-thread kernel even when a live split
    // fits the 192-position tile. Its tail needs a second strided iteration.
    assert!(shape.max_context().div_ceil(splits) > 192);
    for count in [127, 128, 129, 191, 192, 193, 255] {
        check_f16_tile_case(
            &stream,
            &mut buffers,
            &mut scratch,
            &query,
            &keys,
            &values,
            shape,
            count * splits,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn segmented_span_attention_matches_contiguous_and_scalar() -> TestResult {
    let inputs = segmented_span_inputs()?;
    let mut storage = upload_contiguous_span_case(&inputs)?;
    let mut segmented = allocate_segmented_span_case(&mut storage.backend, &inputs)?;
    let sources = upload_segmented_span_sources(&mut storage.backend, &inputs)?;
    append_segmented_span_case(&mut storage.backend, &inputs, &mut segmented, &sources)?;
    let mut outputs = allocate_span_attention_outputs(&mut storage.backend, inputs.shape)?;
    let segmented_output = run_segmented_span_attention(
        &mut storage.backend,
        &storage.d_query,
        &storage.contiguous_key,
        &storage.contiguous_value,
        &segmented,
        &mut outputs,
        &inputs,
    )?;
    let (logical_keys, logical_values) = expand_logical_cache(
        &inputs.keys,
        &inputs.values,
        inputs.shape,
        inputs.mapped_tokens,
    )?;
    let expected = attention_oracle(
        &inputs.query,
        &logical_keys,
        &logical_values,
        inputs.shape,
        inputs.mapped_tokens,
    );
    assert_close(
        "segmented span attention oracle",
        &segmented_output,
        &expected,
        3e-5,
        3e-4,
    );
    assert_span_position_rejected(
        &mut storage.backend,
        &storage.d_query,
        &segmented,
        &mut outputs.segmented,
        &inputs,
    )?;
    Ok(())
}

struct SegmentedSpanInputs {
    shape: leone_cuda::AttentionShape,
    logical_shape: leone::AttentionShape,
    mapped_tokens: usize,
    first_capacity: usize,
    second_capacity: usize,
    first_tokens: usize,
    second_tokens: usize,
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

struct ContiguousSpanStorage {
    backend: CudaBackend,
    d_query: leone_cuda::CudaBuffer,
    contiguous_key: leone_cuda::CudaBuffer,
    contiguous_value: leone_cuda::CudaBuffer,
}

struct SegmentedSpanStorage {
    first_key: leone_cuda::CudaBuffer,
    first_value: leone_cuda::CudaBuffer,
    second_key: leone_cuda::CudaBuffer,
    second_value: leone_cuda::CudaBuffer,
}

struct SegmentedSpanSources {
    first_key: leone_cuda::CudaBuffer,
    first_value: leone_cuda::CudaBuffer,
    second_key: leone_cuda::CudaBuffer,
    second_value: leone_cuda::CudaBuffer,
}

struct SpanAttentionOutputs {
    contiguous: leone_cuda::CudaBuffer,
    segmented: leone_cuda::CudaBuffer,
}

fn segmented_span_inputs() -> TestResult<SegmentedSpanInputs> {
    let shape = leone_cuda::AttentionShape::new(4, 2, 128, 16_384)?;
    let logical_shape = leone::AttentionShape::new(4, 2, 128, 16_384)?;
    let mapped_tokens = 257;
    let first_capacity = 137;
    let second_capacity = 191;
    let first_tokens = first_capacity;
    let second_tokens = mapped_tokens - first_tokens;
    let projected_elements = shape.projected_kv_elements()?;
    Ok(SegmentedSpanInputs {
        shape,
        logical_shape,
        mapped_tokens,
        first_capacity,
        second_capacity,
        first_tokens,
        second_tokens,
        query: random_f32(shape.query_elements(), 0x7370_616e_5f71_7565, -0.5..0.5),
        keys: random_f32(
            mapped_tokens * projected_elements,
            0x7370_616e_5f6b_6579,
            -0.5..0.5,
        ),
        values: random_f32(
            mapped_tokens * projected_elements,
            0x7370_616e_5f76_616c,
            -0.5..0.5,
        ),
    })
}

fn upload_contiguous_span_case(inputs: &SegmentedSpanInputs) -> TestResult<ContiguousSpanStorage> {
    let mut backend = CudaBackend::new(0)?;
    let (d_query, source_key, source_value) = upload_contiguous_span_sources(&mut backend, inputs)?;
    let (mut contiguous_key, mut contiguous_value) =
        allocate_contiguous_span_cache(&mut backend, inputs)?;
    backend.kv_append_chunk(
        &source_key,
        &source_value,
        &mut contiguous_key,
        &mut contiguous_value,
        inputs.logical_shape,
        0,
        inputs.mapped_tokens,
    )?;
    Ok(ContiguousSpanStorage {
        backend,
        d_query,
        contiguous_key,
        contiguous_value,
    })
}

fn upload_contiguous_span_sources(
    backend: &mut CudaBackend,
    inputs: &SegmentedSpanInputs,
) -> TestResult<(
    leone_cuda::CudaBuffer,
    leone_cuda::CudaBuffer,
    leone_cuda::CudaBuffer,
)> {
    Ok((
        backend.upload(
            BufferLayout::f32(inputs.query.len())?,
            &f32_bytes(&inputs.query),
        )?,
        backend.upload(
            BufferLayout::f32(inputs.keys.len())?,
            &f32_bytes(&inputs.keys),
        )?,
        backend.upload(
            BufferLayout::f32(inputs.values.len())?,
            &f32_bytes(&inputs.values),
        )?,
    ))
}

fn allocate_contiguous_span_cache(
    backend: &mut CudaBackend,
    inputs: &SegmentedSpanInputs,
) -> TestResult<(leone_cuda::CudaBuffer, leone_cuda::CudaBuffer)> {
    Ok((
        backend.allocate(BufferLayout::f32(inputs.shape.cache_elements())?)?,
        backend.allocate(BufferLayout::f32(inputs.shape.cache_elements())?)?,
    ))
}

fn allocate_segmented_span_case(
    backend: &mut CudaBackend,
    inputs: &SegmentedSpanInputs,
) -> TestResult<SegmentedSpanStorage> {
    let elements = inputs.shape.projected_kv_elements()?;
    Ok(SegmentedSpanStorage {
        first_key: backend.allocate(BufferLayout::f32(inputs.first_capacity * elements)?)?,
        first_value: backend.allocate(BufferLayout::f32(inputs.first_capacity * elements)?)?,
        second_key: backend.allocate(BufferLayout::f32(inputs.second_capacity * elements)?)?,
        second_value: backend.allocate(BufferLayout::f32(inputs.second_capacity * elements)?)?,
    })
}

fn upload_segmented_span_sources(
    backend: &mut CudaBackend,
    inputs: &SegmentedSpanInputs,
) -> TestResult<SegmentedSpanSources> {
    let elements = inputs.shape.projected_kv_elements()?;
    let first_elements = inputs.first_tokens * elements;
    let second_elements = inputs.second_tokens * elements;
    Ok(SegmentedSpanSources {
        first_key: backend.upload(
            BufferLayout::f32(first_elements)?,
            &f32_bytes(&inputs.keys[..first_elements]),
        )?,
        first_value: backend.upload(
            BufferLayout::f32(first_elements)?,
            &f32_bytes(&inputs.values[..first_elements]),
        )?,
        second_key: backend.upload(
            BufferLayout::f32(second_elements)?,
            &f32_bytes(&inputs.keys[first_elements..]),
        )?,
        second_value: backend.upload(
            BufferLayout::f32(second_elements)?,
            &f32_bytes(&inputs.values[first_elements..]),
        )?,
    })
}

fn append_segmented_span_case(
    backend: &mut CudaBackend,
    inputs: &SegmentedSpanInputs,
    storage: &mut SegmentedSpanStorage,
    sources: &SegmentedSpanSources,
) -> TestResult {
    backend.kv_append_chunk_span(
        &sources.first_key,
        &sources.first_value,
        KvWriteSpan::new(
            &mut storage.first_key,
            &mut storage.first_value,
            0,
            inputs.first_capacity,
        )?,
        inputs.logical_shape,
        0,
        inputs.first_tokens,
    )?;
    Ok(backend.kv_append_chunk_span(
        &sources.second_key,
        &sources.second_value,
        KvWriteSpan::new(
            &mut storage.second_key,
            &mut storage.second_value,
            inputs.first_tokens,
            inputs.second_capacity,
        )?,
        inputs.logical_shape,
        inputs.first_tokens,
        inputs.second_tokens,
    )?)
}

fn allocate_span_attention_outputs(
    backend: &mut CudaBackend,
    shape: leone_cuda::AttentionShape,
) -> TestResult<SpanAttentionOutputs> {
    Ok(SpanAttentionOutputs {
        contiguous: backend.allocate(BufferLayout::f32(shape.query_elements())?)?,
        segmented: backend.allocate(BufferLayout::f32(shape.query_elements())?)?,
    })
}

fn run_segmented_span_attention(
    backend: &mut CudaBackend,
    d_query: &leone_cuda::CudaBuffer,
    contiguous_key: &leone_cuda::CudaBuffer,
    contiguous_value: &leone_cuda::CudaBuffer,
    segmented: &SegmentedSpanStorage,
    outputs: &mut SpanAttentionOutputs,
    inputs: &SegmentedSpanInputs,
) -> TestResult<Vec<f32>> {
    backend.attention_decode(
        d_query,
        contiguous_key,
        contiguous_value,
        &mut outputs.contiguous,
        inputs.logical_shape,
        Position::Host(inputs.mapped_tokens - 1),
    )?;
    let first_span = KvReadSpan::new(
        &segmented.first_key,
        &segmented.first_value,
        0,
        inputs.first_tokens,
        inputs.first_capacity,
    )?;
    let second_span = KvReadSpan::new(
        &segmented.second_key,
        &segmented.second_value,
        inputs.first_tokens,
        inputs.second_tokens,
        inputs.second_capacity,
    )?;
    let spans = [first_span, second_span];
    let view = KvReadView::new(&spans)?;
    backend.attention_decode_spans(
        d_query,
        view,
        &mut outputs.segmented,
        inputs.logical_shape,
        Position::Host(inputs.mapped_tokens - 1),
    )?;
    backend.synchronize()?;
    let contiguous = snapshot_f32(backend, &outputs.contiguous)?;
    let segmented_output = snapshot_f32(backend, &outputs.segmented)?;
    assert_f32_bitwise_equal(&contiguous, &segmented_output, "segmented span attention");
    Ok(segmented_output)
}

fn assert_span_position_rejected(
    backend: &mut CudaBackend,
    d_query: &leone_cuda::CudaBuffer,
    segmented: &SegmentedSpanStorage,
    output: &mut leone_cuda::CudaBuffer,
    inputs: &SegmentedSpanInputs,
) -> TestResult {
    let first_span = KvReadSpan::new(
        &segmented.first_key,
        &segmented.first_value,
        0,
        inputs.first_tokens,
        inputs.first_capacity,
    )?;
    let second_span = KvReadSpan::new(
        &segmented.second_key,
        &segmented.second_value,
        inputs.first_tokens,
        inputs.second_tokens,
        inputs.second_capacity,
    )?;
    let spans = [first_span, second_span];
    let view = KvReadView::new(&spans)?;
    let error = backend
        .attention_decode_spans(
            d_query,
            view,
            output,
            inputs.logical_shape,
            Position::Host(inputs.mapped_tokens),
        )
        .expect_err("mapped-prefix overflow must be rejected");
    assert!(matches!(
        error,
        leone::BackendError::PositionOutOfBounds { .. }
    ));
    Ok(())
}

pub(super) fn u16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| f16::from_f32(*value).to_bits().to_le_bytes())
        .collect()
}

fn expand_logical_cache(
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    mapped_tokens: usize,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let mut logical_keys = vec![0.0; shape.cache_elements()];
    let mut logical_values = vec![0.0; shape.cache_elements()];
    for position in 0..mapped_tokens {
        for head in 0..shape.n_head_kv() {
            let source = (position * shape.n_head_kv() + head) * shape.head_dim();
            let destination = (head * shape.max_context() + position) * shape.head_dim();
            logical_keys[destination..destination + shape.head_dim()]
                .copy_from_slice(&keys[source..source + shape.head_dim()]);
            logical_values[destination..destination + shape.head_dim()]
                .copy_from_slice(&values[source..source + shape.head_dim()]);
        }
    }
    Ok((logical_keys, logical_values))
}

pub(super) fn rounded_f16_values(elements: usize, seed: u64) -> Vec<f32> {
    random_f32(elements, seed, -0.5..0.5)
        .into_iter()
        .map(|value| f16::from_f32(value).to_f32())
        .collect()
}

fn f16_decode_buffers(
    context: &Context,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
) -> TestResult<PrefillAttentionDeviceBuffers> {
    let key_bits = keys
        .iter()
        .map(|value| f16::from_f32(*value).to_bits())
        .collect::<Vec<_>>();
    let value_bits = values
        .iter()
        .map(|value| f16::from_f32(*value).to_bits())
        .collect::<Vec<_>>();
    Ok(PrefillAttentionDeviceBuffers {
        query: context.copy_to_device(query)?,
        keys: context.copy_to_device(&key_bits)?,
        values: context.copy_to_device(&value_bits)?,
        output: context.alloc(query.len())?,
    })
}

#[allow(clippy::too_many_arguments)]
fn check_f16_tile_case(
    stream: &Stream,
    buffers: &mut PrefillAttentionDeviceBuffers,
    scratch: &mut AttentionScratch,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    context_length: usize,
) -> TestResult {
    attention_decode(
        stream,
        &buffers.query,
        KvCacheRef::F16(&buffers.keys, &buffers.values),
        &mut buffers.output,
        scratch,
        None,
        shape,
        Position::Host(context_length - 1),
    )?;
    stream.synchronize()?;
    let actual = copy_f32_buffer(&buffers.output, shape.query_elements())?;
    let expected = attention_oracle(query, keys, values, shape, context_length);
    assert_close("f16 attention tile tail", &actual, &expected, 3e-5, 3e-4);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn attention_split_counts_match_4090_legacy_schedule() -> TestResult {
    let context = Context::new(0)?;
    let baseline: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../fixtures/cuda-sm89-sequential.json"
    ))?;
    for occupancy in baseline["occupancy"].as_array().expect("occupancy records") {
        let blocks = occupancy["blocks_per_sm"].as_u64().expect("blocks") as usize;
        let sms = occupancy["sms"].as_u64().expect("SM count") as usize;
        let format = match occupancy["format"].as_str().expect("KV format") {
            "f32" => KvCacheDtype::F32,
            "f16" => KvCacheDtype::F16,
            "q8" => KvCacheDtype::Q8,
            other => panic!("unexpected KV format {other}"),
        };
        assert_eq!(sms, 128);
        for heads in 1..=256 {
            check_attention_schedule(&context, format, heads, blocks, sms)?;
        }
    }
    Ok(())
}

fn check_attention_schedule(
    context: &Context,
    format: KvCacheDtype,
    heads: usize,
    blocks: usize,
    sms: usize,
) -> TestResult {
    // Every effective tile count is covered. Counts above 64 saturate.
    let boundaries = (1_usize..=65).flat_map(|tile| [tile * 192 - 1, tile * 192, tile * 192 + 1]);
    let graph_buckets = (9..=20).map(|power| 1 << power);
    for capacity in boundaries.chain(graph_buckets) {
        let tiles = capacity.div_ceil(192).min(64);
        let expected = legacy_attention_splits(heads, tiles, blocks, sms);
        let shape = leone_cuda::AttentionShape::new(heads, 1, 128, capacity)?;
        assert_eq!(
            context.attention_split_count(shape, format)?,
            expected,
            "heads={heads}, capacity={capacity}, format={format:?}, occupancy={blocks}"
        );
    }
    Ok(())
}

// The pre-change selector is the independent reference for the 4090 schedule.
fn legacy_attention_splits(heads: usize, tiles: usize, blocks: usize, sms: usize) -> usize {
    let mut selected = blocks.min(tiles).max(1);
    let wave_capacity = sms * blocks;
    let mut best_efficiency = 0;
    let mut best_waves = 0;
    let first = selected;
    for candidate in first..=tiles {
        let total = heads * candidate;
        let waves = total.div_ceil(wave_capacity);
        let efficiency = 100 * total / (waves * wave_capacity);
        if best_efficiency >= 95 && waves > best_waves {
            break;
        }
        if efficiency > best_efficiency {
            selected = candidate;
            best_efficiency = efficiency;
            best_waves = waves;
        }
    }
    selected
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn attention_decode_runs_without_the_prepared_epilogue_at_head_dim_64() -> TestResult {
    // The fused q8_1 epilogue covers only head_dim 128. The backend runs any
    // other head dimension without it.
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = leone_cuda::AttentionShape::new(4, 2, 64, 1_024)?;
    let query = random_f32(shape.query_elements(), 0x6864_3634_5f71_7565, -0.5..0.5);
    let keys = random_f32(shape.cache_elements(), 0x6864_3634_5f6b_6579, -0.5..0.5);
    let values = random_f32(shape.cache_elements(), 0x6864_3634_5f76_616c, -0.5..0.5);
    let d_query = context.copy_to_device(&query)?;
    let d_keys = context.copy_to_device(&keys)?;
    let d_values = context.copy_to_device(&values)?;
    let mut d_output = context.alloc(shape.query_elements())?;
    let mut scratch = AttentionScratch::new(&context, shape)?;
    check_attention_decode_cases(
        &stream,
        &d_query,
        &d_keys,
        &d_values,
        &mut d_output,
        &mut scratch,
        &query,
        &keys,
        &values,
        shape,
        &[1, 33, 512, 1_024],
        "head_dim 64 attention",
    )?;
    Ok(())
}
