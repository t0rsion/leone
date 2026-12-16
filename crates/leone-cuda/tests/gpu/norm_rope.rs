use super::*;

struct RmsNormResults {
    plain: Vec<f32>,
    residual: Vec<f32>,
    stored: Vec<f32>,
    stored_norm: Vec<f32>,
}

struct RmsNormDeviceBuffers {
    left: DeviceBuffer<f32>,
    right: DeviceBuffer<f32>,
    weight: DeviceBuffer<f32>,
    plain: DeviceBuffer<f32>,
    residual: DeviceBuffer<f32>,
    stored: DeviceBuffer<f32>,
    stored_norm: DeviceBuffer<f32>,
}

struct ParallelRmsResults {
    standalone: Vec<f32>,
    parallel: Vec<f32>,
    standalone_projection: Vec<f32>,
    parallel_projection: Vec<f32>,
}

struct ParallelRmsBuffers {
    input: DeviceBuffer<f32>,
    weight: DeviceBuffer<f32>,
    gemv_weights: DeviceBuffer<u8>,
    standalone: DeviceBuffer<f32>,
    parallel: DeviceBuffer<f32>,
    standalone_projection: DeviceBuffer<f32>,
    parallel_projection: DeviceBuffer<f32>,
    standalone_scratch: GemvScratch,
    parallel_scratch: GemvScratch,
}

struct ParallelRmsOutputBuffers {
    standalone: DeviceBuffer<f32>,
    parallel: DeviceBuffer<f32>,
    standalone_projection: DeviceBuffer<f32>,
    parallel_projection: DeviceBuffer<f32>,
    standalone_scratch: GemvScratch,
    parallel_scratch: GemvScratch,
}

struct QkNormResults {
    query_actual: Vec<f32>,
    key_actual: Vec<f32>,
    fused_query: Vec<f32>,
    fused_key: Vec<f32>,
    key_cache: Vec<u16>,
    value_cache: Vec<u16>,
    fused_key_cache: Vec<u16>,
    fused_value_cache: Vec<u16>,
}

struct QkNormInputBuffers {
    query: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    query_weight: DeviceBuffer<f32>,
    key_weight: DeviceBuffer<f32>,
}

struct QkNormOutputBuffers {
    query_output: DeviceBuffer<f32>,
    key_output: DeviceBuffer<f32>,
    fused_query_output: DeviceBuffer<f32>,
    fused_key_output: DeviceBuffer<f32>,
    key_cache: DeviceBuffer<u16>,
    value_cache: DeviceBuffer<u16>,
    fused_key_cache: DeviceBuffer<u16>,
    fused_value_cache: DeviceBuffer<u16>,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rms_norm_variants_match_f64_oracle() -> TestResult {
    // The f32 tree reduction uses a 3e-6 absolute and 2e-5 relative bound
    // against the sequential f64 sum.
    let shape = VectorShape::new(3, 4_096)?;
    let left = random_f32(shape.elements(), 0x726d_736e_5f6c_6566, -1.0..1.0);
    let right = random_f32(shape.elements(), 0x726d_736e_5f72_6967, -0.5..0.5);
    let weight = random_f32(shape.columns(), 0x726d_736e_5f77_6768, 0.5..1.5);
    let epsilon = 1e-6_f32;
    let RmsNormResults {
        plain,
        residual,
        stored,
        stored_norm,
    } = run_rms_norm_variants(&left, &right, &weight, shape, epsilon)?;
    let plain_expected = rms_oracle(&left, None, &weight, shape, epsilon);
    let residual_expected = rms_oracle(&left, Some(&right), &weight, shape, epsilon);
    let plain_errors = assert_close("RMSNorm", &plain, &plain_expected, 3e-6, 2e-5);
    let residual_errors = assert_close(
        "residual RMSNorm",
        &residual,
        &residual_expected,
        3e-6,
        2e-5,
    );
    let stored_errors = assert_close(
        "stored residual RMSNorm",
        &stored_norm,
        &residual_expected,
        3e-6,
        2e-5,
    );
    for (index, ((left, right), actual)) in left.iter().zip(&right).zip(&stored).enumerate() {
        assert_eq!(
            actual.to_bits(),
            (left + right).to_bits(),
            "stored residual {index}"
        );
    }
    eprintln!("RMSNorm {plain_errors}; residual RMSNorm {residual_errors}; stored {stored_errors}");
    Ok(())
}

fn run_rms_norm_variants(
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    shape: VectorShape,
    epsilon: f32,
) -> TestResult<RmsNormResults> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let RmsNormDeviceBuffers {
        left: d_left,
        right: d_right,
        weight: d_weight,
        plain: mut d_plain,
        residual: mut d_residual,
        stored: mut d_stored,
        stored_norm: mut d_stored_norm,
    } = rms_norm_device_buffers(&context, left, right, weight, shape)?;
    run_rms_norm_variants_once(
        &stream,
        &d_left,
        &d_right,
        &d_weight,
        &mut d_plain,
        &mut d_residual,
        &mut d_stored,
        &mut d_stored_norm,
        shape,
        epsilon,
    )?;
    stream.synchronize()?;
    let mut plain = vec![0.0; shape.elements()];
    let mut residual = vec![0.0; shape.elements()];
    let mut stored = vec![0.0; shape.elements()];
    let mut stored_norm = vec![0.0; shape.elements()];
    d_plain.copy_to(&mut plain)?;
    d_residual.copy_to(&mut residual)?;
    d_stored.copy_to(&mut stored)?;
    d_stored_norm.copy_to(&mut stored_norm)?;
    Ok(RmsNormResults {
        plain,
        residual,
        stored,
        stored_norm,
    })
}

fn rms_norm_device_buffers(
    context: &Context,
    left: &[f32],
    right: &[f32],
    weight: &[f32],
    shape: VectorShape,
) -> TestResult<RmsNormDeviceBuffers> {
    Ok(RmsNormDeviceBuffers {
        left: context.copy_to_device(left)?,
        right: context.copy_to_device(right)?,
        weight: context.copy_to_device(weight)?,
        plain: context.alloc(shape.elements())?,
        residual: context.alloc(shape.elements())?,
        stored: context.alloc(shape.elements())?,
        stored_norm: context.alloc(shape.elements())?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_rms_norm_variants_once(
    stream: &Stream,
    left: &DeviceBuffer<f32>,
    right: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    plain: &mut DeviceBuffer<f32>,
    residual: &mut DeviceBuffer<f32>,
    stored: &mut DeviceBuffer<f32>,
    stored_norm: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    epsilon: f32,
) -> TestResult {
    rms_norm(stream, left, weight, plain, shape, epsilon)?;
    rms_norm_residual(stream, left, right, weight, residual, shape, epsilon)?;
    rms_norm_residual_store(
        stream,
        left,
        right,
        weight,
        stored,
        stored_norm,
        shape,
        epsilon,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn parallel_rms_norm_q8_matches_standalone_path_bitwise() -> TestResult {
    parallel_rms_case()
}

fn parallel_rms_case() -> TestResult {
    let vector_shape = VectorShape::new(1, 4_096)?;
    let gemv_shape = QuantizedMatrixShape::new(67, 4_096, QuantFormat::Q4K)?;
    let input = random_f32(vector_shape.elements(), 0x726d_735f_7138_696e, -1.0..1.0);
    let weight = random_f32(vector_shape.columns(), 0x726d_735f_7138_7767, 0.5..1.5);
    let gemv_weights = quantized_bytes(gemv_shape, 0x726d_735f_7138_6776);
    let ParallelRmsResults {
        standalone,
        parallel,
        standalone_projection,
        parallel_projection,
    } = run_parallel_rms_device(&input, &weight, &gemv_weights, vector_shape, gemv_shape)?;
    for (index, (actual, expected)) in parallel.iter().zip(&standalone).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "RMSNorm value {index}"
        );
    }
    for (index, (actual, expected)) in parallel_projection
        .iter()
        .zip(&standalone_projection)
        .enumerate()
    {
        assert_eq!(actual.to_bits(), expected.to_bits(), "GEMV row {index}");
    }
    eprintln!("parallel RMSNorm q8_1 and downstream GEMV match bitwise");
    Ok(())
}

fn run_parallel_rms_device(
    input: &[f32],
    weight: &[f32],
    gemv_weights: &[u8],
    vector_shape: VectorShape,
    gemv_shape: QuantizedMatrixShape,
) -> TestResult<ParallelRmsResults> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let ParallelRmsBuffers {
        input: d_input,
        weight: d_weight,
        gemv_weights: d_gemv_weights,
        standalone: mut d_standalone,
        parallel: mut d_parallel,
        standalone_projection: mut d_standalone_projection,
        parallel_projection: mut d_parallel_projection,
        mut standalone_scratch,
        mut parallel_scratch,
    } = parallel_rms_buffers(
        &context,
        input,
        weight,
        gemv_weights,
        vector_shape,
        gemv_shape,
    )?;
    run_parallel_rms_once(
        &stream,
        &d_input,
        &d_weight,
        &d_gemv_weights,
        &mut d_standalone,
        &mut d_parallel,
        &mut d_standalone_projection,
        &mut d_parallel_projection,
        &mut standalone_scratch,
        &mut parallel_scratch,
        vector_shape,
        gemv_shape,
    )?;
    stream.synchronize()?;
    let mut standalone = vec![0.0; vector_shape.elements()];
    let mut parallel = vec![0.0; vector_shape.elements()];
    d_standalone.copy_to(&mut standalone)?;
    d_parallel.copy_to(&mut parallel)?;
    let mut standalone_projection = vec![0.0; gemv_shape.rows()];
    let mut parallel_projection = vec![0.0; gemv_shape.rows()];
    d_standalone_projection.copy_to(&mut standalone_projection)?;
    d_parallel_projection.copy_to(&mut parallel_projection)?;
    Ok(ParallelRmsResults {
        standalone,
        parallel,
        standalone_projection,
        parallel_projection,
    })
}

#[allow(clippy::too_many_arguments)]
fn parallel_rms_buffers(
    context: &Context,
    input: &[f32],
    weight: &[f32],
    gemv_weights: &[u8],
    vector_shape: VectorShape,
    gemv_shape: QuantizedMatrixShape,
) -> TestResult<ParallelRmsBuffers> {
    let (d_input, d_weight, d_gemv_weights) =
        parallel_rms_input_buffers(context, input, weight, gemv_weights, gemv_shape)?;
    let ParallelRmsOutputBuffers {
        standalone: d_standalone,
        parallel: d_parallel,
        standalone_projection: d_standalone_projection,
        parallel_projection: d_parallel_projection,
        standalone_scratch,
        parallel_scratch,
    } = parallel_rms_output_buffers(context, vector_shape, gemv_shape)?;
    Ok(ParallelRmsBuffers {
        input: d_input,
        weight: d_weight,
        gemv_weights: d_gemv_weights,
        standalone: d_standalone,
        parallel: d_parallel,
        standalone_projection: d_standalone_projection,
        parallel_projection: d_parallel_projection,
        standalone_scratch,
        parallel_scratch,
    })
}

fn parallel_rms_input_buffers(
    context: &Context,
    input: &[f32],
    weight: &[f32],
    gemv_weights: &[u8],
    gemv_shape: QuantizedMatrixShape,
) -> TestResult<(DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<u8>)> {
    let gemv_device_weights = device_weight_bytes(gemv_weights, gemv_shape)?;
    Ok((
        context.copy_to_device(input)?,
        context.copy_to_device(weight)?,
        context.copy_to_device(&gemv_device_weights)?,
    ))
}

fn parallel_rms_output_buffers(
    context: &Context,
    vector_shape: VectorShape,
    gemv_shape: QuantizedMatrixShape,
) -> TestResult<ParallelRmsOutputBuffers> {
    Ok(ParallelRmsOutputBuffers {
        standalone: context.alloc(vector_shape.elements())?,
        parallel: context.alloc(vector_shape.elements())?,
        standalone_projection: context.alloc(gemv_shape.rows())?,
        parallel_projection: context.alloc(gemv_shape.rows())?,
        standalone_scratch: GemvScratch::new(context, gemv_shape)?,
        parallel_scratch: GemvScratch::new(context, gemv_shape)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_rms_once(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    gemv_weights: &DeviceBuffer<u8>,
    standalone: &mut DeviceBuffer<f32>,
    parallel: &mut DeviceBuffer<f32>,
    standalone_projection: &mut DeviceBuffer<f32>,
    parallel_projection: &mut DeviceBuffer<f32>,
    standalone_scratch: &mut GemvScratch,
    parallel_scratch: &mut GemvScratch,
    vector_shape: VectorShape,
    gemv_shape: QuantizedMatrixShape,
) -> TestResult {
    rms_norm(stream, input, weight, standalone, vector_shape, 1e-6)?;
    rms_norm_q8_parallel(
        stream,
        input,
        weight,
        parallel,
        parallel_scratch,
        vector_shape,
        1e-6,
    )?;
    gemv_q4_k(
        stream,
        gemv_weights,
        standalone,
        standalone_projection,
        standalone_scratch,
        gemv_shape,
    )?;
    gemv_q4_k_residual(
        stream,
        gemv_weights,
        parallel,
        None,
        parallel_projection,
        parallel_scratch,
        gemv_shape,
        true,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rope_neox_matches_f64_oracle() -> TestResult {
    // CUDA and the oracle form the phase in f64, then CUDA rounds the rotated
    // value to f32. The bound is 5e-7 absolute plus 5e-7 relative.
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = RopeShape::new(4, 6, 128)?;
    let input = random_f32(shape.elements(), 0x726f_7065_5f6e_656f, -1.0..1.0);
    let positions = [0_u32, 17, 2_048, 8_000];
    let theta = 1_000_000.0_f32;
    let mut values = context.copy_to_device(&input)?;
    let positions = context.copy_to_device(&positions)?;
    rope_neox(&stream, &mut values, &positions, shape, theta)?;
    stream.synchronize()?;
    let mut actual = vec![0.0; shape.elements()];
    values.copy_to(&mut actual)?;
    let expected = rope_oracle(&input, &[0, 17, 2_048, 8_000], shape, theta);
    let errors = assert_close("RoPE", &actual, &expected, 5e-7, 5e-7);
    eprintln!("RoPE {errors}");
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rope_adjacent_with_factors_matches_f64_oracle() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = RopeShape::new(4, 6, 64)?;
    let input = random_f32(shape.elements(), 0x6c6c_616d_615f_726f, -1.0..1.0);
    let factors = (0..shape.head_dim() / 2)
        .map(|pair| 1.0 + pair as f32 / 16.0)
        .collect::<Vec<_>>();
    let theta = 500_000.0_f32;
    let position = 17;
    let scratch = RopeScratch::new(&context, shape.head_dim(), theta, Some(&factors), true)?;
    let mut values = context.copy_to_device(&input)?;
    rope_at_frequencies(&stream, &mut values, position, shape, &scratch)?;
    stream.synchronize()?;
    let mut actual = vec![0.0; shape.elements()];
    values.copy_to(&mut actual)?;
    let expected = rope_adjacent_oracle(&input, position, shape, theta, &factors);
    let errors = assert_close("adjacent RoPE", &actual, &expected, 5e-7, 5e-7);
    eprintln!("adjacent RoPE {errors}");
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn fused_rms_norm_rope_matches_composed_oracle() -> TestResult {
    let shape = VectorShape::new(6, 128)?;
    let rope_shape = RopeShape::new(1, shape.rows(), shape.columns())?;
    let input = random_f32(shape.elements(), 0x6675_7365_645f_726d, -1.0..1.0);
    let weight = random_f32(shape.columns(), 0x6675_7365_645f_7774, 0.5..1.5);
    let position = 2_048;
    let epsilon = 1e-6_f32;
    let theta = 1_000_000.0_f32;
    let actual = run_fused_rms_norm_rope(&input, &weight, shape, position, epsilon, theta)?;
    let normalized = rms_oracle(&input, None, &weight, shape, epsilon)
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let expected = rope_oracle(&normalized, &[position as u32], rope_shape, theta);
    let errors = assert_close("fused RMSNorm RoPE", &actual, &expected, 5e-6, 2e-5);
    eprintln!("fused RMSNorm RoPE {errors}");
    Ok(())
}

fn run_fused_rms_norm_rope(
    input: &[f32],
    weight: &[f32],
    shape: VectorShape,
    position: usize,
    epsilon: f32,
    theta: f32,
) -> TestResult<Vec<f32>> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let d_input = context.copy_to_device(input)?;
    let d_weight = context.copy_to_device(weight)?;
    let mut d_output = context.alloc(shape.elements())?;
    rms_norm_rope(
        &stream,
        &d_input,
        &d_weight,
        &mut d_output,
        shape,
        position,
        epsilon,
        theta,
    )?;
    stream.synchronize()?;
    copy_f32_buffer(&d_output, shape.elements())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn qk_norm_rope_matches_two_composed_oracles() -> TestResult {
    let query_shape = VectorShape::new(32, 128)?;
    let key_shape = VectorShape::new(8, 128)?;
    let query = random_f32(query_shape.elements(), 0x716b_5f71_7565_7279, -1.0..1.0);
    let key = random_f32(key_shape.elements(), 0x716b_5f6b_6579_5f5f, -1.0..1.0);
    let value = random_f32(key_shape.elements(), 0x716b_5f76_616c_7565, -1.0..1.0);
    let query_weight = random_f32(128, 0x716b_5f71_7765_6967, 0.5..1.5);
    let key_weight = random_f32(128, 0x716b_5f6b_7765_6967, 0.5..1.5);
    let position = 2_048;
    let epsilon = 1e-6_f32;
    let theta = 1_000_000.0_f32;
    let attention_shape = leone_cuda::AttentionShape::new(32, 8, 128, 4_096)?;
    let outputs = run_qk_norm_rope_device(
        &query,
        &key,
        &value,
        &query_weight,
        &key_weight,
        query_shape,
        key_shape,
        attention_shape,
        position,
        epsilon,
        theta,
    )?;
    let QkNormResults {
        query_actual,
        key_actual,
        fused_query,
        fused_key,
        key_cache,
        value_cache,
        fused_key_cache,
        fused_value_cache,
    } = outputs;
    assert_eq!(query_actual, fused_query);
    assert_eq!(key_actual, fused_key);
    assert_eq!(key_cache, fused_key_cache);
    assert_eq!(value_cache, fused_value_cache);
    let query_expected =
        rms_rope_oracle(&query, &query_weight, query_shape, position, epsilon, theta)?;
    let key_expected = rms_rope_oracle(&key, &key_weight, key_shape, position, epsilon, theta)?;
    let query_errors = assert_close(
        "batched query RMSNorm RoPE",
        &query_actual,
        &query_expected,
        5e-6,
        2e-5,
    );
    let key_errors = assert_close(
        "batched key RMSNorm RoPE",
        &key_actual,
        &key_expected,
        5e-6,
        2e-5,
    );
    eprintln!("batched query {query_errors}; batched key {key_errors}");
    Ok(())
}

struct QkNormBuffers {
    query: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    query_weight: DeviceBuffer<f32>,
    key_weight: DeviceBuffer<f32>,
    query_output: DeviceBuffer<f32>,
    key_output: DeviceBuffer<f32>,
    fused_query_output: DeviceBuffer<f32>,
    fused_key_output: DeviceBuffer<f32>,
    key_cache: DeviceBuffer<u16>,
    value_cache: DeviceBuffer<u16>,
    fused_key_cache: DeviceBuffer<u16>,
    fused_value_cache: DeviceBuffer<u16>,
}

#[allow(clippy::too_many_arguments)]
fn run_qk_norm_rope_device(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_weight: &[f32],
    key_weight: &[f32],
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: leone_cuda::AttentionShape,
    position: usize,
    epsilon: f32,
    theta: f32,
) -> TestResult<QkNormResults> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let mut buffers = qk_norm_buffers(
        &context,
        query,
        key,
        value,
        query_weight,
        key_weight,
        query_shape,
        key_shape,
        attention_shape,
    )?;
    let mut rope_scratch = RopeScratch::new(&context, query_shape.columns(), theta, None, false)?;
    run_qk_norm_rope_launch(
        &stream,
        &mut buffers,
        &mut rope_scratch,
        query_shape,
        key_shape,
        attention_shape,
        position,
        epsilon,
    )?;
    stream.synchronize()?;
    copy_qk_norm_outputs(&buffers, query_shape, key_shape, attention_shape)
}

#[allow(clippy::too_many_arguments)]
fn qk_norm_buffers(
    context: &Context,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_weight: &[f32],
    key_weight: &[f32],
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: leone_cuda::AttentionShape,
) -> TestResult<QkNormBuffers> {
    let QkNormInputBuffers {
        query,
        key,
        value,
        query_weight,
        key_weight,
    } = qk_norm_input_buffers(context, query, key, value, query_weight, key_weight)?;
    let QkNormOutputBuffers {
        query_output,
        key_output,
        fused_query_output,
        fused_key_output,
        key_cache,
        value_cache,
        fused_key_cache,
        fused_value_cache,
    } = qk_norm_output_buffers(context, query_shape, key_shape, attention_shape)?;
    Ok(QkNormBuffers {
        query,
        key,
        value,
        query_weight,
        key_weight,
        query_output,
        key_output,
        fused_query_output,
        fused_key_output,
        key_cache,
        value_cache,
        fused_key_cache,
        fused_value_cache,
    })
}

fn qk_norm_input_buffers(
    context: &Context,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_weight: &[f32],
    key_weight: &[f32],
) -> TestResult<QkNormInputBuffers> {
    Ok(QkNormInputBuffers {
        query: context.copy_to_device(query)?,
        key: context.copy_to_device(key)?,
        value: context.copy_to_device(value)?,
        query_weight: context.copy_to_device(query_weight)?,
        key_weight: context.copy_to_device(key_weight)?,
    })
}

fn qk_norm_output_buffers(
    context: &Context,
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: leone_cuda::AttentionShape,
) -> TestResult<QkNormOutputBuffers> {
    let empty_cache = vec![0_u16; attention_shape.cache_elements()];
    Ok(QkNormOutputBuffers {
        query_output: context.alloc(query_shape.elements())?,
        key_output: context.alloc(key_shape.elements())?,
        fused_query_output: context.alloc(query_shape.elements())?,
        fused_key_output: context.alloc(key_shape.elements())?,
        key_cache: context.copy_to_device(&empty_cache)?,
        value_cache: context.copy_to_device(&empty_cache)?,
        fused_key_cache: context.copy_to_device(&empty_cache)?,
        fused_value_cache: context.copy_to_device(&empty_cache)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_qk_norm_rope_launch(
    stream: &Stream,
    buffers: &mut QkNormBuffers,
    rope_scratch: &mut RopeScratch,
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: leone_cuda::AttentionShape,
    position: usize,
    epsilon: f32,
) -> TestResult {
    rope_scratch.prepare(stream, position)?;
    qk_norm_rope(
        stream,
        &buffers.query,
        &buffers.query_weight,
        &mut buffers.query_output,
        query_shape,
        &buffers.key,
        &buffers.key_weight,
        &mut buffers.key_output,
        key_shape,
        rope_scratch,
        epsilon,
    )?;
    kv_append(
        stream,
        &buffers.key_output,
        &buffers.value,
        KvCacheMut::F16(&mut buffers.key_cache, &mut buffers.value_cache),
        attention_shape,
        Position::Host(position),
    )?;
    qk_norm_rope_kv_append_f16(
        stream,
        &buffers.query,
        &buffers.query_weight,
        &mut buffers.fused_query_output,
        query_shape,
        &buffers.key,
        &buffers.key_weight,
        &mut buffers.fused_key_output,
        key_shape,
        &buffers.value,
        &mut buffers.fused_key_cache,
        &mut buffers.fused_value_cache,
        attention_shape,
        position,
        rope_scratch,
        epsilon,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_qk_norm_outputs(
    buffers: &QkNormBuffers,
    query_shape: VectorShape,
    key_shape: VectorShape,
    attention_shape: leone_cuda::AttentionShape,
) -> TestResult<QkNormResults> {
    let query_actual = copy_f32_buffer(&buffers.query_output, query_shape.elements())?;
    let key_actual = copy_f32_buffer(&buffers.key_output, key_shape.elements())?;
    let fused_query = copy_f32_buffer(&buffers.fused_query_output, query_shape.elements())?;
    let fused_key = copy_f32_buffer(&buffers.fused_key_output, key_shape.elements())?;
    let mut key_cache = vec![0_u16; attention_shape.cache_elements()];
    let mut value_cache = vec![0_u16; attention_shape.cache_elements()];
    let mut fused_key_cache = vec![0_u16; attention_shape.cache_elements()];
    let mut fused_value_cache = vec![0_u16; attention_shape.cache_elements()];
    buffers.key_cache.copy_to(&mut key_cache)?;
    buffers.value_cache.copy_to(&mut value_cache)?;
    buffers.fused_key_cache.copy_to(&mut fused_key_cache)?;
    buffers.fused_value_cache.copy_to(&mut fused_value_cache)?;
    Ok(QkNormResults {
        query_actual,
        key_actual,
        fused_query,
        fused_key,
        key_cache,
        value_cache,
        fused_key_cache,
        fused_value_cache,
    })
}
