use super::*;

pub(super) struct PrefillAttentionDeviceBuffers {
    pub(super) query: DeviceBuffer<f32>,
    pub(super) keys: DeviceBuffer<u16>,
    pub(super) values: DeviceBuffer<u16>,
    pub(super) output: DeviceBuffer<f32>,
}

struct ProductionPrefillInputs {
    shape: leone_cuda::AttentionShape,
    plan: PrefillPlan,
    query: Vec<f32>,
    keys: Vec<u16>,
    values: Vec<u16>,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn prefill_dequant_matches_scalar_block_decoders() -> TestResult {
    for (format, seed) in [
        (QuantFormat::Q4K, 0x7072_6566_7134_u64),
        (QuantFormat::Q6K, 0x7072_6566_7136_u64),
    ] {
        prefill_dequant_case(format, seed)?;
    }
    Ok(())
}

fn prefill_dequant_case(format: QuantFormat, seed: u64) -> TestResult {
    let shape = QuantizedMatrixShape::new(3, 512, format)?;
    let source = quantized_bytes(shape, seed);
    let observed = run_prefill_dequant_device(&source, shape)?;
    let expected = prefill_dequant_expected(&source, shape, format)?;
    assert_eq!(observed, expected, "{format:?} FP16 dequantization");
    Ok(())
}

fn run_prefill_dequant_device(source: &[u8], shape: QuantizedMatrixShape) -> TestResult<Vec<u16>> {
    let device_source = device_weight_bytes(source, shape)?;
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let d_source = context.copy_to_device(&device_source)?;
    let mut d_output = context.alloc(shape.rows() * shape.columns())?;
    dequantize_k_f16(&stream, &d_source, &mut d_output, shape)?;
    stream.synchronize()?;
    let mut observed = vec![0_u16; shape.rows() * shape.columns()];
    d_output.copy_to(&mut observed)?;
    Ok(observed)
}

fn prefill_dequant_expected(
    source: &[u8],
    shape: QuantizedMatrixShape,
    format: QuantFormat,
) -> TestResult<Vec<u16>> {
    let mut expected = Vec::with_capacity(shape.rows() * shape.columns());
    for row in source.chunks_exact(shape.row_bytes()) {
        let decoded = match format {
            QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(row, shape.columns())?,
            QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(row, shape.columns())?,
            QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(row, shape.columns())?,
        };
        expected.extend(
            decoded
                .into_iter()
                .map(|value| f16::from_f32(value).to_bits()),
        );
    }
    Ok(expected)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn prefill_gemm_matches_fp16_input_and_weight_oracle() -> TestResult {
    let shape = QuantizedMatrixShape::new(37, 512, QuantFormat::Q4K)?;
    let tokens = 7;
    let weights = quantized_bytes(shape, 0x7072_6566_6765_6d6d);
    let input = random_f32(tokens * shape.columns(), 0x7072_6566_696e_7074, -0.25..0.25);
    let (actual, repeated) = run_prefill_gemm_device(&weights, &input, shape, tokens)?;
    assert_f32_bitwise_equal(&actual, &repeated, "prefill GEMM repeat");
    let expected = prefill_gemm_expected(&weights, &input, shape, tokens)?;
    let errors = assert_close("prefill GEMM", &actual, &expected, 2e-2, 2e-3);
    eprintln!("prefill GEMM {errors}");
    Ok(())
}

fn run_prefill_gemm_device(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    tokens: usize,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let device_weights = device_weight_bytes(weights, shape)?;
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let handle = CublasLt::new(&context)?;
    let plan = PrefillPlan::new(tokens, tokens, 4, 2, 32, 512, 512, 512)?;
    let mut scratch = PrefillScratch::new(&context, plan)?;
    let d_weights = context.copy_to_device(&device_weights)?;
    let d_input = context.copy_to_device(input)?;
    let mut d_output = context.alloc(tokens * shape.rows())?;
    prefill_gemm_repeated(
        &handle,
        &stream,
        &d_weights,
        &d_input,
        &mut d_output,
        shape,
        tokens,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_gemm_repeated(
    handle: &CublasLt,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    leone_cuda::prefill_gemm(
        handle, stream, weights, input, output, shape, tokens, scratch,
    )?;
    stream.synchronize()?;
    let mut actual = vec![0.0; tokens * shape.rows()];
    output.copy_to(&mut actual)?;
    leone_cuda::prefill_gemm(
        handle, stream, weights, input, output, shape, tokens, scratch,
    )?;
    stream.synchronize()?;
    let mut repeated = vec![0.0; actual.len()];
    output.copy_to(&mut repeated)?;
    Ok((actual, repeated))
}

fn prefill_gemm_expected(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    tokens: usize,
) -> TestResult<Vec<f64>> {
    let decoded = (0..shape.rows())
        .map(|row| {
            let start = row * shape.row_bytes();
            dequant_row(
                shape.format(),
                &weights[start..start + shape.row_bytes()],
                shape.columns(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut expected = vec![0.0_f64; tokens * shape.rows()];
    for token in 0..tokens {
        for row in 0..shape.rows() {
            expected[token * shape.rows() + row] = decoded[row]
                .iter()
                .zip(&input[token * shape.columns()..(token + 1) * shape.columns()])
                .map(|(weight, input)| {
                    f64::from(f16::from_f32(*weight).to_f32())
                        * f64::from(f16::from_f32(*input).to_f32())
                })
                .sum();
        }
    }
    Ok(expected)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn real_prefill_gemm_is_bitwise_deterministic() -> TestResult {
    let (first, second) = run_real_prefill_gemm()?;
    assert_f32_bitwise_equal(&first, &second, "real prefill GEMM repeat");
    Ok(())
}

fn run_real_prefill_gemm() -> TestResult<(Vec<f32>, Vec<f32>)> {
    let (shape, weights) = real_prefill_weights()?;
    let tokens = 512;
    let input = random_f32(tokens * shape.columns(), 0x7072_6566_7265_616c, -0.25..0.25);
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let handle = CublasLt::new(&context)?;
    let plan = PrefillPlan::new(tokens, tokens, 32, 8, 128, 4_096, 12_288, 12_288)?;
    let mut scratch = PrefillScratch::new(&context, plan)?;
    let (d_weights, d_input, mut d_output) =
        real_prefill_buffers(&context, &weights, &input, shape, tokens)?;
    prefill_gemm_repeated(
        &handle,
        &stream,
        &d_weights,
        &d_input,
        &mut d_output,
        shape,
        tokens,
        &mut scratch,
    )
}

fn real_prefill_buffers(
    context: &Context,
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    tokens: usize,
) -> TestResult<(DeviceBuffer<u8>, DeviceBuffer<f32>, DeviceBuffer<f32>)> {
    let device_weights = device_weight_bytes(weights, shape)?;
    Ok((
        context.copy_to_device(&device_weights)?,
        context.copy_to_device(input)?,
        context.alloc(tokens * shape.rows())?,
    ))
}

fn real_prefill_weights() -> TestResult<(QuantizedMatrixShape, Vec<u8>)> {
    let gguf = Gguf::open(model_path())?;
    let tensor_name = "blk.0.ffn_gate.weight";
    let shape = QuantizedMatrixShape::new(12_288, 4_096, QuantFormat::Q4K)?;
    let weights = gguf.tensor_data(tensor_name)?;
    Ok((shape, weights))
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn prefill_attention_matches_causal_fp16_oracle() -> TestResult {
    let n_head = 4;
    let n_head_kv = 2;
    let head_dim = 32;
    let max_context = 1030;
    let start_position = 2;
    let tokens = 1025;
    let shape = leone_cuda::AttentionShape::new(n_head, n_head_kv, head_dim, max_context)?;
    let plan = PrefillPlan::new(
        tokens,
        start_position + tokens,
        n_head,
        n_head_kv,
        head_dim,
        128,
        256,
        256,
    )?;
    let query = random_f32(
        tokens * shape.query_elements(),
        0x7072_6566_6174_746e,
        -0.5..0.5,
    );
    let cache_elements = shape.cache_elements();
    let keys = random_f32(cache_elements, 0x7072_6566_6b65_7973, -0.5..0.5)
        .into_iter()
        .map(|value| f16::from_f32(value).to_bits())
        .collect::<Vec<_>>();
    let values = random_f32(cache_elements, 0x7072_6566_7661_6c73, -0.5..0.5)
        .into_iter()
        .map(|value| f16::from_f32(value).to_bits())
        .collect::<Vec<_>>();
    let (actual, repeated) =
        run_prefill_attention_device(&query, &keys, &values, shape, start_position, tokens, plan)?;
    assert_f32_bitwise_equal(&actual, &repeated, "prefill attention repeat");
    let keys = keys
        .into_iter()
        .map(|bits| f16::from_bits(bits).to_f32())
        .collect::<Vec<_>>();
    let values = values
        .into_iter()
        .map(|bits| f16::from_bits(bits).to_f32())
        .collect::<Vec<_>>();
    let expected = prefill_attention_oracle(&query, &keys, &values, shape, start_position, tokens);
    let errors = assert_close("prefill attention", &actual, &expected, 2e-3, 2e-2);
    eprintln!("prefill attention {errors}");
    Ok(())
}

fn run_prefill_attention_device(
    query: &[f32],
    keys: &[u16],
    values: &[u16],
    shape: leone_cuda::AttentionShape,
    start_position: usize,
    tokens: usize,
    plan: PrefillPlan,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let handle = CublasLt::new(&context)?;
    let mut scratch = PrefillScratch::new(&context, plan)?;
    let PrefillAttentionDeviceBuffers {
        query: d_query,
        keys: d_keys,
        values: d_values,
        output: mut d_output,
    } = prefill_attention_device_buffers(&context, query, keys, values, shape, tokens)?;
    prefill_attention_repeated(
        &handle,
        &stream,
        &d_query,
        &d_keys,
        &d_values,
        &mut d_output,
        shape,
        start_position,
        tokens,
        &mut scratch,
    )
}

fn prefill_attention_device_buffers(
    context: &Context,
    query: &[f32],
    keys: &[u16],
    values: &[u16],
    shape: leone_cuda::AttentionShape,
    tokens: usize,
) -> TestResult<PrefillAttentionDeviceBuffers> {
    Ok(PrefillAttentionDeviceBuffers {
        query: context.copy_to_device(query)?,
        keys: context.copy_to_device(keys)?,
        values: context.copy_to_device(values)?,
        output: context.alloc(tokens * shape.query_elements())?,
    })
}

#[allow(clippy::too_many_arguments)]
fn prefill_attention_repeated(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    keys: &DeviceBuffer<u16>,
    values: &DeviceBuffer<u16>,
    output: &mut DeviceBuffer<f32>,
    shape: leone_cuda::AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    attention_prefill_f16(
        handle,
        stream,
        query,
        keys,
        values,
        output,
        shape,
        start_position,
        tokens,
        scratch,
    )?;
    stream.synchronize()?;
    let mut actual = vec![0.0; tokens * shape.query_elements()];
    output.copy_to(&mut actual)?;
    attention_prefill_f16(
        handle,
        stream,
        query,
        keys,
        values,
        output,
        shape,
        start_position,
        tokens,
        scratch,
    )?;
    stream.synchronize()?;
    let mut repeated = vec![0.0; actual.len()];
    output.copy_to(&mut repeated)?;
    Ok((actual, repeated))
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn production_prefill_attention_is_bitwise_deterministic() -> TestResult {
    let (first, second) = run_production_prefill_attention()?;
    assert_f32_bitwise_equal(&first, &second, "production prefill attention repeat");
    Ok(())
}

fn run_production_prefill_attention() -> TestResult<(Vec<f32>, Vec<f32>)> {
    let tokens = 512;
    let ProductionPrefillInputs {
        shape,
        plan,
        query,
        keys,
        values,
    } = production_prefill_inputs(tokens)?;
    run_prefill_attention_device(&query, &keys, &values, shape, 0, tokens, plan)
}

fn production_prefill_inputs(tokens: usize) -> TestResult<ProductionPrefillInputs> {
    let shape = leone_cuda::AttentionShape::new(32, 8, 128, tokens)?;
    let plan = PrefillPlan::new(tokens, tokens, 32, 8, 128, 4_096, 12_288, 12_288)?;
    let query = random_f32(
        tokens * shape.query_elements(),
        0x7072_6f64_6174_746e,
        -0.5..0.5,
    );
    let keys = random_f32(shape.cache_elements(), 0x7072_6f64_6b65_7973, -0.5..0.5)
        .into_iter()
        .map(|value| f16::from_f32(value).to_bits())
        .collect();
    let values = random_f32(shape.cache_elements(), 0x7072_6f64_7661_6c73, -0.5..0.5)
        .into_iter()
        .map(|value| f16::from_f32(value).to_bits())
        .collect();
    Ok(ProductionPrefillInputs {
        shape,
        plan,
        query,
        keys,
        values,
    })
}

// The generated sequential baseline covers dense Qwen3 Q4_K_M with F16 KV on SM89.
// The test prints the sequential and chunked greedy prefix without comparing them: the two
// paths use FP16 and q8 activations and differ by design (`docs/branch-numerics.md`, N4).
#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn chunked_prefill_characterizes_kv_and_greedy_tokens() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let prompt = vec![1_u32; 512];
    let result = runtime.characterize_prefill(&prompt, 32, 512)?;
    eprintln!("sequential tokens: {:?}", result.sequential_tokens);
    assert_prefill_kv_bounds(&result);
    assert!(result.repeated_kv_bits.compared > 0);
    assert_eq!(result.repeated_kv_bits.mismatching, 0);
    assert_eq!(
        result.chunked_tokens, result.repeated_chunked_tokens,
        "chunked prefill continuation changed between identical runs"
    );
    let baseline: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../fixtures/cuda-sm89-sequential.json"
    ))?;
    let expected: Vec<u32> = serde_json::from_value(baseline["sequential_tokens"].clone())?;
    assert_eq!(
        result.sequential_tokens, expected,
        "F16-KV sequential decode differs from the SM89 baseline across SM counts"
    );
    let token_matches = result
        .sequential_tokens
        .iter()
        .zip(&result.chunked_tokens)
        .take_while(|(left, right)| left == right)
        .count();
    eprintln!(
        "sequential vs chunked greedy prefix: {token_matches}/{}",
        result.sequential_tokens.len()
    );
    Ok(())
}

fn assert_prefill_kv_bounds(result: &leone::PrefillCharacterization) {
    const KV_MAX_ABS_TOLERANCE: f32 = 0.5;
    for layer in &result.layers {
        eprintln!(
            "layer {:02}: key abs={:.6e} rel={:.6e}; value abs={:.6e} rel={:.6e}",
            layer.layer,
            layer.key_max_abs,
            layer.key_max_rel,
            layer.value_max_abs,
            layer.value_max_rel,
        );
        assert!(layer.key_max_abs.is_finite());
        assert!(layer.key_max_rel.is_finite());
        assert!(layer.value_max_abs.is_finite());
        assert!(layer.value_max_rel.is_finite());
        assert!(
            layer.key_max_abs <= KV_MAX_ABS_TOLERANCE,
            "layer {} key max absolute error exceeds {KV_MAX_ABS_TOLERANCE}",
            layer.layer,
        );
        assert!(
            layer.value_max_abs <= KV_MAX_ABS_TOLERANCE,
            "layer {} value max absolute error exceeds {KV_MAX_ABS_TOLERANCE}",
            layer.layer,
        );
    }
    for layer in &result.repeated_layers {
        assert_eq!(layer.key_max_abs, 0.0, "repeat layer {} key", layer.layer);
        assert_eq!(
            layer.value_max_abs, 0.0,
            "repeat layer {} value",
            layer.layer
        );
    }
    eprintln!("repeated chunked prefill KV matches bitwise across all layers");
}

struct ChunkedGreedyCharacterizationSkip<'a> {
    device: &'a leone_cuda::CudaDeviceInfo,
}

impl std::fmt::Display for ChunkedGreedyCharacterizationSkip<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "SKIP chunked_prefill_4090_greedy_characterization: device={:?}, sm_count={}; \
             reason=chunked prefill greedy tokens depend on the cuBLASLt algorithm choice; \
             see docs/branch-numerics.md (N4)",
            self.device.name, self.device.sm_count
        )
    }
}

/// Characterizes RTX 4090 chunked greedy token agreement; this property is not a contract.
#[test]
#[ignore = "requires an RTX 4090 and the Qwen3 Q4_K_M model"]
fn chunked_prefill_4090_greedy_characterization() -> TestResult {
    let device = Context::new(0)?.device_info()?;
    if device.name != "NVIDIA GeForce RTX 4090" {
        eprintln!("{}", ChunkedGreedyCharacterizationSkip { device: &device });
        return Ok(());
    }
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let result = runtime.characterize_prefill(&vec![1_u32; 512], 32, 512)?;
    assert_eq!(
        result.sequential_tokens, result.chunked_tokens,
        "RTX 4090 chunked prefill changed the 32-token greedy continuation"
    );
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn chunked_prefill_cancels_between_position_blocks() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let prompt = " one".repeat(leone::DEFAULT_PREFILL_CHUNK_TOKENS + 1_024);
    let mut cancellation_checks = 0;
    let result = runtime.generate(
        &prompt,
        GenerateOptions::greedy(1),
        |_| panic!("cancelled prefill must not emit a token"),
        || {
            cancellation_checks += 1;
            cancellation_checks == 2
        },
    )?;
    assert!(result.stats.cancelled);
    assert_eq!(result.stats.emitted_tokens, 0);
    assert_eq!(
        result.stats.prompt_tokens,
        leone::DEFAULT_PREFILL_CHUNK_TOKENS
    );
    Ok(())
}
