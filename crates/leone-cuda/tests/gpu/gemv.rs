use super::*;

struct QkvDeviceOutputs {
    query: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    scratch: GemvScratch,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q4_k_gemv_matches_f64_oracle() -> TestResult {
    // q8_1 activation rounding dominates this synthetic case. Random block
    // codes also cause output cancellation, so the bound includes an absolute
    // term. Real model tensors have a separate relative-error gate below.
    let shape = QuantizedMatrixShape::new(37, 1_024, QuantFormat::Q4K)?;
    let weights = quantized_bytes(shape, 0x7134_5f67_656d_7634);
    let input = random_f32(shape.columns(), 0x7134_5f69_6e70_7574, -0.5..0.5);
    let expected = gemv_oracle(&weights, &input, shape)?;
    let actual = run_gemv(&weights, &input, shape)?;
    let errors = assert_close("Q4_K GEMV", &actual, &expected, 1.0, 2e-2);
    eprintln!("Q4_K GEMV {errors}");
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q6_k_gemv_matches_f64_oracle() -> TestResult {
    // q8_1 activation rounding dominates this synthetic case. Random block
    // codes also cause output cancellation, so the bound includes an absolute
    // term. Real model tensors have a separate relative-error gate below.
    let shape = QuantizedMatrixShape::new(37, 1_024, QuantFormat::Q6K)?;
    let weights = quantized_bytes(shape, 0x7136_5f67_656d_7636);
    let input = random_f32(shape.columns(), 0x7136_5f69_6e70_7574, -0.25..0.25);
    let expected = gemv_oracle(&weights, &input, shape)?;
    let actual = run_gemv(&weights, &input, shape)?;
    let errors = assert_close("Q6_K GEMV", &actual, &expected, 1.0, 2e-2);
    eprintln!("Q6_K GEMV {errors}");
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn gemv_propagates_non_finite_activations() -> TestResult {
    let mut failures = Vec::new();
    for (format, columns) in [
        (QuantFormat::Q4K, 1_024),
        (QuantFormat::Q4K, 12_288),
        (QuantFormat::Q6K, 1_024),
        (QuantFormat::Q8Zero, 1_024),
    ] {
        for (name, poison) in [("NaN", f32::NAN), ("+inf", f32::INFINITY)]
            .into_iter()
            .chain([("-inf", f32::NEG_INFINITY)])
        {
            for index in [0, 17, columns - 1] {
                non_finite_case(format, columns, index, poison, &mut failures)?;
                eprintln!("{format:?} columns {columns} {name} at {index} checked");
            }
        }
    }
    assert!(
        failures.is_empty(),
        "finite output for non-finite input: {failures:#?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn gemv_activation_scale_range_is_characterized() -> TestResult {
    let mut failures = Vec::new();
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        for maximum in SCALE_RANGE_MAXIMA {
            let case = scale_range_case(format, maximum)?;
            eprintln!("{format:?} max|x| {maximum:e}: {case}");
            if let Some(failure) = case.contract_violation() {
                failures.push(format!("{format:?} max|x| {maximum:e}: {failure}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    Ok(())
}

const SCALE_RANGE_MAXIMA: [f32; 10] = [1e-7, 3e-6, 5e-6, 1e-4, 5e-3, 1e-2, 1e0, 1e6, 1e7, 1e8];

struct ScaleRangeCase {
    maximum: f32,
    cuda_error: f64,
    cpu_error: f64,
    cuda_cpu_error: f64,
    zero_rows: usize,
    non_finite_rows: usize,
    rows: usize,
}

impl std::fmt::Display for ScaleRangeCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cuda err/bound {:.3e}, cpu err/bound {:.3e}, cuda-cpu/bound {:.3e}, \
             zero rows {}/{}, non-finite rows {}/{}",
            self.cuda_error,
            self.cpu_error,
            self.cuda_cpu_error,
            self.zero_rows,
            self.rows,
            self.non_finite_rows,
            self.rows
        )
    }
}

impl ScaleRangeCase {
    /// Pins the current q8_1 contract: the FP16 stored scale drops blocks below
    /// 2^-25 * 127 and overflows above 65504 * 127, on CPU and CUDA alike.
    fn contract_violation(&self) -> Option<String> {
        let scale = f64::from(self.maximum) / 127.0;
        if scale > 65504.0 {
            return (self.non_finite_rows != self.rows || self.cpu_error.is_finite())
                .then(|| "expected FP16 scale overflow on CUDA and CPU".to_string());
        }
        if self.non_finite_rows > 0 || self.cuda_cpu_error > 1e-3 {
            return Some(format!("unexpected divergence: {self}"));
        }
        if scale < 2.0_f64.powi(-25) {
            return (self.zero_rows != self.rows).then(|| "expected dropped blocks".to_string());
        }
        (self.zero_rows > 0 || self.cuda_error > 0.1).then(|| format!("unexpected error: {self}"))
    }
}

fn scale_range_input(columns: usize, maximum: f32, seed: u64) -> Vec<f32> {
    let mut input = random_f32(columns, seed, -1.0..1.0);
    for block in input.chunks_exact_mut(32) {
        block[0] = 1.0;
    }
    input.iter().map(|value| value * maximum).collect()
}

fn scale_range_case(format: QuantFormat, maximum: f32) -> TestResult<ScaleRangeCase> {
    let shape = QuantizedMatrixShape::new(16, 1_024, format)?;
    let weights = quantized_bytes(shape, 0x7363_616c_655f_7267);
    let input = scale_range_input(shape.columns(), maximum, 0x7363_616c_655f_696e);
    let expected = gemv_oracle(&weights, &input, shape)?;
    let bounds = gemv_bounds(&weights, &input, shape)?;
    let cuda = run_gemv(&weights, &input, shape)?;
    let cpu = run_cpu_q8_1_gemv(&weights, &input, shape)?;
    Ok(ScaleRangeCase {
        maximum,
        cuda_error: worst_ratio(&cuda, &expected, &bounds),
        cpu_error: worst_ratio(&cpu, &expected, &bounds),
        cuda_cpu_error: worst_ratio(
            &cuda,
            &cpu.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            &bounds,
        ),
        zero_rows: cuda.iter().filter(|value| **value == 0.0).count(),
        non_finite_rows: cuda.iter().filter(|value| !value.is_finite()).count(),
        rows: shape.rows(),
    })
}

fn worst_ratio(actual: &[f32], expected: &[f64], bounds: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .zip(bounds)
        .map(|((actual, expected), bound)| {
            let error = (f64::from(*actual) - expected).abs();
            if error.is_nan() {
                f64::INFINITY
            } else {
                error / bound
            }
        })
        .fold(0.0, f64::max)
}

fn gemv_bounds(weights: &[u8], input: &[f32], shape: QuantizedMatrixShape) -> TestResult<Vec<f64>> {
    (0..shape.rows())
        .map(|row| {
            let start = row * shape.row_bytes();
            let values = dequant_row(
                shape.format(),
                &weights[start..start + shape.row_bytes()],
                shape.columns(),
            )?;
            Ok(values
                .iter()
                .zip(input)
                .map(|(weight, input)| f64::from(*weight).abs() * f64::from(*input).abs())
                .sum())
        })
        .collect()
}

fn cpu_matrix(shape: QuantizedMatrixShape) -> TestResult<leone::QuantMatrix> {
    let format = match shape.format() {
        QuantFormat::Q4K => leone::QuantFormat::Q4K,
        QuantFormat::Q6K => leone::QuantFormat::Q6K,
        QuantFormat::Q8Zero => leone::QuantFormat::Q8Zero,
    };
    Ok(leone::QuantMatrix::new(
        shape.rows(),
        shape.columns(),
        format,
    )?)
}

fn run_cpu_q8_1_gemv(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult<Vec<f32>> {
    let matrix = cpu_matrix(shape)?;
    let mut backend = leone::CpuBackend::with_q8_1_activations();
    let weights = backend.upload(matrix.layout()?, weights)?;
    let input = backend.upload(BufferLayout::f32(input.len())?, &f32_bytes(input))?;
    let mut output = backend.allocate(BufferLayout::f32(shape.rows())?)?;
    backend.gemv(&weights, &input, &mut output, matrix)?;
    let mut values = vec![0.0; shape.rows()];
    backend.read_f32(&output, &mut values)?;
    Ok(values)
}

fn non_finite_case(
    format: QuantFormat,
    columns: usize,
    index: usize,
    poison: f32,
    failures: &mut Vec<String>,
) -> TestResult {
    let shape = QuantizedMatrixShape::new(37, columns, format)?;
    let weights = quantized_bytes(shape, 0x6e6f_6e66_696e_6974);
    let mut input = random_f32(columns, 0x6e6f_6e66_696e_6975, -0.25..0.25);
    input[index] = poison;
    let expected = gemv_oracle(&weights, &input, shape)?;
    let single = run_gemv(&weights, &input, shape)?;
    let multi = run_poisoned_width_three(&weights, shape, index, poison)?;
    let multi = &multi[shape.rows()..2 * shape.rows()];
    for (path, actual) in [("single", &single[..]), ("multi", multi)] {
        let count = finite_where_oracle_is_not(&expected, actual);
        if count > 0 {
            failures.push(format!(
                "{path} {format:?} columns {columns} value {poison} at {index}: {count} of {} rows finite",
                shape.rows()
            ));
        }
    }
    Ok(())
}

fn finite_where_oracle_is_not(expected: &[f64], actual: &[f32]) -> usize {
    expected
        .iter()
        .zip(actual)
        .filter(|(expected, actual)| !expected.is_finite() && actual.is_finite())
        .count()
}

fn run_poisoned_width_three(
    weights: &[u8],
    shape: QuantizedMatrixShape,
    index: usize,
    poison: f32,
) -> TestResult<Vec<f32>> {
    let columns = shape.columns();
    let mut input = random_f32(3 * columns, 0x6e6f_6e66_696e_6976, -0.25..0.25);
    input[columns + index] = poison;
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let d_weights = context.copy_to_device(&device_weight_bytes(weights, shape)?)?;
    let d_input = context.copy_to_device(&input)?;
    let mut d_output = context.alloc(3 * shape.rows())?;
    let mut scratch = GemvScratch::new_multi(&context, columns, 3)?;
    run_multi_gemv(
        &stream,
        &d_weights,
        &d_input,
        &mut d_output,
        &mut scratch,
        shape,
        3,
    )
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn multi_gemv_matches_single_gemv_bitwise() -> TestResult {
    for (format, columns, seed) in [
        (QuantFormat::Q4K, 4_096, 0x6d75_6c74_695f_7134),
        (QuantFormat::Q4K, 12_288, 0x6d75_6c74_695f_3438),
        (QuantFormat::Q4K, 1_024, 0x6d75_6c74_695f_7130),
        (QuantFormat::Q6K, 4_096, 0x6d75_6c74_695f_7136),
    ] {
        multi_gemv_case(format, columns, seed)?;
    }
    Ok(())
}

fn multi_gemv_case(format: QuantFormat, columns: usize, seed: u64) -> TestResult {
    let shape = QuantizedMatrixShape::new(37, columns, format)?;
    let weights = quantized_bytes(shape, seed);
    let device_weights = device_weight_bytes(&weights, shape)?;
    for positions in 1..=8 {
        multi_gemv_position(
            &weights,
            &device_weights,
            shape,
            columns,
            seed,
            format,
            positions,
        )?;
    }
    Ok(())
}

fn multi_gemv_position(
    weights: &[u8],
    device_weights: &[u8],
    shape: QuantizedMatrixShape,
    columns: usize,
    seed: u64,
    format: QuantFormat,
    positions: usize,
) -> TestResult {
    let input = random_f32(positions * columns, seed ^ positions as u64, -0.25..0.25);
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let d_weights = context.copy_to_device(device_weights)?;
    let d_input = context.copy_to_device(&input)?;
    let mut d_output = context.alloc(positions * shape.rows())?;
    let mut scratch = GemvScratch::new_multi(&context, columns, positions)?;
    let actual = run_multi_gemv(
        &stream,
        &d_weights,
        &d_input,
        &mut d_output,
        &mut scratch,
        shape,
        positions,
    )?;
    compare_multi_gemv(&actual, weights, &input, shape, positions, format)
}

#[allow(clippy::too_many_arguments)]
fn run_multi_gemv(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
) -> TestResult<Vec<f32>> {
    leone_cuda::gemm_rows(
        stream, weights, input, None, output, scratch, shape, positions,
    )?;
    stream.synchronize()?;
    let mut actual = vec![0.0; positions * shape.rows()];
    output.copy_to(&mut actual)?;
    Ok(actual)
}

fn compare_multi_gemv(
    actual: &[f32],
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    positions: usize,
    format: QuantFormat,
) -> TestResult {
    for position in 0..positions {
        let expected = run_gemv(
            weights,
            &input[position * shape.columns()..(position + 1) * shape.columns()],
            shape,
        )?;
        assert_f32_bitwise_equal(
            &actual[position * shape.rows()..(position + 1) * shape.rows()],
            &expected,
            &format!("{format:?} width {positions} position {position}"),
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn verify_logits_match_sequential_decode_bitwise() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    for dtype in [KvCacheDtype::F16, KvCacheDtype::F32] {
        for depth in [32, 512] {
            let prompt = vec![1_u32; depth];
            for width in 1..=8 {
                let input = vec![1_u32; width];
                let result = runtime.characterize_verify(&prompt, &input, dtype)?;
                assert_eq!(
                    result.mismatching_floats, 0,
                    "{dtype:?} depth {depth} width {width}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn qkv_gemv_matches_three_f64_oracles() -> TestResult {
    // All projections use q8_1 activations. Random block codes need an
    // absolute term near zero.
    let query_shape = QuantizedMatrixShape::new(37, 1_024, QuantFormat::Q4K)?;
    let key_shape = QuantizedMatrixShape::new(11, 1_024, QuantFormat::Q6K)?;
    let value_shape = QuantizedMatrixShape::new(11, 1_024, QuantFormat::Q4K)?;
    let query_weights = quantized_bytes(query_shape, 0x716b_765f_7177_6774);
    let key_weights = quantized_bytes(key_shape, 0x716b_765f_6b77_6774);
    let value_weights = quantized_bytes(value_shape, 0x716b_765f_7677_6774);
    let input = random_f32(1_024, 0x716b_765f_696e_7074, -0.25..0.25);
    let (query, key, value) = run_qkv_gemv_device(
        &query_weights,
        query_shape,
        &key_weights,
        key_shape,
        &value_weights,
        value_shape,
        &input,
    )?;
    let query_expected = gemv_oracle(&query_weights, &input, query_shape)?;
    let key_expected = gemv_oracle(&key_weights, &input, key_shape)?;
    let value_expected = gemv_oracle(&value_weights, &input, value_shape)?;
    let query_errors = assert_close("QKV query", &query, &query_expected, 1.0, 2e-2);
    let key_errors = assert_close("QKV key", &key, &key_expected, 1.0, 2e-2);
    let value_errors = assert_close("QKV value", &value, &value_expected, 1.0, 2e-2);
    eprintln!("QKV query {query_errors}; key {key_errors}; value {value_errors}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qkv_gemv_device(
    query_weights: &[u8],
    query_shape: QuantizedMatrixShape,
    key_weights: &[u8],
    key_shape: QuantizedMatrixShape,
    value_weights: &[u8],
    value_shape: QuantizedMatrixShape,
    input: &[f32],
) -> TestResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let (d_query_weights, d_key_weights, d_value_weights) = qkv_device_weights(
        &context,
        query_weights,
        query_shape,
        key_weights,
        value_weights,
        value_shape,
    )?;
    let d_input = context.copy_to_device(input)?;
    let QkvDeviceOutputs {
        query: mut d_query,
        key: mut d_key,
        value: mut d_value,
        mut scratch,
    } = qkv_device_outputs(&context, query_shape, key_shape, value_shape)?;
    run_qkv_gemv_once(
        &stream,
        &d_query_weights,
        query_shape,
        &d_key_weights,
        key_shape,
        &d_value_weights,
        value_shape,
        &d_input,
        &mut d_query,
        &mut d_key,
        &mut d_value,
        &mut scratch,
    )?;
    stream.synchronize()?;
    copy_qkv_outputs(
        &d_query,
        &d_key,
        &d_value,
        query_shape,
        key_shape,
        value_shape,
    )
}

fn copy_qkv_outputs(
    query: &DeviceBuffer<f32>,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    query_shape: QuantizedMatrixShape,
    key_shape: QuantizedMatrixShape,
    value_shape: QuantizedMatrixShape,
) -> TestResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    Ok((
        copy_f32_buffer(query, query_shape.rows())?,
        copy_f32_buffer(key, key_shape.rows())?,
        copy_f32_buffer(value, value_shape.rows())?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn qkv_device_weights(
    context: &Context,
    query_weights: &[u8],
    query_shape: QuantizedMatrixShape,
    key_weights: &[u8],
    value_weights: &[u8],
    value_shape: QuantizedMatrixShape,
) -> TestResult<(DeviceBuffer<u8>, DeviceBuffer<u8>, DeviceBuffer<u8>)> {
    let query_device_weights = device_weight_bytes(query_weights, query_shape)?;
    let value_device_weights = device_weight_bytes(value_weights, value_shape)?;
    Ok((
        context.copy_to_device(&query_device_weights)?,
        context.copy_to_device(key_weights)?,
        context.copy_to_device(&value_device_weights)?,
    ))
}

fn qkv_device_outputs(
    context: &Context,
    query_shape: QuantizedMatrixShape,
    key_shape: QuantizedMatrixShape,
    value_shape: QuantizedMatrixShape,
) -> TestResult<QkvDeviceOutputs> {
    Ok(QkvDeviceOutputs {
        query: context.alloc(query_shape.rows())?,
        key: context.alloc(key_shape.rows())?,
        value: context.alloc(value_shape.rows())?,
        scratch: GemvScratch::new(context, query_shape)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_qkv_gemv_once(
    stream: &Stream,
    query_weights: &DeviceBuffer<u8>,
    query_shape: QuantizedMatrixShape,
    key_weights: &DeviceBuffer<u8>,
    key_shape: QuantizedMatrixShape,
    value_weights: &DeviceBuffer<u8>,
    value_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    query: &mut DeviceBuffer<f32>,
    key: &mut DeviceBuffer<f32>,
    value: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
) -> TestResult {
    qkv_gemv(
        stream,
        query_weights,
        query_shape,
        key_weights,
        key_shape,
        value_weights,
        value_shape,
        input,
        query,
        key,
        value,
        scratch,
        false,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn real_q4_k_4096_square_gemv_matches_spot_oracle() -> TestResult {
    // Model codes, not random blocks. Spot rows use a 1e-3 absolute and 1e-2
    // relative bound. Relative error is also gated for references above 1e-2.
    let gguf = Gguf::open(model_path())?;
    let tensor_name = "blk.0.attn_output.weight";
    let tensor = gguf.tensor(tensor_name).ok_or("missing attention output")?;
    assert_eq!(tensor.dtype, GgmlType::Q4_K);
    assert_eq!(tensor.shape, [4_096, 4_096]);
    let shape = QuantizedMatrixShape::new(4_096, 4_096, QuantFormat::Q4K)?;
    let weights = gguf.tensor_data(tensor_name)?;
    let input = random_f32(shape.columns(), 0x7265_616c_5f71_346b, -0.1..0.1);
    let actual = run_gemv(&weights, &input, shape)?;
    let rows = [0, 1, 2_047, 4_095];
    let expected = gemv_spot_oracle(&weights, &input, shape, &rows)?;
    let observed = rows.map(|row| actual[row]);
    let errors = assert_close("real Q4_K GEMV", &observed, &expected, 1e-3, 1e-2);
    assert!(errors.max_abs <= 1e-3, "real Q4_K {errors}");
    assert!(errors.max_rel_above_floor <= 1e-2, "real Q4_K {errors}");
    eprintln!("real Q4_K 4096x4096 GEMV {errors}");
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn real_q4_k_production_shapes_match_spot_oracles() -> TestResult {
    let gguf = Gguf::open(model_path())?;
    let cases = [
        ("blk.0.attn_k.weight", 1_024, 4_096, 0x7134_5f31_u64),
        ("blk.0.attn_output.weight", 4_096, 4_096, 0x7134_5f32),
        ("blk.0.ffn_gate.weight", 12_288, 4_096, 0x7134_5f33),
        ("blk.4.ffn_down.weight", 4_096, 12_288, 0x7134_5f34),
    ];
    for (tensor_name, rows, columns, seed) in cases {
        let tensor = gguf.tensor(tensor_name).ok_or("missing Q4_K tensor")?;
        assert_eq!(tensor.dtype, GgmlType::Q4_K);
        assert_eq!(tensor.shape, [columns as u64, rows as u64]);
        let shape = QuantizedMatrixShape::new(rows, columns, QuantFormat::Q4K)?;
        let weights = gguf.tensor_data(tensor_name)?;
        let input = random_f32(columns, seed, -0.1..0.1);
        let actual = run_gemv(&weights, &input, shape)?;
        let spot_rows = [0, 1, rows / 3, rows / 2, rows - 2, rows - 1];
        let expected = gemv_spot_oracle(&weights, &input, shape, &spot_rows)?;
        let observed = spot_rows.map(|row| actual[row]);
        let errors = assert_close(tensor_name, &observed, &expected, 5e-3, 1e-2);
        assert!(errors.relative_l_inf() <= 1e-2, "{tensor_name} {errors}");
        eprintln!("real Q4_K {rows}x{columns} GEMV {errors}");
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn real_q6_k_vocab_gemv_matches_spot_oracle() -> TestResult {
    // Full 151,936 by 4,096 production grid. Three rows use a 2e-3 absolute
    // and 1e-3 relative oracle bound.
    let gguf = Gguf::open(model_path())?;
    let tensor_name = "output.weight";
    let tensor = gguf.tensor(tensor_name).ok_or("missing output weight")?;
    assert_eq!(tensor.dtype, GgmlType::Q6_K);
    assert_eq!(tensor.shape, [4_096, 151_936]);
    let shape = QuantizedMatrixShape::new(151_936, 4_096, QuantFormat::Q6K)?;
    let weights = gguf.tensor_data(tensor_name)?;
    let input = random_f32(shape.columns(), 0x7265_616c_5f71_366b, -0.05..0.05);
    let actual = run_gemv(&weights, &input, shape)?;
    let rows = [0, 75_968, 151_935];
    let expected = gemv_spot_oracle(&weights, &input, shape, &rows)?;
    let observed = rows.map(|row| actual[row]);
    let errors = assert_close("real Q6_K vocab GEMV", &observed, &expected, 2e-3, 1e-3);
    eprintln!("real Q6_K 151936x4096 GEMV {errors}");
    Ok(())
}
