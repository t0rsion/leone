mod support;
use half::f16;
use leone::{Backend, BufferLayout, BufferStorage, PrefillPlan, QuantMatrix};
use leone_cuda::{
    dequantize_k_f16, embedding_gather_batch, embedding_gather_q8_0,
    embedding_gather_q8_0_device_row, gemm_rows, gemv_q8_0, gemv_q8_0_residual, Context,
    CudaBackend, CudaBuffer, DeviceBuffer, GemvScratch, QuantFormat, QuantizedMatrixShape, Stream,
};
use leone_gguf::ref_dequant;
use std::error::Error;
use support::{read_f32 as read_backend, upload_f32};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const SCALE_EDGES: [u16; 14] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3555, 0xb555, 0x3c00, 0xbc00,
    0x7bff, 0xfbff,
];

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_all_codes_and_positions_match_scalar_decoder() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = QuantizedMatrixShape::new(256 * 32, 32, QuantFormat::Q8Zero)?;
    for scale in SCALE_EDGES {
        exhaustive_scale_case(&context, &stream, shape, scale)?;
    }
    Ok(())
}

fn exhaustive_scale_case(
    context: &Context,
    stream: &Stream,
    shape: QuantizedMatrixShape,
    scale: u16,
) -> TestResult {
    let bytes = exhaustive_blocks(scale);
    let expected = ref_dequant::q8_0::dequant_row(&bytes, shape.rows() * shape.columns())?;
    let weights = context.copy_to_device(&bytes)?;
    let rows: Vec<_> = (0..shape.rows() as u32).collect();
    let rows = context.copy_to_device(&rows)?;
    let mut output = context.alloc(expected.len())?;
    embedding_gather_batch(stream, &weights, &rows, &mut output, shape, shape.rows())?;
    assert_bits(&read_device(stream, &output)?, &expected);
    check_prefill_conversion(context, stream, &weights, shape, &expected)?;
    exhaustive_gemv(context, stream, &weights, shape, &expected)
}

fn check_prefill_conversion(
    context: &Context,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    shape: QuantizedMatrixShape,
    expected: &[f32],
) -> TestResult {
    let mut converted = context.alloc(expected.len())?;
    dequantize_k_f16(stream, weights, &mut converted, shape)?;
    stream.synchronize()?;
    let mut observed = vec![0_u16; expected.len()];
    converted.copy_to(&mut observed)?;
    let expected_half: Vec<_> = expected
        .iter()
        .map(|x| f16::from_f32(*x).to_bits())
        .collect();
    assert_eq!(observed, expected_half, "FP16 conversion");
    Ok(())
}

fn exhaustive_blocks(scale: u16) -> Vec<u8> {
    let mut bytes = vec![0; 256 * 32 * 34];
    for code in 0..256 {
        for position in 0..32 {
            let block = &mut bytes[(code * 32 + position) * 34..][..34];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            block[2 + position] = code as u8;
        }
    }
    bytes
}

fn exhaustive_gemv(
    context: &Context,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    shape: QuantizedMatrixShape,
    decoded: &[f32],
) -> TestResult {
    // A block filled with 127 has an exactly representable q8_1 scale of 1.
    let input = context.copy_to_device(&[127.0_f32; 32])?;
    let mut output = context.alloc(shape.rows())?;
    let mut scratch = GemvScratch::new(context, shape)?;
    gemv_q8_0(stream, weights, &input, &mut output, &mut scratch, shape)?;
    let expected: Vec<_> = decoded
        .chunks_exact(32)
        .map(|row| row.iter().map(|x| f64::from(*x) * 127.0).sum::<f64>() as f32)
        .collect();
    assert_eq!(read_device(stream, &output)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_gemv_residual_and_verifier_match_f64_oracle() -> TestResult {
    for columns in [32, 96, 256, 1056] {
        for positions in 1..=8 {
            projection_case(columns, positions)?;
        }
    }
    Ok(())
}

fn projection_case(columns: usize, positions: usize) -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = QuantizedMatrixShape::new(37, columns, QuantFormat::Q8Zero)?;
    let bytes = quantized_bytes(leone::QuantFormat::Q8Zero, shape.rows(), columns);
    let decoded = ref_dequant::q8_0::dequant_row(&bytes, shape.rows() * columns)?;
    let input = inputs(columns * positions);
    let residual: Vec<_> = (0..shape.rows() * positions)
        .map(|i| i as f32 / 17.0)
        .collect();
    let expected = matrix_oracle(&decoded, &q8_input_oracle(&input), columns);
    let actual = run_verifier_case(&context, &stream, &bytes, shape, &input, &residual)?;
    let expected_residual: Vec<_> = expected
        .iter()
        .zip(&residual)
        .map(|(x, r)| *x + f64::from(*r))
        .collect();
    assert_close(&actual, &expected_residual);
    compare_single_rows(&context, &stream, &bytes, shape, &input, &expected)?;
    let repeated = run_verifier_case(&context, &stream, &bytes, shape, &input, &residual)?;
    assert_bits(&actual, &repeated);
    Ok(())
}

fn run_verifier_case(
    context: &Context,
    stream: &Stream,
    bytes: &[u8],
    shape: QuantizedMatrixShape,
    input: &[f32],
    residual: &[f32],
) -> TestResult<Vec<f32>> {
    let positions = input.len() / shape.columns();
    let weights = context.copy_to_device(bytes)?;
    let input = context.copy_to_device(input)?;
    let residual = context.copy_to_device(residual)?;
    let mut output = context.alloc(positions * shape.rows())?;
    let mut scratch = GemvScratch::new_multi(context, shape.columns(), positions)?;
    gemm_rows(
        stream,
        &weights,
        &input,
        Some(&residual),
        &mut output,
        &mut scratch,
        shape,
        positions,
    )?;
    read_device(stream, &output)
}

fn compare_single_rows(
    context: &Context,
    stream: &Stream,
    bytes: &[u8],
    shape: QuantizedMatrixShape,
    input: &[f32],
    expected: &[f64],
) -> TestResult {
    let weights = context.copy_to_device(bytes)?;
    for (input, expected) in input
        .chunks_exact(shape.columns())
        .zip(expected.chunks_exact(shape.rows()))
    {
        let (plain, residual) = single_projection(context, stream, &weights, shape, input)?;
        assert_close(&plain, expected);
        let expected: Vec<_> = expected
            .iter()
            .enumerate()
            .map(|(i, x)| *x + f64::from(-(i as f32) / 13.0))
            .collect();
        assert_close(&residual, &expected);
    }
    Ok(())
}

fn single_projection(
    context: &Context,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    shape: QuantizedMatrixShape,
    input: &[f32],
) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let input = context.copy_to_device(input)?;
    let residual: Vec<_> = (0..shape.rows()).map(|i| -(i as f32) / 13.0).collect();
    let residual = context.copy_to_device(&residual)?;
    let mut output = context.alloc(shape.rows())?;
    let mut scratch = GemvScratch::new(context, shape)?;
    gemv_q8_0(stream, weights, &input, &mut output, &mut scratch, shape)?;
    let plain = read_device(stream, &output)?;
    gemv_q8_0_residual(
        stream,
        weights,
        &input,
        Some(&residual),
        &mut output,
        &mut scratch,
        shape,
        true,
    )?;
    Ok((plain, read_device(stream, &output)?))
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_embedding_selectors_cover_multiblock_rows() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = QuantizedMatrixShape::new(37, 96, QuantFormat::Q8Zero)?;
    let bytes = quantized_bytes(leone::QuantFormat::Q8Zero, shape.rows(), shape.columns());
    let decoded = ref_dequant::q8_0::dequant_row(&bytes, shape.rows() * shape.columns())?;
    let table = context.copy_to_device(&bytes)?;
    let mut output = context.alloc(shape.columns())?;
    for row in [0, 17, 36] {
        let expected = &decoded[row * shape.columns()..][..shape.columns()];
        check_embedding_selectors(&context, &stream, &table, shape, row, expected)?;
    }
    assert!(matches!(
        embedding_gather_q8_0(&stream, &table, &mut output, shape, shape.rows()),
        Err(leone_cuda::Error::RowOutOfBounds { row: 37, rows: 37 })
    ));
    Ok(())
}

fn check_embedding_selectors(
    context: &Context,
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    shape: QuantizedMatrixShape,
    row: usize,
    expected: &[f32],
) -> TestResult {
    let mut output = context.alloc(shape.columns())?;
    embedding_gather_q8_0(stream, table, &mut output, shape, row)?;
    assert_bits(&read_device(stream, &output)?, expected);
    let device_row = context.copy_to_device(&[row as u32])?;
    embedding_gather_q8_0_device_row(stream, table, &device_row, &mut output, shape)?;
    assert_bits(&read_device(stream, &output)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_backend_prefill_and_storage_match_scalar_oracle() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let shape = QuantMatrix::new(37, 96, leone::QuantFormat::Q8Zero)?;
    let bytes = quantized_bytes(shape.format(), shape.rows(), shape.columns());
    let weights = backend_storage_case(&mut backend, shape, &bytes)?;
    let decoded = ref_dequant::q8_0::dequant_row(&bytes, shape.rows() * shape.columns())?;
    backend_prefill_case(&mut backend, &weights, shape, &decoded)?;
    backend_embedding_case(&mut backend, &weights, shape, &decoded)
}

fn backend_storage_case(
    backend: &mut CudaBackend,
    shape: QuantMatrix,
    bytes: &[u8],
) -> TestResult<CudaBuffer> {
    let weights = backend.upload(shape.layout()?, bytes)?;
    let snapshot = backend.download_buffer(&weights)?;
    assert_eq!(snapshot.layout().storage(), BufferStorage::Q8Zero);
    assert_eq!(snapshot.bytes(), bytes);
    let restored = backend.restore_buffer(&snapshot)?;
    Ok(backend.clone_buffer(&restored)?)
}

fn backend_prefill_case(
    backend: &mut CudaBackend,
    weights: &CudaBuffer,
    shape: QuantMatrix,
    decoded: &[f32],
) -> TestResult {
    let tokens = 7;
    let input = inputs(tokens * shape.columns());
    let device_input = upload_f32(backend, &input)?;
    let mut output = backend.allocate(BufferLayout::f32(tokens * shape.rows())?)?;
    backend.prepare_prefill(PrefillPlan::new(tokens, tokens, 1, 1, 32, 96, 96, 96)?)?;
    backend.prefill_gemm(weights, &device_input, &mut output, shape, tokens)?;
    let actual = read_backend(backend, &output, tokens * shape.rows())?;
    check_prefill_oracle(&actual, decoded, &input, shape.columns());
    backend.prefill_gemm(weights, &device_input, &mut output, shape, tokens)?;
    assert_bits(&read_backend(backend, &output, actual.len())?, &actual);
    Ok(())
}

fn check_prefill_oracle(actual: &[f32], weights: &[f32], input: &[f32], columns: usize) {
    let weights: Vec<_> = weights.iter().map(|x| f16::from_f32(*x).to_f32()).collect();
    let input: Vec<_> = input
        .iter()
        .map(|x| f64::from(f16::from_f32(*x).to_f32()))
        .collect();
    assert_close(actual, &matrix_oracle(&weights, &input, columns));
}

fn backend_embedding_case(
    backend: &mut CudaBackend,
    weights: &CudaBuffer,
    shape: QuantMatrix,
    decoded: &[f32],
) -> TestResult {
    let rows = [36_u32, 0, 17];
    let row_bytes: Vec<_> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
    let device_rows = backend.upload(BufferLayout::u32(rows.len())?, &row_bytes)?;
    let mut output = backend.allocate(BufferLayout::f32(rows.len() * shape.columns())?)?;
    backend.embed_gather_batch(weights, &device_rows, &mut output, shape, rows.len())?;
    let expected: Vec<_> = rows
        .iter()
        .flat_map(|row| {
            decoded[*row as usize * shape.columns()..][..shape.columns()]
                .iter()
                .copied()
        })
        .collect();
    assert_bits(&read_backend(backend, &output, expected.len())?, &expected);
    backend_single_embedding(backend, weights, shape, &expected[..shape.columns()])
}

fn backend_single_embedding(
    backend: &mut CudaBackend,
    weights: &CudaBuffer,
    shape: QuantMatrix,
    expected: &[f32],
) -> TestResult {
    let device_row = backend.upload(BufferLayout::u32(1)?, &36_u32.to_le_bytes())?;
    let mut output = backend.allocate(BufferLayout::f32(shape.columns())?)?;
    backend.embed_gather(weights, &device_row, &mut output, shape)?;
    assert_bits(&read_backend(backend, &output, shape.columns())?, expected);
    Ok(())
}

struct Projection {
    shape: QuantMatrix,
    weights: CudaBuffer,
    output: CudaBuffer,
    expected: Vec<f64>,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_mixed_projection_groups_match_scalar_oracles() -> TestResult {
    use leone::QuantFormat::{Q8Zero, Q4K, Q6K};
    for formats in [
        [Q6K, Q4K, Q6K],
        [Q4K, Q6K, Q4K],
        [Q8Zero, Q4K, Q6K],
        [Q4K, Q8Zero, Q6K],
        [Q4K, Q6K, Q8Zero],
        [Q8Zero; 3],
    ] {
        for positions in 1..=8 {
            mixed_projection_case(formats, positions)?;
        }
    }
    Ok(())
}

fn mixed_projection_case(formats: [leone::QuantFormat; 3], positions: usize) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let input = inputs(positions * 256);
    let device_input = upload_f32(&mut backend, &input)?;
    let mut first = projection(&mut backend, formats[0], 37, 256, &input)?;
    let mut second = projection(&mut backend, formats[1], 11, 256, &input)?;
    let mut third = projection(&mut backend, formats[2], 13, 256, &input)?;
    check_triple(
        &mut backend,
        &device_input,
        &mut first,
        &mut second,
        &mut third,
        positions,
    )?;
    check_pair(
        &mut backend,
        &device_input,
        &mut first,
        &mut second,
        positions,
    )?;
    check_qkv(
        &mut backend,
        &device_input,
        &mut first,
        &mut second,
        &mut third,
        positions,
    )
}

fn check_triple(
    backend: &mut CudaBackend,
    input: &CudaBuffer,
    first: &mut Projection,
    second: &mut Projection,
    third: &mut Projection,
    positions: usize,
) -> TestResult {
    backend.gemm_rows_triple(
        &first.weights,
        &second.weights,
        &third.weights,
        input,
        &mut first.output,
        &mut second.output,
        &mut third.output,
        first.shape,
        second.shape,
        third.shape,
        positions,
    )?;
    check_projection(backend, first)?;
    check_projection(backend, second)?;
    check_projection(backend, third)?;
    Ok(())
}

fn check_pair(
    backend: &mut CudaBackend,
    input: &CudaBuffer,
    first: &mut Projection,
    second: &mut Projection,
    positions: usize,
) -> TestResult {
    backend.gemm_rows_pair(
        &first.weights,
        &second.weights,
        input,
        &mut first.output,
        &mut second.output,
        first.shape,
        second.shape,
        positions,
    )?;
    check_projection(backend, first)?;
    check_projection(backend, second)?;
    Ok(())
}

fn check_qkv(
    backend: &mut CudaBackend,
    input: &CudaBuffer,
    first: &mut Projection,
    second: &mut Projection,
    third: &mut Projection,
    positions: usize,
) -> TestResult {
    if positions == 1 {
        backend.qkv_gemv(
            &first.weights,
            first.shape,
            &second.weights,
            second.shape,
            &third.weights,
            third.shape,
            input,
            &mut first.output,
            &mut second.output,
            &mut third.output,
        )?;
        check_projection(backend, first)?;
        check_projection(backend, second)?;
        check_projection(backend, third)?;
    }
    Ok(())
}

fn projection(
    backend: &mut CudaBackend,
    format: leone::QuantFormat,
    rows: usize,
    columns: usize,
    input: &[f32],
) -> TestResult<Projection> {
    let shape = QuantMatrix::new(rows, columns, format)?;
    let bytes = quantized_bytes(format, rows, columns);
    let elements = rows * columns;
    let decoded = decode(format, &bytes, elements)?;
    let expected = matrix_oracle(&decoded, &q8_input_oracle(input), columns);
    Ok(Projection {
        shape,
        weights: backend.upload(shape.layout()?, &bytes)?,
        output: backend.allocate(BufferLayout::f32(expected.len())?)?,
        expected,
    })
}

fn decode(
    format: leone::QuantFormat,
    bytes: &[u8],
    elements: usize,
) -> ref_dequant::Result<Vec<f32>> {
    match format {
        leone::QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(bytes, elements),
        leone::QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(bytes, elements),
        leone::QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(bytes, elements),
    }
}

fn check_projection(backend: &mut CudaBackend, projection: &Projection) -> TestResult {
    assert_close(
        &read_backend(backend, &projection.output, projection.expected.len())?,
        &projection.expected,
    );
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_verifier_rejects_short_scratch_before_launch() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = QuantizedMatrixShape::new(3, 32, QuantFormat::Q8Zero)?;
    let weights = context.copy_to_device(&vec![0_u8; shape.bytes()])?;
    let input = context.copy_to_device(&[1.0_f32; 64])?;
    let mut output = context.alloc(6)?;
    let mut scratch = GemvScratch::new(&context, shape)?;
    assert!(matches!(
        gemm_rows(
            &stream,
            &weights,
            &input,
            None,
            &mut output,
            &mut scratch,
            shape,
            2
        ),
        Err(leone_cuda::Error::SizeMismatch {
            name: "verifier q8_1 scratch bytes",
            expected: 72,
            actual: 36,
        })
    ));
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_prepared_rms_norm_projection_matches_scalar_oracle() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let (input, values) = normalized_input(&mut backend, 32)?;
    let mut projection = projection(&mut backend, leone::QuantFormat::Q8Zero, 37, 32, &values)?;
    backend.gemv(
        &projection.weights,
        &input,
        &mut projection.output,
        projection.shape,
    )?;
    check_projection(&mut backend, &projection)
}

fn normalized_input(
    backend: &mut CudaBackend,
    columns: usize,
) -> TestResult<(CudaBuffer, Vec<f32>)> {
    let input = upload_f32(backend, &vec![127.0; columns])?;
    let weights = upload_f32(backend, &vec![1.0; columns])?;
    let mut output = backend.allocate(BufferLayout::f32(columns)?)?;
    backend.rms_norm(
        &input,
        &weights,
        &mut output,
        leone::VectorShape::new(1, columns)?,
        1e-5,
    )?;
    let values = read_backend(backend, &output, columns)?;
    Ok((output, values))
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q8_0_prepared_verifier_residual_matches_scalar_oracle() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let positions = 3;
    let (input, values) = swiglu_input(&mut backend, 96, positions)?;
    let mut projection = projection(&mut backend, leone::QuantFormat::Q8Zero, 37, 96, &values)?;
    let residual: Vec<_> = (0..projection.expected.len())
        .map(|i| i as f32 / 13.0)
        .collect();
    let residual_buffer = upload_f32(&mut backend, &residual)?;
    backend.gemm_rows_residual_prepared(
        &projection.weights,
        &input,
        &residual_buffer,
        &mut projection.output,
        projection.shape,
        positions,
    )?;
    let expected: Vec<_> = projection
        .expected
        .iter()
        .zip(&residual)
        .map(|(x, r)| *x + f64::from(*r))
        .collect();
    assert_close(
        &read_backend(&mut backend, &projection.output, expected.len())?,
        &expected,
    );
    Ok(())
}

fn swiglu_input(
    backend: &mut CudaBackend,
    columns: usize,
    positions: usize,
) -> TestResult<(CudaBuffer, Vec<f32>)> {
    let elements = columns * positions;
    let gate = upload_f32(backend, &inputs(elements))?;
    let up = upload_f32(backend, &vec![0.5; elements])?;
    let mut output = backend.allocate(BufferLayout::f32(elements)?)?;
    backend.gemm_rows_swiglu(&gate, &up, &mut output, columns, positions)?;
    let values = read_backend(backend, &output, elements)?;
    Ok((output, values))
}

fn quantized_bytes(format: leone::QuantFormat, rows: usize, columns: usize) -> Vec<u8> {
    let blocks = rows * columns / format.block_elements();
    let mut bytes: Vec<_> = (0..blocks * format.block_bytes())
        .map(|i| (i.wrapping_mul(73).wrapping_add(i / 11)) as u8)
        .collect();
    for (index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
        let scale = [0.015625_f32, -0.03125, 0.0078125][index % 3];
        let offset = if format == leone::QuantFormat::Q6K {
            208
        } else {
            0
        };
        block[offset..offset + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
        if format == leone::QuantFormat::Q4K {
            block[2..4].copy_from_slice(&f16::from_f32(0.0078125).to_le_bytes());
        }
    }
    bytes
}

fn inputs(elements: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| {
            if (index / 32).is_multiple_of(7) {
                0.0
            } else {
                ((index * 31 % 255) as f32 - 127.0) / 137.0
            }
        })
        .collect()
}

fn q8_input_oracle(input: &[f32]) -> Vec<f64> {
    let mut output = Vec::with_capacity(input.len());
    for block in input.chunks_exact(32) {
        let maximum = block.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        let scale = maximum / 127.0;
        let rounded_scale = f64::from(f16::from_f32(scale).to_f32());
        output.extend(block.iter().map(|x| {
            let code = if maximum == 0.0 {
                0.0
            } else {
                (*x / scale).round_ties_even()
            };
            f64::from(code) * rounded_scale
        }));
    }
    output
}

fn matrix_oracle(weights: &[f32], input: &[f64], columns: usize) -> Vec<f64> {
    let mut output = Vec::new();
    for input in input.chunks_exact(columns) {
        output.extend(weights.chunks_exact(columns).map(|row| {
            row.iter()
                .zip(input)
                .map(|(w, x)| f64::from(*w) * *x)
                .sum::<f64>()
        }));
    }
    output
}

fn read_device(stream: &Stream, buffer: &DeviceBuffer<f32>) -> TestResult<Vec<f32>> {
    stream.synchronize()?;
    let mut values = vec![0.0; buffer.len()];
    buffer.copy_to(&mut values)?;
    Ok(values)
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
    }
}

fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*actual) - expected).abs();
        assert!(
            error <= 5e-5 + expected.abs() * 2e-6,
            "element {index}: actual={actual}, expected={expected}, error={error}"
        );
    }
}
