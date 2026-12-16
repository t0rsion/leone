use super::*;

const SOURCES: [&str; 3] = [
    include_str!("../../../../../research/oracle/fixtures/dflash_full_bf16.json"),
    include_str!("../../../../../research/oracle/fixtures/dflash_mixed_bf16.json"),
    include_str!("../../../../../research/oracle/fixtures/dflash2_bf16.json"),
];

fn hex(value: &Value) -> Vec<u8> {
    let text = value.as_str().unwrap();
    assert!(text.len().is_multiple_of(2));
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

pub(crate) fn bf16_projection_matches_pinned_source_traces_without_allocating<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = plan(backend, 128, 32)?;
    for source in SOURCES {
        let fixture: Value = serde_json::from_str(source)?;
        assert_eq!(
            fixture["tolerance"]["absolute"].as_f64().unwrap() as f32,
            ABSOLUTE
        );
        for call in fixture["calls"].as_array().unwrap() {
            for trace in call["projections"].as_array().unwrap() {
                project_trace(backend, &plan, &fixture, trace)?;
            }
        }
    }
    Ok(())
}

fn project_trace<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    fixture: &Value,
    trace: &Value,
) -> TestResult {
    let name = trace["weight"].as_str().unwrap();
    let weight = fixture["weights"].get(name).unwrap_or(&fixture[name]);
    let matrix = DenseMatrix::bf16(count(&weight["shape"][0]), count(&weight["shape"][1]))?;
    let bytes = hex(&weight["bf16_le_hex"]);
    let weights = backend.upload(matrix.layout(), &bytes)?;
    let values = floats(&trace["input"]);
    let shape = DenseProjection::new(matrix, values.len() / matrix.columns())?;
    let input = upload(backend, &values)?;
    let mut output = backend.allocate(shape.output_layout())?;
    run_projection(backend, plan, &weights, &input, &mut output, shape)?;
    close(&read(backend, &output)?, &floats(&trace["output"]));
    assert_eq!(backend.download_buffer(&weights)?.bytes(), bytes);
    Ok(())
}

fn run_projection<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    weights: &B::Buffer,
    input: &B::Buffer,
    output: &mut B::Buffer,
    shape: DenseProjection,
) -> TestResult {
    let before = allocation_limit(backend)?;
    backend.dense_project(plan, weights, input, output, shape)?;
    backend.synchronize()?;
    assert_eq!(backend.memory_accounting(), before);
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    Ok(())
}

pub(crate) fn bf16_all_finite_codes_and_raw_payloads_are_preserved<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = plan(backend, 128, 1)?;
    let bytes: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let raw = backend.upload(BufferLayout::bf16(65536)?, &bytes)?;
    assert_eq!(backend.download_buffer(&raw)?.bytes(), bytes);
    let snapshot = backend.download_buffer(&raw)?;
    let restored = backend.restore_buffer(&snapshot)?;
    assert_eq!(backend.download_buffer(&restored)?.bytes(), bytes);
    let codes: Vec<_> = (0..=u16::MAX)
        .filter(|code| code & 0x7f80 != 0x7f80)
        .collect();
    project_all_codes(backend, &plan, &codes)
}

fn project_all_codes<B: Backend>(backend: &mut B, plan: &Plan<B>, codes: &[u16]) -> TestResult {
    let matrix = DenseMatrix::bf16(codes.len(), 3)?;
    let weights: Vec<_> = codes
        .iter()
        .enumerate()
        .flat_map(|(row, code)| {
            let mut words = [0_u16; 3];
            words[row % 3] = *code;
            words.into_iter().flat_map(u16::to_le_bytes)
        })
        .collect();
    let weights = backend.upload(matrix.layout(), &weights)?;
    let values = [0.25_f32, -0.125, 0.5];
    let input = upload(backend, &values)?;
    let shape = DenseProjection::new(matrix, 1)?;
    let mut output = backend.allocate(shape.output_layout())?;
    backend.dense_project(plan, &weights, &input, &mut output, shape)?;
    let actual = read(backend, &output)?;
    for (row, code) in codes.iter().enumerate() {
        let expected =
            (f64::from(f32::from_bits(u32::from(*code) << 16)) * f64::from(values[row % 3])) as f32;
        assert_eq!(actual[row], expected, "BF16 code {code:#06x}");
    }
    Ok(())
}

pub(crate) fn bf16_rectangular_projection_matches_fp64_and_keeps_fp32_inputs<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = plan(backend, 128, 17)?;
    for (rows, columns, batch) in [(1, 1, 1), (13, 7, 3), (19, 129, 17), (64, 4096, 8)] {
        projection_case(backend, &plan, rows, columns, batch)?;
    }
    exact_input_precision(backend, &plan)?;
    Ok(())
}

fn exact_input_precision<B: Backend>(backend: &mut B, plan: &Plan<B>) -> TestResult {
    let matrix = DenseMatrix::bf16(1, 1)?;
    let weights = backend.upload(matrix.layout(), &0x3f80_u16.to_le_bytes())?;
    let values = [1.00375];
    let input = upload(backend, &values)?;
    let mut output = backend.allocate(BufferLayout::f32(1)?)?;
    backend.dense_project(
        plan,
        &weights,
        &input,
        &mut output,
        DenseProjection::new(matrix, 1)?,
    )?;
    assert_eq!(read(backend, &output)?, values);
    Ok(())
}

fn projection_case<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    rows: usize,
    columns: usize,
    batch: usize,
) -> TestResult {
    let matrix = DenseMatrix::bf16(rows, columns)?;
    let (weights, words) = sample_weights(backend, matrix)?;
    let values: Vec<_> = samples(batch * columns, 7)
        .into_iter()
        .map(|value| value + 1.00375)
        .collect();
    let input = upload(backend, &values)?;
    let shape = DenseProjection::new(matrix, batch)?;
    let mut output = backend.allocate(shape.output_layout())?;
    run_projection(backend, plan, &weights, &input, &mut output, shape)?;
    close(
        &read(backend, &output)?,
        &projection_oracle(&words, &values, columns),
    );
    Ok(())
}

fn sample_weights<B: Backend>(
    backend: &mut B,
    matrix: DenseMatrix,
) -> TestResult<(B::Buffer, Vec<u16>)> {
    let words: Vec<_> = samples(matrix.layout().elements(), 5)
        .iter()
        .map(|value| half::bf16::from_f32(*value).to_bits())
        .collect();
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let weights = backend.upload(matrix.layout(), &bytes)?;
    Ok((weights, words))
}

pub(crate) fn projection_oracle(weights: &[u16], input: &[f32], columns: usize) -> Vec<f32> {
    input
        .chunks_exact(columns)
        .flat_map(|input| {
            weights.chunks_exact(columns).map(move |row| {
                row.iter()
                    .zip(input)
                    .map(|(&weight, &value)| {
                        f64::from(f32::from_bits(u32::from(weight) << 16)) * f64::from(value)
                    })
                    .sum::<f64>() as f32
            })
        })
        .collect()
}
