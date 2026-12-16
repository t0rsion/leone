use super::*;

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn quantized_embedding_gathers_match_scalar_dequant() -> TestResult {
    // Gather performs the same f32 dequantization as the scalar decoder. The
    // 2e-6 bound permits one FMA contraction in Q4_K.
    for (format, seed) in [
        (QuantFormat::Q4K, 0x656d_6265_645f_7134),
        (QuantFormat::Q6K, 0x656d_6265_645f_7136),
    ] {
        embedding_gather_case(format, seed)?;
    }
    Ok(())
}

fn embedding_gather_case(format: QuantFormat, seed: u64) -> TestResult {
    let shape = QuantizedMatrixShape::new(11, 4_096, format)?;
    let table = quantized_bytes(shape, seed);
    let row = 7;
    let actual = run_embedding_gather_device(&table, shape, row, format)?;
    let expected = embedding_gather_expected(&table, shape, format, row)?;
    let errors = assert_close("embedding gather", &actual, &expected, 2e-6, 2e-6);
    eprintln!("{format:?} embedding gather {errors}");
    Ok(())
}

fn run_embedding_gather_device(
    table: &[u8],
    shape: QuantizedMatrixShape,
    row: usize,
    format: QuantFormat,
) -> TestResult<Vec<f32>> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let (d_table, mut d_output) = embedding_gather_buffers(&context, table, shape)?;
    let gather = match format {
        QuantFormat::Q4K => embedding_gather_q4_k,
        QuantFormat::Q6K => embedding_gather_q6_k,
        QuantFormat::Q8Zero => embedding_gather_q8_0,
    };
    gather(&stream, &d_table, &mut d_output, shape, row)?;
    stream.synchronize()?;
    copy_f32_buffer(&d_output, shape.columns())
}

fn embedding_gather_buffers(
    context: &Context,
    table: &[u8],
    shape: QuantizedMatrixShape,
) -> TestResult<(DeviceBuffer<u8>, DeviceBuffer<f32>)> {
    let device_table = device_weight_bytes(table, shape)?;
    Ok((
        context.copy_to_device(&device_table)?,
        context.alloc(shape.columns())?,
    ))
}

fn embedding_gather_expected(
    table: &[u8],
    shape: QuantizedMatrixShape,
    format: QuantFormat,
    row: usize,
) -> TestResult<Vec<f64>> {
    let row_start = row * shape.row_bytes();
    Ok(dequant_row(
        format,
        &table[row_start..row_start + shape.row_bytes()],
        shape.columns(),
    )?
    .into_iter()
    .map(f64::from)
    .collect())
}
