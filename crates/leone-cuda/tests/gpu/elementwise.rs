use super::*;

struct SwigluAddBuffers {
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    swiglu_output: DeviceBuffer<f32>,
    add_output: DeviceBuffer<f32>,
}

struct GemvEpilogueBuffers {
    weights: DeviceBuffer<u8>,
    input: DeviceBuffer<f32>,
    residual: DeviceBuffer<f32>,
    projection: DeviceBuffer<f32>,
    composed: DeviceBuffer<f32>,
    fused: DeviceBuffer<f32>,
    composed_scratch: GemvScratch,
    fused_scratch: GemvScratch,
}

struct SwigluQ8Buffers {
    weights: DeviceBuffer<u8>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    standalone: DeviceBuffer<f32>,
    fused: DeviceBuffer<f32>,
    standalone_projection: DeviceBuffer<f32>,
    fused_projection: DeviceBuffer<f32>,
    standalone_scratch: GemvScratch,
    fused_scratch: GemvScratch,
}

struct SwigluQ8Outputs {
    standalone: DeviceBuffer<f32>,
    fused: DeviceBuffer<f32>,
    standalone_projection: DeviceBuffer<f32>,
    fused_projection: DeviceBuffer<f32>,
    standalone_scratch: GemvScratch,
    fused_scratch: GemvScratch,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn swiglu_and_residual_add_match_oracles() -> TestResult {
    // CUDA and the f64 SwiGLU oracle differ only in the transcendental and
    // final rounding. The bound is 2e-6 absolute plus 3e-6 relative.
    let gate = random_f32(12_289, 0x7377_6967_6c75_6761, -8.0..8.0);
    let up = random_f32(12_289, 0x7377_6967_6c75_7570, -2.0..2.0);
    let (actual, added) = run_swiglu_add_device(&gate, &up)?;
    let expected = swiglu_expected(&gate, &up);
    let errors = assert_close("SwiGLU", &actual, &expected, 2e-6, 3e-6);
    for (index, ((left, right), result)) in gate.iter().zip(&up).zip(&added).enumerate() {
        assert_eq!(
            result.to_bits(),
            (left + right).to_bits(),
            "add index {index}"
        );
    }
    eprintln!("SwiGLU {errors}; residual add max error 0");
    Ok(())
}

fn run_swiglu_add_device(gate: &[f32], up: &[f32]) -> TestResult<(Vec<f32>, Vec<f32>)> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let SwigluAddBuffers {
        gate: d_gate,
        up: d_up,
        swiglu_output: mut d_swiglu,
        add_output: mut d_add,
    } = swiglu_add_buffers(&context, gate, up)?;
    swiglu_add_launch(&stream, &d_gate, &d_up, &mut d_swiglu, &mut d_add)?;
    stream.synchronize()?;
    let mut actual = vec![0.0; gate.len()];
    let mut added = vec![0.0; gate.len()];
    d_swiglu.copy_to(&mut actual)?;
    d_add.copy_to(&mut added)?;
    Ok((actual, added))
}

fn swiglu_add_buffers(context: &Context, gate: &[f32], up: &[f32]) -> TestResult<SwigluAddBuffers> {
    Ok(SwigluAddBuffers {
        gate: context.copy_to_device(gate)?,
        up: context.copy_to_device(up)?,
        swiglu_output: context.alloc(gate.len())?,
        add_output: context.alloc(gate.len())?,
    })
}

fn swiglu_add_launch(
    stream: &Stream,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    swiglu_output: &mut DeviceBuffer<f32>,
    add_output: &mut DeviceBuffer<f32>,
) -> TestResult {
    swiglu(stream, gate, up, swiglu_output)?;
    residual_add(stream, gate, up, add_output)?;
    Ok(())
}

fn swiglu_expected(gate: &[f32], up: &[f32]) -> Vec<f64> {
    gate.iter()
        .zip(up)
        .map(|(gate, up)| {
            let value = f64::from(*gate);
            (value / (1.0 + (-value).exp()) * f64::from(*up)) as f32 as f64
        })
        .collect()
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn gemv_epilogues_match_composed_kernels_bitwise() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    for (format, seed) in [
        (QuantFormat::Q4K, 0x6570_696c_6f67_7134),
        (QuantFormat::Q6K, 0x6570_696c_6f67_7136),
    ] {
        gemv_epilogue_case(&context, &stream, format, seed)?;
    }
    eprintln!("Q4_K and Q6_K residual epilogues match composed kernels bitwise");
    Ok(())
}

fn gemv_epilogue_case(
    context: &Context,
    stream: &Stream,
    format: QuantFormat,
    seed: u64,
) -> TestResult {
    let shape = QuantizedMatrixShape::new(67, 1_024, format)?;
    let weights = quantized_bytes(shape, seed);
    let input = random_f32(shape.columns(), seed ^ 0x1111, -0.25..0.25);
    let residual = random_f32(shape.rows(), seed ^ 0x2222, -0.5..0.5);
    let GemvEpilogueBuffers {
        weights: d_weights,
        input: d_input,
        residual: d_residual,
        projection: mut d_projection,
        composed: mut d_composed,
        fused: mut d_fused,
        mut composed_scratch,
        mut fused_scratch,
    } = gemv_epilogue_buffers(context, &weights, &input, &residual, shape)?;
    run_gemv_epilogue_launch(
        stream,
        format,
        &d_weights,
        &d_input,
        &d_residual,
        &mut d_projection,
        &mut d_composed,
        &mut d_fused,
        &mut composed_scratch,
        &mut fused_scratch,
        shape,
    )?;
    compare_gemv_epilogue(stream, &d_composed, &d_fused, shape, format)
}

#[allow(clippy::too_many_arguments)]
fn gemv_epilogue_buffers(
    context: &Context,
    weights: &[u8],
    input: &[f32],
    residual: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult<GemvEpilogueBuffers> {
    let device_weights = device_weight_bytes(weights, shape)?;
    Ok(GemvEpilogueBuffers {
        weights: context.copy_to_device(&device_weights)?,
        input: context.copy_to_device(input)?,
        residual: context.copy_to_device(residual)?,
        projection: context.alloc(shape.rows())?,
        composed: context.alloc(shape.rows())?,
        fused: context.alloc(shape.rows())?,
        composed_scratch: GemvScratch::new(context, shape)?,
        fused_scratch: GemvScratch::new(context, shape)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_gemv_epilogue_launch(
    stream: &Stream,
    format: QuantFormat,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: &DeviceBuffer<f32>,
    projection: &mut DeviceBuffer<f32>,
    composed: &mut DeviceBuffer<f32>,
    fused: &mut DeviceBuffer<f32>,
    composed_scratch: &mut GemvScratch,
    fused_scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> TestResult {
    let launch = match format {
        QuantFormat::Q4K => gemv_q4_k_residual,
        QuantFormat::Q6K => gemv_q6_k_residual,
        QuantFormat::Q8Zero => gemv_q8_0_residual,
    };
    launch(
        stream,
        weights,
        input,
        None,
        projection,
        composed_scratch,
        shape,
        false,
    )?;
    launch(
        stream,
        weights,
        input,
        Some(residual),
        fused,
        fused_scratch,
        shape,
        false,
    )?;
    residual_add(stream, projection, residual, composed)?;
    Ok(())
}

fn compare_gemv_epilogue(
    stream: &Stream,
    composed: &DeviceBuffer<f32>,
    fused: &DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    format: QuantFormat,
) -> TestResult {
    stream.synchronize()?;
    let mut composed_values = vec![0.0; shape.rows()];
    let mut fused_values = vec![0.0; shape.rows()];
    composed.copy_to(&mut composed_values)?;
    fused.copy_to(&mut fused_values)?;
    for (index, (actual, expected)) in fused_values.iter().zip(&composed_values).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{format:?} row {index}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn swiglu_q8_epilogue_matches_standalone_path_bitwise() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let shape = QuantizedMatrixShape::new(67, 1_024, QuantFormat::Q4K)?;
    let weights = quantized_bytes(shape, 0x7377_7138_5f77_6768);
    let gate = random_f32(shape.columns(), 0x7377_7138_5f67_6174, -8.0..8.0);
    let up = random_f32(shape.columns(), 0x7377_7138_5f75_705f, -2.0..2.0);
    swiglu_q8_case(&context, &stream, &weights, &gate, &up, shape)?;
    eprintln!("SwiGLU q8_1 epilogue and downstream GEMV match bitwise");
    Ok(())
}

fn swiglu_q8_case(
    context: &Context,
    stream: &Stream,
    weights: &[u8],
    gate: &[f32],
    up: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult {
    let SwigluQ8Buffers {
        weights: d_weights,
        gate: d_gate,
        up: d_up,
        standalone: mut d_standalone,
        fused: mut d_fused,
        standalone_projection: mut d_standalone_projection,
        fused_projection: mut d_fused_projection,
        mut standalone_scratch,
        mut fused_scratch,
    } = swiglu_q8_buffers(context, weights, gate, up, shape)?;
    run_swiglu_q8_launch(
        stream,
        &d_weights,
        &d_gate,
        &d_up,
        &mut d_standalone,
        &mut d_fused,
        &mut d_standalone_projection,
        &mut d_fused_projection,
        &mut standalone_scratch,
        &mut fused_scratch,
        shape,
    )?;
    compare_swiglu_q8(
        stream,
        &d_standalone,
        &d_fused,
        &d_standalone_projection,
        &d_fused_projection,
        shape,
    )
}

#[allow(clippy::too_many_arguments)]
fn swiglu_q8_buffers(
    context: &Context,
    weights: &[u8],
    gate: &[f32],
    up: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult<SwigluQ8Buffers> {
    let (d_weights, d_gate, d_up) = swiglu_q8_inputs(context, weights, gate, up, shape)?;
    let SwigluQ8Outputs {
        standalone: d_standalone,
        fused: d_fused,
        standalone_projection: d_standalone_projection,
        fused_projection: d_fused_projection,
        standalone_scratch,
        fused_scratch,
    } = swiglu_q8_outputs(context, shape)?;
    Ok(SwigluQ8Buffers {
        weights: d_weights,
        gate: d_gate,
        up: d_up,
        standalone: d_standalone,
        fused: d_fused,
        standalone_projection: d_standalone_projection,
        fused_projection: d_fused_projection,
        standalone_scratch,
        fused_scratch,
    })
}

fn swiglu_q8_inputs(
    context: &Context,
    weights: &[u8],
    gate: &[f32],
    up: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult<(DeviceBuffer<u8>, DeviceBuffer<f32>, DeviceBuffer<f32>)> {
    let device_weights = device_weight_bytes(weights, shape)?;
    Ok((
        context.copy_to_device(&device_weights)?,
        context.copy_to_device(gate)?,
        context.copy_to_device(up)?,
    ))
}

fn swiglu_q8_outputs(
    context: &Context,
    shape: QuantizedMatrixShape,
) -> TestResult<SwigluQ8Outputs> {
    Ok(SwigluQ8Outputs {
        standalone: context.alloc(shape.columns())?,
        fused: context.alloc(shape.columns())?,
        standalone_projection: context.alloc(shape.rows())?,
        fused_projection: context.alloc(shape.rows())?,
        standalone_scratch: GemvScratch::new(context, shape)?,
        fused_scratch: GemvScratch::new(context, shape)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_swiglu_q8_launch(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    standalone: &mut DeviceBuffer<f32>,
    fused: &mut DeviceBuffer<f32>,
    standalone_projection: &mut DeviceBuffer<f32>,
    fused_projection: &mut DeviceBuffer<f32>,
    standalone_scratch: &mut GemvScratch,
    fused_scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> TestResult {
    swiglu(stream, gate, up, standalone)?;
    swiglu_q8(stream, gate, up, fused, fused_scratch)?;
    gemv_q4_k(
        stream,
        weights,
        standalone,
        standalone_projection,
        standalone_scratch,
        shape,
    )?;
    gemv_q4_k_residual(
        stream,
        weights,
        fused,
        None,
        fused_projection,
        fused_scratch,
        shape,
        true,
    )?;
    Ok(())
}

fn compare_swiglu_q8(
    stream: &Stream,
    standalone: &DeviceBuffer<f32>,
    fused: &DeviceBuffer<f32>,
    standalone_projection: &DeviceBuffer<f32>,
    fused_projection: &DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
) -> TestResult {
    stream.synchronize()?;
    let mut standalone_values = vec![0.0; shape.columns()];
    let mut fused_values = vec![0.0; shape.columns()];
    standalone.copy_to(&mut standalone_values)?;
    fused.copy_to(&mut fused_values)?;
    let mut standalone_rows = vec![0.0; shape.rows()];
    let mut fused_rows = vec![0.0; shape.rows()];
    standalone_projection.copy_to(&mut standalone_rows)?;
    fused_projection.copy_to(&mut fused_rows)?;
    compare_swiglu_vectors(
        &standalone_values,
        &fused_values,
        &standalone_rows,
        &fused_rows,
    )
}

fn compare_swiglu_vectors(
    standalone: &[f32],
    fused: &[f32],
    standalone_projection: &[f32],
    fused_projection: &[f32],
) -> TestResult {
    for (index, (actual, expected)) in fused.iter().zip(standalone).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "SwiGLU value {index}");
    }
    for (index, (actual, expected)) in fused_projection
        .iter()
        .zip(standalone_projection)
        .enumerate()
    {
        assert_eq!(actual.to_bits(), expected.to_bits(), "GEMV row {index}");
    }
    Ok(())
}
