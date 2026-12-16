use super::*;
use crate::cuda::VerifierProjection;

pub(super) struct GemvLaunch<'a> {
    pub(super) stream: &'a Stream,
    pub(super) weights: &'a CudaBuffer,
    pub(super) input: &'a CudaBuffer,
    pub(super) output: &'a mut CudaBuffer,
    pub(super) scratch: &'a mut GemvScratch,
    pub(super) shape: crate::QuantizedMatrixShape,
    pub(super) input_prepared: bool,
}

pub(super) struct GemvResidualLaunch<'a> {
    pub(super) stream: &'a Stream,
    pub(super) weights: &'a CudaBuffer,
    pub(super) input: &'a CudaBuffer,
    pub(super) residual: &'a CudaBuffer,
    pub(super) output: &'a mut CudaBuffer,
    pub(super) scratch: &'a mut GemvScratch,
    pub(super) shape: crate::QuantizedMatrixShape,
    pub(super) input_prepared: bool,
}

pub(super) fn ensure_gemv_scratch<'a>(
    context: &Context,
    scratches: &'a mut BTreeMap<usize, GemvScratch>,
    columns: usize,
    shape: crate::QuantizedMatrixShape,
    operation: &'static str,
) -> Result<&'a mut GemvScratch, BackendError> {
    if let Entry::Vacant(entry) = scratches.entry(columns) {
        let scratch = GemvScratch::new(context, shape)
            .map_err(|error| cuda_error("allocate GEMV scratch", error))?;
        entry.insert(scratch);
    }
    scratches
        .get_mut(&columns)
        .ok_or_else(|| BackendError::operation(operation, "missing entry"))
}

pub(super) fn projection_launches<const N: usize>(shapes: [QuantMatrix; N]) -> usize {
    if shapes
        .iter()
        .any(|shape| shape.format() == QuantFormat::Q8Zero)
    {
        N
    } else {
        1
    }
}

pub(super) fn launch_gemv(
    operation: GemvLaunch<'_>,
    format: QuantFormat,
) -> Result<(), BackendError> {
    let GemvLaunch {
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        input_prepared,
    } = operation;
    let launch = match format {
        QuantFormat::Q4K => gemv_q4_k_residual,
        QuantFormat::Q6K => gemv_q6_k_residual,
        QuantFormat::Q8Zero => gemv_q8_0_residual,
    };
    map_cuda_result(
        launch(
            stream,
            weights.bytes()?,
            input.f32()?,
            None,
            output.f32_mut()?,
            scratch,
            shape,
            input_prepared,
        ),
        "launch GEMV",
    )
}

pub(super) fn launch_gemv_residual(
    operation: GemvResidualLaunch<'_>,
    format: QuantFormat,
) -> Result<(), BackendError> {
    let GemvResidualLaunch {
        stream,
        weights,
        input,
        residual,
        output,
        scratch,
        shape,
        input_prepared,
    } = operation;
    let launch = match format {
        QuantFormat::Q4K => gemv_q4_k_residual,
        QuantFormat::Q6K => gemv_q6_k_residual,
        QuantFormat::Q8Zero => gemv_q8_0_residual,
    };
    map_cuda_result(
        launch(
            stream,
            weights.bytes()?,
            input.f32()?,
            Some(residual.f32()?),
            output.f32_mut()?,
            scratch,
            shape,
            input_prepared,
        ),
        "launch residual GEMV",
    )
}

fn validate_gemv_pair_layouts(
    first_weights: &CudaBuffer,
    first_shape: QuantMatrix,
    second_weights: &CudaBuffer,
    second_shape: QuantMatrix,
) -> Result<(), BackendError> {
    check_layout(
        "first paired GEMV weights",
        first_shape.layout()?,
        first_weights.layout,
    )?;
    check_layout(
        "second paired GEMV weights",
        second_shape.layout()?,
        second_weights.layout,
    )
}

fn pair_cuda_shapes(
    first_shape: QuantMatrix,
    second_shape: QuantMatrix,
) -> Result<(crate::QuantizedMatrixShape, crate::QuantizedMatrixShape), BackendError> {
    Ok((quant_shape(first_shape)?, quant_shape(second_shape)?))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemv_pair_q4(
    backend: &mut CudaBackend,
    first_weights: &CudaBuffer,
    first_shape: QuantMatrix,
    second_weights: &CudaBuffer,
    second_shape: QuantMatrix,
    input: &CudaBuffer,
    first_output: &mut CudaBuffer,
    second_output: &mut CudaBuffer,
) -> Result<(), BackendError> {
    backend.profile_gemv(first_shape)?;
    backend.profile_gemv(second_shape)?;
    let input_prepared = backend.take_prepared_input(first_shape.columns(), input)?;
    backend.profile_launches(if input_prepared { 1 } else { 2 });
    validate_gemv_pair_layouts(first_weights, first_shape, second_weights, second_shape)?;
    let (first_cuda_shape, second_cuda_shape) = pair_cuda_shapes(first_shape, second_shape)?;
    let scratch = ensure_gemv_scratch(
        &backend.context,
        &mut backend.gemv_scratch,
        first_shape.columns(),
        first_cuda_shape,
        "find paired GEMV scratch",
    )?;
    launch_gemv_pair_q4(
        &backend.stream,
        first_weights,
        first_cuda_shape,
        second_weights,
        second_cuda_shape,
        input,
        first_output,
        second_output,
        scratch,
        input_prepared,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_gemv_pair_q4(
    stream: &Stream,
    first_weights: &CudaBuffer,
    first_shape: crate::QuantizedMatrixShape,
    second_weights: &CudaBuffer,
    second_shape: crate::QuantizedMatrixShape,
    input: &CudaBuffer,
    first_output: &mut CudaBuffer,
    second_output: &mut CudaBuffer,
    scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<(), BackendError> {
    gemv_pair_q4_k(
        stream,
        first_weights.bytes()?,
        first_shape,
        second_weights.bytes()?,
        second_shape,
        input.f32()?,
        first_output.f32_mut()?,
        second_output.f32_mut()?,
        scratch,
        input_prepared,
    )
    .map_err(|error| cuda_error("launch paired GEMV", error))
}

pub(super) fn can_fuse_gemv_pair_swiglu(gate: QuantMatrix, up: QuantMatrix) -> bool {
    gate.format() == QuantFormat::Q4K
        && up.format() == QuantFormat::Q4K
        && gate.rows() == up.rows()
        && gate.columns() == up.columns()
        && gate.rows().is_multiple_of(32)
        && gate.columns() != gate.rows()
}

pub(super) fn profile_gemv_shapes<const N: usize>(
    backend: &mut CudaBackend,
    shapes: [QuantMatrix; N],
) -> Result<(), BackendError> {
    for shape in shapes {
        backend.profile_gemv(shape)?;
    }
    Ok(())
}

fn profile_and_validate_gemm_rows<const N: usize>(
    backend: &mut CudaBackend,
    layouts: [(&'static str, &CudaBuffer, QuantMatrix); N],
    input_prepared: bool,
) -> Result<(), BackendError> {
    let shapes = layouts.map(|(_, _, shape)| shape);
    backend.profile_launches(projection_launches(shapes) + usize::from(!input_prepared));
    profile_gemv_shapes(backend, shapes)?;
    for (name, weights, shape) in layouts {
        check_layout(name, shape.layout()?, weights.layout)?;
    }
    Ok(())
}

type RowProjection<'a, Shape = QuantMatrix> = (&'a CudaBuffer, &'a mut CudaBuffer, Shape);

pub(super) fn run_gemm_rows_group(
    backend: &mut CudaBackend,
    (first_weights, first_output, first_shape): RowProjection<'_>,
    (second_weights, second_output, second_shape): RowProjection<'_>,
    third: Option<RowProjection<'_>>,
    input: &CudaBuffer,
    positions: usize,
    input_prepared: bool,
) -> Result<(), BackendError> {
    let first = ("first verifier GEMV weights", first_weights, first_shape);
    let second = ("second verifier GEMV weights", second_weights, second_shape);
    if let Some(&(weights, _, shape)) = third.as_ref() {
        let third = ("third verifier GEMV weights", weights, shape);
        profile_and_validate_gemm_rows(backend, [first, second, third], input_prepared)?;
    } else {
        profile_and_validate_gemm_rows(backend, [first, second], input_prepared)?;
    }
    let scratch = gemm_rows_input_scratch(
        &backend.context,
        &mut backend.gemm_rows_scratch,
        first_shape.columns(),
        positions,
        input_prepared,
    )?;
    let (first_shape, second_shape) = pair_cuda_shapes(first_shape, second_shape)?;
    let third = match third {
        Some((weights, output, shape)) => Some((weights, output, quant_shape(shape)?)),
        None => None,
    };
    launch_verifier_group(
        &backend.stream,
        [
            (first_weights, first_output, first_shape),
            (second_weights, second_output, second_shape),
        ],
        third,
        input,
        scratch,
        positions,
        input_prepared,
    )
}

fn launch_verifier_group(
    stream: &Stream,
    pair: [RowProjection<'_, crate::QuantizedMatrixShape>; 2],
    third: Option<RowProjection<'_, crate::QuantizedMatrixShape>>,
    input: &CudaBuffer,
    scratch: &mut GemvScratch,
    positions: usize,
    input_prepared: bool,
) -> Result<(), BackendError> {
    let [(first_weights, first_output, first_shape), (second_weights, second_output, second_shape)] =
        pair;
    let first_weights = first_weights.bytes()?;
    let second_weights = second_weights.bytes()?;
    let (third, operation) = if let Some((weights, output, shape)) = third {
        (
            Some((weights.bytes()?, output, shape)),
            "launch verifier GEMV triple",
        )
    } else {
        (None, "launch verifier GEMV pair")
    };
    let input = input.f32()?;
    let first = verifier_projection((first_weights, first_output, first_shape))?;
    let second = verifier_projection((second_weights, second_output, second_shape))?;
    let third = third.map(verifier_projection).transpose()?;
    map_cuda_result(
        crate::cuda::gemm_rows_group(
            stream,
            [first, second],
            third,
            input,
            scratch,
            positions,
            input_prepared,
        ),
        operation,
    )
}

fn verifier_projection<'a>(
    (weights, output, shape): (
        &'a DeviceBuffer<u8>,
        &'a mut CudaBuffer,
        crate::QuantizedMatrixShape,
    ),
) -> Result<VerifierProjection<'a>, BackendError> {
    Ok(VerifierProjection {
        weights,
        output: output.f32_mut()?,
        shape,
    })
}

pub(super) fn ensure_gemm_rows_scratch<'a>(
    context: &Context,
    scratches: &'a mut BTreeMap<(usize, usize), GemvScratch>,
    columns: usize,
    positions: usize,
) -> Result<&'a mut GemvScratch, BackendError> {
    let key = (columns, positions);
    if let Entry::Vacant(entry) = scratches.entry(key) {
        let scratch = GemvScratch::new_multi(context, columns, positions)
            .map_err(|error| cuda_error("allocate verifier GEMV scratch", error))?;
        entry.insert(scratch);
    }
    scratches
        .get_mut(&key)
        .ok_or_else(|| BackendError::operation("find verifier GEMV scratch", "missing entry"))
}

pub(super) fn gemm_rows_input_scratch<'a>(
    context: &Context,
    scratches: &'a mut BTreeMap<(usize, usize), GemvScratch>,
    columns: usize,
    positions: usize,
    input_prepared: bool,
) -> Result<&'a mut GemvScratch, BackendError> {
    if input_prepared {
        scratches.get_mut(&(columns, positions)).ok_or_else(|| {
            BackendError::operation("find prepared verifier GEMV scratch", "missing entry")
        })
    } else {
        ensure_gemm_rows_scratch(context, scratches, columns, positions)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_qkv_layouts(
    query_weights: &CudaBuffer,
    query_shape: QuantMatrix,
    key_weights: &CudaBuffer,
    key_shape: QuantMatrix,
    value_weights: &CudaBuffer,
    value_shape: QuantMatrix,
) -> Result<(), BackendError> {
    check_layout("query weights", query_shape.layout()?, query_weights.layout)?;
    check_layout("key weights", key_shape.layout()?, key_weights.layout)?;
    check_layout("value weights", value_shape.layout()?, value_weights.layout)
}

pub(super) fn qkv_cuda_shapes(
    query_shape: QuantMatrix,
    key_shape: QuantMatrix,
    value_shape: QuantMatrix,
) -> Result<
    (
        crate::QuantizedMatrixShape,
        crate::QuantizedMatrixShape,
        crate::QuantizedMatrixShape,
    ),
    BackendError,
> {
    Ok((
        quant_shape(query_shape)?,
        quant_shape(key_shape)?,
        quant_shape(value_shape)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_qkv_gemv(
    stream: &Stream,
    query_weights: &CudaBuffer,
    query_shape: crate::QuantizedMatrixShape,
    key_weights: &CudaBuffer,
    key_shape: crate::QuantizedMatrixShape,
    value_weights: &CudaBuffer,
    value_shape: crate::QuantizedMatrixShape,
    input: &CudaBuffer,
    query: &mut CudaBuffer,
    key: &mut CudaBuffer,
    value: &mut CudaBuffer,
    scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<(), BackendError> {
    qkv_gemv(
        stream,
        query_weights.bytes()?,
        query_shape,
        key_weights.bytes()?,
        key_shape,
        value_weights.bytes()?,
        value_shape,
        input.f32()?,
        query.f32_mut()?,
        key.f32_mut()?,
        value.f32_mut()?,
        scratch,
        input_prepared,
    )
    .map_err(|error| cuda_error("launch QKV GEMV", error))
}

fn validate_fused_gemv_layouts(
    gate_weights: &CudaBuffer,
    gate_shape: QuantMatrix,
    up_weights: &CudaBuffer,
    up_shape: QuantMatrix,
) -> Result<(), BackendError> {
    check_layout(
        "fused gate GEMV weights",
        gate_shape.layout()?,
        gate_weights.layout,
    )?;
    check_layout(
        "fused up GEMV weights",
        up_shape.layout()?,
        up_weights.layout,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gemv_pair_swiglu(
    backend: &mut CudaBackend,
    gate_weights: &CudaBuffer,
    gate_shape: QuantMatrix,
    up_weights: &CudaBuffer,
    up_shape: QuantMatrix,
    input: &CudaBuffer,
    gate: &mut CudaBuffer,
    up: &mut CudaBuffer,
    output: &mut CudaBuffer,
) -> Result<(), BackendError> {
    backend.profile_gemv(gate_shape)?;
    backend.profile_gemv(up_shape)?;
    validate_fused_gemv_layouts(gate_weights, gate_shape, up_weights, up_shape)?;
    let (gate_cuda_shape, up_cuda_shape) = pair_cuda_shapes(gate_shape, up_shape)?;
    let input_key = gate_shape.columns();
    let output_key = gate_shape.rows();
    let input_prepared = backend.take_prepared_input(input_key, input)?;
    backend.profile_launches(if input_prepared { 1 } else { 2 });
    ensure_gemv_scratch(
        &backend.context,
        &mut backend.gemv_scratch,
        input_key,
        gate_cuda_shape,
        "find fused input scratch",
    )?;
    let mut output_scratch = take_fused_output_scratch(backend, output_key)?;
    let result = launch_gemv_pair_swiglu_with_scratch(
        backend,
        gate_weights,
        gate_cuda_shape,
        up_weights,
        up_cuda_shape,
        input,
        gate,
        up,
        output,
        input_key,
        &mut output_scratch,
        input_prepared,
    );
    backend.gemv_scratch.insert(output_key, output_scratch);
    result?;
    backend.mark_prepared_input(output_key, output)
}

#[allow(clippy::too_many_arguments)]
fn launch_gemv_pair_swiglu_with_scratch(
    backend: &mut CudaBackend,
    gate_weights: &CudaBuffer,
    gate_shape: crate::QuantizedMatrixShape,
    up_weights: &CudaBuffer,
    up_shape: crate::QuantizedMatrixShape,
    input: &CudaBuffer,
    gate: &mut CudaBuffer,
    up: &mut CudaBuffer,
    output: &mut CudaBuffer,
    input_key: usize,
    output_scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<(), BackendError> {
    let input_scratch = backend
        .gemv_scratch
        .get_mut(&input_key)
        .ok_or_else(|| BackendError::operation("find fused input scratch", "missing entry"))?;
    launch_fused_gemv_pair_swiglu(
        &backend.stream,
        gate_weights,
        gate_shape,
        up_weights,
        up_shape,
        input,
        gate,
        up,
        output,
        input_scratch,
        output_scratch,
        input_prepared,
    )
}

fn take_fused_output_scratch(
    backend: &mut CudaBackend,
    output_key: usize,
) -> Result<GemvScratch, BackendError> {
    backend.prepared_gemv_inputs.remove(&output_key);
    if !backend.gemv_scratch.contains_key(&output_key) {
        let scratch = GemvScratch::new_multi(&backend.context, output_key, 1)
            .map_err(|error| cuda_error("allocate fused output scratch", error))?;
        backend.gemv_scratch.insert(output_key, scratch);
    }
    backend
        .gemv_scratch
        .remove(&output_key)
        .ok_or_else(|| BackendError::operation("take fused output scratch", "missing entry"))
}

#[allow(clippy::too_many_arguments)]
fn launch_fused_gemv_pair_swiglu(
    stream: &Stream,
    gate_weights: &CudaBuffer,
    gate_shape: crate::QuantizedMatrixShape,
    up_weights: &CudaBuffer,
    up_shape: crate::QuantizedMatrixShape,
    input: &CudaBuffer,
    gate: &mut CudaBuffer,
    up: &mut CudaBuffer,
    output: &mut CudaBuffer,
    input_scratch: &mut GemvScratch,
    output_scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<(), BackendError> {
    gemv_pair_swiglu_q4_k(
        stream,
        gate_weights.bytes()?,
        gate_shape,
        up_weights.bytes()?,
        up_shape,
        input.f32()?,
        gate.f32_mut()?,
        up.f32_mut()?,
        output.f32_mut()?,
        input_scratch,
        output_scratch,
        input_prepared,
    )
    .map_err(|error| cuda_error("launch fused gate, up, and SwiGLU GEMV", error))
}
