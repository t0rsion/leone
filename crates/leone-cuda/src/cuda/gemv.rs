use super::*;

pub(super) const Q8_1_BLOCK_ELEMENTS: usize = 32;
pub(super) const Q8_1_BLOCK_BYTES: usize = 36;

/// Device scratch for one q8_1 activation vector.
#[derive(Debug)]
pub struct GemvScratch {
    pub(super) quantized_input: DeviceBuffer<u8>,
    pub(super) quantized_sums: DeviceBuffer<u32>,
    epilogue_ready: DeviceBuffer<u32>,
    pub(super) columns: usize,
}

impl GemvScratch {
    pub(crate) fn required_bytes(columns: usize, positions: usize) -> Result<usize> {
        validate_verifier_positions(positions)?;
        checked_product(
            gemv_scratch_blocks(columns, positions)?,
            Q8_1_BLOCK_BYTES + 2 * std::mem::size_of::<u32>(),
            "verifier GEMV scratch bytes",
        )
    }

    pub(crate) fn graph_owners(&self) -> [DeviceAllocationKeepalive; 3] {
        [
            self.quantized_input.keepalive(),
            self.quantized_sums.keepalive(),
            self.epilogue_ready.keepalive(),
        ]
    }

    /// Allocates q8_1 storage and zeroed completion counters for bounded rows.
    pub fn new_multi(context: &Context, columns: usize, positions: usize) -> Result<Self> {
        let blocks = gemv_scratch_blocks(columns, positions)?;
        Ok(Self {
            quantized_input: context.alloc_class(
                checked_product(blocks, Q8_1_BLOCK_BYTES, "verifier q8_1 bytes")?,
                MemoryClass::BackendScratch,
            )?,
            quantized_sums: context.alloc_class(blocks, MemoryClass::BackendScratch)?,
            epilogue_ready: zeroed_gemv_counters(context, blocks)?,
            columns,
        })
    }

    /// Allocates one 36-byte q8_1 block per 32 input values.
    pub fn new(context: &Context, shape: QuantizedMatrixShape) -> Result<Self> {
        Self::new_multi(context, shape.columns(), 1)
    }
}

fn zeroed_gemv_counters(context: &Context, blocks: usize) -> Result<DeviceBuffer<u32>> {
    let mut counters: DeviceBuffer<u32> =
        context.alloc_class(blocks, MemoryClass::BackendScratch)?;
    // SAFETY: Allocation activates its owning device and checks its complete byte extent.
    // Initialization finishes before the buffer can reach a nonblocking execution stream.
    check(
        unsafe { ffi::ie_cuda_zero_memory(counters.mut_ptr().cast(), counters.bytes) },
        "initialize GEMV completion counters",
    )?;
    Ok(counters)
}

pub(super) fn gemv_scratch_blocks(columns: usize, positions: usize) -> Result<usize> {
    if positions == 0 || positions > i32::MAX as usize {
        return Err(Error::TooLarge {
            field: "verifier positions",
            value: positions,
            maximum: i32::MAX as usize,
        });
    }
    if !columns.is_multiple_of(Q8_1_BLOCK_ELEMENTS) {
        return Err(Error::NotDivisible {
            field: "verifier columns",
            value: columns,
            divisor: Q8_1_BLOCK_ELEMENTS,
        });
    }
    checked_product(
        columns / Q8_1_BLOCK_ELEMENTS,
        positions,
        "verifier q8_1 blocks",
    )
}

/// Launches Q4_K by q8_1 row-major GEMV.
pub fn gemv_q4_k(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    check_gemv(
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        QuantFormat::Q4K,
    )?;
    quantize_q8_1(stream, input, scratch)?;
    activate_device(stream.device)?;
    // SAFETY: The checked matrix and q8_1 scratch cover the input and output.
    check(
        unsafe {
            ffi::ie_launch_q4_k_gemv(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                scratch.quantized_sums.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        },
        "launch Q4_K GEMV",
    )
}

/// Launches Q4_K GEMV and adds an optional residual in its epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_k_residual(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    input_prepared: bool,
) -> Result<()> {
    check_gemv(
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        QuantFormat::Q4K,
    )?;
    if let Some(residual) = residual {
        exact_len("Q4_K GEMV residual", shape.rows(), residual.len())?;
        same_device(stream.device, residual.device)?;
    }
    if !input_prepared {
        quantize_q8_1(stream, input, scratch)?;
    }
    activate_device(stream.device)?;
    let code = if let Some(residual) = residual {
        // SAFETY: The checked matrix, q8_1 scratch, residual, and output cover
        // the launch dimensions.
        unsafe {
            ffi::ie_launch_q4_k_gemv_residual(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                residual.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        }
    } else {
        // SAFETY: The checked matrix and q8_1 scratch cover the launch ranges.
        unsafe {
            ffi::ie_launch_q4_k_gemv(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                scratch.quantized_sums.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        }
    };
    check(code, "launch Q4_K GEMV epilogue")
}

/// Launches Q6_K by q8_1 row-major GEMV.
pub fn gemv_q6_k(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    check_gemv(
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        QuantFormat::Q6K,
    )?;
    quantize_q8_1(stream, input, scratch)?;
    activate_device(stream.device)?;
    // SAFETY: The checked matrix and q8_1 scratch cover the input and output.
    check(
        unsafe {
            ffi::ie_launch_q6_k_gemv(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        },
        "launch Q6_K GEMV",
    )
}

/// Launches Q6_K GEMV and adds an optional residual in its epilogue.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q6_k_residual(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    input_prepared: bool,
) -> Result<()> {
    check_gemv(
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        QuantFormat::Q6K,
    )?;
    if let Some(residual) = residual {
        exact_len("Q6_K GEMV residual", shape.rows(), residual.len())?;
        same_device(stream.device, residual.device)?;
    }
    if !input_prepared {
        quantize_q8_1(stream, input, scratch)?;
    }
    activate_device(stream.device)?;
    let code = if let Some(residual) = residual {
        // SAFETY: The checked matrix, q8_1 scratch, residual, and output cover
        // the launch dimensions.
        unsafe {
            ffi::ie_launch_q6_k_gemv_residual(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                residual.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        }
    } else {
        // SAFETY: The checked matrix and q8_1 scratch cover the launch.
        unsafe {
            ffi::ie_launch_q6_k_gemv(
                weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        }
    };
    check(code, "launch Q6_K GEMV epilogue")
}

/// Launches packed Q8_0 by q8_1 row-major GEMV.
pub fn gemv_q8_0(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    gemv_q8_0_residual(stream, weights, input, None, output, scratch, shape, false)
}

/// Launches Q8_0 GEMV with an optional residual and prepared q8_1 input.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_residual(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    input_prepared: bool,
) -> Result<()> {
    check_gemv(
        stream,
        weights,
        input,
        output,
        scratch,
        shape,
        QuantFormat::Q8Zero,
    )?;
    gemm_rows_inner(
        stream,
        weights,
        input,
        residual,
        output,
        scratch,
        shape,
        1,
        input_prepared,
    )
}

/// Applies one quantized matrix to consecutive verifier positions.
#[allow(clippy::too_many_arguments)]
pub fn gemm_rows(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
) -> Result<()> {
    gemm_rows_inner(
        stream, weights, input, residual, output, scratch, shape, positions, false,
    )
}

/// Applies a verifier matrix to q8_1 rows prepared in `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_rows_prepared(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
) -> Result<()> {
    gemm_rows_inner(
        stream, weights, input, residual, output, scratch, shape, positions, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn gemm_rows_inner(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
    input_prepared: bool,
) -> Result<()> {
    let input_elements = validate_gemm_rows_inputs(
        stream, weights, input, residual, output, scratch, shape, positions,
    )?;
    if let Some(residual) = residual {
        same_device(stream.device, residual.device)?;
    }
    activate_device(stream.device)?;
    if !input_prepared {
        quantize_verifier_input(
            stream,
            input,
            scratch,
            input_elements,
            "quantize verifier activations",
        )?;
    }
    let residual = residual.map_or(ptr::null(), DeviceBuffer::const_ptr);
    check(
        launch_gemm_rows(stream, weights, output, scratch, shape, positions, residual),
        "launch verifier GEMV",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_gemm_rows_inputs(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    output: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
) -> Result<usize> {
    validate_verifier_positions(positions)?;
    let input_elements = checked_product(shape.columns(), positions, "verifier input elements")?;
    let output_elements = checked_product(shape.rows(), positions, "verifier output elements")?;
    validate_verifier_lengths(
        weights,
        input,
        output,
        residual,
        shape,
        input_elements,
        output_elements,
    )?;
    if scratch.columns != shape.columns() {
        return Err(Error::SizeMismatch {
            name: "verifier q8_1 scratch columns",
            expected: shape.columns(),
            actual: scratch.columns,
        });
    }
    same_devices(
        stream.device,
        &[
            weights.device,
            input.device,
            output.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    validate_verifier_scratch(scratch, input_elements)?;
    Ok(input_elements)
}

pub(super) fn validate_verifier_positions(positions: usize) -> Result<()> {
    if positions == 0 || positions > 8 {
        return Err(Error::TooLarge {
            field: "verifier positions",
            value: positions,
            maximum: 8,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_verifier_lengths(
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    residual: Option<&DeviceBuffer<f32>>,
    shape: QuantizedMatrixShape,
    input_elements: usize,
    output_elements: usize,
) -> Result<()> {
    exact_len("verifier weights", shape.bytes(), weights.len())?;
    exact_len("verifier input", input_elements, input.len())?;
    exact_len("verifier output", output_elements, output.len())?;
    if let Some(residual) = residual {
        exact_len("verifier residual", output_elements, residual.len())?;
    }
    Ok(())
}

fn validate_verifier_scratch(scratch: &GemvScratch, input_elements: usize) -> Result<()> {
    let blocks = input_elements / Q8_1_BLOCK_ELEMENTS;
    let bytes = checked_product(blocks, Q8_1_BLOCK_BYTES, "verifier q8_1 bytes")?;
    for (name, expected, actual) in [
        (
            "verifier q8_1 scratch bytes",
            bytes,
            scratch.quantized_input.len(),
        ),
        (
            "verifier q8_1 scratch sums",
            blocks,
            scratch.quantized_sums.len(),
        ),
    ] {
        if actual < expected {
            return Err(Error::SizeMismatch {
                name,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

fn quantize_verifier_input(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    input_elements: usize,
    operation: &'static str,
) -> Result<()> {
    check(
        // SAFETY: The checked dense input and q8_1 buffers cover all
        // position-major activation rows.
        unsafe {
            ffi::ie_launch_quantize_q8_1(
                input.const_ptr(),
                scratch.quantized_input.mut_ptr(),
                scratch.quantized_sums.mut_ptr(),
                input_elements,
                stream.raw(),
            )
        },
        operation,
    )
}

fn launch_gemm_rows(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    scratch: &GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
    residual: *const f32,
) -> i32 {
    launch_quantized_gemv_multi(
        stream,
        weights.const_ptr(),
        output.mut_ptr(),
        scratch,
        shape,
        positions,
        residual,
    )
}

fn launch_quantized_gemv_multi(
    stream: &Stream,
    weights: *const u8,
    output: *mut f32,
    scratch: &GemvScratch,
    shape: QuantizedMatrixShape,
    positions: usize,
    residual: *const f32,
) -> i32 {
    let launch = match shape.format() {
        QuantFormat::Q4K => ffi::ie_launch_q4_k_gemv_multi,
        QuantFormat::Q6K => ffi::ie_launch_q6_k_gemv_multi,
        QuantFormat::Q8Zero => ffi::ie_launch_q8_0_gemv_multi,
    };
    // SAFETY: The matrix, q8_1 rows, residual, and output match the checked
    // position-major dimensions.
    unsafe {
        launch(
            weights,
            scratch.quantized_input.const_ptr(),
            residual,
            output,
            shape.rows(),
            shape.columns(),
            positions,
            stream.raw(),
        )
    }
}

pub(crate) struct VerifierProjection<'a> {
    pub(crate) weights: &'a DeviceBuffer<u8>,
    pub(crate) output: &'a mut DeviceBuffer<f32>,
    pub(crate) shape: QuantizedMatrixShape,
}

impl VerifierProjection<'_> {
    fn check_weights(&self, name: &'static str) -> Result<()> {
        exact_len(name, self.shape.bytes(), self.weights.len())
    }

    fn check_output(&self, name: &'static str, positions: usize) -> Result<()> {
        let elements = checked_product(self.shape.rows(), positions, name)?;
        exact_len(name, elements, self.output.len())
    }

    fn launch_args(self) -> ProjectionArgs {
        ProjectionArgs {
            weights: self.weights.const_ptr(),
            output: self.output.mut_ptr(),
            shape: self.shape,
        }
    }
}

pub(crate) fn gemm_rows_group(
    stream: &Stream,
    [first, second]: [VerifierProjection<'_>; 2],
    third: Option<VerifierProjection<'_>>,
    input: &DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    positions: usize,
    input_prepared: bool,
) -> Result<()> {
    let elements =
        validate_gemm_rows_group(&first, &second, third.as_ref(), input, scratch, positions)?;
    // Taking a mutable pointer records a write, even if a later check or launch fails.
    let third = if let Some(third) = third {
        third.check_weights("third verifier group weights")?;
        third.check_output("third verifier group output", positions)?;
        same_devices(stream.device, &[third.weights.device, third.output.device])?;
        Some(third.launch_args())
    } else {
        None
    };
    same_devices(
        stream.device,
        &[
            first.weights.device,
            second.weights.device,
            input.device,
            first.output.device,
            second.output.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    activate_device(stream.device)?;
    if !input_prepared {
        quantize_verifier_input(
            stream,
            input,
            scratch,
            elements,
            "quantize verifier projection group input",
        )?;
    }
    check(
        launch_gemm_rows_group(
            stream,
            first.launch_args(),
            second.launch_args(),
            third,
            scratch,
            positions,
        ),
        "launch verifier projection group",
    )
}

fn validate_gemm_rows_group(
    first: &VerifierProjection<'_>,
    second: &VerifierProjection<'_>,
    third: Option<&VerifierProjection<'_>>,
    input: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
    positions: usize,
) -> Result<usize> {
    let columns = first.shape.columns();
    let elements = verifier_group_input_elements(columns, second, third, positions)?;
    first.check_weights("first verifier group weights")?;
    second.check_weights("second verifier group weights")?;
    exact_len("verifier projection group input", elements, input.len())?;
    first.check_output("first verifier group output", positions)?;
    second.check_output("second verifier group output", positions)?;
    exact_len(
        "verifier projection group scratch columns",
        columns,
        scratch.columns,
    )?;
    validate_verifier_scratch(scratch, elements)?;
    Ok(elements)
}

fn verifier_group_input_elements(
    columns: usize,
    second: &VerifierProjection<'_>,
    third: Option<&VerifierProjection<'_>>,
    positions: usize,
) -> Result<usize> {
    validate_verifier_positions(positions)?;
    for projection in std::iter::once(second).chain(third) {
        exact_len(
            "verifier projection group columns",
            columns,
            projection.shape.columns(),
        )?;
    }
    checked_product(
        columns,
        positions,
        "verifier projection group input elements",
    )
}

struct ProjectionArgs {
    weights: *const u8,
    output: *mut f32,
    shape: QuantizedMatrixShape,
}

fn launch_gemm_rows_group(
    stream: &Stream,
    first: ProjectionArgs,
    second: ProjectionArgs,
    third: Option<ProjectionArgs>,
    scratch: &GemvScratch,
    positions: usize,
) -> i32 {
    let projections = [&first, &second].into_iter().chain(&third);
    if projections
        .clone()
        .any(|p| p.shape.format() == QuantFormat::Q8Zero)
    {
        for projection in projections {
            let code = launch_quantized_gemv_multi(
                stream,
                projection.weights,
                projection.output,
                scratch,
                projection.shape,
                positions,
                ptr::null(),
            );
            if code != 0 {
                return code;
            }
        }
        return 0;
    }
    let is_q4 = |p: &ProjectionArgs| i32::from(p.shape.format() == QuantFormat::Q4K);
    let third = third.as_ref();
    // SAFETY: All projections match the checked shared input and output sizes.
    // The two-format kernel receives only Q4_K and Q6_K matrices.
    unsafe {
        ffi::ie_launch_quant_gemv_group_multi(
            first.weights,
            second.weights,
            third.map_or(ptr::null(), |p| p.weights),
            scratch.quantized_input.const_ptr(),
            first.output,
            second.output,
            third.map_or(ptr::null_mut(), |p| p.output),
            first.shape.rows(),
            second.shape.rows(),
            third.map_or(0, |p| p.shape.rows()),
            first.shape.columns(),
            is_q4(&first),
            is_q4(&second),
            third.map_or(0, is_q4),
            positions,
            stream.raw(),
        )
    }
}

/// Launches two Q4_K projections after one q8_1 activation quantization.
#[allow(clippy::too_many_arguments)]
pub fn gemv_pair_q4_k(
    stream: &Stream,
    first_weights: &DeviceBuffer<u8>,
    first_shape: QuantizedMatrixShape,
    second_weights: &DeviceBuffer<u8>,
    second_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    first_output: &mut DeviceBuffer<f32>,
    second_output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<()> {
    if first_shape.columns() != second_shape.columns() {
        return Err(Error::SizeMismatch {
            name: "paired GEMV columns",
            expected: first_shape.columns(),
            actual: second_shape.columns(),
        });
    }
    check_gemv(
        stream,
        first_weights,
        input,
        first_output,
        scratch,
        first_shape,
        QuantFormat::Q4K,
    )?;
    check_gemv(
        stream,
        second_weights,
        input,
        second_output,
        scratch,
        second_shape,
        QuantFormat::Q4K,
    )?;
    if !input_prepared {
        quantize_q8_1(stream, input, scratch)?;
    }
    activate_device(stream.device)?;
    // SAFETY: Both checked matrices share the checked q8_1 input. Each output
    // covers its matrix row count.
    check(
        unsafe {
            ffi::ie_launch_q4_k_gemv_pair(
                first_weights.const_ptr(),
                second_weights.const_ptr(),
                scratch.quantized_input.const_ptr(),
                scratch.quantized_sums.const_ptr(),
                first_output.mut_ptr(),
                second_output.mut_ptr(),
                first_shape.rows(),
                second_shape.rows(),
                first_shape.columns(),
                stream.raw(),
            )
        },
        "launch paired Q4_K GEMV",
    )
}

/// Fuses equal-row Q4_K gate and up projections with SwiGLU and q8_1 output.
#[allow(clippy::too_many_arguments)]
pub fn gemv_pair_swiglu_q4_k(
    stream: &Stream,
    gate_weights: &DeviceBuffer<u8>,
    gate_shape: QuantizedMatrixShape,
    up_weights: &DeviceBuffer<u8>,
    up_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    gate_output: &mut DeviceBuffer<f32>,
    up_output: &mut DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    input_scratch: &mut GemvScratch,
    output_scratch: &mut GemvScratch,
    input_prepared: bool,
) -> Result<()> {
    validate_gemv_pair_swiglu(
        stream,
        gate_weights,
        gate_shape,
        up_weights,
        up_shape,
        input,
        gate_output,
        up_output,
        output,
        input_scratch,
        output_scratch,
    )?;
    if !input_prepared {
        quantize_q8_1(stream, input, input_scratch)?;
    }
    activate_device(stream.device)?;
    // SAFETY: Both checked matrices share the checked q8_1 input. Dense and
    // quantized outputs cover every equal output row.
    check(
        unsafe {
            ffi::ie_launch_q4_k_gemv_swiglu(
                gate_weights.const_ptr(),
                up_weights.const_ptr(),
                input_scratch.quantized_input.const_ptr(),
                gate_output.mut_ptr(),
                up_output.mut_ptr(),
                output.mut_ptr(),
                output_scratch.quantized_input.mut_ptr(),
                output_scratch.quantized_sums.mut_ptr(),
                output_scratch.epilogue_ready.mut_ptr(),
                gate_shape.rows(),
                gate_shape.columns(),
                stream.raw(),
            )
        },
        "launch fused Q4_K SwiGLU GEMV",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_gemv_pair_swiglu(
    stream: &Stream,
    gate_weights: &DeviceBuffer<u8>,
    gate_shape: QuantizedMatrixShape,
    up_weights: &DeviceBuffer<u8>,
    up_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    gate_output: &DeviceBuffer<f32>,
    up_output: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    input_scratch: &GemvScratch,
    output_scratch: &GemvScratch,
) -> Result<()> {
    validate_swiglu_projection_shapes(gate_shape, up_shape)?;
    check_gemv(
        stream,
        gate_weights,
        input,
        gate_output,
        input_scratch,
        gate_shape,
        QuantFormat::Q4K,
    )?;
    check_gemv(
        stream,
        up_weights,
        input,
        up_output,
        input_scratch,
        up_shape,
        QuantFormat::Q4K,
    )?;
    exact_len("fused SwiGLU output", gate_shape.rows(), output.len())?;
    validate_swiglu_output_scratch(gate_shape.rows(), output_scratch)?;
    same_devices(
        stream.device,
        &[
            output.device,
            output_scratch.quantized_input.device,
            output_scratch.quantized_sums.device,
            output_scratch.epilogue_ready.device,
        ],
    )
}

fn validate_swiglu_projection_shapes(
    gate_shape: QuantizedMatrixShape,
    up_shape: QuantizedMatrixShape,
) -> Result<()> {
    if gate_shape.rows() != up_shape.rows() {
        return Err(Error::SizeMismatch {
            name: "fused SwiGLU up rows",
            expected: gate_shape.rows(),
            actual: up_shape.rows(),
        });
    }
    if gate_shape.columns() != up_shape.columns() {
        return Err(Error::SizeMismatch {
            name: "fused SwiGLU up columns",
            expected: gate_shape.columns(),
            actual: up_shape.columns(),
        });
    }
    if !gate_shape.rows().is_multiple_of(Q8_1_BLOCK_ELEMENTS) {
        return Err(Error::NotDivisible {
            field: "fused SwiGLU rows",
            value: gate_shape.rows(),
            divisor: Q8_1_BLOCK_ELEMENTS,
        });
    }
    Ok(())
}

fn validate_swiglu_output_scratch(rows: usize, output_scratch: &GemvScratch) -> Result<()> {
    if output_scratch.columns != rows {
        return Err(Error::SizeMismatch {
            name: "fused SwiGLU output q8_1 scratch columns",
            expected: rows,
            actual: output_scratch.columns,
        });
    }
    exact_len(
        "fused SwiGLU completion counters",
        rows / Q8_1_BLOCK_ELEMENTS,
        output_scratch.epilogue_ready.len(),
    )
}

/// Launches three quantized projections that share one input.
#[allow(clippy::too_many_arguments)]
pub fn qkv_gemv(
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
    input_prepared: bool,
) -> Result<()> {
    validate_qkv_gemv(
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
    )?;
    if !input_prepared {
        quantize_q8_1(stream, input, scratch)?;
    }
    activate_device(stream.device)?;
    if [query_shape, key_shape, value_shape]
        .into_iter()
        .any(|shape| shape.format() == QuantFormat::Q8Zero)
    {
        for (weights, output, shape) in [
            (query_weights, query, query_shape),
            (key_weights, key, key_shape),
            (value_weights, value, value_shape),
        ] {
            gemv_prepared(stream, weights, input, output, scratch, shape)?;
        }
        return Ok(());
    }
    check(
        launch_qkv_gemv(
            stream,
            query_weights,
            key_weights,
            value_weights,
            input,
            query,
            key,
            value,
            scratch,
            query_shape,
            key_shape,
            value_shape,
        ),
        "launch QKV GEMV",
    )
}

fn gemv_prepared(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    let launch = match shape.format() {
        QuantFormat::Q4K => gemv_q4_k_residual,
        QuantFormat::Q6K => gemv_q6_k_residual,
        QuantFormat::Q8Zero => gemv_q8_0_residual,
    };
    launch(stream, weights, input, None, output, scratch, shape, true)
}

#[allow(clippy::too_many_arguments)]
fn validate_qkv_gemv(
    stream: &Stream,
    query_weights: &DeviceBuffer<u8>,
    query_shape: QuantizedMatrixShape,
    key_weights: &DeviceBuffer<u8>,
    key_shape: QuantizedMatrixShape,
    value_weights: &DeviceBuffer<u8>,
    value_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    query: &DeviceBuffer<f32>,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
) -> Result<()> {
    validate_qkv_shapes(query_shape, key_shape, value_shape)?;
    validate_qkv_buffers(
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
    )?;
    if scratch.columns != query_shape.columns() {
        return Err(Error::SizeMismatch {
            name: "QKV q8_1 scratch columns",
            expected: query_shape.columns(),
            actual: scratch.columns,
        });
    }
    same_devices(
        stream.device,
        &[
            query_weights.device,
            key_weights.device,
            value_weights.device,
            input.device,
            query.device,
            key.device,
            value.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    Ok(())
}

fn validate_qkv_shapes(
    query_shape: QuantizedMatrixShape,
    key_shape: QuantizedMatrixShape,
    value_shape: QuantizedMatrixShape,
) -> Result<()> {
    exact_len(
        "QKV shared columns",
        query_shape.columns(),
        key_shape.columns(),
    )?;
    exact_len(
        "QKV shared columns",
        query_shape.columns(),
        value_shape.columns(),
    )?;
    query_shape
        .rows()
        .checked_add(key_shape.rows())
        .and_then(|rows| rows.checked_add(value_shape.rows()))
        .ok_or(Error::SizeOverflow {
            field: "QKV output rows",
        })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_qkv_buffers(
    query_weights: &DeviceBuffer<u8>,
    query_shape: QuantizedMatrixShape,
    key_weights: &DeviceBuffer<u8>,
    key_shape: QuantizedMatrixShape,
    value_weights: &DeviceBuffer<u8>,
    value_shape: QuantizedMatrixShape,
    input: &DeviceBuffer<f32>,
    query: &DeviceBuffer<f32>,
    key: &DeviceBuffer<f32>,
    value: &DeviceBuffer<f32>,
) -> Result<()> {
    exact_len("query weights", query_shape.bytes(), query_weights.len())?;
    exact_len("key weights", key_shape.bytes(), key_weights.len())?;
    exact_len("value weights", value_shape.bytes(), value_weights.len())?;
    exact_len("QKV input", query_shape.columns(), input.len())?;
    exact_len("query output", query_shape.rows(), query.len())?;
    exact_len("key output", key_shape.rows(), key.len())?;
    exact_len("value output", value_shape.rows(), value.len())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_qkv_gemv(
    stream: &Stream,
    query_weights: &DeviceBuffer<u8>,
    key_weights: &DeviceBuffer<u8>,
    value_weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    query: &mut DeviceBuffer<f32>,
    key: &mut DeviceBuffer<f32>,
    value: &mut DeviceBuffer<f32>,
    scratch: &GemvScratch,
    query_shape: QuantizedMatrixShape,
    key_shape: QuantizedMatrixShape,
    value_shape: QuantizedMatrixShape,
) -> i32 {
    let is_q4 = |format| i32::from(format == QuantFormat::Q4K);
    // SAFETY: The three checked matrices share the checked input width. Each
    // output covers its matrix row count.
    unsafe {
        ffi::ie_launch_qkv_gemv(
            query_weights.const_ptr(),
            key_weights.const_ptr(),
            value_weights.const_ptr(),
            input.const_ptr(),
            scratch.quantized_input.const_ptr(),
            scratch.quantized_sums.const_ptr(),
            query.mut_ptr(),
            key.mut_ptr(),
            value.mut_ptr(),
            query_shape.rows(),
            key_shape.rows(),
            value_shape.rows(),
            query_shape.columns(),
            is_q4(query_shape.format()),
            is_q4(key_shape.format()),
            is_q4(value_shape.format()),
            stream.raw(),
        )
    }
}

fn check_gemv(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
    shape: QuantizedMatrixShape,
    format: QuantFormat,
) -> Result<()> {
    if shape.format() != format {
        return Err(Error::SizeMismatch {
            name: "quant format marker",
            expected: format.block_bytes(),
            actual: shape.format().block_bytes(),
        });
    }
    exact_len("weights", shape.bytes(), weights.len())?;
    exact_len("GEMV input", shape.columns(), input.len())?;
    exact_len("GEMV output", shape.output_elements(), output.len())?;
    if scratch.columns != shape.columns() {
        return Err(Error::SizeMismatch {
            name: "GEMV q8_1 scratch columns",
            expected: shape.columns(),
            actual: scratch.columns,
        });
    }
    same_devices(
        stream.device,
        &[
            weights.device,
            input.device,
            output.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    Ok(())
}

fn quantize_q8_1(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
) -> Result<()> {
    exact_len("q8_1 activation input", scratch.columns, input.len())?;
    same_devices(
        stream.device,
        &[
            input.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    activate_device(stream.device)?;
    // SAFETY: Scratch contains one 36-byte block for every 32 checked values.
    check(
        unsafe {
            ffi::ie_launch_quantize_q8_1(
                input.const_ptr(),
                scratch.quantized_input.mut_ptr(),
                scratch.quantized_sums.mut_ptr(),
                scratch.columns,
                stream.raw(),
            )
        },
        "launch q8_1 activation quantization",
    )
}
