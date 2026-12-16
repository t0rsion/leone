use super::*;

/// Copies one FP32 matrix row into an exact output vector.
pub fn copy_f32_row(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    row: usize,
    columns: usize,
    output: &mut DeviceBuffer<f32>,
) -> Result<()> {
    exact_len("copied FP32 row output", columns, output.len())?;
    let rows = input.len() / columns;
    if row >= rows || !input.len().is_multiple_of(columns) {
        return Err(Error::RowOutOfBounds { row, rows });
    }
    same_devices(stream.device, &[input.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: `row * columns..(row + 1) * columns` lies in the checked input.
    check(
        unsafe {
            ffi::ie_launch_copy_f32_row(
                input.const_ptr(),
                output.mut_ptr(),
                row,
                columns,
                stream.raw(),
            )
        },
        "launch FP32 row copy",
    )
}

/// Copies one exact FP32 vector into a matrix row.
pub fn write_f32_row(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    row: usize,
    columns: usize,
) -> Result<()> {
    exact_len("written FP32 row input", columns, input.len())?;
    let rows = output.len() / columns;
    if row >= rows || !output.len().is_multiple_of(columns) {
        return Err(Error::RowOutOfBounds { row, rows });
    }
    same_devices(stream.device, &[input.device, output.device])?;
    activate_device(stream.device)?;
    let bytes = columns
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(Error::SizeOverflow {
            field: "written FP32 row bytes",
        })?;
    // SAFETY: `row * columns` starts inside the checked output allocation.
    let destination = unsafe { output.mut_ptr().add(row * columns) };
    check(
        unsafe {
            ffi::ie_cuda_copy_d2d_async(
                destination.cast(),
                input.const_ptr().cast(),
                bytes,
                stream.raw(),
            )
        },
        "copy FP32 matrix row",
    )
}

/// Launches fused SiLU multiplication over `gate` and `up`.
pub fn swiglu(
    stream: &Stream,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
) -> Result<()> {
    let elements = gate.len();
    validate_element_grid(elements, "SwiGLU grid blocks")?;
    exact_len("SwiGLU up", elements, up.len())?;
    exact_len("SwiGLU output", elements, output.len())?;
    same_devices(stream.device, &[gate.device, up.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: All device buffers contain exactly `elements` values.
    check(
        unsafe {
            ffi::ie_launch_swiglu(
                gate.const_ptr(),
                up.const_ptr(),
                output.mut_ptr(),
                elements,
                stream.raw(),
            )
        },
        "launch SwiGLU",
    )
}

/// Applies SwiGLU and emits the same vector as q8_1 GEMV input.
pub fn swiglu_q8(
    stream: &Stream,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
) -> Result<()> {
    let elements = validate_swiglu_q8(stream, gate, up, output, scratch)?;
    activate_device(stream.device)?;
    // SAFETY: The exact dense vectors and q8_1 scratch cover `elements`.
    check(
        unsafe {
            ffi::ie_launch_swiglu_q8(
                gate.const_ptr(),
                up.const_ptr(),
                output.mut_ptr(),
                scratch.quantized_input.mut_ptr(),
                scratch.quantized_sums.mut_ptr(),
                elements,
                stream.raw(),
            )
        },
        "launch SwiGLU with q8_1 output",
    )
}

fn validate_swiglu_q8(
    stream: &Stream,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
) -> Result<usize> {
    let elements = gate.len();
    validate_element_grid(elements, "SwiGLU q8_1 grid blocks")?;
    if !elements.is_multiple_of(Q8_1_BLOCK_ELEMENTS) {
        return Err(Error::NotDivisible {
            field: "SwiGLU q8_1 elements",
            value: elements,
            divisor: Q8_1_BLOCK_ELEMENTS,
        });
    }
    exact_len("SwiGLU q8_1 up", elements, up.len())?;
    exact_len("SwiGLU q8_1 output", elements, output.len())?;
    let blocks = elements / Q8_1_BLOCK_ELEMENTS;
    exact_len(
        "SwiGLU q8_1 scratch bytes",
        checked_product(blocks, Q8_1_BLOCK_BYTES, "SwiGLU q8_1 scratch bytes")?,
        scratch.quantized_input.len(),
    )?;
    exact_len(
        "SwiGLU q8_1 scratch sums",
        blocks,
        scratch.quantized_sums.len(),
    )?;
    same_devices(
        stream.device,
        &[
            gate.device,
            up.device,
            output.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )?;
    Ok(elements)
}

/// Applies SwiGLU and emits consecutive verifier rows as q8_1 GEMV input.
pub fn gemm_rows_swiglu_q8(
    stream: &Stream,
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    columns: usize,
    positions: usize,
) -> Result<()> {
    let elements = checked_product(columns, positions, "verifier SwiGLU elements")?;
    exact_len("verifier SwiGLU gate", elements, gate.len())?;
    exact_len("verifier SwiGLU up", elements, up.len())?;
    exact_len("verifier SwiGLU output", elements, output.len())?;
    if scratch.columns != columns {
        return Err(Error::SizeMismatch {
            name: "verifier SwiGLU q8_1 scratch columns",
            expected: columns,
            actual: scratch.columns,
        });
    }
    swiglu_q8(stream, gate, up, output, scratch)
}

/// Adds two dense device buffers element by element.
pub fn residual_add(
    stream: &Stream,
    left: &DeviceBuffer<f32>,
    right: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
) -> Result<()> {
    let elements = left.len();
    validate_element_grid(elements, "residual grid blocks")?;
    exact_len("residual right", elements, right.len())?;
    exact_len("residual output", elements, output.len())?;
    same_devices(stream.device, &[left.device, right.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: All device buffers contain exactly `elements` values.
    check(
        unsafe {
            ffi::ie_launch_residual_add(
                left.const_ptr(),
                right.const_ptr(),
                output.mut_ptr(),
                elements,
                stream.raw(),
            )
        },
        "launch residual add",
    )
}

/// Writes one scalar on the ordered stream.
pub fn write_u32_scalar(stream: &Stream, output: &mut DeviceBuffer<u32>, value: u32) -> Result<()> {
    exact_len("u32 scalar output", 1, output.len())?;
    same_device(stream.device, output.device)?;
    activate_device(stream.device)?;
    // SAFETY: `output` contains one writable `u32` on the stream device.
    check(
        unsafe { ffi::ie_launch_write_u32(output.mut_ptr(), value, stream.raw()) },
        "launch u32 scalar write",
    )
}

/// Increments one device scalar on the ordered stream.
pub fn increment_u32_scalar(stream: &Stream, output: &mut DeviceBuffer<u32>) -> Result<()> {
    exact_len("u32 scalar output", 1, output.len())?;
    same_device(stream.device, output.device)?;
    activate_device(stream.device)?;
    // SAFETY: `output` contains one writable `u32` on the stream device.
    check(
        unsafe { ffi::ie_launch_increment_u32(output.mut_ptr(), stream.raw()) },
        "launch u32 scalar increment",
    )
}
