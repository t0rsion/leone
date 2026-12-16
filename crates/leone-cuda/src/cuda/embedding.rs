use super::*;

/// Gathers one quantized embedding row per prompt token.
pub fn embedding_gather_batch(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    rows: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    tokens: usize,
) -> Result<()> {
    exact_len("prefill embedding table", shape.bytes(), table.len())?;
    exact_len("prefill embedding rows", tokens, rows.len())?;
    exact_len(
        "prefill embedding output",
        checked_product(tokens, shape.columns(), "prefill embedding output")?,
        output.len(),
    )?;
    same_devices(stream.device, &[table.device, rows.device, output.device])?;
    activate_device(stream.device)?;
    let launch = match shape.format() {
        QuantFormat::Q4K => ffi::ie_launch_embedding_q4_k_batch,
        QuantFormat::Q6K => ffi::ie_launch_embedding_q6_k_batch,
        QuantFormat::Q8Zero => ffi::ie_launch_embedding_q8_0_batch,
    };
    // SAFETY: The checked table, row list, and output cover every token.
    let code = unsafe {
        launch(
            table.const_ptr(),
            rows.const_ptr(),
            output.mut_ptr(),
            shape.rows(),
            shape.columns(),
            tokens,
            stream.raw(),
        )
    };
    check(code, "launch prefill embedding gather")
}

/// Dequantizes one Q4_K embedding row directly from the device table.
pub fn embedding_gather_q4_k(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    row: usize,
) -> Result<()> {
    embedding_gather(
        stream,
        table,
        output,
        shape,
        row,
        QuantFormat::Q4K,
        ffi::ie_launch_embedding_q4_k,
    )
}

/// Dequantizes one Q6_K embedding row directly from the device table.
pub fn embedding_gather_q6_k(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    row: usize,
) -> Result<()> {
    embedding_gather(
        stream,
        table,
        output,
        shape,
        row,
        QuantFormat::Q6K,
        ffi::ie_launch_embedding_q6_k,
    )
}

/// Dequantizes one Q8_0 embedding row directly from the device table.
pub fn embedding_gather_q8_0(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    row: usize,
) -> Result<()> {
    embedding_gather(
        stream,
        table,
        output,
        shape,
        row,
        QuantFormat::Q8Zero,
        ffi::ie_launch_embedding_q8_0,
    )
}

/// Dequantizes one Q4_K embedding row selected by a device `u32`.
pub fn embedding_gather_q4_k_device_row(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    row: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    embedding_gather_device_row(
        stream,
        table,
        row,
        output,
        shape,
        QuantFormat::Q4K,
        ffi::ie_launch_embedding_q4_k_device_row,
    )
}

/// Dequantizes one Q6_K embedding row selected by a device `u32`.
pub fn embedding_gather_q6_k_device_row(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    row: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    embedding_gather_device_row(
        stream,
        table,
        row,
        output,
        shape,
        QuantFormat::Q6K,
        ffi::ie_launch_embedding_q6_k_device_row,
    )
}

/// Dequantizes one Q8_0 embedding row selected by a device `u32`.
pub fn embedding_gather_q8_0_device_row(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    row: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    embedding_gather_device_row(
        stream,
        table,
        row,
        output,
        shape,
        QuantFormat::Q8Zero,
        ffi::ie_launch_embedding_q8_0_device_row,
    )
}

type DeviceEmbeddingLaunch =
    unsafe extern "C" fn(*const u8, *const u32, *mut f32, usize, usize, *mut c_void) -> i32;

#[allow(clippy::too_many_arguments)]
fn embedding_gather_device_row(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    row: &DeviceBuffer<u32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    format: QuantFormat,
    launch: DeviceEmbeddingLaunch,
) -> Result<()> {
    if shape.format() != format {
        return Err(Error::SizeMismatch {
            name: "quant format marker",
            expected: format.block_bytes(),
            actual: shape.format().block_bytes(),
        });
    }
    exact_len("embedding table", shape.bytes(), table.len())?;
    exact_len("embedding row", 1, row.len())?;
    exact_len("embedding output", shape.columns(), output.len())?;
    same_devices(stream.device, &[table.device, row.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: The row buffer contains one tokenizer or argmax result. The
    // kernel checks it against `shape.rows()` before reading the table.
    check(
        unsafe {
            launch(
                table.const_ptr(),
                row.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                stream.raw(),
            )
        },
        "launch device-row embedding gather",
    )
}

type EmbeddingLaunch =
    unsafe extern "C" fn(*const u8, *mut f32, usize, usize, usize, *mut c_void) -> i32;

#[allow(clippy::too_many_arguments)]
fn embedding_gather(
    stream: &Stream,
    table: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    row: usize,
    format: QuantFormat,
    launch: EmbeddingLaunch,
) -> Result<()> {
    if shape.format() != format {
        return Err(Error::SizeMismatch {
            name: "quant format marker",
            expected: format.block_bytes(),
            actual: shape.format().block_bytes(),
        });
    }
    if row >= shape.rows() {
        return Err(Error::RowOutOfBounds {
            row,
            rows: shape.rows(),
        });
    }
    exact_len("embedding table", shape.bytes(), table.len())?;
    exact_len("embedding output", shape.columns(), output.len())?;
    same_devices(stream.device, &[table.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: `row` is in bounds, and the table has the exact checked storage.
    check(
        unsafe {
            launch(
                table.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                row,
                stream.raw(),
            )
        },
        "launch embedding gather",
    )
}
