use super::*;

struct EmbeddingGatherInputs<'a> {
    table: &'a DeviceBuffer<u8>,
    row: &'a DeviceBuffer<u32>,
    output: &'a mut DeviceBuffer<f32>,
}

fn embedding_gather_inputs<'a>(
    table: &'a CudaBuffer,
    row: &'a CudaBuffer,
    output: &'a mut CudaBuffer,
) -> Result<EmbeddingGatherInputs<'a>, BackendError> {
    Ok(EmbeddingGatherInputs {
        table: table.bytes()?,
        row: row.u32()?,
        output: output.f32_mut()?,
    })
}

pub(super) fn launch_embed_gather(
    stream: &Stream,
    table: &CudaBuffer,
    row: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: QuantMatrix,
) -> Result<(), BackendError> {
    check_layout("embedding table", shape.layout()?, table.layout)?;
    let cuda_shape = quant_shape(shape)?;
    let inputs = embedding_gather_inputs(table, row, output)?;
    let result = match shape.format() {
        QuantFormat::Q4K => embedding_gather_q4_k_device_row(
            stream,
            inputs.table,
            inputs.row,
            inputs.output,
            cuda_shape,
        ),
        QuantFormat::Q6K => embedding_gather_q6_k_device_row(
            stream,
            inputs.table,
            inputs.row,
            inputs.output,
            cuda_shape,
        ),
        QuantFormat::Q8Zero => embedding_gather_q8_0_device_row(
            stream,
            inputs.table,
            inputs.row,
            inputs.output,
            cuda_shape,
        ),
    };
    map_cuda_result(result, "launch embedding gather")
}
