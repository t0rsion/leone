use super::*;

pub(super) fn check_gemv_buffers(
    weights: &MetalBuffer,
    input: &MetalBuffer,
    output: &MetalBuffer,
    shape: QuantMatrix,
) -> Result<(), BackendError> {
    MetalBackend::check_quant(weights, shape, "GEMV weights")?;
    MetalBackend::check_storage(input, BufferStorage::F32, "GEMV input")?;
    MetalBackend::check_storage(output, BufferStorage::F32, "GEMV output")?;
    MetalBackend::check_elements(input, shape.columns(), "GEMV input")?;
    MetalBackend::check_elements(output, shape.rows(), "GEMV output")
}

pub(super) fn gemv_dispatch_threads(rows: usize, tokens: usize) -> Result<usize, BackendError> {
    let groups = batch_elements(rows.div_ceil(2), tokens.div_ceil(2), "GEMV dispatch groups")?;
    let threads = batch_elements(groups, 32, "GEMV dispatch threads")?;
    as_u32("GEMV dispatch threads", threads)?;
    Ok(threads)
}

impl MetalBackend {
    pub(super) fn check_quant(
        buffer: &MetalBuffer,
        shape: QuantMatrix,
        name: &'static str,
    ) -> Result<(), BackendError> {
        let layout = shape.layout()?;
        let elements =
            shape
                .rows()
                .checked_mul(shape.columns())
                .ok_or(BackendError::SizeOverflow {
                    field: "quantized matrix elements",
                })?;
        as_u32("quantized matrix elements", elements)?;
        if buffer.layout == layout {
            Ok(())
        } else {
            Err(BackendError::operation(
                name,
                format!("expected {layout:?}, found {:?}", buffer.layout),
            ))
        }
    }

    fn quant_format(format: QuantFormat) -> u32 {
        match format {
            QuantFormat::Q4K => 0,
            QuantFormat::Q6K => 1,
            QuantFormat::Q8Zero => 2,
        }
    }

    pub(super) fn configure_quant_args(
        args: &mut DispatchArgs,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        args.rows = as_u32("matrix rows", shape.rows())?;
        args.columns = as_u32("matrix columns", shape.columns())?;
        args.format = Self::quant_format(shape.format());
        Ok(())
    }

    pub(super) fn gemv_args(
        shape: QuantMatrix,
        tokens: usize,
        residual: bool,
    ) -> Result<DispatchArgs, BackendError> {
        check_nonzero_tokens(tokens, "GEMV tokens")?;
        let weights = batch_elements(shape.rows(), shape.columns(), "GEMV weight scalar index")?;
        check_u32_index_range(weights, "GEMV weight scalar index")?;
        let op = GEMV_OPS[Self::quant_format(shape.format()) as usize][tokens.min(2) - 1];
        let threads = gemv_dispatch_threads(shape.rows(), tokens)?;
        let mut args = Self::args(op, threads)?;
        Self::configure_quant_args(&mut args, shape)?;
        args.tokens = as_u32("GEMV tokens", tokens)?;
        args.residual = u32::from(residual);
        Ok(args)
    }
}
