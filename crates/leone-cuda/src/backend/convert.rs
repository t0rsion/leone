use super::*;

pub(super) fn quant_shape(shape: QuantMatrix) -> Result<crate::QuantizedMatrixShape, BackendError> {
    let format = match shape.format() {
        QuantFormat::Q4K => crate::QuantFormat::Q4K,
        QuantFormat::Q6K => crate::QuantFormat::Q6K,
        QuantFormat::Q8Zero => crate::QuantFormat::Q8Zero,
    };
    crate::QuantizedMatrixShape::new(shape.rows(), shape.columns(), format)
        .map_err(|error| cuda_error("check CUDA matrix shape", error))
}

pub(super) fn vector_shape(shape: VectorShape) -> Result<crate::VectorShape, BackendError> {
    crate::VectorShape::new(shape.rows(), shape.columns())
        .map_err(|error| cuda_error("check CUDA vector shape", error))
}

pub(super) fn rope_shape(shape: RopeShape) -> Result<crate::RopeShape, BackendError> {
    crate::RopeShape::new(shape.tokens(), shape.heads(), shape.head_dim())
        .map_err(|error| cuda_error("check CUDA RoPE shape", error))
}

/// Returns `position + 1`, the decode attention context length.
pub(super) fn attention_context_length(position: usize) -> Result<usize, BackendError> {
    position.checked_add(1).ok_or(BackendError::SizeOverflow {
        field: "attention context length",
    })
}

pub(super) fn attention_shape(
    shape: AttentionShape,
) -> Result<crate::AttentionShape, BackendError> {
    crate::AttentionShape::new(
        shape.n_head(),
        shape.n_head_kv(),
        shape.head_dim(),
        shape.max_context(),
    )
    .map_err(|error| cuda_error("check CUDA attention shape", error))
}

pub(super) fn cuda_error(operation: &'static str, error: crate::Error) -> BackendError {
    match error {
        crate::Error::Memory(error) => BackendError::Memory(error),
        error => BackendError::operation(operation, error),
    }
}

pub(super) fn map_cuda_result<T>(
    result: crate::Result<T>,
    operation: &'static str,
) -> Result<T, BackendError> {
    result.map_err(|error| cuda_error(operation, error))
}
