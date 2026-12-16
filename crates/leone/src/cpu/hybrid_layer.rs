//! Executes batch-one FP32 Qwen decoder layers with bounded CPU storage.
//!
//! Weights use canonical Transformers head order. Norm weights contain the
//! multiplicative scale, including the offset of zero-centered RMSNorm.
//! These layers do not load models or coordinate model-wide state commits.

use super::{math, CpuBackend, CpuBuffer};
use crate::backend::{exact_len, validate_positive};
use crate::{Backend, BackendError, BufferLayout, MemoryClass};

mod common;
mod full_attention;
mod recurrent;

pub use common::{DecoderShape, DecoderWeights};
pub use full_attention::{
    FullAttentionLayer, FullAttentionScratch, FullAttentionShape, FullAttentionState,
    FullAttentionWeights, PartialRotary,
};
pub use recurrent::{RecurrentLayer, RecurrentLayerShape, RecurrentScratch, RecurrentWeights};

fn allocate(backend: &mut CpuBackend, elements: usize) -> Result<CpuBuffer, BackendError> {
    backend.allocate_classified(BufferLayout::f32(elements)?, MemoryClass::Activation)
}

fn allocate_pair(
    backend: &mut CpuBackend,
    elements: usize,
) -> Result<(CpuBuffer, CpuBuffer), BackendError> {
    Ok((allocate(backend, elements)?, allocate(backend, elements)?))
}

fn product(left: usize, right: usize) -> Result<usize, BackendError> {
    let count = left.checked_mul(right).ok_or(BackendError::SizeOverflow {
        field: "hybrid layer elements",
    })?;
    BufferLayout::f32(count)?;
    Ok(count)
}

fn nonzero(field: &'static str, value: usize) -> Result<(), BackendError> {
    std::num::NonZeroUsize::new(value).ok_or(BackendError::Zero { field })?;
    Ok(())
}

fn check(buffer: &CpuBuffer, count: usize) -> Result<(), BackendError> {
    exact_len("hybrid layer FP32 buffer", count, buffer.f32()?.len())
}

fn finite(buffer: &CpuBuffer) -> Result<(), BackendError> {
    if buffer.f32()?.iter().any(|value| !value.is_finite()) {
        return Err(BackendError::operation(
            "CPU hybrid layer",
            "FP32 inputs and weights must be finite",
        ));
    }
    Ok(())
}

fn check_weights(weights: &[(&CpuBuffer, usize)]) -> Result<(), BackendError> {
    for (weight, count) in weights {
        check(weight, *count)?;
        finite(weight)?;
    }
    Ok(())
}

fn mismatch() -> BackendError {
    BackendError::operation("CPU hybrid layer", "layer and workspace shapes differ")
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + math::exp(-value))
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

#[cfg(test)]
mod tests;
