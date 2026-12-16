//! Loads trained DFlash checkpoints and executes checked draft blocks.
//!
//! The target owns token embeddings and the full-vocabulary output head.
//! Numerical fixtures do not establish pretrained quality or end-to-end speed.

mod config;
pub mod device;
pub mod reference;
mod state;
mod weights;

pub use config::{DFlash2Config, DraftArchitecture, DraftAttention, DraftConfig, DraftDimensions};
pub use weights::{DraftLoadLimits, DraftTensor, DraftWeights};

use thiserror::Error;

/// An invalid draft configuration, checkpoint, input, or state transition.
#[derive(Debug, Error)]
pub enum DraftError {
    #[error("invalid draft configuration: {0}")]
    Config(String),
    #[error("invalid draft tensor {name}: {reason}")]
    Tensor { name: String, reason: &'static str },
    #[error("draft checkpoint exceeds the decoded weight budget")]
    WeightBudget,
    #[error("draft allocation failed")]
    Allocation,
    #[error("invalid draft input: {0}")]
    Input(&'static str),
    #[error("draft cache belongs to a different model or committed round")]
    CacheIdentity,
    #[error("draft position exceeds its context capacity")]
    ContextCapacity,
    #[error("draft size arithmetic overflow")]
    Overflow,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Sampling(#[from] crate::SamplerError),
}

fn product(dimensions: &[usize]) -> Result<usize, DraftError> {
    dimensions.iter().try_fold(1_usize, |size, dimension| {
        size.checked_mul(*dimension).ok_or(DraftError::Overflow)
    })
}

fn finite(values: &[f32]) -> Result<(), DraftError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(DraftError::Input("values must be finite"));
    }
    Ok(())
}

fn zeros(length: usize) -> Result<Vec<f32>, DraftError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(length)
        .map_err(|_| DraftError::Allocation)?;
    values.resize(length, 0.0);
    Ok(values)
}
