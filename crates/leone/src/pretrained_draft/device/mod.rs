//! Executes admitted draft operations over backend-owned buffers.

mod binding;
#[cfg(any(test, feature = "draft-fixtures"))]
pub mod diagnostics;
mod features;
#[cfg(any(test, feature = "draft-fixtures"))]
mod fixtures;
mod forward;
mod memory;
mod prepared;
mod selector;
#[cfg(test)]
mod tests;
mod weights;

use super::{DraftConfig, DraftError};
use crate::{BackendError, MemoryError};
use thiserror::Error;

pub use binding::{DraftFeatureIdentity, PairingManifest, TargetBinding, TargetProvenance};
pub use features::{FeatureBatch, FeatureRows};
pub use memory::{DraftMemoryPlan, DraftPolicy};
pub use prepared::{
    CheckedTarget, DraftBlockInput, DraftBlockScratch, DraftFeatureCapture, DraftPreparation,
    PreparedDraft,
};
pub use selector::DraftSelectorRow;
pub use weights::DeviceLoadLimits;

#[derive(Debug, Error)]
pub enum DeviceDraftError {
    #[error(transparent)]
    Draft(#[from] DraftError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error(transparent)]
    Memory(#[from] MemoryError),
    #[error("invalid draft execution plan: {0}")]
    Plan(&'static str),
    #[error("draft checkpoint must store every tensor as BF16")]
    Storage,
    #[error("draft checkpoint or configuration digest differs from the pairing manifest")]
    Digest,
    #[error("target and draft pairing does not match the checked artifacts: {0}")]
    Pairing(&'static str),
    #[error("draft requires {required} free device bytes; {available} are available")]
    Capacity { required: u64, available: u64 },
}

fn sum(values: &[usize]) -> Result<usize, DeviceDraftError> {
    values
        .iter()
        .try_fold(0_usize, |total, value| total.checked_add(*value))
        .ok_or_else(|| DraftError::Overflow.into())
}

fn elements(dimensions: &[usize]) -> Result<usize, DeviceDraftError> {
    super::product(dimensions).map_err(Into::into)
}

fn config_metadata_bytes(config: &DraftConfig) -> Result<usize, DeviceDraftError> {
    sum(&[
        std::mem::size_of::<DraftConfig>(),
        elements(&[
            config.attention.capacity(),
            std::mem::size_of::<super::DraftAttention>(),
        ])?,
        elements(&[
            config.feature_layers.capacity(),
            std::mem::size_of::<usize>(),
        ])?,
    ])
}

fn allocate_f32<B: crate::Backend>(
    backend: &mut B,
    dimensions: &[usize],
    class: crate::MemoryClass,
) -> Result<B::Buffer, DeviceDraftError> {
    let layout = crate::BufferLayout::f32(elements(dimensions)?)?;
    Ok(backend.allocate_classified(layout, class)?)
}
