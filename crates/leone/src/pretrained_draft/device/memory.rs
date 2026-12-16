use super::{elements, sum, DeviceDraftError};
use crate::pretrained_draft::{weights, DraftAttention, DraftConfig};
use std::num::NonZeroUsize;

#[cfg(test)]
mod tests;

const MAX_VERIFY_ROWS: NonZeroUsize = NonZeroUsize::new(8).expect("8 is positive");

/// Bounds draft context and feature chunks; checkpoint blocks contain at most 8 rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftPolicy {
    context: NonZeroUsize,
    feature_chunk: NonZeroUsize,
    block_rows: NonZeroUsize,
}

impl DraftPolicy {
    /// Uses the widest block up to 8 rows within the checkpoint and requested context.
    ///
    /// The feature chunk has the same width. The requested context remains unchanged.
    pub fn default_for(
        config: &DraftConfig,
        context: NonZeroUsize,
    ) -> Result<Self, DeviceDraftError> {
        let rows = config.block_size().min(context).min(MAX_VERIFY_ROWS);
        Self::new(config, context, rows, rows)
    }

    pub fn new(
        config: &DraftConfig,
        context: NonZeroUsize,
        feature_chunk: NonZeroUsize,
        block_rows: NonZeroUsize,
    ) -> Result<Self, DeviceDraftError> {
        if context.get() > config.maximum_context() || feature_chunk > context {
            return Err(DeviceDraftError::Plan(
                "context or feature chunk exceeds its bound",
            ));
        }
        if block_rows > MAX_VERIFY_ROWS || block_rows > config.block_size() {
            return Err(DeviceDraftError::Plan(
                "block exceeds the checkpoint or verifier width",
            ));
        }
        if block_rows > context {
            return Err(DeviceDraftError::Plan("block exceeds the admitted context"));
        }
        Ok(Self {
            context,
            feature_chunk,
            block_rows,
        })
    }

    pub fn candidate_rows(self) -> usize {
        self.feature_chunk.get().max(self.block_rows.get())
    }

    pub const fn context(self) -> NonZeroUsize {
        self.context
    }

    pub const fn block_rows(self) -> NonZeroUsize {
        self.block_rows
    }

    pub const fn feature_chunk(self) -> NonZeroUsize {
        self.feature_chunk
    }

    /// Bounds retained feature rows and a disjoint pending append tail.
    pub fn feature_capacity(self, mode: DraftAttention) -> Result<usize, DeviceDraftError> {
        let context = self.context.get();
        match mode {
            DraftAttention::Full { .. } => Ok(context),
            DraftAttention::Sliding { .. } => {
                Ok(sum(&[mode.retained(context), self.candidate_rows()])?.min(context))
            }
        }
    }

    pub(super) fn validate_for(self, config: &DraftConfig) -> Result<(), DeviceDraftError> {
        Self::new(config, self.context, self.feature_chunk, self.block_rows).map(|_| ())
    }

    pub fn block(self, start: usize, rows: NonZeroUsize) -> Result<(), DeviceDraftError> {
        if rows > self.block_rows || sum(&[start, rows.get()])? > self.context.get() {
            return Err(DeviceDraftError::Plan(
                "block exceeds the admitted rows or context",
            ));
        }
        Ok(())
    }
}

/// Bounds draft allocations; target state and backend workspace remain explicit inputs.
#[derive(Debug, Clone, Copy)]
pub struct DraftMemoryPlan {
    pub source_weights: usize,
    pub resident_weights: usize,
    pub committed_features: usize,
    pub candidate_features: usize,
    pub activations: usize,
    pub block_inputs: usize,
    pub rotary: usize,
    pub upload_peak: usize,
}

impl DraftMemoryPlan {
    pub fn new(config: &DraftConfig, policy: DraftPolicy) -> Result<Self, DeviceDraftError> {
        policy.validate_for(config)?;
        let (source_weights, resident_weights) = weight_bytes(config)?;
        let dims = config.dimensions();
        let (committed_features, candidate_features) = feature_bytes(config, policy)?;
        let activations = activation_bytes(config, policy)?;
        let rotary = sum(&[elements(&[dims.head_dim / 2, 4])?, 4])?;
        Ok(Self {
            source_weights,
            resident_weights,
            committed_features,
            candidate_features,
            activations,
            block_inputs: elements(&[policy.block_rows.get(), sum(&[dims.hidden, 1])?, 4])?,
            rotary,
            upload_peak: upload_peak(config)?,
        })
    }

    pub fn resident_bytes(self) -> Result<usize, DeviceDraftError> {
        sum(&[
            self.resident_weights,
            self.committed_features,
            self.candidate_features,
            self.activations,
            self.block_inputs,
            self.rotary,
        ])
    }

    /// Includes already-admitted target bytes and the backend's checked workspace bound.
    pub fn combined_bytes(
        self,
        target_and_other_owned: usize,
        backend_workspace: usize,
        additional_target_candidates: usize,
    ) -> Result<usize, DeviceDraftError> {
        sum(&[
            target_and_other_owned,
            backend_workspace,
            additional_target_candidates,
            self.resident_bytes()?,
        ])
    }

    pub fn host_load_peak<T>(
        self,
        config: &DraftConfig,
        header_bytes: usize,
    ) -> Result<usize, DeviceDraftError> {
        sum(&[
            super::config_metadata_bytes(config)?,
            super::weights::DeviceWeights::<T>::metadata_bytes(config.dimensions().layers)?,
            super::weights::header_host_bound::<T>(config, header_bytes)?,
            self.upload_peak,
        ])
    }
}

fn feature_bytes(
    config: &DraftConfig,
    policy: DraftPolicy,
) -> Result<(usize, usize), DeviceDraftError> {
    let dims = config.dimensions();
    let kv_row = elements(&[2, dims.kv_heads, dims.head_dim, 4])?;
    let retained = config.attention().iter().try_fold(0_usize, |total, mode| {
        sum(&[total, policy.feature_capacity(*mode)?])
    })?;
    Ok((
        elements(&[retained, kv_row])?,
        elements(&[dims.layers, policy.candidate_rows(), kv_row])?,
    ))
}

pub(super) fn weight_bytes(config: &DraftConfig) -> Result<(usize, usize), DeviceDraftError> {
    let source = weights::required_decoded_bytes(config)? / 2;
    let dims = config.dimensions();
    let layer_norms = elements(&[2, sum(&[dims.hidden, dims.head_dim])?, dims.layers])?;
    let norms = sum(&[elements(&[2, dims.hidden])?, layer_norms])?;
    let resident = sum(&[source, elements(&[norms, 2])?])?;
    Ok((source, resident))
}

fn activation_bytes(config: &DraftConfig, policy: DraftPolicy) -> Result<usize, DeviceDraftError> {
    let noise = noise_row_elements(config)?;
    let feature = feature_row_elements(config)?;
    let values = sum(&[
        elements(&[policy.block_rows.get(), noise])?,
        elements(&[policy.candidate_rows(), feature])?,
    ])?;
    sum(&[
        elements(&[values, 4])?,
        super::forward::dflash2::scratch_bytes(config, policy.block_rows.get())?,
        super::selector::scratch_bytes(config, policy.block_rows.get())?,
    ])
}

fn noise_row_elements(config: &DraftConfig) -> Result<usize, DeviceDraftError> {
    let dims = config.dimensions();
    sum(&[
        elements(&[4, dims.hidden])?,
        elements(&[3, dims.heads, dims.head_dim])?,
        elements(&[3, dims.kv_heads, dims.head_dim])?,
        elements(&[3, dims.feed_forward])?,
        dims.vocabulary,
    ])
}

fn feature_row_elements(config: &DraftConfig) -> Result<usize, DeviceDraftError> {
    let dims = config.dimensions();
    sum(&[
        elements(&[config.feature_layers().len(), dims.hidden])?,
        elements(&[2, dims.hidden])?,
        elements(&[dims.kv_heads, dims.head_dim])?,
    ])
}

fn upload_peak(config: &DraftConfig) -> Result<usize, DeviceDraftError> {
    weights::tensor_shapes(config).try_fold(0, |peak, (_, shape)| {
        // Norm upload can retain source bytes, expanded bytes, and a backend FP32 copy.
        let width = if shape.len() == 1 { 10 } else { 2 };
        Ok(peak.max(elements(&[elements(&shape)?, width])?))
    })
}
