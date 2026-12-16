use super::{finite, product, zeros, DraftConfig, DraftError};
use std::num::NonZeroUsize;
use std::sync::Arc;

/// One target decoder layer's post-residual output in token-major order.
pub struct TargetLayerOutput<'a> {
    pub layer_id: usize,
    pub values: &'a [f32],
}

/// Concatenated target decoder outputs for consecutive committed positions.
#[derive(Debug)]
pub struct TargetFeatures {
    pub(super) start: usize,
    pub(super) rows: usize,
    pub(super) hidden: usize,
    pub(super) layer_ids: Vec<usize>,
    pub(super) values: Vec<f32>,
}

impl TargetFeatures {
    /// Captures outputs in the configuration's feature-layer order.
    ///
    /// Layer IDs are zero-based decoder indices. A Transformers hidden-state
    /// tuple stores each output at `layer_id + 1`.
    pub fn capture(
        config: &DraftConfig,
        start: usize,
        rows: NonZeroUsize,
        layers: &[TargetLayerOutput<'_>],
    ) -> Result<Self, DraftError> {
        let end = start.checked_add(rows.get()).ok_or(DraftError::Overflow)?;
        if end > config.max_context {
            return Err(DraftError::ContextCapacity);
        }
        let hidden = config.dimensions.hidden;
        validate_captures(config, rows.get(), layers)?;
        let values = concatenate_captures(layers, hidden, rows.get())?;
        Ok(Self {
            start,
            rows: rows.get(),
            hidden,
            layer_ids: config.feature_layers.clone(),
            values,
        })
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub const fn start_position(&self) -> usize {
        self.start
    }
    pub const fn rows(&self) -> usize {
        self.rows
    }
}

fn validate_captures(
    config: &DraftConfig,
    rows: usize,
    layers: &[TargetLayerOutput<'_>],
) -> Result<(), DraftError> {
    let row_values = product(&[rows, config.dimensions.hidden])?;
    if layers.len() != config.feature_layers.len() {
        return Err(DraftError::Input(
            "feature layer count differs from the checkpoint",
        ));
    }
    for (capture, expected) in layers.iter().zip(&config.feature_layers) {
        if capture.layer_id != *expected || capture.values.len() != row_values {
            return Err(DraftError::Input(
                "feature layer ID or output shape differs from the checkpoint",
            ));
        }
        finite(capture.values)?;
    }
    Ok(())
}

fn concatenate_captures(
    layers: &[TargetLayerOutput<'_>],
    hidden: usize,
    rows: usize,
) -> Result<Vec<f32>, DraftError> {
    let mut values = zeros(product(&[rows, hidden, layers.len()])?)?;
    for (feature, capture) in layers.iter().enumerate() {
        for row in 0..rows {
            let offset = (row * layers.len() + feature) * hidden;
            values[offset..offset + hidden]
                .copy_from_slice(&capture.values[row * hidden..(row + 1) * hidden]);
        }
    }
    Ok(values)
}

#[derive(Debug, Default)]
pub(super) struct LayerCache {
    pub start: usize,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

/// Target-feature KV retained between draft blocks.
#[derive(Debug)]
pub struct DraftCache {
    pub(super) model_identity: Arc<()>,
    pub(super) identity: Arc<()>,
    pub(super) revision: u64,
    pub(super) position: usize,
    pub(super) capacity: usize,
    pub(super) layers: Vec<LayerCache>,
}

impl DraftCache {
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Returns one layer's retained keys and values with their first position.
    pub fn layer(&self, index: usize) -> Result<(usize, &[f32], &[f32]), DraftError> {
        let layer = self
            .layers
            .get(index)
            .ok_or(DraftError::Input("draft cache layer is out of range"))?;
        Ok((layer.start, &layer.keys, &layer.values))
    }

    /// Publishes target-feature KV after the owning target transaction commits.
    ///
    /// Noise-token KV is absent. A stale round leaves the cache unchanged.
    pub fn commit(&mut self, round: DraftRound) -> Result<(), DraftError> {
        if !Arc::ptr_eq(&self.identity, &round.cache.identity)
            || self.revision != round.base_revision
        {
            return Err(DraftError::CacheIdentity);
        }
        *self = round.cache;
        Ok(())
    }
}

/// A complete draft block and staged target-feature cache.
#[derive(Debug)]
pub struct DraftRound {
    pub(super) base_revision: u64,
    pub(super) cache: DraftCache,
    pub(super) anchor: u32,
    pub(super) rows: usize,
    pub(super) hidden: Vec<f32>,
    pub(super) logits: Vec<f32>,
    pub(super) projected_context: Vec<f32>,
}

impl DraftRound {
    /// Returns all block rows, including the anchor row, in token-major order.
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }
    /// Returns full-vocabulary logits for every block row, including the anchor.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
    pub fn projected_context(&self) -> &[f32] {
        &self.projected_context
    }
    pub fn staged_cache(&self) -> &DraftCache {
        &self.cache
    }
    pub const fn block_size(&self) -> usize {
        self.rows
    }
}
