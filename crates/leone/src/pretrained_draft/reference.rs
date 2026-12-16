//! Evaluates draft blocks as an independent scalar CPU oracle.
//!
//! Host slices and caches here do not implement backend memory admission.
//! Production draft execution requires backend buffers and sequence transactions.

mod attention;
mod math;
mod selector;

use super::state::LayerCache;
pub use super::state::{DraftCache, DraftRound, TargetFeatures, TargetLayerOutput};
use super::{finite, product, zeros, DraftConfig, DraftError, DraftWeights};
use crate::{Distribution, Sampler, SamplerRng};
use std::num::NonZeroUsize;
use std::sync::Arc;

/// Borrowed target token embeddings and full-vocabulary output weights.
#[derive(Clone, Copy)]
pub struct SharedTargetWeights<'a> {
    hidden: usize,
    vocabulary: usize,
    embedding: &'a [f32],
    output: &'a [f32],
}

impl<'a> SharedTargetWeights<'a> {
    /// Checks two target matrices in `[vocabulary][hidden]` row-major order.
    ///
    /// The caller binds both matrices to the target used for feature capture.
    pub fn new(
        config: &DraftConfig,
        embedding: &'a [f32],
        output: &'a [f32],
    ) -> Result<Self, DraftError> {
        let dims = config.dimensions;
        let length = product(&[dims.vocabulary, dims.hidden])?;
        if embedding.len() != length || output.len() != length {
            return Err(DraftError::Input(
                "target embedding or output head has the wrong shape",
            ));
        }
        finite(embedding)?;
        finite(output)?;
        Ok(Self {
            hidden: dims.hidden,
            vocabulary: dims.vocabulary,
            embedding,
            output,
        })
    }
}

/// An anchor token followed by a bounded number of mask tokens.
pub struct DraftInput<'a> {
    pub target: SharedTargetWeights<'a>,
    pub anchor: u32,
    pub block_size: NonZeroUsize,
}

/// Proposal tokens and the exact full-vocabulary distributions that sampled them.
#[derive(Debug)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    pub distributions: Vec<Distribution>,
}

/// A scalar FP32 reference for DFlash and DFlash2 checkpoint execution.
#[derive(Debug)]
pub struct CpuDraftModel {
    config: DraftConfig,
    weights: DraftWeights,
    identity: Arc<()>,
}

impl CpuDraftModel {
    /// Binds validated weights to their exact configuration.
    pub fn new(config: DraftConfig, weights: DraftWeights) -> Result<Self, DraftError> {
        let weights = DraftWeights::from_tensors(&config, weights.tensors)?;
        Ok(Self {
            config,
            weights,
            identity: Arc::new(()),
        })
    }

    pub fn config(&self) -> &DraftConfig {
        &self.config
    }

    /// Creates an empty sequence cache with an explicit absolute position bound.
    pub fn cache(&self, capacity: NonZeroUsize) -> Result<DraftCache, DraftError> {
        if capacity.get() > self.config.max_context {
            return Err(DraftError::ContextCapacity);
        }
        Ok(DraftCache {
            model_identity: self.identity.clone(),
            identity: Arc::new(()),
            revision: 0,
            position: 0,
            capacity: capacity.get(),
            layers: (0..self.config.dimensions.layers)
                .map(|_| LayerCache::default())
                .collect(),
        })
    }

    /// Evaluates the full draft block without changing committed cache state.
    ///
    /// Target features end immediately before the anchor. Every layer attends
    /// to target-feature KV and block KV. Only target-feature KV survives commit.
    pub fn forward(
        &self,
        cache: &DraftCache,
        features: &TargetFeatures,
        input: DraftInput<'_>,
    ) -> Result<DraftRound, DraftError> {
        let position = self.validate_input(cache, features, &input)?;
        let projected = math::linear(&features.values, self.weights.get("fc.weight"))?;
        let projected = math::rms(
            &projected,
            &self.weights.get("hidden_norm.weight").values,
            self.config.epsilon,
        )?;
        let mut hidden = self.embeddings(&input)?;
        let mut layers = Vec::with_capacity(cache.layers.len());
        for (index, previous) in cache.layers.iter().enumerate() {
            let (next, retained) =
                self.forward_layer(index, &hidden, &projected, features.start, previous)?;
            hidden = next;
            layers.push(retained);
        }
        let (hidden, logits) = self.output_head(&hidden, input.target)?;
        let revision = cache.revision.checked_add(1).ok_or(DraftError::Overflow)?;
        Ok(DraftRound {
            base_revision: cache.revision,
            cache: DraftCache {
                model_identity: cache.model_identity.clone(),
                identity: cache.identity.clone(),
                revision,
                position,
                capacity: cache.capacity,
                layers,
            },
            anchor: input.anchor,
            rows: input.block_size.get(),
            hidden,
            logits,
            projected_context: projected,
        })
    }

    fn output_head(
        &self,
        hidden: &[f32],
        target: SharedTargetWeights<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>), DraftError> {
        let hidden = math::rms(
            hidden,
            &self.weights.get("norm.weight").values,
            self.config.epsilon,
        )?;
        let logits = math::linear_values(&hidden, target.output, target.vocabulary, target.hidden)?;
        finite(&logits)?;
        Ok((hidden, logits))
    }

    /// Samples every proposal row and retains its actual conditional distribution.
    ///
    /// DFlash uses the supplied sampler. DFlash2 uses its learned top-k selector
    /// and the supplied temperature. Its selector ignores sampler truncations.
    pub fn propose(
        &self,
        round: &DraftRound,
        sampler: &Sampler,
        rng: SamplerRng,
    ) -> Result<DraftProposal, DraftError> {
        if !Arc::ptr_eq(&self.identity, &round.cache.model_identity) {
            return Err(DraftError::CacheIdentity);
        }
        selector::propose(&self.config, &self.weights, round, sampler, rng)
    }

    /// Returns one proposal row conditioned on its predecessor token.
    ///
    /// Proposal index zero is the first mask row. DFlash ignores the predecessor.
    pub fn proposal_distribution(
        &self,
        round: &DraftRound,
        index: usize,
        predecessor: u32,
        sampler: &Sampler,
    ) -> Result<Distribution, DraftError> {
        if !Arc::ptr_eq(&self.identity, &round.cache.model_identity) {
            return Err(DraftError::CacheIdentity);
        }
        let row = index.checked_add(1).ok_or(DraftError::Overflow)?;
        let dims = self.config.dimensions;
        if row >= round.rows || predecessor as usize >= dims.vocabulary {
            return Err(DraftError::Input(
                "proposal row or predecessor token is out of range",
            ));
        }
        sampler.validate()?;
        selector::proposal_distribution(
            &self.config,
            &self.weights,
            &round.hidden[row * dims.hidden..(row + 1) * dims.hidden],
            &round.logits[row * dims.vocabulary..(row + 1) * dims.vocabulary],
            predecessor,
            sampler,
        )
    }

    fn validate_input(
        &self,
        cache: &DraftCache,
        features: &TargetFeatures,
        input: &DraftInput<'_>,
    ) -> Result<usize, DraftError> {
        if !Arc::ptr_eq(&self.identity, &cache.model_identity) {
            return Err(DraftError::CacheIdentity);
        }
        let dims = self.config.dimensions;
        if features.start != cache.position
            || features.hidden != dims.hidden
            || features.layer_ids != self.config.feature_layers
        {
            return Err(DraftError::Input(
                "target features do not continue the committed draft cache",
            ));
        }
        validate_target(dims.hidden, dims.vocabulary, input)?;
        if input.block_size > self.config.block_size {
            return Err(DraftError::Input(
                "draft block exceeds the checkpoint block size",
            ));
        }
        let position = features
            .start
            .checked_add(features.rows)
            .ok_or(DraftError::Overflow)?;
        let end = position
            .checked_add(input.block_size.get())
            .ok_or(DraftError::Overflow)?;
        if end > cache.capacity {
            return Err(DraftError::ContextCapacity);
        }
        Ok(position)
    }

    fn embeddings(&self, input: &DraftInput<'_>) -> Result<Vec<f32>, DraftError> {
        let width = self.config.dimensions.hidden;
        let mut values = zeros(product(&[input.block_size.get(), width])?)?;
        for (row, output) in values.chunks_exact_mut(width).enumerate() {
            let token = if row == 0 {
                input.anchor
            } else {
                self.config.mask_token
            } as usize;
            output.copy_from_slice(&input.target.embedding[token * width..(token + 1) * width]);
        }
        Ok(values)
    }

    fn forward_layer(
        &self,
        layer: usize,
        hidden: &[f32],
        context: &[f32],
        start: usize,
        cache: &LayerCache,
    ) -> Result<(Vec<f32>, LayerCache), DraftError> {
        let prefix = format!("layers.{layer}");
        let normalized = math::rms(
            hidden,
            &self
                .weights
                .get(&format!("{prefix}.input_layernorm.weight"))
                .values,
            self.config.epsilon,
        )?;
        let (queries, kernel) = math::prepare_conv(
            &self.config,
            &self.weights,
            &format!("{prefix}.attention_conv"),
            &normalized,
        )?;
        let (attended, retained) = attention::forward(attention::Input {
            config: &self.config,
            weights: &self.weights,
            layer,
            hidden: &queries,
            context,
            start,
            cache,
        })?;
        let attended = math::finish_conv(
            &self.config,
            &self.weights,
            &format!("{prefix}.attention_conv"),
            &attended,
            kernel.as_deref(),
        )?;
        let hidden = math::add(hidden, &attended)?;
        let output = self.mlp_layer(&prefix, &hidden)?;
        Ok((output, retained))
    }

    fn mlp_layer(&self, prefix: &str, hidden: &[f32]) -> Result<Vec<f32>, DraftError> {
        let normalized = math::rms(
            hidden,
            &self
                .weights
                .get(&format!("{prefix}.post_attention_layernorm.weight"))
                .values,
            self.config.epsilon,
        )?;
        let (input, kernel) = math::prepare_conv(
            &self.config,
            &self.weights,
            &format!("{prefix}.mlp_conv"),
            &normalized,
        )?;
        let output = math::mlp(&self.weights, prefix, &input)?;
        let output = math::finish_conv(
            &self.config,
            &self.weights,
            &format!("{prefix}.mlp_conv"),
            &output,
            kernel.as_deref(),
        )?;
        math::add(hidden, &output)
    }
}

fn validate_target(
    hidden: usize,
    vocabulary: usize,
    input: &DraftInput<'_>,
) -> Result<(), DraftError> {
    if input.target.hidden != hidden || input.target.vocabulary != vocabulary {
        return Err(DraftError::Input(
            "shared target dimensions differ from the draft",
        ));
    }
    if input.anchor as usize >= vocabulary {
        return Err(DraftError::Input(
            "anchor token is outside the target vocabulary",
        ));
    }
    Ok(())
}
