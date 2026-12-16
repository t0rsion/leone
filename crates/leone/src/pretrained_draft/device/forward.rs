pub(super) mod dflash2;

use super::features::{project_kv, FeatureKv, FeatureProjection};
use super::memory::DraftPolicy;
use super::weights::{DeviceWeights, FeedForwardWeights, LayerWeights};
use super::{allocate_f32, DeviceDraftError};
use crate::backend::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DraftConvPhase,
    DraftExecutionPlan, DraftRotaryBatch, F32RowCopy, FeatureKvView,
};
use crate::pretrained_draft::{DraftArchitecture, DraftAttention, DraftConfig};
use crate::{Backend, MemoryClass, VectorShape};
use std::num::NonZeroUsize;

/// Owns exact-size block scratch admitted before draft execution.
#[derive(Debug)]
pub(crate) struct BlockScratch<T> {
    hidden: T,
    pub normalized: T,
    residual: T,
    update: T,
    query_raw: T,
    query: T,
    attention: T,
    key_raw: T,
    noise: FeatureKv<T>,
    gate: T,
    up: T,
    activated: T,
    convolution: Option<dflash2::ConvolutionScratch<T>>,
    pub logits: T,
    rows: usize,
    policy: DraftPolicy,
}

impl<T> BlockScratch<T> {
    pub fn new<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        policy: DraftPolicy,
        rows: usize,
        plan: &DraftExecutionPlan<T>,
    ) -> Result<Self, DeviceDraftError> {
        let checked_rows =
            NonZeroUsize::new(rows).ok_or(DeviceDraftError::Plan("block rows must be positive"))?;
        policy.block(0, checked_rows)?;
        plan.validate_rows(rows)?;
        Self::allocate(backend, config, policy, rows)
    }

    fn allocate<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        policy: DraftPolicy,
        rows: usize,
    ) -> Result<Self, DeviceDraftError> {
        let convolution = dflash2::ConvolutionScratch::new(backend, config, rows)?;
        let dims = config.dimensions();
        let mut allocate = |width| allocate_f32(backend, &[rows, width], MemoryClass::Activation);
        let [hidden, normalized, residual, update] = allocate_four(&mut allocate, dims.hidden)?;
        let [query_raw, query, attention] =
            allocate_three(&mut allocate, dims.heads * dims.head_dim)?;
        let [key_raw, keys, values] = allocate_three(&mut allocate, dims.kv_heads * dims.head_dim)?;
        let [gate, up, activated] = allocate_three(&mut allocate, dims.feed_forward)?;
        let logits = allocate(dims.vocabulary)?;
        Ok(Self {
            hidden,
            normalized,
            residual,
            update,
            query_raw,
            query,
            attention,
            key_raw,
            noise: FeatureKv { keys, values },
            gate,
            up,
            activated,
            convolution,
            logits,
            rows,
            policy,
        })
    }

    /// Evaluates draft hidden rows against immutable committed target-feature KV.
    ///
    /// The caller supplies anchor/mask embeddings and owns the completion boundary.
    pub fn forward<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        weights: &DeviceWeights<T>,
        plan: &DraftExecutionPlan<T>,
        input: BlockInput<'_, T>,
    ) -> Result<(), DeviceDraftError> {
        validate(
            config,
            weights,
            self.rows,
            &input,
            self.convolution.is_some(),
        )?;
        self.policy.block(
            input.start,
            NonZeroUsize::new(self.rows).expect("checked block rows"),
        )?;
        let hidden = config.dimensions().hidden;
        backend.copy_f32_rows(
            input.embeddings,
            &mut self.hidden,
            F32RowCopy::new(self.rows, hidden, 0, hidden, 0, hidden)?,
        )?;
        for (index, features) in input.features.iter().copied().enumerate() {
            self.layer(
                backend,
                config,
                plan,
                &weights.layers[index],
                LayerInput {
                    features,
                    start: input.start,
                    mode: config.attention()[index],
                },
            )?;
        }
        backend.prefill_rms_norm(
            &self.hidden,
            &weights.output_norm,
            &mut self.normalized,
            VectorShape::new(self.rows, hidden)?,
            config.epsilon,
        )?;
        Ok(())
    }

    fn layer<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        plan: &DraftExecutionPlan<T>,
        weights: &LayerWeights<T>,
        input: LayerInput<'_, T>,
    ) -> Result<(), DeviceDraftError> {
        self.attention_update(backend, config, plan, weights, input)?;
        backend.residual_add(&self.hidden, &self.update, &mut self.residual)?;
        self.mlp_update(backend, config, plan, weights)?;
        backend.residual_add(&self.residual, &self.update, &mut self.hidden)?;
        Ok(())
    }

    fn attention_update<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        plan: &DraftExecutionPlan<T>,
        weights: &LayerWeights<T>,
        input: LayerInput<'_, T>,
    ) -> Result<(), DeviceDraftError> {
        let shape = VectorShape::new(self.rows, config.dimensions().hidden)?;
        backend.prefill_rms_norm(
            &self.hidden,
            &weights.input_norm,
            &mut self.normalized,
            shape,
            config.epsilon,
        )?;
        let convolution = weights.convolution.as_ref().map(|pair| &pair[0]);
        dflash2::convolve(
            backend,
            plan,
            &mut self.convolution,
            convolution,
            &mut self.normalized,
            DraftConvPhase::Prepare,
        )?;
        self.project_attention(backend, config, plan, weights, input.start)?;
        self.attend(backend, config, plan, weights, input)?;
        dflash2::convolve(
            backend,
            plan,
            &mut self.convolution,
            convolution,
            &mut self.update,
            DraftConvPhase::Finish,
        )
    }

    fn mlp_update<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        plan: &DraftExecutionPlan<T>,
        weights: &LayerWeights<T>,
    ) -> Result<(), DeviceDraftError> {
        let shape = VectorShape::new(self.rows, config.dimensions().hidden)?;
        backend.prefill_rms_norm(
            &self.residual,
            &weights.post_attention_norm,
            &mut self.normalized,
            shape,
            config.epsilon,
        )?;
        let convolution = weights.convolution.as_ref().map(|pair| &pair[1]);
        dflash2::convolve(
            backend,
            plan,
            &mut self.convolution,
            convolution,
            &mut self.normalized,
            DraftConvPhase::Prepare,
        )?;
        self.feed_forward(backend, plan, &weights.feed_forward)?;
        dflash2::convolve(
            backend,
            plan,
            &mut self.convolution,
            convolution,
            &mut self.update,
            DraftConvPhase::Finish,
        )
    }

    fn project_attention<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        plan: &DraftExecutionPlan<T>,
        weights: &LayerWeights<T>,
        start: usize,
    ) -> Result<(), DeviceDraftError> {
        let dims = config.dimensions();
        let query = &weights.attention.query;
        backend.dense_project(
            plan,
            &query.buffer,
            &self.normalized,
            &mut self.query_raw,
            query.projection(self.rows)?,
        )?;
        backend.prefill_rms_norm(
            &self.query_raw,
            &weights.attention.query_norm,
            &mut self.query,
            VectorShape::new(self.rows * dims.heads, dims.head_dim)?,
            config.epsilon,
        )?;
        backend.draft_rope(
            &mut self.query,
            plan,
            DraftRotaryBatch::new(plan.spec(), self.rows, dims.heads, start)?,
        )?;
        project_kv(
            backend,
            config,
            plan,
            &weights.attention,
            FeatureProjection {
                input: &self.normalized,
                key_scratch: &mut self.key_raw,
                destination: &mut self.noise,
                start,
                rows: self.rows,
            },
        )
    }

    fn attend<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        plan: &DraftExecutionPlan<T>,
        weights: &LayerWeights<T>,
        input: LayerInput<'_, T>,
    ) -> Result<(), DeviceDraftError> {
        let dims = config.dimensions();
        let shape = BlockAttentionShape::new(
            dims.heads,
            dims.kv_heads,
            dims.head_dim,
            input.start,
            self.rows,
            mask(input.mode),
        )?;
        backend.block_attention(
            plan,
            BlockAttentionInputs {
                query: &self.query,
                features: input.features,
                noise_keys: &self.noise.keys,
                noise_values: &self.noise.values,
            },
            &mut self.attention,
            shape,
        )?;
        let output = &weights.attention.output;
        backend.dense_project(
            plan,
            &output.buffer,
            &self.attention,
            &mut self.update,
            output.projection(self.rows)?,
        )?;
        Ok(())
    }

    fn feed_forward<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        plan: &DraftExecutionPlan<T>,
        weights: &FeedForwardWeights<T>,
    ) -> Result<(), DeviceDraftError> {
        backend.dense_project(
            plan,
            &weights.gate.buffer,
            &self.normalized,
            &mut self.gate,
            weights.gate.projection(self.rows)?,
        )?;
        backend.dense_project(
            plan,
            &weights.up.buffer,
            &self.normalized,
            &mut self.up,
            weights.up.projection(self.rows)?,
        )?;
        backend.swiglu(&self.gate, &self.up, &mut self.activated)?;
        backend.dense_project(
            plan,
            &weights.down.buffer,
            &self.activated,
            &mut self.update,
            weights.down.projection(self.rows)?,
        )?;
        Ok(())
    }
}

pub(crate) struct BlockInput<'a, T> {
    pub embeddings: &'a T,
    pub features: &'a [FeatureKvView<'a, T>],
    pub start: usize,
}

struct LayerInput<'a, T> {
    features: FeatureKvView<'a, T>,
    start: usize,
    mode: DraftAttention,
}

fn validate<T>(
    config: &DraftConfig,
    weights: &DeviceWeights<T>,
    rows: usize,
    input: &BlockInput<'_, T>,
    convolution: bool,
) -> Result<(), DeviceDraftError> {
    let expected = matches!(config.architecture(), DraftArchitecture::DFlash2(_));
    if convolution != expected
        || weights
            .layers
            .iter()
            .any(|layer| layer.convolution.is_some() != expected)
    {
        return Err(DeviceDraftError::Plan(
            "convolution weights differ from the admitted block architecture",
        ));
    }
    if input.features.len() != config.dimensions().layers
        || weights.layers.len() != input.features.len()
    {
        return Err(DeviceDraftError::Plan(
            "feature KV does not cover every draft layer",
        ));
    }
    if rows > config.block_size().get() {
        return Err(DeviceDraftError::Plan("block exceeds the checkpoint width"));
    }
    Ok(())
}

fn mask(mode: DraftAttention) -> BlockAttentionMask {
    match mode {
        DraftAttention::Full { causal } => BlockAttentionMask::Full { causal },
        DraftAttention::Sliding { causal, window } => {
            BlockAttentionMask::Sliding { causal, window }
        }
    }
}

fn allocate_three<T>(
    allocate: &mut impl FnMut(usize) -> Result<T, DeviceDraftError>,
    width: usize,
) -> Result<[T; 3], DeviceDraftError> {
    Ok([allocate(width)?, allocate(width)?, allocate(width)?])
}

fn allocate_four<T>(
    allocate: &mut impl FnMut(usize) -> Result<T, DeviceDraftError>,
    width: usize,
) -> Result<[T; 4], DeviceDraftError> {
    Ok([
        allocate(width)?,
        allocate(width)?,
        allocate(width)?,
        allocate(width)?,
    ])
}
