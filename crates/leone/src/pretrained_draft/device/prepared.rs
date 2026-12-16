mod admission;
#[cfg(any(test, feature = "draft-fixtures"))]
mod fixtures;
#[cfg(test)]
mod tests;

use super::binding::{bind_weights, TargetIdentity};
use super::features::FeatureBatchSpec;
use super::forward::{BlockInput, BlockScratch};
use super::selector::{DraftSelectorRow, SelectorScratch};
use super::weights::{self, DeviceWeights};
use super::{
    allocate_f32, DeviceDraftError, DeviceLoadLimits, DraftFeatureIdentity, DraftMemoryPlan,
    DraftPolicy, FeatureBatch, FeatureRows, TargetBinding,
};
use crate::backend::{DraftExecutionPlan, DraftExecutionSpec, FeatureKvView};
use crate::model::QuantWeight;
use crate::pretrained_draft::{DraftArchitecture, DraftConfig};
use crate::{Backend, BufferLayout, HostStaging, LoadedModel, MemoryAllocation, MemoryClass};
use std::io::{Read, Seek};

/// Supplies checked drafter limits and explicit additional target and backend bytes.
#[derive(Debug, Clone, Copy)]
pub struct DraftPreparation {
    pub policy: DraftPolicy,
    pub limits: DeviceLoadLimits,
    pub additional_device_bytes: usize,
    pub additional_host_bytes: usize,
}

/// Owns trained draft weights and an independent execution plan.
///
/// Target weights remain borrowed during execution. The caller owns feature publication,
/// sampling, target verification, and synchronization.
#[derive(Debug)]
pub struct PreparedDraft<B: Backend> {
    config: DraftConfig,
    weights: DeviceWeights<B::Buffer>,
    plan: DraftExecutionPlan<B::Buffer>,
    policy: DraftPolicy,
    identity: TargetIdentity,
    feature_identity: DraftFeatureIdentity,
    _config_metadata: MemoryAllocation,
    _metadata: MemoryAllocation,
}

/// Borrows the embedding and output head of the verified paired target.
#[derive(Debug)]
pub struct CheckedTarget<'a, B: Backend> {
    embedding: &'a QuantWeight<B>,
    output: &'a QuantWeight<B>,
    identity: TargetIdentity,
}

/// Owns one exact-width admitted block and its anchor/mask input buffers.
#[derive(Debug)]
pub struct DraftBlockScratch<T> {
    block: BlockScratch<T>,
    embeddings: T,
    tokens: T,
    selector: Option<SelectorScratch<T>>,
    rows: usize,
    forward_queued: bool,
    feature_identity: DraftFeatureIdentity,
    _metadata: MemoryAllocation,
}

/// Supplies immutable committed target-feature KV and one anchor token.
#[derive(Debug)]
pub struct DraftBlockInput<'a, T> {
    pub features: &'a [FeatureKvView<'a, T>],
    pub anchor: u32,
    pub start: usize,
}

/// Copies selected post-FFN residual rows into an admitted feature batch.
#[derive(Debug)]
pub struct DraftFeatureCapture<'a, T> {
    config: &'a DraftConfig,
    identity: DraftFeatureIdentity,
    batch: &'a mut FeatureBatch<T>,
}

impl<B: Backend> PreparedDraft<B> {
    /// Loads one checked checkpoint after joint target and drafter memory preflight.
    ///
    /// The target must come from `LoadedModel::load_verified_with_host_staging`.
    /// Actual buffers remain charged to the backend and host ledgers.
    pub fn load<R: Read + Seek>(
        backend: &mut B,
        binding: TargetBinding<'_, B>,
        reader: &mut R,
        preparation: DraftPreparation,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        validate_backend(backend, &binding)?;
        if preparation.policy.context().get() > binding.target_context {
            return Err(DeviceDraftError::Plan(
                "draft context exceeds the loaded target context",
            ));
        }
        admission::check::<B>(backend, &binding, preparation, staging)?;
        let metadata = staging.allocate(std::mem::size_of::<Self>() as u64)?;
        let plan = prepare_execution(backend, &binding.config, preparation.policy)?;
        prepare_head(backend, binding.output, preparation.policy)?;
        let weights = weights::load(
            backend,
            &binding.config,
            reader,
            preparation.limits,
            binding.feature_identity.checkpoint_sha256(),
            staging,
        )?;
        Ok(Self {
            config: binding.config,
            weights,
            plan,
            policy: preparation.policy,
            identity: binding.identity,
            feature_identity: binding.feature_identity,
            _config_metadata: binding.metadata,
            _metadata: metadata,
        })
    }

    pub const fn config(&self) -> &DraftConfig {
        &self.config
    }

    pub const fn policy(&self) -> DraftPolicy {
        self.policy
    }

    pub const fn feature_identity(&self) -> DraftFeatureIdentity {
        self.feature_identity
    }

    pub fn memory_plan(&self) -> Result<DraftMemoryPlan, DeviceDraftError> {
        DraftMemoryPlan::new(&self.config, self.policy)
    }

    /// Borrows only a target whose sealed artifact identity matches preparation.
    pub fn bind_target<'a>(
        &self,
        target: &'a LoadedModel<B>,
    ) -> Result<CheckedTarget<'a, B>, DeviceDraftError> {
        let identity = TargetIdentity::from_model(target)?;
        self.check_target(identity)?;
        let (embedding, output) = bind_weights(&target.weights, &self.config)?;
        Ok(CheckedTarget {
            embedding,
            output,
            identity,
        })
    }

    pub fn prepare_features(
        &self,
        backend: &mut B,
        start: usize,
        rows: usize,
        staging: &HostStaging,
    ) -> Result<FeatureBatch<B::Buffer>, DeviceDraftError> {
        self.check_owner(backend)?;
        FeatureBatch::new(
            backend,
            &self.config,
            self.policy,
            FeatureBatchSpec {
                start,
                rows,
                identity: self.feature_identity,
            },
            &self.plan,
            staging,
        )
    }

    pub fn capture<'a>(
        &'a self,
        batch: &'a mut FeatureBatch<B::Buffer>,
    ) -> DraftFeatureCapture<'a, B::Buffer> {
        DraftFeatureCapture {
            config: &self.config,
            identity: self.feature_identity,
            batch,
        }
    }

    /// Queues feature projection; the target transaction owns completion and publication.
    pub fn project_features(
        &self,
        backend: &mut B,
        mut batch: FeatureBatch<B::Buffer>,
    ) -> Result<FeatureRows<B::Buffer>, DeviceDraftError> {
        self.check_owner(backend)?;
        batch.check_identity(self.feature_identity)?;
        backend.validate_buffer_owner(&batch.raw)?;
        batch.project(backend, &self.config, &self.weights, &self.plan)?;
        batch.into_rows()
    }

    pub fn prepare_block(
        &self,
        backend: &mut B,
        target: &CheckedTarget<'_, B>,
        rows: usize,
        staging: &HostStaging,
    ) -> Result<DraftBlockScratch<B::Buffer>, DeviceDraftError> {
        self.check_owner(backend)?;
        check_target_owner(backend, target)?;
        self.check_target(target.identity)?;
        self.allocate_prepared_block(backend, rows, staging)
    }

    fn allocate_prepared_block(
        &self,
        backend: &mut B,
        rows: usize,
        staging: &HostStaging,
    ) -> Result<DraftBlockScratch<B::Buffer>, DeviceDraftError> {
        let metadata =
            staging.allocate(std::mem::size_of::<DraftBlockScratch<B::Buffer>>() as u64)?;
        let block = self.allocate_block(backend, rows)?;
        let embeddings = allocate_f32(
            backend,
            &[rows, self.config.dimensions().hidden],
            MemoryClass::Activation,
        )?;
        let tokens =
            backend.allocate_classified(BufferLayout::u32(rows)?, MemoryClass::Activation)?;
        let selector = match self.config.architecture() {
            DraftArchitecture::DFlash => None,
            DraftArchitecture::DFlash2(_) => Some(SelectorScratch::new(
                backend,
                &self.config,
                rows,
                &self.plan,
            )?),
        };
        Ok(DraftBlockScratch {
            block,
            embeddings,
            tokens,
            selector,
            rows,
            forward_queued: false,
            feature_identity: self.feature_identity,
            _metadata: metadata,
        })
    }

    /// Queues a draft block and the borrowed target head, returning full-vocabulary logits.
    ///
    /// Row zero is the anchor row. Proposal tokens use rows one through `rows - 1`.
    /// The caller samples from the actual transformed distribution and retains that law as q.
    pub fn block_logits<'a>(
        &self,
        backend: &mut B,
        target: &CheckedTarget<'_, B>,
        scratch: &'a mut DraftBlockScratch<B::Buffer>,
        input: DraftBlockInput<'_, B::Buffer>,
    ) -> Result<&'a B::Buffer, DeviceDraftError> {
        scratch.forward_queued = false;
        if let Some(selector) = &mut scratch.selector {
            selector.invalidate();
        }
        self.check_block(target, scratch, &input)?;
        self.check_block_owners(backend, target, scratch, &input)?;
        let mut tokens = [self.config.mask_token(); 8];
        tokens[0] = input.anchor;
        backend.write_u32(&mut scratch.tokens, &tokens[..scratch.rows])?;
        backend.embed_gather_batch(
            &target.embedding.buffer,
            &scratch.tokens,
            &mut scratch.embeddings,
            target.embedding.shape,
            scratch.rows,
        )?;
        self.forward_hidden(
            backend,
            &mut scratch.block,
            BlockInput {
                embeddings: &scratch.embeddings,
                features: input.features,
                start: input.start,
            },
        )?;
        backend.gemm_rows(
            &target.output.buffer,
            &scratch.block.normalized,
            &mut scratch.block.logits,
            target.output.shape,
            scratch.rows,
        )?;
        self.prepare_selector(backend, scratch)?;
        scratch.forward_queued = true;
        Ok(&scratch.block.logits)
    }

    /// Queues one DFlash2 conditional row using the actual preceding proposal token.
    ///
    /// Sparse probabilities cover only the returned support IDs. Further sampler
    /// normalization changes q and must change the retained acceptance law.
    pub fn selector_step<'a>(
        &self,
        backend: &mut B,
        scratch: &'a mut DraftBlockScratch<B::Buffer>,
        row: usize,
        predecessor: u32,
        temperature: f32,
    ) -> Result<DraftSelectorRow<'a, B::Buffer>, DeviceDraftError> {
        self.check_scratch(scratch)?;
        self.check_owner(backend)?;
        backend.validate_buffer_owner(&scratch.tokens)?;
        scratch.check_forward()?;
        let selector = scratch.selector.as_mut().ok_or(DeviceDraftError::Plan(
            "original DFlash uses full-vocabulary logits",
        ))?;
        let weights = self
            .weights
            .selector
            .as_ref()
            .ok_or(DeviceDraftError::Plan(
                "DFlash2 selector weights are missing",
            ))?;
        selector.step(backend, weights, &self.plan, row, predecessor, temperature)
    }

    fn prepare_selector(
        &self,
        backend: &mut B,
        scratch: &mut DraftBlockScratch<B::Buffer>,
    ) -> Result<(), DeviceDraftError> {
        let Some(selector) = &mut scratch.selector else {
            return Ok(());
        };
        let weights = self
            .weights
            .selector
            .as_ref()
            .ok_or(DeviceDraftError::Plan(
                "DFlash2 selector weights are missing",
            ))?;
        selector.prepare(
            backend,
            weights,
            &self.plan,
            &scratch.block.normalized,
            &scratch.block.logits,
        )
    }

    pub(super) fn allocate_block(
        &self,
        backend: &mut B,
        rows: usize,
    ) -> Result<BlockScratch<B::Buffer>, DeviceDraftError> {
        BlockScratch::new(backend, &self.config, self.policy, rows, &self.plan)
    }

    pub(super) fn forward_hidden(
        &self,
        backend: &mut B,
        block: &mut BlockScratch<B::Buffer>,
        input: BlockInput<'_, B::Buffer>,
    ) -> Result<(), DeviceDraftError> {
        block.forward(backend, &self.config, &self.weights, &self.plan, input)
    }

    fn check_target(&self, identity: TargetIdentity) -> Result<(), DeviceDraftError> {
        if identity != self.identity {
            return Err(DeviceDraftError::Pairing(
                "target differs from the prepared draft",
            ));
        }
        Ok(())
    }

    fn check_owner(&self, backend: &B) -> Result<(), DeviceDraftError> {
        backend.validate_buffer_owner(&self.weights.feature_projection.buffer)?;
        Ok(())
    }

    fn check_block_owners(
        &self,
        backend: &B,
        target: &CheckedTarget<'_, B>,
        scratch: &DraftBlockScratch<B::Buffer>,
        input: &DraftBlockInput<'_, B::Buffer>,
    ) -> Result<(), DeviceDraftError> {
        self.check_owner(backend)?;
        check_target_owner(backend, target)?;
        backend.validate_buffer_owner(&scratch.tokens)?;
        for view in input.features {
            for span in view.spans().into_iter().flatten() {
                backend.validate_buffer_owner(span.keys())?;
                backend.validate_buffer_owner(span.values())?;
            }
        }
        Ok(())
    }

    fn check_block(
        &self,
        target: &CheckedTarget<'_, B>,
        scratch: &DraftBlockScratch<B::Buffer>,
        input: &DraftBlockInput<'_, B::Buffer>,
    ) -> Result<(), DeviceDraftError> {
        self.check_target(target.identity)?;
        self.check_scratch(scratch)?;
        if input.anchor as usize >= self.config.dimensions().vocabulary {
            return Err(DeviceDraftError::Plan(
                "anchor is outside the target vocabulary",
            ));
        }
        self.policy.block(
            input.start,
            std::num::NonZeroUsize::new(scratch.rows).expect("prepared rows"),
        )
    }

    fn check_scratch(
        &self,
        scratch: &DraftBlockScratch<B::Buffer>,
    ) -> Result<(), DeviceDraftError> {
        if scratch.feature_identity != self.feature_identity {
            return Err(DeviceDraftError::Pairing(
                "block scratch belongs to a different draft",
            ));
        }
        Ok(())
    }
}

impl<T> DraftBlockScratch<T> {
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Borrows the normalized hidden rows from the normal block execution path.
    #[cfg(feature = "draft-fixtures")]
    pub fn diagnostic_hidden(&self) -> Result<&T, DeviceDraftError> {
        self.check_forward()?;
        Ok(&self.block.normalized)
    }

    /// Borrows the gathered target embeddings supplied to the normal draft block.
    #[cfg(feature = "draft-fixtures")]
    pub fn diagnostic_embeddings(&self) -> Result<&T, DeviceDraftError> {
        self.check_forward()?;
        Ok(&self.embeddings)
    }

    fn check_forward(&self) -> Result<(), DeviceDraftError> {
        if !self.forward_queued {
            return Err(DeviceDraftError::Plan("draft block has no queued output"));
        }
        Ok(())
    }
}

impl<T> DraftFeatureCapture<'_, T> {
    pub fn selected_layers(&self) -> &[usize] {
        self.config.feature_layers()
    }

    pub fn capture<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        layer: usize,
        hidden_rows: &T,
    ) -> Result<(), DeviceDraftError> {
        self.batch.check_identity(self.identity)?;
        self.batch.capture(backend, self.config, layer, hidden_rows)
    }
}

impl<B: Backend> crate::model::hybrid_forward::rows::HybridFeatureCapture<B>
    for DraftFeatureCapture<'_, B::Buffer>
{
    fn selected_layers(&self) -> &[usize] {
        self.selected_layers()
    }

    fn capture(
        &mut self,
        backend: &mut B,
        layer: usize,
        hidden_rows: &B::Buffer,
    ) -> Result<(), crate::BackendError> {
        self.capture(backend, layer, hidden_rows)
            .map_err(|error| match error {
                DeviceDraftError::Backend(error) => error,
                other => crate::BackendError::operation("capture draft target features", other),
            })
    }
}

fn validate_backend<B: Backend>(
    backend: &B,
    binding: &TargetBinding<'_, B>,
) -> Result<(), DeviceDraftError> {
    backend.validate_buffer_owner(&binding.embedding.buffer)?;
    backend.validate_buffer_owner(&binding.output.buffer)?;
    if binding.config.architecture() != DraftArchitecture::DFlash {
        return Err(DeviceDraftError::Plan(
            "DFlash2 block execution is not prepared",
        ));
    }
    if !backend.draft_primitives_supported()
        || !backend.quantized_embedding_supported(binding.embedding.shape.format())
    {
        return Err(DeviceDraftError::Plan(
            "backend lacks the paired draft or embedding operations",
        ));
    }
    Ok(())
}

fn check_target_owner<B: Backend>(
    backend: &B,
    target: &CheckedTarget<'_, B>,
) -> Result<(), DeviceDraftError> {
    backend.validate_buffer_owner(&target.embedding.buffer)?;
    backend.validate_buffer_owner(&target.output.buffer)?;
    Ok(())
}

fn prepare_execution<B: Backend>(
    backend: &mut B,
    config: &DraftConfig,
    policy: DraftPolicy,
) -> Result<DraftExecutionPlan<B::Buffer>, DeviceDraftError> {
    Ok(backend.prepare_draft_execution(DraftExecutionSpec::new(
        config.dimensions().head_dim,
        config.theta,
        policy.candidate_rows(),
        policy.context().get(),
    )?)?)
}

fn prepare_head<B: Backend>(
    backend: &mut B,
    output: &QuantWeight<B>,
    policy: DraftPolicy,
) -> Result<(), DeviceDraftError> {
    for rows in 1..=policy.block_rows().get() {
        backend.prepare_gemm_rows(output.shape, rows)?;
    }
    Ok(())
}
