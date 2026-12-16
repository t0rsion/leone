//! Checks model memory categories without uploading weights.

use crate::model::{
    hybrid_forward::planned_hybrid_row_activation_bytes,
    hybrid_forward::planned_hybrid_scratch_device_bytes, inspected_dense_source,
    inspected_hybrid_source, DenseMemorySource, HybridMemorySource,
};
use crate::{
    AttentionShape, Backend, BackendError, HostStaging, KvCacheDtype, LoadedModel, ModelConfig,
    ModelLoadError, RecurrentShape,
};
use leone_gguf::Gguf;
use std::num::NonZeroUsize;
use std::path::Path;

impl<B: Backend> LoadedModel<B> {
    /// Returns the minimum private KV growth unit used by decode.
    pub fn kv_growth_tokens(&self) -> usize {
        if self.weights.hybrid_layers().is_some() {
            crate::hybrid_sequence::HYBRID_KV_GROWTH_TOKENS
        } else {
            crate::runtime::MIN_DECODE_KV_GROWTH_TOKENS
        }
    }

    /// Returns attention K+V payload bytes per context token.
    ///
    /// Recurrent layers, device positions, and allocation overhead are excluded.
    pub fn kv_bytes_per_token(&self, dtype: KvCacheDtype) -> Result<u64, BackendError> {
        let config = self.config();
        let layers = match self.weights.hybrid_layers() {
            Some((hybrid, _)) => layer_counts(hybrid.slots()).0,
            None => config.n_layer,
        };
        let shape = AttentionShape::new(config.n_head, config.n_head_kv, config.head_dim, 1)?;
        attention_kv_bytes(shape, layers, dtype)
    }

    /// Returns one session's recurrent FP32 matrix and convolution history bytes.
    ///
    /// Dense models return zero. Each fork and retained device checkpoint owns a copy.
    pub fn session_state_bytes(&self) -> Result<u64, BackendError> {
        match self.weights.hybrid_layers() {
            Some((hybrid, _)) => {
                recurrent_state_bytes(hybrid.recurrent_shape()?, layer_counts(hybrid.slots()).1)
            }
            None => Ok(0),
        }
    }
}

/// Marks a memory category that requires a backend allocation probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendProbeRequired {
    /// Metadata does not determine the backend's verifier workspace.
    VerifierWorkspace,
    /// Metadata does not determine free device memory or required headroom.
    DeviceHeadroom,
    /// Dense runtime workspaces and graph retention depend on the backend.
    DenseWorkspace,
    /// Weight upload may allocate backend-specific temporary buffers.
    WeightUploadTransient,
}

/// Known Qwen3 target bytes for one context and KV dtype.
///
/// This plan excludes segmented KV overhead and backend memory admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseTargetMemoryPlan {
    /// Sum of GGUF tensor payload bytes used by the model weight preflight.
    pub model_tensor_bytes: u64,
    /// Largest single GGUF tensor payload staged during weight import.
    pub max_single_tensor_staging_bytes: u64,
    /// One compact, full-context attention KV payload plus its device position.
    pub compact_attention_kv_bytes: u64,
    /// Owned scalar decode activation buffers.
    pub ordinary_activation_device_bytes: u64,
    /// Backend workspaces and retained decode graph bytes remain unknown.
    pub backend_workspace: BackendProbeRequired,
    /// Backend weight upload temporary bytes remain unknown.
    pub weight_upload_transient: BackendProbeRequired,
    /// Free device memory and required headroom remain unknown.
    pub device_headroom: BackendProbeRequired,
}

/// Holds checked Qwen3 GGUF metadata without uploading weights.
pub struct DenseModelMemory {
    source: DenseMemorySource,
}

impl DenseModelMemory {
    /// Returns the checked runtime model dimensions.
    pub fn config(&self) -> &ModelConfig {
        &self.source.config
    }

    /// Checks known bytes for the selected context and KV dtype.
    pub fn plan(
        &self,
        context: NonZeroUsize,
        dtype: KvCacheDtype,
    ) -> Result<DenseTargetMemoryPlan, ModelLoadError> {
        let config = &self.source.config;
        if context.get() > config.context_length {
            return Err(ModelLoadError::DimensionRelation {
                constraint: "dense context fits the model context length",
            });
        }
        let shape = AttentionShape::new(
            config.n_head,
            config.n_head_kv,
            config.head_dim,
            context.get(),
        )?;
        Ok(DenseTargetMemoryPlan {
            model_tensor_bytes: self.source.tensor_bytes,
            max_single_tensor_staging_bytes: self.source.max_tensor_bytes,
            compact_attention_kv_bytes: compact_attention_kv_bytes(shape, config.n_layer, dtype)?,
            ordinary_activation_device_bytes: crate::runtime::planned_dense_activation_bytes(
                config,
            )?,
            backend_workspace: BackendProbeRequired::DenseWorkspace,
            weight_upload_transient: BackendProbeRequired::WeightUploadTransient,
            device_headroom: BackendProbeRequired::DeviceHeadroom,
        })
    }
}

/// Opens checked Qwen3 metadata with host staging and no backend allocation.
pub fn inspect_dense_model_memory(
    path: impl AsRef<Path>,
    staging: &HostStaging,
) -> Result<DenseModelMemory, ModelLoadError> {
    let gguf = Gguf::open_with_budget(path, staging)?;
    let source = inspected_dense_source(&gguf, staging)?;
    Ok(DenseModelMemory { source })
}

/// Checked device payload added while a hybrid verifier block is live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridBlockPayload {
    pub recurrent_candidate_bytes: u64,
    pub private_kv_bytes: u64,
    pub position_bytes: u64,
    pub total_bytes: u64,
}

/// Known target bytes for one context, KV dtype, and verifier width.
///
/// This plan excludes draft state, backend workspace, and device headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridTargetMemoryPlan {
    /// Sum of GGUF tensor payload bytes used by the model weight preflight.
    pub model_tensor_bytes: u64,
    /// Largest single GGUF tensor payload staged during weight import.
    pub max_single_tensor_staging_bytes: u64,
    /// One compact, full-context attention KV payload plus its device position.
    pub compact_attention_kv_bytes: u64,
    /// All recurrent layers' FP32 state payload at one position.
    pub recurrent_state_bytes: u64,
    /// Ordinary warm decode's single recurrent slab.
    pub ordinary_warm_recurrent_bytes: u64,
    /// Verification checkpoint, private KV, and position payload.
    pub block_payload: HybridBlockPayload,
    /// Owned one-row decode activation buffers.
    pub ordinary_scratch_device_bytes: u64,
    /// Owned evaluation activation and projection staging buffers.
    pub block_activation_device_bytes: u64,
    /// Owned prefill row buffers for at most 4,096 tokens, excluding backend workspace.
    pub prefill_activation_device_bytes: u64,
    /// Backend verifier workspace remains unknown until the backend probes it.
    pub verifier_workspace: BackendProbeRequired,
    /// Device headroom remains unknown until the backend probes it.
    pub device_headroom: BackendProbeRequired,
}

/// Holds checked hybrid GGUF metadata and layer shapes without device allocations.
pub struct HybridModelMemory {
    source: HybridMemorySource,
}

impl HybridModelMemory {
    /// Returns the checked runtime model dimensions.
    pub fn config(&self) -> &ModelConfig {
        &self.source.config
    }

    /// Checks the known bytes for one target context and verifier width.
    ///
    /// The width must fit the context and the verifier's eight-position limit.
    pub fn plan(
        &self,
        context: NonZeroUsize,
        dtype: KvCacheDtype,
        verify_width: NonZeroUsize,
    ) -> Result<HybridTargetMemoryPlan, ModelLoadError> {
        let shape = self.checked_attention_shape(context, verify_width)?;
        let recurrent = self.source.hybrid.recurrent_shape()?;
        let (attention_layers, recurrent_layers) = layer_counts(self.source.hybrid.slots());
        let state_bytes = recurrent_state_bytes(recurrent, recurrent_layers)?;
        let descriptor = self.source.hybrid.descriptor();
        Ok(HybridTargetMemoryPlan {
            model_tensor_bytes: self.source.tensor_bytes,
            max_single_tensor_staging_bytes: self.source.max_tensor_bytes,
            compact_attention_kv_bytes: compact_attention_kv_bytes(shape, attention_layers, dtype)?,
            recurrent_state_bytes: state_bytes,
            ordinary_warm_recurrent_bytes: state_bytes,
            block_payload: hybrid_block_payload(
                shape,
                recurrent,
                attention_layers,
                recurrent_layers,
                dtype,
                verify_width,
            )?,
            prefill_activation_device_bytes: planned_hybrid_row_activation_bytes(
                descriptor,
                self.source.config.vocab_size,
                context.min(
                    NonZeroUsize::new(crate::runtime::HYBRID_PREFILL_CHUNK_TOKENS)
                        .unwrap_or(NonZeroUsize::MIN),
                ),
                crate::backend::LogitRows::Last,
            )?,
            ordinary_scratch_device_bytes: planned_hybrid_scratch_device_bytes(
                descriptor,
                self.source.config.vocab_size,
            )?,
            block_activation_device_bytes: planned_hybrid_row_activation_bytes(
                descriptor,
                self.source.config.vocab_size,
                verify_width,
                crate::backend::LogitRows::All,
            )?,
            verifier_workspace: BackendProbeRequired::VerifierWorkspace,
            device_headroom: BackendProbeRequired::DeviceHeadroom,
        })
    }

    fn checked_attention_shape(
        &self,
        context: NonZeroUsize,
        width: NonZeroUsize,
    ) -> Result<AttentionShape, ModelLoadError> {
        if context.get() > self.source.config.context_length || width.get() > context.get() {
            return Err(ModelLoadError::DimensionRelation {
                constraint: "hybrid verifier width fits the selected context",
            });
        }
        let config = &self.source.config;
        let shape = AttentionShape::new(
            config.n_head,
            config.n_head_kv,
            config.head_dim,
            context.get(),
        )?;
        crate::backend::validate_verify_attention_admission(shape, width.get())?;
        Ok(shape)
    }
}

fn layer_counts(slots: &[crate::model::HybridLayerSlot]) -> (usize, usize) {
    slots.iter().fold((0, 0), |counts, slot| match slot {
        crate::model::HybridLayerSlot::FullAttention { .. } => (counts.0 + 1, counts.1),
        crate::model::HybridLayerSlot::Recurrent { .. } => (counts.0, counts.1 + 1),
    })
}

/// Opens checked hybrid metadata with host staging and no backend allocation.
pub fn inspect_hybrid_model_memory(
    path: impl AsRef<Path>,
    staging: &HostStaging,
) -> Result<HybridModelMemory, ModelLoadError> {
    let gguf = Gguf::open_with_budget(path, staging)?;
    let source = inspected_hybrid_source(&gguf, staging)?;
    Ok(HybridModelMemory { source })
}

fn recurrent_state_bytes(shape: RecurrentShape, layers: usize) -> Result<u64, BackendError> {
    let payload = checked_u64(shape.payload_bytes(), "recurrent state payload")?;
    checked_mul(
        payload,
        checked_u64(layers, "recurrent layer count")?,
        "recurrent state",
    )
}

fn compact_attention_kv_bytes(
    shape: AttentionShape,
    layers: usize,
    dtype: KvCacheDtype,
) -> Result<u64, BackendError> {
    attention_kv_bytes(shape, layers, dtype)?
        .checked_add(crate::session_position_bytes()?)
        .ok_or(BackendError::SizeOverflow {
            field: "compact KV position",
        })
}

fn attention_kv_bytes(
    shape: AttentionShape,
    layers: usize,
    dtype: KvCacheDtype,
) -> Result<u64, BackendError> {
    check_kv_dtype(shape, dtype)?;
    let bytes = checked_u64(dtype.layout(shape.cache_elements()?)?.bytes(), "compact KV")?;
    let layers = checked_u64(layers, "attention layer count")?;
    checked_mul(bytes, layers, "compact KV layers")?
        .checked_mul(2)
        .ok_or(BackendError::SizeOverflow {
            field: "compact KV payload",
        })
}

/// Checks the extra state payload for a hybrid verifier block.
///
/// The width must satisfy the verifier's eight-position limit.
pub(crate) fn hybrid_block_payload(
    attention: AttentionShape,
    recurrent: RecurrentShape,
    attention_layers: usize,
    recurrent_layers: usize,
    dtype: KvCacheDtype,
    width: NonZeroUsize,
) -> Result<HybridBlockPayload, BackendError> {
    crate::backend::validate_verify_attention_admission(attention, width.get())?;
    let state_bytes = recurrent_state_bytes(recurrent, recurrent_layers)?;
    let recurrent_candidate_bytes = state_bytes;
    let private_kv_bytes = block_kv_bytes(attention, attention_layers, dtype, width)?;
    let position_bytes = crate::session_position_bytes()?;
    let total_bytes = recurrent_candidate_bytes
        .checked_add(private_kv_bytes)
        .and_then(|bytes| bytes.checked_add(position_bytes))
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid block payload",
        })?;
    Ok(HybridBlockPayload {
        recurrent_candidate_bytes,
        private_kv_bytes,
        position_bytes,
        total_bytes,
    })
}

fn check_kv_dtype(shape: AttentionShape, dtype: KvCacheDtype) -> Result<(), BackendError> {
    if dtype == KvCacheDtype::Q8 && !shape.head_dim().is_multiple_of(32) {
        return Err(BackendError::NotDivisible {
            field: "Q8 KV head dimension",
            value: shape.head_dim(),
            divisor: 32,
        });
    }
    Ok(())
}

fn block_kv_bytes(
    attention: AttentionShape,
    layers: usize,
    dtype: KvCacheDtype,
    width: NonZeroUsize,
) -> Result<u64, BackendError> {
    check_kv_dtype(attention, dtype)?;
    let elements = attention
        .projected_kv_elements()?
        .checked_mul(width.get())
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid block KV elements",
        })?;
    let bytes = checked_u64(dtype.layout(elements)?.bytes(), "hybrid block KV payload")?;
    checked_mul(
        bytes,
        checked_u64(layers, "attention layer count")?,
        "hybrid block KV payload",
    )?
    .checked_mul(2)
    .ok_or(BackendError::SizeOverflow {
        field: "hybrid block KV payload",
    })
}

fn checked_u64(bytes: usize, field: &'static str) -> Result<u64, BackendError> {
    u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow { field })
}

fn checked_mul(left: u64, right: u64, field: &'static str) -> Result<u64, BackendError> {
    left.checked_mul(right)
        .ok_or(BackendError::SizeOverflow { field })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid_sequence::HybridSequence;
    use crate::kv::KvState;
    use crate::scheduler::{
        AdmissionOutcome, ContinuousScheduler, RequestId, RequestSpec, SchedulerPolicy,
        SessionMemoryLedger,
    };
    use crate::{Backend, CpuBackend, LoadedModel};
    use std::num::NonZeroU64;

    use crate::test_support::cpu_fixture as cpu_fixture_support;

    fn dense_fixture_path() -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "leone-dense-memory-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id(),
        ));
        std::fs::write(&path, cpu_fixture_support::bytes()).unwrap();
        path
    }

    #[test]
    fn dense_admission_payload_matches_all_layers() {
        let path = dense_fixture_path();
        let mut backend = CpuBackend::new();
        let model = LoadedModel::load(&mut backend, &path).unwrap();
        std::fs::remove_file(path).unwrap();
        let config = model.config();
        let elements = (config.n_head_kv * config.head_dim * config.n_layer * 2) as u64;
        for (dtype, bytes) in [(KvCacheDtype::F16, 2), (KvCacheDtype::F32, 4)] {
            assert_eq!(model.kv_bytes_per_token(dtype).unwrap(), elements * bytes);
        }
        assert_eq!(
            model.kv_bytes_per_token(KvCacheDtype::Q8).unwrap(),
            elements / 32 * 34
        );
        assert_eq!(model.session_state_bytes().unwrap(), 0);
    }

    #[test]
    fn hybrid_admission_payload_counts_attention_and_recurrent_shapes() {
        let path = fixture_path();
        let mut backend = CpuBackend::new();
        let staging = HostStaging::unlimited();
        let gguf = Gguf::open_with_budget(&path, &staging).unwrap();
        let weights =
            crate::model::hybrid_forward::tests::fixture_model(&mut backend, &gguf, &staging);
        let config = ModelConfig::from_qwen35(
            weights.hybrid_layers().unwrap().0.descriptor(),
            weights.token_embedding.shape.rows(),
        )
        .unwrap();
        let tokenizer = crate::Tokenizer::from_metadata(gguf.metadata()).unwrap();
        let model = LoadedModel::from_test_parts(config, tokenizer, weights);
        std::fs::remove_file(path).unwrap();
        let (hybrid, _) = model.weights.hybrid_layers().unwrap();
        let dimensions = hybrid.descriptor().dimensions();
        assert_eq!(hybrid.slots().len(), 4);
        assert!(hybrid.slots()[..3]
            .iter()
            .all(|slot| matches!(slot, crate::model::HybridLayerSlot::Recurrent { .. })));
        assert!(matches!(
            hybrid.slots()[3],
            crate::model::HybridLayerSlot::FullAttention { .. }
        ));
        let config = model.config();
        let kv_elements = (2 * config.n_head_kv * config.head_dim) as u64;
        assert_eq!(
            model.kv_bytes_per_token(KvCacheDtype::F16).unwrap(),
            kv_elements * 2
        );
        assert_eq!(
            model.kv_bytes_per_token(KvCacheDtype::F32).unwrap(),
            kv_elements * 4
        );
        let matrix = dimensions.recurrent_value_heads * dimensions.recurrent_state_dim.pow(2);
        let channels = (2 * dimensions.recurrent_key_heads + dimensions.recurrent_value_heads)
            * dimensions.recurrent_state_dim;
        let history = channels * dimensions.convolution_kernel;
        assert_eq!(
            model.session_state_bytes().unwrap(),
            ((matrix + history) * 4 * 3) as u64
        );
    }

    #[test]
    fn dense_metadata_plan_matches_uploaded_weights_and_compact_cpu_kv() {
        let path = dense_fixture_path();
        let staging = HostStaging::unlimited();
        let inspected = inspect_dense_model_memory(&path, &staging).unwrap();
        let context = NonZeroUsize::new(8).unwrap();
        let plan = inspected.plan(context, KvCacheDtype::F16).unwrap();
        assert_eq!(
            inspected.config().architecture,
            crate::ModelArchitecture::Qwen3
        );
        assert!(staging.snapshot().peak_owned_and_reserved_bytes > 0);

        let mut backend = CpuBackend::new();
        let loaded = LoadedModel::load_with_host_staging(&mut backend, &path, &staging).unwrap();
        assert_eq!(loaded.tensor_bytes(), plan.model_tensor_bytes);
        assert_eq!(
            backend.memory_accounting().live_bytes,
            plan.model_tensor_bytes
        );
        let shape = AttentionShape::new(
            loaded.config().n_head,
            loaded.config().n_head_kv,
            loaded.config().head_dim,
            context.get(),
        )
        .unwrap();
        let before = backend.memory_accounting().live_bytes;
        let mut kv = KvState::new(
            &mut backend,
            loaded.config().n_layer,
            shape,
            KvCacheDtype::F16,
        )
        .unwrap();
        kv.prepare_append(
            &mut backend,
            loaded.config().n_layer,
            context.get(),
            context.get(),
        )
        .unwrap();
        assert_eq!(
            backend.memory_accounting().live_bytes - before,
            plan.compact_attention_kv_bytes
        );
        drop(kv);
        drop(loaded);
        std::fs::remove_file(path).unwrap();
    }

    fn fixture_path() -> std::path::PathBuf {
        let hex = include_str!("../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex");
        let bytes: Vec<u8> = hex
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        let path = std::env::temp_dir().join(format!(
            "leone-memory-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id(),
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn hybrid_forks_allocate_private_state_and_shared_prefix_kv() {
        for checkpoint in [false, true] {
            check_hybrid_fork_payload(checkpoint);
        }
    }

    fn check_hybrid_fork_payload(retain_checkpoint: bool) {
        let path = fixture_path();
        let mut model = inspect_hybrid_model_memory(&path, &HostStaging::unlimited()).unwrap();
        std::fs::remove_file(path).unwrap();
        model.source.config.context_length = 1024;
        let context = NonZeroUsize::new(1024).unwrap();
        let attention = model
            .checked_attention_shape(context, NonZeroUsize::MIN)
            .unwrap();
        let parent_tokens = 257;
        let child_tokens = 1;
        let child_count = 3_usize;
        let children_u64 = u64::try_from(child_count).unwrap();
        let (session_state_bytes, kv_bytes_per_token, measured_position_bytes) =
            measured_hybrid_payload(
                model.source.hybrid.slots(),
                attention,
                model.source.hybrid.recurrent_shape().unwrap(),
                parent_tokens,
            );
        let retained_copies = u64::from(retain_checkpoint);
        let request_id = RequestId(u64::from(retain_checkpoint) + 1);
        let ledger = SessionMemoryLedger::new();
        let mut scheduler = ContinuousScheduler::new(SchedulerPolicy {
            max_active_requests: 8,
            max_queued_requests: 8,
            max_batch_requests: 1,
            max_reserved_kv_bytes: u64::MAX,
            kv_bytes_per_token,
            session_state_bytes,
            request_memory: Default::default(),
            kv_page_tokens: u64::try_from(crate::hybrid_sequence::HYBRID_KV_GROWTH_TOKENS).unwrap(),
            max_prompt_tokens: u64::try_from(context.get()).unwrap(),
            max_output_tokens: children_u64 * u64::try_from(child_tokens).unwrap(),
            service_quantum_tokens: 1,
            prefill_chunk_tokens: u32::try_from(context.get()).unwrap(),
            urgent_window_ns: 1,
            max_prefix_credit_tokens: u64::try_from(context.get()).unwrap(),
        })
        .unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let request = RequestSpec {
            memory_plan: Some(crate::scheduler::SessionMemoryPlan::children(
                NonZeroU64::new(children_u64).unwrap(),
            )),
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: u64::try_from(parent_tokens).unwrap(),
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: NonZeroU64::new(children_u64 + 1 + retained_copies).unwrap(),
            max_output_tokens: children_u64 * u64::try_from(child_tokens).unwrap(),
            priority: 1,
            deadline_ns: None,
        };
        let AdmissionOutcome::Admitted { reserved_kv_bytes } = scheduler.admit(request, 0).unwrap()
        else {
            panic!("hybrid fork request was rejected");
        };
        let reservation = ledger.reservation(request_id).unwrap();
        let context = reservation.allocation_context();
        let mut unscoped_backend = CpuBackend::new();
        let mut backend = context.enter_backend(&mut unscoped_backend).unwrap();
        let mut staging = HostStaging::unlimited();
        *staging.allocation_context() = context.clone();
        let before = backend.memory_accounting();
        let mut parent = HybridSequence::new(
            &mut *backend,
            model.source.hybrid.slots(),
            attention,
            attention.max_context(),
            model.source.hybrid.recurrent_shape().unwrap(),
            KvCacheDtype::F16,
            staging.clone(),
        )
        .unwrap();
        let after_new = backend.memory_accounting();
        let recurrent_copy_bytes = after_new
            .class(crate::MemoryClass::RecurrentState)
            .live_bytes
            - before.class(crate::MemoryClass::RecurrentState).live_bytes;
        let position_bytes = after_new.class(crate::MemoryClass::KvCache).live_bytes
            - before.class(crate::MemoryClass::KvCache).live_bytes;
        assert_eq!(recurrent_copy_bytes, session_state_bytes);
        assert!(recurrent_copy_bytes > 0);
        assert_eq!(position_bytes, measured_position_bytes);
        assert!(position_bytes > 0);

        append_production(&mut parent, &mut backend, parent_tokens);
        let after_parent = backend.memory_accounting();
        let parent_private_kv_bytes = after_parent.class(crate::MemoryClass::KvCache).live_bytes
            - after_new.class(crate::MemoryClass::KvCache).live_bytes;
        assert!(parent_private_kv_bytes > 0);
        let checkpoint = retain_checkpoint.then(|| parent.checkpoint(&mut backend).unwrap());
        let after_checkpoint = backend.memory_accounting();
        if retain_checkpoint {
            assert_eq!(
                after_checkpoint
                    .class(crate::MemoryClass::RecurrentState)
                    .live_bytes
                    - after_parent
                        .class(crate::MemoryClass::RecurrentState)
                        .live_bytes,
                recurrent_copy_bytes
            );
            assert_eq!(
                after_checkpoint
                    .class(crate::MemoryClass::KvCache)
                    .live_bytes
                    - after_parent.class(crate::MemoryClass::KvCache).live_bytes,
                position_bytes
            );
        }
        let mut children = Vec::new();
        let mut child_private_kv_bytes = None;
        for _ in 0..child_count {
            let before_fork = backend.memory_accounting();
            let mut child = parent.fork(&mut backend).unwrap();
            let after_fork = backend.memory_accounting();
            assert_eq!(
                after_fork
                    .class(crate::MemoryClass::RecurrentState)
                    .live_bytes
                    - before_fork
                        .class(crate::MemoryClass::RecurrentState)
                        .live_bytes,
                recurrent_copy_bytes
            );
            assert_eq!(
                after_fork.class(crate::MemoryClass::KvCache).live_bytes
                    - before_fork.class(crate::MemoryClass::KvCache).live_bytes,
                position_bytes
            );
            append_production(&mut child, &mut backend, child_tokens);
            let after_child = backend.memory_accounting();
            let private_kv_bytes = after_child.class(crate::MemoryClass::KvCache).live_bytes
                - after_fork.class(crate::MemoryClass::KvCache).live_bytes;
            assert!(private_kv_bytes > 0);
            if let Some(expected) = child_private_kv_bytes {
                assert_eq!(private_kv_bytes, expected);
            } else {
                child_private_kv_bytes = Some(private_kv_bytes);
            }
            children.push(child);
        }
        let after_children = backend.memory_accounting();
        let copies = children_u64 + 1 + retained_copies;
        assert_eq!(
            after_children
                .class(crate::MemoryClass::RecurrentState)
                .live_bytes,
            copies * recurrent_copy_bytes
        );
        assert_eq!(
            after_children.class(crate::MemoryClass::KvCache).live_bytes,
            parent_private_kv_bytes
                + children_u64 * child_private_kv_bytes.unwrap()
                + copies * position_bytes
        );
        let host = staging.snapshot();
        let actual_live = after_children.live_bytes
            + after_children.reserved_bytes
            + host.live_bytes
            + host.reserved_bytes;
        assert!(ledger.peak_bytes() >= after_children.peak_live_bytes);
        assert_eq!(ledger.total_bytes(), reserved_kv_bytes.max(actual_live));
        scheduler.cancel(request_id).unwrap();
        assert_eq!(ledger.total_bytes(), actual_live);
        drop(children);
        drop(checkpoint);
        drop(parent);
        let after_drop = backend.memory_accounting();
        assert_eq!(
            after_drop
                .class(crate::MemoryClass::RecurrentState)
                .live_bytes,
            before.class(crate::MemoryClass::RecurrentState).live_bytes
        );
        assert_eq!(
            after_drop.class(crate::MemoryClass::KvCache).live_bytes,
            before.class(crate::MemoryClass::KvCache).live_bytes
        );
        assert_eq!(ledger.total_bytes(), 0);
        drop(backend);
        drop(staging);
        drop(context);
        drop(reservation);
        scheduler.prune_terminal();
        assert!(ledger.reservation(request_id).is_none());
    }

    fn measured_hybrid_payload(
        slots: &[crate::model::HybridLayerSlot],
        attention: AttentionShape,
        recurrent: RecurrentShape,
        prefix_tokens: usize,
    ) -> (u64, u64, u64) {
        let mut backend = CpuBackend::new();
        let before = backend.memory_accounting();
        let mut state = HybridSequence::new(
            &mut backend,
            slots,
            attention,
            attention.max_context(),
            recurrent,
            KvCacheDtype::F16,
            HostStaging::unlimited(),
        )
        .unwrap();
        let after_new = backend.memory_accounting();
        let session_state_bytes = after_new
            .class(crate::MemoryClass::RecurrentState)
            .live_bytes
            - before.class(crate::MemoryClass::RecurrentState).live_bytes;
        let position_bytes = after_new.class(crate::MemoryClass::KvCache).live_bytes
            - before.class(crate::MemoryClass::KvCache).live_bytes;
        append_production(&mut state, &mut backend, prefix_tokens);
        let after_append = backend.memory_accounting();
        let prefix_bytes = after_append.class(crate::MemoryClass::KvCache).live_bytes
            - after_new.class(crate::MemoryClass::KvCache).live_bytes;
        let tokens = u64::try_from(prefix_tokens).unwrap();
        assert_eq!(prefix_bytes % tokens, 0);
        drop(state);
        (session_state_bytes, prefix_bytes / tokens, position_bytes)
    }

    fn append_production(
        state: &mut HybridSequence<CpuBackend>,
        backend: &mut CpuBackend,
        tokens: usize,
    ) {
        let range = state.prepare_append(backend, tokens).unwrap();
        state.commit_append(backend, range).unwrap();
    }

    #[test]
    fn metadata_plan_matches_cpu_state_and_block_allocations() {
        let path = fixture_path();
        let staging = HostStaging::unlimited();
        let model = inspect_hybrid_model_memory(&path, &staging).unwrap();
        std::fs::remove_file(path).unwrap();
        let context = NonZeroUsize::new(8).unwrap();
        let width = NonZeroUsize::new(3).unwrap();
        let plan = model.plan(context, KvCacheDtype::F16, width).unwrap();
        assert_eq!(
            model.config().architecture,
            crate::ModelArchitecture::Qwen35
        );
        assert!(staging.snapshot().peak_owned_and_reserved_bytes > 0);

        let mut backend = CpuBackend::new();
        let mut state = HybridSequence::new(
            &mut backend,
            model.source.hybrid.slots(),
            model.checked_attention_shape(context, width).unwrap(),
            model
                .checked_attention_shape(context, width)
                .unwrap()
                .max_context(),
            model.source.hybrid.recurrent_shape().unwrap(),
            KvCacheDtype::F16,
            HostStaging::unlimited(),
        )
        .unwrap();
        assert_eq!(
            state.snapshot_payload_bytes().unwrap(),
            plan.recurrent_state_bytes + 4,
        );
        let before = backend.memory_accounting().live_bytes;
        let _checkpoint = state.checkpoint(&mut backend).unwrap();
        state.reserve_kv(&mut backend, width.get()).unwrap();
        let _range = state.prepare_append(&mut backend, width.get()).unwrap();
        assert_eq!(
            backend.memory_accounting().live_bytes - before,
            plan.block_payload.total_bytes,
        );
    }

    #[test]
    fn prefill_plan_matches_fixed_row_workspace_allocations() {
        crate::model::hybrid_forward::tests::with_fixture(|gguf| {
            let staging = HostStaging::unlimited();
            let model = HybridModelMemory {
                source: inspected_hybrid_source(gguf, &staging).unwrap(),
            };
            let context = NonZeroUsize::new(8).unwrap();
            let plan = model
                .plan(context, KvCacheDtype::F32, NonZeroUsize::MIN)
                .unwrap();
            let mut backend = CpuBackend::new();
            let weights =
                crate::model::hybrid_forward::tests::fixture_model(&mut backend, gguf, &staging);
            let before = backend.memory_accounting().live_bytes;
            let work = crate::model::hybrid_forward::rows::RowWorkspace::new_prefill(
                &mut backend,
                &weights,
                &staging,
                context,
                context.get(),
            )
            .unwrap();
            assert_eq!(
                plan.prefill_activation_device_bytes,
                work.device_bytes().unwrap()
            );
            assert_eq!(
                plan.prefill_activation_device_bytes,
                backend.memory_accounting().live_bytes - before
            );
        });
    }

    #[test]
    fn plan_rejects_width_outside_context_or_verifier_limit() {
        let path = fixture_path();
        let staging = HostStaging::unlimited();
        let model = inspect_hybrid_model_memory(&path, &staging).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(model
            .plan(
                NonZeroUsize::new(2).unwrap(),
                KvCacheDtype::F16,
                NonZeroUsize::new(3).unwrap()
            )
            .is_err());
        assert!(model
            .plan(
                NonZeroUsize::new(16).unwrap(),
                KvCacheDtype::F16,
                NonZeroUsize::new(9).unwrap()
            )
            .is_err());
    }
}
