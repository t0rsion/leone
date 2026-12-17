use crate::hybrid_sequence::{HybridStateError, RowKvAdmissionError, SequenceState};
use crate::kv::{KvAppendRange, KvGraphRevision, KvSnapshot, KvState};
use crate::model::{DenseLayer, LayerSet, OutputWeight, QkNorm};
use crate::{
    decode_graph_bucket, AttentionShape, Backend, BackendError, BufferLayout, BufferSnapshot,
    DecodeOp, DecodeProfile, LoadedModel, ModelLoadError, Position, StopTokenSet, TokenizerError,
    VectorShape,
};
use crate::{
    distribution, select, verify, Distribution, Draft, MirostatConfig, MirostatState, Penalties,
    Sampler, SamplerRng, SuffixDrafter, Verdict,
};
use crate::{AttentionDecodeRow, KvReadSpan, KvReadView};
use crate::{
    CorrectableController, CorrectableControllerConfig, CorrectableDrafter, CorrectableObservation,
};
use crate::{
    HostStaging, MemoryBudget, MemoryClass, PrefillMethod, PrefillNumerics, PrefillPlan,
    PrefillWorkspace, RopeShape,
};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::{Duration, Instant};
use thiserror::Error;

mod session_state;
use session_state::{HibernatedBuffers, HibernatedSequenceState, ModelIdentity, SessionBuffers};

mod output_context;
pub use output_context::GenerationOutputContext;

mod batch;

mod hybrid;

mod request_workspace;
pub use request_workspace::RequestWorkspaceBound;

pub use crate::kv::KvCacheDtype;
mod types;
use types::*;
pub use types::{
    BatchSession, DecodeExecution, DecodeProfileMode, GenerateOptions, GeneratedToken,
    GenerationResult, GenerationStats, GenerationTermination, HybridTailLogitArm,
    HybridTailLogitReport, KvSpan, Logit, LogitCapture, LogitDigests, LogitSnapshot, MeasuredRate,
    RuntimeError, SessionFailureEffect, SessionFork, SessionHibernation, SessionReplay,
    SessionReuseClass, Speculation, SpeculationOutcome, SpeculationStats,
};

mod benchmark;
pub use benchmark::{
    DecodeBenchmarkRun, PrefillBenchmarkRun, PrefillBitwiseComparison, PrefillCharacterization,
    PrefillKvLayerError, VerifyCharacterization, WarmPrefillCharacterization,
};

mod activations;
pub(crate) use activations::planned_dense_activation_bytes;
use activations::*;

mod lifecycle;
use lifecycle::*;
pub use lifecycle::{HibernatedSession, KvCapacityProbe};

mod eval;
use eval::*;

mod prefill;
use prefill::*;
pub use prefill::{CancelledPrefill, PendingPrefill, PrefillProgress, ReadyPrefill};

mod forward;

mod sample;
use sample::*;

mod session;
pub use session::{GenerationCheckpoint, GenerationSession};

mod generation_state;

mod draft;
use draft::*;

mod decode;

#[cfg(test)]
mod batch_attention_tests;

#[cfg(test)]
mod batch_admission_tests;

#[cfg(test)]
mod scalar_admission_tests;

#[cfg(test)]
mod batch_hybrid_tests;

#[cfg(test)]
mod batch_sampling_tests;

#[cfg(test)]
mod diagnostics_tests;

#[cfg(test)]
mod hybrid_session_tests;

#[cfg(test)]
mod prefill_routing_tests;

/// The default number of prompt positions evaluated in one prefill block.
///
/// A larger block reduces launch and weight-dequantization work. The CUDA
/// backend bounds attention scratch with 1,024-token query tiles. Activation
/// storage grows with this block. A smaller `--prefill-chunk` lowers the
/// block when device memory is tight.
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 4096;
pub(crate) const HYBRID_PREFILL_CHUNK_TOKENS: usize = 4096;
pub(crate) const MIN_DECODE_KV_GROWTH_TOKENS: usize = 32;

/// Returns the physical payload bytes of one session's device position.
pub fn session_position_bytes() -> Result<u64, BackendError> {
    u64::try_from(crate::kv::position_layout()?.bytes()).map_err(|_| BackendError::SizeOverflow {
        field: "session position bytes",
    })
}

/// Owns one backend and one uploaded model.
#[derive(Debug)]
pub struct Runtime<B: Backend> {
    backend: B,
    model: LoadedModel<B>,
    staging: HostStaging,
    model_identity: ModelIdentity,
    speculative_logits: Option<SpeculativeLogitScratch<B>>,
    batch_activations: BTreeMap<usize, VerifyActivations<B>>,
    hybrid_batch_workspaces: BTreeMap<usize, batch::HybridBatchWorkspace<B>>,
    sampler_workers: Option<crate::SamplerWorkers>,
    batch_graph_signature: Option<Vec<u64>>,
    decode_graph_generation: u64,
    next_batch_identity: u64,
    /// Largest position count of one hybrid sequence, at most the model context.
    sequence_context_limit: usize,
}

/// Holds the independent backend and host contexts replaced by a runtime scope.
#[derive(Debug, Default)]
pub struct RuntimeAllocationContexts {
    backend: crate::AllocationContext,
    staging: crate::AllocationContext,
}

impl From<crate::AllocationContext> for RuntimeAllocationContexts {
    fn from(context: crate::AllocationContext) -> Self {
        Self {
            backend: context.clone(),
            staging: context,
        }
    }
}

#[derive(Debug)]
struct SpeculativeLogitScratch<B: Backend> {
    buffer: B::Buffer,
    rows: usize,
}

struct GenerationPreparation<B: Backend> {
    attention_shape: AttentionShape,
    state: KvState<B>,
    activations: Activations<B>,
    prepared: PreparedPrefill<B>,
    reuse_class: SessionReuseClass,
    reused_tokens: usize,
    cached_tokens: usize,
    restored_common: usize,
    common_tokens: usize,
    replay_prefill_boundary: usize,
}

struct PreparedGeneration<B: Backend> {
    prefill: GenerationPreparation<B>,
    verify_activations: Vec<Option<VerifyActivations<B>>>,
}

impl<B: Backend> Runtime<B> {
    /// Loads a model into one backend.
    pub fn load(backend: B, path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        Self::load_with_host_staging(backend, path, &HostStaging::unlimited())
    }

    /// Loads a model while charging host staging through the supplied ledger.
    pub fn load_with_host_staging(
        mut backend: B,
        path: impl AsRef<Path>,
        staging: &HostStaging,
    ) -> Result<Self, RuntimeError> {
        let model = LoadedModel::load_with_host_staging(&mut backend, path, staging)?;
        backend.configure_model(model.config().architecture);
        let model_identity = ModelIdentity::new(staging)?;
        let sequence_context_limit = model.config().context_length;
        Ok(Self {
            backend,
            model,
            staging: staging.clone(),
            model_identity,
            speculative_logits: None,
            batch_activations: BTreeMap::new(),
            hybrid_batch_workspaces: BTreeMap::new(),
            sampler_workers: None,
            batch_graph_signature: None,
            decode_graph_generation: 0,
            next_batch_identity: 1,
            sequence_context_limit,
        })
    }

    /// Creates a runtime from an already uploaded model.
    pub fn from_model(mut backend: B, model: LoadedModel<B>) -> Self {
        backend.configure_model(model.config().architecture);
        let staging = HostStaging::unlimited();
        let model_identity =
            ModelIdentity::new(&staging).expect("fresh unlimited model identity ledger fits");
        let sequence_context_limit = model.config().context_length;
        Self {
            backend,
            model,
            staging,
            model_identity,
            speculative_logits: None,
            batch_activations: BTreeMap::new(),
            hybrid_batch_workspaces: BTreeMap::new(),
            sampler_workers: None,
            batch_graph_signature: None,
            decode_graph_generation: 0,
            next_batch_identity: 1,
            sequence_context_limit,
        }
    }

    /// Limits each later hybrid sequence to `tokens` positions.
    ///
    /// Host KV metadata for a sequence, fork, or checkpoint is sized from this
    /// limit. A hybrid request whose prompt plus output exceeds it fails with
    /// [`RuntimeError::ContextCapacity`]. Sequences created earlier keep their
    /// limit. The default is the model context.
    pub fn set_sequence_context_limit(&mut self, tokens: NonZeroUsize) -> Result<(), RuntimeError> {
        if tokens.get() > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: tokens.get(),
                capacity: self.model.config.context_length,
            });
        }
        self.sequence_context_limit = tokens.get();
        Ok(())
    }

    /// Returns the host metadata bytes one hybrid sequence copy reserves.
    ///
    /// Each sequence, fork, and checkpoint reserves this bound once. Dense models return zero.
    pub fn sequence_metadata_bytes(&self) -> Result<u64, RuntimeError> {
        let Some((config, _)) = self.model.weights.hybrid_layers() else {
            return Ok(0);
        };
        let attention_layers = config
            .slots()
            .iter()
            .filter(|slot| matches!(slot, crate::model::HybridLayerSlot::FullAttention { .. }))
            .count();
        crate::hybrid_sequence::sequence_metadata_bytes::<B>(
            self.hybrid_sequence_limit(config.attention_shape()?),
            attention_layers,
        )
        .map_err(Into::into)
    }

    fn attention_shape(&self, capacity: usize) -> Result<AttentionShape, RuntimeError> {
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            capacity,
        )
        .map_err(Into::into)
    }

    fn hybrid_sequence_limit(&self, attention: AttentionShape) -> usize {
        self.sequence_context_limit.min(attention.max_context())
    }

    pub const fn model(&self) -> &LoadedModel<B> {
        &self.model
    }

    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Waits for all previously submitted backend work to complete.
    ///
    /// A backend failure carries a quarantine effect for sessions with pending
    /// work. The caller supplies any required session cleanup.
    pub fn synchronize(&mut self) -> Result<(), RuntimeError> {
        self.backend.synchronize().map_err(|error| {
            RuntimeError::from(error).with_session_failure_effect(SessionFailureEffect::Quarantine)
        })
    }

    fn retire_decode_graph(&mut self) -> Result<(), RuntimeError> {
        let next_generation = self
            .decode_graph_generation
            .checked_add(1)
            .ok_or(RuntimeError::SizeOverflow)?;
        self.batch_graph_signature = None;
        self.decode_graph_generation = next_generation;
        self.backend.drop_decode_graph().map_err(Into::into)
    }

    fn reserve_decode_graph_generation(&mut self) -> Result<(), RuntimeError> {
        self.decode_graph_generation = self
            .decode_graph_generation
            .checked_add(1)
            .ok_or(RuntimeError::SizeOverflow)?;
        Ok(())
    }

    fn graph_revision_token(&self, state: &KvState<B>) -> KvGraphRevision {
        KvGraphRevision {
            layout: state.revision(),
            generation: self.decode_graph_generation,
        }
    }

    /// Replaces the backend and host staging contexts independently.
    ///
    /// The backend must support contexts for the runtime's lifetime. Existing
    /// allocations keep their original charge. Use [`Self::allocation_scope`] for restoration.
    pub fn replace_allocation_contexts(
        &mut self,
        contexts: RuntimeAllocationContexts,
    ) -> Result<RuntimeAllocationContexts, BackendError> {
        let backend = std::mem::replace(self.backend.allocation_context()?, contexts.backend);
        let staging = std::mem::replace(self.staging.allocation_context(), contexts.staging);
        Ok(RuntimeAllocationContexts { backend, staging })
    }

    /// Borrows this runtime under an allocation context until the guard drops.
    pub fn allocation_scope<'a>(
        &'a mut self,
        context: &'a crate::AllocationContext,
    ) -> Result<crate::AllocationScope<'a, Self, RuntimeAllocationContexts>, BackendError> {
        context.enter(self, Self::replace_allocation_contexts)
    }

    fn effective_allocation_context(
        &mut self,
        session: &crate::AllocationContext,
    ) -> Result<crate::AllocationContext, BackendError> {
        let active = self.backend.allocation_context()?;
        Ok(if active.is_empty() {
            session.clone()
        } else {
            active.clone()
        })
    }

    /// Sets the checked allocation budget for backend-owned buffers.
    pub fn set_memory_budget(&mut self, budget: MemoryBudget) -> Result<(), RuntimeError> {
        self.backend.set_memory_budget(budget)?;
        Ok(())
    }

    /// Returns the prompt prefill method selected for the loaded model.
    pub fn prefill_method(&self) -> PrefillMethod {
        self.hybrid_prefill_method()
            .unwrap_or_else(|| self.backend.prefill_method())
    }

    /// Returns the token vocabulary size of the loaded model.
    pub fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }

    /// Generates tokens from a text prompt and streams each token.
    pub fn generate<F, C>(
        &mut self,
        prompt: &str,
        options: GenerateOptions,
        on_token: F,
        cancelled: C,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
    {
        let prompt_tokens = self.model.tokenizer.encode(prompt)?;
        self.generate_tokens(&prompt_tokens, options, on_token, cancelled)
    }

    /// Generates tokens from an exact prompt token stream.
    pub fn generate_tokens<F, C>(
        &mut self,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        on_token: F,
        cancelled: C,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
    {
        let mut session = GenerationSession::new();
        self.generate_session_tokens(&mut session, prompt_tokens, options, on_token, cancelled)
    }

    fn validate_generation_request(
        &self,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<AttentionShape, RuntimeError> {
        self.validate_generation_options(options, prompt_tokens)?;
        self.validate_generation_tokens(prompt_tokens)?;
        let context_bucket =
            self.generation_context_bucket(prompt_tokens.len(), options.max_tokens)?;
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context_bucket,
        )
        .map_err(Into::into)
    }

    fn validate_generation_options(
        &self,
        options: &GenerateOptions,
        prompt_tokens: &[u32],
    ) -> Result<(), RuntimeError> {
        if options.decode_execution != DecodeExecution::Eager
            && !self.model.config.architecture.decode_graph_supported()
        {
            return Err(RuntimeError::UnsupportedDecodeGraph {
                architecture: self.model.config.architecture.name(),
            });
        }
        if options.max_tokens == 0 {
            return Err(RuntimeError::ZeroGeneration);
        }
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if options.mirostat.is_some() && options.speculation != Speculation::Disabled {
            return Err(RuntimeError::MirostatSpeculation);
        }
        Ok(())
    }

    fn generation_context_bucket(
        &self,
        prompt_tokens: usize,
        max_tokens: usize,
    ) -> Result<usize, RuntimeError> {
        let decode_context = max_tokens
            .checked_sub(1)
            .ok_or(RuntimeError::SizeOverflow)?;
        let requested_context = prompt_tokens
            .checked_add(decode_context)
            .ok_or(RuntimeError::SizeOverflow)?;
        if requested_context > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: requested_context,
                capacity: self.model.config.context_length,
            });
        }
        decode_graph_bucket(requested_context).map_err(Into::into)
    }

    fn validate_generation_tokens(&self, prompt_tokens: &[u32]) -> Result<(), RuntimeError> {
        for (index, token) in prompt_tokens.iter().copied().enumerate() {
            if usize::try_from(token)
                .map(|token| token >= self.model.config.vocab_size)
                .unwrap_or(true)
            {
                return Err(RuntimeError::EvalTokenOutOfRange {
                    index,
                    token,
                    vocab_size: self.model.config.vocab_size,
                });
            }
        }
        Ok(())
    }

    /// Generates from prompt tokens while retaining verified KV for the next call.
    pub fn generate_session_tokens<F, C>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        on_token: F,
        cancelled: C,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
    {
        self.generate_session_tokens_with_stop(
            session,
            prompt_tokens,
            options,
            on_token,
            cancelled,
            || false,
        )
    }

    /// Generates tokens with a stop predicate that preserves the session.
    pub fn generate_session_tokens_with_stop<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        on_token: F,
        cancelled: C,
        stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let output_context =
            GenerationOutputContext::new(prompt_tokens.len(), options.output_constraint);
        self.generate_session_tokens_with_output_context(
            session,
            prompt_tokens,
            options,
            &output_context,
            on_token,
            cancelled,
            stopped,
        )
    }

    /// Continues one request while preserving its output constraint boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_session_tokens_with_output_context<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        output_context: &GenerationOutputContext,
        on_token: F,
        cancelled: C,
        stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let context = self.effective_allocation_context(&session.allocation_context)?;
        session.bind_allocation_context(context.clone());
        let mut scope = self.allocation_scope(&context)?;
        scope.generate_session_tokens_with_output_context_scoped(
            session,
            prompt_tokens,
            options,
            output_context,
            on_token,
            cancelled,
            stopped,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_session_tokens_with_output_context_scoped<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        output_context: &GenerationOutputContext,
        on_token: F,
        cancelled: C,
        stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        session
            .check_model(&self.model_identity)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged))?;
        let mut output = output_context
            .prepare(&self.model, &self.staging, prompt_tokens, &options)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged))?;
        let constraint = output.constraint.take();
        if self.model.weights.hybrid_layers().is_some() {
            return self
                .generate_hybrid_session(
                    session,
                    prompt_tokens,
                    options,
                    constraint,
                    on_token,
                    cancelled,
                    stopped,
                )
                .map_err(|error| {
                    error.with_session_failure_effect(SessionFailureEffect::Unchanged)
                });
        }
        self.generate_dense_session(
            session,
            prompt_tokens,
            options,
            constraint,
            on_token,
            cancelled,
            stopped,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_dense_session<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        constraint: Option<crate::constraint::JsonObjectConstraint>,
        on_token: F,
        cancelled: C,
        stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let preparation = self.prepare_generation_session(session, prompt_tokens, &options)?;
        self.batch_graph_signature = None;
        session.batch_identity = None;
        let result = self.generate_session_tokens_inner(
            session,
            prompt_tokens,
            options,
            preparation,
            constraint,
            on_token,
            cancelled,
            stopped,
        );
        let result = result.map_err(|error| self.quarantine_generation_failure(session, error));
        if result.is_ok() && !session.is_empty() {
            session.model_identity = Some(self.model_identity.clone());
        }
        result
    }

    fn quarantine_generation_failure(
        &mut self,
        session: &mut GenerationSession<B>,
        error: RuntimeError,
    ) -> RuntimeError {
        match self.retire_decode_graph() {
            Ok(()) => {
                session.invalidate();
                error.with_forced_session_failure_effect(SessionFailureEffect::Quarantine)
            }
            Err(retirement) => {
                retirement.with_forced_session_failure_effect(SessionFailureEffect::Quarantine)
            }
        }
    }

    fn generation_graph_after_first(
        options: &GenerateOptions,
        profile_target: usize,
        graph_supported: bool,
        eos: StopTokenSet,
        first_token: u32,
        stopped_after_first: bool,
    ) -> bool {
        !stopped_after_first
            && options.max_tokens > 1
            && Self::generation_uses_graph(
                options,
                profile_target,
                graph_supported,
                eos,
                first_token,
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_session_tokens_inner<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        preparation: PreparedGeneration<B>,
        output_constraint: Option<crate::constraint::JsonObjectConstraint>,
        on_token: F,
        mut cancelled: C,
        stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let PreparedGeneration {
            prefill,
            verify_activations,
        } = preparation;
        let GenerationPreparation {
            attention_shape,
            state,
            activations,
            mut prepared,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
        } = prefill;
        let mut state = Some(state);
        let mut activations = Some(activations);
        let prefill_tokens = &prompt_tokens[reused_tokens..];
        let replay_until = dense_replay_split(
            reuse_class,
            reused_tokens,
            replay_prefill_boundary,
            prompt_tokens.len(),
        );
        let prefill_start = Instant::now();
        let prefill = self.execute_generation_prefill(
            session,
            prefill_tokens,
            replay_until,
            &mut state,
            &mut activations,
            attention_shape,
            &mut prepared,
            &mut cancelled,
        )?;
        let prefill_duration = prefill_start.elapsed();
        if prefill.cancelled {
            let result = self.cancelled_prefill_result(
                session,
                prompt_tokens,
                reused_tokens,
                prefill,
                prefill_duration,
            );
            if result.is_err() {
                Self::restore_generation_resources(session, &mut state, &mut activations);
            }
            return result;
        }
        if cancelled() {
            if let Err(error) = self.discard_session(session) {
                Self::restore_generation_resources(session, &mut state, &mut activations);
                return Err(error);
            }
            return Ok(cancelled_result(
                prompt_tokens.to_vec(),
                prefill_duration,
                prefill.prefill_method,
                prefill.workspace,
            ));
        }

        self.run_generation_decode(
            session,
            prompt_tokens,
            options,
            output_constraint,
            prefill_start,
            prefill_duration,
            prefill,
            attention_shape,
            &mut state,
            &mut activations,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            on_token,
            cancelled,
            stopped,
            verify_activations,
        )
        .inspect_err(|_| {
            Self::restore_generation_resources(session, &mut state, &mut activations);
        })
    }

    fn restore_generation_resources(
        session: &mut GenerationSession<B>,
        state: &mut Option<KvState<B>>,
        activations: &mut Option<Activations<B>>,
    ) {
        if session.state.is_none() {
            session.state = state.take().map(SequenceState::Dense);
        }
        if session.activations.is_none() {
            session.activations = activations.take().map(SessionBuffers::Dense);
        }
    }
}

fn checked_capacity_bytes<T>(capacity: usize) -> Result<u64, RuntimeError> {
    let capacity = u64::try_from(capacity).map_err(|_| RuntimeError::SizeOverflow)?;
    let element_bytes =
        u64::try_from(std::mem::size_of::<T>()).map_err(|_| RuntimeError::SizeOverflow)?;
    capacity
        .checked_mul(element_bytes)
        .ok_or(RuntimeError::SizeOverflow)
}

fn emit<B: Backend, F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>>(
    model: &LoadedModel<B>,
    token: u32,
    tokens: &mut Vec<u32>,
    callback: &mut F,
) -> Result<(), RuntimeError> {
    let emitted = GeneratedToken {
        id: token,
        bytes: model.tokenizer.token_bytes(token)?,
    };
    callback(&emitted)?;
    tokens.push(token);
    Ok(())
}

fn first_token(tokens: &[u32]) -> u32 {
    tokens[tokens.len() - 1]
}

fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left, right)| left == right)
        .count()
}

/// Returns the SHA-256 digest of a token stream in little-endian u32 order.
///
/// Prompts and transcripts hash the same way. Digests from `generate` and
/// `bench` are comparable.
pub fn token_stream_sha256(tokens: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    crate::digest::sha256_hex(&bytes)
}

#[cfg(test)]
mod tests;
