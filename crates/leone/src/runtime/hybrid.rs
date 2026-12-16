use super::*;
use crate::backend::LogitRows;
use crate::digest::logit_digest_from_words;
use crate::hybrid_sequence::{HybridSequence, RowKvAdmissionError};
use crate::kv::KvLoan;
use crate::model::hybrid_forward::rows::{
    forward_rows, prepare_kv_rows, verify_rows, RowPlan, RowSelection, RowWorkspace,
};

const HYBRID_PREFILL_MIN_CHUNK_TOKENS: usize = 256;
const HYBRID_PREFILL_QUANTUM: Duration = Duration::from_millis(1500);

impl RowKvAdmissionError {
    fn new(row: usize, source: RuntimeError) -> Self {
        Self {
            row,
            source: source.with_forced_session_failure_effect(SessionFailureEffect::Unchanged),
        }
    }

    /// Reports that every session, including the rejected row, remains unchanged.
    pub const fn session_failure_effect(&self) -> SessionFailureEffect {
        SessionFailureEffect::Unchanged
    }
}

/// Selects the private KV capacity allocated before execution.
///
/// Branch-group parents reserve only prompt tokens. A leaf session may reserve
/// its prompt and output together. Appends beyond either reservation still grow.
#[derive(Clone, Copy)]
pub(super) enum KvAdmission {
    PromptOnly,
    PromptAndOutput { max_tokens: usize },
}

impl KvAdmission {
    fn end(self, prompt_tokens: usize) -> Result<usize, RuntimeError> {
        match self {
            Self::PromptOnly => Ok(prompt_tokens),
            Self::PromptAndOutput { max_tokens } => prompt_tokens
                .checked_add(max_tokens)
                .ok_or(RuntimeError::SizeOverflow),
        }
    }
}

struct HybridOutput {
    tokens: Vec<u32>,
    logits: Vec<LogitSnapshot>,
    row: Vec<f32>,
    constraint: Option<crate::constraint::JsonObjectConstraint>,
    ttft: Option<Duration>,
    decode_duration: Duration,
    evaluations: usize,
}

impl HybridOutput {
    fn new(
        options: &GenerateOptions,
        vocabulary: usize,
        constraint: Option<crate::constraint::JsonObjectConstraint>,
    ) -> Self {
        Self {
            tokens: Vec::with_capacity(options.max_tokens),
            logits: Vec::new(),
            row: vec![0.0; vocabulary],
            constraint,
            ttft: None,
            decode_duration: Duration::ZERO,
            evaluations: 0,
        }
    }

    fn result(
        self,
        prompt: &[u32],
        prefill_duration: Duration,
        method: PrefillMethod,
        workspace: PrefillWorkspace,
        termination: GenerationTermination,
    ) -> GenerationResult {
        GenerationResult {
            prompt_tokens: prompt.to_vec(),
            stats: GenerationStats {
                prompt_tokens: prompt.len(),
                emitted_tokens: self.tokens.len(),
                decode_evaluations: self.evaluations,
                prefill_duration,
                ttft_duration: self.ttft,
                decode_duration: self.decode_duration,
                verify_duration: Duration::ZERO,
                cancelled: termination == GenerationTermination::Cancelled,
                prefill_method: method,
                prefill_workspace: workspace,
                speculation: SpeculationStats::default(),
            },
            tokens: self.tokens,
            logits: self.logits,
            decode_profile: None,
            termination,
        }
    }
}

impl<B: Backend> Runtime<B> {
    /// Prepares each hybrid session's KV append before any batch mutation.
    ///
    /// Each tuple contains a session and its number of appended positions. Decode
    /// uses one position per session. Empty input succeeds without changes.
    /// Growth charges the session's allocation context before allocating buffers.
    ///
    /// Failure reports the zero-based input index and preserves the source error.
    /// Every session keeps its pending range, segment layout, revisions, contents,
    /// and live charges. No session is poisoned; the failure effect is `Unchanged`.
    ///
    /// Success leaves pending appends for the forward pass. Matching positions,
    /// counts, and tail ownership reuse them without further KV allocation.
    /// Preparation precedes retained-logit clearing, digest flushing, batch
    /// workspace allocation, and sampler-feedback changes. After a rejection, the
    /// caller removes the failed row and prepares the remaining rows again before
    /// their forward pass.
    pub fn prepare_hybrid_batch_kv(
        &mut self,
        rows: &mut [(&mut GenerationSession<B>, NonZeroUsize)],
    ) -> Result<(), RowKvAdmissionError> {
        let mut sequences = Vec::new();
        sequences.try_reserve_exact(rows.len()).map_err(|error| {
            RowKvAdmissionError::new(
                0,
                BackendError::operation("allocate hybrid KV admission rows", error).into(),
            )
        })?;
        for (row, (session, count)) in rows.iter_mut().enumerate() {
            session
                .check_model(&self.model_identity)
                .map_err(|source| RowKvAdmissionError::new(row, source))?;
            let Some(SequenceState::Hybrid(state)) = session.state.as_mut() else {
                return Err(RowKvAdmissionError::new(
                    row,
                    RuntimeError::SessionModelMismatch,
                ));
            };
            sequences.push((state, *count));
        }
        prepare_kv_rows(&mut self.backend, &mut sequences)
            .map_err(|(row, source)| RowKvAdmissionError::new(row, source.into()))
    }

    pub(super) fn hybrid_prefill_method(&self) -> Option<PrefillMethod> {
        self.model.weights.hybrid_layers().map(|_| {
            if self.backend.hybrid_prefill_supported() {
                self.backend.prefill_method()
            } else {
                PrefillMethod::SequentialDecode
            }
        })
    }

    pub(super) fn hybrid_prefill_reuse_tokens(
        &self,
        session: &GenerationSession<B>,
        prompt: &[u32],
        dtype: KvCacheDtype,
    ) -> usize {
        if hybrid_prefix_reusable(session, prompt, dtype) {
            session.evaluated_tokens.len()
        } else {
            0
        }
    }

    pub(super) fn try_begin_hybrid_prefill(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> std::ops::ControlFlow<Result<PendingPrefill<B>, RuntimeError>, GenerateOptions> {
        if self.model.weights.hybrid_layers().is_some() {
            return std::ops::ControlFlow::Break(
                self.begin_hybrid_prefill(
                    session,
                    prompt_tokens,
                    options,
                    KvAdmission::PromptOnly,
                    requested_method,
                )
                .map_err(|error| {
                    error.with_session_failure_effect(SessionFailureEffect::Unchanged)
                }),
            );
        }
        std::ops::ControlFlow::Continue(options)
    }

    fn begin_hybrid_prefill(
        &mut self,
        source: &mut GenerationSession<B>,
        prompt: &[u32],
        options: GenerateOptions,
        admission: KvAdmission,
        requested_method: Option<PrefillMethod>,
    ) -> Result<PendingPrefill<B>, RuntimeError> {
        self.validate_hybrid_request(prompt, &options)?;
        let _metadata = self
            .staging
            .reserve(hybrid_prefill_metadata::<B>(prompt.len())?)
            .map_err(BackendError::from)?;
        let (mut candidate, loan) = self.prepare_hybrid_session_with_reservation(
            source,
            prompt,
            &options,
            admission,
            requested_method,
        )?;
        let pending = match hybrid_pending_prefill(
            &self.backend,
            source,
            &mut candidate,
            prompt,
            options,
            requested_method,
        ) {
            Ok(pending) => pending,
            Err(error) => {
                reclaim_hybrid_kv(source, &mut candidate, loan);
                return Err(error);
            }
        };
        self.discard_session(source)?;
        Ok(pending)
    }

    pub(super) fn advance_hybrid_prefill<C>(
        &mut self,
        prompt: &[u32],
        mut layout: HybridPrefillLayout<'_>,
        state: &mut HybridSequence<B>,
        buffers: &mut RowWorkspace<B>,
        budget: usize,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        state.reserve_kv(&mut self.backend, prompt.len())?;
        let initial_position = state.position();
        if initial_position > prompt.len() {
            return Err(RuntimeError::SessionModelMismatch);
        }
        let mut was_cancelled = false;
        let end = initial_position.saturating_add(budget).min(prompt.len());
        while state.position() < end
            && (state.position() == initial_position || layout.fits(state.position(), end))
        {
            if cancelled() {
                was_cancelled = true;
                break;
            }
            self.advance_hybrid_prefill_step(prompt, &mut layout, state, buffers, end)?;
        }
        Ok(PrefillExecution {
            processed_tokens: state.position() - initial_position,
            cancelled: was_cancelled,
            complete: state.position() == prompt.len(),
            workspace: hybrid_row_workspace(buffers)?,
            prefill_method: hybrid_execution_method(&self.backend, buffers),
        })
    }

    fn advance_hybrid_prefill_step(
        &mut self,
        prompt: &[u32],
        layout: &mut HybridPrefillLayout<'_>,
        state: &mut HybridSequence<B>,
        buffers: &mut RowWorkspace<B>,
        end: usize,
    ) -> Result<(), RuntimeError> {
        let start = state.position();
        if start >= layout.decode_from {
            self.compact_hybrid_rows(buffers)?;
        }
        let rows = buffers.prefill_chunk_rows();
        let next = layout.next_position(start, end, rows, buffers.capacity());
        self.advance_hybrid_prefill_chunk(state, buffers, &prompt[start..next])?;
        if rows.is_some() {
            layout.record(start, next)?;
        }
        Ok(())
    }

    fn advance_hybrid_prefill_chunk(
        &mut self,
        state: &mut HybridSequence<B>,
        buffers: &mut RowWorkspace<B>,
        tokens: &[u32],
    ) -> Result<(), RuntimeError> {
        let Some(chunk_rows) = buffers.prefill_chunk_rows() else {
            return forward_rows(
                &mut self.backend,
                &self.model.weights,
                RowPlan::Decode {
                    sequences: &mut [&mut *state],
                },
                buffers,
                tokens,
            )
            .map_err(Into::into);
        };
        let start = Instant::now();
        forward_rows(
            &mut self.backend,
            &self.model.weights,
            RowPlan::Prefill { sequence: state },
            buffers,
            tokens,
        )?;
        if let Err(error) = self.backend.synchronize() {
            state.poison();
            return Err(error.into());
        }
        buffers.set_prefill_chunk_rows(adapt_hybrid_prefill_chunk(chunk_rows, start.elapsed()))?;
        Ok(())
    }

    pub(super) fn plan_hybrid_session_replay(
        &self,
        source: &GenerationSession<B>,
        prompt: &[u32],
        options: &GenerateOptions,
    ) -> Result<SessionReplay, RuntimeError> {
        self.validate_hybrid_request(prompt, options)?;
        Ok(hybrid_replay(
            source,
            prompt,
            hybrid_prefix_reusable(source, prompt, options.kv_cache_dtype),
        ))
    }

    pub(super) fn checked_hybrid_attention(
        &self,
        dtype: KvCacheDtype,
    ) -> Result<AttentionShape, RuntimeError> {
        let (config, _) = self
            .model
            .weights
            .hybrid_layers()
            .ok_or(RuntimeError::SessionModelMismatch)?;
        let shape = config.attention_shape()?;
        if !self.backend.hybrid_attention_supported(shape, dtype) {
            return Err(RuntimeError::HybridExecutionUnsupported(
                "requested attention shape or KV storage",
            ));
        }
        Ok(shape)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_hybrid_session<F, C, S>(
        &mut self,
        source: &mut GenerationSession<B>,
        prompt: &[u32],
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
        self.validate_hybrid_request(prompt, &options)?;
        let _metadata = self
            .staging
            .reserve(hybrid_request_metadata::<B>(
                prompt.len(),
                &options,
                self.vocab_size(),
            )?)
            .map_err(BackendError::from)?;
        let admission = KvAdmission::PromptAndOutput {
            max_tokens: options.max_tokens,
        };
        let (mut candidate, loan) = self
            .prepare_hybrid_session_with_reservation(source, prompt, &options, admission, None)?;
        let result = self
            .run_hybrid_generation(
                &mut candidate,
                prompt,
                &options,
                constraint,
                on_token,
                cancelled,
                stopped,
            )
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged));
        self.settle_hybrid_generation(source, candidate, loan, result)
    }

    /// Replaces the source with a completed candidate, or returns lent KV segments to it.
    ///
    /// A cancelled generation then discards the source.
    fn settle_hybrid_generation(
        &mut self,
        source: &mut GenerationSession<B>,
        mut candidate: GenerationSession<B>,
        loan: Option<KvLoan>,
        result: Result<GenerationResult, RuntimeError>,
    ) -> Result<GenerationResult, RuntimeError> {
        if matches!(&result, Ok(done) if done.termination != GenerationTermination::Cancelled) {
            // A live fork already owns a copy. Fresh and restored candidates start empty.
            if candidate.last_replay.reused_tokens == 0 {
                candidate.logit_digest_mode = source.logit_digest_mode;
                candidate.logit_digests = source.logit_digests.clone();
            }
            *source = candidate;
            return result;
        }
        reclaim_hybrid_kv(source, &mut candidate, loan);
        if result.is_ok() {
            self.discard_session(source)?;
        }
        result
    }

    fn validate_hybrid_request(
        &self,
        prompt: &[u32],
        options: &GenerateOptions,
    ) -> Result<(), RuntimeError> {
        self.validate_generation_options(options, prompt)?;
        self.validate_generation_tokens(prompt)?;
        self.generation_context_bucket(prompt.len(), options.max_tokens)?;
        let attention = self.checked_hybrid_attention(options.kv_cache_dtype)?;
        let requested = prompt
            .len()
            .saturating_add(options.max_tokens.saturating_sub(1));
        let capacity = self.hybrid_sequence_limit(attention);
        if requested > capacity {
            return Err(RuntimeError::ContextCapacity {
                requested,
                capacity,
            });
        }
        if options.speculation != Speculation::Disabled {
            return Err(RuntimeError::HybridExecutionUnsupported(
                "speculative verification",
            ));
        }
        if options.decode_profile != DecodeProfileMode::Disabled {
            return Err(RuntimeError::HybridExecutionUnsupported("decode profiling"));
        }
        Ok(())
    }

    fn new_hybrid_state(&mut self, dtype: KvCacheDtype) -> Result<HybridSequence<B>, RuntimeError> {
        let attention = self.checked_hybrid_attention(dtype)?;
        let context_limit = self.hybrid_sequence_limit(attention);
        let (config, _) = self
            .model
            .weights
            .hybrid_layers()
            .ok_or(RuntimeError::SessionModelMismatch)?;
        HybridSequence::new(
            &mut self.backend,
            config.slots(),
            attention,
            context_limit,
            config.recurrent_shape()?,
            dtype,
            self.staging.clone(),
        )
        .map_err(Into::into)
    }

    fn new_hybrid_session(
        &mut self,
        dtype: KvCacheDtype,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        let state = self.new_hybrid_state(dtype)?;
        let buffers = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            NonZeroUsize::MIN,
            LogitRows::All,
        )?;
        let mut session = GenerationSession::new();
        session.model_identity = Some(self.model_identity.clone());
        session.allocation_context = state.attention().allocation_context();
        session.state = Some(SequenceState::Hybrid(state));
        session.activations = Some(SessionBuffers::Hybrid(Box::new(buffers)));
        Ok(session)
    }

    /// Builds the candidate session and lends it the source KV segments when it forks the source.
    ///
    /// The caller passes the loan to [`reclaim_hybrid_kv`] unless the candidate replaces the
    /// source.
    fn prepare_hybrid_session(
        &mut self,
        source: &mut GenerationSession<B>,
        prompt: &[u32],
        options: &GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> Result<(GenerationSession<B>, Option<KvLoan>), RuntimeError> {
        if matches!(source.state, Some(SequenceState::Dense(_))) {
            return Err(RuntimeError::SessionModelMismatch);
        }
        let reusable = hybrid_prefix_reusable(source, prompt, options.kv_cache_dtype);
        let mut candidate = if reusable {
            self.fork_session(source)?
        } else {
            self.new_hybrid_session(options.kv_cache_dtype)?
        };
        candidate.last_replay = hybrid_replay(source, prompt, reusable);
        candidate.pending_fork = None;
        candidate.pending_wake = None;
        let reuse_class = candidate.last_replay.reuse_class;
        candidate.prefill_boundary = hybrid_replay_boundary(source, prompt, reuse_class);
        candidate.prefill_chunks = if candidate.prefill_boundary == 0 {
            Vec::new()
        } else {
            copy_session_tokens(&source.prefill_chunks)?
        };
        candidate.mirostat = source.mirostat;
        candidate.mirostat = Self::restore_mirostat(&mut candidate, options, reuse_class);
        // A known checkpoint without chunks ran the prefix through decode rows.
        let method = if reuse_class == SessionReuseClass::RestoreReplay
            && candidate.prefill_boundary > 0
            && source.prefill_boundary > 0
            && source.prefill_chunks.is_empty()
        {
            Some(PrefillMethod::SequentialDecode)
        } else {
            requested_method
        };
        self.prepare_hybrid_prefill_workspace(&mut candidate, prompt.len(), options, method)?;
        let loan = reusable
            .then(|| lend_hybrid_kv(source, &mut candidate))
            .flatten();
        Ok((candidate, loan))
    }

    /// Builds the candidate session and reserves its admitted KV end.
    ///
    /// A failed reservation returns lent segments to the source before the error.
    fn prepare_hybrid_session_with_reservation(
        &mut self,
        source: &mut GenerationSession<B>,
        prompt: &[u32],
        options: &GenerateOptions,
        admission: KvAdmission,
        requested_method: Option<PrefillMethod>,
    ) -> Result<(GenerationSession<B>, Option<KvLoan>), RuntimeError> {
        let (mut candidate, loan) =
            self.prepare_hybrid_session(source, prompt, options, requested_method)?;
        let reserved = admission
            .end(prompt.len())
            .and_then(|end| self.reserve_hybrid_session_kv(&mut candidate, end));
        if let Err(error) = reserved {
            reclaim_hybrid_kv(source, &mut candidate, loan);
            return Err(error);
        }
        Ok((candidate, loan))
    }

    fn prepare_hybrid_prefill_workspace(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: usize,
        options: &GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> Result<(), RuntimeError> {
        let reused = session.evaluated_tokens.len();
        if prompt_tokens == reused
            || !self.backend.hybrid_prefill_supported()
            || self.backend.prefill_method() == PrefillMethod::SequentialDecode
            || requested_method == Some(PrefillMethod::SequentialDecode)
            || self.generation_prefill_numerics(options, reused)
                != Some(PrefillNumerics::BackendPreferred)
        {
            return Ok(());
        }
        let rows = NonZeroUsize::new(hybrid_prefill_rows(
            prompt_tokens - reused,
            options.prefill_chunk_tokens,
        ))
        .ok_or(RuntimeError::SizeOverflow)?;
        let buffers = RowWorkspace::new_prefill(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            rows,
            prompt_tokens,
        )?;
        session.activations = Some(SessionBuffers::Hybrid(Box::new(buffers)));
        Ok(())
    }

    /// Preallocates a hybrid session's private tail for `tokens` decode appends.
    ///
    /// Steady decode within the admitted end of a sequence that owns its tail
    /// does not grow KV storage. Sharing the tail or appending beyond that end
    /// retains the existing on-demand growth. This method does not set a hard cap.
    /// Branch-group parents use prompt-only prefill; each child reserves its own
    /// output allowance. Allocations use the existing KV memory ledger.
    pub fn reserve_hybrid_decode(
        &mut self,
        session: &mut GenerationSession<B>,
        tokens: NonZeroUsize,
    ) -> Result<(), RuntimeError> {
        session.check_model(&self.model_identity)?;
        let (state, _) = hybrid_buffers(session)?;
        let end = KvAdmission::PromptAndOutput {
            max_tokens: tokens.get(),
        }
        .end(state.position())?;
        let capacity = state.attention().shape.max_context();
        if end > capacity {
            return Err(RuntimeError::ContextCapacity {
                requested: end,
                capacity,
            });
        }
        state.reserve_kv(&mut self.backend, end)?;
        Ok(())
    }

    fn reserve_hybrid_session_kv(
        &mut self,
        session: &mut GenerationSession<B>,
        end_position: usize,
    ) -> Result<(), RuntimeError> {
        let (state, buffers) = hybrid_buffers(session)?;
        let end = end_position.min(state.attention().shape.max_context());
        state.reserve_kv(&mut self.backend, end)?;
        if buffers.prefill_chunk_rows().is_some() && state.position() < end {
            let range = state.prepare_append(&mut self.backend, end - state.position())?;
            let result = self.prepare_hybrid_prefill_views(state, range);
            state.kv_mut().discard_pending_range();
            result?;
        }
        Ok(())
    }

    fn prepare_hybrid_prefill_views(
        &mut self,
        state: &mut HybridSequence<B>,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        let (config, _) = self
            .model
            .weights
            .hybrid_layers()
            .ok_or(RuntimeError::SessionModelMismatch)?;
        let shape = state.attention().shape;
        for slot in config.slots() {
            if let crate::model::HybridLayerSlot::FullAttention { kv_index } = *slot {
                self.backend
                    .prepare_kv_write_span(state.kv_mut().write_span(kv_index, range)?, shape)?;
                let spans = state.attention().read_spans(kv_index)?;
                self.backend
                    .prepare_kv_read_view(KvReadView::new(&spans)?, shape)?;
            }
        }
        Ok(())
    }

    fn advance_hybrid_session(
        &mut self,
        session: &mut GenerationSession<B>,
        token: u32,
    ) -> Result<(), RuntimeError> {
        session
            .evaluated_tokens
            .try_reserve(1)
            .map_err(|error| BackendError::operation("reserve hybrid token history", error))?;
        let (state, buffers) = hybrid_buffers(session)?;
        forward_rows(
            &mut self.backend,
            &self.model.weights,
            RowPlan::Decode {
                sequences: &mut [&mut *state],
            },
            buffers,
            &[token],
        )?;
        let position = state.position();
        session.evaluated_tokens.push(token);
        session.retained_logits_position = Some(position);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_generation<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt: &[u32],
        options: &GenerateOptions,
        constraint: Option<crate::constraint::JsonObjectConstraint>,
        mut on_token: F,
        mut cancelled: C,
        mut stopped: S,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let start = Instant::now();
        let method = hybrid_session_prefill_method(&self.backend, session, prompt.len())?;
        let workspace = hybrid_workspace(session)?;
        if !self.prefill_hybrid_session(session, prompt, &mut cancelled)? {
            return Ok(cancelled_result(
                prompt.to_vec(),
                start.elapsed(),
                method,
                workspace,
            ));
        }
        let prefill_duration = start.elapsed();
        self.compact_hybrid_prefill_buffers(
            session
                .activations
                .as_mut()
                .ok_or(RuntimeError::SessionModelMismatch)?,
        )?;
        if session.prefill_boundary == 0 {
            session.prefill_boundary = prompt.len();
        }
        let mut output = HybridOutput::new(options, self.vocab_size(), constraint);
        let termination = self.decode_hybrid_session(
            session,
            options,
            &mut output,
            start,
            &mut on_token,
            &mut cancelled,
            &mut stopped,
        )?;
        self.backend.synchronize()?;
        Ok(output.result(prompt, prefill_duration, method, workspace, termination))
    }

    pub(super) fn compact_hybrid_prefill_buffers(
        &mut self,
        activations: &mut SessionBuffers<B>,
    ) -> Result<(), RuntimeError> {
        let SessionBuffers::Hybrid(buffers) = activations else {
            return Ok(());
        };
        self.compact_hybrid_rows(buffers)
    }

    fn compact_hybrid_rows(&mut self, buffers: &mut RowWorkspace<B>) -> Result<(), RuntimeError> {
        if buffers.prefill_chunk_rows().is_none() {
            return Ok(());
        }
        let mut decode = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            NonZeroUsize::MIN,
            LogitRows::All,
        )?;
        decode.retain_logit_row(&mut self.backend, buffers.logits(1)?, 0)?;
        *buffers = decode;
        Ok(())
    }

    fn prefill_hybrid_session<C: FnMut() -> bool>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt: &[u32],
        cancelled: &mut C,
    ) -> Result<bool, RuntimeError> {
        let start = session.evaluated_tokens.len();
        session
            .evaluated_tokens
            .try_reserve(prompt.len().saturating_sub(start))
            .map_err(|error| BackendError::operation("reserve hybrid token history", error))?;
        let decode_from = hybrid_replay_decode_from(
            session.last_replay.reuse_class,
            start,
            session.prefill_boundary,
            prompt.len(),
        );
        let mut chunks = std::mem::take(&mut session.prefill_chunks);
        let (state, buffers) = hybrid_buffers(session)?;
        let layout = HybridPrefillLayout {
            chunks: &mut chunks,
            decode_from,
        };
        let execution =
            self.advance_hybrid_prefill(prompt, layout, state, buffers, usize::MAX, cancelled);
        let end = state.position();
        session.prefill_chunks = chunks;
        let execution = execution?;
        session
            .evaluated_tokens
            .extend_from_slice(&prompt[start..end]);
        session.retained_logits_position = Some(end);
        Ok(!execution.cancelled && !cancelled())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_hybrid_session<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        output: &mut HybridOutput,
        start: Instant,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
    ) -> Result<GenerationTermination, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        loop {
            self.hybrid_decode_step(session, output)?;
            let token = self.sample_hybrid_session(session, options, output)?;
            emit(&self.model, token, &mut output.tokens, on_token)?;
            output.ttft.get_or_insert_with(|| start.elapsed());
            if let Some(termination) = Self::poll_generation_termination(cancelled, stopped) {
                return Ok(termination);
            }
            if self.model.stop_tokens().contains(token) || output.tokens.len() == options.max_tokens
            {
                return Ok(GenerationTermination::Completed);
            }
        }
    }

    fn hybrid_decode_step(
        &mut self,
        session: &mut GenerationSession<B>,
        output: &mut HybridOutput,
    ) -> Result<(), RuntimeError> {
        if let Some(&token) = output.tokens.last() {
            let start = Instant::now();
            self.advance_hybrid_session(session, token)?;
            output.decode_duration += start.elapsed();
            output.evaluations += 1;
        }
        Ok(())
    }

    fn sample_hybrid_session(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        output: &mut HybridOutput,
    ) -> Result<u32, RuntimeError> {
        let start = Instant::now();
        let token = if Self::uses_host_sampling(options, output.constraint.is_some()) {
            self.sample_hybrid_host(session, options, output)?
        } else {
            let (_, buffers) = hybrid_buffers(session)?;
            let step = buffers.selection_step(&mut self.backend, 1, RowSelection::Argmax, false)?;
            let token = checked_sample_token(step.words[0])?;
            self.capture_hybrid_logits(session, options.logit_capture, token, output)?;
            token
        };
        if !output.tokens.is_empty() {
            output.decode_duration += start.elapsed();
        }
        Ok(token)
    }

    /// Evaluates one hybrid decode token and samples the next token greedily.
    ///
    /// Returns the next token and, when enabled, the digest of the same raw logits.
    /// The session must have completed prefill.
    /// A failed step read poisons the session, and later steps return an error.
    pub fn advance_hybrid_greedy_session(
        &mut self,
        session: &mut GenerationSession<B>,
        token: u32,
        digests: LogitDigests,
    ) -> Result<(u32, Option<[u8; 32]>), RuntimeError> {
        let context = self.effective_allocation_context(&session.allocation_context)?;
        session.bind_allocation_context(context.clone());
        let mut scope = self.allocation_scope(&context)?;
        scope.advance_hybrid_greedy_session_scoped(session, token, digests)
    }

    fn advance_hybrid_greedy_session_scoped(
        &mut self,
        session: &mut GenerationSession<B>,
        token: u32,
        digests: LogitDigests,
    ) -> Result<(u32, Option<[u8; 32]>), RuntimeError> {
        session.check_model(&self.model_identity)?;
        self.validate_generation_tokens(&[token])?;
        self.advance_hybrid_session(session, token)?;
        let (state, buffers) = hybrid_buffers(session)?;
        // The forward committed KV and token history before this read surfaced its status.
        let step = buffers
            .selection_step(
                &mut self.backend,
                1,
                RowSelection::Argmax,
                digests == LogitDigests::Enabled,
            )
            .inspect_err(|_| state.poison())?;
        let token = checked_sample_token(step.words[0])?;
        let digest = step.digests.first().map(logit_digest_from_words);
        Ok((token, digest))
    }

    fn sample_hybrid_host(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        output: &mut HybridOutput,
    ) -> Result<u32, RuntimeError> {
        let (_, buffers) = hybrid_buffers(session)?;
        self.backend
            .read_f32(buffers.logit_buffer(), &mut output.row)?;
        self.sample_on_host(
            options,
            SamplerRng::new(options.seed),
            session.evaluated_tokens.len() - 1,
            &mut output.row,
            &mut output.logits,
            &session.evaluated_tokens,
            session.mirostat.as_mut(),
            output.constraint.as_mut(),
        )
    }

    fn capture_hybrid_logits(
        &mut self,
        session: &mut GenerationSession<B>,
        capture: LogitCapture,
        token: u32,
        output: &mut HybridOutput,
    ) -> Result<(), RuntimeError> {
        if let LogitCapture::Top(count) = capture {
            let (_, buffers) = hybrid_buffers(session)?;
            self.backend
                .read_f32(buffers.logit_buffer(), &mut output.row)?;
            output.logits.push(LogitSnapshot {
                input_position: session.evaluated_tokens.len() - 1,
                sampled_token: token,
                top: top_logits(&output.row, count.get())?,
            });
        }
        Ok(())
    }

    pub(super) fn evaluate_hybrid_logits_window<
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    >(
        &mut self,
        window: &[u32],
        start: usize,
        dtype: KvCacheDtype,
        logits: &mut [f32],
        callback: &mut F,
    ) -> Result<usize, RuntimeError> {
        let width =
            NonZeroUsize::new((window.len() - 1).min(8)).ok_or(RuntimeError::SizeOverflow)?;
        let (mut host, _reservation) =
            staged_logit_rows(&self.staging, width.get(), self.vocab_size())?;
        let (mut state, mut work) = self.hybrid_evaluation_state(dtype, width, window.len() - 1)?;
        for (index, tokens) in window[..window.len() - 1].chunks(width.get()).enumerate() {
            forward_rows(
                &mut self.backend,
                &self.model.weights,
                RowPlan::Chunk {
                    sequence: &mut state,
                },
                &mut work,
                tokens,
            )?;
            self.backend.read_f32(work.logit_buffer(), &mut host)?;
            for (offset, row) in host
                .chunks_exact(work.plan().vocabulary)
                .take(tokens.len())
                .enumerate()
            {
                logits.copy_from_slice(row);
                callback(start + index * width.get() + offset + 1, logits)?;
            }
        }
        Ok(window.len() - 1)
    }

    pub(super) fn evaluate_hybrid_tail_logits_arm(
        &mut self,
        tokens: &[u32],
        tail_rows: usize,
        dtype: KvCacheDtype,
        arm: HybridTailLogitArm,
    ) -> Result<HybridTailLogitReport, RuntimeError> {
        self.validate_hybrid_tail_logits(tokens, tail_rows, arm)?;
        let method = match arm {
            HybridTailLogitArm::Sequential => PrefillMethod::SequentialDecode,
            HybridTailLogitArm::Chunked => self.prefill_method(),
        };
        let mut options = GenerateOptions::greedy(0);
        options.kv_cache_dtype = dtype;
        self.validate_prefill_method(&GenerationSession::new(), tokens, method, &options)?;
        let scored_rows = tokens.len() - 1;
        let prefix_rows = scored_rows - tail_rows;
        let vocabulary = self.vocab_size();
        let mut state = self.admit_hybrid_tail_state(dtype, scored_rows)?;
        let mut logits = vec![0.0; tail_logit_elements(tail_rows, vocabulary)?];
        let mut chunk_sizes =
            Vec::with_capacity(tail_forward_capacity(prefix_rows, tail_rows, arm));
        let evaluation = HybridTailEvaluation {
            tokens,
            prefix_rows,
            tail_rows,
            vocabulary,
            state: &mut state,
            logits: &mut logits,
            chunk_sizes: &mut chunk_sizes,
        };
        let (prefix_duration, tail_duration, prefill_method) = match arm {
            HybridTailLogitArm::Sequential => self.evaluate_hybrid_tail_sequential(evaluation)?,
            HybridTailLogitArm::Chunked => self.evaluate_hybrid_tail_chunked(evaluation)?,
        };
        Ok(HybridTailLogitReport {
            logits,
            scored_row_start: prefix_rows,
            scored_row_end: scored_rows,
            prefix_duration,
            tail_duration,
            prefill_method,
            chunk_sizes,
        })
    }

    fn admit_hybrid_tail_state(
        &mut self,
        dtype: KvCacheDtype,
        rows: usize,
    ) -> Result<HybridSequence<B>, RuntimeError> {
        let mut state = self.new_hybrid_state(dtype)?;
        state.reserve_kv(&mut self.backend, rows)?;
        self.prepare_hybrid_tail_views(&mut state, rows)?;
        Ok(state)
    }

    fn prepare_hybrid_tail_views(
        &mut self,
        state: &mut HybridSequence<B>,
        rows: usize,
    ) -> Result<(), RuntimeError> {
        let range = state.prepare_append(&mut self.backend, rows)?;
        let result = self.prepare_hybrid_prefill_views(state, range);
        state.kv_mut().discard_pending_range();
        result
    }

    fn validate_hybrid_tail_logits(
        &self,
        tokens: &[u32],
        tail_rows: usize,
        arm: HybridTailLogitArm,
    ) -> Result<(), RuntimeError> {
        if tokens.len() < 2 {
            return Err(RuntimeError::TooFewEvalTokens);
        }
        if tail_rows == 0 {
            return Err(RuntimeError::EmptyTailLogitRows);
        }
        let available = tokens.len() - 1;
        if tail_rows > available {
            return Err(RuntimeError::TailLogitRowsExceeded {
                requested: tail_rows,
                available,
            });
        }
        if tokens.len() > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: tokens.len(),
                capacity: self.model.config.context_length,
            });
        }
        self.validate_eval_vocab(tokens)?;
        if arm == HybridTailLogitArm::Chunked
            && (!self.backend.hybrid_prefill_supported()
                || self.backend.prefill_method() == PrefillMethod::SequentialDecode)
        {
            return Err(RuntimeError::HybridExecutionUnsupported(
                "chunked tail logit evaluation",
            ));
        }
        Ok(())
    }

    fn evaluate_hybrid_tail_sequential(
        &mut self,
        evaluation: HybridTailEvaluation<'_, B>,
    ) -> Result<(Duration, Duration, PrefillMethod), RuntimeError> {
        let HybridTailEvaluation {
            tokens,
            prefix_rows,
            tail_rows,
            vocabulary,
            state,
            logits,
            chunk_sizes,
        } = evaluation;
        let prefix_capacity = NonZeroUsize::new(prefix_rows.clamp(1, 8)).unwrap();
        let tail_capacity = NonZeroUsize::new(tail_rows.clamp(1, 8)).unwrap();
        let mut prefix = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            prefix_capacity,
            LogitRows::Last,
        )?;
        let mut tail = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            tail_capacity,
            LogitRows::All,
        )?;
        let mut tail_host = vec![0.0; tail_logit_elements(tail_capacity.get(), vocabulary)?];
        let prefix_duration = self.run_hybrid_tail_rows(
            &tokens[..prefix_rows],
            HybridTailRun {
                state: &mut *state,
                workspace: &mut prefix,
                plan: RowPlanKind::Chunk,
                vocabulary,
                logits: &mut [],
                chunk_sizes,
                host: None,
            },
        )?;
        let tail_duration = self.run_hybrid_tail_rows(
            &tokens[prefix_rows..prefix_rows + tail_rows],
            HybridTailRun {
                state: &mut *state,
                workspace: &mut tail,
                plan: RowPlanKind::Chunk,
                vocabulary,
                logits,
                chunk_sizes,
                host: Some(&mut tail_host),
            },
        )?;
        Ok((
            prefix_duration,
            tail_duration,
            PrefillMethod::SequentialDecode,
        ))
    }

    fn evaluate_hybrid_tail_chunked(
        &mut self,
        evaluation: HybridTailEvaluation<'_, B>,
    ) -> Result<(Duration, Duration, PrefillMethod), RuntimeError> {
        let HybridTailEvaluation {
            tokens,
            prefix_rows,
            tail_rows,
            vocabulary,
            state,
            logits,
            chunk_sizes,
        } = evaluation;
        let prefix_capacity =
            NonZeroUsize::new(prefix_rows.clamp(1, HYBRID_PREFILL_CHUNK_TOKENS)).unwrap();
        let tail_capacity =
            NonZeroUsize::new(tail_rows.clamp(1, HYBRID_PREFILL_CHUNK_TOKENS)).unwrap();
        let plan_capacity =
            NonZeroUsize::new(prefix_capacity.get().max(tail_capacity.get())).unwrap();
        let mut prefix = RowWorkspace::new_prefill_with_logits_plan_rows(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            prefix_capacity,
            plan_capacity,
            tokens.len(),
            LogitRows::Last,
        )?;
        let mut tail = RowWorkspace::new_prefill_with_logits_plan_rows(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            tail_capacity,
            plan_capacity,
            tokens.len(),
            LogitRows::All,
        )?;
        let mut tail_host = vec![0.0; tail_logit_elements(tail_capacity.get(), vocabulary)?];
        let prefix_duration = self.run_hybrid_tail_rows(
            &tokens[..prefix_rows],
            HybridTailRun {
                state: &mut *state,
                workspace: &mut prefix,
                plan: RowPlanKind::Prefill,
                vocabulary,
                logits: &mut [],
                chunk_sizes,
                host: None,
            },
        )?;
        if prefix_rows > 0 {
            if let Some(rows) = prefix.prefill_chunk_rows() {
                let rows = rows.min(tail_capacity);
                tail.set_prefill_chunk_rows(rows)?;
            }
        }
        let tail_duration = self.run_hybrid_tail_rows(
            &tokens[prefix_rows..prefix_rows + tail_rows],
            HybridTailRun {
                state: &mut *state,
                workspace: &mut tail,
                plan: RowPlanKind::Prefill,
                vocabulary,
                logits,
                chunk_sizes,
                host: Some(&mut tail_host),
            },
        )?;
        Ok((
            prefix_duration,
            tail_duration,
            self.backend.prefill_method(),
        ))
    }

    fn run_hybrid_tail_rows(
        &mut self,
        tokens: &[u32],
        mut job: HybridTailRun<'_, B>,
    ) -> Result<Duration, RuntimeError> {
        let capacity = job.workspace.capacity().get();
        self.backend.synchronize()?;
        let start = Instant::now();
        let mut processed = 0_usize;
        while processed < tokens.len() {
            let capacity = job
                .workspace
                .prefill_chunk_rows()
                .map_or(capacity, NonZeroUsize::get);
            let count = capacity.min(tokens.len() - processed);
            let block = &tokens[processed..processed + count];
            job.chunk_sizes.push(count);
            self.run_hybrid_tail_block(&mut job, block, count, processed, capacity)?;
            processed += count;
        }
        self.backend.synchronize()?;
        Ok(start.elapsed())
    }

    fn run_hybrid_tail_block(
        &mut self,
        job: &mut HybridTailRun<'_, B>,
        block: &[u32],
        count: usize,
        output_row: usize,
        capacity: usize,
    ) -> Result<(), RuntimeError> {
        let chunk_start = Instant::now();
        self.forward_hybrid_tail_block(job, block)?;
        self.adapt_hybrid_tail_block(job, capacity, chunk_start)?;
        self.capture_hybrid_tail_block(job, count, output_row)
    }

    fn forward_hybrid_tail_block(
        &mut self,
        job: &mut HybridTailRun<'_, B>,
        block: &[u32],
    ) -> Result<(), RuntimeError> {
        match job.plan {
            RowPlanKind::Chunk => forward_rows(
                &mut self.backend,
                &self.model.weights,
                RowPlan::Chunk {
                    sequence: &mut *job.state,
                },
                job.workspace,
                block,
            )?,
            RowPlanKind::Prefill => forward_rows(
                &mut self.backend,
                &self.model.weights,
                RowPlan::Prefill {
                    sequence: &mut *job.state,
                },
                job.workspace,
                block,
            )?,
        }
        Ok(())
    }

    fn adapt_hybrid_tail_block(
        &mut self,
        job: &mut HybridTailRun<'_, B>,
        capacity: usize,
        started: Instant,
    ) -> Result<(), RuntimeError> {
        if job.plan == RowPlanKind::Prefill && job.logits.is_empty() {
            self.backend.synchronize()?;
            let rows =
                adapt_hybrid_prefill_chunk(NonZeroUsize::new(capacity).unwrap(), started.elapsed());
            job.workspace.set_prefill_chunk_rows(rows)?;
        }
        Ok(())
    }

    fn capture_hybrid_tail_block(
        &mut self,
        job: &mut HybridTailRun<'_, B>,
        rows: usize,
        output_row: usize,
    ) -> Result<(), RuntimeError> {
        let Some(host) = job.host.as_deref_mut() else {
            return Ok(());
        };
        self.backend.synchronize()?;
        self.read_hybrid_tail_block(
            job.workspace,
            rows,
            job.vocabulary,
            job.logits,
            output_row,
            host,
        )
    }

    fn read_hybrid_tail_block(
        &mut self,
        workspace: &RowWorkspace<B>,
        rows: usize,
        vocabulary: usize,
        logits: &mut [f32],
        output_row: usize,
        host: &mut [f32],
    ) -> Result<(), RuntimeError> {
        self.backend.read_f32(workspace.logit_buffer(), host)?;
        let start = output_row
            .checked_mul(vocabulary)
            .ok_or(RuntimeError::SizeOverflow)?;
        let end = start
            .checked_add(
                rows.checked_mul(vocabulary)
                    .ok_or(RuntimeError::SizeOverflow)?,
            )
            .ok_or(RuntimeError::SizeOverflow)?;
        logits
            .get_mut(start..end)
            .ok_or(RuntimeError::SizeOverflow)?
            .copy_from_slice(&host[..rows * vocabulary]);
        Ok(())
    }

    fn hybrid_evaluation_state(
        &mut self,
        dtype: KvCacheDtype,
        width: NonZeroUsize,
        tokens: usize,
    ) -> Result<(HybridSequence<B>, RowWorkspace<B>), RuntimeError> {
        let work = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            width,
            LogitRows::All,
        )?;
        let mut state = self.new_hybrid_state(dtype)?;
        state.reserve_kv(&mut self.backend, tokens)?;
        Ok((state, work))
    }

    /// Evaluates candidate rows and retains exactly the accepted prefix in a hybrid session.
    ///
    /// The callback receives position-major host logits. A failed state write poisons the
    /// session. Rejected rows are removed by checkpoint restore and accepted-prefix replay.
    pub fn verify_hybrid_session_rows(
        &mut self,
        session: &mut GenerationSession<B>,
        tokens: &[u32],
        accept: impl FnOnce(&[f32]) -> usize,
    ) -> Result<usize, RuntimeError> {
        let context = self.effective_allocation_context(&session.allocation_context)?;
        session.bind_allocation_context(context.clone());
        let mut scope = self.allocation_scope(&context)?;
        scope.verify_hybrid_session_rows_scoped(session, tokens, accept)
    }

    fn verify_hybrid_session_rows_scoped(
        &mut self,
        session: &mut GenerationSession<B>,
        tokens: &[u32],
        accept: impl FnOnce(&[f32]) -> usize,
    ) -> Result<usize, RuntimeError> {
        session.check_model(&self.model_identity)?;
        self.validate_generation_tokens(tokens)?;
        let rows = reserve_verification_tokens(session, tokens.len())?;
        let mut work = RowWorkspace::new(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            rows,
            LogitRows::All,
        )?;
        let (state, buffers) = hybrid_buffers(session)?;
        let accepted = verify_rows(
            &mut self.backend,
            &self.model.weights,
            state,
            &mut work,
            tokens,
            accept,
        )?;
        retain_verified_logits(&mut self.backend, state, buffers, &work, accepted)?;
        if accepted != 0 {
            session
                .evaluated_tokens
                .extend_from_slice(&tokens[..accepted]);
            session.retained_logits_position = Some(session.evaluated_tokens.len());
        }
        Ok(accepted)
    }

    pub(super) fn fork_hybrid_prefix(
        &mut self,
        source: &GenerationSession<B>,
        prefix: usize,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        reusable_session_buffers(source)?;
        if prefix == source.evaluated_tokens.len() {
            return self.fork_session(source);
        }
        let state = source
            .state
            .as_ref()
            .ok_or(RuntimeError::SessionForkUnavailable)?;
        let mut candidate = self.new_hybrid_session(state.attention().dtype)?;
        self.prefill_hybrid_session(
            &mut candidate,
            &source.evaluated_tokens[..prefix],
            &mut || false,
        )?;
        candidate.mirostat = source.mirostat;
        // The prefix is rebuilt through the decode-row workspace. Its replay must
        // retain that arithmetic even when the source used chunked prefill.
        candidate.prefill_boundary = prefix;
        candidate.prefill_chunks.clear();
        candidate.last_replay = SessionReplay {
            reuse_class: SessionReuseClass::RestoreReplay,
            cached_tokens: source.evaluated_tokens.len(),
            reused_tokens: 0,
            replayed_tokens: prefix,
            computed_tokens: 0,
        };
        Ok(candidate)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowPlanKind {
    Chunk,
    Prefill,
}

struct HybridTailEvaluation<'a, B: Backend> {
    tokens: &'a [u32],
    prefix_rows: usize,
    tail_rows: usize,
    vocabulary: usize,
    state: &'a mut HybridSequence<B>,
    logits: &'a mut [f32],
    chunk_sizes: &'a mut Vec<usize>,
}

struct HybridTailRun<'a, B: Backend> {
    state: &'a mut HybridSequence<B>,
    workspace: &'a mut RowWorkspace<B>,
    plan: RowPlanKind,
    vocabulary: usize,
    logits: &'a mut [f32],
    chunk_sizes: &'a mut Vec<usize>,
    host: Option<&'a mut [f32]>,
}

fn tail_logit_elements(rows: usize, vocabulary: usize) -> Result<usize, RuntimeError> {
    rows.checked_mul(vocabulary)
        .ok_or(RuntimeError::SizeOverflow)
}

pub(super) fn tail_forward_capacity(
    prefix_rows: usize,
    tail_rows: usize,
    arm: HybridTailLogitArm,
) -> usize {
    match arm {
        HybridTailLogitArm::Sequential => {
            forward_call_count(prefix_rows, 8) + forward_call_count(tail_rows, 8)
        }
        HybridTailLogitArm::Chunked => chunked_tail_forward_capacity(prefix_rows, tail_rows),
    }
}

fn chunked_tail_forward_capacity(prefix_rows: usize, tail_rows: usize) -> usize {
    let prefix_capacity = prefix_rows.clamp(1, HYBRID_PREFILL_MIN_CHUNK_TOKENS);
    let tail_capacity = if prefix_rows == 0 {
        tail_rows.clamp(1, HYBRID_PREFILL_CHUNK_TOKENS)
    } else {
        tail_rows.min(prefix_capacity).max(1)
    };
    forward_call_count(prefix_rows, prefix_capacity) + forward_call_count(tail_rows, tail_capacity)
}

fn forward_call_count(rows: usize, capacity: usize) -> usize {
    if rows == 0 {
        0
    } else {
        (rows - 1) / capacity + 1
    }
}

fn reserve_verification_tokens<B: Backend>(
    session: &mut GenerationSession<B>,
    tokens: usize,
) -> Result<NonZeroUsize, BackendError> {
    let rows = NonZeroUsize::new(tokens).ok_or(BackendError::Zero {
        field: "hybrid verification rows",
    })?;
    session
        .evaluated_tokens
        .try_reserve(tokens)
        .map_err(|error| BackendError::operation("reserve verified token history", error))?;
    Ok(rows)
}

/// Moves the source KV segments into a candidate forked from it.
///
/// The candidate's appends then fill the source's private tail. A candidate that shares
/// that tail would add one segment per request.
fn lend_hybrid_kv<B: Backend>(
    source: &mut GenerationSession<B>,
    candidate: &mut GenerationSession<B>,
) -> Option<KvLoan> {
    match (source.state.as_mut(), candidate.state.as_mut()) {
        (Some(SequenceState::Hybrid(lender)), Some(SequenceState::Hybrid(borrower))) => {
            lender.lend_kv(borrower)
        }
        _ => None,
    }
}

/// Returns lent KV segments to the source when the candidate does not replace it.
fn reclaim_hybrid_kv<B: Backend>(
    source: &mut GenerationSession<B>,
    candidate: &mut GenerationSession<B>,
    loan: Option<KvLoan>,
) {
    if let (
        Some(loan),
        Some(SequenceState::Hybrid(lender)),
        Some(SequenceState::Hybrid(borrower)),
    ) = (loan, source.state.as_mut(), candidate.state.as_mut())
    {
        lender.reclaim_kv(borrower, loan);
    }
}

/// Moves the candidate state into a pending prefill.
///
/// Every check runs before the first move, so a failure leaves the candidate whole for
/// [`reclaim_hybrid_kv`].
fn hybrid_pending_prefill<B: Backend>(
    backend: &B,
    source: &GenerationSession<B>,
    candidate: &mut GenerationSession<B>,
    prompt: &[u32],
    options: GenerateOptions,
    requested_method: Option<PrefillMethod>,
) -> Result<PendingPrefill<B>, RuntimeError> {
    let workspace = hybrid_workspace(candidate)?;
    let prefill_method = hybrid_session_prefill_method(backend, candidate, prompt.len())?;
    let prompt_tokens = copy_session_tokens(prompt)?;
    if candidate.model_identity.is_none() {
        return Err(RuntimeError::SessionModelIdentityMismatch);
    }
    let (Some(state), Some(activations), Some(model_identity)) = (
        candidate.state.take(),
        candidate.activations.take(),
        candidate.model_identity.take(),
    ) else {
        return Err(RuntimeError::SessionModelMismatch);
    };
    Ok(PendingPrefill {
        model_identity,
        prompt_tokens,
        options,
        attention_shape: state.attention().shape,
        state,
        activations,
        stage: PendingPrefillStage::Hybrid,
        reuse_class: candidate.last_replay.reuse_class,
        reused_tokens: candidate.evaluated_tokens.len(),
        cached_tokens: source.evaluated_tokens.len(),
        restored_tokens: source.restored_tokens.len(),
        restored_common: common_prefix(&source.restored_tokens, prompt),
        common_tokens: common_prefix(&source.evaluated_tokens, prompt),
        replay_prefill_boundary: candidate.prefill_boundary,
        prefill_chunks: std::mem::take(&mut candidate.prefill_chunks),
        mirostat: candidate.mirostat,
        adaptive_controller: None,
        correctable_controller: None,
        workspace,
        prefill_method,
        requested_method,
        last_fork: source.last_fork,
        last_hibernation: source.last_hibernation,
    })
}

fn hybrid_buffers<B: Backend>(
    session: &mut GenerationSession<B>,
) -> Result<(&mut HybridSequence<B>, &mut RowWorkspace<B>), RuntimeError> {
    match (session.state.as_mut(), session.activations.as_mut()) {
        (Some(SequenceState::Hybrid(state)), Some(SessionBuffers::Hybrid(buffers))) => {
            Ok((state, buffers))
        }
        _ => Err(RuntimeError::SessionModelMismatch),
    }
}

fn hybrid_workspace<B: Backend>(
    session: &mut GenerationSession<B>,
) -> Result<PrefillWorkspace, RuntimeError> {
    let (_, buffers) = hybrid_buffers(session)?;
    hybrid_row_workspace(buffers)
}

fn hybrid_row_workspace<B: Backend>(
    buffers: &RowWorkspace<B>,
) -> Result<PrefillWorkspace, RuntimeError> {
    let bytes = buffers.device_bytes()?;
    let mut workspace = buffers.prefill_workspace().unwrap_or_default();
    workspace.batch_activation_bytes = bytes;
    workspace.total_bytes = workspace
        .total_bytes
        .checked_add(bytes)
        .ok_or(RuntimeError::SizeOverflow)?;
    Ok(workspace)
}

fn hybrid_execution_method<B: Backend>(backend: &B, buffers: &RowWorkspace<B>) -> PrefillMethod {
    if buffers.prefill_chunk_rows().is_some() {
        backend.prefill_method()
    } else {
        PrefillMethod::SequentialDecode
    }
}

fn hybrid_session_prefill_method<B: Backend>(
    backend: &B,
    session: &mut GenerationSession<B>,
    prompt_tokens: usize,
) -> Result<PrefillMethod, RuntimeError> {
    if session.evaluated_tokens.len() == prompt_tokens {
        return Ok(PrefillMethod::Reused);
    }
    Ok(hybrid_execution_method(backend, hybrid_buffers(session)?.1))
}

/// Returns the prefill workspace rows for `remaining` prompt tokens.
///
/// A prefill quantum never runs more than `chunk_tokens` tokens, so rows past it stay unused.
pub(super) fn hybrid_prefill_rows(remaining: usize, chunk_tokens: usize) -> usize {
    remaining.min(chunk_tokens).min(HYBRID_PREFILL_CHUNK_TOKENS)
}

pub(super) fn adapt_hybrid_prefill_chunk(rows: NonZeroUsize, elapsed: Duration) -> NonZeroUsize {
    if elapsed <= HYBRID_PREFILL_QUANTUM {
        return rows;
    }
    NonZeroUsize::new(
        (rows.get() / 2)
            .max(HYBRID_PREFILL_MIN_CHUNK_TOKENS)
            .min(rows.get()),
    )
    .unwrap_or(NonZeroUsize::MIN)
}

/// Prompt chunk layout that hybrid prefill follows and records.
///
/// Chunked prefill arithmetic depends on where chunks start, so an exact replay runs the
/// recorded chunks again. Positions past the recorded chunks use the workspace rows.
pub(super) struct HybridPrefillLayout<'a> {
    /// Prefill chunk sizes from position 0.
    pub(super) chunks: &'a mut Vec<usize>,
    /// First position evaluated through decode rows.
    pub(super) decode_from: usize,
}

impl HybridPrefillLayout<'_> {
    /// Returns whether the recorded chunk that contains `start` ends by `end`.
    ///
    /// Positions past the recorded chunks always fit. A budget step stops before a chunk that
    /// does not fit, so a later step runs it whole.
    pub(super) fn fits(&self, start: usize, end: usize) -> bool {
        recorded_chunk_end(self.chunks, start).is_none_or(|chunk_end| chunk_end <= end)
    }

    /// Returns the end of the next chunk that starts at `start`, bounded by `end` and the
    /// workspace capacity.
    fn next_position(
        &self,
        start: usize,
        end: usize,
        rows: Option<NonZeroUsize>,
        capacity: NonZeroUsize,
    ) -> usize {
        let limit = if start < self.decode_from {
            self.decode_from.min(end)
        } else {
            end
        };
        let count = rows.map_or(1, |rows| {
            recorded_chunk_end(self.chunks, start).map_or(rows.get(), |chunk_end| {
                (chunk_end - start).min(capacity.get())
            })
        });
        start.saturating_add(count).min(limit)
    }

    /// Records the prefill chunk `start..next`. A budget that ends a recorded chunk early splits it.
    fn record(&mut self, start: usize, next: usize) -> Result<(), RuntimeError> {
        self.chunks
            .try_reserve(1)
            .map_err(|error| BackendError::operation("reserve hybrid prefill layout", error))?;
        let Some(chunk_end) = recorded_chunk_end(self.chunks, start) else {
            self.chunks.push(next - start);
            return Ok(());
        };
        if next < chunk_end {
            let index = recorded_chunk_index(self.chunks, start);
            self.chunks[index] = next - start;
            self.chunks.insert(index + 1, chunk_end - next);
        }
        Ok(())
    }
}

/// Returns the end of the recorded chunk that contains `position`.
pub(super) fn recorded_chunk_end(chunks: &[usize], position: usize) -> Option<usize> {
    chunks
        .iter()
        .scan(0, |end, chunk| {
            *end += chunk;
            Some(*end)
        })
        .find(|&end| end > position)
}

fn recorded_chunk_index(chunks: &[usize], position: usize) -> usize {
    chunks
        .iter()
        .scan(0, |end, chunk| {
            *end += chunk;
            Some(*end)
        })
        .take_while(|&end| end <= position)
        .count()
}

/// Returns the prompt prefix that the source evaluated through prefill, or 0 for a whole-prompt prefill.
///
/// A replay keeps the source boundary only when the prompt extends every restored token.
/// A cold request, or a prompt that leaves the restored tokens, prefills like a new session.
fn hybrid_replay_boundary<B: Backend>(
    source: &GenerationSession<B>,
    prompt: &[u32],
    reuse_class: SessionReuseClass,
) -> usize {
    match reuse_class {
        SessionReuseClass::Cold => 0,
        SessionReuseClass::RestoreReplay if !prompt.starts_with(&source.restored_tokens) => 0,
        _ => source.replay_boundary(prompt.len()),
    }
}

/// Returns the first prompt position that restore replay evaluates through decode rows.
///
/// A restored session evaluated its tokens past `boundary` through decode, so replay
/// does the same. Other requests prefill the whole prompt and return `usize::MAX`.
pub(super) fn hybrid_replay_decode_from(
    reuse_class: SessionReuseClass,
    reused: usize,
    boundary: usize,
    prompt: usize,
) -> usize {
    if reuse_class == SessionReuseClass::RestoreReplay
        && reused == 0
        && boundary > 0
        && boundary < prompt
    {
        boundary
    } else {
        usize::MAX
    }
}

fn hybrid_prefix_reusable<B: Backend>(
    source: &GenerationSession<B>,
    prompt: &[u32],
    dtype: KvCacheDtype,
) -> bool {
    let Some(SequenceState::Hybrid(state)) = source.state.as_ref() else {
        return false;
    };
    source.retained_logits_position == Some(source.evaluated_tokens.len())
        && state.position() == source.evaluated_tokens.len()
        && state.attention().dtype == dtype
        && !source.evaluated_tokens.is_empty()
        && prompt.starts_with(&source.evaluated_tokens)
}

fn hybrid_replay<B: Backend>(
    source: &GenerationSession<B>,
    prompt: &[u32],
    reusable: bool,
) -> SessionReplay {
    let cached = source.evaluated_tokens.len();
    let common = common_prefix(&source.evaluated_tokens, prompt);
    let restored = common_prefix(&source.restored_tokens, prompt);
    let base = Runtime::<B>::base_reuse_class(reusable, common, cached, restored, prompt.len());
    let class = Runtime::<B>::override_reuse_class(reusable, common, source, base);
    SessionReplay::for_prompt(
        class,
        cached.max(source.restored_tokens.len()),
        if reusable { cached } else { 0 },
        restored.max(common),
        prompt.len(),
    )
}

fn hybrid_request_metadata<B: Backend>(
    prompt: usize,
    options: &GenerateOptions,
    vocabulary: usize,
) -> Result<u64, RuntimeError> {
    let tokens = prompt
        .checked_add(options.max_tokens)
        .ok_or(RuntimeError::SizeOverflow)?;
    let vectors = resident_token_metadata_bound(tokens)?;
    let row = checked_capacity_bytes::<f32>(vocabulary)?;
    let scratch = checked_capacity_bytes::<RowWorkspace<B>>(1)?;
    let captures = match options.logit_capture {
        LogitCapture::Disabled => 0,
        LogitCapture::Top(count) => {
            let ranks = top_logit_limit(count.get()).min(vocabulary);
            hybrid_capture_metadata(options.max_tokens, ranks)?
        }
    };
    checked_metadata_sum([vectors, row, scratch, captures])
}

fn hybrid_prefill_metadata<B: Backend>(prompt: usize) -> Result<u64, RuntimeError> {
    checked_metadata_sum([
        resident_token_metadata_bound(prompt)?,
        checked_capacity_bytes::<RowWorkspace<B>>(1)?,
    ])
}

fn hybrid_capture_metadata(tokens: usize, ranks: usize) -> Result<u64, RuntimeError> {
    let rows = checked_capacity_bytes::<LogitSnapshot>(metadata_vec_capacity(tokens)?)?;
    let scratch = checked_capacity_bytes::<Logit>(ranks)?;
    let values = scratch
        .checked_mul(tokens as u64)
        .ok_or(RuntimeError::SizeOverflow)?;
    checked_metadata_sum([rows, values, scratch])
}

fn retain_verified_logits<B: Backend>(
    backend: &mut B,
    state: &mut HybridSequence<B>,
    buffers: &mut RowWorkspace<B>,
    verified: &RowWorkspace<B>,
    accepted: usize,
) -> Result<(), RuntimeError> {
    if accepted == 0 {
        return Ok(());
    }
    if let Err(error) = buffers.retain_logit_row(backend, verified.logits(accepted)?, accepted - 1)
    {
        state.poison();
        return Err(error.into());
    }
    Ok(())
}
