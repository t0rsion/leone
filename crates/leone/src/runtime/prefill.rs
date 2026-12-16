use super::*;

/// Holds device state while prompt tokens advance in bounded chunks.
///
/// The associated generation session stays empty until [`Runtime::finish_prefill`]
/// commits a ready state. Dropping this value drops partial device state.
#[derive(Debug)]
pub struct PendingPrefill<B: Backend> {
    pub(super) model_identity: ModelIdentity,
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) options: GenerateOptions,
    pub(super) attention_shape: AttentionShape,
    pub(super) state: SequenceState<B>,
    pub(super) activations: SessionBuffers<B>,
    pub(super) stage: PendingPrefillStage<B>,
    pub(super) reuse_class: SessionReuseClass,
    pub(super) reused_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) restored_tokens: usize,
    pub(super) restored_common: usize,
    pub(super) common_tokens: usize,
    pub(super) replay_prefill_boundary: usize,
    pub(super) prefill_chunks: Vec<usize>,
    pub(super) mirostat: Option<MirostatState>,
    pub(super) adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
    pub(super) correctable_controller: Option<CorrectableController>,
    pub(super) workspace: PrefillWorkspace,
    pub(super) prefill_method: PrefillMethod,
    pub(super) requested_method: Option<PrefillMethod>,
    pub(super) last_fork: Option<SessionFork>,
    pub(super) last_hibernation: Option<SessionHibernation>,
}

impl<B: Backend> PendingPrefill<B> {
    /// Returns the complete prompt owned by the pending operation.
    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    /// Returns the generation options bound to the pending operation.
    pub const fn options(&self) -> &GenerateOptions {
        &self.options
    }

    /// Returns the number of prompt tokens evaluated by this operation.
    pub fn processed_tokens(&self) -> usize {
        self.state.position().saturating_sub(self.reused_tokens)
    }

    /// Returns the number of prompt tokens that remain to be evaluated.
    pub fn remaining_tokens(&self) -> usize {
        self.prompt_tokens
            .len()
            .saturating_sub(self.state.position())
    }

    /// Returns the reuse class selected before prefill started.
    pub const fn reuse_class(&self) -> SessionReuseClass {
        self.reuse_class
    }

    /// Returns the budget for the next full chunk or sequential token.
    ///
    /// Hybrid prefill also accepts smaller budgets and shortens the active chunk. A shortened
    /// chunk of a restore replay changes the recorded layout, so the replay is no longer
    /// bitwise equal to the source session. A replay workspace smaller than a recorded chunk
    /// also shortens it.
    pub fn minimum_budget(&self) -> NonZeroUsize {
        let position = self.state.position();
        if let SessionBuffers::Hybrid(buffers) = &self.activations {
            let rows = buffers.prefill_chunk_rows().map_or(1, |rows| {
                hybrid::recorded_chunk_end(&self.prefill_chunks, position)
                    .map_or(rows.get(), |end| {
                        (end - position).min(buffers.capacity().get())
                    })
            });
            return NonZeroUsize::new(rows.min(self.remaining_tokens()))
                .unwrap_or(NonZeroUsize::MIN);
        }
        let count = match &self.stage {
            PendingPrefillStage::Dense {
                replay_until,
                prepared: PreparedPrefill::Chunked { chunk_tokens, .. },
            } => {
                let end = replay_until.unwrap_or(self.prompt_tokens.len());
                (*chunk_tokens).min(end.saturating_sub(position))
            }
            _ => 1,
        };
        NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN)
    }

    /// Returns the planned prefill workspace.
    pub const fn workspace(&self) -> PrefillWorkspace {
        self.workspace
    }

    /// Returns the method selected for this pending operation.
    pub const fn prefill_method(&self) -> PrefillMethod {
        self.prefill_method
    }

    /// Returns the explicit method request, if one was supplied.
    pub const fn requested_method(&self) -> Option<PrefillMethod> {
        self.requested_method
    }
}

/// Owns a complete prompt state that has not yet been committed to a session.
#[derive(Debug)]
pub struct ReadyPrefill<B: Backend> {
    model_identity: ModelIdentity,
    prompt_tokens: Vec<u32>,
    options: GenerateOptions,
    state: SequenceState<B>,
    pub(super) activations: SessionBuffers<B>,
    reuse_class: SessionReuseClass,
    reused_tokens: usize,
    cached_tokens: usize,
    restored_tokens: usize,
    restored_common: usize,
    common_tokens: usize,
    replay_prefill_boundary: usize,
    prefill_chunks: Vec<usize>,
    mirostat: Option<MirostatState>,
    adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
    correctable_controller: Option<CorrectableController>,
    workspace: PrefillWorkspace,
    prefill_method: PrefillMethod,
    requested_method: Option<PrefillMethod>,
    last_fork: Option<SessionFork>,
    last_hibernation: Option<SessionHibernation>,
}

impl<B: Backend> ReadyPrefill<B> {
    /// Returns the complete prompt evaluated by this operation.
    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    /// Returns the number of prompt tokens evaluated by this operation.
    pub fn processed_tokens(&self) -> usize {
        self.state.position().saturating_sub(self.reused_tokens)
    }

    /// Returns the generation options bound to the ready operation.
    pub const fn options(&self) -> &GenerateOptions {
        &self.options
    }

    /// Returns the reuse class selected before prefill started.
    pub const fn reuse_class(&self) -> SessionReuseClass {
        self.reuse_class
    }

    /// Returns the planned prefill workspace.
    pub const fn workspace(&self) -> PrefillWorkspace {
        self.workspace
    }

    /// Returns the method selected for this ready operation.
    pub const fn prefill_method(&self) -> PrefillMethod {
        self.prefill_method
    }

    /// Returns the explicit method request, if one was supplied.
    pub const fn requested_method(&self) -> Option<PrefillMethod> {
        self.requested_method
    }
}

/// Records a cancelled prefill after partial device state was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CancelledPrefill {
    processed_tokens: usize,
    workspace: PrefillWorkspace,
}

impl CancelledPrefill {
    /// Returns the number of prompt tokens evaluated before cancellation.
    pub const fn processed_tokens(self) -> usize {
        self.processed_tokens
    }

    /// Returns the planned prefill workspace.
    pub const fn workspace(self) -> PrefillWorkspace {
        self.workspace
    }
}

/// Describes the typed result of one bounded prefill advance.
#[derive(Debug)]
pub enum PrefillProgress<B: Backend> {
    Pending(PendingPrefill<B>),
    Ready(ReadyPrefill<B>),
    Cancelled(CancelledPrefill),
}

#[derive(Debug)]
pub(super) enum PendingPrefillStage<B: Backend> {
    Hybrid,
    Dense {
        replay_until: Option<usize>,
        prepared: PreparedPrefill<B>,
    },
}

impl<B: Backend> PendingPrefillStage<B> {
    fn begin_continuation(&mut self) -> bool {
        let Self::Dense {
            replay_until,
            prepared,
        } = self
        else {
            return false;
        };
        if replay_until.take().is_none() {
            return false;
        }
        *prepared = PreparedPrefill::Sequential;
        true
    }
}

enum PrefillAdvanceStep {
    Pending,
    Ready,
    Cancelled,
}

pub(super) struct AllocatedPromptPrefill<B: Backend> {
    workspace: PrefillWorkspace,
    full: PrefillActivations<B>,
    tail: Option<PrefillActivations<B>>,
    remainder: usize,
}

struct PrefillBatchContext<'a, B: Backend> {
    prompt_tokens: &'a [u32],
    processed: usize,
    count: usize,
    base_position: usize,
    state: &'a mut KvState<B>,
    batch: &'a mut PrefillActivations<B>,
    attention_shape: AttentionShape,
}

impl<B: Backend> Runtime<B> {
    /// Returns the physical prefix reusable for this exact request.
    ///
    /// The check includes context capacity, KV type, and branch position.
    pub fn reusable_prefill_tokens(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<usize, RuntimeError> {
        Ok(self
            .plan_session_replay(session, prompt_tokens, options)?
            .reused_tokens)
    }

    /// Classifies reusable state for a prompt without executing it.
    ///
    /// The result describes the current session. It does not certify that
    /// prefill or decode completes.
    pub fn plan_session_replay(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<SessionReplay, RuntimeError> {
        session.check_model(&self.model_identity)?;
        if self.model.weights.hybrid_layers().is_some() {
            return self.plan_hybrid_session_replay(session, prompt_tokens, options);
        }
        let shape = self.validate_generation_request(prompt_tokens, options)?;
        let reuse = self.generation_reuse(session, prompt_tokens, options, shape);
        Ok(SessionReplay::for_prompt(
            reuse.reuse_class,
            reuse.cached_tokens.max(session.restored_tokens.len()),
            reuse.reused_tokens,
            reuse.restored_common.max(reuse.common_tokens),
            prompt_tokens.len(),
        ))
    }

    /// Starts prompt prefill without sampling or exposing partial session state.
    pub fn begin_prefill(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
    ) -> Result<PendingPrefill<B>, RuntimeError> {
        self.begin_prefill_with_request(session, prompt_tokens, options, None)
    }

    /// Starts prompt prefill with one explicit method.
    pub fn begin_prefill_with_method(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        method: PrefillMethod,
    ) -> Result<PendingPrefill<B>, RuntimeError> {
        self.begin_prefill_with_request(session, prompt_tokens, options, Some(method))
    }

    /// Starts prompt prefill with an optional explicit method request.
    fn begin_prefill_with_request(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> Result<PendingPrefill<B>, RuntimeError> {
        let context = self.effective_allocation_context(&session.allocation_context)?;
        session.bind_allocation_context(context.clone());
        let mut scope = self.allocation_scope(&context)?;
        scope.begin_prefill_scoped(session, prompt_tokens, options, requested_method)
    }

    fn begin_prefill_scoped(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> Result<PendingPrefill<B>, RuntimeError> {
        session.check_model(&self.model_identity)?;
        if let Some(method) = requested_method {
            self.validate_prefill_method(session, prompt_tokens, method, &options)?;
        }
        let options = match self.try_begin_hybrid_prefill(
            session,
            prompt_tokens,
            options,
            requested_method,
        ) {
            std::ops::ControlFlow::Break(result) => return result,
            std::ops::ControlFlow::Continue(options) => options,
        };
        let preparation = self
            .prepare_bounded_prefill_state(session, prompt_tokens, &options, requested_method)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged))?;
        self.batch_graph_signature = None;
        session.batch_identity = None;
        let restored_tokens = session.restored_tokens.len();
        let GenerationPreparation {
            attention_shape,
            state,
            activations,
            prepared,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
        } = preparation;
        let workspace = prepared_prefill_workspace(&prepared);
        let prefill_method = self.selected_prefill_method(&prepared);
        let replay_until = dense_replay_split(
            reuse_class,
            reused_tokens,
            replay_prefill_boundary,
            prompt_tokens.len(),
        );
        let mirostat = Self::restore_mirostat(session, &options, reuse_class);
        let (adaptive_controller, correctable_controller) =
            Self::restore_generation_controllers(session, &options);
        let pending = PendingPrefill {
            model_identity: self.model_identity.clone(),
            prompt_tokens: prompt_tokens.to_vec(),
            options,
            attention_shape,
            state: SequenceState::Dense(state),
            activations: SessionBuffers::Dense(activations),
            stage: PendingPrefillStage::Dense {
                replay_until,
                prepared,
            },
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            prefill_chunks: Vec::new(),
            mirostat,
            adaptive_controller,
            correctable_controller,
            last_fork: session.last_fork,
            last_hibernation: session.last_hibernation,
            workspace,
            prefill_method,
            requested_method,
        };
        self.discard_session(session)?;
        Ok(pending)
    }

    pub(super) fn validate_prefill_method(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        requested: PrefillMethod,
        options: &GenerateOptions,
    ) -> Result<(), RuntimeError> {
        if requested == PrefillMethod::SequentialDecode {
            if self.model.weights.hybrid_layers().is_some() {
                self.checked_hybrid_attention(options.kv_cache_dtype)?;
            }
            return Ok(());
        }
        if requested == PrefillMethod::Reused || requested != self.prefill_method() {
            return Err(RuntimeError::PrefillMethodUnavailable { requested });
        }
        if self.model.weights.hybrid_layers().is_some() && !self.backend.hybrid_prefill_supported()
        {
            return Err(RuntimeError::PrefillMethodUnavailable { requested });
        }
        if self.prefill_request_falls_back(session, prompt_tokens, options)? {
            return Err(RuntimeError::PrefillMethodUnavailable { requested });
        }
        Ok(())
    }

    fn prefill_request_falls_back(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<bool, RuntimeError> {
        let (reused_tokens, split_replay) =
            self.prefill_request_reuse(session, prompt_tokens, options)?;
        if reused_tokens == prompt_tokens.len() || split_replay {
            return Ok(true);
        }
        let numerics = self.generation_prefill_numerics(options, reused_tokens);
        Ok(if self.model.weights.hybrid_layers().is_some() {
            numerics != Some(PrefillNumerics::BackendPreferred)
        } else {
            numerics.is_none()
        })
    }

    fn prefill_request_reuse(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<(usize, bool), RuntimeError> {
        if self.model.weights.hybrid_layers().is_some() {
            return Ok((
                self.hybrid_prefill_reuse_tokens(session, prompt_tokens, options.kv_cache_dtype),
                false,
            ));
        }
        let shape = self.validate_generation_request(prompt_tokens, options)?;
        let reuse = self.generation_reuse(session, prompt_tokens, options, shape);
        let split_replay = dense_replay_split(
            reuse.reuse_class,
            reuse.reused_tokens,
            reuse.replay_prefill_boundary,
            prompt_tokens.len(),
        )
        .is_some();
        Ok((reuse.reused_tokens, split_replay))
    }

    /// Advances prefill by at most the requested number of prompt positions.
    ///
    /// Dense chunked prefill advances only at fixed chunk boundaries. A budget below
    /// the next chunk returns [`RuntimeError::PrefillBudgetTooSmall`]. Sequential
    /// fallback advances one token at a time and computes output logits for the
    /// last token in each bounded advance. Hybrid chunks fit the remaining budget.
    /// Errors consume and discard the pending state with a quarantine effect.
    /// Call [`PendingPrefill::minimum_budget`] before selecting a budget.
    pub fn advance_prefill<C>(
        &mut self,
        pending: PendingPrefill<B>,
        budget: NonZeroUsize,
        cancelled: C,
    ) -> Result<PrefillProgress<B>, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let context =
            self.effective_allocation_context(&pending.state.attention().allocation_context())?;
        let mut scope = self.allocation_scope(&context)?;
        scope.advance_prefill_scoped(pending, budget, cancelled)
    }

    fn advance_prefill_scoped<C>(
        &mut self,
        mut pending: PendingPrefill<B>,
        budget: NonZeroUsize,
        mut cancelled: C,
    ) -> Result<PrefillProgress<B>, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        pending.model_identity.check(&self.model_identity)?;
        self.batch_graph_signature = None;
        let step = self
            .run_bounded_prefill(&mut pending, budget, &mut cancelled)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Quarantine))?;
        Ok(match step {
            PrefillAdvanceStep::Pending => PrefillProgress::Pending(pending),
            PrefillAdvanceStep::Ready => PrefillProgress::Ready(self.pending_into_ready(pending)),
            PrefillAdvanceStep::Cancelled => PrefillProgress::Cancelled(CancelledPrefill {
                processed_tokens: pending.processed_tokens(),
                workspace: pending.workspace,
            }),
        })
    }

    fn run_bounded_prefill<C>(
        &mut self,
        pending: &mut PendingPrefill<B>,
        mut budget: NonZeroUsize,
        cancelled: &mut C,
    ) -> Result<PrefillAdvanceStep, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let step = loop {
            let execution = self.advance_prefill_execution(pending, budget.get(), cancelled)?;
            if execution.cancelled || cancelled() {
                break PrefillAdvanceStep::Cancelled;
            }
            if !execution.complete {
                break PrefillAdvanceStep::Pending;
            }
            if !pending.stage.begin_continuation() {
                break PrefillAdvanceStep::Ready;
            }
            let Some(remaining) =
                NonZeroUsize::new(budget.get().saturating_sub(execution.processed_tokens))
            else {
                break PrefillAdvanceStep::Pending;
            };
            budget = remaining;
        };
        self.backend.synchronize()?;
        Ok(step)
    }

    fn advance_prefill_execution<C>(
        &mut self,
        pending: &mut PendingPrefill<B>,
        budget: usize,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let execution = match (
            &mut pending.state,
            &mut pending.activations,
            &mut pending.stage,
        ) {
            (
                SequenceState::Dense(state),
                SessionBuffers::Dense(activations),
                PendingPrefillStage::Dense {
                    replay_until,
                    prepared,
                },
            ) => {
                let end = replay_until.unwrap_or(pending.prompt_tokens.len());
                pending
                    .prompt_tokens
                    .get(state.position..end)
                    .ok_or(RuntimeError::SizeOverflow)
                    .and_then(|tokens| {
                        self.run_prompt_prefill_bounded(
                            tokens,
                            state,
                            activations,
                            pending.attention_shape,
                            prepared,
                            budget,
                            cancelled,
                        )
                    })
            }
            (
                SequenceState::Hybrid(state),
                SessionBuffers::Hybrid(activations),
                PendingPrefillStage::Hybrid,
            ) => self.advance_hybrid_prefill(
                &pending.prompt_tokens,
                hybrid::HybridPrefillLayout {
                    chunks: &mut pending.prefill_chunks,
                    decode_from: hybrid::hybrid_replay_decode_from(
                        pending.reuse_class,
                        pending.reused_tokens,
                        pending.replay_prefill_boundary,
                        pending.prompt_tokens.len(),
                    ),
                },
                state,
                activations,
                budget,
                cancelled,
            ),
            _ => Err(RuntimeError::SessionModelMismatch),
        };
        if execution.is_err() {
            let _ = self.backend.synchronize();
        }
        execution
    }

    /// Commits ready prompt state to a generation session.
    pub fn finish_prefill(
        &mut self,
        ready: ReadyPrefill<B>,
        session: &mut GenerationSession<B>,
    ) -> Result<(), RuntimeError> {
        let context =
            self.effective_allocation_context(&ready.state.attention().allocation_context())?;
        let mut scope = self.allocation_scope(&context)?;
        let runtime = &mut *scope;
        ready.model_identity.check(&runtime.model_identity)?;
        session.check_model(&runtime.model_identity)?;
        if !session.is_empty() {
            return Err(RuntimeError::PrefillSessionBusy);
        }
        let ReadyPrefill {
            model_identity,
            prompt_tokens,
            options: _,
            state,
            mut activations,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            prefill_chunks,
            mirostat,
            adaptive_controller,
            correctable_controller,
            workspace: _,
            prefill_method: _,
            requested_method: _,
            last_fork,
            last_hibernation,
        } = ready;
        runtime.compact_hybrid_prefill_buffers(&mut activations)?;
        session.last_replay = SessionReplay::for_prompt(
            reuse_class,
            cached_tokens.max(restored_tokens),
            reused_tokens,
            restored_common.max(common_tokens),
            prompt_tokens.len(),
        );
        session.last_fork = last_fork;
        session.last_hibernation = last_hibernation;
        Self::commit_generation_session(
            session,
            &prompt_tokens,
            &[],
            state,
            activations,
            reuse_class,
            replay_prefill_boundary,
            GenerationTermination::Completed,
            mirostat,
            adaptive_controller,
            correctable_controller,
        );
        session.prefill_chunks = prefill_chunks;
        session.model_identity = Some(model_identity);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_generation_prefill<C>(
        &mut self,
        session: &mut GenerationSession<B>,
        prefill_tokens: &[u32],
        replay_until: Option<usize>,
        state: &mut Option<KvState<B>>,
        activations: &mut Option<Activations<B>>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let prefill = match self.run_generation_prefill(
            prefill_tokens,
            replay_until,
            state.as_mut().ok_or(RuntimeError::SizeOverflow)?,
            activations.as_mut().ok_or(RuntimeError::SizeOverflow)?,
            attention_shape,
            prepared,
            cancelled,
        ) {
            Ok(prefill) => prefill,
            Err(error) => {
                Self::restore_generation_resources(session, state, activations);
                return Err(error);
            }
        };
        if let Err(error) = self.backend.synchronize() {
            Self::restore_generation_resources(session, state, activations);
            return Err(error.into());
        }
        Ok(prefill)
    }

    pub(super) fn prepare_generation_prefill(
        &mut self,
        prefill_tokens: usize,
        context_tokens: usize,
        options: &GenerateOptions,
        reused_tokens: usize,
    ) -> Result<PreparedPrefill<B>, RuntimeError> {
        let Some(numerics) = self.generation_prefill_numerics(options, reused_tokens) else {
            return Ok(PreparedPrefill::Sequential);
        };
        self.prepare_prompt_prefill_with_numerics(
            prefill_tokens,
            context_tokens,
            options.prefill_chunk_tokens,
            numerics,
        )
    }

    pub(super) fn generation_prefill_numerics(
        &self,
        options: &GenerateOptions,
        reused_tokens: usize,
    ) -> Option<PrefillNumerics> {
        if self.q8_prefill_unavailable(options) {
            return None;
        }
        if reused_tokens == 0 {
            return Some(PrefillNumerics::BackendPreferred);
        }
        if !self.decode_equivalent_warm_prefill_supported(options) {
            return None;
        }
        Some(PrefillNumerics::DecodeEquivalent)
    }

    fn q8_prefill_unavailable(&self, options: &GenerateOptions) -> bool {
        options.kv_cache_dtype == KvCacheDtype::Q8 && !self.backend.q8_prefill_supported()
    }

    fn decode_equivalent_warm_prefill_supported(&self, options: &GenerateOptions) -> bool {
        options.kv_cache_dtype == KvCacheDtype::F16
            && self.backend.decode_equivalent_prefill_supported()
    }

    pub(super) fn prepare_replay_prefill(
        &mut self,
        replay_tokens: usize,
        options: &GenerateOptions,
    ) -> Result<PreparedPrefill<B>, RuntimeError> {
        if self.q8_prefill_unavailable(options) {
            return Ok(PreparedPrefill::Sequential);
        }
        self.prepare_prompt_prefill(replay_tokens, replay_tokens, options.prefill_chunk_tokens)
    }

    fn pending_into_ready(&mut self, pending: PendingPrefill<B>) -> ReadyPrefill<B> {
        let PendingPrefill {
            model_identity,
            prompt_tokens,
            options,
            attention_shape: _,
            state,
            activations,
            stage: _,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            prefill_chunks,
            mirostat,
            adaptive_controller,
            correctable_controller,
            workspace,
            prefill_method,
            requested_method,
            last_fork,
            last_hibernation,
        } = pending;
        ReadyPrefill {
            model_identity,
            prompt_tokens,
            options,
            state,
            activations,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            prefill_chunks,
            mirostat,
            adaptive_controller,
            correctable_controller,
            workspace,
            prefill_method,
            requested_method,
            last_fork,
            last_hibernation,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_prefill<C>(
        &mut self,
        prefill_tokens: &[u32],
        replay_until: Option<usize>,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let Some(boundary) = replay_until else {
            return self.run_prompt_prefill(
                prefill_tokens,
                state,
                activations,
                attention_shape,
                prepared,
                cancelled,
            );
        };
        let (replay_tokens, continuation_tokens) = prefill_tokens.split_at(boundary);
        let initial = self.run_prompt_prefill(
            replay_tokens,
            state,
            activations,
            attention_shape,
            prepared,
            &mut *cancelled,
        )?;
        if initial.cancelled {
            return Ok(initial);
        }
        let mut continuation_prepared = PreparedPrefill::Sequential;
        let continuation = self.run_prompt_prefill(
            continuation_tokens,
            state,
            activations,
            attention_shape,
            &mut continuation_prepared,
            &mut *cancelled,
        )?;
        Ok(PrefillExecution {
            processed_tokens: boundary
                .checked_add(continuation.processed_tokens)
                .ok_or(RuntimeError::SizeOverflow)?,
            cancelled: continuation.cancelled,
            complete: continuation.complete,
            workspace: initial.workspace,
            // Report the primary replay segment. SessionReplay records the sequential tail.
            prefill_method: initial.prefill_method,
        })
    }

    pub(super) fn cancelled_prefill_result(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        reused_tokens: usize,
        prefill: PrefillExecution,
        prefill_duration: Duration,
    ) -> Result<GenerationResult, RuntimeError> {
        self.discard_session(session)?;
        let processed_count = reused_tokens
            .checked_add(prefill.processed_tokens)
            .ok_or(RuntimeError::SizeOverflow)?;
        let processed = prompt_tokens
            .get(..processed_count)
            .ok_or(RuntimeError::SizeOverflow)?
            .to_vec();
        Ok(cancelled_result(
            processed,
            prefill_duration,
            prefill.prefill_method,
            prefill.workspace,
        ))
    }

    pub(super) fn prepare_prompt_prefill(
        &mut self,
        prefill_tokens: usize,
        context_tokens: usize,
        chunk_tokens: usize,
    ) -> Result<PreparedPrefill<B>, RuntimeError> {
        self.prepare_prompt_prefill_with_numerics(
            prefill_tokens,
            context_tokens,
            chunk_tokens,
            PrefillNumerics::BackendPreferred,
        )
    }

    pub(super) fn prepare_prompt_prefill_with_numerics(
        &mut self,
        prefill_tokens: usize,
        context_tokens: usize,
        chunk_tokens: usize,
        numerics: PrefillNumerics,
    ) -> Result<PreparedPrefill<B>, RuntimeError> {
        if prefill_tokens == 0 {
            return Ok(PreparedPrefill::Reused);
        }
        if self.backend.prefill_method() == PrefillMethod::SequentialDecode {
            return Ok(PreparedPrefill::Sequential);
        }
        let (chunk_tokens, plan, allocated) = self.allocate_prompt_prefill_with_numerics(
            prefill_tokens,
            context_tokens,
            chunk_tokens,
            numerics,
        )?;
        let AllocatedPromptPrefill {
            mut workspace,
            full,
            tail,
            remainder,
        } = allocated;
        self.add_prompt_prefill_activation_bytes(&mut workspace, chunk_tokens, remainder)?;
        Ok(PreparedPrefill::Chunked {
            plan,
            chunk_tokens,
            full,
            tail,
            workspace,
        })
    }

    fn allocate_prompt_prefill_with_numerics(
        &mut self,
        prefill_tokens: usize,
        context_tokens: usize,
        chunk_tokens: usize,
        numerics: PrefillNumerics,
    ) -> Result<(usize, PrefillPlan, AllocatedPromptPrefill<B>), RuntimeError> {
        let (chunk_tokens, plan) =
            self.prompt_prefill_plan(prefill_tokens, context_tokens, chunk_tokens)?;
        let plan = plan.with_numerics(numerics);
        let allocation = self.allocate_prompt_prefill(plan, chunk_tokens, prefill_tokens)?;
        Ok((chunk_tokens, plan, allocation))
    }

    fn add_prompt_prefill_activation_bytes(
        &self,
        workspace: &mut PrefillWorkspace,
        chunk_tokens: usize,
        remainder: usize,
    ) -> Result<(), RuntimeError> {
        let activation_bytes = self.prompt_prefill_bytes(chunk_tokens, remainder)?;
        workspace.batch_activation_bytes = activation_bytes;
        workspace.total_bytes = workspace
            .total_bytes
            .checked_add(activation_bytes)
            .ok_or(RuntimeError::SizeOverflow)?;
        Ok(())
    }

    pub(super) fn prompt_prefill_plan(
        &self,
        prefill_tokens: usize,
        context_tokens: usize,
        chunk_tokens: usize,
    ) -> Result<(usize, PrefillPlan), RuntimeError> {
        if chunk_tokens == 0 {
            return Err(BackendError::Zero {
                field: "prefill chunk tokens",
            }
            .into());
        }
        let chunk_tokens = chunk_tokens.min(prefill_tokens);
        let plan = PrefillPlan::new(
            chunk_tokens,
            context_tokens,
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            self.model.config.n_embd,
            self.model.config.n_ff,
            self.model.config.n_ff,
        )?;
        Ok((chunk_tokens, plan))
    }

    pub(super) fn allocate_prompt_prefill(
        &mut self,
        plan: PrefillPlan,
        chunk_tokens: usize,
        prefill_tokens: usize,
    ) -> Result<AllocatedPromptPrefill<B>, RuntimeError> {
        let workspace = self.backend.prepare_prefill(plan)?;
        let full = PrefillActivations::new(&mut self.backend, &self.model.config, chunk_tokens)?;
        let remainder = prefill_tokens % chunk_tokens;
        let tail = if remainder == 0 {
            None
        } else {
            Some(PrefillActivations::new(
                &mut self.backend,
                &self.model.config,
                remainder,
            )?)
        };
        Ok(AllocatedPromptPrefill {
            workspace,
            full,
            tail,
            remainder,
        })
    }

    fn prompt_prefill_bytes(
        &self,
        chunk_tokens: usize,
        remainder: usize,
    ) -> Result<u64, RuntimeError> {
        PrefillActivations::<B>::bytes(&self.model.config, chunk_tokens)?
            .checked_add(if remainder == 0 {
                0
            } else {
                PrefillActivations::<B>::bytes(&self.model.config, remainder)?
            })
            .ok_or(RuntimeError::SizeOverflow)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_prompt_prefill<C>(
        &mut self,
        prompt_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        mut cancelled: C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        self.run_prompt_prefill_bounded(
            prompt_tokens,
            state,
            activations,
            attention_shape,
            prepared,
            usize::MAX,
            &mut cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_prompt_prefill_bounded<C>(
        &mut self,
        prompt_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        budget: usize,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let prefill_method = self.selected_prefill_method(prepared);
        let execution = match prepared {
            PreparedPrefill::Reused => Ok(PrefillExecution {
                processed_tokens: 0,
                cancelled: false,
                complete: true,
                workspace: PrefillWorkspace::default(),
                prefill_method: PrefillMethod::Reused,
            }),
            PreparedPrefill::Sequential => self.run_sequential_prefill_bounded(
                prompt_tokens,
                state,
                activations,
                attention_shape,
                budget,
                cancelled,
            ),
            PreparedPrefill::Chunked {
                plan,
                chunk_tokens,
                full,
                tail,
                workspace,
            } => self.run_chunked_prefill_bounded(
                prompt_tokens,
                state,
                activations,
                attention_shape,
                plan,
                chunk_tokens,
                full,
                tail,
                workspace,
                budget,
                cancelled,
            ),
        }?;
        Ok(PrefillExecution {
            prefill_method,
            ..execution
        })
    }

    pub(super) fn selected_prefill_method(&self, prepared: &PreparedPrefill<B>) -> PrefillMethod {
        match prepared {
            PreparedPrefill::Chunked { .. } => self.backend.prefill_method(),
            PreparedPrefill::Reused => PrefillMethod::Reused,
            PreparedPrefill::Sequential => PrefillMethod::SequentialDecode,
        }
    }

    fn run_sequential_prefill_bounded<C>(
        &mut self,
        prompt_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        budget: usize,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        let last_quantum_position = budget.min(prompt_tokens.len()).saturating_sub(1);
        let mut processed = 0_usize;
        while processed < prompt_tokens.len() && processed < budget {
            if cancelled() {
                return Ok(PrefillExecution {
                    processed_tokens: processed,
                    cancelled: true,
                    complete: false,
                    workspace: PrefillWorkspace::default(),
                    prefill_method: PrefillMethod::SequentialDecode,
                });
            }
            let token = prompt_tokens[processed];
            let output = SequentialPrefillOutput::for_position(processed, last_quantum_position);
            self.run_sequential_prefill_token(token, state, activations, attention_shape, output)?;
            processed = processed.checked_add(1).ok_or(RuntimeError::SizeOverflow)?;
        }
        Ok(PrefillExecution {
            processed_tokens: processed,
            cancelled: false,
            complete: processed == prompt_tokens.len(),
            workspace: PrefillWorkspace::default(),
            prefill_method: PrefillMethod::SequentialDecode,
        })
    }

    fn run_sequential_prefill_token(
        &mut self,
        token: u32,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        output: SequentialPrefillOutput,
    ) -> Result<(), RuntimeError> {
        self.backend.write_u32(&mut activations.sampled, &[token])?;
        match output {
            SequentialPrefillOutput::Hidden => {
                self.forward_hidden(state, activations, attention_shape)
            }
            SequentialPrefillOutput::Logits => self.forward(state, activations, attention_shape),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunked_prefill_bounded<C>(
        &mut self,
        prompt_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        plan: &PrefillPlan,
        chunk_tokens: &usize,
        full: &mut PrefillActivations<B>,
        tail: &mut Option<PrefillActivations<B>>,
        workspace: &mut PrefillWorkspace,
        budget: usize,
        cancelled: &mut C,
    ) -> Result<PrefillExecution, RuntimeError>
    where
        C: FnMut() -> bool,
    {
        self.backend.prepare_prefill(*plan)?;
        let base_position = state.position;
        let mut processed = 0_usize;
        while processed < prompt_tokens.len() {
            let remaining = prompt_tokens.len() - processed;
            let Some(count) =
                Self::bounded_prefill_chunk(*chunk_tokens, remaining, budget, processed)?
            else {
                break;
            };
            if cancelled() {
                return Ok(PrefillExecution {
                    processed_tokens: processed,
                    cancelled: true,
                    complete: false,
                    workspace: *workspace,
                    prefill_method: self.backend.prefill_method(),
                });
            }
            self.run_chunked_prefill_step(
                prompt_tokens,
                &mut processed,
                base_position,
                state,
                activations,
                attention_shape,
                chunk_tokens,
                count,
                full,
                tail,
            )?;
        }
        let complete = self.finish_chunked_prefill(activations, processed, prompt_tokens.len())?;
        Ok(PrefillExecution {
            processed_tokens: processed,
            cancelled: false,
            complete,
            workspace: *workspace,
            prefill_method: self.backend.prefill_method(),
        })
    }

    fn finish_chunked_prefill(
        &mut self,
        activations: &mut Activations<B>,
        processed: usize,
        prompt_tokens: usize,
    ) -> Result<bool, RuntimeError> {
        let complete = processed == prompt_tokens;
        if complete {
            self.finish_prefill_logits(activations)?;
        }
        Ok(complete)
    }

    fn bounded_prefill_chunk(
        chunk_tokens: usize,
        remaining: usize,
        budget: usize,
        processed: usize,
    ) -> Result<Option<usize>, RuntimeError> {
        let count = chunk_tokens.min(remaining);
        if count <= budget.saturating_sub(processed) {
            return Ok(Some(count));
        }
        if processed == 0 {
            return Err(RuntimeError::PrefillBudgetTooSmall {
                budget,
                chunk: count,
            });
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_chunked_prefill_step(
        &mut self,
        prompt_tokens: &[u32],
        processed: &mut usize,
        base_position: usize,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        chunk_tokens: &usize,
        count: usize,
        full: &mut PrefillActivations<B>,
        tail: &mut Option<PrefillActivations<B>>,
    ) -> Result<(), RuntimeError> {
        let batch = Self::select_prefill_batch(count, *chunk_tokens, full, tail)?;
        self.run_prefill_batch(PrefillBatchContext {
            prompt_tokens,
            processed: *processed,
            count,
            base_position,
            state,
            batch,
            attention_shape,
        })?;
        *processed = (*processed)
            .checked_add(count)
            .ok_or(RuntimeError::SizeOverflow)?;
        debug_assert_eq!(
            state.position,
            base_position
                .checked_add(*processed)
                .ok_or(RuntimeError::SizeOverflow)?
        );
        self.copy_prefill_hidden_if_complete(
            batch,
            count,
            *processed,
            prompt_tokens.len(),
            activations,
        )?;
        Ok(())
    }

    fn select_prefill_batch<'a>(
        count: usize,
        chunk_tokens: usize,
        full: &'a mut PrefillActivations<B>,
        tail: &'a mut Option<PrefillActivations<B>>,
    ) -> Result<&'a mut PrefillActivations<B>, RuntimeError> {
        if count == chunk_tokens {
            return Ok(full);
        }
        tail.as_mut().ok_or_else(|| {
            BackendError::operation("select prefill tail", "tail activation storage is missing")
                .into()
        })
    }

    fn copy_prefill_hidden_if_complete(
        &mut self,
        batch: &PrefillActivations<B>,
        count: usize,
        processed: usize,
        prompt_tokens: usize,
        activations: &mut Activations<B>,
    ) -> Result<(), RuntimeError> {
        if processed == prompt_tokens {
            self.backend.copy_f32_row(
                &batch.layer.hidden,
                count - 1,
                self.model.config.n_embd,
                &mut activations.layer.hidden,
            )?;
        }
        Ok(())
    }

    fn run_prefill_batch(
        &mut self,
        batch_context: PrefillBatchContext<'_, B>,
    ) -> Result<(), RuntimeError> {
        let PrefillBatchContext {
            prompt_tokens,
            processed,
            count,
            base_position,
            state,
            batch,
            attention_shape,
        } = batch_context;
        self.forward_prefill_chunk(
            &prompt_tokens[processed..processed + count],
            base_position
                .checked_add(processed)
                .ok_or(RuntimeError::SizeOverflow)?,
            state,
            batch,
            attention_shape,
        )
    }

    pub(super) fn finish_prefill_logits(
        &mut self,
        activations: &mut Activations<B>,
    ) -> Result<(), RuntimeError> {
        let config = &self.model.config;
        self.backend.rms_norm(
            &activations.layer.hidden,
            &self.model.weights.output_norm,
            &mut activations.layer.norm,
            VectorShape::new(1, config.n_embd)?,
            config.rms_epsilon,
        )?;
        let output = match &self.model.weights.output {
            OutputWeight::Separate(weight) => weight,
            OutputWeight::Tied => &self.model.weights.token_embedding,
        };
        self.backend.gemv(
            &output.buffer,
            &activations.layer.norm,
            &mut activations.logits,
            output.shape,
        )?;
        Ok(())
    }

    pub(super) fn finish_prefill_logits_batch(
        &mut self,
        activations: &mut PrefillEvalActivations<B>,
        tokens: usize,
    ) -> Result<(), RuntimeError> {
        let config = &self.model.config;
        self.backend.prefill_rms_norm(
            &activations.forward.layer.hidden,
            &self.model.weights.output_norm,
            &mut activations.forward.layer.norm,
            VectorShape::new(tokens, config.n_embd)?,
            config.rms_epsilon,
        )?;
        let output = match &self.model.weights.output {
            OutputWeight::Separate(weight) => weight,
            OutputWeight::Tied => &self.model.weights.token_embedding,
        };
        self.backend.prefill_gemm(
            &output.buffer,
            &activations.forward.layer.norm,
            &mut activations.logits,
            output.shape,
            tokens,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_position: usize,
        state: &mut KvState<B>,
        activations: &mut PrefillActivations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        if start_position != state.position {
            return Err(BackendError::operation(
                "prepare prefill KV append",
                "the chunk start does not match the committed position",
            )
            .into());
        }
        let range = state.prepare_append(
            &mut self.backend,
            self.model.config.n_layer,
            tokens.len(),
            tokens.len(),
        )?;
        self.prepare_kv_state_views(state, range, attention_shape)?;
        self.prepare_prefill_chunk_inputs(tokens, activations)?;
        let (hidden_shape, query_shape, key_shape, query_rope, key_rope) =
            self.prefill_chunk_shapes(tokens.len())?;
        self.forward_prefill_layers(
            tokens,
            start_position,
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            query_rope,
            key_rope,
            range,
        )?;
        state.commit_append(range)?;
        Ok(())
    }

    fn prepare_prefill_chunk_inputs(
        &mut self,
        tokens: &[u32],
        activations: &mut PrefillActivations<B>,
    ) -> Result<(), RuntimeError> {
        self.backend.write_u32(&mut activations.tokens, tokens)?;
        self.backend.embed_gather_batch(
            &self.model.weights.token_embedding.buffer,
            &activations.tokens,
            &mut activations.layer.hidden,
            self.model.weights.token_embedding.shape,
            tokens.len(),
        )?;
        Ok(())
    }

    fn prefill_chunk_shapes(
        &self,
        tokens: usize,
    ) -> Result<(VectorShape, VectorShape, VectorShape, RopeShape, RopeShape), RuntimeError> {
        let config = &self.model.config;
        let query_rows = tokens
            .checked_mul(config.n_head)
            .ok_or(RuntimeError::SizeOverflow)?;
        let key_rows = tokens
            .checked_mul(config.n_head_kv)
            .ok_or(RuntimeError::SizeOverflow)?;
        Ok((
            VectorShape::new(tokens, config.n_embd)?,
            VectorShape::new(query_rows, config.head_dim)?,
            VectorShape::new(key_rows, config.head_dim)?,
            RopeShape::new(tokens, config.n_head, config.head_dim)?,
            RopeShape::new(tokens, config.n_head_kv, config.head_dim)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_layers(
        &mut self,
        tokens: &[u32],
        start_position: usize,
        state: &mut KvState<B>,
        activations: &mut PrefillActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        let epsilon = self.model.config.rms_epsilon;
        let theta = self.model.config.rope_theta;
        for (layer_index, layer) in self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .iter()
            .enumerate()
        {
            Self::forward_prefill_layer(
                &mut self.backend,
                layer,
                state,
                activations,
                attention_shape,
                hidden_shape,
                query_shape,
                key_shape,
                query_rope,
                key_rope,
                start_position,
                tokens.len(),
                epsilon,
                theta,
                range,
                layer_index,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_layer(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut PrefillActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        tokens: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        Self::prefill_layer_attention(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            query_rope,
            key_rope,
            start_position,
            tokens,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        Self::prefill_layer_ffn(backend, layer, activations, hidden_shape, tokens, epsilon)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_attention(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut PrefillActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        tokens: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        let normalized = Self::prefill_layer_qkv(
            backend,
            layer,
            activations,
            hidden_shape,
            query_shape,
            key_shape,
            query_rope,
            key_rope,
            start_position,
            tokens,
            epsilon,
            theta,
        )?;
        Self::prefill_layer_attention_apply(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            start_position,
            tokens,
            normalized,
            range,
            layer_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_qkv(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut PrefillActivations<B>,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        tokens: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<bool, RuntimeError> {
        backend.prefill_rms_norm(
            &activations.layer.hidden,
            &layer.attention_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.prefill_gemm(
            &layer.query.buffer,
            &activations.layer.norm,
            &mut activations.layer.query,
            layer.query.shape,
            tokens,
        )?;
        backend.prefill_gemm(
            &layer.key.buffer,
            &activations.layer.norm,
            &mut activations.layer.key,
            layer.key.shape,
            tokens,
        )?;
        backend.prefill_gemm(
            &layer.value.buffer,
            &activations.layer.norm,
            &mut activations.layer.value,
            layer.value.shape,
            tokens,
        )?;
        Self::prefill_layer_qk(
            backend,
            &layer.qk_norm,
            activations,
            query_shape,
            key_shape,
            query_rope,
            key_rope,
            start_position,
            epsilon,
            theta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_attention_apply(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut PrefillActivations<B>,
        attention_shape: AttentionShape,
        start_position: usize,
        tokens: usize,
        normalized: bool,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        let (query, key) = Self::prefill_layer_query_key(
            normalized,
            &activations.layer.query,
            &activations.layer.key,
            &activations.layer.query_norm,
            &activations.layer.key_norm,
        );
        let target = state.write_span(layer_index, range)?;
        backend.kv_append_chunk_span(
            key,
            &activations.layer.value,
            target,
            attention_shape,
            start_position,
            tokens,
        )?;
        let spans = state.read_spans(layer_index)?;
        let cache = KvReadView::new(&spans)?;
        backend.attention_prefill_spans(
            query,
            cache,
            &mut activations.layer.attention,
            attention_shape,
            start_position,
            tokens,
        )?;
        backend.prefill_gemm(
            &layer.attention_output.buffer,
            &activations.layer.attention,
            &mut activations.layer.residual,
            layer.attention_output.shape,
            tokens,
        )?;
        backend.residual_add(
            &activations.layer.hidden,
            &activations.layer.residual,
            &mut activations.layer.attention,
        )?;
        Ok(())
    }

    fn prefill_layer_query_key<'a>(
        normalized: bool,
        query: &'a B::Buffer,
        key: &'a B::Buffer,
        query_norm: &'a B::Buffer,
        key_norm: &'a B::Buffer,
    ) -> (&'a B::Buffer, &'a B::Buffer) {
        if normalized {
            (query_norm, key_norm)
        } else {
            (query, key)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_qk(
        backend: &mut B,
        qk_norm: &QkNorm<B>,
        activations: &mut PrefillActivations<B>,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<bool, RuntimeError> {
        match qk_norm {
            QkNorm::Rms { query, key } => {
                Self::prefill_layer_qk_rms(
                    backend,
                    activations,
                    query,
                    key,
                    query_shape,
                    key_shape,
                    query_rope,
                    key_rope,
                    start_position,
                    epsilon,
                    theta,
                )?;
                Ok(true)
            }
            QkNorm::Identity => {
                Self::prefill_layer_qk_rope(
                    backend,
                    activations,
                    query_rope,
                    key_rope,
                    start_position,
                    theta,
                )?;
                Ok(false)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_layer_qk_rms(
        backend: &mut B,
        activations: &mut PrefillActivations<B>,
        query_weight: &B::Buffer,
        key_weight: &B::Buffer,
        query_shape: VectorShape,
        key_shape: VectorShape,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), RuntimeError> {
        backend.prefill_rms_norm_rope(
            &activations.layer.query,
            query_weight,
            &mut activations.layer.query_norm,
            query_shape,
            query_rope,
            start_position,
            epsilon,
            theta,
        )?;
        backend.prefill_rms_norm_rope(
            &activations.layer.key,
            key_weight,
            &mut activations.layer.key_norm,
            key_shape,
            key_rope,
            start_position,
            epsilon,
            theta,
        )?;
        Ok(())
    }

    fn prefill_layer_qk_rope(
        backend: &mut B,
        activations: &mut PrefillActivations<B>,
        query_rope: RopeShape,
        key_rope: RopeShape,
        start_position: usize,
        theta: f32,
    ) -> Result<(), RuntimeError> {
        backend.rope(
            &mut activations.layer.query,
            start_position,
            query_rope,
            theta,
        )?;
        backend.rope(&mut activations.layer.key, start_position, key_rope, theta)?;
        Ok(())
    }

    fn prefill_layer_ffn(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut PrefillActivations<B>,
        hidden_shape: VectorShape,
        tokens: usize,
        epsilon: f32,
    ) -> Result<(), RuntimeError> {
        backend.prefill_rms_norm(
            &activations.layer.attention,
            &layer.ffn_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.prefill_gemm(
            &layer.ffn_gate.buffer,
            &activations.layer.norm,
            &mut activations.layer.gate,
            layer.ffn_gate.shape,
            tokens,
        )?;
        backend.prefill_gemm(
            &layer.ffn_up.buffer,
            &activations.layer.norm,
            &mut activations.layer.up,
            layer.ffn_up.shape,
            tokens,
        )?;
        backend.swiglu(
            &activations.layer.gate,
            &activations.layer.up,
            &mut activations.layer.ffn,
        )?;
        backend.prefill_gemm(
            &layer.ffn_down.buffer,
            &activations.layer.ffn,
            &mut activations.layer.residual,
            layer.ffn_down.shape,
            tokens,
        )?;
        backend.residual_add(
            &activations.layer.attention,
            &activations.layer.residual,
            &mut activations.layer.hidden,
        )?;
        Ok(())
    }
}

#[derive(Debug)]
pub(super) enum PreparedPrefill<B: Backend> {
    Reused,
    Sequential,
    Chunked {
        plan: PrefillPlan,
        chunk_tokens: usize,
        full: PrefillActivations<B>,
        tail: Option<PrefillActivations<B>>,
        workspace: PrefillWorkspace,
    },
}

#[derive(Debug, Clone, Copy)]
enum SequentialPrefillOutput {
    Hidden,
    Logits,
}

impl SequentialPrefillOutput {
    fn for_position(position: usize, last_quantum_position: usize) -> Self {
        if position == last_quantum_position {
            Self::Logits
        } else {
            Self::Hidden
        }
    }
}

fn prepared_prefill_workspace<B: Backend>(prepared: &PreparedPrefill<B>) -> PrefillWorkspace {
    match prepared {
        PreparedPrefill::Chunked { workspace, .. } => *workspace,
        PreparedPrefill::Reused | PreparedPrefill::Sequential => PrefillWorkspace::default(),
    }
}

pub(super) fn dense_replay_split(
    reuse_class: SessionReuseClass,
    reused_tokens: usize,
    boundary: usize,
    prompt_tokens: usize,
) -> Option<usize> {
    (reuse_class == SessionReuseClass::RestoreReplay
        && reused_tokens == 0
        && boundary > 0
        && boundary < prompt_tokens)
        .then_some(boundary)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PrefillExecution {
    pub(super) processed_tokens: usize,
    pub(super) cancelled: bool,
    pub(super) complete: bool,
    pub(super) workspace: PrefillWorkspace,
    pub(super) prefill_method: PrefillMethod,
}

pub(super) fn cancelled_result(
    prompt_tokens: Vec<u32>,
    prefill_duration: Duration,
    prefill_method: PrefillMethod,
    prefill_workspace: PrefillWorkspace,
) -> GenerationResult {
    GenerationResult {
        termination: GenerationTermination::Cancelled,
        stats: GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            emitted_tokens: 0,
            decode_evaluations: 0,
            prefill_duration,
            ttft_duration: None,
            decode_duration: Duration::ZERO,
            verify_duration: Duration::ZERO,
            cancelled: true,
            prefill_method,
            prefill_workspace,
            speculation: SpeculationStats::default(),
        },
        prompt_tokens,
        tokens: Vec::new(),
        logits: Vec::new(),
        decode_profile: None,
    }
}
