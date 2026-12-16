use super::*;

struct GenerationStep {
    evaluations: usize,
    outcome: Option<SpeculationOutcome>,
    sequential_logits: bool,
}

struct GenerationInitialization {
    termination: Option<GenerationTermination>,
    host_sampling: bool,
    mirostat: Option<MirostatState>,
    output_constraint: Option<crate::constraint::JsonObjectConstraint>,
    profile: GenerationProfile,
    use_graph: bool,
    adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
    correctable_controller: Option<CorrectableController>,
}

pub(super) enum GenerationProfile {
    Inactive,
    Recording {
        target: NonZeroUsize,
        start: Instant,
        steps: usize,
    },
    Finished(Option<DecodeProfile>),
}

impl GenerationProfile {
    pub(super) fn record_step<F>(&mut self, end_profile: F) -> Result<(), RuntimeError>
    where
        F: FnOnce(usize, Duration) -> Result<Option<DecodeProfile>, BackendError>,
    {
        let Self::Recording {
            target,
            start,
            steps,
        } = self
        else {
            return Ok(());
        };
        *steps += 1;
        if *steps == target.get() {
            let completed_steps = *steps;
            let elapsed = start.elapsed();
            // A failed backend close can consume its events. It must not run twice.
            *self = Self::Inactive;
            *self = Self::Finished(end_profile(completed_steps, elapsed)?);
        }
        Ok(())
    }

    pub(super) fn finish<F>(self, end_profile: F) -> Result<Option<DecodeProfile>, RuntimeError>
    where
        F: FnOnce(usize, Duration) -> Result<Option<DecodeProfile>, BackendError>,
    {
        match self {
            Self::Inactive => Ok(None),
            Self::Recording { start, steps, .. } => Ok(end_profile(steps, start.elapsed())?),
            Self::Finished(profile) => Ok(profile),
        }
    }
}

impl<B: Backend> Runtime<B> {
    #[allow(clippy::too_many_arguments)]
    fn initialize_generation_decode<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        mut output_constraint: Option<crate::constraint::JsonObjectConstraint>,
        reuse_class: SessionReuseClass,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        logits: &mut Vec<LogitSnapshot>,
        context: &[u32],
        tokens: &mut Vec<u32>,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
        attention_shape: AttentionShape,
    ) -> Result<GenerationInitialization, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let host_sampling = Self::uses_host_sampling(options, output_constraint.is_some());
        let mut mirostat = Self::restore_mirostat(session, options, reuse_class);
        let first = self.sample_first_generation(
            state,
            activations,
            options,
            rng,
            host_sampling,
            row,
            logits,
            context,
            &mut mirostat,
            &mut output_constraint,
        )?;
        emit(&self.model, first, tokens, on_token)?;
        let termination = Self::poll_generation_termination(cancelled, stopped);
        let eos = self.model.stop_tokens();
        let profile_target = Self::generation_profile_target(options, tokens.len())?;
        let profile = self.begin_generation_profile(profile_target, first, eos, termination)?;
        let use_graph = Self::generation_graph_after_first(
            options,
            profile_target,
            self.backend.decode_graph_supported(),
            eos,
            first_token(tokens),
            termination.is_some(),
        );
        if use_graph {
            self.capture_decode_graph(state, activations, attention_shape)?;
        }
        let (adaptive_controller, correctable_controller) =
            Self::restore_generation_controllers(session, options);
        Ok(GenerationInitialization {
            termination,
            host_sampling,
            mirostat,
            output_constraint,
            profile,
            use_graph,
            adaptive_controller,
            correctable_controller,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_step(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        attention_shape: AttentionShape,
        drafted: &Draft,
        correctable_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        use_graph: bool,
        host_sampling: bool,
        prompt_tokens: &[u32],
        tokens: &mut [u32],
        logits: &mut Vec<LogitSnapshot>,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        mirostat: &mut Option<MirostatState>,
        output_constraint: &mut Option<crate::constraint::JsonObjectConstraint>,
    ) -> Result<GenerationStep, RuntimeError> {
        if drafted.is_empty() {
            self.run_plain_generation_step(
                state,
                activations,
                attention_shape,
                options,
                rng,
                use_graph,
                host_sampling,
                prompt_tokens,
                tokens,
                logits,
                row,
                context,
                committed,
                mirostat,
                output_constraint,
            )?;
            return Ok(GenerationStep {
                evaluations: 1,
                outcome: None,
                sequential_logits: false,
            });
        }
        let verifier_positions = drafted.tokens().len() + 1;
        self.ensure_correctable_verifier_capacity(verify_activations, options, verifier_positions)?;
        let (outcome, sequential_logits) = self.speculative_round(
            state,
            activations,
            verify_activations
                .get_mut(verifier_positions)
                .and_then(Option::as_mut),
            attention_shape,
            drafted.tokens(),
            correctable_distributions,
            options,
            rng,
            row,
            context,
            committed,
        )?;
        Ok(GenerationStep {
            evaluations: outcome.evaluations,
            outcome: Some(outcome),
            sequential_logits,
        })
    }

    fn ensure_correctable_verifier_capacity(
        &mut self,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        options: &GenerateOptions,
        verifier_positions: usize,
    ) -> Result<(), RuntimeError> {
        if matches!(options.speculation, Speculation::Correctable(_))
            && self.backend.verify_supported()
            && options.kv_cache_dtype != KvCacheDtype::Q8
            && verify_activations[verifier_positions].is_none()
        {
            verify_activations[verifier_positions] = Some(VerifyActivations::new(
                &mut self.backend,
                &self.model.config,
                verifier_positions,
            )?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_plain_generation_step(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        options: &GenerateOptions,
        rng: SamplerRng,
        use_graph: bool,
        host_sampling: bool,
        prompt_tokens: &[u32],
        tokens: &[u32],
        logits: &mut Vec<LogitSnapshot>,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        mirostat: &mut Option<MirostatState>,
        output_constraint: &mut Option<crate::constraint::JsonObjectConstraint>,
    ) -> Result<(), RuntimeError> {
        self.run_plain_forward(
            state,
            activations,
            attention_shape,
            use_graph,
            host_sampling,
        )?;
        if host_sampling {
            context.truncate(prompt_tokens.len());
            context.extend_from_slice(tokens);
            self.read_raw_logit_row(activations, row)?;
            let token = self.sample_on_host(
                options,
                rng,
                state.position - 1,
                row,
                logits,
                context,
                mirostat.as_mut(),
                output_constraint.as_mut(),
            )?;
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            committed.push(token);
        } else {
            committed.push(self.read_sample(
                activations,
                options.logit_capture,
                logits,
                state.position - 1,
            )?);
        }
        Ok(())
    }

    fn run_plain_forward(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        use_graph: bool,
        host_sampling: bool,
    ) -> Result<(), RuntimeError> {
        if use_graph {
            self.run_graph_forward(state, activations, attention_shape)?;
        } else {
            self.forward(state, activations, attention_shape)?;
            if !host_sampling {
                self.enqueue_sample(activations)?;
            }
        }
        Ok(())
    }

    fn run_graph_forward(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        let device_position =
            u32::try_from(state.position).map_err(|_| RuntimeError::ContextCapacity {
                requested: state.position,
                capacity: u32::MAX as usize,
            })?;
        self.backend
            .write_u32(&mut state.device_position, &[device_position])?;
        let range = state.prepare_append(&mut self.backend, self.model.config.n_layer, 1, 32)?;
        if state.graph_revision != Some(self.graph_revision_token(state)) {
            self.capture_decode_graph(state, activations, attention_shape)?;
        } else {
            self.prepare_kv_state_views(state, range, attention_shape)?;
        }
        self.backend.replay_decode_graph()?;
        state.commit_append(range)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_generation_round(
        adaptive_round: Option<(std::num::NonZeroUsize, Duration)>,
        correctable_round: Option<(
            Option<crate::CorrectablePlan>,
            std::num::NonZeroUsize,
            Duration,
        )>,
        committed_len: usize,
        produced_len: usize,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &mut Option<CorrectableController>,
        round_duration: Duration,
        correctable_proposed: usize,
        correctable_accepted: usize,
        correctable_overlap: f64,
        correctable_overlap_proposals: usize,
    ) -> Result<(), RuntimeError> {
        if let (Some((verifier_positions, controller_duration)), Some(_)) =
            (adaptive_round, std::num::NonZeroUsize::new(committed_len))
        {
            let produced_tokens =
                std::num::NonZeroUsize::new(produced_len).ok_or(RuntimeError::SizeOverflow)?;
            adaptive_controller
                .as_mut()
                .expect("adaptive rounds have a controller")
                .observe(crate::adaptive_draft::AdaptiveObservation {
                    verifier_positions,
                    produced_tokens,
                    wall_duration: round_duration,
                    controller_duration,
                })
                .expect("runtime verifier widths are in [1, 8]");
        }
        if let (Some((plan, verifier_positions, controller_duration)), Some(_)) = (
            correctable_round,
            std::num::NonZeroUsize::new(committed_len),
        ) {
            let produced_tokens =
                std::num::NonZeroUsize::new(produced_len).ok_or(RuntimeError::SizeOverflow)?;
            correctable_controller
                .as_mut()
                .expect("correctable rounds have a controller")
                .observe(CorrectableObservation {
                    plan,
                    verifier_positions,
                    produced_tokens,
                    proposed_tokens: correctable_proposed,
                    accepted_tokens: correctable_accepted,
                    overlap_sum: correctable_overlap,
                    overlap_proposals: correctable_overlap_proposals,
                    wall_duration: round_duration,
                    controller_duration,
                })?;
        }
        Ok(())
    }

    fn generation_produced_tokens(
        outcome: Option<&SpeculationOutcome>,
        emitted: usize,
    ) -> Result<usize, RuntimeError> {
        outcome.map_or(Ok(emitted), |outcome| {
            outcome
                .accepted
                .checked_add(1)
                .ok_or(RuntimeError::SizeOverflow)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_generation_tokens<F, C, S>(
        &self,
        committed: &mut Vec<u32>,
        tokens: &mut Vec<u32>,
        max_tokens: usize,
        eos: StopTokenSet,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
    ) -> Result<Option<GenerationTermination>, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        for token in committed.drain(..) {
            emit(&self.model, token, tokens, on_token)?;
            if let Some(termination) = Self::poll_generation_termination(cancelled, stopped) {
                return Ok(Some(termination));
            }
            if tokens.len() >= max_tokens || eos.contains(token) {
                break;
            }
        }
        Ok(None)
    }

    fn record_generation_controller_stats(
        speculation: &mut SpeculationStats,
        adaptive_controller: &Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &Option<CorrectableController>,
    ) {
        if let Some(controller) = adaptive_controller.as_ref() {
            let adaptive = controller.stats();
            speculation.adaptive_plain_rounds = adaptive.plain_rounds;
            speculation.adaptive_speculative_rounds = adaptive.speculative_rounds;
            speculation.adaptive_below_gate_rounds = adaptive.below_gate_rounds;
            speculation.adaptive_regret_limited_rounds = adaptive.regret_limited_rounds;
            speculation.adaptive_suffix_proposals = adaptive.suffix_proposals;
            speculation.adaptive_recycling_proposals = adaptive.recycling_proposals;
            speculation.adaptive_controller_duration = adaptive.controller_duration;
            speculation.adaptive_width_rounds = adaptive.width_rounds;
        }
        if let Some(controller) = correctable_controller.as_ref() {
            let correctable = controller.stats();
            speculation.correctable_plain_rounds = correctable.plain_rounds;
            speculation.correctable_speculative_rounds = correctable.speculative_rounds;
            speculation.correctable_below_gate_rounds = correctable.below_gate_rounds;
            speculation.correctable_regret_limited_rounds = correctable.regret_limited_rounds;
            speculation.correctable_plan_rounds = correctable.plan_rounds;
            speculation.correctable_width_rounds = correctable.width_rounds;
            speculation.correctable_controller_duration = correctable.controller_duration;
            speculation.correctable_overlap_sum = correctable.overlap_sum;
            speculation.correctable_overlap_proposals =
                usize::try_from(correctable.overlap_proposals).unwrap_or(usize::MAX);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_generation_session(
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        tokens: &[u32],
        state: SequenceState<B>,
        activations: SessionBuffers<B>,
        reuse_class: SessionReuseClass,
        replay_prefill_boundary: usize,
        termination: GenerationTermination,
        mirostat: Option<MirostatState>,
        adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: Option<CorrectableController>,
    ) {
        if termination == GenerationTermination::Cancelled {
            session.invalidate();
            return;
        }
        let mut evaluated_tokens = prompt_tokens.to_vec();
        evaluated_tokens.extend_from_slice(tokens);
        evaluated_tokens.truncate(state.position().min(evaluated_tokens.len()));
        session.retained_logits_position = Some(state.position());
        session.allocation_context = state.attention().allocation_context();
        session.state = Some(state);
        session.activations = Some(activations);
        session.evaluated_tokens = evaluated_tokens;
        session.restored_tokens.clear();
        session.prefill_boundary =
            if reuse_class == SessionReuseClass::Cold || replay_prefill_boundary == 0 {
                prompt_tokens.len()
            } else {
                replay_prefill_boundary
            };
        session.mirostat = mirostat;
        session.adaptive_controller = adaptive_controller;
        session.correctable_controller = correctable_controller;
        session.pending_fork = None;
        session.pending_wake = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_generation_decode<F, C, S>(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: GenerateOptions,
        output_constraint: Option<crate::constraint::JsonObjectConstraint>,
        prefill_start: Instant,
        prefill_duration: Duration,
        prefill: PrefillExecution,
        attention_shape: AttentionShape,
        state: &mut Option<KvState<B>>,
        activations: &mut Option<Activations<B>>,
        reuse_class: SessionReuseClass,
        reused_tokens: usize,
        cached_tokens: usize,
        restored_common: usize,
        common_tokens: usize,
        replay_prefill_boundary: usize,
        mut on_token: F,
        mut cancelled: C,
        mut stopped: S,
        mut verify_activations: Vec<Option<VerifyActivations<B>>>,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let state_ref = state.as_mut().ok_or(RuntimeError::SizeOverflow)?;
        let activations_ref = activations.as_mut().ok_or(RuntimeError::SizeOverflow)?;
        let mut tokens = Vec::with_capacity(options.max_tokens);
        let mut logits: Vec<LogitSnapshot> = Vec::new();
        let mut row: Vec<f32> = Vec::new();
        let mut committed: Vec<u32> = Vec::new();
        let mut context: Vec<u32> = prompt_tokens.to_vec();
        let mut speculation = SpeculationStats::default();
        let rng = SamplerRng::new(options.seed);
        let initialized = self.initialize_generation_decode(
            session,
            &options,
            output_constraint,
            reuse_class,
            state_ref,
            activations_ref,
            rng,
            &mut row,
            &mut logits,
            &context,
            &mut tokens,
            &mut on_token,
            &mut cancelled,
            &mut stopped,
            attention_shape,
        )?;
        let GenerationInitialization {
            termination: initial_termination,
            host_sampling,
            mut mirostat,
            mut output_constraint,
            mut profile,
            use_graph,
            mut adaptive_controller,
            mut correctable_controller,
        } = initialized;
        let ttft_duration = prefill_start.elapsed();
        let eos = self.model.stop_tokens();
        let mut decode_duration = Duration::ZERO;
        let mut verify_duration = Duration::ZERO;
        let mut decode_evaluations = 0;
        let termination = match initial_termination {
            Some(termination) => termination,
            None => self.run_generation_iterations(
                prompt_tokens,
                &options,
                attention_shape,
                state_ref,
                activations_ref,
                &mut verify_activations,
                use_graph,
                host_sampling,
                &mut tokens,
                &mut logits,
                &mut row,
                &mut context,
                &mut committed,
                &mut mirostat,
                &mut output_constraint,
                &mut adaptive_controller,
                &mut correctable_controller,
                &mut speculation,
                &mut verify_duration,
                &mut decode_duration,
                &mut decode_evaluations,
                rng,
                &mut on_token,
                &mut cancelled,
                &mut stopped,
                eos,
                &mut profile,
            )?,
        };
        let decode_profile =
            profile.finish(|steps, elapsed| self.backend.end_decode_profile(steps, elapsed))?;
        Self::record_generation_controller_stats(
            &mut speculation,
            &adaptive_controller,
            &correctable_controller,
        );
        let emitted_tokens = tokens.len();
        self.finish_generation_decode_state(
            session,
            prompt_tokens,
            &tokens,
            state,
            activations,
            reuse_class,
            reused_tokens,
            cached_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
            termination,
            mirostat,
            adaptive_controller,
            correctable_controller,
        )?;
        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            tokens,
            termination,
            stats: GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                emitted_tokens,
                decode_evaluations,
                prefill_duration,
                ttft_duration: Some(ttft_duration),
                decode_duration,
                verify_duration,
                cancelled: termination == GenerationTermination::Cancelled,
                speculation,
                prefill_method: prefill.prefill_method,
                prefill_workspace: prefill.workspace,
            },
            logits,
            decode_profile,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_iterations<F, C, S>(
        &mut self,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
        attention_shape: AttentionShape,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        use_graph: bool,
        host_sampling: bool,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<LogitSnapshot>,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        mirostat: &mut Option<MirostatState>,
        output_constraint: &mut Option<crate::constraint::JsonObjectConstraint>,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &mut Option<CorrectableController>,
        speculation: &mut SpeculationStats,
        verify_duration: &mut Duration,
        decode_duration: &mut Duration,
        decode_evaluations: &mut usize,
        rng: SamplerRng,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
        eos: StopTokenSet,
        profile: &mut GenerationProfile,
    ) -> Result<GenerationTermination, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        while tokens.len() < options.max_tokens && !eos.contains(first_token(tokens)) {
            if let Some(termination) = Self::poll_generation_termination(cancelled, stopped) {
                return Ok(termination);
            }
            if let Some(termination) = self.run_generation_round(
                prompt_tokens,
                options,
                attention_shape,
                state,
                activations,
                verify_activations,
                use_graph,
                host_sampling,
                tokens,
                logits,
                row,
                context,
                committed,
                mirostat,
                output_constraint,
                adaptive_controller,
                correctable_controller,
                speculation,
                verify_duration,
                decode_duration,
                decode_evaluations,
                rng,
                on_token,
                cancelled,
                stopped,
            )? {
                return Ok(termination);
            }
            profile
                .record_step(|steps, elapsed| self.backend.end_decode_profile(steps, elapsed))?;
            if let Some(termination) = Self::poll_generation_termination(cancelled, stopped) {
                return Ok(termination);
            }
        }
        Ok(GenerationTermination::Completed)
    }

    pub(super) fn poll_generation_termination<C, S>(
        cancelled: &mut C,
        stopped: &mut S,
    ) -> Option<GenerationTermination>
    where
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        if stopped() {
            return Some(GenerationTermination::Stopped);
        }
        cancelled().then_some(GenerationTermination::Cancelled)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_generation_decode_state(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        tokens: &[u32],
        state: &mut Option<KvState<B>>,
        activations: &mut Option<Activations<B>>,
        reuse_class: SessionReuseClass,
        reused_tokens: usize,
        cached_tokens: usize,
        restored_common: usize,
        common_tokens: usize,
        replay_prefill_boundary: usize,
        termination: GenerationTermination,
        mirostat: Option<MirostatState>,
        adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: Option<CorrectableController>,
    ) -> Result<(), RuntimeError> {
        self.backend.synchronize()?;
        session.last_replay = SessionReplay::for_prompt(
            reuse_class,
            cached_tokens.max(session.restored_tokens.len()),
            reused_tokens,
            restored_common.max(common_tokens),
            prompt_tokens.len(),
        );
        if termination == GenerationTermination::Cancelled {
            self.retire_decode_graph()?;
        }
        let state = state.take().ok_or(RuntimeError::SizeOverflow)?;
        let activations = activations.take().ok_or(RuntimeError::SizeOverflow)?;
        Self::commit_generation_session(
            session,
            prompt_tokens,
            tokens,
            SequenceState::Dense(state),
            SessionBuffers::Dense(activations),
            reuse_class,
            replay_prefill_boundary,
            termination,
            mirostat,
            adaptive_controller,
            correctable_controller,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_generation_round<F, C, S>(
        &mut self,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
        attention_shape: AttentionShape,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        use_graph: bool,
        host_sampling: bool,
        tokens: &mut Vec<u32>,
        logits: &mut Vec<LogitSnapshot>,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        mirostat: &mut Option<MirostatState>,
        output_constraint: &mut Option<crate::constraint::JsonObjectConstraint>,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &mut Option<CorrectableController>,
        speculation: &mut SpeculationStats,
        verify_duration: &mut Duration,
        decode_duration: &mut Duration,
        decode_evaluations: &mut usize,
        rng: SamplerRng,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
    ) -> Result<Option<GenerationTermination>, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        let decode_start = Instant::now();
        let start_position = state.position;
        let emitted_before = tokens.len();
        committed.clear();
        let GenerationDraft {
            drafted,
            adaptive_round,
            correctable_round,
            correctable_distributions,
        } = Self::choose_generation_draft(
            options,
            prompt_tokens,
            tokens,
            context,
            state.position,
            rng,
            adaptive_controller,
            correctable_controller,
        )?;
        let step = self.run_generation_step(
            state,
            activations,
            verify_activations,
            attention_shape,
            &drafted,
            correctable_distributions.as_deref(),
            options,
            rng,
            use_graph,
            host_sampling,
            prompt_tokens,
            tokens,
            logits,
            row,
            context,
            committed,
            mirostat,
            output_constraint,
        )?;
        *decode_evaluations = decode_evaluations
            .checked_add(step.evaluations)
            .ok_or(RuntimeError::SizeOverflow)?;
        Self::record_generation_outcome(step.outcome.as_ref(), speculation, verify_duration);
        let round_duration = decode_start.elapsed();
        let termination = self.emit_generation_round_tokens(
            committed,
            tokens,
            options.max_tokens,
            self.model.stop_tokens(),
            on_token,
            cancelled,
            stopped,
        )?;
        let measured_duration = if termination == Some(GenerationTermination::Cancelled) {
            round_duration
        } else {
            self.finish_generation_round(
                state,
                activations,
                verify_activations,
                drafted.tokens().len() + 1,
                &step,
                start_position,
                emitted_before,
                tokens,
                tokens.len(),
                adaptive_round,
                correctable_round,
                adaptive_controller,
                correctable_controller,
                round_duration,
                Instant::now(),
            )?
        };
        *decode_duration += measured_duration;
        Ok(termination)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_generation_round(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        verifier_positions: usize,
        step: &GenerationStep,
        start_position: usize,
        emitted_before: usize,
        tokens: &[u32],
        token_count: usize,
        adaptive_round: Option<(std::num::NonZeroUsize, Duration)>,
        correctable_round: Option<(
            Option<crate::CorrectablePlan>,
            std::num::NonZeroUsize,
            Duration,
        )>,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &mut Option<CorrectableController>,
        round_duration: Duration,
        finalization_start: Instant,
    ) -> Result<Duration, RuntimeError> {
        let emitted = token_count.saturating_sub(emitted_before);
        let produced = Self::generation_produced_tokens(step.outcome.as_ref(), emitted)?;
        let (correctable_proposed, correctable_accepted, correctable_overlap, overlap_proposals) =
            Self::generation_outcome_counts(step.outcome.as_ref());
        self.finalize_generation_boundary(
            state,
            activations,
            verify_activations,
            verifier_positions,
            step,
            start_position,
            emitted_before,
            tokens,
            token_count,
            emitted,
        )?;
        let measured_duration = round_duration + finalization_start.elapsed();
        Self::observe_generation_round(
            adaptive_round,
            correctable_round,
            emitted,
            produced,
            adaptive_controller,
            correctable_controller,
            measured_duration,
            correctable_proposed,
            correctable_accepted,
            correctable_overlap,
            overlap_proposals,
        )?;
        Ok(measured_duration)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_generation_boundary(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        verifier_positions: usize,
        step: &GenerationStep,
        start_position: usize,
        emitted_before: usize,
        tokens: &[u32],
        token_count: usize,
        emitted: usize,
    ) -> Result<(), RuntimeError> {
        let discarded =
            Self::truncate_generation_round(state, start_position, emitted_before, token_count)?;
        if discarded && emitted > 0 {
            let token = *tokens.last().ok_or(RuntimeError::SizeOverflow)?;
            self.backend.write_u32(&mut activations.sampled, &[token])?;
        }
        let restored_logits = self.restore_finished_logits_if_needed(
            activations,
            verify_activations,
            verifier_positions,
            step,
            discarded,
            emitted,
        )?;
        if discarded || restored_logits {
            self.backend.synchronize()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_finished_logits_if_needed(
        &mut self,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        verifier_positions: usize,
        step: &GenerationStep,
        discarded: bool,
        emitted: usize,
    ) -> Result<bool, RuntimeError> {
        match emitted.checked_sub(1) {
            Some(retained_row) => self.restore_finished_logits(
                activations,
                verify_activations,
                verifier_positions,
                step,
                discarded,
                retained_row,
            ),
            None => Ok(false),
        }
    }

    fn generation_outcome_counts(
        outcome: Option<&SpeculationOutcome>,
    ) -> (usize, usize, f64, usize) {
        outcome.map_or((0, 0, 0.0, 0), |outcome| {
            (
                outcome.proposed,
                outcome.accepted,
                outcome.overlap_sum,
                outcome.overlap_proposals,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_finished_logits(
        &mut self,
        activations: &mut Activations<B>,
        verify_activations: &mut [Option<VerifyActivations<B>>],
        verifier_positions: usize,
        step: &GenerationStep,
        discarded: bool,
        retained_row: usize,
    ) -> Result<bool, RuntimeError> {
        let verify_source = step
            .outcome
            .as_ref()
            .filter(|outcome| outcome.verified_positions > 0)
            .and_then(|_| verify_activations.get(verifier_positions))
            .and_then(Option::as_ref);
        let needs_restore = if step.sequential_logits {
            discarded
        } else {
            verify_source.is_some()
        };
        if needs_restore {
            self.restore_generation_logits(
                activations,
                step.sequential_logits,
                verify_source,
                retained_row,
            )?;
        }
        Ok(needs_restore)
    }

    fn restore_generation_logits(
        &mut self,
        activations: &mut Activations<B>,
        sequential_logits: bool,
        verify_activations: Option<&VerifyActivations<B>>,
        row: usize,
    ) -> Result<(), RuntimeError> {
        if sequential_logits {
            let scratch = self
                .speculative_logits
                .as_ref()
                .ok_or(RuntimeError::SizeOverflow)?;
            if row >= scratch.rows {
                return Err(RuntimeError::SizeOverflow);
            }
            self.backend.copy_f32_row(
                &scratch.buffer,
                row,
                self.model.config.vocab_size,
                &mut activations.logits,
            )?;
        } else if let Some(verify_activations) = verify_activations {
            self.backend.copy_f32_row(
                &verify_activations.logits,
                row,
                self.model.config.vocab_size,
                &mut activations.logits,
            )?;
        }
        Ok(())
    }

    fn truncate_generation_round(
        state: &mut KvState<B>,
        start_position: usize,
        emitted_before: usize,
        token_count: usize,
    ) -> Result<bool, RuntimeError> {
        let emitted = token_count.saturating_sub(emitted_before);
        let target = start_position
            .checked_add(emitted)
            .ok_or(RuntimeError::SizeOverflow)?;
        if state.position > target {
            state.truncate(target)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn speculative_logit_rows(options: &GenerateOptions) -> Result<usize, RuntimeError> {
        let max_rows = options.max_tokens.saturating_sub(1);
        if max_rows == 0 || options.speculation == Speculation::Disabled {
            return Ok(0);
        }
        let maximum_positions = match options.speculation {
            Speculation::Suffix(drafter) => drafter
                .proposal()
                .get()
                .checked_add(1)
                .ok_or(RuntimeError::SizeOverflow)?,
            Speculation::Adaptive(drafter) => drafter.maximum_verifier_positions(),
            Speculation::Correctable(drafter) => drafter.maximum_verifier_positions(),
            Speculation::Disabled => return Ok(0),
        };
        Ok(maximum_positions.min(max_rows))
    }

    pub(super) fn ensure_speculative_logits(
        &mut self,
        options: &GenerateOptions,
    ) -> Result<(), RuntimeError> {
        let rows = Self::speculative_logit_rows(options)?;
        let current_rows = self
            .speculative_logits
            .as_ref()
            .map_or(0, |scratch| scratch.rows);
        if rows <= current_rows {
            return Ok(());
        }
        let elements = rows
            .checked_mul(self.model.config.vocab_size)
            .ok_or(RuntimeError::SizeOverflow)?;
        let buffer = self
            .backend
            .allocate_classified(BufferLayout::f32(elements)?, MemoryClass::BackendScratch)?;
        self.speculative_logits = Some(SpeculativeLogitScratch { buffer, rows });
        Ok(())
    }

    fn record_generation_outcome(
        outcome: Option<&SpeculationOutcome>,
        speculation: &mut SpeculationStats,
        verify_duration: &mut Duration,
    ) {
        if let Some(outcome) = outcome {
            speculation.proposed += outcome.proposed;
            speculation.accepted += outcome.accepted;
            speculation.rounds += 1;
            speculation.draft_width = speculation.draft_width.max(outcome.proposed);
            speculation.correctable_overlap_sum += outcome.overlap_sum;
            speculation.correctable_overlap_proposals += outcome.overlap_proposals;
            if outcome.verified_positions > 0 {
                speculation.verify_passes += 1;
                speculation.verified_positions += outcome.verified_positions;
                *verify_duration += outcome.verify_duration;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_generation_round_tokens<F, C, S>(
        &mut self,
        committed: &mut Vec<u32>,
        tokens: &mut Vec<u32>,
        max_tokens: usize,
        eos: StopTokenSet,
        on_token: &mut F,
        cancelled: &mut C,
        stopped: &mut S,
    ) -> Result<Option<GenerationTermination>, RuntimeError>
    where
        F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
        C: FnMut() -> bool,
        S: FnMut() -> bool,
    {
        self.emit_generation_tokens(
            committed, tokens, max_tokens, eos, on_token, cancelled, stopped,
        )
    }

    pub(super) fn uses_host_sampling(options: &GenerateOptions, has_constraint: bool) -> bool {
        options.sampler != Sampler::greedy()
            || options.penalties.is_active()
            || options.mirostat.is_some()
            || has_constraint
    }

    fn generation_profile_target(
        options: &GenerateOptions,
        emitted_tokens: usize,
    ) -> Result<usize, RuntimeError> {
        match options.decode_profile {
            DecodeProfileMode::Disabled => Ok(0),
            DecodeProfileMode::Steps(steps) => Ok(steps
                .get()
                .min(options.max_tokens.saturating_sub(emitted_tokens))),
        }
    }

    pub(super) fn begin_generation_profile(
        &mut self,
        target: usize,
        first_token: u32,
        eos: StopTokenSet,
        termination: Option<GenerationTermination>,
    ) -> Result<GenerationProfile, RuntimeError> {
        if termination.is_some() || eos.contains(first_token) {
            return Ok(GenerationProfile::Inactive);
        }
        let Some(target) = NonZeroUsize::new(target) else {
            return Ok(GenerationProfile::Inactive);
        };
        let operations_per_step = self
            .model
            .config
            .n_layer
            .checked_mul(18)
            .and_then(|operations| operations.checked_add(4))
            .ok_or(RuntimeError::SizeOverflow)?;
        let operations = operations_per_step
            .checked_mul(target.get())
            .ok_or(RuntimeError::SizeOverflow)?;
        self.backend.begin_decode_profile(operations)?;
        Ok(GenerationProfile::Recording {
            target,
            start: Instant::now(),
            steps: 0,
        })
    }

    pub(super) fn generation_uses_graph(
        options: &GenerateOptions,
        profile_target: usize,
        graph_supported: bool,
        eos: StopTokenSet,
        first_token: u32,
    ) -> bool {
        options.decode_execution == DecodeExecution::Graph
            && profile_target == 0
            && graph_supported
            && !eos.contains(first_token)
    }

    pub(super) fn restore_mirostat(
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        reuse_class: SessionReuseClass,
    ) -> Option<MirostatState> {
        match (options.mirostat, session.mirostat.take()) {
            (Some(config), Some(state))
                if state.config() == config
                    && matches!(
                        reuse_class,
                        SessionReuseClass::ExactRepeat
                            | SessionReuseClass::AppendOnly
                            | SessionReuseClass::RestoreReplay
                            | SessionReuseClass::DeviceFork
                            | SessionReuseClass::HostWake
                    ) =>
            {
                Some(state)
            }
            (Some(config), _) => Some(MirostatState::new(config)),
            (None, _) => None,
        }
    }

    pub(super) fn restore_generation_controllers(
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
    ) -> (
        Option<crate::adaptive_draft::AdaptiveController>,
        Option<CorrectableController>,
    ) {
        let adaptive = match options.speculation {
            Speculation::Adaptive(_) => {
                Some(session.adaptive_controller.take().unwrap_or_else(|| {
                    crate::adaptive_draft::AdaptiveController::new(
                        crate::adaptive_draft::AdaptiveControllerConfig::default(),
                    )
                }))
            }
            _ => None,
        };
        let correctable = match options.speculation {
            Speculation::Correctable(_) => {
                Some(session.correctable_controller.take().unwrap_or_else(|| {
                    CorrectableController::new(CorrectableControllerConfig::default())
                }))
            }
            _ => None,
        };
        (adaptive, correctable)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_first_generation(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        options: &GenerateOptions,
        rng: SamplerRng,
        host_sampling: bool,
        row: &mut Vec<f32>,
        logits: &mut Vec<LogitSnapshot>,
        context: &[u32],
        mirostat: &mut Option<MirostatState>,
        output_constraint: &mut Option<crate::constraint::JsonObjectConstraint>,
    ) -> Result<u32, RuntimeError> {
        if host_sampling {
            // Allocate sampling scratch before graph capture begins.
            self.enqueue_sample(activations)?;
            self.read_raw_logit_row(activations, row)?;
            let token = self.sample_on_host(
                options,
                rng,
                state.position - 1,
                row,
                logits,
                context,
                mirostat.as_mut(),
                output_constraint.as_mut(),
            )?;
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            Ok(token)
        } else {
            self.sample(
                activations,
                options.logit_capture,
                logits,
                state.position - 1,
            )
        }
    }
}
