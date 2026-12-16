use super::*;

pub(super) struct GenerationReuse {
    pub(super) reuse_class: SessionReuseClass,
    compatible: bool,
    pub(super) reused_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) restored_common: usize,
    pub(super) common_tokens: usize,
    pub(super) replay_prefill_boundary: usize,
}

impl<B: Backend> Runtime<B> {
    pub(super) fn prepare_generation_session(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<PreparedGeneration<B>, RuntimeError> {
        self.prepare_dense_generation(session, prompt_tokens, options)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged))
    }

    fn prepare_dense_generation(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
    ) -> Result<PreparedGeneration<B>, RuntimeError> {
        let attention_shape = self.validate_generation_request(prompt_tokens, options)?;
        let reuse = self.generation_reuse(session, prompt_tokens, options, attention_shape);
        self.retire_graph_for_generation(&reuse)?;
        self.ensure_speculative_logits(options)?;
        let prepared = self.prepare_prefill_for_generation(prompt_tokens, options, &reuse, None)?;
        let verify_activations = self.configure_verify_activations(options)?;
        let prefill = self.take_prepared_generation_state(
            session,
            prompt_tokens.len(),
            options,
            attention_shape,
            reuse,
            prepared,
        )?;
        Ok(PreparedGeneration {
            prefill,
            verify_activations,
        })
    }

    pub(super) fn prepare_bounded_prefill_state(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
        requested_method: Option<PrefillMethod>,
    ) -> Result<GenerationPreparation<B>, RuntimeError> {
        let attention_shape = self.validate_generation_request(prompt_tokens, options)?;
        let reuse = self.generation_reuse(session, prompt_tokens, options, attention_shape);
        self.retire_graph_for_generation(&reuse)?;
        Self::speculative_logit_rows(options)?;
        self.verifier_positions(options)?;
        let prepared =
            self.prepare_prefill_for_generation(prompt_tokens, options, &reuse, requested_method)?;
        self.take_prepared_generation_state(
            session,
            prompt_tokens.len(),
            options,
            attention_shape,
            reuse,
            prepared,
        )
    }

    fn take_prepared_generation_state(
        &mut self,
        session: &mut GenerationSession<B>,
        prompt_tokens: usize,
        options: &GenerateOptions,
        attention_shape: AttentionShape,
        reuse: GenerationReuse,
        prepared: PreparedPrefill<B>,
    ) -> Result<GenerationPreparation<B>, RuntimeError> {
        let first_append = Self::first_generation_append(
            &prepared,
            prompt_tokens.saturating_sub(reuse.reused_tokens),
        );
        let (state, activations) =
            self.take_generation_state(session, options, attention_shape, &reuse, first_append)?;
        Ok(GenerationPreparation {
            attention_shape: state.shape,
            state,
            activations,
            prepared,
            reuse_class: reuse.reuse_class,
            reused_tokens: reuse.reused_tokens,
            cached_tokens: reuse.cached_tokens,
            restored_common: reuse.restored_common,
            common_tokens: reuse.common_tokens,
            replay_prefill_boundary: reuse.replay_prefill_boundary,
        })
    }

    fn prepare_prefill_for_generation(
        &mut self,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
        reuse: &GenerationReuse,
        requested_method: Option<PrefillMethod>,
    ) -> Result<PreparedPrefill<B>, RuntimeError> {
        let prefill_tokens = prompt_tokens.len().saturating_sub(reuse.reused_tokens);
        if prefill_tokens == 0 {
            return Ok(PreparedPrefill::Reused);
        }
        if requested_method == Some(PrefillMethod::SequentialDecode) {
            return Ok(PreparedPrefill::Sequential);
        }
        if let Some(boundary) = dense_replay_split(
            reuse.reuse_class,
            reuse.reused_tokens,
            reuse.replay_prefill_boundary,
            prompt_tokens.len(),
        ) {
            self.prepare_replay_prefill(boundary, options)
        } else {
            self.prepare_generation_prefill(
                prefill_tokens,
                prompt_tokens.len(),
                options,
                reuse.reused_tokens,
            )
        }
    }

    fn retire_graph_for_generation(&mut self, reuse: &GenerationReuse) -> Result<(), RuntimeError> {
        if reuse.compatible {
            Ok(())
        } else {
            self.retire_decode_graph()
        }
    }

    fn first_generation_append(
        prepared: &PreparedPrefill<B>,
        remaining_tokens: usize,
    ) -> Option<(usize, usize)> {
        if remaining_tokens == 0 {
            return None;
        }
        match prepared {
            PreparedPrefill::Reused => None,
            PreparedPrefill::Sequential => Some((1, 32)),
            PreparedPrefill::Chunked { chunk_tokens, .. } => {
                let tokens = (*chunk_tokens).min(remaining_tokens);
                NonZeroUsize::new(tokens).map(|tokens| (tokens.get(), tokens.get()))
            }
        }
    }

    pub(super) fn generation_reuse(
        &self,
        session: &GenerationSession<B>,
        prompt_tokens: &[u32],
        options: &GenerateOptions,
        attention_shape: AttentionShape,
    ) -> GenerationReuse {
        let cached_tokens = session.evaluated_tokens.len();
        let common_tokens = common_prefix(prompt_tokens, &session.evaluated_tokens);
        let restored_common = common_prefix(prompt_tokens, &session.restored_tokens);
        let replay_prefill_boundary = session.replay_boundary(prompt_tokens.len());
        let compatible = session
            .dense_state()
            .map(|state| {
                Self::retained_state_compatible(
                    state,
                    attention_shape,
                    options.kv_cache_dtype,
                    cached_tokens,
                    common_tokens,
                )
            })
            .unwrap_or(false)
            && session.activations.is_some();
        let reuse_class = Self::base_reuse_class(
            compatible,
            common_tokens,
            cached_tokens,
            restored_common,
            prompt_tokens.len(),
        );
        let reuse_class =
            Self::override_reuse_class(compatible, common_tokens, session, reuse_class);
        let mut reused_tokens = if compatible { common_tokens } else { 0 };
        // A prefix fork truncates KV state but cannot retain the logits for its new tail.
        if compatible
            && reused_tokens == prompt_tokens.len()
            && (reused_tokens < cached_tokens || session.retained_logits_position.is_none())
        {
            reused_tokens = reused_tokens.saturating_sub(1);
        }
        GenerationReuse {
            reuse_class,
            compatible,
            reused_tokens,
            cached_tokens,
            restored_common,
            common_tokens,
            replay_prefill_boundary,
        }
    }

    fn retained_state_compatible(
        state: &KvState<B>,
        attention_shape: AttentionShape,
        dtype: KvCacheDtype,
        cached_tokens: usize,
        common_tokens: usize,
    ) -> bool {
        if state.dtype != dtype {
            return false;
        }
        state.shape == attention_shape
            || (cached_tokens > 0
                && common_tokens == cached_tokens
                && state.can_retain_at(attention_shape))
    }

    pub(super) fn base_reuse_class(
        compatible: bool,
        common_tokens: usize,
        cached_tokens: usize,
        restored_common: usize,
        prompt_tokens: usize,
    ) -> SessionReuseClass {
        if compatible {
            Self::compatible_reuse_class(common_tokens, cached_tokens, prompt_tokens)
        } else {
            Self::restored_or_cold_reuse_class(common_tokens, cached_tokens, restored_common)
        }
    }

    fn compatible_reuse_class(
        common_tokens: usize,
        cached_tokens: usize,
        prompt_tokens: usize,
    ) -> SessionReuseClass {
        if common_tokens == prompt_tokens && common_tokens == cached_tokens {
            SessionReuseClass::ExactRepeat
        } else if common_tokens == cached_tokens && common_tokens > 0 {
            SessionReuseClass::AppendOnly
        } else {
            SessionReuseClass::ArbitraryBranch
        }
    }

    fn restored_or_cold_reuse_class(
        common_tokens: usize,
        cached_tokens: usize,
        restored_common: usize,
    ) -> SessionReuseClass {
        if (common_tokens == cached_tokens && common_tokens > 0) || restored_common > 0 {
            // Replay host tokens when a changed bucket invalidates device buffers.
            SessionReuseClass::RestoreReplay
        } else {
            SessionReuseClass::Cold
        }
    }

    pub(super) fn override_reuse_class(
        compatible: bool,
        common_tokens: usize,
        session: &GenerationSession<B>,
        reuse_class: SessionReuseClass,
    ) -> SessionReuseClass {
        if compatible && common_tokens > 0 && session.pending_wake.is_some() {
            SessionReuseClass::HostWake
        } else if compatible && common_tokens > 0 && session.pending_fork.is_some() {
            SessionReuseClass::DeviceFork
        } else {
            reuse_class
        }
    }

    fn take_generation_state(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        attention_shape: AttentionShape,
        reuse: &GenerationReuse,
        first_append: Option<(usize, usize)>,
    ) -> Result<(KvState<B>, Activations<B>), RuntimeError> {
        if reuse.compatible {
            self.take_compatible_generation_state(session, attention_shape, reuse, first_append)
        } else {
            self.take_cold_generation_state(session, options, attention_shape, first_append)
        }
    }

    fn take_compatible_generation_state(
        &mut self,
        session: &mut GenerationSession<B>,
        attention_shape: AttentionShape,
        reuse: &GenerationReuse,
        first_append: Option<(usize, usize)>,
    ) -> Result<(KvState<B>, Activations<B>), RuntimeError> {
        if session.activations.is_none() {
            return Err(RuntimeError::SizeOverflow);
        }
        let shape_growth = session
            .dense_state()
            .is_some_and(|state| Self::needs_shape_growth(state, attention_shape));
        if shape_growth {
            self.retire_decode_graph()?;
        }
        let state = session
            .dense_state_mut()
            .ok_or(RuntimeError::DenseStateUnavailable)?;
        self.prepare_compatible_state(
            state,
            attention_shape,
            reuse.reused_tokens,
            first_append,
            shape_growth,
        )?;
        let Some(SequenceState::Dense(state)) = session.state.take() else {
            return Err(RuntimeError::DenseStateUnavailable);
        };
        let Some(SessionBuffers::Dense(activations)) = session.activations.take() else {
            return Err(RuntimeError::DenseStateUnavailable);
        };
        session.retained_logits_position = None;
        Ok((state, activations))
    }

    fn needs_shape_growth(state: &KvState<B>, attention_shape: AttentionShape) -> bool {
        state.shape.max_context() < attention_shape.max_context()
            && state.can_grow_to(attention_shape)
    }

    fn prepare_compatible_state(
        &mut self,
        state: &mut KvState<B>,
        attention_shape: AttentionShape,
        reused_tokens: usize,
        first_append: Option<(usize, usize)>,
        shape_growth: bool,
    ) -> Result<(), RuntimeError> {
        if shape_growth {
            return state
                .prepare_shape_transition(
                    &mut self.backend,
                    self.model.config.n_layer,
                    attention_shape,
                    reused_tokens,
                    first_append,
                )
                .map_err(Into::into);
        }
        self.prepare_compatible_append(state, reused_tokens, first_append)
    }

    fn prepare_compatible_append(
        &mut self,
        state: &mut KvState<B>,
        reused_tokens: usize,
        first_append: Option<(usize, usize)>,
    ) -> Result<(), RuntimeError> {
        match first_append {
            Some((tokens, growth_tokens)) => state
                .prepare_append_at(
                    &mut self.backend,
                    self.model.config.n_layer,
                    reused_tokens,
                    tokens,
                    growth_tokens,
                )
                .map(|_| ())
                .map_err(Into::into),
            None => state.truncate(reused_tokens).map_err(Into::into),
        }
    }

    fn take_cold_generation_state(
        &mut self,
        session: &mut GenerationSession<B>,
        options: &GenerateOptions,
        attention_shape: AttentionShape,
        first_append: Option<(usize, usize)>,
    ) -> Result<(KvState<B>, Activations<B>), RuntimeError> {
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            options.kv_cache_dtype,
        )?;
        let activations = Activations::new(&mut self.backend, &self.model.config)?;
        if let Some((tokens, growth_tokens)) = first_append {
            state.prepare_append(
                &mut self.backend,
                self.model.config.n_layer,
                tokens,
                growth_tokens,
            )?;
        }
        session.state = None;
        session.activations = None;
        session.retained_logits_position = None;
        Ok((state, activations))
    }

    fn configure_verify_activations(
        &mut self,
        options: &GenerateOptions,
    ) -> Result<Vec<Option<VerifyActivations<B>>>, RuntimeError> {
        let mut verify_activations: Vec<Option<VerifyActivations<B>>> =
            (0..9).map(|_| None).collect();
        if let Some(positions) = self.verifier_positions(options)? {
            verify_activations[positions] = Some(VerifyActivations::new(
                &mut self.backend,
                &self.model.config,
                positions,
            )?);
        }
        Ok(verify_activations)
    }

    fn verifier_positions(&self, options: &GenerateOptions) -> Result<Option<usize>, RuntimeError> {
        if !self.backend.verify_supported() || options.kv_cache_dtype == KvCacheDtype::Q8 {
            return Ok(None);
        }
        let positions = match options.speculation {
            Speculation::Suffix(drafter) => drafter
                .proposal()
                .get()
                .checked_add(1)
                .ok_or(RuntimeError::SizeOverflow)?,
            Speculation::Adaptive(drafter) => drafter.maximum_verifier_positions(),
            Speculation::Correctable(drafter) => drafter.maximum_verifier_positions(),
            Speculation::Disabled => return Ok(None),
        };
        Ok((positions <= 8).then_some(positions))
    }
}
