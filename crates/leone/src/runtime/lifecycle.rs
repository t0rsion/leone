use super::*;

/// Host-owned physical state for one suspended generation session.
///
/// Only the source runtime can wake this state.
#[derive(Debug)]
pub struct HibernatedSession {
    allocation_context: crate::AllocationContext,
    model_identity: ModelIdentity,
    state: HibernatedSequenceState,
    activations: HibernatedBuffers,
    evaluated_tokens: Vec<u32>,
    logit_digest_mode: LogitDigests,
    logit_digests: Vec<[u8; 32]>,
    restored_tokens: Vec<u32>,
    retained_logits_position: Option<usize>,
    prefill_boundary: usize,
    prefill_chunks: Vec<usize>,
    mirostat: Option<MirostatState>,
    adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
    correctable_controller: Option<CorrectableController>,
    pub(super) record: SessionHibernation,
}

impl HibernatedSession {
    pub fn evaluated_tokens(&self) -> &[u32] {
        &self.evaluated_tokens
    }

    /// Returns the payload covered by the caller's host reservation.
    ///
    /// The recorded total also includes the hybrid snapshot's own allocation.
    pub fn external_payload_bytes(&self) -> u64 {
        match &self.state {
            HibernatedSequenceState::Dense(_) => self.record.host_bytes,
            HibernatedSequenceState::Hybrid(state) => {
                self.record.host_bytes - state.payload_bytes()
            }
        }
    }

    pub const fn record(&self) -> SessionHibernation {
        self.record
    }
}

/// Exact allocation evidence for one KV cache depth and storage type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCapacityProbe {
    /// Context depth requested by the caller.
    pub requested_context_tokens: usize,
    /// Context bucket allocated by the runtime.
    pub allocated_context_tokens: usize,
    /// Bytes allocated for key and value caches across every layer.
    pub cache_bytes: u64,
    /// KV storage type used by the allocation.
    pub dtype: KvCacheDtype,
}

impl<B: Backend> Runtime<B> {
    /// Allocates and releases a complete KV cache without running the model.
    pub fn probe_kv_capacity(
        &mut self,
        context_tokens: usize,
        dtype: KvCacheDtype,
    ) -> Result<KvCapacityProbe, RuntimeError> {
        let allocated_context_tokens = self.validate_probe_context(context_tokens)?;
        let shape = self.probe_attention_shape(allocated_context_tokens)?;
        let layers = self
            .model
            .weights
            .hybrid_layers()
            .map_or(self.model.config.n_layer, |(config, _)| {
                config.descriptor().attention_layers()
            });
        let cache_bytes = self.probe_cache_bytes(dtype, shape, layers)?;
        let mut state = KvState::new(&mut self.backend, layers, shape, dtype)?;
        state.prepare_append(
            &mut self.backend,
            layers,
            shape.max_context(),
            shape.max_context(),
        )?;
        self.backend.synchronize()?;
        drop(state);
        Ok(KvCapacityProbe {
            requested_context_tokens: context_tokens,
            allocated_context_tokens,
            cache_bytes,
            dtype,
        })
    }

    fn validate_probe_context(&self, context_tokens: usize) -> Result<usize, RuntimeError> {
        if context_tokens == 0 {
            return Err(RuntimeError::EmptyPrompt);
        }
        if context_tokens > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: context_tokens,
                capacity: self.model.config.context_length,
            });
        }
        decode_graph_bucket(context_tokens).map_err(Into::into)
    }

    fn probe_attention_shape(
        &self,
        allocated_context_tokens: usize,
    ) -> Result<AttentionShape, RuntimeError> {
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            allocated_context_tokens,
        )
        .map_err(Into::into)
    }

    fn probe_cache_bytes(
        &self,
        dtype: KvCacheDtype,
        shape: AttentionShape,
        layers: usize,
    ) -> Result<u64, RuntimeError> {
        let one_cache_bytes = u64::try_from(dtype.layout(shape.cache_elements()?)?.bytes())
            .map_err(|_| RuntimeError::SizeOverflow)?;
        one_cache_bytes
            .checked_mul(2)
            .and_then(|bytes| {
                u64::try_from(layers)
                    .ok()
                    .and_then(|layers| bytes.checked_mul(layers))
            })
            .ok_or(RuntimeError::SizeOverflow)
    }

    /// Reads raw retained logits and returns the predicted next-token position.
    ///
    /// `output` must contain exactly [`Self::vocab_size`] elements. The row
    /// precedes penalties and sampling. The returned position equals the
    /// session's evaluated token count. The method waits for pending backend
    /// work and allocates no output storage. Incomplete or invalidated sessions
    /// return [`RuntimeError::SessionLogitsUnavailable`].
    pub fn read_session_logits(
        &mut self,
        session: &GenerationSession<B>,
        output: &mut [f32],
    ) -> Result<usize, RuntimeError> {
        session.check_model(&self.model_identity)?;
        let (position, logits) = retained_session_logits(session)?;
        let layout = BufferLayout::f32(self.model.config.vocab_size)?;
        if output.len() != layout.elements() {
            return Err(BackendError::SizeMismatch {
                name: "session logit output",
                expected: layout.elements(),
                actual: output.len(),
            }
            .into());
        }
        self.synchronize()?;
        self.backend.read_f32(logits, output).map_err(|error| {
            RuntimeError::from(error).with_session_failure_effect(SessionFailureEffect::Quarantine)
        })?;
        Ok(position)
    }

    /// Drops one session and retires graph resources that pin its buffers.
    pub fn discard_session(
        &mut self,
        session: &mut GenerationSession<B>,
    ) -> Result<(), RuntimeError> {
        session.check_model(&self.model_identity)?;
        self.retire_decode_graph()?;
        session.invalidate();
        Ok(())
    }

    /// Copies one complete live session into an independent child.
    pub fn fork_session(
        &mut self,
        source: &GenerationSession<B>,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        let context = self.effective_allocation_context(&source.allocation_context)?;
        let mut scope = self.allocation_scope(&context)?;
        scope.fork_session_scoped(source)
    }

    fn fork_session_scoped(
        &mut self,
        source: &GenerationSession<B>,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        source.check_model(&self.model_identity)?;
        let (source_state, source_activations) = reusable_session_buffers(source)?;
        let state = self.fork_sequence_state(source_state)?;
        let activations = source_activations.fork(&mut self.backend)?;
        self.backend.synchronize()?;
        let copied_bytes = self.fork_copied_bytes(source_activations)?;
        let fork = SessionFork {
            cached_tokens: source.evaluated_tokens.len(),
            context_tokens: source_state.attention().shape.max_context(),
            copied_bytes,
            kv_cache_dtype: source_state.attention().dtype,
        };
        Ok(GenerationSession {
            allocation_context: state.attention().allocation_context(),
            model_identity: Some(self.model_identity.clone()),
            state: Some(state),
            activations: Some(activations),
            evaluated_tokens: copy_session_tokens(&source.evaluated_tokens)?,
            logit_digest_mode: source.logit_digest_mode,
            logit_digests: source.logit_digests.clone(),
            restored_tokens: copy_session_tokens(&source.restored_tokens)?,
            retained_logits_position: source.retained_logits_position,
            prefill_boundary: source.prefill_boundary,
            prefill_chunks: copy_session_tokens(&source.prefill_chunks)?,
            mirostat: source.mirostat,
            adaptive_controller: source.adaptive_controller.clone(),
            correctable_controller: source.correctable_controller.clone(),
            last_replay: SessionReplay {
                reuse_class: SessionReuseClass::DeviceFork,
                cached_tokens: source.evaluated_tokens.len(),
                reused_tokens: source.evaluated_tokens.len(),
                replayed_tokens: 0,
                computed_tokens: 0,
            },
            pending_fork: Some(fork),
            last_fork: Some(fork),
            pending_wake: None,
            last_hibernation: None,
            batch_identity: None,
        })
    }

    fn fork_copied_bytes(&self, activations: &SessionBuffers<B>) -> Result<u64, RuntimeError> {
        let payload = activations.payload_bytes(&self.model.config)?;
        session_position_bytes()?
            .checked_add(self.model.session_state_bytes()?)
            .and_then(|bytes| bytes.checked_add(payload))
            .ok_or(RuntimeError::SizeOverflow)
    }

    /// Forks `n` children of `parent` for one branch group, all or none.
    ///
    /// Each child starts at the parent's position and owns `suffix_capacity`
    /// private decode positions. The parent is unchanged. This body copies
    /// the parent through [`Runtime::fork_session`] once per child.
    pub fn fork_branches(
        &mut self,
        parent: &GenerationSession<B>,
        n: NonZeroUsize,
        suffix_capacity: NonZeroUsize,
    ) -> Result<Vec<GenerationSession<B>>, RuntimeError> {
        let (state, _) = reusable_session_buffers(parent)?;
        let capacity = state.attention().shape.max_context();
        let requested = state
            .position()
            .checked_add(suffix_capacity.get())
            .ok_or(RuntimeError::SizeOverflow)?;
        if requested > capacity {
            return Err(RuntimeError::ContextCapacity {
                requested,
                capacity,
            });
        }
        (0..n.get()).map(|_| self.fork_session(parent)).collect()
    }

    fn fork_sequence_state(
        &mut self,
        source: &SequenceState<B>,
    ) -> Result<SequenceState<B>, RuntimeError> {
        match source {
            SequenceState::Dense(state) => {
                self.prepare_kv_state_reads(state, state.shape)?;
                KvState::fork(&mut self.backend, state)
                    .map(SequenceState::Dense)
                    .map_err(Into::into)
            }
            SequenceState::Hybrid(state) => state
                .fork(&mut self.backend)
                .map(SequenceState::Hybrid)
                .map_err(Into::into),
        }
    }

    /// Copies a live session and retains only its requested prefix.
    pub fn fork_session_prefix(
        &mut self,
        source: &GenerationSession<B>,
        prefix_tokens: usize,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        let context = self.effective_allocation_context(&source.allocation_context)?;
        let mut scope = self.allocation_scope(&context)?;
        scope.fork_session_prefix_scoped(source, prefix_tokens)
    }

    fn fork_session_prefix_scoped(
        &mut self,
        source: &GenerationSession<B>,
        prefix_tokens: usize,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        source.check_model(&self.model_identity)?;
        let position = checked_session_prefix(source, prefix_tokens)?;
        if matches!(source.state, Some(SequenceState::Hybrid(_))) {
            return self.fork_hybrid_prefix(source, prefix_tokens);
        }
        let mut child = self.fork_session(source)?;
        if let Some(state) = child.dense_state_mut() {
            state.truncate(prefix_tokens)?;
            self.backend
                .write_u32(&mut state.device_position, &[position])?;
        }
        child.evaluated_tokens.truncate(prefix_tokens);
        child.restored_tokens.truncate(prefix_tokens);
        child.retained_logits_position = None;
        child.prefill_boundary = child.prefill_boundary.min(prefix_tokens);
        let fork = child
            .last_fork
            .ok_or(RuntimeError::SessionForkUnavailable)?;
        let fork = SessionFork {
            cached_tokens: prefix_tokens,
            ..fork
        };
        child.pending_fork = Some(fork);
        child.last_fork = Some(fork);
        child.last_replay = SessionReplay {
            reuse_class: SessionReuseClass::DeviceFork,
            cached_tokens: prefix_tokens,
            reused_tokens: prefix_tokens,
            replayed_tokens: 0,
            computed_tokens: 0,
        };
        Ok(child)
    }

    /// Forks a resident prefix for a new request with fresh request control state.
    pub fn reuse_prefix_session(
        &mut self,
        source: &GenerationSession<B>,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        let mut session = self.fork_session(source)?;
        session.mirostat = None;
        session.adaptive_controller = None;
        session.correctable_controller = None;
        session.batch_identity = None;
        Ok(session)
    }

    /// Returns payload bytes that require an external hibernation reservation.
    ///
    /// Hybrid state snapshots charge their own ledger. Token histories and
    /// container metadata require separate host reservations.
    pub fn hibernation_bytes(&self, source: &GenerationSession<B>) -> Result<u64, RuntimeError> {
        source.check_model(&self.model_identity)?;
        let (state, buffers) = reusable_session_buffers(source)?;
        let external_state_bytes = match state {
            SequenceState::Dense(state) => state.snapshot_payload_bytes()?,
            SequenceState::Hybrid(_) => 0,
        };
        external_state_bytes
            .checked_add(buffers.payload_bytes(&self.model.config)?)
            .ok_or(RuntimeError::SizeOverflow)
    }

    /// Returns host metadata bytes needed while a live session is captured.
    pub fn hibernation_metadata_bytes(
        &self,
        source: &GenerationSession<B>,
    ) -> Result<u64, RuntimeError> {
        source.check_model(&self.model_identity)?;
        let (state, buffers) = reusable_session_buffers(source)?;
        let (resident, snapshot) = match state {
            SequenceState::Dense(state) => {
                (state.container_bytes()?, state.snapshot_container_bytes()?)
            }
            SequenceState::Hybrid(_) => (0, 0),
        };
        let activation_bytes = buffers.snapshot_metadata_bytes()?;
        let token_bytes = hibernation_token_metadata(source)?;
        let controller_bytes = controller_metadata_bytes()?;
        checked_metadata_sum([
            resident,
            snapshot,
            activation_bytes,
            token_bytes,
            controller_bytes,
        ])
    }

    /// Checks whether a hybrid snapshot and the caller's reservation fit together.
    ///
    /// The caller uses the same host tracker as the runtime. This check reserves no bytes.
    pub fn check_hibernation_staging(
        &self,
        source: &GenerationSession<B>,
        external_bytes: u64,
    ) -> Result<(), RuntimeError> {
        source.check_model(&self.model_identity)?;
        if let (SequenceState::Hybrid(state), _) = reusable_session_buffers(source)? {
            let total = external_bytes
                .checked_add(state.snapshot_staging_bytes()?)
                .ok_or(RuntimeError::SizeOverflow)?;
            for ledger in [self.staging.snapshot(), self.staging.root().snapshot()] {
                ledger
                    .check_additional(total)
                    .map_err(BackendError::from)
                    .map_err(HybridStateError::from)?;
            }
        }
        Ok(())
    }

    /// Returns the attention payload allocated when a saved device state wakes.
    ///
    /// Includes unused KV capacity saved in the snapshot. Recurrent state and positions are excluded.
    pub fn wake_kv_bytes(&self, source: &HibernatedSession) -> Result<u64, RuntimeError> {
        source.model_identity.check(&self.model_identity)?;
        let position_bytes = session_position_bytes()?;
        source
            .state
            .payload_bytes::<B>()?
            .checked_sub(self.model.session_state_bytes()?)
            .and_then(|bytes| bytes.checked_sub(position_bytes))
            .ok_or(RuntimeError::SizeOverflow)
    }

    /// Returns host metadata bytes needed while a hibernated session wakes.
    pub fn wake_metadata_bytes(&self, source: &HibernatedSession) -> Result<u64, RuntimeError> {
        source.model_identity.check(&self.model_identity)?;
        let kv_bytes = source.state.external_restore_metadata_bytes::<B>()?;
        let activation_bytes = source.activations.restore_metadata_bytes::<B>()?;
        let evaluated_bytes = checked_capacity_bytes::<u32>(source.evaluated_tokens.capacity())?;
        let restored_bytes = checked_capacity_bytes::<u32>(source.restored_tokens.capacity())?;
        let controller_bytes = controller_metadata_bytes()?;
        let digest_bytes = checked_capacity_bytes::<[u8; 32]>(source.logit_digests.capacity())?;
        checked_metadata_sum([
            kv_bytes,
            activation_bytes,
            evaluated_bytes,
            restored_bytes,
            digest_bytes,
            controller_bytes,
        ])
    }

    /// Returns a checked host metadata headroom bound for one resident session.
    pub fn resident_metadata_bound(&self, context_tokens: usize) -> Result<u64, RuntimeError> {
        let (kv, activation) = match &self.model.weights.layers {
            LayerSet::Dense(_) => (
                KvState::<B>::metadata_bound_bytes(context_tokens, self.model.config.n_layer)?,
                checked_capacity_bytes::<Activations<B>>(1)?,
            ),
            LayerSet::Hybrid { .. } => (
                0,
                crate::model::hybrid_forward::rows::RowWorkspace::<B>::metadata_bytes(
                    NonZeroUsize::MIN,
                )?,
            ),
        };
        let tokens = resident_token_metadata_bound(context_tokens)?;
        let controllers = resident_controller_metadata_bound()?;
        checked_metadata_sum([kv, tokens, activation, controllers])
    }

    /// Moves one complete live session into host-owned buffers.
    pub fn hibernate_session(
        &mut self,
        source: &mut GenerationSession<B>,
    ) -> Result<HibernatedSession, RuntimeError> {
        source.check_model(&self.model_identity)?;
        let hibernated = self.capture_session(source)?;
        self.discard_session(source)?;
        Ok(hibernated)
    }

    pub(super) fn capture_session(
        &mut self,
        source: &GenerationSession<B>,
    ) -> Result<HibernatedSession, RuntimeError> {
        let context = self.effective_allocation_context(&source.allocation_context)?;
        let mut scope = self.allocation_scope(&context)?;
        source.check_model(&scope.model_identity)?;
        scope.capture_session_scoped(source)
    }

    fn capture_session_scoped(
        &mut self,
        source: &GenerationSession<B>,
    ) -> Result<HibernatedSession, RuntimeError> {
        let (source_state, source_activations) = reusable_session_buffers(source)?;
        let state = HibernatedSequenceState::capture(&mut self.backend, source_state)?;
        let activations = source_activations.snapshot(&mut self.backend)?;
        let host_bytes = state
            .payload_bytes::<B>()?
            .checked_add(activations.payload_bytes::<B>(&self.model.config)?)
            .ok_or(RuntimeError::SizeOverflow)?;
        let record = SessionHibernation {
            cached_tokens: source.evaluated_tokens.len(),
            context_tokens: source_state.attention().shape.max_context(),
            host_bytes,
            kv_cache_dtype: source_state.attention().dtype,
        };
        let hibernated = HibernatedSession {
            allocation_context: self.backend.allocation_context()?.clone(),
            model_identity: self.model_identity.clone(),
            state,
            activations,
            evaluated_tokens: copy_session_tokens(&source.evaluated_tokens)?,
            logit_digest_mode: source.logit_digest_mode,
            logit_digests: source.logit_digests.clone(),
            restored_tokens: copy_session_tokens(&source.restored_tokens)?,
            retained_logits_position: source.retained_logits_position,
            prefill_boundary: source.prefill_boundary,
            prefill_chunks: copy_session_tokens(&source.prefill_chunks)?,
            mirostat: source.mirostat,
            adaptive_controller: source.adaptive_controller.clone(),
            correctable_controller: source.correctable_controller.clone(),
            record,
        };
        Ok(hibernated)
    }

    /// Restores one host-owned session without replaying its token prefix.
    pub fn wake_session(
        &mut self,
        source: &HibernatedSession,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        let context = self.effective_allocation_context(&source.allocation_context)?;
        let mut scope = self.allocation_scope(&context)?;
        scope.wake_session_scoped(source)
    }

    fn wake_session_scoped(
        &mut self,
        source: &HibernatedSession,
    ) -> Result<GenerationSession<B>, RuntimeError> {
        source.model_identity.check(&self.model_identity)?;
        let state = source.state.restore(
            &mut self.backend,
            &self.model.weights,
            &self.staging,
            self.sequence_context_limit,
        )?;
        let activations =
            source
                .activations
                .restore(&mut self.backend, &self.model.weights, &self.staging)?;
        self.backend.synchronize()?;
        Ok(GenerationSession {
            allocation_context: self.backend.allocation_context()?.clone(),
            model_identity: Some(self.model_identity.clone()),
            state: Some(state),
            activations: Some(activations),
            evaluated_tokens: copy_session_tokens(&source.evaluated_tokens)?,
            logit_digest_mode: source.logit_digest_mode,
            logit_digests: source.logit_digests.clone(),
            restored_tokens: copy_session_tokens(&source.restored_tokens)?,
            retained_logits_position: source.retained_logits_position,
            prefill_boundary: source.prefill_boundary,
            prefill_chunks: copy_session_tokens(&source.prefill_chunks)?,
            mirostat: source.mirostat,
            adaptive_controller: source.adaptive_controller.clone(),
            correctable_controller: source.correctable_controller.clone(),
            last_replay: SessionReplay {
                reuse_class: SessionReuseClass::HostWake,
                cached_tokens: source.record.cached_tokens,
                reused_tokens: source.record.cached_tokens,
                replayed_tokens: 0,
                computed_tokens: 0,
            },
            pending_fork: None,
            last_fork: None,
            pending_wake: Some(source.record),
            last_hibernation: Some(source.record),
            batch_identity: None,
        })
    }
}

pub(super) fn copy_session_tokens<T: Copy>(tokens: &[T]) -> Result<Vec<T>, BackendError> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(tokens.len())
        .map_err(|error| BackendError::operation("copy session tokens", error))?;
    copy.extend_from_slice(tokens);
    Ok(copy)
}

pub(super) fn resident_token_metadata_bound(context_tokens: usize) -> Result<u64, RuntimeError> {
    let capacity = context_tokens
        .checked_add(1)
        .ok_or(RuntimeError::SizeOverflow)?;
    let capacity = metadata_vec_capacity(capacity)?;
    checked_capacity_bytes::<u32>(capacity)?
        .checked_mul(2)
        .ok_or(RuntimeError::SizeOverflow)
}

pub(super) fn resident_controller_metadata_bound() -> Result<u64, RuntimeError> {
    controller_metadata_bytes()?
        .checked_mul(2)
        .ok_or(RuntimeError::SizeOverflow)
}

fn controller_metadata_bytes() -> Result<u64, RuntimeError> {
    checked_capacity_bytes::<MirostatState>(1)?
        .checked_add(checked_capacity_bytes::<
            crate::adaptive_draft::AdaptiveController,
        >(1)?)
        .ok_or(RuntimeError::SizeOverflow)?
        .checked_add(checked_capacity_bytes::<CorrectableController>(1)?)
        .ok_or(RuntimeError::SizeOverflow)
}

pub(super) fn metadata_vec_capacity(len: usize) -> Result<usize, RuntimeError> {
    len.checked_mul(2)
        .and_then(|capacity| capacity.checked_add(4))
        .ok_or(RuntimeError::SizeOverflow)
}

fn hibernation_token_metadata<B: Backend>(
    source: &GenerationSession<B>,
) -> Result<u64, RuntimeError> {
    let evaluated = checked_capacity_bytes::<u32>(source.evaluated_tokens.capacity())?;
    let restored = checked_capacity_bytes::<u32>(source.restored_tokens.capacity())?;
    let digests = checked_capacity_bytes::<[u8; 32]>(source.logit_digests.capacity())?;
    evaluated
        .checked_add(digests)
        .and_then(|bytes| bytes.checked_add(restored))
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or(RuntimeError::SizeOverflow)
}

pub(super) fn checked_metadata_sum<const N: usize>(values: [u64; N]) -> Result<u64, RuntimeError> {
    values.into_iter().try_fold(0_u64, |total, value| {
        total.checked_add(value).ok_or(RuntimeError::SizeOverflow)
    })
}

fn checked_session_prefix<B: Backend>(
    source: &GenerationSession<B>,
    requested: usize,
) -> Result<u32, RuntimeError> {
    if requested == 0 {
        return Err(RuntimeError::EmptyPrompt);
    }
    if requested > source.evaluated_tokens.len() {
        return Err(RuntimeError::ContextCapacity {
            requested,
            capacity: source.evaluated_tokens.len(),
        });
    }
    u32::try_from(requested).map_err(|_| RuntimeError::ContextCapacity {
        requested,
        capacity: u32::MAX as usize,
    })
}

pub(super) fn reusable_session_buffers<B: Backend>(
    source: &GenerationSession<B>,
) -> Result<(&SequenceState<B>, &SessionBuffers<B>), RuntimeError> {
    source
        .live_buffers()
        .ok_or(RuntimeError::SessionForkUnavailable)
}

pub(super) fn retained_session_logits<B: Backend>(
    session: &GenerationSession<B>,
) -> Result<(usize, &B::Buffer), RuntimeError> {
    let (state, activations) =
        reusable_session_buffers(session).map_err(|_| RuntimeError::SessionLogitsUnavailable)?;
    let position = session
        .retained_logits_position
        .ok_or(RuntimeError::SessionLogitsUnavailable)?;
    if position != state.position() || position != session.evaluated_tokens.len() {
        return Err(RuntimeError::SessionLogitsUnavailable);
    }
    Ok((position, activations.logits()))
}
