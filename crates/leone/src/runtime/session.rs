use super::*;

/// Host state needed to reconstruct a generation session by exact replay.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationCheckpoint {
    evaluated_tokens: Vec<u32>,
    logit_digest_mode: LogitDigests,
    logit_digests: Vec<[u8; 32]>,
    pub(super) prefill_boundary: usize,
    prefill_chunks: Vec<usize>,
    mirostat: Option<MirostatState>,
}

impl GenerationCheckpoint {
    pub(crate) fn from_parts(
        evaluated_tokens: Vec<u32>,
        prefill_boundary: usize,
        prefill_chunks: Vec<usize>,
        mirostat: Option<MirostatState>,
    ) -> Self {
        Self {
            evaluated_tokens,
            logit_digest_mode: LogitDigests::Disabled,
            logit_digests: Vec::new(),
            prefill_boundary,
            prefill_chunks,
            mirostat,
        }
    }

    pub fn evaluated_tokens(&self) -> &[u32] {
        &self.evaluated_tokens
    }

    pub const fn mirostat(&self) -> Option<MirostatState> {
        self.mirostat
    }

    /// Returns the number of leading tokens evaluated by prompt prefill.
    pub const fn prefill_boundary(&self) -> usize {
        self.prefill_boundary
    }

    /// Returns the chunk sizes, from position 0, that hybrid prompt prefill ran.
    ///
    /// Restore replays these chunks because chunked prefill arithmetic depends on them. The
    /// replay is bitwise equal to the source when the replay request's `prefill_chunk_tokens`
    /// and every prefill budget are at least the largest recorded chunk. A budget step stops
    /// before a recorded chunk it cannot finish. Dense sessions record none: a dense restore
    /// replays in chunks of the replay request's `prefill_chunk_tokens`.
    pub fn prefill_chunks(&self) -> &[usize] {
        &self.prefill_chunks
    }

    pub(crate) fn into_parts(self) -> (Vec<u32>, usize, Vec<usize>, Option<MirostatState>) {
        (
            self.evaluated_tokens,
            self.prefill_boundary,
            self.prefill_chunks,
            self.mirostat,
        )
    }
}

/// Model sequence state and sampler feedback retained between generation requests.
///
/// A populated session belongs to the runtime that created its device state.
/// Cancellation invalidates the session. Errors report whether resident state
/// remains reusable. Partial model state is never exposed.
#[derive(Debug)]
pub struct GenerationSession<B: Backend> {
    pub(super) allocation_context: crate::AllocationContext,
    pub(super) model_identity: Option<ModelIdentity>,
    pub(super) state: Option<SequenceState<B>>,
    pub(super) activations: Option<SessionBuffers<B>>,
    pub(super) evaluated_tokens: Vec<u32>,
    pub(super) logit_digest_mode: LogitDigests,
    pub(super) logit_digests: Vec<[u8; 32]>,
    pub(super) restored_tokens: Vec<u32>,
    pub(super) retained_logits_position: Option<usize>,
    pub(super) prefill_boundary: usize,
    pub(super) prefill_chunks: Vec<usize>,
    pub(super) mirostat: Option<MirostatState>,
    pub(super) adaptive_controller: Option<crate::adaptive_draft::AdaptiveController>,
    pub(super) correctable_controller: Option<CorrectableController>,
    pub(super) last_replay: SessionReplay,
    pub(super) pending_fork: Option<SessionFork>,
    pub(super) last_fork: Option<SessionFork>,
    pub(super) pending_wake: Option<SessionHibernation>,
    pub(super) last_hibernation: Option<SessionHibernation>,
    pub(super) batch_identity: Option<u64>,
}

impl<B: Backend> GenerationSession<B> {
    /// Assigns future session allocations to an admitted request.
    ///
    /// Existing allocations keep their original reservation until their last owner drops.
    pub fn bind_memory_reservation(
        &mut self,
        reservation: crate::scheduler::SessionMemoryReservation,
    ) {
        self.bind_allocation_context(reservation.allocation_context());
    }

    pub(super) fn bind_allocation_context(&mut self, context: crate::AllocationContext) {
        if let Some(state) = self.state.as_mut() {
            state.bind_allocation_context(context.clone());
        }
        self.allocation_context = context;
    }

    /// Enables or disables batch logit digests without clearing recorded history.
    pub fn set_logit_digests(&mut self, mode: LogitDigests) {
        self.logit_digest_mode = mode;
    }

    /// Borrows raw logit digests in emission order, including stop tokens.
    ///
    /// A successful batch step appends its digest before returning.
    /// Single-stream generation records none.
    pub fn logit_digests(&self) -> &[[u8; 32]] {
        &self.logit_digests
    }

    pub(super) fn check_model(&self, expected: &ModelIdentity) -> Result<(), RuntimeError> {
        self.model_identity
            .as_ref()
            .map_or(Ok(()), |identity| identity.check(expected))
    }

    pub(super) fn dense_state(&self) -> Option<&KvState<B>> {
        self.state.as_ref().and_then(SequenceState::dense)
    }

    pub(super) fn dense_state_mut(&mut self) -> Option<&mut KvState<B>> {
        self.state.as_mut().and_then(SequenceState::dense_mut)
    }

    pub fn new() -> Self {
        Self {
            allocation_context: crate::AllocationContext::default(),
            model_identity: None,
            state: None,
            activations: None,
            evaluated_tokens: Vec::new(),
            logit_digest_mode: LogitDigests::Disabled,
            logit_digests: Vec::new(),
            restored_tokens: Vec::new(),
            retained_logits_position: None,
            prefill_boundary: 0,
            prefill_chunks: Vec::new(),
            mirostat: None,
            adaptive_controller: None,
            correctable_controller: None,
            last_replay: SessionReplay::default(),
            pending_fork: None,
            last_fork: None,
            pending_wake: None,
            last_hibernation: None,
            batch_identity: None,
        }
    }

    pub fn evaluated_tokens(&self) -> &[u32] {
        &self.evaluated_tokens
    }

    /// Returns the committed KV spans in logical order; an empty session has none.
    ///
    /// Adjacent segments with the same sharing state form one span, so consecutive spans
    /// always differ in `shared`. Sharing is a snapshot: a span stops being shared when
    /// every other holder drops it.
    pub fn kv_spans(&self) -> Vec<KvSpan> {
        let mut spans: Vec<KvSpan> = Vec::new();
        let Some(state) = self.state.as_ref() else {
            return spans;
        };
        for (logical_start, tokens, shared) in state.attention().committed_spans() {
            match spans.last_mut() {
                Some(last) if last.shared == shared => last.tokens += tokens,
                _ => spans.push(KvSpan {
                    logical_start,
                    tokens,
                    shared,
                }),
            }
        }
        spans
    }

    /// Returns the leading tokens that the session reads through shared KV spans.
    pub fn shared_kv_tokens(&self) -> usize {
        self.kv_spans()
            .iter()
            .take_while(|span| span.shared)
            .map(|span| span.tokens)
            .sum()
    }

    pub const fn last_replay(&self) -> SessionReplay {
        self.last_replay
    }

    /// Returns the most recent device-state fork record.
    pub const fn last_fork(&self) -> Option<SessionFork> {
        self.last_fork
    }

    /// Returns the most recent hibernation record.
    pub const fn last_hibernation(&self) -> Option<SessionHibernation> {
        self.last_hibernation
    }

    /// Returns true when device state covers every evaluated token.
    ///
    /// Only such a session can fork or hibernate. A session restored from a checkpoint has
    /// replay tokens and no device state until its next request.
    pub fn has_live_state(&self) -> bool {
        self.live_buffers().is_some()
    }

    pub(super) fn live_buffers(&self) -> Option<(&SequenceState<B>, &SessionBuffers<B>)> {
        let state = self.state.as_ref()?;
        let buffers = self.activations.as_ref()?;
        let matched = matches!(
            (state, buffers),
            (SequenceState::Dense(_), SessionBuffers::Dense(_))
                | (SequenceState::Hybrid(_), SessionBuffers::Hybrid(_))
        );
        (matched
            && !self.evaluated_tokens.is_empty()
            && state.position() == self.evaluated_tokens.len())
        .then_some((state, buffers))
    }

    /// Returns true when no device or replay state remains.
    pub fn is_empty(&self) -> bool {
        self.state.is_none()
            && self.activations.is_none()
            && self.evaluated_tokens.is_empty()
            && self.restored_tokens.is_empty()
            && self.prefill_boundary == 0
            && self.prefill_chunks.is_empty()
            && self.mirostat.is_none()
            && self.adaptive_controller.is_none()
            && self.correctable_controller.is_none()
    }

    /// Copies the host checkpoint needed to replay this session.
    pub fn checkpoint(&self) -> GenerationCheckpoint {
        let evaluated_tokens = if self.evaluated_tokens.is_empty() {
            self.restored_tokens.clone()
        } else {
            self.evaluated_tokens.clone()
        };
        GenerationCheckpoint {
            evaluated_tokens,
            logit_digest_mode: self.logit_digest_mode,
            logit_digests: self.logit_digests.clone(),
            prefill_boundary: self.prefill_boundary,
            prefill_chunks: self.prefill_chunks.clone(),
            mirostat: self.mirostat,
        }
    }

    /// Clears session-owned device allocations and replay state.
    ///
    /// A runtime caller uses [`Runtime::discard_session`] so graph-owned
    /// backend resources are retired with the session.
    pub fn invalidate(&mut self) {
        self.model_identity = None;
        self.state = None;
        self.activations = None;
        self.evaluated_tokens.clear();
        self.logit_digests.clear();
        self.restored_tokens.clear();
        self.retained_logits_position = None;
        self.prefill_boundary = 0;
        self.prefill_chunks.clear();
        self.mirostat = None;
        self.adaptive_controller = None;
        self.correctable_controller = None;
        self.pending_fork = None;
        self.last_fork = None;
        self.pending_wake = None;
        self.last_hibernation = None;
        self.batch_identity = None;
    }

    pub(super) fn replay_boundary(&self, prompt_len: usize) -> usize {
        let boundary = if self.prefill_boundary == 0 {
            self.restored_tokens.len()
        } else {
            self.prefill_boundary
        };
        boundary.min(prompt_len)
    }

    /// Restores raw tokens for replay with the backend's preferred prefill method.
    ///
    /// Checkpoints do not contain backend buffers. The next request rebuilds
    /// model state from these tokens and reports that work as replay. The zero
    /// boundary leaves the prefill method unspecified.
    pub fn restore_tokens(&mut self, tokens: Vec<u32>, mirostat: Option<MirostatState>) {
        self.invalidate();
        self.restored_tokens = tokens;
        self.mirostat = mirostat;
    }

    /// Restores one host checkpoint for exact replay on the next request.
    pub fn restore(&mut self, checkpoint: GenerationCheckpoint) {
        self.invalidate();
        self.restored_tokens = checkpoint.evaluated_tokens;
        self.logit_digest_mode = checkpoint.logit_digest_mode;
        self.logit_digests = checkpoint.logit_digests;
        self.prefill_boundary = checkpoint.prefill_boundary;
        self.prefill_chunks = checkpoint.prefill_chunks;
        self.mirostat = checkpoint.mirostat;
    }
}

impl<B: Backend> Default for GenerationSession<B> {
    fn default() -> Self {
        Self::new()
    }
}
