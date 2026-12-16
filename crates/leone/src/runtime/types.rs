use super::*;

/// Classifies whether a failed session operation preserved its source state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionFailureEffect {
    Unchanged,
    Quarantine,
}

impl fmt::Display for SessionFailureEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unchanged => formatter.write_str("unchanged"),
            Self::Quarantine => formatter.write_str("quarantine"),
        }
    }
}

/// An error returned by model state, forward execution, or token streaming.
#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Model(#[from] ModelLoadError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Sampler(#[from] crate::SamplerError),
    #[error(transparent)]
    Penalty(#[from] crate::PenaltyError),
    #[error(transparent)]
    Correctable(#[from] crate::CorrectableError),
    #[error(transparent)]
    Constraint(#[from] crate::ConstraintError),
    #[error("output constraints cannot be combined with speculative decoding")]
    ConstraintSpeculation,
    #[error("output context does not match the request constraint or transcript boundary")]
    OutputContextMismatch,
    #[error("the prompt tokenizes to an empty sequence")]
    EmptyPrompt,
    #[error("decode cannot run while prompt prefill is pending")]
    PrefillPending,
    #[error("the requested generation length must be nonzero")]
    ZeroGeneration,
    #[error("request cannot enter batched decode: {0}")]
    BatchUnavailable(&'static str),
    #[error("batched decode has {requested} rows, but the backend accepts at most {maximum}")]
    BatchSizeExceeded { requested: usize, maximum: usize },
    #[error("batched decode session does not match its transcript")]
    BatchSessionMismatch,
    #[error("{architecture} models do not support decode graphs; select eager decode")]
    UnsupportedDecodeGraph { architecture: &'static str },
    #[error("the request needs {requested} context positions but the model supports {capacity}")]
    ContextCapacity { requested: usize, capacity: usize },
    #[error("runtime byte accounting overflowed")]
    SizeOverflow,
    #[error("prefill advance budget {budget} is smaller than the next chunk {chunk}")]
    PrefillBudgetTooSmall { budget: usize, chunk: usize },
    #[error("prefill commit target session is not empty")]
    PrefillSessionBusy,
    #[error("token callback failed: {0}")]
    TokenCallback(String),
    #[error("logit callback failed: {0}")]
    LogitCallback(String),
    #[error("evaluation needs at least two tokens")]
    TooFewEvalTokens,
    #[error("evaluation token {token} at index {index} is outside vocab size {vocab_size}")]
    EvalTokenOutOfRange {
        index: usize,
        token: u32,
        vocab_size: usize,
    },
    #[error("evaluation window must contain at least two tokens")]
    EvalWindowTooSmall,
    #[error("prefill method {requested:?} is unavailable")]
    PrefillMethodUnavailable { requested: PrefillMethod },
    #[error("tail logit evaluation needs at least one tail row")]
    EmptyTailLogitRows,
    #[error(
        "tail logit evaluation requested {requested} rows, but only {available} scored rows exist"
    )]
    TailLogitRowsExceeded { requested: usize, available: usize },
    #[error("Mirostat cannot be combined with speculative decoding")]
    MirostatSpeculation,
    #[error("a generation session must have complete live device state before it can be forked")]
    SessionForkUnavailable,
    #[error("the session has no completed raw logit row")]
    SessionLogitsUnavailable,
    #[error("dense execution received hybrid model layers")]
    DenseLayersUnavailable,
    #[error("dense execution received hybrid sequence state")]
    DenseStateUnavailable,
    #[error("session state does not match the model layer layout")]
    SessionModelMismatch,
    #[error("session belongs to a different loaded model")]
    SessionModelIdentityMismatch,
    #[error("hybrid execution does not support {0}")]
    HybridExecutionUnsupported(&'static str),
    #[error(transparent)]
    HybridState(#[from] HybridStateError),
    #[error("correctable proposal has {proposed} tokens but {distributions} draft distributions")]
    CorrectableDistributionCount {
        proposed: usize,
        distributions: usize,
    },
    /// Rejects one batch row's KV preparation. Every session in the batch stays unchanged.
    #[error(transparent)]
    BatchKvAdmission(Box<RowKvAdmissionError>),
    #[error("session failure effect is {effect}: {source}")]
    SessionFailure {
        effect: SessionFailureEffect,
        #[source]
        source: Box<RuntimeError>,
    },
}

impl RuntimeError {
    /// Wraps an output error returned by a token callback.
    pub fn token_callback(error: impl std::fmt::Display) -> Self {
        Self::TokenCallback(error.to_string())
    }

    /// Wraps an output error returned by a full-vocabulary logit callback.
    pub fn logit_callback(error: impl std::fmt::Display) -> Self {
        Self::LogitCallback(error.to_string())
    }

    /// Returns the session effect attached to this error.
    pub fn session_failure_effect(&self) -> Option<SessionFailureEffect> {
        match self {
            Self::SessionFailure { effect, .. } => Some(*effect),
            Self::BatchKvAdmission(error) => Some(error.session_failure_effect()),
            _ => None,
        }
    }

    /// Returns the zero-based batch row whose KV preparation failed.
    ///
    /// The caller removes that row and retries the remaining rows.
    pub fn batch_kv_admission_row(&self) -> Option<usize> {
        match self {
            Self::BatchKvAdmission(error) => Some(error.row),
            Self::SessionFailure { source, .. } => source.batch_kv_admission_row(),
            _ => None,
        }
    }

    pub(super) fn with_session_failure_effect(self, effect: SessionFailureEffect) -> Self {
        if self.session_failure_effect().is_some() {
            self
        } else {
            Self::SessionFailure {
                effect,
                source: Box::new(self),
            }
        }
    }

    pub(super) fn with_forced_session_failure_effect(self, effect: SessionFailureEffect) -> Self {
        Self::SessionFailure {
            effect,
            source: Box::new(self),
        }
    }
}

impl From<RowKvAdmissionError> for RuntimeError {
    fn from(error: RowKvAdmissionError) -> Self {
        Self::BatchKvAdmission(Box::new(error))
    }
}

/// Selects whether generation copies logits back for diagnosis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitCapture {
    Disabled,
    Top(NonZeroUsize),
}

/// Selects one hybrid row evaluation arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridTailLogitArm {
    /// Runs rows through the decode-equivalent chunk path.
    Sequential,
    /// Runs rows through production prefill kernels.
    Chunked,
}

/// Owns tail logits and timings from one hybrid row evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridTailLogitReport {
    /// Row-major full-vocabulary logits for the requested tail.
    pub logits: Vec<f32>,
    /// First scored input position included in `logits`.
    pub scored_row_start: usize,
    /// Exclusive end of the scored input positions included in `logits`.
    pub scored_row_end: usize,
    /// Wall time for prefix rows.
    pub prefix_duration: Duration,
    /// Wall time for tail rows.
    pub tail_duration: Duration,
    /// Method used by the selected arm.
    pub prefill_method: PrefillMethod,
    /// Number of rows sent in each forward call.
    pub chunk_sizes: Vec<usize>,
}

/// Selects optional steady-state decode profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeProfileMode {
    Disabled,
    Steps(NonZeroUsize),
}

/// Selects eager launches or backend graph replay for decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeExecution {
    Eager,
    Graph,
}

/// How a decode step proposes tokens before the model verifies them.
///
/// `Disabled` is plain decode. Every proposal
/// is checked against the model's own distribution before it is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speculation {
    Disabled,
    Suffix(SuffixDrafter),
    /// Training-free proposals and verifier widths from measured rounds.
    Adaptive(crate::adaptive_draft::AdaptiveDrafter),
    /// Distribution-valued proposals and verifier widths from measured rounds.
    Correctable(CorrectableDrafter),
}

/// The checked options for one generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    /// Maximum prompt positions evaluated in one prefill block.
    pub prefill_chunk_tokens: usize,
    pub logit_capture: LogitCapture,
    pub decode_profile: DecodeProfileMode,
    pub decode_execution: DecodeExecution,
    pub kv_cache_dtype: KvCacheDtype,
    pub sampler: Sampler,
    pub penalties: Penalties,
    pub seed: u64,
    pub speculation: Speculation,
    pub mirostat: Option<MirostatConfig>,
    pub output_constraint: Option<crate::OutputConstraint>,
}

impl GenerateOptions {
    /// Creates greedy generation without copying logits to the host.
    ///
    /// Decode uses graph replay. The KV cache is F16.
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            logit_capture: LogitCapture::Disabled,
            sampler: Sampler::greedy(),
            penalties: Penalties::none(),
            seed: 0,
            speculation: Speculation::Disabled,
            mirostat: None,
            output_constraint: None,
            decode_profile: DecodeProfileMode::Disabled,
            decode_execution: DecodeExecution::Graph,
            kv_cache_dtype: KvCacheDtype::F16,
        }
    }
}

/// What drafting achieved over one generation.
///
/// `accepted / proposed` is the acceptance rate.
/// `(accepted + rounds) / evaluations` is the tokens produced per forward
/// pass. Both are reported rather than summarized. A drafter that wins on
/// one prompt class and loses on another has no single number.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpeculationStats {
    /// Rounds in which the drafter proposed at least one token.
    pub rounds: usize,
    /// Tokens proposed across those rounds.
    pub proposed: usize,
    /// Proposals the model kept.
    pub accepted: usize,
    /// Largest proposal width attempted by the drafter.
    pub draft_width: usize,
    /// Forward passes that used the position-major verifier.
    pub verify_passes: usize,
    /// Plain rounds selected by the adaptive controller.
    pub adaptive_plain_rounds: u64,
    /// Speculative rounds selected by the adaptive controller.
    pub adaptive_speculative_rounds: u64,
    /// Adaptive decisions rejected by the measured speedup gate.
    pub adaptive_below_gate_rounds: u64,
    /// Adaptive decisions rejected by the cumulative regret limit.
    pub adaptive_regret_limited_rounds: u64,
    /// Adaptive proposals produced by suffix matching.
    pub adaptive_suffix_proposals: u64,
    /// Adaptive proposals produced by token recycling.
    pub adaptive_recycling_proposals: u64,
    /// Wall time spent in adaptive mode selection.
    pub adaptive_controller_duration: Duration,
    /// Adaptive rounds indexed by verifier position count.
    pub adaptive_width_rounds: [u64; 9],
    /// Plain rounds selected by the correctable controller.
    pub correctable_plain_rounds: u64,
    /// Speculative rounds selected by the correctable controller.
    pub correctable_speculative_rounds: u64,
    /// Correctable decisions rejected by the measured speedup gate.
    pub correctable_below_gate_rounds: u64,
    /// Correctable decisions rejected by the cumulative regret limit.
    pub correctable_regret_limited_rounds: u64,
    /// Correctable rounds indexed by proposal plan.
    pub correctable_plan_rounds: [u64; 4],
    /// Correctable rounds indexed by verifier position count.
    pub correctable_width_rounds: [u64; 9],
    /// Wall time spent selecting a correctable plan.
    pub correctable_controller_duration: Duration,
    /// Sum of `1 - TV(p, q)` over distribution-valued proposals.
    pub correctable_overlap_sum: f64,
    /// Distribution-valued proposals included in the overlap sum.
    pub correctable_overlap_proposals: usize,
    /// Decode positions evaluated by those verifier passes.
    pub verified_positions: usize,
}

/// What one drafted round produced.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SpeculationOutcome {
    /// Tokens the drafter proposed.
    pub proposed: usize,
    /// Proposals the model kept.
    pub accepted: usize,
    /// Forward passes the round cost.
    pub evaluations: usize,
    /// Positions evaluated by a batched verifier pass, or zero on fallback.
    pub verified_positions: usize,
    /// Wall time spent launching and reading the verifier pass.
    pub verify_duration: Duration,
    /// Sum of `1 - TV(p, q)` over distribution-valued proposals.
    pub overlap_sum: f64,
    /// Distribution-valued proposals included in the overlap sum.
    pub overlap_proposals: usize,
}

/// One token emitted during generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedToken {
    pub id: u32,
    pub bytes: Vec<u8>,
}

/// One retained session submitted for a single batched decode position.
pub struct BatchSession<'a, B: Backend> {
    pub session: &'a mut GenerationSession<B>,
    pub transcript: &'a [u32],
    pub options: &'a GenerateOptions,
}

/// One token and value from a diagnostic logit ranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Logit {
    pub token: u32,
    pub value: f32,
}

/// The top logits that produced one sampled token.
#[derive(Debug, Clone, PartialEq)]
pub struct LogitSnapshot {
    pub input_position: usize,
    pub sampled_token: u32,
    pub top: Vec<Logit>,
}

/// A tokens-per-second rate, or `Unavailable` when no evaluation ran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MeasuredRate {
    TokensPerSecond(f64),
    Unavailable,
}

/// Timing and count data for one generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub emitted_tokens: usize,
    pub decode_evaluations: usize,
    pub prefill_duration: Duration,
    pub ttft_duration: Option<Duration>,
    pub decode_duration: Duration,
    pub verify_duration: Duration,
    pub cancelled: bool,
    /// Method used by the primary prompt prefill segment.
    /// Restore replay tails remain sequential. `SessionReplay` records the replay and computed counts.
    /// `Reused` means retained state covered the prompt and no segment ran.
    pub prefill_method: PrefillMethod,
    pub prefill_workspace: PrefillWorkspace,
    pub speculation: SpeculationStats,
}

impl GenerationStats {
    pub fn prefill_rate(&self) -> MeasuredRate {
        measured_rate(self.prompt_tokens, self.prefill_duration)
    }

    pub fn decode_rate(&self) -> MeasuredRate {
        measured_rate(self.emitted_tokens.saturating_sub(1), self.decode_duration)
    }
}

/// Describes how one generation call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationTermination {
    /// Generation reached its configured limit or an end token.
    Completed,
    /// The caller's stop predicate ended generation and retained the session.
    Stopped,
    /// The caller's cancellation predicate ended generation and invalidated the session.
    Cancelled,
}

/// Tokens, timings, and optional logit snapshots from one generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationResult {
    /// The tokenized prompt used as decode input.
    pub prompt_tokens: Vec<u32>,
    /// Tokens emitted by this call.
    pub tokens: Vec<u32>,
    /// The termination state that determines session retention.
    pub termination: GenerationTermination,
    pub stats: GenerationStats,
    pub logits: Vec<LogitSnapshot>,
    pub decode_profile: Option<DecodeProfile>,
}

/// How one request relates to the KV state retained by its session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionReuseClass {
    Cold,
    ExactRepeat,
    AppendOnly,
    ArbitraryBranch,
    RestoreReplay,
    DeviceFork,
    HostWake,
}

/// Exact token counts for one session reuse decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionReplay {
    pub reuse_class: SessionReuseClass,
    pub cached_tokens: usize,
    pub reused_tokens: usize,
    pub replayed_tokens: usize,
    pub computed_tokens: usize,
}

impl SessionReplay {
    pub(super) fn for_prompt(
        reuse_class: SessionReuseClass,
        cached_tokens: usize,
        reused_tokens: usize,
        replay_prefix: usize,
        prompt_tokens: usize,
    ) -> Self {
        let replayed_tokens = if reuse_class == SessionReuseClass::RestoreReplay {
            replay_prefix
        } else {
            0
        };
        Self {
            reuse_class,
            cached_tokens,
            reused_tokens,
            replayed_tokens,
            computed_tokens: prompt_tokens
                .saturating_sub(reused_tokens)
                .saturating_sub(replayed_tokens),
        }
    }
}

/// Exact state and allocation facts for one live session fork.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionFork {
    pub cached_tokens: usize,
    pub context_tokens: usize,
    pub copied_bytes: u64,
    pub kv_cache_dtype: KvCacheDtype,
}

/// Exact byte and context facts for one hibernated generation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionHibernation {
    pub cached_tokens: usize,
    pub context_tokens: usize,
    pub host_bytes: u64,
    pub kv_cache_dtype: KvCacheDtype,
}

impl Default for SessionReplay {
    fn default() -> Self {
        Self {
            reuse_class: SessionReuseClass::Cold,
            cached_tokens: 0,
            reused_tokens: 0,
            replayed_tokens: 0,
            computed_tokens: 0,
        }
    }
}

/// Selects raw logit digests for tokens emitted by batched decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogitDigests {
    #[default]
    Disabled,
    Enabled,
}

/// One committed KV span of a session, in logical token order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSpan {
    /// Logical position of the span's first token.
    pub logical_start: usize,
    /// Committed tokens in the span.
    pub tokens: usize,
    /// True while another live session or fork holds the same storage.
    pub shared: bool,
}

pub(super) fn measured_rate(tokens: usize, duration: Duration) -> MeasuredRate {
    if tokens == 0 || duration.is_zero() {
        MeasuredRate::Unavailable
    } else {
        MeasuredRate::TokensPerSecond(tokens as f64 / duration.as_secs_f64())
    }
}
