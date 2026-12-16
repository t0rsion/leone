#![deny(unsafe_code)]

//! Runs batch-1 text inference without exposing backend-specific types.
//!
//! The backend contract owns buffers and kernel launches. The runtime owns
//! model order, state lifetime, tokenization, sampling, and receipts.

pub mod adaptive_draft;
pub mod backend;
mod constraint;
pub mod correctable;
pub mod cpu;
pub mod digest;
pub mod drafter;
mod hybrid_sequence;
mod kv;
pub mod model;
mod model_memory;
pub mod multimodal;
mod penalty;
pub mod pretrained_draft;
pub mod progressive;
pub mod recurrent_state;
mod runtime;
pub mod runtime_service;
mod sampler;
pub mod scheduler;
pub mod service;
pub mod service_metrics;
pub mod session_archive;
#[doc(hidden)]
pub mod test_support;
pub mod tokenizer;

pub use adaptive_draft::{
    AdaptiveController, AdaptiveControllerConfig, AdaptiveControllerStats, AdaptiveDrafter,
    AdaptiveDrafterConfig, AdaptiveError, AdaptiveProposal, ProposalSource,
};
pub use backend::{
    decode_graph_bucket, AllocationContext, AllocationScope, AttentionDecodeRow, AttentionShape,
    Backend, BackendError, BackendMemoryObservation, BufferLayout, BufferSnapshot, BufferStorage,
    CausalConvShape, DecodeOp, DecodeProfile, Determinism, GatedDeltaShape, GatedDeltaStep,
    GemvProfile, HostStaging, KvReadSpan, KvReadView, KvWriteSpan, MemoryAccounting,
    MemoryAllocation, MemoryBudget, MemoryCapacity, MemoryClass, MemoryClassStats, MemoryError,
    MemoryReservation, MemoryTopology, MemoryTracker, MemoryTrackerRoot, ModelImportMetrics,
    Position, PrefillMethod, PrefillNumerics, PrefillPlan, PrefillWorkspace, QuantFormat,
    QuantMatrix, RecurrentShape, RopePairing, RopeShape, SampleRow, SampleStatus, UntrackedMemory,
    VectorShape,
};
pub use constraint::{ConstraintError, OutputConstraint};
pub use correctable::{
    CorrectableController, CorrectableControllerConfig, CorrectableControllerStats,
    CorrectableDecision, CorrectableDrafter, CorrectableError, CorrectableObservation,
    CorrectablePlan, CorrectableProposal, CorrectableReason, CorrectableStep,
    CORRECTABLE_PLAN_COUNT,
};
pub use cpu::{CpuBackend, CpuBuffer};
pub use drafter::{Draft, DrafterError, SuffixDrafter};
pub use hybrid_sequence::{HybridStateError, RowKvAdmissionError};
pub use model::{
    LoadedModel, ModelArchitecture, ModelConfig, ModelLoadError, StopTokenSet, TensorClass,
};
pub use model_memory::{
    inspect_dense_model_memory, inspect_hybrid_model_memory, BackendProbeRequired,
    DenseModelMemory, DenseTargetMemoryPlan, HybridBlockPayload, HybridModelMemory,
    HybridTargetMemoryPlan,
};
pub use multimodal::{ImageDetail, ImageInput, ImageInputError, ImageSource};
pub use penalty::{Dry, Penalties, PenaltyError, PenaltyWindow};
pub use progressive::{
    exhaustive_progressive_oracle, ProgressiveCodes, ProgressiveError, ProgressiveOracleStats,
    ProgressiveWidth,
};
pub use recurrent_state::{
    RecurrentCheckpoint, RecurrentRead, RecurrentRound, RecurrentSequence, RecurrentSlab,
    RecurrentSnapshot, RecurrentStateError, RecurrentWrite,
};
pub use runtime::{
    session_position_bytes, token_stream_sha256, BatchSession, CancelledPrefill,
    DecodeBenchmarkRun, DecodeExecution, DecodeProfileMode, GenerateOptions, GeneratedToken,
    GenerationCheckpoint, GenerationOutputContext, GenerationResult, GenerationSession,
    GenerationStats, GenerationTermination, HibernatedSession, HybridTailLogitArm,
    HybridTailLogitReport, KvCacheDtype, KvCapacityProbe, KvSpan, Logit, LogitCapture,
    LogitDigests, LogitSnapshot, MeasuredRate, PendingPrefill, PrefillBenchmarkRun,
    PrefillBitwiseComparison, PrefillCharacterization, PrefillKvLayerError, PrefillProgress,
    ReadyPrefill, RequestWorkspaceBound, Runtime, RuntimeAllocationContexts, RuntimeError,
    SessionFailureEffect, SessionHibernation, SessionReplay, SessionReuseClass, Speculation,
    SpeculationOutcome, SpeculationStats, VerifyCharacterization, WarmPrefillCharacterization,
    DEFAULT_PREFILL_CHUNK_TOKENS,
};
pub use sampler::{
    argmax, correction_residual, device_eligible, distribution, same_seed_disagreement, select,
    select_draft, total_variation, verify, Distribution, Draw, MirostatConfig, MirostatState,
    Sampler, SamplerError, SamplerRng, SamplerRow, SamplerWorkers, Temperature, Truncation,
    Verdict,
};
pub use service_metrics::{
    LatencySummary, Measurement, MeasurementStatus, MetricsConfig, MetricsError,
    PhysicalBytesSample, ProcessMemorySample, RequestControlSample, RequestMetric,
    SchedulerReservationSample, ServiceMetrics, ServiceMetricsSnapshot, SystemMemorySample,
    SERVICE_METRICS_SCHEMA_VERSION,
};
pub use session_archive::{SessionArchive, SessionArchiveError, SESSION_ARCHIVE_SCHEMA_VERSION};
pub use tokenizer::{TokenType, Tokenizer, TokenizerError};
