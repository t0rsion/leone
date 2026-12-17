use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

mod allocation;
pub(crate) mod architecture;
mod attention_batch;
mod dflash2;
mod draft;
pub mod fallback;
mod host;
mod hybrid;
mod kv;
mod layout;
pub(crate) mod measurement;
mod memory;
mod memory_observation;
mod recurrent;
mod rows;
pub(crate) use allocation::AllocationCharge;
pub use allocation::{AllocationContext, AllocationScope};
use architecture::ModelArchitecture;
pub use attention_batch::{AttentionBatchPath, AttentionBatchStats};
pub use dflash2::{
    ConditionalSelectorInputs, ConditionalSelectorOutputs, DraftConvPhase, GroupedConvInputs,
    GroupedConvShape, SelectorShape, SelectorStep,
};
pub use draft::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DenseMatrix, DenseProjection,
    DraftExecutionPlan, DraftExecutionSpec, DraftKvRange, DraftKvSpan, DraftRotaryBatch,
    F32RowCopy, FeatureKvView,
};
pub use host::HostStaging;
pub use hybrid::{
    HeadDirection, HeadLayout, HeadNormRopeShape, HeadOrder, MropePosition, QueryGateShape,
    RecurrentGateInputs,
};
pub use kv::{AttentionDecodeRow, KvReadSpan, KvReadView, KvWriteSpan};
pub use layout::{
    check_layout, storage_error, AttentionShape, BufferLayout, BufferSnapshot, BufferStorage,
    PrefillMethod, PrefillNumerics, PrefillPlan, PrefillWorkspace, QuantFormat, QuantMatrix,
    RopePairing, RopeShape, VectorShape,
};
pub(crate) use layout::{validate_gemm_rows_admission, validate_verify_attention_admission};
pub(crate) use memory::{reserve_rope_host_bytes, MemoryCredit};
pub use memory::{
    MemoryAccounting, MemoryAllocation, MemoryBudget, MemoryCapacity, MemoryClass,
    MemoryClassStats, MemoryError, MemoryReservation, MemoryTopology, MemoryTracker,
    MemoryTrackerRoot, UntrackedMemory,
};
pub use memory_observation::BackendMemoryObservation;
pub use recurrent::{CausalConvShape, GatedDeltaShape, GatedDeltaStep, RecurrentShape};
pub use rows::{
    DecodeRow, DecodeRows, KvAppendRow, KvAppendRows, LogitRows, RecurrentRowInputs, RecurrentRows,
    RecurrentSlabLayout, RowPositions, RowWorkspacePlan, Rows, RowsMut,
};

/// Returns the maximum u32 readback length for a hybrid selection step.
///
/// Each row can return a token, a sampling status, and eight digest words.
pub fn hybrid_readback_words(rows: usize) -> Result<usize, BackendError> {
    rows.checked_mul(10).ok_or(BackendError::SizeOverflow {
        field: "hybrid readback words",
    })
}

/// Holds one logit row's sampler and selection uniform for [`Backend::sample_rows`].
#[derive(Clone, Copy, Debug)]
pub struct SampleRow<'a> {
    pub sampler: &'a crate::Sampler,
    pub uniform: f64,
}

/// Reports the outcome of sampling one row.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleStatus {
    Sampled = 0,
    NoFiniteLogit = 1,
    Host = 2,
}

impl SampleStatus {
    /// Decodes a backend sampling outcome.
    pub fn from_code(code: u32) -> Result<Self, BackendError> {
        match code {
            0 => Ok(Self::Sampled),
            1 => Ok(Self::NoFiniteLogit),
            2 => Ok(Self::Host),
            _ => Err(BackendError::operation(
                "sample rows",
                "unknown sample status",
            )),
        }
    }
}

/// An error returned when a backend contract cannot be satisfied.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum BackendError {
    #[error("backend operation {operation} failed: {message}")]
    Operation {
        operation: &'static str,
        message: String,
    },
    #[error("memory {0}")]
    Memory(#[from] MemoryError),
    #[error("backend does not expose an allocation context")]
    AllocationContextUnsupported,
    #[error("{field} must be nonzero")]
    Zero { field: &'static str },
    #[error("{field} must be divisible by {divisor}, found {value}")]
    NotDivisible {
        field: &'static str,
        value: usize,
        divisor: usize,
    },
    #[error("{field} overflows the host size")]
    SizeOverflow { field: &'static str },
    #[error("n_head {n_head} is not divisible by n_head_kv {n_head_kv}")]
    InvalidGqa { n_head: usize, n_head_kv: usize },
    #[error("{name} has {actual} elements, expected {expected}")]
    SizeMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{field} must be finite and greater than zero, found {value}")]
    InvalidPositiveFloat { field: &'static str, value: f32 },
    #[error("row {row} is outside a matrix with {rows} rows")]
    RowOutOfBounds { row: usize, rows: usize },
    /// On span reads, `max_context` is the shape capacity when `position` reaches it.
    /// Otherwise, it is the view's mapped token count.
    #[error("position {position} is outside a context with capacity {max_context}")]
    PositionOutOfBounds { position: usize, max_context: usize },
    #[error("position {position} is outside KV span [{start}, {end})")]
    PositionOutsideSpan {
        position: usize,
        start: usize,
        end: usize,
    },
}

impl BackendError {
    /// Wraps an implementation error without exposing its concrete type.
    pub fn operation(operation: &'static str, error: impl fmt::Display) -> Self {
        Self::Operation {
            operation,
            message: error.to_string(),
        }
    }
}

/// One-time lossless relayout work performed while importing model weights.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelImportMetrics {
    pub lossless_repack_source_bytes: u64,
    pub lossless_repack_duration: Duration,
}

/// Where an operation reads its decode position from.
///
/// `Host` carries the value. `Device` points at a `u32` the GPU increments
/// inside a captured graph. The host does not read that value and does not
/// synchronize. A backend that cannot consume a device position calls
/// [`Backend::resolve_position`].
pub enum Position<'a, T> {
    Host(usize),
    Device(&'a T),
}

impl<T> Copy for Position<'_, T> {}

impl<T> Clone for Position<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The repeatability guarantee for one backend implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Determinism {
    /// Fixed launch and reduction order gives identical bits on the same device type.
    FixedOrder,
}

/// Returns the power-of-two context bucket used by decode graphs.
///
/// Buckets start at 512 positions. A backend rebuilds its graph when decode
/// crosses a bucket boundary.
pub fn decode_graph_bucket(context_length: usize) -> Result<usize, BackendError> {
    context_length
        .max(512)
        .checked_next_power_of_two()
        .ok_or(BackendError::SizeOverflow {
            field: "decode graph context bucket",
        })
}

/// One operation class in a batch-1 decode evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecodeOp {
    Embed,
    QkvGemv,
    QkNorm,
    Rope,
    KvAppend,
    Attention,
    OutputGemv,
    FfnGemv,
    SwiGlu,
    Norm,
    LmHeadGemv,
    Argmax,
}

impl DecodeOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embed
            | Self::QkvGemv
            | Self::QkNorm
            | Self::Rope
            | Self::KvAppend
            | Self::Attention => self.attention_name(),
            Self::OutputGemv
            | Self::FfnGemv
            | Self::SwiGlu
            | Self::Norm
            | Self::LmHeadGemv
            | Self::Argmax => self.output_name(),
        }
    }

    const fn attention_name(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::QkvGemv => "qkv gemv",
            Self::QkNorm => "qknorm",
            Self::Rope => "rope",
            Self::KvAppend => "kv append",
            Self::Attention => "attention",
            _ => unreachable!(),
        }
    }

    const fn output_name(self) -> &'static str {
        match self {
            Self::OutputGemv => "o gemv",
            Self::FfnGemv => "ffn gemvs",
            Self::SwiGlu => "swiglu",
            Self::Norm => "norms",
            Self::LmHeadGemv => "lm_head gemv",
            Self::Argmax => "argmax",
            _ => unreachable!(),
        }
    }

    pub const fn all() -> [Self; 12] {
        [
            Self::Embed,
            Self::QkvGemv,
            Self::QkNorm,
            Self::Rope,
            Self::KvAppend,
            Self::Attention,
            Self::OutputGemv,
            Self::FfnGemv,
            Self::SwiGlu,
            Self::Norm,
            Self::LmHeadGemv,
            Self::Argmax,
        ]
    }
}

/// Records GEMV call counts and device-event time for one quantized matrix shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemvProfile {
    pub calls: usize,
    pub gpu_duration: Duration,
}

/// GPU time and host traffic collected over steady-state decode evaluations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeProfile {
    pub steps: usize,
    pub wall_duration: Duration,
    pub gpu_duration_by_op: BTreeMap<DecodeOp, Duration>,
    pub gemv_by_shape: BTreeMap<QuantMatrix, GemvProfile>,
    pub kernel_launches: usize,
    pub h2d_copies: usize,
    pub d2h_copies: usize,
    pub stream_synchronizations: usize,
}

impl DecodeProfile {
    pub fn gpu_duration(&self) -> Duration {
        self.gpu_duration_by_op.values().copied().sum()
    }

    pub fn host_gap(&self) -> Duration {
        self.wall_duration.saturating_sub(self.gpu_duration())
    }
}

fn unsupported_kv_layout(message: &'static str) -> BackendError {
    BackendError::operation("use KV span layout", message)
}

fn validate_span_append_position<T>(
    target: &KvWriteSpan<'_, T>,
    shape: AttentionShape,
    position: Position<'_, T>,
) -> Result<Option<usize>, BackendError> {
    match position {
        Position::Host(position) => {
            if position >= shape.max_context() {
                return Err(BackendError::PositionOutOfBounds {
                    position,
                    max_context: shape.max_context(),
                });
            }
            Ok(Some(target.local_position(position)?))
        }
        Position::Device(_) if target.logical_start() != 0 => Err(unsupported_kv_layout(
            "device-position append requires a zero-start span",
        )),
        Position::Device(_) if target.capacity_token_count() > shape.max_context() => {
            Err(BackendError::PositionOutOfBounds {
                position: target.capacity_token_count() - 1,
                max_context: shape.max_context(),
            })
        }
        Position::Device(_) => Ok(None),
    }
}

/// Runs the operations required by Qwen3 decode and chunked prefill.
///
/// Buffers are opaque to the runtime. Dense values use BF16, `f16`, `f32`, or `u32`.
/// Uploaded dense bytes use little-endian encoding. Quantized uploads use GGUF
/// bytes at the contract boundary. A backend may repack them inside its opaque
/// buffer. Every operation rejects wrong storage or shape.
///
/// GEMV reads a row-major `[rows][columns]` matrix and one `columns` vector.
/// Prefill GEMM reads the same quantized matrix and a row-major
/// `[tokens][columns]` input. It writes `[tokens][rows]`. Chunked KV append
/// reads `[tokens][head_kv][head_dim]`. Prefill attention reads queries in
/// `[tokens][head][head_dim]` order and applies a causal mask through the end
/// of the current position block.
///
/// RMSNorm uses `sqrt(mean(x*x) + epsilon)` for each row. The residual form
/// normalizes `left + right`. RoPE rotates GPT-NeoX half pairs at one scalar
/// position. SwiGLU computes `silu(gate) * up`. Attention reads contiguous
/// f16 or f32 KV as `[head_kv][max_context][head_dim]`. It accumulates in f32
/// and uses causal positions `0..context_length`. Argmax returns the lowest
/// index on a finite-value tie.
///
/// Span attention uses `capacity_tokens` as each physical row stride. A read
/// view supplies an address bound, not an initialization claim. The caller
/// initializes every causal prefix before dispatch. `AttentionShape::max_context`
/// remains the logical context and reduction bound.
///
/// Hybrid and draft activation methods require finite arithmetic inputs. Shape and
/// storage errors are synchronous. Numerical errors may surface at
/// synchronization, which reports and clears pending numerical status.
/// Launches retain earlier failures until that boundary. Failed private
/// outputs have unspecified contents and must be discarded.
///
/// Backends may use different intermediate number formats. The CUDA Q4_K and
/// Q6_K GEMV paths quantize each 32-value activation block to signed q8_1 with
/// an `f16` scale. The scalar CPU path keeps `f32` activations. Logit KLD
/// against the scalar path is expected to have magnitude near `1e-3` over a
/// causal prefix. Differential tests define the accepted operation-level error.
///
/// A decode graph covers work from the device input token through argmax and
/// device position increment. The token D2H copy stays outside the graph.
/// Graph cache lengths use `decode_graph_bucket`. A backend rebuilds the graph
/// before a position exceeds its bucket. Device-position operations read one
/// `u32` scalar. CPU backends may report no graph support and execute eagerly.
///
/// `FixedOrder` means repeated calls with the same inputs return identical bits
/// on the same backend and device type. Results may differ across backends.
pub trait Backend {
    type Buffer: fmt::Debug;

    fn name(&self) -> &'static str;
    fn determinism(&self) -> Determinism;
    /// Configures backend capabilities for the loaded model architecture.
    ///
    /// The runtime calls this exactly once after the weights load and before any
    /// session is created. The default is a no-op.
    fn configure_model(&mut self, _architecture: ModelArchitecture) {}

    /// Returns the context used by every backend allocation, including scratch and readback.
    ///
    /// Every allocation path must charge this context before allocating. Cloned
    /// trackers retain their context independently of other clones. A backend that
    /// returns a context once returns one on every later call. The default returns
    /// [`BackendError::AllocationContextUnsupported`].
    ///
    /// See [`AllocationContext::enter_backend`] and [`MemoryTracker::reserve`].
    fn allocation_context(&mut self) -> Result<&mut AllocationContext, BackendError> {
        Err(BackendError::AllocationContextUnsupported)
    }
    /// Returns the largest decode batch this backend can execute in one pass.
    fn max_batch_size(&self) -> NonZeroUsize {
        NonZeroUsize::new(1).expect("one is nonzero")
    }
    fn prefill_method(&self) -> PrefillMethod {
        PrefillMethod::SequentialDecode
    }

    /// Returns true when hybrid prefill supports capacity buffers and row state operations.
    ///
    /// Support includes `prefill_gemm`, `attention_prefill_spans`, and recurrent rows.
    /// The default is false.
    fn hybrid_prefill_supported(&self) -> bool {
        false
    }

    /// Returns true when chunked prefill can write and read `q8` KV storage.
    fn q8_prefill_supported(&self) -> bool {
        false
    }
    /// Returns true when this backend can satisfy decode-equivalent warm prefill
    /// for its supported device, build, model, KV, and operator shapes.
    ///
    /// `prepare_prefill` rejects a `DecodeEquivalent` plan when this returns
    /// false. The default is false.
    fn decode_equivalent_prefill_supported(&self) -> bool {
        false
    }
    /// Returns bytes owned by tracked allocations and external object counts.
    fn memory_accounting(&self) -> MemoryAccounting;
    /// Returns the number of successful device-to-host transfers recorded by the backend.
    fn device_to_host_transfers(&self) -> u64;
    /// Samples fresh native and OS memory sources without substituting allocation estimates.
    fn observe_memory(&self) -> BackendMemoryObservation {
        BackendMemoryObservation::unavailable(&self.memory_accounting(), "source_unavailable")
    }
    /// Returns the parent ledger charged by this backend's tracker.
    fn memory_tracker_root(&self) -> MemoryTrackerRoot;
    /// Returns how backend and host staging allocations share physical memory.
    fn memory_topology(&self) -> MemoryTopology {
        MemoryTopology::Unknown
    }
    /// Reassigns a live allocation. Class peaks retain its earlier attribution.
    fn classify_buffer(
        &mut self,
        buffer: &Self::Buffer,
        class: MemoryClass,
    ) -> Result<(), BackendError>;
    /// Installs the child tracker before any backend allocation begins.
    ///
    /// The tracker may share a parent with host staging. Implementations reject
    /// replacement after their current tracker owns or reserves bytes.
    fn set_memory_tracker(&mut self, tracker: MemoryTracker) -> Result<(), BackendError>;
    /// Sets the owned-allocation budget shared by backend buffers and scratch.
    fn set_memory_budget(&mut self, budget: MemoryBudget) -> Result<(), BackendError>;
    /// Allocates directly in one physical memory class.
    fn allocate_classified(
        &mut self,
        layout: BufferLayout,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError>;
    fn memory_capacity(&mut self) -> Result<MemoryCapacity, BackendError>;
    fn model_import_metrics(&self) -> ModelImportMetrics {
        ModelImportMetrics::default()
    }
    fn allocate(&mut self, layout: BufferLayout) -> Result<Self::Buffer, BackendError> {
        self.allocate_classified(layout, MemoryClass::ContractBuffer)
    }
    fn upload(&mut self, layout: BufferLayout, bytes: &[u8]) -> Result<Self::Buffer, BackendError>;
    /// Uploads model bytes while charging backend-specific host staging.
    fn upload_with_host_staging(
        &mut self,
        layout: BufferLayout,
        bytes: &[u8],
        _staging: &HostStaging,
    ) -> Result<Self::Buffer, BackendError> {
        self.upload(layout, bytes)
    }
    /// Allocates an independent buffer with the exact contents of `source`.
    /// The allocation inherits the source's memory class.
    ///
    /// The copy is ordered with other backend work. A backend may enqueue it,
    /// so the caller must synchronize before timing completion or using the
    /// result from another execution context.
    fn clone_buffer(&mut self, source: &Self::Buffer) -> Result<Self::Buffer, BackendError>;
    /// Checks that this backend owns a buffer before admission.
    ///
    /// The check is read-only and does not allocate. The default rejects.
    fn validate_buffer_owner(&self, _buffer: &Self::Buffer) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "validate buffer owner",
            "backend cannot validate buffer ownership",
        ))
    }
    /// Returns the layout of `buffer` from host metadata.
    ///
    /// The call reads no device memory, does not synchronize, and leaves any
    /// pending numerical status in place.
    fn buffer_layout(&self, buffer: &Self::Buffer) -> BufferLayout;
    /// Copies one buffer into portable host-owned physical bytes.
    fn download_buffer(&mut self, source: &Self::Buffer) -> Result<BufferSnapshot, BackendError>;
    /// Restores physical bytes without applying model-import transformations.
    fn restore_buffer(&mut self, source: &BufferSnapshot) -> Result<Self::Buffer, BackendError> {
        self.restore_buffer_classified(source, MemoryClass::ContractBuffer)
    }
    /// Restores physical bytes directly into one allocation class.
    fn restore_buffer_classified(
        &mut self,
        source: &BufferSnapshot,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError>;
    fn configure_rope(
        &mut self,
        _head_dim: usize,
        _theta: f32,
        _frequency_factors: Option<&[f32]>,
        _pairing: RopePairing,
    ) -> Result<(), BackendError> {
        Ok(())
    }
    /// Configures RoPE while charging temporary host frequency storage.
    ///
    /// A backend that retains its host frequency table overrides this method
    /// and keeps the committed host allocation with that table.
    fn configure_rope_with_host_staging(
        &mut self,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        pairing: RopePairing,
        staging: &HostStaging,
    ) -> Result<(), BackendError> {
        let reservation = reserve_rope_host_bytes(staging, head_dim)?;
        self.configure_rope(head_dim, theta, frequency_factors, pairing)?;
        if let Some(reservation) = reservation {
            let _allocation = reservation.commit()?;
        }
        Ok(())
    }
    /// Reads a device position back to the host.
    ///
    /// A backend that consumes a device position directly overrides the
    /// operation instead of calling this. Calling it inside a captured graph
    /// forces a synchronization. The CUDA backend does not call it there.
    fn resolve_position(
        &mut self,
        position: Position<'_, Self::Buffer>,
    ) -> Result<usize, BackendError> {
        match position {
            Position::Host(value) => Ok(value),
            Position::Device(buffer) => {
                let mut value = [0_u32];
                self.read_u32(buffer, &mut value)?;
                Ok(value[0] as usize)
            }
        }
    }
    fn prepare_rope(&mut self, _position: Position<'_, Self::Buffer>) -> Result<(), BackendError> {
        Ok(())
    }
    fn write_u32(&mut self, buffer: &mut Self::Buffer, values: &[u32]) -> Result<(), BackendError>;
    fn read_u32(&mut self, buffer: &Self::Buffer, values: &mut [u32]) -> Result<(), BackendError>;
    /// Reads `host.len()` u32 words from `buffer`, starting at element `offset`,
    /// in one transfer.
    ///
    /// `offset` and `host.len()` use u32 words. Range overflow returns
    /// `SizeOverflow`, and insufficient capacity returns `SizeMismatch`.
    /// The default copies one host snapshot. Backends may override this with
    /// a direct range read.
    fn read_u32_at(
        &mut self,
        buffer: &Self::Buffer,
        offset: usize,
        host: &mut [u32],
    ) -> Result<(), BackendError> {
        fallback::read_u32_at(self, buffer, offset, host)
    }
    fn read_f16(&mut self, buffer: &Self::Buffer, values: &mut [u16]) -> Result<(), BackendError>;
    fn read_f32(&mut self, buffer: &Self::Buffer, values: &mut [f32]) -> Result<(), BackendError>;
    /// Returns true when grouped convolution and conditional selector operations are implemented.
    fn dflash2_primitives_supported(&self) -> bool {
        false
    }
    /// Applies one phase of a block-local grouped dynamic convolution.
    ///
    /// Each offset adds `base * input`, then fused `dynamic * input + sum`.
    /// Inputs before row zero are zero. The dynamic buffer retains both phases.
    /// Dispatch uses the prepared execution binding and allocates no workspace.
    fn grouped_dynamic_convolution(
        &mut self,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _inputs: GroupedConvInputs<'_, Self::Buffer>,
        _output: &mut Self::Buffer,
        _shape: GroupedConvShape,
        _phase: DraftConvPhase,
    ) -> Result<(), BackendError> {
        Err(dflash2::unsupported("grouped dynamic convolution"))
    }
    /// Writes each row's largest unary logits and their U32 token IDs.
    ///
    /// Support contains exactly `top_k` entries, in descending score order.
    /// Equal scores use ascending token IDs. All logits are finite.
    /// Upstream uses unsorted top-k. Equal conditional scores can therefore
    /// select a different greedy token under this deterministic support order.
    /// Dispatch allocates no workspace and uses admitted output buffers.
    fn selector_top_k(
        &mut self,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _logits: &Self::Buffer,
        _ids: &mut Self::Buffer,
        _unary: &mut Self::Buffer,
        _shape: SelectorShape,
    ) -> Result<(), BackendError> {
        Err(dflash2::unsupported("prepare selector support"))
    }
    /// Writes one sparse proposal row conditioned on its actual predecessor.
    ///
    /// Scores add `sum(projected * predecessor_code * successor_code)` to unary
    /// logits. FP32 probabilities normalize over those support IDs only.
    /// Other rows remain unchanged. Dispatch allocates no workspace.
    fn conditional_selector(
        &mut self,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _inputs: ConditionalSelectorInputs<'_, Self::Buffer>,
        _output: ConditionalSelectorOutputs<'_, Self::Buffer>,
        _step: SelectorStep,
    ) -> Result<(), BackendError> {
        Err(dflash2::unsupported("conditional selector"))
    }
    /// Returns true when all checked draft primitives are implemented.
    fn draft_primitives_supported(&self) -> bool {
        false
    }
    /// Projects batched FP32 rows with raw BF16 weights and FP32 accumulation.
    ///
    /// Inputs are not rounded to BF16. Weight bytes retain source matrix order.
    fn dense_project(
        &mut self,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _weights: &Self::Buffer,
        _input: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: DenseProjection,
    ) -> Result<(), BackendError> {
        Err(draft::unsupported("dense draft projection"))
    }
    /// Copies bounded FP32 rows while preserving every bit, including NaNs.
    fn copy_f32_rows(
        &mut self,
        _source: &Self::Buffer,
        _destination: &mut Self::Buffer,
        _copy: F32RowCopy,
    ) -> Result<(), BackendError> {
        Err(draft::unsupported("copy FP32 rows"))
    }
    /// Attends a query block over immutable feature KV and temporary noise KV.
    ///
    /// Every tensor is token-major FP32. The operation allocates no scratch.
    fn block_attention(
        &mut self,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _input: BlockAttentionInputs<'_, Self::Buffer>,
        _output: &mut Self::Buffer,
        _shape: BlockAttentionShape,
    ) -> Result<(), BackendError> {
        Err(draft::unsupported("draft block attention"))
    }
    /// Admits independent frequencies and a numerical-validation binding before arithmetic.
    ///
    /// Frequencies use the model-weight class. Validation uses backend scratch.
    /// Pending errors survive plan release until backend synchronization reports them.
    fn prepare_draft_execution(
        &mut self,
        _spec: DraftExecutionSpec,
    ) -> Result<DraftExecutionPlan<Self::Buffer>, BackendError> {
        Err(draft::unsupported("prepare draft rotary"))
    }
    /// Applies a draft's HalfSplit rotary plan in place without allocating scratch.
    fn draft_rope(
        &mut self,
        _values: &mut Self::Buffer,
        _plan: &DraftExecutionPlan<Self::Buffer>,
        _batch: DraftRotaryBatch,
    ) -> Result<(), BackendError> {
        Err(draft::unsupported("apply draft rotary"))
    }
    /// Returns true when the backend runs recurrent layers through [`Backend::recurrent_rows`].
    fn recurrent_supported(&self) -> bool {
        false
    }
    /// Returns true when every FP32 hybrid activation operation is implemented.
    fn hybrid_activation_supported(&self) -> bool {
        false
    }
    /// Returns true when scalar model-weight GEMV supports the quantized format.
    ///
    /// This capability does not promise a fused verifier or prefill route.
    fn quantized_gemv_supported(&self, _format: QuantFormat) -> bool {
        false
    }
    /// Returns true when embedding gather supports the quantized format.
    fn quantized_embedding_supported(&self, _format: QuantFormat) -> bool {
        false
    }
    /// Returns true when hybrid span attention supports the dimensions and KV dtype.
    fn hybrid_attention_supported(
        &self,
        _shape: AttentionShape,
        _dtype: crate::KvCacheDtype,
    ) -> bool {
        false
    }
    /// Splits per-head interleaved query and gate rows into separate FP32 vectors.
    fn split_query_gate(
        &mut self,
        _input: &Self::Buffer,
        _query: &mut Self::Buffer,
        _gate: &mut Self::Buffer,
        _shape: QueryGateShape,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("split query gate"))
    }
    /// Multiplies an FP32 vector by the elementwise sigmoid of its gate.
    fn sigmoid_gate(
        &mut self,
        _input: &Self::Buffer,
        _gate: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: VectorShape,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("sigmoid attention gate"))
    }
    /// Applies per-head direct-scale RMSNorm and partial interleaved MRoPE.
    ///
    /// Every activation and weight is FP32. Numerical failures may surface at
    /// synchronization; shape and storage failures occur before dispatch.
    fn head_norm_rope(
        &mut self,
        _input: &Self::Buffer,
        _weights: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: HeadNormRopeShape,
        _position: MropePosition<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("hybrid head norm rotary"))
    }
    /// Unpacks Q, K, and stored-order V after convolution into grouped-head FP32 vectors.
    fn unpack_recurrent_qkv(
        &mut self,
        _input: &Self::Buffer,
        _query: &mut Self::Buffer,
        _key: &mut Self::Buffer,
        _value: &mut Self::Buffer,
        _layout: HeadLayout,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("unpack recurrent QKV"))
    }
    /// Permutes FP32 `[value_head][value_dim]` vectors between declared head orders.
    fn reorder_recurrent_values(
        &mut self,
        _input: &Self::Buffer,
        _output: &mut Self::Buffer,
        _layout: HeadLayout,
        _direction: HeadDirection,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("reorder recurrent values"))
    }
    /// Forms grouped decay and beta from stored-order FP32 projections and parameters.
    ///
    /// Decay is `negative_exp_a * softplus(alpha + dt_bias)`. Beta is sigmoid.
    /// Inputs are finite; `negative_exp_a` is nonpositive. Decay may be negative
    /// infinity. Numerical failures may surface at synchronization.
    fn recurrent_gates(
        &mut self,
        _inputs: RecurrentGateInputs<'_, Self::Buffer>,
        _log_decay: &mut Self::Buffer,
        _beta: &mut Self::Buffer,
        _layout: HeadLayout,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("form recurrent gates"))
    }
    /// Applies direct-scale RMSNorm per row, then multiplies by SiLU of the FP32 gate.
    fn gated_rms_norm(
        &mut self,
        _input: &Self::Buffer,
        _gate: &Self::Buffer,
        _weights: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: VectorShape,
        _epsilon: f32,
    ) -> Result<(), BackendError> {
        Err(hybrid::unsupported("gated head RMSNorm"))
    }
    /// Applies one normalized gated delta update to an FP32 recurrent matrix.
    ///
    /// Query and key use `x / sqrt(sum(x*x) + 1e-6)`. Query also scales by
    /// `1 / sqrt(key_dim)`. With `a = exp(log_decay)`, the update is
    /// `D = a*S`, `r = beta*(v - k^T*D)`, `S = D + k*r^T`, and `y = q^T*S`.
    /// Output uses `[value_head][value_dim]` order. This primitive excludes
    /// projections, convolution, output normalization, and output gating.
    fn recurrent_gated_delta(
        &mut self,
        _step: GatedDeltaStep<'_, Self::Buffer>,
        _state: &mut Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: GatedDeltaShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "gated delta update",
            "the backend does not support recurrent gated delta updates",
        ))
    }
    /// Bounds persistent device workspace for separate recurrent destinations.
    ///
    /// The bound includes shared numerical status storage once. It describes
    /// total workspace, independent of allocations that already exist.
    fn recurrent_transition_scratch_bytes(&self) -> Result<usize, BackendError> {
        Err(BackendError::operation(
            "plan recurrent transitions",
            "the backend does not support separate recurrent destinations",
        ))
    }
    /// Admits persistent workspace before separate recurrent transitions.
    ///
    /// Preparation preserves pending numerical errors. Repeated preparation
    /// reuses existing storage. CPU execution requires no device workspace.
    fn prepare_recurrent_transitions(&mut self) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "prepare recurrent transitions",
            "the backend does not support separate recurrent destinations",
        ))
    }
    /// Writes one gated delta update into a separate FP32 matrix.
    ///
    /// The recurrence and layouts match [`Backend::recurrent_gated_delta`].
    /// The previous matrix remains unchanged. The next matrix and output are
    /// fully overwritten on success. Dispatch allocates no workspace.
    /// Shape, storage, and gate checks precede destination writes. Numerical
    /// failures may surface at synchronization before the candidate is published.
    fn recurrent_gated_delta_into(
        &mut self,
        _step: GatedDeltaStep<'_, Self::Buffer>,
        _previous: &Self::Buffer,
        _next: &mut Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: GatedDeltaShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "gated delta transition",
            "the backend does not support separate recurrent destinations",
        ))
    }
    /// Shifts FP32 history, appends one input row, and applies depthwise SiLU convolution.
    ///
    /// Weights and history use `[channel][kernel_width]`; input and output use
    /// `[channel]`. The initial history is zero. There is no bias term.
    fn causal_conv_silu(
        &mut self,
        _input: &Self::Buffer,
        _weights: &Self::Buffer,
        _history: &mut Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: CausalConvShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "causal SiLU convolution",
            "the backend does not support causal SiLU convolution",
        ))
    }
    /// Writes shifted history and SiLU convolution into separate FP32 buffers.
    ///
    /// Layouts match [`Backend::causal_conv_silu`]. The previous history remains
    /// unchanged. The next history and output are fully overwritten on success.
    /// Shape and storage checks precede writes. Dispatch allocates no workspace.
    fn causal_conv_silu_into(
        &mut self,
        _input: &Self::Buffer,
        _weights: &Self::Buffer,
        _previous: &Self::Buffer,
        _next: &mut Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: CausalConvShape,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "causal SiLU transition",
            "the backend does not support separate convolution destinations",
        ))
    }
    /// Returns the backend row workspace bytes that `plan` admits.
    ///
    /// The bound covers backend-owned scratch for the row-batched methods at
    /// `plan.rows` rows, independent of allocations that already exist. It
    /// excludes caller activation buffers. The default owns no row workspace.
    fn row_workspace_bytes(&self, _plan: RowWorkspacePlan) -> Result<usize, BackendError> {
        Ok(0)
    }
    /// Allocates the backend row workspace before the first kernel of a step.
    ///
    /// After success, row-batched dispatch within `plan` allocates no backend
    /// scratch. Repeated preparation with the same plan reuses storage. The
    /// default owns no row workspace; the [`fallback`] bodies allocate per call.
    fn prepare_row_workspace(&mut self, _plan: RowWorkspacePlan) -> Result<(), BackendError> {
        Ok(())
    }
    /// Runs convolution, gates, and the gated delta update for rows of several sequences.
    ///
    /// Each sequence's rows run in token order through the arithmetic of
    /// [`Backend::causal_conv_silu`], [`Backend::recurrent_gates`], and
    /// [`Backend::recurrent_gated_delta`]: one row equals one call of each,
    /// and T rows equal T chained calls. Output rows hold
    /// `value_heads * value_dim` stored-order values. Validation keeps the
    /// [`Backend::recurrent_gates`] contract per row and value head. No slab
    /// changes unless every row of every sequence passes validation.
    ///
    /// A backend that checks numerics asynchronously keeps one status word:
    ///
    /// 1. The backend zeroes the word at creation.
    /// 2. A kernel that finds an invalid input sets its own bit with an
    ///    atomic OR. Other checked kernels share the word. The host reports
    ///    the highest-priority set bit.
    /// 3. Every kernel that publishes state reads the word first and writes
    ///    nothing when it is set. The word stays set for the rest of the step
    ///    and for work already enqueued.
    /// 4. The next synchronizing read ([`Backend::synchronize`],
    ///    [`Backend::read_u32`], or [`Backend::read_f32`]) copies the word to
    ///    the host. A nonzero word returns an error, and the caller poisons
    ///    the step's sequences.
    /// 5. Only the host clears the word, after that readback and after
    ///    synchronization, before the next enqueue.
    ///
    /// The default is [`fallback::recurrent_rows`], which reports every error
    /// before it returns.
    fn recurrent_rows(
        &mut self,
        inputs: RecurrentRowInputs<'_, Self::Buffer>,
        sequences: &mut [RecurrentRows<'_, Self::Buffer>],
        output: RowsMut<'_, Self::Buffer>,
        slab: RecurrentSlabLayout,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        fallback::recurrent_rows(self, inputs, sequences, output, slab, layout)
    }
    /// Applies [`Backend::head_norm_rope`] to each row at that row's position.
    ///
    /// Each row holds `shape.heads() * shape.head_dim()` values and uses text
    /// positions on every MRoPE axis. The default is
    /// [`fallback::head_norm_rope_rows`].
    fn head_norm_rope_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weights: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        shape: HeadNormRopeShape,
        positions: RowPositions<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        fallback::head_norm_rope_rows(self, input, weights, output, shape, positions)
    }
    /// Applies RMSNorm to each row and prepares its activations for a row GEMM.
    ///
    /// Each row's bits equal [`Backend::rms_norm`] on that row alone. A backend
    /// may also stage quantized activations for the following `gemm_rows`
    /// call. The default is [`fallback::rms_norm_rows_q8`].
    fn rms_norm_rows_q8(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weight: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        fallback::rms_norm_rows_q8(self, input, weight, output, epsilon)
    }
    /// Validates a prefill plan and allocates backend-owned workspace.
    ///
    /// The default implementation rejects `DecodeEquivalent` unless the
    /// backend advertises that contract through
    /// [`Backend::decode_equivalent_prefill_supported`]. Overrides retain this
    /// validation before allocating workspace.
    fn prepare_prefill(&mut self, plan: PrefillPlan) -> Result<PrefillWorkspace, BackendError> {
        if plan.numerics() == PrefillNumerics::DecodeEquivalent
            && !self.decode_equivalent_prefill_supported()
        {
            return Err(BackendError::operation(
                "prepare decode-equivalent prefill",
                "the backend does not support decode-equivalent prefill",
            ));
        }
        Ok(PrefillWorkspace::default())
    }
    /// Returns the cached prefill workspace that covers every plan in the family of `plan`.
    ///
    /// The family holds every plan with the same layer dimensions and numerics,
    /// at most `plan.chunk_tokens()` rows, and at most `plan.context_tokens()`
    /// positions. A later [`Backend::prepare_prefill`] for a family member does
    /// not allocate after [`Backend::reserve_prefill_workspace`]. The default
    /// keeps no cached workspace and returns zero bytes.
    fn prefill_workspace_bound(&self, plan: PrefillPlan) -> Result<PrefillWorkspace, BackendError> {
        let _ = plan;
        Ok(PrefillWorkspace::default())
    }
    /// Allocates the cached prefill workspace at [`Backend::prefill_workspace_bound`].
    ///
    /// The active allocation context owns the workspace until the backend
    /// replaces it. The default validates `plan` through [`Backend::prepare_prefill`].
    fn reserve_prefill_workspace(
        &mut self,
        plan: PrefillPlan,
    ) -> Result<PrefillWorkspace, BackendError> {
        self.prepare_prefill(plan)
    }
    /// Projects the first `tokens` rows of capacity buffers.
    ///
    /// Input and output hold at least `tokens * columns` and `tokens * rows`
    /// elements. Elements beyond those active ranges remain unchanged.
    fn prefill_gemm(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError>;
    /// Returns the retained scratch allocation bound for one verifier matrix shape.
    ///
    /// The bound covers one `(columns, positions)` preparation even when a
    /// matching allocation already exists. It excludes activation buffers and
    /// map metadata.
    fn gemm_rows_scratch_bytes(
        &self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<usize, BackendError> {
        validate_gemm_rows_admission(shape, positions)?;
        Ok(0)
    }
    /// Prepares verifier GEMV scratch before the admitted block runs.
    ///
    /// Backends with retained scratch reserve it here. A prepared dispatch does
    /// not allocate scratch for the admitted `(columns, positions)` pair.
    fn prepare_gemm_rows(
        &mut self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        validate_gemm_rows_admission(shape, positions)
    }
    /// Returns true when the backend can verify several decode positions
    /// against one weight stream without changing any position's logits.
    fn verify_supported(&self) -> bool {
        false
    }
    /// Applies one quantized matrix to position-major activation rows.
    fn gemm_rows(
        &mut self,
        _weights: &Self::Buffer,
        _input: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: QuantMatrix,
        _positions: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "run verifier GEMV",
            "the backend does not support batched verification",
        ))
    }
    /// Applies three matrices to the same position-major activation rows.
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_triple(
        &mut self,
        first_weights: &Self::Buffer,
        second_weights: &Self::Buffer,
        third_weights: &Self::Buffer,
        input: &Self::Buffer,
        first_output: &mut Self::Buffer,
        second_output: &mut Self::Buffer,
        third_output: &mut Self::Buffer,
        first_shape: QuantMatrix,
        second_shape: QuantMatrix,
        third_shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows(first_weights, input, first_output, first_shape, positions)?;
        self.gemm_rows(
            second_weights,
            input,
            second_output,
            second_shape,
            positions,
        )?;
        self.gemm_rows(third_weights, input, third_output, third_shape, positions)
    }
    /// Applies two matrices to the same position-major activation rows.
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_pair(
        &mut self,
        first_weights: &Self::Buffer,
        second_weights: &Self::Buffer,
        input: &Self::Buffer,
        first_output: &mut Self::Buffer,
        second_output: &mut Self::Buffer,
        first_shape: QuantMatrix,
        second_shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows(first_weights, input, first_output, first_shape, positions)?;
        self.gemm_rows(
            second_weights,
            input,
            second_output,
            second_shape,
            positions,
        )
    }
    /// Applies three quantized matrices to rows using prepared activations.
    ///
    /// Input staging follows [`Backend::gemm_rows_pair_prepared`]'s contract.
    /// Outputs match [`Backend::gemm_rows_triple`] bitwise. The default
    /// delegates to [`Backend::gemm_rows_triple`].
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_triple_prepared(
        &mut self,
        first_weights: &Self::Buffer,
        second_weights: &Self::Buffer,
        third_weights: &Self::Buffer,
        input: &Self::Buffer,
        first_output: &mut Self::Buffer,
        second_output: &mut Self::Buffer,
        third_output: &mut Self::Buffer,
        first_shape: QuantMatrix,
        second_shape: QuantMatrix,
        third_shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows_triple(
            first_weights,
            second_weights,
            third_weights,
            input,
            first_output,
            second_output,
            third_output,
            first_shape,
            second_shape,
            third_shape,
            positions,
        )
    }
    /// Applies two quantized matrices to rows using prepared activations.
    ///
    /// The backend may have staged a private activation for the input rows
    /// `(columns, positions)` in the immediately preceding
    /// [`Backend::rms_norm_rows_q8`] call. The CUDA backend stages q8_1 rows
    /// when the width is a multiple of 32. Earlier prepared consumers may
    /// reuse that staging. No intervening operation may stage the same key.
    /// Outputs match [`Backend::gemm_rows_pair`] bitwise.
    /// The default delegates to [`Backend::gemm_rows_pair`].
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_pair_prepared(
        &mut self,
        first_weights: &Self::Buffer,
        second_weights: &Self::Buffer,
        input: &Self::Buffer,
        first_output: &mut Self::Buffer,
        second_output: &mut Self::Buffer,
        first_shape: QuantMatrix,
        second_shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows_pair(
            first_weights,
            second_weights,
            input,
            first_output,
            second_output,
            first_shape,
            second_shape,
            positions,
        )
    }
    /// Applies one quantized matrix to rows using prepared activations and adds a residual.
    ///
    /// Input staging follows [`Backend::gemm_rows_pair_prepared`]'s contract;
    /// [`Backend::gemm_rows_swiglu`] may provide the staging for its output when
    /// no operation stages the same key before this call. Outputs match
    /// [`Backend::gemm_rows_residual`] bitwise. The default delegates to
    /// [`Backend::gemm_rows_residual`].
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_residual_prepared(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows_residual(weights, input, residual, output, shape, positions)
    }
    /// Applies SwiGLU and prepares its verifier rows for a following GEMV.
    fn gemm_rows_swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
        _columns: usize,
        _positions: usize,
    ) -> Result<(), BackendError> {
        self.swiglu(gate, up, output)
    }
    /// Applies one quantized matrix and a position-major residual.
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_residual(
        &mut self,
        _weights: &Self::Buffer,
        _input: &Self::Buffer,
        _residual: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: QuantMatrix,
        _positions: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "run verifier residual GEMV",
            "the backend does not support batched verification",
        ))
    }
    fn gemv(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError>;
    #[allow(clippy::too_many_arguments)]
    fn gemv_residual(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError>;
    #[allow(clippy::too_many_arguments)]
    fn gemv_pair(
        &mut self,
        first_weights: &Self::Buffer,
        first_shape: QuantMatrix,
        second_weights: &Self::Buffer,
        second_shape: QuantMatrix,
        input: &Self::Buffer,
        first_output: &mut Self::Buffer,
        second_output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.gemv(first_weights, input, first_output, first_shape)?;
        self.gemv(second_weights, input, second_output, second_shape)
    }
    #[allow(clippy::too_many_arguments)]
    fn gemv_pair_swiglu(
        &mut self,
        gate_weights: &Self::Buffer,
        gate_shape: QuantMatrix,
        up_weights: &Self::Buffer,
        up_shape: QuantMatrix,
        input: &Self::Buffer,
        gate: &mut Self::Buffer,
        up: &mut Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.gemv_pair(
            gate_weights,
            gate_shape,
            up_weights,
            up_shape,
            input,
            gate,
            up,
        )?;
        self.swiglu(gate, up, output)
    }
    #[allow(clippy::too_many_arguments)]
    fn qkv_gemv(
        &mut self,
        query_weights: &Self::Buffer,
        query_shape: QuantMatrix,
        key_weights: &Self::Buffer,
        key_shape: QuantMatrix,
        value_weights: &Self::Buffer,
        value_shape: QuantMatrix,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        key: &mut Self::Buffer,
        value: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.gemv(query_weights, input, query, query_shape)?;
        self.gemv(key_weights, input, key, key_shape)?;
        self.gemv(value_weights, input, value, value_shape)
    }
    fn rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError>;
    fn prefill_rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        self.rms_norm(input, weight, output, shape, epsilon)
    }
    /// Normalizes and rotates position-major rows for chunked prefill.
    #[allow(clippy::too_many_arguments)]
    fn prefill_rms_norm_rope(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        rope_shape: RopeShape,
        start_position: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        self.prefill_rms_norm(input, weight, output, shape, epsilon)?;
        self.rope(output, start_position, rope_shape, theta)
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_rope(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        let position = self.resolve_position(position)?;
        self.rms_norm(input, weight, output, shape, epsilon)?;
        self.rope(
            output,
            position,
            RopeShape::new(1, shape.rows(), shape.columns())?,
            theta,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope(
        &mut self,
        query: &Self::Buffer,
        query_weight: &Self::Buffer,
        query_output: &mut Self::Buffer,
        query_shape: VectorShape,
        key: &Self::Buffer,
        key_weight: &Self::Buffer,
        key_output: &mut Self::Buffer,
        key_shape: VectorShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        self.rms_norm_rope(
            query,
            query_weight,
            query_output,
            query_shape,
            position,
            epsilon,
            theta,
        )?;
        self.rms_norm_rope(
            key, key_weight, key_output, key_shape, position, epsilon, theta,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv_append(
        &mut self,
        query: &Self::Buffer,
        query_weight: &Self::Buffer,
        query_output: &mut Self::Buffer,
        query_shape: VectorShape,
        key: &Self::Buffer,
        key_weight: &Self::Buffer,
        key_output: &mut Self::Buffer,
        key_shape: VectorShape,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        attention_shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        self.qk_norm_rope(
            query,
            query_weight,
            query_output,
            query_shape,
            key,
            key_weight,
            key_output,
            key_shape,
            position,
            epsilon,
            theta,
        )?;
        self.kv_append(
            key_output,
            value,
            key_cache,
            value_cache,
            attention_shape,
            position,
        )
    }
    /// Normalizes and rotates one QK row, then appends its KV to a span.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv_append_span(
        &mut self,
        query: &Self::Buffer,
        query_weight: &Self::Buffer,
        query_output: &mut Self::Buffer,
        query_shape: VectorShape,
        key: &Self::Buffer,
        key_weight: &Self::Buffer,
        key_output: &mut Self::Buffer,
        key_shape: VectorShape,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        attention_shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        attention_shape.with_max_context(target.capacity_token_count())?;
        validate_span_append_position(&target, attention_shape, position)?;
        self.qk_norm_rope(
            query,
            query_weight,
            query_output,
            query_shape,
            key,
            key_weight,
            key_output,
            key_shape,
            position,
            epsilon,
            theta,
        )?;
        self.kv_append_span(key_output, value, target, attention_shape, position)
    }
    /// Normalizes and rotates position-major QK rows, then appends their KV.
    #[allow(clippy::too_many_arguments)]
    fn verify_qk_norm_rope_kv_append(
        &mut self,
        _query: &Self::Buffer,
        _query_weight: &Self::Buffer,
        _query_output: &mut Self::Buffer,
        _query_shape: VectorShape,
        _key: &Self::Buffer,
        _key_weight: &Self::Buffer,
        _key_output: &mut Self::Buffer,
        _key_shape: VectorShape,
        _value: &Self::Buffer,
        _key_cache: &mut Self::Buffer,
        _value_cache: &mut Self::Buffer,
        _attention_shape: AttentionShape,
        _start_position: usize,
        _positions: usize,
        _epsilon: f32,
        _theta: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "run verifier QK normalization",
            "the backend does not support batched verification",
        ))
    }
    /// Normalizes and rotates verifier rows, then appends their KV to a span.
    #[allow(clippy::too_many_arguments)]
    fn verify_qk_norm_rope_kv_append_span(
        &mut self,
        query: &Self::Buffer,
        query_weight: &Self::Buffer,
        query_output: &mut Self::Buffer,
        query_shape: VectorShape,
        key: &Self::Buffer,
        key_weight: &Self::Buffer,
        key_output: &mut Self::Buffer,
        key_shape: VectorShape,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        attention_shape: AttentionShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        if target.logical_start() != 0
            || target.capacity_token_count() != attention_shape.max_context()
        {
            return Err(unsupported_kv_layout(
                "verifier fused append requires one contiguous span",
            ));
        }
        if positions == 0 {
            return Err(BackendError::Zero {
                field: "verifier KV append positions",
            });
        }
        target.local_range(start_position, positions)?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        self.verify_qk_norm_rope_kv_append(
            query,
            query_weight,
            query_output,
            query_shape,
            key,
            key_weight,
            key_output,
            key_shape,
            value,
            key_cache,
            value_cache,
            attention_shape,
            start_position,
            positions,
            epsilon,
            theta,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_residual(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError>;
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_residual_store(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        residual: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError>;
    fn rope(
        &mut self,
        values: &mut Self::Buffer,
        position: usize,
        shape: RopeShape,
        theta: f32,
    ) -> Result<(), BackendError>;
    /// Applies RoPE at a host or backend-resident decode position.
    fn rope_position(
        &mut self,
        values: &mut Self::Buffer,
        position: Position<'_, Self::Buffer>,
        shape: RopeShape,
        theta: f32,
    ) -> Result<(), BackendError> {
        let position = self.resolve_position(position)?;
        self.rope(values, position, shape, theta)
    }
    fn swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError>;
    fn residual_add(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError>;
    #[allow(clippy::too_many_arguments)]
    fn kv_append(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError>;
    #[allow(clippy::too_many_arguments)]
    fn kv_append_chunk(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError>;
    /// Appends one projected KV row to a physical cache span.
    #[allow(clippy::too_many_arguments)]
    fn kv_append_span(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let physical_shape = shape.with_max_context(target.capacity_token_count())?;
        let local_position = validate_span_append_position(&target, shape, position)?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        let position = local_position.map_or(position, Position::Host);
        self.kv_append(key, value, key_cache, value_cache, physical_shape, position)
    }

    /// Appends projected KV rows to one physical cache span.
    #[allow(clippy::too_many_arguments)]
    fn kv_append_chunk_span(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        if tokens == 0 {
            return Err(BackendError::Zero {
                field: "KV append tokens",
            });
        }
        let end_position =
            start_position
                .checked_add(tokens)
                .ok_or(BackendError::SizeOverflow {
                    field: "KV append end position",
                })?;
        if end_position > shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position: end_position - 1,
                max_context: shape.max_context(),
            });
        }
        let local_range = target.local_range(start_position, tokens)?;
        let physical_shape = shape.with_max_context(target.capacity_token_count())?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        self.kv_append_chunk(
            key,
            value,
            key_cache,
            value_cache,
            physical_shape,
            local_range.start,
            tokens,
        )
    }

    /// Prepares one mutable KV span for a later append.
    ///
    /// The default implementation keeps no backend state. Backends with
    /// replayable graphs may retain device descriptors and allocation pins.
    /// The backend pins the target allocation through the graph lifetime.
    fn prepare_kv_write_span(
        &mut self,
        _target: KvWriteSpan<'_, Self::Buffer>,
        _shape: AttentionShape,
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// Reserves shared scratch for KV reads through the context limit in `shape`.
    ///
    /// The active allocation context owns this scratch across requests. Backends
    /// without shared KV read scratch need no reservation.
    fn reserve_kv_read_workspace(&mut self, _shape: AttentionShape) -> Result<(), BackendError> {
        Ok(())
    }

    /// Prepares an immutable KV view for a later attention operation.
    ///
    /// The default implementation keeps no backend state. A backend may copy
    /// descriptors to device storage, but it must not retain the borrowed
    /// view or its host span slice after this call returns.
    fn prepare_kv_read_view(
        &mut self,
        _cache: KvReadView<'_, Self::Buffer>,
        _shape: AttentionShape,
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// Prepares metadata and bounded workspace for batched decode attention.
    ///
    /// Query, KV, output, and device-position contents may be uninitialized.
    /// This method must not read those contents or change caller buffers.
    /// The caller prepares all layers after staging their KV append targets,
    /// before model execution or graph capture. A backend reserves descriptor
    /// and workspace allocations here, and retains allocation handles for any
    /// asynchronous work or graph that uses them. It must not retain host
    /// references. The default prepares each immutable KV view in row order.
    fn prepare_attention_decode_batch_spans(
        &mut self,
        rows: &[AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        for row in rows {
            self.prepare_kv_read_view(row.cache, row.shape)?;
        }
        Ok(())
    }

    /// Attends independent query rows over their immutable KV spans.
    ///
    /// The default calls [`Backend::attention_decode_spans`] in row order.
    /// Overrides may reuse reads from identical immutable allocations. They
    /// preserve each row's causal range and never share query-dependent state.
    /// A changed numerical path requires its own oracle and repeatability
    /// contract. Preparation does not authorize reading uninitialized tails.
    /// The invalid row's output is unspecified after a span error.
    fn attention_decode_batch_spans(
        &mut self,
        rows: &mut [AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        for row in rows {
            self.attention_decode_spans(row.query, row.cache, row.output, row.shape, row.position)?;
        }
        Ok(())
    }

    /// Attends each query row over its own complete KV view.
    ///
    /// Row r's output equals causal attention of query r over its view up to
    /// its position. Results are row-independent. A backend checks the
    /// `shared_tokens` claim and returns an error when it is false. A backend
    /// uses one arithmetic schedule per row for every batch composition and
    /// rejects an unsupported shape for every row count. The default is
    /// [`fallback::attention_decode_rows`].
    /// The invalid row's output is unspecified after a span error.
    fn attention_decode_rows(
        &mut self,
        batch: DecodeRows<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        fallback::attention_decode_rows(self, batch)
    }

    /// Appends one projected KV row to each row's target span.
    ///
    /// Row r's bits equal [`Backend::kv_append_span`] for that row alone. The
    /// default is [`fallback::kv_append_rows`].
    fn kv_append_rows(
        &mut self,
        batch: KvAppendRows<'_, '_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        fallback::kv_append_rows(self, batch)
    }

    /// Retains dynamic buffers referenced by the next decode graph.
    ///
    /// The runtime calls this after graph metadata preparation and before
    /// [`Backend::begin_decode_graph`]. A backend keeps each buffer alive until
    /// the graph retires. The list contains every session position and
    /// activation buffer referenced by the capture. The default has no graph
    /// ownership because eager CPU execution keeps no device pointers.
    fn retain_decode_graph_buffers(
        &mut self,
        _buffers: &[&Self::Buffer],
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// Starts a scope that prepares all KV descriptors for a graph replacement.
    ///
    /// The default implementation keeps no backend state. A backend with
    /// replayable graphs can stage a protected descriptor set in this scope.
    fn begin_kv_graph_preflight(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    /// Finishes the scope that prepares descriptors for a graph replacement.
    ///
    /// `keep` is true after every required view was prepared. The default
    /// implementation has no staged state to release.
    fn end_kv_graph_preflight(&mut self, _keep: bool) -> Result<(), BackendError> {
        Ok(())
    }

    /// Attends one query token at `position` over the cache before it.
    ///
    /// The attended context length is `position + 1` for both host and device
    /// positions.
    #[allow(clippy::too_many_arguments)]
    fn attention_decode(
        &mut self,
        query: &Self::Buffer,
        key_cache: &Self::Buffer,
        value_cache: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError>;
    /// Attends one query token over ordered immutable KV spans.
    #[allow(clippy::too_many_arguments)]
    fn attention_decode_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let spans = cache.spans();
        if spans.len() != 1 {
            return Err(unsupported_kv_layout(
                "attention delegation requires one contiguous span",
            ));
        }
        let span = &spans[0];
        if span.logical_start() != 0 || span.capacity_token_count() != shape.max_context() {
            return Err(unsupported_kv_layout(
                "attention delegation requires a matching span capacity",
            ));
        }
        if matches!(position, Position::Device(_))
            && span.token_count() != span.capacity_token_count()
        {
            return Err(unsupported_kv_layout(
                "device-position attention requires a fully mapped span",
            ));
        }
        if let Position::Host(position) = position {
            let read_end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
                field: "attention context length",
            })?;
            if read_end > cache.mapped_tokens() {
                return Err(BackendError::PositionOutOfBounds {
                    position,
                    max_context: cache.mapped_tokens(),
                });
            }
        }
        self.attention_decode(query, span.key(), span.value(), output, shape, position)
    }

    /// Reports whether verifier attention prepares rows for the following GEMV.
    fn verifier_attention_prepares_output(&self, _shape: AttentionShape) -> bool {
        false
    }
    /// Returns true when verifier attention admits this shape, KV dtype, and width.
    fn verify_attention_supported(
        &self,
        _shape: AttentionShape,
        _dtype: crate::KvCacheDtype,
        _positions: usize,
    ) -> bool {
        false
    }
    /// Returns the retained scratch allocation bound for verifier attention.
    ///
    /// The bound includes output preparation for one `(shape, positions)` pair,
    /// independent of existing allocations. It excludes KV buffers,
    /// activations, and map metadata.
    fn verify_attention_scratch_bytes(
        &self,
        shape: AttentionShape,
        dtype: crate::KvCacheDtype,
        positions: usize,
    ) -> Result<usize, BackendError> {
        validate_verify_attention_admission(shape, positions)?;
        if !self.verify_attention_supported(shape, dtype, positions) {
            return Err(BackendError::operation(
                "plan verifier attention",
                "the backend does not support verifier attention for this KV dtype",
            ));
        }
        Ok(0)
    }
    /// Prepares verifier attention scratch before the admitted block runs.
    ///
    /// A prepared dispatch does not allocate scratch for the admitted
    /// `(shape, positions)` pair.
    fn prepare_verify_attention(
        &mut self,
        shape: AttentionShape,
        dtype: crate::KvCacheDtype,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.verify_attention_scratch_bytes(shape, dtype, positions)
            .map(|_| ())
    }
    /// Attends position-major queries at consecutive decode positions.
    #[allow(clippy::too_many_arguments)]
    fn verify_attention(
        &mut self,
        _query: &Self::Buffer,
        _key_cache: &Self::Buffer,
        _value_cache: &Self::Buffer,
        _output: &mut Self::Buffer,
        _shape: AttentionShape,
        _start_position: usize,
        _positions: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "run verifier attention",
            "the backend does not support batched verification",
        ))
    }
    /// Attends verifier queries over ordered immutable KV spans.
    #[allow(clippy::too_many_arguments)]
    fn verify_attention_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        positions: usize,
    ) -> Result<(), BackendError> {
        let spans = cache.spans();
        if spans.len() != 1 {
            return Err(unsupported_kv_layout(
                "verifier attention delegation requires one contiguous span",
            ));
        }
        let span = &spans[0];
        if span.logical_start() != 0 || span.capacity_token_count() != shape.max_context() {
            return Err(unsupported_kv_layout(
                "verifier attention delegation requires a matching span capacity",
            ));
        }
        if positions == 0 {
            return Err(BackendError::Zero {
                field: "verifier attention positions",
            });
        }
        let read_end = start_position
            .checked_add(positions)
            .ok_or(BackendError::SizeOverflow {
                field: "verifier attention end position",
            })?;
        if read_end > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position: read_end - 1,
                max_context: cache.mapped_tokens(),
            });
        }
        self.verify_attention(
            query,
            span.key(),
            span.value(),
            output,
            shape,
            start_position,
            positions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill(
        &mut self,
        query: &Self::Buffer,
        key_cache: &Self::Buffer,
        value_cache: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError>;
    /// Attends causal prefill rows over ordered immutable KV spans.
    ///
    /// Query and output hold at least `tokens * shape.query_elements()` elements.
    /// Elements beyond those active ranges remain unchanged.
    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        if tokens == 0 {
            return Err(BackendError::Zero {
                field: "prefill attention tokens",
            });
        }
        let spans = cache.spans();
        if spans.len() != 1 {
            return Err(unsupported_kv_layout(
                "prefill attention delegation requires one contiguous span",
            ));
        }
        let span = &spans[0];
        if span.logical_start() != 0 || span.capacity_token_count() != shape.max_context() {
            return Err(unsupported_kv_layout(
                "prefill attention delegation requires a matching span capacity",
            ));
        }
        let read_end = start_position
            .checked_add(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "prefill attention end position",
            })?;
        if read_end > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position: read_end - 1,
                max_context: cache.mapped_tokens(),
            });
        }
        self.attention_prefill(
            query,
            span.key(),
            span.value(),
            output,
            shape,
            start_position,
            tokens,
        )
    }

    fn embed_gather(
        &mut self,
        table: &Self::Buffer,
        row: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError>;
    fn embed_gather_batch(
        &mut self,
        table: &Self::Buffer,
        rows: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError>;
    fn copy_f32_row(
        &mut self,
        input: &Self::Buffer,
        row: usize,
        columns: usize,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError>;
    /// Copies an exact FP32 vector into one matrix row.
    fn write_f32_row(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        row: usize,
        columns: usize,
    ) -> Result<(), BackendError>;
    /// Writes the lowest index with the largest finite value.
    ///
    /// The input contains between one and `u32::MAX` FP32 elements. The output
    /// contains one `u32`. A row without finite values writes `u32::MAX`.
    fn argmax(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError>;
    /// Writes [`Backend::argmax`] of each input row to one `u32` per row.
    ///
    /// Writes begin at `output_offset` u32 words into `output`; `output` holds
    /// at least `output_offset + input.rows()` entries; words outside that
    /// range are unchanged.
    /// The default is [`fallback::argmax_rows`].
    fn argmax_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        fallback::argmax_rows(self, input, output, output_offset)
    }

    /// Samples one token per row under `leone-sampler-2` for device-eligible samplers.
    ///
    /// Row `r` writes its token at u32 entry `output_offset + 2 * r` and status at `output_offset + 2 * r + 1`.
    /// Writes begin at `output_offset` u32 words into `output`; `output` holds at least
    /// `output_offset + 2 * rows.len()` entries; words outside that range are unchanged.
    /// All policies must pass [`crate::device_eligible`] and sampler validation before execution.
    /// Uniforms use the host selection comparison, including values outside `[0, 1)`.
    /// `NoFiniteLogit` denotes [`crate::SamplerError::AllNaN`]. `Host` requests host sampling.
    /// Both statuses write token zero. Backend implementations document their `Host` conditions.
    fn sample_rows(
        &mut self,
        logits: Rows<'_, Self::Buffer>,
        rows: &[SampleRow<'_>],
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        fallback::sample_rows(self, logits, rows, output, output_offset)
    }

    /// Writes the `sha256-tree-4k-1` digest of each logit row.
    ///
    /// Row r's 32 digest bytes occupy eight `u32` entries at
    /// `output_offset + 8 * r`, little-endian within each entry.
    /// The digest equals [`fallback::logit_digest`] on the row's FP32 bits.
    /// Writes begin at `output_offset` u32 words into `output`; `output` holds
    /// at least `output_offset + 8 * logits.rows()` entries; words outside that
    /// range are unchanged.
    /// The default is [`fallback::logit_digest_rows`].
    fn logit_digest_rows(
        &mut self,
        logits: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        fallback::logit_digest_rows(self, logits, output, output_offset)
    }

    fn synchronize(&mut self) -> Result<(), BackendError>;

    /// Returns true when the backend can capture and replay one decode graph.
    fn decode_graph_supported(&self) -> bool {
        false
    }

    /// Starts stream capture for one decode graph.
    fn begin_decode_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "begin decode graph",
            "decode graphs are not supported",
        ))
    }

    /// Finishes capture and replaces the backend's current decode graph.
    fn end_decode_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "end decode graph",
            "decode graphs are not supported",
        ))
    }

    /// Launches the backend's current decode graph once.
    fn replay_decode_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "replay decode graph",
            "decode graphs are not supported",
        ))
    }

    /// Retires the current decode graph and any graph-owned KV descriptors.
    ///
    /// The backend fences the stream before releasing graph resources. A
    /// runtime calls this when a session is discarded, hibernated, or
    /// cancelled. The default implementation has no graph state.
    fn drop_decode_graph(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    /// Increments one device `u32` scalar in stream order.
    fn increment_u32(&mut self, buffer: &mut Self::Buffer) -> Result<(), BackendError> {
        let mut value = [0_u32];
        self.read_u32(buffer, &mut value)?;
        value[0] = value[0].checked_add(1).ok_or(BackendError::SizeOverflow {
            field: "device position",
        })?;
        self.write_u32(buffer, &value)
    }

    /// Starts optional decode profiling with storage for `operations` boundaries.
    fn begin_decode_profile(&mut self, _operations: usize) -> Result<(), BackendError> {
        Ok(())
    }

    /// Marks the operation that follows this stream boundary.
    fn profile_decode_op(&mut self, _op: DecodeOp) -> Result<(), BackendError> {
        Ok(())
    }

    /// Finishes optional decode profiling and returns backend measurements.
    fn end_decode_profile(
        &mut self,
        _steps: usize,
        _wall_duration: Duration,
    ) -> Result<Option<DecodeProfile>, BackendError> {
        Ok(None)
    }
}

fn nonzero(field: &'static str, value: usize) -> Result<(), BackendError> {
    if value == 0 {
        Err(BackendError::Zero { field })
    } else {
        Ok(())
    }
}

fn divisible(field: &'static str, value: usize, divisor: usize) -> Result<(), BackendError> {
    if value.is_multiple_of(divisor) {
        Ok(())
    } else {
        Err(BackendError::NotDivisible {
            field,
            value,
            divisor,
        })
    }
}

pub(crate) fn validate_positive(field: &'static str, value: f32) -> Result<(), BackendError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(BackendError::InvalidPositiveFloat { field, value })
    }
}

pub(crate) fn at_least_len(
    name: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), BackendError> {
    if actual < expected {
        Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        })
    } else {
        Ok(())
    }
}

pub(crate) fn exact_len(
    name: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), BackendError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        })
    }
}

#[cfg(test)]
mod tests;
