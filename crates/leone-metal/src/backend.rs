use crate::ffi::{Context, CopyRegion, DeviceInfo, DispatchArgs};
use crate::ops::*;
use crate::{DispatchLatencyProfile, DispatchLatencyProfileHandle, SHADER_SOURCE};
use leone::backend::{
    BlockAttentionInputs, BlockAttentionShape, DecodeRows, DenseProjection, DraftExecutionPlan,
    DraftExecutionSpec, DraftRotaryBatch, F32RowCopy, HeadDirection, HeadLayout, HeadNormRopeShape,
    KvAppendRows, MemoryAllocation, MemoryTracker, MemoryTrackerRoot, MropePosition,
    PrefillNumerics, QueryGateShape, RecurrentGateInputs, RecurrentRowInputs, RecurrentRows,
    RecurrentSlabLayout, RowPositions, RowWorkspacePlan, Rows, RowsMut, UntrackedMemory,
};
use leone::MemoryReservation;
use leone::{
    AttentionDecodeRow, AttentionShape, Backend, BackendError, BackendMemoryObservation,
    BufferLayout, BufferSnapshot, BufferStorage, CausalConvShape, DecodeOp, DecodeProfile,
    Determinism, GatedDeltaShape, GatedDeltaStep, KvReadSpan, KvReadView, KvWriteSpan,
    MemoryAccounting, MemoryBudget, MemoryCapacity, MemoryClass, MemoryTopology, ModelArchitecture,
    Position, PrefillMethod, PrefillPlan, PrefillWorkspace, QuantFormat, QuantMatrix, RopePairing,
    RopeShape, VectorShape,
};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::CString;
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

mod batch_decode;
mod batch_gather;
mod batch_tiles;
mod draft;
mod hybrid;
mod kv_rows;
mod launch_attention;
mod launch_embedding;
mod launch_gemv;
mod launch_kv;
mod launch_norm;
mod launch_qk;
mod memory_observation;
mod position_ring;
mod prefill;
mod rows;
mod span;
mod storage;

pub use batch_decode::*;
use batch_gather::*;
use launch_gemv::*;
use launch_norm::*;
use prefill::*;
use span::*;
pub use storage::*;

const MAX_DIRECT_KV_SPANS: usize = 4;
const SPAN_DESCRIPTOR_WORDS: usize = 3;
const REDUCTION_LANES: usize = 256;
const MAX_KV_COPY_REGIONS: usize = 65_536;
const ATTENTION_TILE_TOKENS: usize = 32;
const ATTENTION_MAX_HEAD_DIM: usize = 128;
const DECODE_EQUIVALENT_MAX_HEAD_DIM: usize = 256;
const ATTENTION_MAX_BATCH_ROWS: usize = 1_024;
const RESEARCH_BATCH_SIZE: usize = 8;
const HYBRID_BATCH_SIZE: usize = 8;
const PRODUCTION_BATCH_SIZE: usize = 1;
const PREFILL_MATRIX_ROW_TILE: usize = 32;
const PREFILL_MATRIX_K_TILE: usize = 32;
const PREFILL_MATRIX_THREADS: usize = 128;
const PREFILL_MATRIX_SHORT_CHUNK: usize = 16;

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Reports the limits and current allocation state of one Metal device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub max_buffer_length: u64,
    pub recommended_working_set: u64,
    pub current_allocated: u64,
    pub supports_simdgroup_matrix: bool,
}

/// Identifies the active Metal device and shader compilation inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalDeviceMetadata {
    pub registry_id: u64,
    pub device_name: String,
    pub architecture_name: String,
    pub os_version: String,
    pub compiler_version: Option<String>,
    pub shader_source_hash: String,
    pub fast_math_enabled: bool,
}

impl From<DeviceInfo> for MetalDeviceInfo {
    fn from(info: DeviceInfo) -> Self {
        Self {
            max_buffer_length: info.max_buffer_length,
            recommended_working_set: info.recommended_working_set,
            current_allocated: info.current_allocated,
            supports_simdgroup_matrix: info.supports_simdgroup_matrix != 0,
        }
    }
}

/// The native Apple-silicon implementation of the backend contract.
pub struct MetalBackend {
    context: Context,
    device: MetalDeviceInfo,
    owner: u64,
    memory: MemoryTracker,
    rope_frequencies: Option<MetalBuffer>,
    rope_pairing: RopePairing,
    attention_batch_stats: MetalAttentionBatchStats,
    attention_rows_stats: MetalAttentionRowsStats,
    batch_kv_gathers: Vec<RetainedKvGather>,
    attention_path: MetalAttentionPath,
    attention_batch_capacity: NonZeroUsize,
    dense_verify_supported: bool,
    attention_workspaces: Vec<BatchAttentionWorkspace>,
    batch_prefix_gathers: Vec<BatchAttentionGather>,
    prepared_batches: VecDeque<PreparedBatchAttention>,
    prefill_numerics: PrefillNumerics,
    span_scratch: Rc<RefCell<SpanScratch>>,
    span_scratch_lease: Weak<SpanScratchLease>,
    hybrid_status: Option<MetalBuffer>,
    row_workspace: Option<MetalBuffer>,
    position_ring: Option<position_ring::PositionRing>,
}

impl fmt::Debug for MetalBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MetalBackend")
            .field("device", &self.device)
            .field("memory", &self.memory.snapshot())
            .finish()
    }
}

impl MetalBackend {
    /// Enables host-observed latency measurements for serialized dispatches.
    ///
    /// Disabled by default. Enabled dispatches, intact sequences, and buffer
    /// copies wait for completion. Samples include encoding, submission, GPU
    /// execution, and waiting. They are not GPU timers and change overlap.
    /// The disabled path adds no synchronization or allocation.
    ///
    /// Enabling drains preceding work before the first timed call. Drain errors
    /// propagate through that call. Toggling preserves accumulated entries.
    /// Uploads and readbacks use CPU copies and remain outside the profile.
    pub fn set_dispatch_latency_profile(&mut self, enabled: bool) {
        self.context.set_dispatch_latency_profile(enabled);
    }

    /// Returns completed dispatch latency entries and resets their totals.
    ///
    /// This does not synchronize or change whether profiling is enabled.
    /// See [`DispatchLatencyProfile`] for sequence counts and coverage.
    pub fn take_dispatch_latency_profile(&mut self) -> DispatchLatencyProfile {
        self.context.take_dispatch_latency_profile()
    }

    /// Returns a shared profile handle for use after moving this backend into a runtime.
    pub fn dispatch_latency_profile_handle(&self) -> DispatchLatencyProfileHandle {
        self.context.dispatch_latency_profile_handle()
    }

    /// Opens the default Apple GPU and compiles the checked Leone shader.
    pub fn new() -> Result<Self, BackendError> {
        Self::with_memory_budget(MemoryBudget::Unlimited)
    }

    /// Opens the default Apple GPU with an owned allocation budget.
    pub fn with_memory_budget(budget: MemoryBudget) -> Result<Self, BackendError> {
        let source = CString::new(SHADER_SOURCE)
            .map_err(|error| BackendError::operation("prepare Metal shader", error))?;
        let (context, device) = Context::new(&source)
            .map_err(|error| BackendError::operation("initialize Metal", error))?;
        let owner = next_backend_id()?;
        Ok(Self {
            context,
            device: device.into(),
            owner,
            memory: MemoryTracker::new(budget),
            rope_frequencies: None,
            rope_pairing: RopePairing::HalfSplit,
            attention_batch_stats: MetalAttentionBatchStats::default(),
            attention_rows_stats: MetalAttentionRowsStats::default(),
            batch_kv_gathers: Vec::new(),
            attention_path: MetalAttentionPath::PerRow,
            attention_batch_capacity: NonZeroUsize::new(PRODUCTION_BATCH_SIZE)
                .expect("production batch size is nonzero"),
            dense_verify_supported: false,
            attention_workspaces: Vec::new(),
            batch_prefix_gathers: Vec::new(),
            prepared_batches: VecDeque::new(),
            prefill_numerics: PrefillNumerics::BackendPreferred,
            span_scratch: Rc::default(),
            span_scratch_lease: Weak::new(),
            hybrid_status: None,
            row_workspace: None,
            position_ring: None,
        })
    }

    /// Selects the explicit batch attention path used by subsequent prepares.
    pub fn set_attention_path(&mut self, path: MetalAttentionPath) {
        if self.attention_path != path {
            self.clear_batch_attention_resources();
            self.attention_path = path;
        }
    }

    /// Returns the configured batch attention path.
    pub const fn attention_path(&self) -> MetalAttentionPath {
        self.attention_path
    }

    /// Enables the bounded dense verifier path used by the research driver.
    ///
    /// The research driver uses this path with speculative decode disabled.
    /// Model configuration preserves this explicit opt-in.
    pub fn set_research_batch_size(&mut self) {
        self.attention_batch_capacity =
            NonZeroUsize::new(RESEARCH_BATCH_SIZE).expect("research batch size is nonzero");
        self.dense_verify_supported = true;
    }

    /// Returns batched decode dispatch counts since backend construction.
    pub const fn attention_batch_stats(&self) -> MetalAttentionBatchStats {
        self.attention_batch_stats
    }

    /// Returns native multirow decode counts since backend construction.
    pub const fn attention_rows_stats(&self) -> MetalAttentionRowsStats {
        self.attention_rows_stats
    }

    fn record_attention_rows(&mut self, native_rows: usize) {
        if native_rows < 2 {
            return;
        }
        self.attention_rows_stats.dispatches =
            self.attention_rows_stats.dispatches.saturating_add(1);
        self.attention_rows_stats.rows = self.attention_rows_stats.rows.saturating_add(native_rows);
    }

    /// Returns device limits captured during backend initialization.
    pub const fn device_info(&self) -> MetalDeviceInfo {
        self.device
    }

    /// Reads the current native allocation size and device limits.
    ///
    /// This observation uses no cached fallback.
    pub fn observed_device_info(&self) -> Result<MetalDeviceInfo, BackendError> {
        self.context
            .device_info()
            .map(Into::into)
            .map_err(|error| BackendError::operation("observe Metal device memory", error))
    }

    /// Returns device identity and the shader source hash used at startup.
    pub fn device_metadata(&self) -> Result<MetalDeviceMetadata, BackendError> {
        let metadata = self
            .context
            .device_metadata()
            .map_err(|error| BackendError::operation("read Metal metadata", error))?;
        Ok(MetalDeviceMetadata {
            registry_id: metadata.registry_id,
            device_name: metadata_text(&metadata.device_name, "Metal device name")?,
            architecture_name: metadata_text(
                &metadata.architecture_name,
                "Metal architecture name",
            )?,
            os_version: metadata_text(&metadata.os_version, "Metal OS version")?,
            compiler_version: metadata_optional_text(
                &metadata.compiler_version,
                "Metal compiler version",
            )?,
            shader_source_hash: metadata_text(
                &metadata.shader_source_hash,
                "Metal shader source hash",
            )?,
            fast_math_enabled: metadata.fast_math_enabled != 0,
        })
    }

    fn check_owner(
        &self,
        buffer: &MetalBuffer,
        operation: &'static str,
    ) -> Result<(), BackendError> {
        if buffer.owner != self.owner {
            return Err(BackendError::operation(
                operation,
                "Metal buffer belongs to another backend",
            ));
        }
        Ok(())
    }

    fn check_dispatch_owners(&self, buffers: &[Option<&MetalBuffer>]) -> Result<(), BackendError> {
        for buffer in buffers.iter().flatten() {
            self.check_owner(buffer, "dispatch Metal kernel")?;
        }
        Ok(())
    }

    fn dispatch(
        &self,
        args: DispatchArgs,
        buffers: [Option<&MetalBuffer>; 12],
    ) -> Result<(), BackendError> {
        self.check_dispatch_owners(&buffers)?;
        let handles = buffers.map(|buffer| buffer.map(|buffer| buffer.handle.as_ref()));
        self.context
            .dispatch(&args, &handles)
            .map_err(|error| BackendError::operation("dispatch Metal kernel", error))
    }

    fn dispatch_sequence<const N: usize>(
        &self,
        commands: &[(DispatchArgs, [Option<&MetalBuffer>; 12]); N],
    ) -> Result<(), BackendError> {
        if commands.is_empty() {
            return Err(BackendError::operation(
                "dispatch Metal kernel sequence",
                "the sequence has no commands",
            ));
        }
        for (_, buffers) in commands {
            self.check_dispatch_owners(buffers)?;
        }
        let args = commands.map(|(args, _)| args);
        let buffers = commands
            .map(|(_, buffers)| buffers.map(|buffer| buffer.map(|buffer| buffer.handle.as_ref())));
        self.context
            .dispatch_sequence(&args, &buffers)
            .map_err(|error| BackendError::operation("dispatch Metal kernel sequence", error))
    }

    fn dispatch_span(
        &self,
        args: DispatchArgs,
        buffers: [Option<&MetalBuffer>; 13],
    ) -> Result<(), BackendError> {
        self.check_dispatch_owners(&buffers)?;
        let handles = buffers.map(|buffer| buffer.map(|buffer| buffer.handle.as_ref()));
        self.context
            .dispatch(&args, &handles)
            .map_err(|error| BackendError::operation("dispatch Metal span kernel", error))
    }

    fn args(op: u32, threads: usize) -> Result<DispatchArgs, BackendError> {
        Ok(DispatchArgs {
            op,
            threads: as_u32("Metal dispatch threads", threads)?,
            ..DispatchArgs::default()
        })
    }

    fn checked_position(
        &mut self,
        position: Position<'_, MetalBuffer>,
    ) -> Result<usize, BackendError> {
        self.resolve_position(position)
    }
}

impl Backend for MetalBackend {
    type Buffer = MetalBuffer;

    fn name(&self) -> &'static str {
        "metal"
    }

    fn memory_topology(&self) -> MemoryTopology {
        MemoryTopology::Unified
    }

    fn validate_buffer_owner(&self, buffer: &Self::Buffer) -> Result<(), BackendError> {
        self.check_owner(buffer, "validate buffer owner")
            .map_err(|_| {
                BackendError::operation(
                    "validate buffer owner",
                    "buffer belongs to another backend",
                )
            })
    }

    fn determinism(&self) -> Determinism {
        Determinism::FixedOrder
    }

    fn max_batch_size(&self) -> NonZeroUsize {
        self.attention_batch_capacity
    }

    fn configure_model(&mut self, architecture: ModelArchitecture) {
        let capacity = match architecture {
            ModelArchitecture::Qwen35 => HYBRID_BATCH_SIZE,
            ModelArchitecture::Qwen3 | ModelArchitecture::Llama if self.dense_verify_supported => {
                RESEARCH_BATCH_SIZE
            }
            ModelArchitecture::Qwen3 | ModelArchitecture::Llama => PRODUCTION_BATCH_SIZE,
        };
        self.attention_batch_capacity =
            NonZeroUsize::new(capacity).expect("model batch size is nonzero");
    }

    fn prefill_method(&self) -> PrefillMethod {
        PrefillMethod::ChunkedGpu
    }

    fn hybrid_prefill_supported(&self) -> bool {
        true
    }

    fn draft_primitives_supported(&self) -> bool {
        true
    }

    fn prepare_draft_execution(
        &mut self,
        spec: DraftExecutionSpec,
    ) -> Result<DraftExecutionPlan<Self::Buffer>, BackendError> {
        draft::prepare(self, spec)
    }

    fn dense_project(
        &mut self,
        plan: &DraftExecutionPlan<Self::Buffer>,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: DenseProjection,
    ) -> Result<(), BackendError> {
        draft::dense_project(self, plan, weights, input, output, shape)
    }

    fn draft_rope(
        &mut self,
        values: &mut Self::Buffer,
        plan: &DraftExecutionPlan<Self::Buffer>,
        batch: DraftRotaryBatch,
    ) -> Result<(), BackendError> {
        draft::rotary(self, values, plan, batch)
    }

    fn copy_f32_rows(
        &mut self,
        source: &Self::Buffer,
        destination: &mut Self::Buffer,
        copy: F32RowCopy,
    ) -> Result<(), BackendError> {
        draft::copy_rows(self, source, destination, copy)
    }

    fn block_attention(
        &mut self,
        plan: &DraftExecutionPlan<Self::Buffer>,
        input: BlockAttentionInputs<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: BlockAttentionShape,
    ) -> Result<(), BackendError> {
        draft::block_attention(self, plan, input, output, shape)
    }

    fn quantized_gemv_supported(&self, format: QuantFormat) -> bool {
        matches!(
            format,
            QuantFormat::Q4K | QuantFormat::Q6K | QuantFormat::Q8Zero
        )
    }

    fn quantized_embedding_supported(&self, format: QuantFormat) -> bool {
        matches!(
            format,
            QuantFormat::Q4K | QuantFormat::Q6K | QuantFormat::Q8Zero
        )
    }

    fn hybrid_attention_supported(
        &self,
        shape: AttentionShape,
        dtype: leone::KvCacheDtype,
    ) -> bool {
        let maximum = if self.attention_path.uses_native_kernel() {
            ATTENTION_MAX_HEAD_DIM
        } else {
            DECODE_EQUIVALENT_MAX_HEAD_DIM
        };
        dtype == leone::KvCacheDtype::F16
            && shape.head_dim() <= maximum
            && shape
                .query_elements()
                .is_ok_and(|count| u32::try_from(count).is_ok())
            && shape
                .cache_elements()
                .is_ok_and(|count| u32::try_from(count).is_ok())
    }

    fn recurrent_supported(&self) -> bool {
        true
    }

    fn recurrent_transition_scratch_bytes(&self) -> Result<usize, BackendError> {
        Ok(std::mem::size_of::<u32>())
    }

    fn prepare_recurrent_transitions(&mut self) -> Result<(), BackendError> {
        hybrid::prepare_status(self)
    }

    fn hybrid_activation_supported(&self) -> bool {
        true
    }

    fn split_query_gate(
        &mut self,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        gate: &mut Self::Buffer,
        shape: QueryGateShape,
    ) -> Result<(), BackendError> {
        hybrid::split_query_gate(self, input, query, gate, shape)
    }

    fn sigmoid_gate(
        &mut self,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
    ) -> Result<(), BackendError> {
        hybrid::sigmoid_gate(self, input, gate, output, shape)
    }

    fn head_norm_rope(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: HeadNormRopeShape,
        position: MropePosition<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        hybrid::head_norm_rope(self, input, weights, output, shape, position)
    }

    fn unpack_recurrent_qkv(
        &mut self,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        key: &mut Self::Buffer,
        value: &mut Self::Buffer,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        hybrid::unpack_recurrent_qkv(self, input, query, key, value, layout)
    }

    fn reorder_recurrent_values(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        layout: HeadLayout,
        direction: HeadDirection,
    ) -> Result<(), BackendError> {
        hybrid::reorder_recurrent_values(self, input, output, layout, direction)
    }

    fn recurrent_gates(
        &mut self,
        inputs: RecurrentGateInputs<'_, Self::Buffer>,
        log_decay: &mut Self::Buffer,
        beta: &mut Self::Buffer,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        hybrid::recurrent_gates(self, inputs, log_decay, beta, layout)
    }

    fn gated_rms_norm(
        &mut self,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        weights: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        hybrid::gated_rms_norm(self, input, gate, weights, output, shape, epsilon)
    }

    fn row_workspace_bytes(&self, plan: RowWorkspacePlan) -> Result<usize, BackendError> {
        BufferLayout::f32(rows::row_workspace_elements(plan)?)?
            .bytes()
            .checked_add(BufferLayout::u32(1)?.bytes())
            .and_then(|bytes| bytes.checked_add(position_ring::BYTES))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal row workspace bytes",
            })
    }

    fn prepare_row_workspace(&mut self, plan: RowWorkspacePlan) -> Result<(), BackendError> {
        let elements = rows::row_workspace_elements(plan)?;
        rows::ensure_row_workspace(self, elements)?;
        if self.position_ring.is_none() {
            self.position_ring = Some(position_ring::PositionRing::new(self)?);
        }
        hybrid::prepare_status(self)
    }

    fn recurrent_rows(
        &mut self,
        inputs: RecurrentRowInputs<'_, Self::Buffer>,
        sequences: &mut [RecurrentRows<'_, Self::Buffer>],
        output: RowsMut<'_, Self::Buffer>,
        slab: RecurrentSlabLayout,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        rows::recurrent_rows(self, inputs, sequences, output, slab, layout)
    }

    fn attention_decode_rows(
        &mut self,
        batch: DecodeRows<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        rows::attention_decode_rows(self, batch)
    }

    fn head_norm_rope_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weights: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        shape: HeadNormRopeShape,
        positions: RowPositions<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        rows::head_norm_rope_rows(self, input, weights, output, shape, positions)
    }

    fn rms_norm_rows_q8(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weight: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        rows::rms_norm_rows(self, input, weight, output, epsilon)
    }

    fn argmax_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        rows::argmax_rows(self, input, output, output_offset)
    }

    fn recurrent_gated_delta(
        &mut self,
        step: GatedDeltaStep<'_, Self::Buffer>,
        state: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: GatedDeltaShape,
    ) -> Result<(), BackendError> {
        hybrid::gated_delta(self, step, None, state, output, shape)
    }

    fn recurrent_gated_delta_into(
        &mut self,
        step: GatedDeltaStep<'_, Self::Buffer>,
        previous: &Self::Buffer,
        next: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: GatedDeltaShape,
    ) -> Result<(), BackendError> {
        hybrid::gated_delta(self, step, Some(previous), next, output, shape)
    }

    fn causal_conv_silu(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        history: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: CausalConvShape,
    ) -> Result<(), BackendError> {
        hybrid::causal_conv(self, input, weights, None, history, output, shape)
    }

    fn causal_conv_silu_into(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        previous: &Self::Buffer,
        next: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: CausalConvShape,
    ) -> Result<(), BackendError> {
        hybrid::causal_conv(self, input, weights, Some(previous), next, output, shape)
    }

    fn decode_equivalent_prefill_supported(&self) -> bool {
        true
    }

    fn memory_accounting(&self) -> MemoryAccounting {
        self.memory.snapshot().with_untracked(UntrackedMemory {
            execution_streams: 1,
            ..UntrackedMemory::default()
        })
    }

    fn allocation_context(&mut self) -> Result<&mut leone::AllocationContext, BackendError> {
        Ok(self.memory.allocation_context())
    }

    fn device_to_host_transfers(&self) -> u64 {
        self.memory.device_to_host_transfers()
    }

    fn observe_memory(&self) -> BackendMemoryObservation {
        memory_observation::assemble(
            self.memory_accounting(),
            self.observed_device_info(),
            crate::host_memory_snapshot(),
        )
    }

    fn memory_tracker_root(&self) -> MemoryTrackerRoot {
        self.memory.root()
    }

    fn classify_buffer(
        &mut self,
        buffer: &Self::Buffer,
        class: MemoryClass,
    ) -> Result<(), BackendError> {
        self.check_owner(buffer, "classify Metal buffer")?;
        buffer.allocation.reclassify(class);
        Ok(())
    }

    fn set_memory_tracker(&mut self, tracker: MemoryTracker) -> Result<(), BackendError> {
        self.memory.replace_if_empty(tracker)?;
        Ok(())
    }

    fn set_memory_budget(&mut self, budget: MemoryBudget) -> Result<(), BackendError> {
        self.memory.set_budget(budget)?;
        Ok(())
    }

    fn allocate_classified(
        &mut self,
        layout: BufferLayout,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        self.allocate_inner(layout, class)
    }

    fn memory_capacity(&mut self) -> Result<MemoryCapacity, BackendError> {
        if let Ok(observed) = self.context.device_info() {
            self.device = observed.into();
        }
        if self.device.recommended_working_set == 0 {
            return Ok(MemoryCapacity::Unbounded);
        }
        let tracked = self.memory.snapshot().live_bytes;
        Ok(MemoryCapacity::Limited {
            available_bytes: self
                .device
                .recommended_working_set
                .saturating_sub(self.device.current_allocated.max(tracked)),
            total_bytes: self.device.recommended_working_set,
        })
    }

    fn upload(&mut self, layout: BufferLayout, bytes: &[u8]) -> Result<Self::Buffer, BackendError> {
        if bytes.len() != layout.bytes() {
            return Err(BackendError::SizeMismatch {
                name: "uploaded bytes",
                expected: layout.bytes(),
                actual: bytes.len(),
            });
        }
        hybrid::finish_status(self)?;
        let buffer = self.allocate_classified(layout, MemoryClass::ModelWeight)?;
        buffer
            .handle
            .write(bytes)
            .map_err(|error| BackendError::operation("upload Metal buffer", error))?;
        Ok(buffer)
    }

    fn clone_buffer(&mut self, source: &Self::Buffer) -> Result<Self::Buffer, BackendError> {
        self.check_owner(source, "clone Metal buffer")?;
        let destination = self.allocate_classified(source.layout, source.allocation.class())?;
        self.context
            .copy(&source.handle, &destination.handle, source.layout.bytes())
            .map_err(|error| BackendError::operation("clone Metal buffer", error))?;
        Ok(destination)
    }

    fn buffer_layout(&self, buffer: &Self::Buffer) -> BufferLayout {
        buffer.layout
    }

    fn download_buffer(&mut self, source: &Self::Buffer) -> Result<BufferSnapshot, BackendError> {
        self.check_owner(source, "download Metal buffer")?;
        hybrid::finish_status(self)?;
        let bytes = Self::download_bytes(source)?;
        let snapshot = BufferSnapshot::new(source.layout, bytes)?;
        self.memory.record_device_to_host_transfer();
        Ok(snapshot)
    }

    fn restore_buffer_classified(
        &mut self,
        source: &BufferSnapshot,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        hybrid::finish_status(self)?;
        let buffer = self.allocate_classified(source.layout(), class)?;
        buffer
            .handle
            .write(source.bytes())
            .map_err(|error| BackendError::operation("restore Metal buffer", error))?;
        Ok(buffer)
    }

    fn configure_rope(
        &mut self,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        pairing: RopePairing,
    ) -> Result<(), BackendError> {
        let inverse = build_rope_frequencies(head_dim, theta, frequency_factors)?;
        let buffer = self.upload_rope_frequencies(&inverse)?;
        self.rope_frequencies = Some(buffer);
        self.rope_pairing = pairing;
        Ok(())
    }

    fn prepare_rope(&mut self, _position: Position<'_, Self::Buffer>) -> Result<(), BackendError> {
        Ok(())
    }

    fn write_u32(&mut self, buffer: &mut Self::Buffer, values: &[u32]) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, BufferStorage::U32, "write u32")?;
        Self::check_elements(buffer, values.len(), "u32 write")?;
        hybrid::finish_status(self)?;
        buffer
            .handle
            .write(&Self::as_u32_bytes(values))
            .map_err(|error| BackendError::operation("write Metal u32", error))
    }

    fn read_u32(&mut self, buffer: &Self::Buffer, values: &mut [u32]) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, BufferStorage::U32, "read u32")?;
        Self::check_elements(buffer, values.len(), "u32 read")?;
        hybrid::finish_status(self)?;
        buffer
            .handle
            .read_u32(values)
            .map_err(|error| BackendError::operation("read Metal u32", error))?;
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_u32_at(
        &mut self,
        buffer: &Self::Buffer,
        offset: usize,
        values: &mut [u32],
    ) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, BufferStorage::U32, "read u32 at")?;
        let end = offset
            .checked_add(values.len())
            .ok_or(BackendError::SizeOverflow {
                field: "u32 read range",
            })?;
        if end > buffer.layout.elements() {
            return Err(BackendError::SizeMismatch {
                name: "u32 read range",
                expected: end,
                actual: buffer.layout.elements(),
            });
        }
        hybrid::finish_status(self)?;
        buffer
            .handle
            .read_u32_at(offset, values)
            .map_err(|error| BackendError::operation("read Metal u32 range", error))?;
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_f16(&mut self, buffer: &Self::Buffer, values: &mut [u16]) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, BufferStorage::F16, "read f16")?;
        Self::check_elements(buffer, values.len(), "f16 read")?;
        hybrid::finish_status(self)?;
        buffer
            .handle
            .read_f16(values)
            .map_err(|error| BackendError::operation("read Metal f16", error))?;
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_f32(&mut self, buffer: &Self::Buffer, values: &mut [f32]) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, BufferStorage::F32, "read f32")?;
        Self::check_elements(buffer, values.len(), "f32 read")?;
        hybrid::finish_status(self)?;
        buffer
            .handle
            .read_f32(values)
            .map_err(|error| BackendError::operation("read Metal f32", error))?;
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn prepare_prefill(&mut self, plan: PrefillPlan) -> Result<PrefillWorkspace, BackendError> {
        self.prefill_numerics = PrefillNumerics::BackendPreferred;
        let numerics = plan.numerics();
        if numerics == PrefillNumerics::DecodeEquivalent {
            Self::check_decode_equivalent_prefill_plan(plan)?;
        }
        let _ =
            plan.chunk_tokens()
                .checked_mul(plan.n_embd())
                .ok_or(BackendError::SizeOverflow {
                    field: "Metal prefill activation elements",
                })?;
        self.prefill_numerics = numerics;
        Ok(PrefillWorkspace::default())
    }

    fn prefill_gemm(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        let input_elements = batch_elements(tokens, shape.columns(), "prefill input elements")?;
        let output_elements = batch_elements(tokens, shape.rows(), "prefill output elements")?;
        let input = self.f32_prefix(input, input_elements, "prefill input")?;
        let mut output = self.f32_prefix(output, output_elements, "prefill output")?;
        let mode = self.prefill_gemm_mode();
        self.dispatch_prefill_gemm(
            weights,
            &input,
            &mut output,
            PrefillGemmDispatch {
                shape,
                tokens,
                mode,
            },
        )
    }

    fn verify_supported(&self) -> bool {
        self.dense_verify_supported
    }

    fn gemm_rows_scratch_bytes(
        &self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<usize, BackendError> {
        draft::verify_matrix(shape, positions)?;
        Ok(0)
    }

    fn prepare_gemm_rows(
        &mut self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        draft::verify_matrix(shape, positions)
    }

    fn verify_attention_scratch_bytes(
        &self,
        _shape: AttentionShape,
        _dtype: leone::KvCacheDtype,
        _positions: usize,
    ) -> Result<usize, BackendError> {
        Err(BackendError::operation(
            "plan verifier attention",
            "Metal span attention workspace is not prepared",
        ))
    }

    fn prepare_verify_attention(
        &mut self,
        _shape: AttentionShape,
        _dtype: leone::KvCacheDtype,
        _positions: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::operation(
            "prepare verifier attention",
            "Metal span attention workspace is not prepared",
        ))
    }

    fn gemm_rows(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        draft::verify_matrix(shape, positions)?;
        self.dispatch_prefill_gemm(
            weights,
            input,
            output,
            PrefillGemmDispatch {
                shape,
                tokens: positions,
                mode: PrefillGemmMode::Rows,
            },
        )
    }

    fn gemm_rows_residual(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        // The hybrid row engine runs this for decode rows in every batching mode.
        draft::verify_matrix(shape, positions)?;
        self.check_owner(residual, "research GEMV residual")?;
        Self::check_storage(residual, BufferStorage::F32, "research GEMV residual")?;
        let elements = batch_elements(positions, shape.rows(), "research GEMV outputs")?;
        Self::check_elements(residual, elements, "research GEMV residual")?;
        self.check_prefill_gemm_buffers(weights, input, output, shape, positions)?;
        let args = Self::gemv_args(shape, positions, true)?;
        self.dispatch(
            args,
            [
                Some(weights),
                Some(input),
                Some(output),
                Some(residual),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn gemv(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        check_gemv_buffers(weights, input, output, shape)?;
        let args = Self::gemv_args(shape, 1, false)?;
        self.dispatch(
            args,
            [
                Some(weights),
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn gemv_residual(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        Self::check_storage(residual, BufferStorage::F32, "GEMV residual")?;
        Self::check_elements(residual, shape.rows(), "GEMV residual")?;
        check_gemv_buffers(weights, input, output, shape)?;
        let args = Self::gemv_args(shape, 1, true)?;
        self.dispatch(
            args,
            [
                Some(weights),
                Some(input),
                Some(output),
                Some(residual),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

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
        check_gemv_buffers(query_weights, input, query, query_shape)?;
        check_gemv_buffers(key_weights, input, key, key_shape)?;
        check_gemv_buffers(value_weights, input, value, value_shape)?;
        let commands = [
            (
                Self::gemv_args(query_shape, 1, false)?,
                [
                    Some(query_weights),
                    Some(input),
                    Some(query),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
            (
                Self::gemv_args(key_shape, 1, false)?,
                [
                    Some(key_weights),
                    Some(input),
                    Some(key),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
            (
                Self::gemv_args(value_shape, 1, false)?,
                [
                    Some(value_weights),
                    Some(input),
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            ),
        ];
        self.dispatch_sequence(&commands)
    }

    fn rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        validate_positive("epsilon", epsilon)?;
        let elements = self.check_rms_buffers(input, weight, output, shape)?;
        let args = Self::rms_norm_args(shape, elements, epsilon)?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(weight),
                None,
            ],
        )
    }

    fn prefill_rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        let input = self.f32_prefix(input, shape.elements()?, "prefill RMSNorm input")?;
        let mut output = self.f32_prefix(output, shape.elements()?, "prefill RMSNorm output")?;
        self.rms_norm(&input, weight, &mut output, shape, epsilon)
    }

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
        if self.prefill_numerics != PrefillNumerics::DecodeEquivalent {
            self.prefill_rms_norm(input, weight, output, shape, epsilon)?;
            return self.rope(output, start_position, rope_shape, theta);
        }
        validate_positive("epsilon", epsilon)?;
        validate_positive("RoPE theta", theta)?;
        check_rope_position(start_position, rope_shape.tokens())?;
        Self::check_prefill_rms_rope_shape(shape, rope_shape)?;
        self.check_rope_shape(rope_shape)?;
        let elements = self.check_rms_buffers(input, weight, output, shape)?;
        let args = self.prefill_rms_rope_args(
            shape,
            rope_shape,
            elements,
            start_position,
            epsilon,
            theta,
        )?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                self.rope_binding(),
                Some(weight),
                None,
            ],
        )
    }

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
        validate_positive("epsilon", epsilon)?;
        validate_positive("RoPE theta", theta)?;
        let position = self.checked_position(position)?;
        check_rope_position(position, 1)?;
        let rope_shape = RopeShape::new(1, shape.rows(), shape.columns())?;
        self.check_rope_shape(rope_shape)?;
        let elements = self.check_rms_buffers(input, weight, output, shape)?;
        let args = self.rms_rope_args(shape, elements, position, epsilon, theta)?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                self.rope_binding(),
                Some(weight),
                None,
            ],
        )
    }

    fn rms_norm_residual(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        validate_positive("epsilon", epsilon)?;
        let elements = self.check_rms_residual_buffers(left, right, weight, output, shape)?;
        let args = Self::rms_args(OP_RMS_NORM_RESIDUAL, shape, elements, epsilon)?;
        self.dispatch(
            args,
            [
                None,
                Some(left),
                Some(output),
                Some(right),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(weight),
                None,
            ],
        )
    }

    fn rms_norm_residual_store(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        residual: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        validate_positive("epsilon", epsilon)?;
        let elements =
            self.check_rms_residual_store_buffers(left, right, weight, residual, output, shape)?;
        let args = Self::rms_args(OP_RMS_NORM_RESIDUAL_STORE, shape, elements, epsilon)?;
        self.dispatch(
            args,
            [
                None,
                Some(left),
                Some(output),
                Some(right),
                Some(residual),
                None,
                None,
                None,
                None,
                None,
                Some(weight),
                None,
            ],
        )
    }

    fn rope(
        &mut self,
        values: &mut Self::Buffer,
        position: usize,
        shape: RopeShape,
        theta: f32,
    ) -> Result<(), BackendError> {
        validate_positive("RoPE theta", theta)?;
        Self::check_storage(values, BufferStorage::F32, "RoPE values")?;
        self.check_rope_shape(shape)?;
        let elements = shape.elements()?;
        check_rope_position(position, shape.tokens())?;
        Self::check_elements(values, elements, "RoPE values")?;
        let args = self.rope_dispatch_args(shape, elements, position, theta)?;
        self.dispatch(
            args,
            [
                None,
                None,
                Some(values),
                None,
                None,
                None,
                None,
                None,
                None,
                self.rope_binding(),
                None,
                None,
            ],
        )
    }

    fn swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Self::check_storage(gate, BufferStorage::F32, "SwiGLU gate")?;
        Self::check_storage(up, BufferStorage::F32, "SwiGLU up")?;
        Self::check_storage(output, BufferStorage::F32, "SwiGLU output")?;
        Self::check_elements(up, gate.layout.elements(), "SwiGLU up")?;
        Self::check_elements(output, gate.layout.elements(), "SwiGLU output")?;
        let args = Self::args(OP_SWIGLU, gate.layout.elements())?;
        self.dispatch(
            args,
            [
                None,
                Some(gate),
                Some(output),
                Some(up),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn residual_add(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Self::check_storage(left, BufferStorage::F32, "residual left")?;
        Self::check_storage(right, BufferStorage::F32, "residual right")?;
        Self::check_storage(output, BufferStorage::F32, "residual output")?;
        Self::check_elements(right, left.layout.elements(), "residual right")?;
        Self::check_elements(output, left.layout.elements(), "residual output")?;
        let args = Self::args(OP_RESIDUAL_ADD, left.layout.elements())?;
        self.dispatch(
            args,
            [
                None,
                Some(left),
                Some(output),
                Some(right),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn kv_append(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let position = self.checked_position(position)?;
        check_context_position(position, shape.max_context())?;
        self.check_kv_buffers(key, value, key_cache, value_cache, shape)?;
        let projected = shape.projected_kv_elements()?;
        self.check_kv_inputs(key, value, projected, "KV key", "KV value")?;
        let args = Self::kv_append_args(shape, position)?;
        self.dispatch(
            args,
            [
                None,
                Some(key),
                None,
                Some(value),
                None,
                None,
                Some(key_cache),
                Some(value_cache),
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn kv_append_chunk(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(tokens, "KV chunk tokens")?;
        check_context_range(start_position, tokens, shape.max_context())?;
        self.check_kv_buffers(key, value, key_cache, value_cache, shape)?;
        let elements = batch_elements(tokens, shape.projected_kv_elements()?, "KV chunk elements")?;
        let key = self.f32_prefix(key, elements, "KV chunk key")?;
        let value = self.f32_prefix(value, elements, "KV chunk value")?;
        let args = Self::kv_append_chunk_args(shape, start_position, tokens, elements)?;
        self.dispatch(
            args,
            [
                None,
                Some(&key),
                None,
                Some(&value),
                None,
                None,
                Some(key_cache),
                Some(value_cache),
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn kv_append_span(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let position = self.checked_position(position)?;
        check_context_position(position, shape.max_context())?;
        let local_position = target.local_position(position)?;
        let physical_shape = shape.with_max_context(target.capacity_token_count())?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        self.check_owner(key_cache, "write Metal KV span")?;
        self.check_owner(value_cache, "write Metal KV span")?;
        self.kv_append(
            key,
            value,
            key_cache,
            value_cache,
            physical_shape,
            Position::Host(local_position),
        )
    }

    fn kv_append_chunk_span(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(tokens, "KV append tokens")?;
        check_context_range(start_position, tokens, shape.max_context())?;
        let local_range = target.local_range(start_position, tokens)?;
        let physical_shape = shape.with_max_context(target.capacity_token_count())?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        self.check_owner(key_cache, "write Metal KV span")?;
        self.check_owner(value_cache, "write Metal KV span")?;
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

    fn kv_append_rows(
        &mut self,
        batch: KvAppendRows<'_, '_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        kv_rows::kv_append_rows(self, batch)
    }

    fn prepare_kv_read_view(
        &mut self,
        cache: KvReadView<'_, Self::Buffer>,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        self.check_span_cache(&cache, shape)?;
        let native = rows::native_attention_shape(shape);
        if native || cache.spans().len() > MAX_DIRECT_KV_SPANS {
            // A prepared native view may gain spans and cross the direct limit.
            // Reserve its context once, before any attention calls.
            let capacity = if native {
                shape.max_context()
            } else {
                cache.mapped_tokens()
            };
            self.prepare_span_gather(&cache, shape, cache.mapped_tokens(), capacity)?;
        }
        let count = cache.spans().len().min(MAX_DIRECT_KV_SPANS);
        self.ensure_span_descriptor_capacity(count * SPAN_DESCRIPTOR_WORDS)?;
        rows::prepare_span_attention(self, shape)?;
        self.retain_span_scratch(cache);
        Ok(())
    }

    fn prepare_attention_decode_batch_spans(
        &mut self,
        rows: &[AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        let result = self.check_batch_attention_rows(rows).and_then(|groups| {
            let prepared = self.prepare_batch_attention_resources(rows, &groups)?;
            self.prepared_batches.try_reserve(1).map_err(|_| {
                BackendError::operation(
                    "prepare Metal batch attention",
                    "prepared batch queue allocation failed",
                )
            })?;
            self.prepared_batches.push_back(prepared);
            Ok(())
        });
        if result.is_err() {
            self.clear_batch_attention_resources();
        }
        result
    }

    fn attention_decode_batch_spans(
        &mut self,
        rows: &mut [AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        let shape_groups = match self.check_batch_attention_rows(rows) {
            Ok(groups) => groups,
            Err(error) => {
                self.clear_batch_attention_resources();
                return Err(error);
            }
        };
        let (groups, multi_row_groups) = if self.attention_path == MetalAttentionPath::PerRow {
            (0, 0)
        } else {
            self.batch_group_stats(rows, &shape_groups)?
        };
        let mut pending = std::mem::take(&mut self.prepared_batches);
        let mut prepared = match pending.pop_front() {
            Some(prepared) => prepared,
            None => {
                self.clear_batch_attention_resources();
                return Err(BackendError::operation(
                    "dispatch Metal batch attention",
                    "no prepared batch resources are available",
                ));
            }
        };
        std::mem::swap(&mut self.attention_workspaces, &mut prepared.workspaces);
        std::mem::swap(&mut self.batch_kv_gathers, &mut prepared.gathers);
        std::mem::swap(&mut self.batch_prefix_gathers, &mut prepared.prefix_gathers);
        let result = if self.attention_path == MetalAttentionPath::PerRow {
            self.dispatch_batch_per_row(rows)
        } else {
            let workspaces = std::mem::take(&mut self.attention_workspaces);
            let result = self.dispatch_batch_shape_groups(&workspaces, rows, &shape_groups);
            self.attention_workspaces = workspaces;
            result
        };
        std::mem::swap(&mut self.attention_workspaces, &mut prepared.workspaces);
        std::mem::swap(&mut self.batch_kv_gathers, &mut prepared.gathers);
        std::mem::swap(&mut self.batch_prefix_gathers, &mut prepared.prefix_gathers);
        if result.is_ok() {
            self.attention_batch_stats
                .record_dispatch(rows.len(), groups, multi_row_groups);
            self.prepared_batches = pending;
        } else {
            self.clear_batch_attention_resources();
        }
        result
    }

    fn attention_decode(
        &mut self,
        query: &Self::Buffer,
        key_cache: &Self::Buffer,
        value_cache: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let position = self.checked_position(position)?;
        self.attention_decode_contiguous(query, key_cache, value_cache, output, shape, position)
    }

    fn attention_decode_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let position = self.checked_position(position)?;
        check_context_position(position, shape.max_context())?;
        Self::check_span_mapped_context(&cache, position, 1, "Metal span attention context")?;
        Self::check_span_attention_io(query, output, shape, 1)?;
        self.dispatch_attention_decode_spans(query, cache, output, shape, position)
    }

    fn attention_prefill(
        &mut self,
        query: &Self::Buffer,
        key_cache: &Self::Buffer,
        value_cache: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        self.attention_prefill_contiguous(
            query,
            key_cache,
            value_cache,
            output,
            shape,
            start_position,
            tokens,
        )
    }

    fn attention_prefill_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(tokens, "prefill attention tokens")?;
        check_context_range(start_position, tokens, shape.max_context())?;
        Self::check_span_mapped_context(
            &cache,
            start_position,
            tokens,
            "Metal span prefill attention context",
        )?;
        let elements = batch_elements(
            tokens,
            shape.query_elements()?,
            "Metal span attention elements",
        )?;
        let query = self.f32_prefix(query, elements, "Metal span attention query")?;
        let mut output = self.f32_prefix(output, elements, "Metal span attention output")?;
        if self.prefill_numerics == PrefillNumerics::BackendPreferred
            && rows::native_attention_shape(shape)
        {
            return rows::attention_prefill_spans(
                self,
                &query,
                cache,
                &mut output,
                shape,
                start_position,
                tokens,
            );
        }
        self.dispatch_attention_prefill_spans(&query, cache, &output, shape, start_position, tokens)
    }

    fn verify_attention_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        positions: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(positions, "verifier attention positions")?;
        check_context_range(start_position, positions, shape.max_context())?;
        Self::check_span_mapped_context(
            &cache,
            start_position,
            positions,
            "Metal verifier attention context",
        )?;
        self.dispatch_attention_prefill_spans(
            query,
            cache,
            output,
            shape,
            start_position,
            positions,
        )
    }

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
        let shapes = self.check_verifier_parameters(
            query_shape,
            key_shape,
            attention_shape,
            start_position,
            positions,
            epsilon,
            theta,
        )?;
        self.check_verifier_qk_buffers(
            query,
            query_weight,
            query_output,
            shapes.query_batch,
            key,
            key_weight,
            key_output,
            shapes.key_batch,
        )?;
        Self::check_verifier_value(value, attention_shape, positions)?;
        let (key_cache, value_cache, local_start, physical_shape) =
            Self::verifier_cache_parts(target, attention_shape, start_position, positions)?;
        self.check_owner(key_cache, "write Metal verifier KV span")?;
        self.check_owner(value_cache, "write Metal verifier KV span")?;
        self.check_verifier_kv_buffers(
            key_output,
            value,
            key_cache,
            value_cache,
            physical_shape,
            local_start,
            positions,
        )?;

        self.run_verifier_qk_norm_rope(
            query,
            query_weight,
            query_output,
            key,
            key_weight,
            key_output,
            start_position,
            shapes,
            epsilon,
            theta,
        )?;
        self.kv_append_chunk(
            key_output,
            value,
            key_cache,
            value_cache,
            physical_shape,
            local_start,
            positions,
        )
    }

    fn embed_gather(
        &mut self,
        table: &Self::Buffer,
        row: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        self.check_embedding_buffers(table, row, output, shape)?;
        Self::check_elements(row, 1, "embedding row")?;
        Self::check_elements(output, shape.columns(), "embedding output")?;
        self.validate_embedding_rows(row, shape.rows())?;
        let mut args = Self::args(OP_EMBED_GATHER, shape.columns())?;
        Self::configure_quant_args(&mut args, shape)?;
        args.table_rows = as_u32("embedding rows", shape.rows())?;
        self.dispatch(
            args,
            [
                Some(table),
                None,
                Some(output),
                None,
                None,
                None,
                None,
                None,
                Some(row),
                None,
                None,
                None,
            ],
        )
    }

    fn embed_gather_batch(
        &mut self,
        table: &Self::Buffer,
        rows: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(tokens, "embedding tokens")?;
        let rows = self.buffer_prefix(rows, BufferLayout::u32(tokens)?, "embedding rows")?;
        let elements = batch_elements(tokens, shape.columns(), "embedding output elements")?;
        let output = self.f32_prefix(output, elements, "embedding output")?;
        let elements = self.check_embedding_batch_buffers(table, &rows, &output, shape, tokens)?;
        let args = Self::embedding_batch_args(shape, tokens, elements)?;
        self.dispatch(
            args,
            [
                Some(table),
                None,
                Some(&output),
                None,
                None,
                None,
                None,
                None,
                Some(&rows),
                None,
                None,
                None,
            ],
        )
    }

    fn copy_f32_row(
        &mut self,
        input: &Self::Buffer,
        row: usize,
        columns: usize,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Self::check_storage(input, BufferStorage::F32, "copy f32 row input")?;
        Self::check_storage(output, BufferStorage::F32, "copy f32 row output")?;
        if columns == 0 {
            return Err(BackendError::Zero {
                field: "row columns",
            });
        }
        Self::check_elements(output, columns, "copied f32 row output")?;
        let rows = input.layout.elements() / columns;
        if row >= rows {
            return Err(BackendError::RowOutOfBounds { row, rows });
        }
        check_row_span(row, columns, "copied row index")?;
        let mut args = Self::args(OP_COPY_ROW, columns)?;
        args.row = as_u32("copied row", row)?;
        args.columns = as_u32("row columns", columns)?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn write_f32_row(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        row: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        Self::check_storage(input, BufferStorage::F32, "write f32 row input")?;
        Self::check_storage(output, BufferStorage::F32, "write f32 row output")?;
        if columns == 0 {
            return Err(BackendError::Zero {
                field: "row columns",
            });
        }
        Self::check_elements(input, columns, "written f32 row input")?;
        let rows = output.layout.elements() / columns;
        if row >= rows {
            return Err(BackendError::RowOutOfBounds { row, rows });
        }
        check_row_span(row, columns, "written row index")?;
        let mut args = Self::args(OP_WRITE_ROW, columns)?;
        args.row = as_u32("written row", row)?;
        args.columns = as_u32("row columns", columns)?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    fn argmax(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Self::check_storage(input, BufferStorage::F32, "argmax input")?;
        Self::check_storage(output, BufferStorage::U32, "argmax output")?;
        Self::check_elements(output, 1, "argmax output")?;
        if input.layout.elements() == 0 {
            return Err(BackendError::Zero {
                field: "argmax input",
            });
        }
        let mut args = Self::args(OP_ARGMAX, REDUCTION_LANES)?;
        args.columns = as_u32("argmax elements", input.layout.elements())?;
        self.dispatch(
            args,
            [
                None,
                Some(input),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(output),
                None,
                None,
                None,
            ],
        )
    }

    fn synchronize(&mut self) -> Result<(), BackendError> {
        self.context
            .synchronize()
            .map_err(|error| BackendError::operation("synchronize Metal", error))?;
        if self.span_scratch_lease.strong_count() == 0 {
            *self.span_scratch.borrow_mut() = SpanScratch::default();
        }
        hybrid::finish_status(self)
    }

    fn increment_u32(&mut self, buffer: &mut Self::Buffer) -> Result<(), BackendError> {
        Self::check_storage(buffer, BufferStorage::U32, "increment device position")?;
        Self::check_elements(buffer, 1, "increment device position")?;
        let mut value = [0_u32];
        self.read_u32(buffer, &mut value)?;
        value[0].checked_add(1).ok_or(BackendError::SizeOverflow {
            field: "device position",
        })?;
        let args = Self::args(OP_INCREMENT, 1)?;
        self.dispatch(
            args,
            [
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(buffer),
                None,
                None,
                None,
            ],
        )
    }

    fn drop_decode_graph(&mut self) -> Result<(), BackendError> {
        self.context
            .synchronize()
            .map_err(|error| BackendError::operation("retire Metal decode graph", error))?;
        hybrid::finish_status(self)?;
        self.clear_batch_attention_resources();
        Ok(())
    }

    fn decode_graph_supported(&self) -> bool {
        false
    }

    fn begin_decode_profile(&mut self, _operations: usize) -> Result<(), BackendError> {
        Ok(())
    }

    fn profile_decode_op(&mut self, _op: DecodeOp) -> Result<(), BackendError> {
        Ok(())
    }

    fn end_decode_profile(
        &mut self,
        _steps: usize,
        _wall_duration: Duration,
    ) -> Result<Option<DecodeProfile>, BackendError> {
        Ok(None)
    }
}

fn as_u32(field: &'static str, value: usize) -> Result<u32, BackendError> {
    u32::try_from(value).map_err(|_| BackendError::SizeOverflow { field })
}

fn next_backend_id() -> Result<u64, BackendError> {
    NEXT_BACKEND_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map_err(|_| BackendError::SizeOverflow {
            field: "Metal backend identity",
        })
}

fn metadata_text(bytes: &[u8], field: &'static str) -> Result<String, BackendError> {
    let length = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    if length == 0 {
        return Err(BackendError::operation(
            field,
            "Metal returned an empty metadata field",
        ));
    }
    String::from_utf8(bytes[..length].to_vec())
        .map_err(|error| BackendError::operation(field, error))
}

fn metadata_optional_text(
    bytes: &[u8],
    field: &'static str,
) -> Result<Option<String>, BackendError> {
    let length = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    if length == 0 {
        Ok(None)
    } else {
        metadata_text(bytes, field).map(Some)
    }
}

fn batch_elements(count: usize, width: usize, field: &'static str) -> Result<usize, BackendError> {
    count
        .checked_mul(width)
        .ok_or(BackendError::SizeOverflow { field })
}

fn reduction_dispatch_threads(outputs: usize, field: &'static str) -> Result<usize, BackendError> {
    let threads = batch_elements(outputs, REDUCTION_LANES, field)?;
    as_u32(field, threads)?;
    Ok(threads)
}

fn check_u32_index_range(elements: usize, field: &'static str) -> Result<(), BackendError> {
    let last = elements
        .checked_sub(1)
        .ok_or(BackendError::Zero { field })?;
    as_u32(field, last).map(|_| ())
}

fn check_nonzero_tokens(tokens: usize, field: &'static str) -> Result<(), BackendError> {
    if tokens == 0 {
        return Err(BackendError::Zero { field });
    }
    Ok(())
}

fn check_context_position(position: usize, max_context: usize) -> Result<(), BackendError> {
    if position >= max_context {
        return Err(BackendError::PositionOutOfBounds {
            position,
            max_context,
        });
    }
    Ok(())
}

fn check_context_range(
    start_position: usize,
    tokens: usize,
    max_context: usize,
) -> Result<(), BackendError> {
    let end = start_position
        .checked_add(tokens)
        .ok_or(BackendError::SizeOverflow {
            field: "Metal context range",
        })?;
    if end > max_context {
        return Err(BackendError::PositionOutOfBounds {
            position: end - 1,
            max_context,
        });
    }
    Ok(())
}

fn check_row_span(row: usize, columns: usize, field: &'static str) -> Result<(), BackendError> {
    let last_element = row
        .checked_mul(columns)
        .and_then(|start| start.checked_add(columns.saturating_sub(1)))
        .ok_or(BackendError::SizeOverflow { field })?;
    as_u32(field, last_element).map(|_| ())
}

fn validate_positive(field: &'static str, value: f32) -> Result<(), BackendError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(BackendError::InvalidPositiveFloat { field, value })
    }
}

#[cfg(test)]
mod tests;
