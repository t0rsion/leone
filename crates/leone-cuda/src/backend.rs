use crate::cuda::upload_ring::UploadRing;
use crate::cuda::{
    clear_cuda_last_error, prefill_growth_recovery, rope_at_frequencies,
    rope_at_frequencies_device_position, DeviceAllocationKeepalive, DeviceBufferRevision,
    PrefillGrowthRecovery, SpanAttentionPosition, VerifierCache, VerifierStorage, SPAN_ERROR_WORDS,
};
use crate::{
    argmax, attention_decode, attention_decode_batch_spans_f16, attention_decode_spans,
    attention_prefill_f16, attention_prefill_f32, attention_prefill_q8, copy_f32_row,
    embedding_gather_batch, embedding_gather_q4_k_device_row, embedding_gather_q6_k_device_row,
    embedding_gather_q8_0_device_row, gemv_pair_q4_k, gemv_pair_swiglu_q4_k, gemv_q4_k_residual,
    gemv_q6_k_residual, gemv_q8_0_residual, increment_u32_scalar, kv_append, kv_append_chunk,
    kv_append_chunk_f16, kv_append_chunk_q8, kv_append_chunk_span, kv_append_span,
    kv_append_span_device_position, kv_span_allocation, kv_span_owners, prefill_gemm, qk_norm_rope,
    qk_norm_rope_kv_append_span, qkv_gemv, repack_q4_k, residual_add, rms_norm,
    rms_norm_q8_parallel, rms_norm_residual, rms_norm_residual_store, rms_norm_rope,
    rms_norm_rope_device_position, swiglu, verify_qk_norm_rope_kv_append_span, write_f32_row,
    write_u32_scalar, ArgmaxScratch, AttentionScratch, BatchDecodeGroup, BatchDecodeRow, Context,
    CublasLt, DeviceBuffer, Event, GemvScratch, Graph, KvCacheMut, KvCacheRef, KvSpanAllocation,
    KvSpanDescriptor, KvSpanOwners, KvSpanTable, PrefillScratch, RopeScratch, Stream,
    PREPARED_ATTENTION_HEAD_DIM,
};
use leone::backend::{
    check_layout, storage_error, DecodeRows, HeadLayout, HeadNormRopeShape, HostStaging,
    KvAppendRows, KvReadView, KvWriteSpan, MemoryAccounting, MemoryAllocation, MemoryClass,
    MemoryReservation, RecurrentRowInputs, RecurrentRows, RecurrentSlabLayout, RowPositions,
    RowWorkspacePlan, Rows, RowsMut, UntrackedMemory,
};
use leone::{
    AttentionDecodeRow, AttentionShape, Backend, BackendError, BufferLayout, BufferSnapshot,
    BufferStorage, DecodeOp, DecodeProfile, Determinism, GemvProfile, MemoryBudget, MemoryCapacity,
    MemoryTopology, MemoryTracker, MemoryTrackerRoot, ModelImportMetrics, Position, PrefillMethod,
    PrefillNumerics, PrefillPlan, PrefillWorkspace, QuantFormat, QuantMatrix, RopePairing,
    RopeShape, VectorShape,
};
use std::collections::{btree_map::Entry, BTreeMap};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

mod attention;
mod batch_decode;
mod convert;
mod draft;
mod graph;
mod hybrid;
mod launch_attention;
mod launch_embedding;
mod launch_gemv;
mod launch_kv;
mod launch_norm;
mod launch_qk;
mod prefill;
mod profile;
mod sampler;
mod span;
mod storage;

pub use batch_decode::*;
use convert::*;
use launch_attention::*;
use launch_embedding::*;
use launch_gemv::*;
use launch_kv::*;
use launch_norm::*;
use launch_qk::*;
use prefill::*;
use profile::*;
use span::*;
pub use storage::*;

// One batch decode graph retains two KV span tables per layer and row, so Qwen3 8B at eight
// rows retains 576. The limit covers 256 layers at the batch size limit.
const MAX_GRAPH_SPAN_TABLES: usize = 2 * 256 * RESEARCH_BATCH_SIZE;
const MAX_EAGER_SPAN_TABLES: usize = 512;
// The limit covers one batch workspace, eight row workspaces, and eight positions.
const MAX_DECODE_GRAPH_BUFFERS: usize = 256;
const MAX_BATCH_DECODE_WORKSPACES: usize = 512;
const BATCH_DECODE_TILE_TOKENS: usize = 32;
const BATCH_DECODE_MAX_ROWS: usize = 32;
const RESEARCH_BATCH_SIZE: usize = 8;
/// Counts canonical `attention_decode_rows` launches for one CUDA backend.
///
/// A launch is counted after it returns success. Fallback calls leave every
/// field unchanged. `shared_dispatches` counts launches with `shared_tokens`
/// greater than zero. `shared_tokens` sums that field over those launches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaDecodeRowStats {
    /// Number of successful canonical decode-row launches.
    pub dispatches: u64,
    /// Number of counted launches with `shared_tokens` greater than zero.
    pub shared_dispatches: u64,
    /// Sum of `shared_tokens` over launches counted by `shared_dispatches`.
    pub shared_tokens: u64,
}

/// The SM89 CUDA implementation of the backend contract.
#[derive(Debug)]
pub struct CudaBackend {
    context: Context,
    stream: Stream,
    readback_u32: Option<DeviceBuffer<u32>>,
    gemv_scratch: BTreeMap<usize, GemvScratch>,
    gemm_rows_scratch: BTreeMap<(usize, usize), GemvScratch>,
    prepared_gemv_inputs: BTreeMap<usize, DeviceBufferRevision>,
    attention_scratch: BTreeMap<AttentionShape, AttentionScratch>,
    verify_attention_scratch: BTreeMap<(AttentionShape, usize), AttentionScratch>,
    argmax_scratch: BTreeMap<usize, ArgmaxScratch>,
    sampler_scratch: Option<crate::cuda::sampler::Scratch>,
    rope_scratch: Option<RopeScratch>,
    cublaslt: Option<CublasLt>,
    prefill_scratch: Option<PrefillScratch>,
    prefill_plan: Option<PrefillPlan>,
    /// Set by `reserve_prefill_workspace`. A reserved scratch never grows or is replaced.
    prefill_reserved: bool,
    eager_span_tables: Vec<KvSpanTable>,
    pending_graph_span_tables: Vec<KvSpanTable>,
    graph_span_tables: Vec<KvSpanTable>,
    graph_has_f32_spans: bool,
    graph_capture_active: bool,
    graph_preflight_active: bool,
    pending_graph_buffer_owners: Vec<DeviceAllocationKeepalive>,
    capture_graph_buffer_owners: Vec<DeviceAllocationKeepalive>,
    span_error: DeviceBuffer<u32>,
    hybrid_error: Option<DeviceBuffer<u32>>,
    hybrid_rows: hybrid::HybridRowWorkspace,
    attention_rows: attention::AttentionRowWorkspace,
    upload_ring: UploadRing,
    span_error_max_context: Option<usize>,
    decode_graph_span_max_context: Option<usize>,
    attention_batch_path: CudaAttentionBatchPath,
    attention_batch_stats: CudaAttentionBatchStats,
    decode_row_stats: CudaDecodeRowStats,
    batch_decode_workspaces: Vec<BatchDecodeWorkspace>,
    decode_profiler: Option<CudaDecodeProfiler>,
    decode_graph: Option<Graph>,
    untracked: UntrackedMemory,
    q4_repack_duration: Duration,
    q4_repack_source_bytes: u64,
}

impl CudaBackend {
    /// Initializes one CUDA device and a nonblocking stream.
    pub fn new(device: i32) -> Result<Self, BackendError> {
        Self::with_memory_budget_and_attention_path(
            device,
            MemoryBudget::Unlimited,
            CudaAttentionBatchPath::PerRow,
        )
    }

    /// Initializes one CUDA device with an owned-allocation budget.
    pub fn with_memory_budget(device: i32, budget: MemoryBudget) -> Result<Self, BackendError> {
        Self::with_memory_budget_and_attention_path(device, budget, CudaAttentionBatchPath::PerRow)
    }

    /// Initializes one CUDA device with a caller-owned allocation tracker.
    pub fn with_memory_tracker(device: i32, tracker: MemoryTracker) -> Result<Self, BackendError> {
        Self::with_memory_tracker_and_attention_path(
            device,
            tracker,
            CudaAttentionBatchPath::PerRow,
        )
    }

    /// Initializes one CUDA device with a selected batched attention path.
    pub fn with_attention_batch_path(
        device: i32,
        path: CudaAttentionBatchPath,
    ) -> Result<Self, BackendError> {
        Self::with_memory_budget_and_attention_path(device, MemoryBudget::Unlimited, path)
    }

    /// Initializes one CUDA device with an allocation budget and attention path.
    pub fn with_memory_budget_and_attention_path(
        device: i32,
        budget: MemoryBudget,
        path: CudaAttentionBatchPath,
    ) -> Result<Self, BackendError> {
        Self::with_memory_tracker_and_attention_path(device, MemoryTracker::new(budget), path)
    }

    fn with_memory_tracker_and_attention_path(
        device: i32,
        tracker: MemoryTracker,
        attention_batch_path: CudaAttentionBatchPath,
    ) -> Result<Self, BackendError> {
        let context = Context::with_memory_tracker(device, tracker)
            .map_err(|error| cuda_error("initialize CUDA", error))?;
        let stream = Stream::new(&context).map_err(|error| cuda_error("create stream", error))?;
        let span_error = cleared_span_error(&context)?;
        let upload_ring = UploadRing::new(&context);
        Ok(Self {
            context,
            stream,
            readback_u32: None,
            gemv_scratch: BTreeMap::new(),
            gemm_rows_scratch: BTreeMap::new(),
            prepared_gemv_inputs: BTreeMap::new(),
            attention_scratch: BTreeMap::new(),
            verify_attention_scratch: BTreeMap::new(),
            argmax_scratch: BTreeMap::new(),
            sampler_scratch: None,
            rope_scratch: None,
            cublaslt: None,
            prefill_scratch: None,
            prefill_plan: None,
            prefill_reserved: false,
            eager_span_tables: Vec::new(),
            pending_graph_span_tables: Vec::new(),
            graph_span_tables: Vec::new(),
            graph_has_f32_spans: false,
            graph_capture_active: false,
            graph_preflight_active: false,
            pending_graph_buffer_owners: Vec::new(),
            capture_graph_buffer_owners: Vec::new(),
            span_error,
            hybrid_error: None,
            hybrid_rows: hybrid::HybridRowWorkspace::default(),
            attention_rows: attention::AttentionRowWorkspace::default(),
            upload_ring,
            span_error_max_context: None,
            decode_graph_span_max_context: None,
            attention_batch_path,
            attention_batch_stats: CudaAttentionBatchStats::default(),
            decode_row_stats: CudaDecodeRowStats::default(),
            batch_decode_workspaces: Vec::new(),
            decode_profiler: None,
            decode_graph: None,
            untracked: UntrackedMemory {
                execution_streams: 1,
                ..UntrackedMemory::default()
            },
            q4_repack_duration: Duration::ZERO,
            q4_repack_source_bytes: 0,
        })
    }

    /// Returns identity and capacity from the device owned by this backend.
    pub fn device_info(&self) -> Result<crate::cuda::CudaDeviceInfo, BackendError> {
        self.context
            .device_info()
            .map_err(|error| cuda_error("query CUDA device information", error))
    }

    /// Returns the immutable batched attention path selected at construction.
    pub const fn attention_batch_path(&self) -> CudaAttentionBatchPath {
        self.attention_batch_path
    }

    /// Returns batched decode dispatch counts since construction.
    pub const fn attention_batch_stats(&self) -> CudaAttentionBatchStats {
        self.attention_batch_stats
    }

    /// Returns the host-to-device copies the upload ring enqueued since construction.
    ///
    /// The count excludes `write_u32` buffer writes, which copy outside the ring.
    pub const fn upload_ring_copies(&self) -> usize {
        self.upload_ring.copy_count()
    }

    /// Returns canonical decode-row attention launch counts since construction.
    pub const fn decode_row_attention_stats(&self) -> CudaDecodeRowStats {
        self.decode_row_stats
    }

    fn record_decode_row_launch(&mut self, shared_tokens: usize) {
        self.decode_row_stats.dispatches = self.decode_row_stats.dispatches.saturating_add(1);
        if shared_tokens == 0 {
            return;
        }
        self.decode_row_stats.shared_dispatches =
            self.decode_row_stats.shared_dispatches.saturating_add(1);
        self.decode_row_stats.shared_tokens = self
            .decode_row_stats
            .shared_tokens
            .saturating_add(u64::try_from(shared_tokens).unwrap_or(u64::MAX));
    }

    fn take_prepared_input(
        &mut self,
        columns: usize,
        input: &CudaBuffer,
    ) -> Result<bool, BackendError> {
        let input = input.f32()?;
        Ok(self
            .prepared_gemv_inputs
            .remove(&columns)
            .is_some_and(|revision| input.matches_revision(&revision)))
    }

    fn mark_prepared_input(
        &mut self,
        columns: usize,
        input: &CudaBuffer,
    ) -> Result<(), BackendError> {
        if let Some(revision) = input.f32()?.revision() {
            self.prepared_gemv_inputs.insert(columns, revision);
        }
        Ok(())
    }
}

impl Backend for CudaBackend {
    type Buffer = CudaBuffer;

    fn row_workspace_bytes(&self, plan: RowWorkspacePlan) -> Result<usize, BackendError> {
        let bytes = self
            .hybrid_row_workspace_bytes(plan)?
            .checked_add(self.attention_row_workspace_bytes(plan)?)
            .ok_or(BackendError::SizeOverflow {
                field: "row workspace bytes",
            })?;
        bytes
            .checked_add(hybrid_readback_bytes(plan.rows.get())?)
            .ok_or(BackendError::SizeOverflow {
                field: "row workspace bytes",
            })
    }

    fn prepare_row_workspace(&mut self, plan: RowWorkspacePlan) -> Result<(), BackendError> {
        self.ensure_hybrid_readback(plan.rows.get())?;
        self.prepare_hybrid_row_workspace(plan)?;
        self.prepare_attention_row_workspace(plan)
    }

    fn recurrent_rows(
        &mut self,
        inputs: RecurrentRowInputs<'_, Self::Buffer>,
        sequences: &mut [RecurrentRows<'_, Self::Buffer>],
        output: RowsMut<'_, Self::Buffer>,
        slab: RecurrentSlabLayout,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        CudaBackend::recurrent_rows(self, inputs, sequences, output, slab, layout)
    }

    fn head_norm_rope_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weights: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        shape: HeadNormRopeShape,
        positions: RowPositions<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        CudaBackend::head_norm_rope_rows(self, input, weights, output, shape, positions)
    }

    fn rms_norm_rows_q8(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        weight: &Self::Buffer,
        output: RowsMut<'_, Self::Buffer>,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        CudaBackend::rms_norm_rows_q8(self, input, weight, output, epsilon)
    }

    fn attention_decode_rows(
        &mut self,
        batch: DecodeRows<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        CudaBackend::attention_decode_rows(self, batch)
    }

    fn kv_append_rows(
        &mut self,
        batch: KvAppendRows<'_, '_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        CudaBackend::kv_append_rows(self, batch)
    }

    fn argmax_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        CudaBackend::argmax_rows(self, input, output, output_offset)
    }

    fn sample_rows(
        &mut self,
        logits: Rows<'_, Self::Buffer>,
        rows: &[leone::SampleRow<'_>],
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        sampler::sample_rows(self, logits, rows, output, output_offset)
    }

    fn logit_digest_rows(
        &mut self,
        logits: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        CudaBackend::logit_digest_rows(self, logits, output, output_offset)
    }

    fn name(&self) -> &'static str {
        "cuda"
    }

    fn determinism(&self) -> Determinism {
        Determinism::FixedOrder
    }

    fn max_batch_size(&self) -> NonZeroUsize {
        NonZeroUsize::new(max_batch_size_for(self.attention_batch_path))
            .expect("CUDA batch size is nonzero")
    }

    /// Reports direct `cudaMalloc` bytes and counts CUDA library objects whose
    /// byte sizes are not exposed by the runtime API.
    fn memory_accounting(&self) -> MemoryAccounting {
        self.context
            .memory_accounting()
            .with_untracked(self.untracked)
    }

    fn allocation_context(&mut self) -> Result<&mut leone::AllocationContext, BackendError> {
        Ok(self.context.allocation_context())
    }

    fn device_to_host_transfers(&self) -> u64 {
        self.context.device_to_host_transfers()
    }

    fn memory_tracker_root(&self) -> MemoryTrackerRoot {
        self.context.memory_tracker_root()
    }

    fn memory_topology(&self) -> MemoryTopology {
        MemoryTopology::Discrete
    }

    fn validate_buffer_owner(&self, buffer: &Self::Buffer) -> Result<(), BackendError> {
        let owned = match &buffer.storage {
            CudaStorage::Bytes(buffer) => buffer.belongs_to(&self.context),
            CudaStorage::F16(buffer) => buffer.belongs_to(&self.context),
            CudaStorage::F32(buffer) => buffer.belongs_to(&self.context),
            CudaStorage::U32(buffer) => buffer.belongs_to(&self.context),
        };
        if owned {
            Ok(())
        } else {
            Err(BackendError::operation(
                "validate buffer owner",
                "buffer belongs to another backend",
            ))
        }
    }

    fn classify_buffer(
        &mut self,
        buffer: &Self::Buffer,
        class: MemoryClass,
    ) -> Result<(), BackendError> {
        buffer.reclassify(class);
        Ok(())
    }

    fn set_memory_tracker(&mut self, tracker: MemoryTracker) -> Result<(), BackendError> {
        self.context
            .set_memory_tracker(tracker)
            .map_err(|error| cuda_error("set memory tracker", error))
    }

    fn set_memory_budget(&mut self, budget: MemoryBudget) -> Result<(), BackendError> {
        self.context
            .set_memory_budget(budget)
            .map_err(|error| cuda_error("set memory budget", error))
    }

    fn hybrid_prefill_supported(&self) -> bool {
        true
    }

    fn prefill_method(&self) -> PrefillMethod {
        PrefillMethod::TiledCublasLtFp16
    }

    fn q8_prefill_supported(&self) -> bool {
        true
    }

    fn memory_capacity(&mut self) -> Result<MemoryCapacity, BackendError> {
        let (available_bytes, total_bytes) = self
            .context
            .memory_info()
            .map_err(|error| cuda_error("query CUDA memory", error))?;
        Ok(MemoryCapacity::Limited {
            available_bytes: u64::try_from(available_bytes).map_err(|_| {
                BackendError::SizeOverflow {
                    field: "available backend memory",
                }
            })?,
            total_bytes: u64::try_from(total_bytes).map_err(|_| BackendError::SizeOverflow {
                field: "total backend memory",
            })?,
        })
    }

    fn model_import_metrics(&self) -> ModelImportMetrics {
        ModelImportMetrics {
            lossless_repack_source_bytes: self.q4_repack_source_bytes,
            lossless_repack_duration: self.q4_repack_duration,
        }
    }

    fn configure_rope(
        &mut self,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        pairing: RopePairing,
    ) -> Result<(), BackendError> {
        self.rope_scratch = Some(
            RopeScratch::new(
                &self.context,
                head_dim,
                theta,
                frequency_factors,
                pairing == RopePairing::Adjacent,
            )
            .map_err(|error| cuda_error("configure RoPE", error))?,
        );
        Ok(())
    }

    fn prepare_rope(&mut self, position: Position<'_, Self::Buffer>) -> Result<(), BackendError> {
        self.profile_launches(1);
        let scratch = self
            .rope_scratch
            .as_mut()
            .ok_or_else(|| BackendError::operation("prepare RoPE", "RoPE is not configured"))?;
        match position {
            Position::Host(position) => scratch
                .prepare(&self.stream, position)
                .map_err(|error| cuda_error("prepare RoPE", error)),
            Position::Device(position) => scratch
                .prepare_device_position(&self.stream, position.u32()?)
                .map_err(|error| cuda_error("prepare device-position RoPE", error)),
        }
    }

    fn allocate_classified(
        &mut self,
        layout: BufferLayout,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        let storage = allocate_storage(&self.context, layout, class)?;
        Ok(CudaBuffer { layout, storage })
    }

    fn upload(&mut self, layout: BufferLayout, bytes: &[u8]) -> Result<Self::Buffer, BackendError> {
        upload_backend(self, layout, bytes, None)
    }

    fn upload_with_host_staging(
        &mut self,
        layout: BufferLayout,
        bytes: &[u8],
        staging: &HostStaging,
    ) -> Result<Self::Buffer, BackendError> {
        upload_backend(self, layout, bytes, Some(staging))
    }

    fn clone_buffer(&mut self, source: &Self::Buffer) -> Result<Self::Buffer, BackendError> {
        let storage = allocate_storage(&self.context, source.layout, source.memory_class())?;
        let mut destination = CudaBuffer {
            layout: source.layout,
            storage,
        };
        clone_storage(&self.stream, &source.storage, &mut destination.storage)?;
        Ok(destination)
    }

    fn buffer_layout(&self, buffer: &Self::Buffer) -> BufferLayout {
        buffer.layout
    }

    fn download_buffer(&mut self, source: &Self::Buffer) -> Result<BufferSnapshot, BackendError> {
        // The synchronous copy uses CUDA's default stream. Fence Leone's
        // nonblocking stream first so queued device writes reach the snapshot.
        self.finish_device_work("synchronize before download")?;
        let bytes = download_storage(&source.storage, source.layout)?;
        let snapshot = BufferSnapshot::new(source.layout, bytes)?;
        self.context.record_device_to_host_transfer();
        Ok(snapshot)
    }

    fn restore_buffer_classified(
        &mut self,
        source: &BufferSnapshot,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        let layout = source.layout();
        let mut destination = self.allocate_classified(layout, class)?;
        restore_storage(&self.stream, &mut destination.storage, source.bytes())?;
        Ok(destination)
    }

    fn write_u32(&mut self, buffer: &mut Self::Buffer, values: &[u32]) -> Result<(), BackendError> {
        if values.len() == 1 && buffer.layout.elements() == 1 {
            self.profile_launches(1);
            return write_u32_scalar(&self.stream, buffer.u32_mut()?, values[0])
                .map_err(|error| cuda_error("write u32 scalar", error));
        }
        if let Some(profiler) = &mut self.decode_profiler {
            profiler.h2d_copies += 1;
            profiler.stream_synchronizations += 1;
        }
        self.stream
            .synchronize()
            .map_err(|error| cuda_error("fence u32 write", error))?;
        buffer
            .u32_mut()?
            .copy_from(values)
            .map_err(|error| cuda_error("write u32 buffer", error))
    }

    fn read_u32(&mut self, buffer: &Self::Buffer, values: &mut [u32]) -> Result<(), BackendError> {
        let expected = buffer.layout.elements();
        if values.len() != expected {
            return Err(BackendError::SizeMismatch {
                name: "u32 read",
                expected,
                actual: values.len(),
            });
        }
        self.read_u32_at(buffer, 0, values)
    }

    fn read_u32_at(
        &mut self,
        buffer: &Self::Buffer,
        offset: usize,
        values: &mut [u32],
    ) -> Result<(), BackendError> {
        validate_u32_read_range(buffer, offset, values.len())?;
        if let Some(profiler) = &mut self.decode_profiler {
            profiler.d2h_copies += 1;
        }
        let source = buffer.u32()?;
        self.read_u32_range(source, offset, values)
    }

    fn read_f16(&mut self, buffer: &Self::Buffer, values: &mut [u16]) -> Result<(), BackendError> {
        self.finish_device_work("finish f16 read")?;
        buffer
            .f16()?
            .copy_to(values)
            .map_err(|error| cuda_error("copy f16 read", error))?;
        self.context.record_device_to_host_transfer();
        Ok(())
    }

    fn read_f32(&mut self, buffer: &Self::Buffer, values: &mut [f32]) -> Result<(), BackendError> {
        if let Some(profiler) = &mut self.decode_profiler {
            profiler.d2h_copies += 1;
        }
        self.finish_device_work("finish f32 read")?;
        buffer
            .f32()?
            .copy_to(values)
            .map_err(|error| cuda_error("copy f32 read", error))?;
        self.context.record_device_to_host_transfer();
        Ok(())
    }

    fn hybrid_activation_supported(&self) -> bool {
        true
    }

    fn draft_primitives_supported(&self) -> bool {
        true
    }

    fn dense_project(
        &mut self,
        plan: &leone::backend::DraftExecutionPlan<Self::Buffer>,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: leone::backend::DenseProjection,
    ) -> Result<(), BackendError> {
        draft::dense_project(self, plan, weights, input, output, shape)
    }

    fn copy_f32_rows(
        &mut self,
        source: &Self::Buffer,
        destination: &mut Self::Buffer,
        copy: leone::backend::F32RowCopy,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        crate::cuda::draft::copy_rows(&self.stream, source.f32()?, destination.f32_mut()?, copy)
            .map_err(|error| cuda_error("copy FP32 rows", error))
    }

    fn block_attention(
        &mut self,
        plan: &leone::backend::DraftExecutionPlan<Self::Buffer>,
        input: leone::backend::BlockAttentionInputs<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: leone::backend::BlockAttentionShape,
    ) -> Result<(), BackendError> {
        draft::block_attention(self, plan, input, output, shape)
    }

    fn prepare_draft_execution(
        &mut self,
        spec: leone::backend::DraftExecutionSpec,
    ) -> Result<leone::backend::DraftExecutionPlan<Self::Buffer>, BackendError> {
        draft::prepare(self, spec)
    }

    fn draft_rope(
        &mut self,
        values: &mut Self::Buffer,
        plan: &leone::backend::DraftExecutionPlan<Self::Buffer>,
        batch: leone::backend::DraftRotaryBatch,
    ) -> Result<(), BackendError> {
        draft::rotary(self, values, plan, batch)
    }

    fn hybrid_attention_supported(
        &self,
        shape: AttentionShape,
        dtype: leone::KvCacheDtype,
    ) -> bool {
        let layout: fn(usize) -> Result<BufferLayout, BackendError> = match dtype {
            leone::KvCacheDtype::F32 => BufferLayout::f32,
            leone::KvCacheDtype::F16 => BufferLayout::f16,
            leone::KvCacheDtype::Q8 => BufferLayout::q8_kv,
        };
        attention_shape(shape).is_ok()
            && shape.cache_elements().and_then(layout).is_ok()
            && (dtype != leone::KvCacheDtype::Q8 || shape.head_dim().is_multiple_of(32))
    }

    fn split_query_gate(
        &mut self,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        gate: &mut Self::Buffer,
        shape: leone::backend::QueryGateShape,
    ) -> Result<(), BackendError> {
        CudaBackend::split_query_gate(self, input, query, gate, shape)
    }

    fn sigmoid_gate(
        &mut self,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
    ) -> Result<(), BackendError> {
        CudaBackend::sigmoid_gate(self, input, gate, output, shape)
    }

    fn head_norm_rope(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: leone::backend::HeadNormRopeShape,
        position: leone::backend::MropePosition<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        CudaBackend::head_norm_rope(self, input, weights, output, shape, position)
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
        CudaBackend::gated_rms_norm(self, input, gate, weights, output, shape, epsilon)
    }

    fn recurrent_supported(&self) -> bool {
        true
    }

    fn quantized_gemv_supported(&self, format: QuantFormat) -> bool {
        matches!(
            format,
            QuantFormat::Q4K | QuantFormat::Q6K | QuantFormat::Q8Zero
        )
    }

    fn quantized_embedding_supported(&self, format: QuantFormat) -> bool {
        self.quantized_gemv_supported(format)
    }

    fn prepare_prefill(&mut self, plan: PrefillPlan) -> Result<PrefillWorkspace, BackendError> {
        self.validate_prefill_numerics(plan)?;
        if self.prefill_plan == Some(plan) {
            return self
                .prefill_scratch
                .as_ref()
                .map(PrefillScratch::usage)
                .ok_or_else(|| {
                    BackendError::operation("reuse prefill workspace", "scratch is missing")
                });
        }
        self.begin_prefill_replacement()?;
        self.check_reserved_prefill(plan)?;
        let usage = self.prepare_prefill_scratch(plan)?;
        self.prefill_plan = Some(plan);
        Ok(usage)
    }

    fn prefill_workspace_bound(&self, plan: PrefillPlan) -> Result<PrefillWorkspace, BackendError> {
        self.validate_prefill_numerics(plan)?;
        PrefillScratch::family_usage(&plan)
            .map_err(|error| cuda_error("size prefill workspace bound", error))
    }

    fn reserve_prefill_workspace(
        &mut self,
        plan: PrefillPlan,
    ) -> Result<PrefillWorkspace, BackendError> {
        self.validate_prefill_numerics(plan)?;
        self.begin_prefill_replacement()?;
        self.prefill_reserved = false;
        let usage = self
            .reserve_prefill_family(plan)
            .map_err(|error| cuda_error("reserve prefill workspace", error))?;
        self.prefill_reserved = true;
        Ok(usage)
    }

    fn prefill_gemm(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_layout("prefill GEMM weights", shape.layout()?, weights.layout)?;
        let cuda_shape = quant_shape(shape)?;
        ensure_prefill_gemm_scratch(self, shape.columns(), cuda_shape)?;
        launch_prefill_gemm(self, weights, input, output, cuda_shape, tokens)
    }

    fn verify_supported(&self) -> bool {
        true
    }

    fn gemm_rows_scratch_bytes(
        &self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<usize, BackendError> {
        quant_shape(shape)?;
        let bytes = GemvScratch::required_bytes(shape.columns(), positions)
            .map_err(|error| cuda_error("bound verifier GEMV scratch", error))?;
        BufferLayout::f32(VectorShape::new(positions, shape.columns())?.elements()?)?;
        BufferLayout::f32(VectorShape::new(positions, shape.rows())?.elements()?)?;
        Ok(bytes)
    }

    fn prepare_gemm_rows(
        &mut self,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.gemm_rows_scratch_bytes(shape, positions)?;
        ensure_gemm_rows_scratch(
            &self.context,
            &mut self.gemm_rows_scratch,
            shape.columns(),
            positions,
        )?;
        Ok(())
    }

    fn gemm_rows(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.profile_launches(2);
        self.profile_gemv(shape)?;
        check_layout("verifier GEMV weights", shape.layout()?, weights.layout)?;
        let scratch = ensure_gemm_rows_scratch(
            &self.context,
            &mut self.gemm_rows_scratch,
            shape.columns(),
            positions,
        )?;
        crate::cuda::gemm_rows(
            &self.stream,
            weights.bytes()?,
            input.f32()?,
            None,
            output.f32_mut()?,
            scratch,
            quant_shape(shape)?,
            positions,
        )
        .map_err(|error| cuda_error("launch verifier GEMV", error))
    }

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
        run_gemm_rows_group(
            self,
            (first_weights, first_output, first_shape),
            (second_weights, second_output, second_shape),
            Some((third_weights, third_output, third_shape)),
            input,
            positions,
            false,
        )
    }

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
        run_gemm_rows_group(
            self,
            (first_weights, first_output, first_shape),
            (second_weights, second_output, second_shape),
            Some((third_weights, third_output, third_shape)),
            input,
            positions,
            true,
        )
    }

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
        run_gemm_rows_group(
            self,
            (first_weights, first_output, first_shape),
            (second_weights, second_output, second_shape),
            None,
            input,
            positions,
            false,
        )
    }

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
        run_gemm_rows_group(
            self,
            (first_weights, first_output, first_shape),
            (second_weights, second_output, second_shape),
            None,
            input,
            positions,
            true,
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
        self.profile_launches(2);
        self.profile_gemv(shape)?;
        check_layout(
            "verifier residual GEMV weights",
            shape.layout()?,
            weights.layout,
        )?;
        let scratch = ensure_gemm_rows_scratch(
            &self.context,
            &mut self.gemm_rows_scratch,
            shape.columns(),
            positions,
        )?;
        map_cuda_result(
            crate::cuda::gemm_rows(
                &self.stream,
                weights.bytes()?,
                input.f32()?,
                Some(residual.f32()?),
                output.f32_mut()?,
                scratch,
                quant_shape(shape)?,
                positions,
            ),
            "launch verifier residual GEMV",
        )
    }

    fn gemm_rows_residual_prepared(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        self.profile_gemv(shape)?;
        check_layout(
            "prepared verifier GEMV weights",
            shape.layout()?,
            weights.layout,
        )?;
        let scratch = gemm_rows_input_scratch(
            &self.context,
            &mut self.gemm_rows_scratch,
            shape.columns(),
            positions,
            true,
        )?;
        map_cuda_result(
            crate::cuda::gemm_rows_prepared(
                &self.stream,
                weights.bytes()?,
                input.f32()?,
                Some(residual.f32()?),
                output.f32_mut()?,
                scratch,
                quant_shape(shape)?,
                positions,
            ),
            "launch prepared verifier residual GEMV",
        )
    }

    fn gemm_rows_swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
        columns: usize,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        let key = (columns, positions);
        if !self.gemm_rows_scratch.contains_key(&key) {
            let scratch = GemvScratch::new_multi(&self.context, columns, positions)
                .map_err(|error| cuda_error("allocate verifier SwiGLU scratch", error))?;
            self.gemm_rows_scratch.insert(key, scratch);
        }
        let scratch = self.gemm_rows_scratch.get_mut(&key).ok_or_else(|| {
            BackendError::operation("find verifier SwiGLU scratch", "missing entry")
        })?;
        crate::cuda::gemm_rows_swiglu_q8(
            &self.stream,
            gate.f32()?,
            up.f32()?,
            output.f32_mut()?,
            scratch,
            columns,
            positions,
        )
        .map_err(|error| cuda_error("launch verifier SwiGLU", error))
    }

    fn gemv(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        self.profile_gemv(shape)?;
        let input_prepared = self.take_prepared_input(shape.columns(), input)?;
        self.profile_launches(if input_prepared { 1 } else { 2 });
        check_layout("GEMV weights", shape.layout()?, weights.layout)?;
        let cuda_shape = quant_shape(shape)?;
        let scratch = ensure_gemv_scratch(
            &self.context,
            &mut self.gemv_scratch,
            shape.columns(),
            cuda_shape,
            "GEMV",
        )?;
        launch_gemv(
            GemvLaunch {
                stream: &self.stream,
                weights,
                input,
                output,
                scratch,
                shape: cuda_shape,
                input_prepared,
            },
            shape.format(),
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
        self.profile_gemv(shape)?;
        check_layout("residual GEMV weights", shape.layout()?, weights.layout)?;
        let input_prepared = self.take_prepared_input(shape.columns(), input)?;
        self.profile_launches(if input_prepared { 1 } else { 2 });
        let cuda_shape = quant_shape(shape)?;
        let scratch = ensure_gemv_scratch(
            &self.context,
            &mut self.gemv_scratch,
            shape.columns(),
            cuda_shape,
            "residual GEMV",
        )?;
        launch_gemv_residual(
            GemvResidualLaunch {
                stream: &self.stream,
                weights,
                input,
                residual,
                output,
                scratch,
                shape: cuda_shape,
                input_prepared,
            },
            shape.format(),
        )
    }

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
        if first_shape.format() != QuantFormat::Q4K || second_shape.format() != QuantFormat::Q4K {
            self.gemv(first_weights, input, first_output, first_shape)?;
            return self.gemv(second_weights, input, second_output, second_shape);
        }
        run_gemv_pair_q4(
            self,
            first_weights,
            first_shape,
            second_weights,
            second_shape,
            input,
            first_output,
            second_output,
        )
    }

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
        if !can_fuse_gemv_pair_swiglu(gate_shape, up_shape) {
            self.gemv_pair(
                gate_weights,
                gate_shape,
                up_weights,
                up_shape,
                input,
                gate,
                up,
            )?;
            return self.swiglu(gate, up, output);
        }
        run_gemv_pair_swiglu(
            self,
            gate_weights,
            gate_shape,
            up_weights,
            up_shape,
            input,
            gate,
            up,
            output,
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
        profile_gemv_shapes(self, [query_shape, key_shape, value_shape])?;
        let input_prepared = self.take_prepared_input(query_shape.columns(), input)?;
        let launches = projection_launches([query_shape, key_shape, value_shape]);
        self.profile_launches(launches + usize::from(!input_prepared));
        validate_qkv_layouts(
            query_weights,
            query_shape,
            key_weights,
            key_shape,
            value_weights,
            value_shape,
        )?;
        let (query_cuda_shape, key_cuda_shape, value_cuda_shape) =
            qkv_cuda_shapes(query_shape, key_shape, value_shape)?;
        let scratch = ensure_gemv_scratch(
            &self.context,
            &mut self.gemv_scratch,
            query_shape.columns(),
            query_cuda_shape,
            "find QKV GEMV scratch",
        )?;
        launch_qkv_gemv(
            &self.stream,
            query_weights,
            query_cuda_shape,
            key_weights,
            key_cuda_shape,
            value_weights,
            value_cuda_shape,
            input,
            query,
            key,
            value,
            scratch,
            input_prepared,
        )
    }

    fn rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        if shape.rows() != 1 || !shape.columns().is_multiple_of(32) {
            return self.prefill_rms_norm(input, weight, output, shape, epsilon);
        }
        let output_key = shape.columns();
        self.prepared_gemv_inputs.remove(&output_key);
        ensure_rms_norm_scratch(&self.context, &mut self.gemv_scratch, output_key)?;
        let scratch = rms_norm_scratch(&mut self.gemv_scratch, output_key)?;
        map_cuda_result(
            rms_norm_q8_parallel(
                &self.stream,
                input.f32()?,
                weight.f32()?,
                output.f32_mut()?,
                scratch,
                vector_shape(shape)?,
                epsilon,
            ),
            "launch parallel RMSNorm q8_1",
        )?;
        self.mark_prepared_input(output_key, output)
    }

    fn prefill_rms_norm(
        &mut self,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        rms_norm(
            &self.stream,
            input.f32()?,
            weight.f32()?,
            output.f32_mut()?,
            vector_shape(shape)?,
            epsilon,
        )
        .map_err(|error| cuda_error("launch prefill RMSNorm", error))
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
        self.profile_launches(1);
        match position {
            Position::Host(position) => launch_rms_norm_rope_host(
                RmsNormRopeLaunch {
                    stream: &self.stream,
                    input,
                    weight,
                    output,
                    shape,
                    epsilon,
                    theta,
                },
                position,
            ),
            Position::Device(position) => launch_rms_norm_rope_device(
                RmsNormRopeLaunch {
                    stream: &self.stream,
                    input,
                    weight,
                    output,
                    shape,
                    epsilon,
                    theta,
                },
                position,
            ),
        }
    }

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
        _position: Position<'_, Self::Buffer>,
        epsilon: f32,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        let scratch = configured_rope_scratch(self)?;
        let query = qk_norm_inputs(query, query_weight, query_output, query_shape)?;
        let key = qk_norm_inputs(key, key_weight, key_output, key_shape)?;
        map_cuda_result(
            qk_norm_rope(
                &self.stream,
                query.input,
                query.weight,
                query.output,
                query.shape,
                key.input,
                key.weight,
                key.output,
                key.shape,
                scratch,
                epsilon,
            ),
            "launch QK RMSNorm RoPE",
        )
    }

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
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        validate_fused_qk_shape(query_shape, key_shape, shape)?;
        validate_fused_kv_value(value, shape, self.context.device())?;
        let cache_kind = validate_fused_kv_cache(
            key_cache,
            value_cache,
            shape,
            position,
            self.context.device(),
        )?;
        if cache_kind == BufferStorage::Q8Kv {
            return qk_norm_rope_q8_fallback(
                self,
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
                shape,
                position,
                epsilon,
                theta,
            );
        }
        self.profile_launches(1);
        let scratch = self.rope_scratch.as_ref().ok_or_else(|| {
            BackendError::operation("launch QK RMSNorm RoPE", "RoPE is not configured")
        })?;
        let shape = attention_shape(shape)?;
        launch_qk_norm_rope_kv_append(
            &self.stream,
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
            shape,
            position,
            scratch,
            epsilon,
        )
    }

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
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
        epsilon: f32,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.ensure_span_execution_allowed()?;
        validate_fused_qk_shape(query_shape, key_shape, shape)?;
        validate_fused_kv_value(value, shape, self.context.device())?;
        let (cuda_shape, cache_kind, table_index, error_max_context) =
            prepare_fused_span_append(self, target, shape, position)?;
        if matches!(position, Position::Device(_)) {
            self.arm_span_error(error_max_context);
        }
        self.profile_launches(1);
        if cache_kind == BufferStorage::Q8Kv {
            return launch_q8_fused_span(
                self,
                query,
                query_weight,
                query_output,
                query_shape,
                key,
                key_weight,
                key_output,
                key_shape,
                value,
                table_index,
                cuda_shape,
                position,
                epsilon,
                _theta,
            );
        }
        launch_non_q8_fused_span(
            self,
            query,
            query_weight,
            query_output,
            query_shape,
            key,
            key_weight,
            key_output,
            key_shape,
            value,
            table_index,
            cuda_shape,
            cache_kind,
            position,
            epsilon,
        )
    }

    fn verify_qk_norm_rope_kv_append(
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
        shape: AttentionShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.profile_launches(2);
        let scratch = self.rope_scratch.as_mut().ok_or_else(|| {
            BackendError::operation("launch verifier QK RMSNorm RoPE", "RoPE is not configured")
        })?;
        let shape = attention_shape(shape)?;
        launch_verify_qk_norm_rope_kv_append(
            &self.stream,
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
            shape,
            start_position,
            positions,
            scratch,
            epsilon,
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
        shape: AttentionShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.ensure_span_execution_allowed()?;
        let (cuda_shape, cache_kind, table_index) =
            prepare_verify_qk_span(self, target, shape, start_position, positions)?;
        self.profile_launches(2);
        launch_backend_verify_span_qk(
            self,
            query,
            query_weight,
            query_output,
            query_shape,
            key,
            key_weight,
            key_output,
            key_shape,
            value,
            cuda_shape,
            cache_kind,
            start_position,
            positions,
            table_index,
            epsilon,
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
        self.profile_launches(1);
        rms_norm_residual(
            &self.stream,
            left.f32()?,
            right.f32()?,
            weight.f32()?,
            output.f32_mut()?,
            vector_shape(shape)?,
            epsilon,
        )
        .map_err(|error| cuda_error("launch residual RMSNorm", error))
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
        self.profile_launches(1);
        rms_norm_residual_store(
            &self.stream,
            left.f32()?,
            right.f32()?,
            weight.f32()?,
            residual.f32_mut()?,
            output.f32_mut()?,
            vector_shape(shape)?,
            epsilon,
        )
        .map_err(|error| cuda_error("launch stored residual RMSNorm", error))
    }

    fn rope(
        &mut self,
        values: &mut Self::Buffer,
        position: usize,
        shape: RopeShape,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        let scratch = self.rope_scratch.as_ref().ok_or_else(|| {
            BackendError::operation("launch configured RoPE", "RoPE is not configured")
        })?;
        rope_at_frequencies(
            &self.stream,
            values.f32_mut()?,
            position,
            rope_shape(shape)?,
            scratch,
        )
        .map_err(|error| cuda_error("launch RoPE", error))
    }

    fn rope_position(
        &mut self,
        values: &mut Self::Buffer,
        position: Position<'_, Self::Buffer>,
        shape: RopeShape,
        _theta: f32,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        let scratch = configured_rope_scratch(self)?;
        let shape = rope_shape(shape)?;
        let result = match position {
            Position::Host(position) => {
                rope_at_frequencies(&self.stream, values.f32_mut()?, position, shape, scratch)
            }
            Position::Device(position) => rope_at_frequencies_device_position(
                &self.stream,
                values.f32_mut()?,
                position.u32()?,
                shape,
                scratch,
            ),
        };
        map_cuda_result(result, "launch positioned RoPE")
    }

    fn swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        swiglu(&self.stream, gate.f32()?, up.f32()?, output.f32_mut()?)
            .map_err(|error| cuda_error("launch SwiGLU", error))
    }

    fn residual_add(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        residual_add(&self.stream, left.f32()?, right.f32()?, output.f32_mut()?)
            .map_err(|error| cuda_error("launch residual add", error))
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
        self.profile_launches(1);
        let shape = attention_shape(shape)?;
        launch_kv_append(
            &self.stream,
            key,
            value,
            key_cache,
            value_cache,
            shape,
            position,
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
        let shape = attention_shape(shape)?;
        launch_kv_append_chunk(KvAppendChunk {
            stream: &self.stream,
            key,
            value,
            key_cache,
            value_cache,
            shape,
            start_position,
            tokens,
        })
    }

    fn kv_append_span(
        &mut self,
        key: &Self::Buffer,
        value: &Self::Buffer,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        self.ensure_span_execution_allowed()?;
        let logical_shape = shape;
        let cuda_shape = attention_shape(logical_shape)?;
        validate_span_host_position(&target, logical_shape, position)?;
        let (descriptor, allocation, owners, key_cache, value_cache) =
            write_span_descriptor(target, logical_shape)?;
        if matches!(position, Position::Device(_)) {
            self.arm_span_error(shape.max_context());
        }
        let cache_kind = matching_span_storage("append KV span", key_cache, value_cache)?;
        validate_q8_span_shape(cache_kind, logical_shape)?;
        let table_index = self.retain_span_table(
            std::slice::from_ref(&descriptor),
            std::slice::from_ref(&allocation),
            std::slice::from_ref(&owners),
        )?;
        owners.mark_f32_written();
        self.profile_launches(1);
        let (table, span_error) = retained_span_table_with_error(
            self.graph_capture_active,
            &self.graph_span_tables,
            &self.eager_span_tables,
            &mut self.span_error,
            table_index,
        )?;
        launch_kv_span(
            &self.stream,
            key,
            value,
            table,
            cuda_shape,
            cache_kind,
            position,
            span_error,
            "append KV span",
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
        self.ensure_span_execution_allowed()?;
        let logical_shape = shape;
        let cuda_shape = attention_shape(logical_shape)?;
        validate_span_range(
            &target,
            logical_shape,
            start_position,
            tokens,
            "KV span append tokens",
        )?;
        let (descriptor, allocation, owners, key_cache, value_cache) =
            write_span_descriptor(target, logical_shape)?;
        let cache_kind = matching_span_storage("append KV span chunk", key_cache, value_cache)?;
        validate_q8_span_shape(cache_kind, logical_shape)?;
        let table_index = self.retain_span_table(
            std::slice::from_ref(&descriptor),
            std::slice::from_ref(&allocation),
            std::slice::from_ref(&owners),
        )?;
        owners.mark_f32_written();
        self.profile_launches(1);
        let table = self.retained_span_table(table_index)?;
        launch_kv_chunk_span(
            &self.stream,
            key,
            value,
            table,
            cuda_shape,
            cache_kind,
            start_position,
            tokens,
        )
    }

    fn prepare_kv_write_span(
        &mut self,
        target: KvWriteSpan<'_, Self::Buffer>,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        let (descriptor, allocation, owners, key_cache, value_cache) =
            write_span_descriptor(target, shape)?;
        let cache_kind = matching_span_storage("prepare KV write span", key_cache, value_cache)?;
        validate_q8_span_shape(cache_kind, shape)?;
        self.retain_span_table(
            std::slice::from_ref(&descriptor),
            std::slice::from_ref(&allocation),
            std::slice::from_ref(&owners),
        )?;
        Ok(())
    }

    fn prepare_kv_read_view(
        &mut self,
        cache: KvReadView<'_, Self::Buffer>,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        let _ = span_cache_kind(cache, shape)?;
        let table_input = read_span_descriptors(cache, shape)?;
        if self.has_retained_span_table(&table_input) {
            return Ok(());
        }
        self.retain_span_table_input(&table_input)?;
        Ok(())
    }

    fn prepare_attention_decode_batch_spans(
        &mut self,
        rows: &[AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        if rows.is_empty() {
            return Err(BackendError::Zero {
                field: "batch attention rows",
            });
        }
        if self.attention_batch_path.uses_native_kernel() && native_batch_rows(rows) {
            self.prepare_batch_decode_workspace(rows, self.attention_batch_path.uses_shared_reads())
        } else {
            for row in rows {
                let (cuda_shape, _, _, _) =
                    prepare_attention_decode_span(self, row.cache, row.shape, row.position)?;
                prepare_scalar_attention_scratch(self, row.shape, cuda_shape)?;
            }
            Ok(())
        }
    }

    fn attention_decode_batch_spans(
        &mut self,
        rows: &mut [AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        if rows.is_empty() {
            return Err(BackendError::Zero {
                field: "batch attention rows",
            });
        }
        self.ensure_span_execution_allowed()?;
        if !self.attention_batch_path.uses_native_kernel() || !native_batch_rows(rows) {
            return attention_decode_batch_scalar(self, rows);
        }
        self.dispatch_native_attention_decode_batch(rows)
    }

    fn retain_decode_graph_buffers(
        &mut self,
        buffers: &[&Self::Buffer],
    ) -> Result<(), BackendError> {
        self.retain_graph_buffer_owners(buffers)
    }

    fn begin_kv_graph_preflight(&mut self) -> Result<(), BackendError> {
        if self.graph_capture_active || self.graph_preflight_active {
            return Err(BackendError::operation(
                "prepare decode graph",
                "descriptor preflight is already active",
            ));
        }
        self.pending_graph_span_tables.clear();
        self.pending_graph_buffer_owners.clear();
        self.graph_preflight_active = true;
        Ok(())
    }

    fn end_kv_graph_preflight(&mut self, keep: bool) -> Result<(), BackendError> {
        if !self.graph_preflight_active {
            return Err(BackendError::operation(
                "finish decode graph preparation",
                "descriptor preflight is not active",
            ));
        }
        self.graph_preflight_active = false;
        if !keep {
            self.pending_graph_span_tables.clear();
        }
        Ok(())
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
        self.profile_launches(2);
        let cuda_shape = attention_shape(shape)?;
        let (prepared, output_key) = prepare_scalar_attention_scratch(self, shape, cuda_shape)?;
        run_attention_decode(
            self,
            query,
            key_cache,
            value_cache,
            output,
            shape,
            output_key,
            prepared,
            cuda_shape,
            position,
        )
    }

    fn attention_decode_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        self.ensure_span_execution_allowed()?;
        let (cuda_shape, cache_kind, table_index, mapped_tokens) =
            prepare_attention_decode_span(self, cache, shape, position)?;
        if matches!(position, Position::Device(_)) {
            self.arm_span_error(shape.max_context());
        }
        self.profile_launches(2);
        let (prepared, output_key) = prepare_scalar_attention_scratch(self, shape, cuda_shape)?;
        run_backend_attention_decode_span(
            self,
            query,
            output,
            shape,
            output_key,
            prepared,
            cuda_shape,
            cache_kind,
            table_index,
            position,
            mapped_tokens,
        )?;
        if prepared {
            self.mark_prepared_input(output_key, output)?;
        }
        Ok(())
    }

    fn verifier_attention_prepares_output(&self, shape: AttentionShape) -> bool {
        attention_shape(shape)
            .map(crate::cuda::verifier_attention_prepares_output)
            .unwrap_or(false)
    }

    fn verify_attention_supported(
        &self,
        shape: AttentionShape,
        dtype: leone::KvCacheDtype,
        positions: usize,
    ) -> bool {
        verify_attention_bytes(shape, dtype, positions).is_ok()
    }

    fn verify_attention_scratch_bytes(
        &self,
        shape: AttentionShape,
        dtype: leone::KvCacheDtype,
        positions: usize,
    ) -> Result<usize, BackendError> {
        verify_attention_bytes(shape, dtype, positions)
    }

    fn prepare_verify_attention(
        &mut self,
        shape: AttentionShape,
        dtype: leone::KvCacheDtype,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.verify_attention_scratch_bytes(shape, dtype, positions)?;
        let cuda_shape = attention_shape(shape)?;
        ensure_verify_attention_scratch(self, shape, cuda_shape, positions)?;
        let epilogue = crate::cuda::verifier_attention_prepares_output(cuda_shape);
        prepare_verify_attention_output(self, epilogue, shape, positions)
    }

    fn verify_attention(
        &mut self,
        query: &Self::Buffer,
        key_cache: &Self::Buffer,
        value_cache: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        start_position: usize,
        positions: usize,
    ) -> Result<(), BackendError> {
        let cuda_shape = attention_shape(shape)?;
        let (query, cache) = verifier_attention_inputs(query, key_cache, value_cache)?;
        self.profile_launches(2);
        ensure_verify_attention_scratch(self, shape, cuda_shape, positions)?;
        let prepares_output = crate::cuda::verifier_attention_prepares_output(cuda_shape);
        prepare_verify_attention_output(self, prepares_output, shape, positions)?;
        let scratch_key = (shape, positions);
        let scratch = self
            .verify_attention_scratch
            .get_mut(&scratch_key)
            .ok_or_else(|| {
                BackendError::operation("find verifier attention scratch", "missing entry")
            })?;
        let prepared_output = verifier_output_scratch(
            &mut self.gemm_rows_scratch,
            shape,
            positions,
            prepares_output,
            "find verifier attention q8_1 scratch",
        )?;
        map_cuda_result(
            crate::cuda::verify_attention(
                &self.stream,
                query,
                cache,
                output.f32_mut()?,
                scratch,
                prepared_output,
                cuda_shape,
                start_position,
                positions,
            ),
            "launch verifier attention",
        )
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
        self.ensure_span_execution_allowed()?;
        validate_span_attention_range(
            shape,
            cache.mapped_tokens(),
            start_position,
            positions,
            "span verifier positions",
        )?;
        let cuda_shape = attention_shape(shape)?;
        let cache_kind = span_cache_kind(cache, shape)?;
        let cache_kind = verifier_storage("read verifier KV cache", cache_kind)?;
        let table_index = self.retain_read_span_table(cache, shape)?;
        self.profile_launches(2);
        ensure_verify_attention_scratch(self, shape, cuda_shape, positions)?;
        let prepares_output = crate::cuda::verifier_attention_prepares_output(cuda_shape);
        prepare_verify_attention_output(self, prepares_output, shape, positions)?;
        run_backend_verify_attention_span(
            self,
            query,
            output,
            shape,
            positions,
            prepares_output,
            cuda_shape,
            cache_kind,
            table_index,
            start_position,
        )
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
        let cuda_shape = attention_shape(shape)?;
        ensure_attention_scratch(self, shape, cuda_shape)?;
        let handle = self.cublaslt.as_ref().ok_or_else(|| {
            BackendError::operation("run prefill attention", "cuBLASLt is not prepared")
        })?;
        let scratch = self.prefill_scratch.as_mut().ok_or_else(|| {
            BackendError::operation("run prefill attention", "prefill workspace is not prepared")
        })?;
        launch_attention_prefill(
            handle,
            &self.stream,
            query,
            key_cache,
            value_cache,
            output,
            cuda_shape,
            start_position,
            tokens,
            scratch,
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
        CudaBackend::attention_prefill_spans(
            self,
            query,
            cache,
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
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        launch_embed_gather(&self.stream, table, row, output, shape)
    }

    fn embed_gather_batch(
        &mut self,
        table: &Self::Buffer,
        rows: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_layout("prefill embedding table", shape.layout()?, table.layout)?;
        embedding_gather_batch(
            &self.stream,
            table.bytes()?,
            rows.u32()?,
            output.f32_mut()?,
            quant_shape(shape)?,
            tokens,
        )
        .map_err(|error| cuda_error("launch prefill embedding gather", error))
    }

    fn copy_f32_row(
        &mut self,
        input: &Self::Buffer,
        row: usize,
        columns: usize,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        copy_f32_row(&self.stream, input.f32()?, row, columns, output.f32_mut()?)
            .map_err(|error| cuda_error("copy prefill output row", error))
    }

    fn write_f32_row(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        row: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        write_f32_row(&self.stream, input.f32()?, output.f32_mut()?, row, columns)
            .map_err(|error| cuda_error("write batch input row", error))
    }

    fn argmax(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.profile_launches(2);
        let elements = input.layout.elements();
        if !self.argmax_scratch.contains_key(&elements) {
            let scratch = ArgmaxScratch::new(&self.context, elements)
                .map_err(|error| cuda_error("allocate argmax scratch", error))?;
            self.argmax_scratch.insert(elements, scratch);
        }
        let scratch = self
            .argmax_scratch
            .get_mut(&elements)
            .ok_or_else(|| BackendError::operation("find argmax scratch", "missing entry"))?;
        argmax(&self.stream, input.f32()?, output.u32_mut()?, scratch)
            .map_err(|error| cuda_error("launch argmax", error))
    }

    fn synchronize(&mut self) -> Result<(), BackendError> {
        self.finish_device_work("synchronize CUDA")
    }

    fn decode_graph_supported(&self) -> bool {
        !self.attention_batch_path.uses_native_kernel()
    }

    fn begin_decode_graph(&mut self) -> Result<(), BackendError> {
        if !self.decode_graph_supported() {
            return Err(BackendError::operation(
                "begin decode graph",
                "native batched attention uses eager workspaces",
            ));
        }
        if self.graph_preflight_active {
            self.pending_graph_buffer_owners.clear();
            return Err(BackendError::operation(
                "prepare decode graph",
                "descriptor preflight is still active",
            ));
        }
        let staged_tables = !self.pending_graph_span_tables.is_empty();
        if self.pending_graph_buffer_owners.is_empty() {
            return Err(BackendError::operation(
                "prepare decode graph",
                "dynamic graph buffers were not retained",
            ));
        }
        if let Err(error) = self.retain_backend_graph_dependencies() {
            self.pending_graph_buffer_owners.clear();
            return Err(error);
        }
        if let Err(error) = self.retire_decode_graph() {
            self.pending_graph_buffer_owners.clear();
            return Err(error);
        }
        self.capture_graph_buffer_owners = std::mem::take(&mut self.pending_graph_buffer_owners);
        self.stage_decode_graph_tables(staged_tables);
        self.start_graph_capture()
    }

    fn end_decode_graph(&mut self) -> Result<(), BackendError> {
        if !self.graph_capture_active {
            return Err(BackendError::operation(
                "end decode graph",
                "decode graph capture is not active",
            ));
        }
        self.prepared_gemv_inputs.clear();
        let owners = std::mem::take(&mut self.capture_graph_buffer_owners);
        let graph = match self.stream.end_graph_capture_with_owners(owners) {
            Ok(graph) => graph,
            Err(error) => {
                self.graph_capture_active = false;
                self.graph_span_tables.clear();
                self.graph_has_f32_spans = false;
                return Err(cuda_error("end decode graph", error));
            }
        };
        self.graph_capture_active = false;
        self.decode_graph = Some(graph);
        self.untracked.graph_objects = self
            .untracked
            .graph_objects
            .checked_add(1)
            .expect("graph object count overflow");
        Ok(())
    }

    fn replay_decode_graph(&mut self) -> Result<(), BackendError> {
        if let Some(max_context) = self.decode_graph_span_max_context {
            self.arm_span_error(max_context);
        }
        let graph = self.decode_graph.as_ref().ok_or_else(|| {
            BackendError::operation("replay decode graph", "no graph has been captured")
        })?;
        self.prepared_gemv_inputs.clear();
        if self.graph_has_f32_spans {
            for table in &self.graph_span_tables {
                table.mark_f32_owners_written();
            }
        }
        graph
            .launch(&self.stream)
            .map_err(|error| cuda_error("replay decode graph", error))
    }

    fn drop_decode_graph(&mut self) -> Result<(), BackendError> {
        if self.graph_capture_active {
            return Err(BackendError::operation(
                "drop decode graph",
                "decode graph capture is active",
            ));
        }
        self.stream
            .synchronize()
            .map_err(|error| cuda_error("retire decode graph", error))?;
        if self.decode_graph.take().is_some() {
            self.untracked.graph_objects = self
                .untracked
                .graph_objects
                .checked_sub(1)
                .expect("graph object count underflow");
        }
        self.capture_graph_buffer_owners.clear();
        self.pending_graph_buffer_owners.clear();
        self.graph_span_tables.clear();
        self.graph_has_f32_spans = false;
        self.pending_graph_span_tables.clear();
        self.retire_eager_decode_workspaces();
        self.decode_graph_span_max_context = None;
        self.graph_preflight_active = false;
        self.clear_span_error()
    }

    fn increment_u32(&mut self, buffer: &mut Self::Buffer) -> Result<(), BackendError> {
        self.profile_launches(1);
        increment_u32_scalar(&self.stream, buffer.u32_mut()?)
            .map_err(|error| cuda_error("increment u32", error))
    }

    fn begin_decode_profile(&mut self, operations: usize) -> Result<(), BackendError> {
        if self.decode_profiler.is_some() {
            return Err(BackendError::operation(
                "begin decode profile",
                "a decode profile is already active",
            ));
        }
        let event_count = operations
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "decode profile event count",
            })?;
        let mut events = Vec::with_capacity(event_count);
        for _ in 0..event_count {
            events.push(
                Event::new(&self.context)
                    .map_err(|error| cuda_error("create decode profile event", error))?,
            );
        }
        self.untracked.execution_events = self
            .untracked
            .execution_events
            .checked_add(
                u64::try_from(event_count).map_err(|_| BackendError::SizeOverflow {
                    field: "decode profile event count",
                })?,
            )
            .ok_or(BackendError::SizeOverflow {
                field: "tracked decode profile events",
            })?;
        self.decode_profiler = Some(CudaDecodeProfiler {
            events,
            operations: Vec::with_capacity(operations),
            kernel_launches: 0,
            h2d_copies: 0,
            ring_copies_at_start: self.upload_ring.copy_count(),
            d2h_copies: 0,
            stream_synchronizations: 0,
        });
        Ok(())
    }

    fn profile_decode_op(&mut self, op: DecodeOp) -> Result<(), BackendError> {
        let Some(profiler) = &mut self.decode_profiler else {
            return Ok(());
        };
        let event = profiler
            .events
            .get_mut(profiler.operations.len())
            .ok_or_else(|| {
                BackendError::operation("record decode profile", "operation capacity exceeded")
            })?;
        event
            .record(&self.stream)
            .map_err(|error| cuda_error("record decode profile event", error))?;
        profiler.operations.push(ProfileOperation {
            class: op,
            gemvs: [None; 3],
        });
        Ok(())
    }

    fn end_decode_profile(
        &mut self,
        steps: usize,
        wall_duration: Duration,
    ) -> Result<Option<DecodeProfile>, BackendError> {
        let Some(mut profiler) = self.decode_profiler.take() else {
            return Ok(None);
        };
        self.untracked.execution_events = self
            .untracked
            .execution_events
            .checked_sub(u64::try_from(profiler.events.len()).map_err(|_| {
                BackendError::SizeOverflow {
                    field: "decode profile event count",
                }
            })?)
            .ok_or(BackendError::SizeOverflow {
                field: "tracked decode profile events",
            })?;
        let operation_count = profiler.operations.len();
        finish_decode_profile(&self.stream, &mut profiler, operation_count)?;
        let DecodeProfileCollections {
            gpu_duration_by_op,
            gemv_by_shape,
        } = collect_decode_profile(&profiler)?;
        Ok(Some(DecodeProfile {
            steps,
            wall_duration,
            gpu_duration_by_op,
            gemv_by_shape,
            kernel_launches: profiler.kernel_launches,
            h2d_copies: profiler.h2d_copies + self.upload_ring.copy_count()
                - profiler.ring_copies_at_start,
            d2h_copies: profiler.d2h_copies,
            stream_synchronizations: profiler.stream_synchronizations,
        }))
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if self.graph_capture_active {
            let owners = std::mem::take(&mut self.capture_graph_buffer_owners);
            let graph = self.stream.end_graph_capture_with_owners(owners).ok();
            self.graph_capture_active = false;
            drop(graph);
        }
        let _ = self.stream.synchronize();
        self.readback_u32.take();
        self.decode_graph.take();
        self.capture_graph_buffer_owners.clear();
        self.pending_graph_buffer_owners.clear();
        self.graph_span_tables.clear();
        self.pending_graph_span_tables.clear();
        self.eager_span_tables.clear();
    }
}

#[cfg(test)]
mod tests;
