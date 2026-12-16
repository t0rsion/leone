use crate::backend::{
    at_least_len, check_layout, exact_len, reserve_rope_host_bytes, storage_error,
    validate_positive, AllocationContext, HostStaging, MemoryAccounting, MemoryAllocation,
    MemoryBudget, MemoryClass, MemoryTopology, MemoryTracker, MemoryTrackerRoot, Rows,
};
#[cfg(test)]
use crate::PrefillMethod;
use crate::{
    AttentionShape, Backend, BackendError, BufferLayout, BufferSnapshot, BufferStorage,
    Determinism, KvReadView, KvWriteSpan, MemoryCapacity, Position, QuantFormat, QuantMatrix,
    RopePairing, RopeShape, VectorShape,
};
use half::f16;
use leone_gguf::ref_dequant;
use rayon::prelude::*;
use std::ops::Range;

mod draft_ops;
pub mod hybrid_layer;
mod hybrid_ops;
mod kernels;
pub(crate) mod math;
mod recurrent;
mod storage;
mod verify_ops;

use kernels::*;
use storage::*;

#[cfg(test)]
#[path = "cpu/argmax_tests.rs"]
mod argmax_tests;

/// An opaque buffer owned by the scalar CPU backend.
#[derive(Debug)]
pub struct CpuBuffer {
    layout: BufferLayout,
    storage: CpuStorage,
    allocation: MemoryAllocation,
}

#[derive(Debug)]
enum CpuStorage {
    Bytes(Vec<u8>),
    F16(Vec<f16>),
    F32(Vec<f32>),
    U32(Vec<u32>),
}

impl CpuBuffer {
    #[cfg(test)]
    pub(crate) fn allocation_identity(&self) -> u64 {
        self.allocation.identity()
    }

    fn f16_mut(&mut self) -> Result<&mut [f16], BackendError> {
        match &mut self.storage {
            CpuStorage::F16(values) => Ok(values),
            _ => Err(storage_error("write f16", self.layout.storage())),
        }
    }

    fn f32(&self) -> Result<&[f32], BackendError> {
        match &self.storage {
            CpuStorage::F32(values) => Ok(values),
            _ => Err(storage_error("read f32", self.layout.storage())),
        }
    }

    fn f32_mut(&mut self) -> Result<&mut [f32], BackendError> {
        match &mut self.storage {
            CpuStorage::F32(values) => Ok(values),
            _ => Err(storage_error("write f32", self.layout.storage())),
        }
    }

    fn u32(&self) -> Result<&[u32], BackendError> {
        match &self.storage {
            CpuStorage::U32(values) => Ok(values),
            _ => Err(storage_error("read u32", self.layout.storage())),
        }
    }

    fn u32_mut(&mut self) -> Result<&mut [u32], BackendError> {
        match &mut self.storage {
            CpuStorage::U32(values) => Ok(values),
            _ => Err(storage_error("write u32", self.layout.storage())),
        }
    }

    fn bytes(&self) -> Result<&[u8], BackendError> {
        match &self.storage {
            CpuStorage::Bytes(values) => Ok(values),
            _ => Err(storage_error("read quantized bytes", self.layout.storage())),
        }
    }

    fn bytes_mut(&mut self) -> Result<&mut [u8], BackendError> {
        match &mut self.storage {
            CpuStorage::Bytes(values) => Ok(values),
            _ => Err(storage_error(
                "write quantized bytes",
                self.layout.storage(),
            )),
        }
    }
}

/// The scalar reference implementation of the backend contract.
#[derive(Debug, Default)]
pub struct CpuBackend {
    q8_1_activations: bool,
    rope_inverse_frequencies: Vec<f64>,
    rope_host_allocation: Option<MemoryAllocation>,
    rope_pairing: RopePairing,
    memory: MemoryTracker,
    #[cfg(test)]
    allocation_fail_after: Option<usize>,
    #[cfg(test)]
    pub(crate) fail_next_read_u32_at: bool,
    #[cfg(test)]
    pub(crate) attention_probe: Option<AttentionProbe>,
    #[cfg(test)]
    pub(crate) completion_probe: Option<CompletionProbe>,
    #[cfg(test)]
    pub(crate) model_configuration_calls: Vec<(crate::ModelArchitecture, u64)>,
    #[cfg(test)]
    pub(crate) preflight_probe: Option<PreflightProbe>,
    #[cfg(test)]
    pub(crate) graph_capture: bool,
    #[cfg(test)]
    test_batch_size: Option<std::num::NonZeroUsize>,
    #[cfg(test)]
    pub(crate) verification_probe: Option<VerificationProbe>,
    #[cfg(test)]
    prefill_routing_stub: bool,
    #[cfg(test)]
    pub(crate) sampling_events: Option<Vec<SamplingEvent>>,
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SamplingEvent {
    Argmax,
    ReadF32(usize),
    ReadU32(usize),
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct CompletionProbe {
    pub(crate) calls: usize,
    pub(crate) fail: bool,
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct VerificationProbe {
    pub(crate) fail_qkv: bool,
    pub(crate) fail_ffn: bool,
    pub(crate) fail_drop: bool,
    pub(crate) fail_drop_forever: bool,
    pub(crate) drop_graph_calls: usize,
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct AttentionProbe {
    pub(crate) events: Vec<AttentionEvent>,
    pub(crate) prepare_fail_after: Option<usize>,
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct PreflightProbe {
    pub(crate) end_keep_calls: usize,
    pub(crate) fail_end_keep: bool,
    pub(crate) begin_live_bytes: Option<u64>,
    pub(crate) begin_live_allocations: Option<u64>,
    pub(crate) drop_calls: usize,
    pub(crate) graph_buffer: Option<CpuBuffer>,
    pub(crate) fail_drop_before_release: bool,
    pub(crate) fail_drop_after_release: bool,
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AttentionEvent {
    Prepare { rows: usize, device_positions: bool },
    Append,
    Dispatch { rows: usize },
    Scatter,
}

impl CpuBackend {
    /// Creates a scalar CPU backend with no declared memory limit.
    pub fn new() -> Self {
        Self::with_memory_budget(MemoryBudget::Unlimited)
    }

    /// Creates a scalar CPU backend with an owned-allocation budget.
    pub fn with_memory_budget(budget: MemoryBudget) -> Self {
        Self::with_memory_tracker(MemoryTracker::new(budget))
    }

    /// Creates a scalar CPU backend with a caller-owned allocation tracker.
    pub fn with_memory_tracker(memory: MemoryTracker) -> Self {
        Self {
            q8_1_activations: false,
            rope_inverse_frequencies: Vec::new(),
            rope_host_allocation: None,
            rope_pairing: RopePairing::HalfSplit,
            memory,
            #[cfg(test)]
            allocation_fail_after: None,
            #[cfg(test)]
            fail_next_read_u32_at: false,
            #[cfg(test)]
            attention_probe: None,
            #[cfg(test)]
            completion_probe: None,
            #[cfg(test)]
            model_configuration_calls: Vec::new(),
            #[cfg(test)]
            preflight_probe: None,
            #[cfg(test)]
            graph_capture: false,
            #[cfg(test)]
            test_batch_size: None,
            #[cfg(test)]
            verification_probe: None,
            #[cfg(test)]
            prefill_routing_stub: false,
            #[cfg(test)]
            sampling_events: None,
        }
    }

    /// Creates a diagnostic CPU backend that emulates CUDA q8_1 activations.
    ///
    /// The quantizer uses 32-value blocks and stores each scale as `f16`.
    /// This mode isolates activation quantization from other backend differences.
    pub fn with_q8_1_activations() -> Self {
        Self {
            q8_1_activations: true,
            ..Self::new()
        }
    }

    #[cfg(test)]
    pub(crate) fn fail_allocations_after(&mut self, allocations: usize) {
        self.allocation_fail_after = Some(allocations);
    }

    #[cfg(test)]
    fn record_sampling_event(&mut self, event: SamplingEvent) {
        if let Some(events) = self.sampling_events.as_mut() {
            events.push(event);
        }
    }

    #[cfg(test)]
    pub(crate) fn clear_allocation_failure(&mut self) {
        self.allocation_fail_after = None;
    }

    #[cfg(test)]
    pub(crate) fn set_test_batch_size(&mut self, size: usize) {
        self.test_batch_size = std::num::NonZeroUsize::new(size);
    }

    #[cfg(test)]
    pub(crate) fn enable_prefill_routing_stub(&mut self) {
        self.prefill_routing_stub = true;
    }

    #[cfg(test)]
    fn record_attention_event(&mut self, event: AttentionEvent) {
        if let Some(probe) = self.attention_probe.as_mut() {
            probe.events.push(event);
        }
    }

    #[cfg(test)]
    fn fail_attention_preparation(&mut self) -> Result<(), BackendError> {
        let remaining = self
            .attention_probe
            .as_mut()
            .and_then(|probe| probe.prepare_fail_after.as_mut());
        if let Some(remaining) = remaining {
            if *remaining == 0 {
                return Err(BackendError::operation(
                    "prepare CPU batch attention",
                    "injected preparation failure",
                ));
            }
            *remaining -= 1;
        }
        Ok(())
    }

    #[cfg(test)]
    fn fail_qkv_verification(&mut self) -> Result<(), BackendError> {
        if let Some(probe) = self.verification_probe.as_mut() {
            if probe.fail_qkv {
                probe.fail_qkv = false;
                return Err(BackendError::operation(
                    "run CPU batch QKV",
                    "injected QKV failure",
                ));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn fail_ffn_verification(&mut self) -> Result<(), BackendError> {
        if let Some(probe) = self.verification_probe.as_mut() {
            if probe.fail_ffn {
                probe.fail_ffn = false;
                return Err(BackendError::operation(
                    "run CPU batch FFN",
                    "injected FFN failure",
                ));
            }
        }
        Ok(())
    }
}

impl Backend for CpuBackend {
    #[cfg(test)]
    fn configure_model(&mut self, architecture: crate::ModelArchitecture) {
        self.model_configuration_calls
            .push((architecture, self.memory.snapshot().allocations));
    }

    #[cfg(test)]
    fn begin_kv_graph_preflight(&mut self) -> Result<(), BackendError> {
        if let Some(probe) = self.preflight_probe.as_mut() {
            let memory = self.memory.snapshot();
            probe.begin_live_bytes = Some(memory.live_bytes);
            probe.begin_live_allocations = Some(memory.live_allocations);
        }
        Ok(())
    }

    #[cfg(test)]
    fn end_kv_graph_preflight(&mut self, keep: bool) -> Result<(), BackendError> {
        if let Some(probe) = self.preflight_probe.as_mut() {
            if keep {
                probe.end_keep_calls += 1;
                if probe.fail_end_keep {
                    return Err(BackendError::operation(
                        "finish CPU KV graph preflight",
                        "injected finalization failure",
                    ));
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn decode_graph_supported(&self) -> bool {
        self.graph_capture
    }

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
        #[cfg(test)]
        self.fail_qkv_verification()?;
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
        #[cfg(test)]
        self.fail_ffn_verification()?;
        self.gemm_rows(first_weights, input, first_output, first_shape, positions)?;
        self.gemm_rows(
            second_weights,
            input,
            second_output,
            second_shape,
            positions,
        )
    }

    #[cfg(test)]
    fn begin_decode_graph(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    #[cfg(test)]
    fn end_decode_graph(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    #[cfg(test)]
    fn replay_decode_graph(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    #[cfg(test)]
    fn drop_decode_graph(&mut self) -> Result<(), BackendError> {
        if let Some(probe) = self.preflight_probe.as_mut() {
            if probe.fail_drop_before_release {
                return Err(BackendError::operation(
                    "drop CPU decode graph",
                    "injected pre-release failure",
                ));
            }
            probe.drop_calls += 1;
            probe.graph_buffer.take();
            if probe.fail_drop_after_release {
                return Err(BackendError::operation(
                    "drop CPU decode graph",
                    "injected post-release failure",
                ));
            }
        }
        if let Some(probe) = self.verification_probe.as_mut() {
            probe.drop_graph_calls += 1;
            if probe.fail_drop || probe.fail_drop_forever {
                probe.fail_drop = false;
                return Err(BackendError::operation(
                    "drop CPU decode graph",
                    "injected graph retirement failure",
                ));
            }
        }
        Ok(())
    }

    fn configure_rope(
        &mut self,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        pairing: RopePairing,
    ) -> Result<(), BackendError> {
        let inverse = build_rope_inverse_frequencies(head_dim, theta, frequency_factors)?;
        self.rope_inverse_frequencies = inverse;
        self.rope_host_allocation = None;
        self.rope_pairing = pairing;
        Ok(())
    }

    fn configure_rope_with_host_staging(
        &mut self,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        pairing: RopePairing,
        staging: &HostStaging,
    ) -> Result<(), BackendError> {
        let reservation = reserve_rope_host_bytes(staging, head_dim)?;
        let inverse = build_rope_inverse_frequencies(head_dim, theta, frequency_factors)?;
        let allocation = reservation
            .map(|reservation| reservation.commit())
            .transpose()?;
        self.rope_inverse_frequencies = inverse;
        self.rope_host_allocation = allocation;
        self.rope_pairing = pairing;
        Ok(())
    }

    type Buffer = CpuBuffer;

    fn name(&self) -> &'static str {
        if self.q8_1_activations {
            "cpu-q8_1"
        } else {
            "cpu"
        }
    }

    fn max_batch_size(&self) -> std::num::NonZeroUsize {
        #[cfg(test)]
        if let Some(size) = self.test_batch_size {
            return size;
        }
        std::num::NonZeroUsize::new(1).expect("one is nonzero")
    }

    fn determinism(&self) -> Determinism {
        Determinism::FixedOrder
    }

    fn recurrent_supported(&self) -> bool {
        true
    }

    fn dflash2_primitives_supported(&self) -> bool {
        true
    }

    fn grouped_dynamic_convolution(
        &mut self,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        inputs: crate::backend::GroupedConvInputs<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: crate::backend::GroupedConvShape,
        phase: crate::backend::DraftConvPhase,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        plan.validate_rows(shape.rows())?;
        draft_ops::grouped_dynamic_convolution(inputs, output, shape, phase)
    }

    fn selector_top_k(
        &mut self,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        logits: &Self::Buffer,
        ids: &mut Self::Buffer,
        unary: &mut Self::Buffer,
        shape: crate::backend::SelectorShape,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        plan.validate_rows(shape.rows())?;
        draft_ops::selector_top_k(logits, ids, unary, shape)
    }

    fn conditional_selector(
        &mut self,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        inputs: crate::backend::ConditionalSelectorInputs<'_, Self::Buffer>,
        output: crate::backend::ConditionalSelectorOutputs<'_, Self::Buffer>,
        step: crate::backend::SelectorStep,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        plan.validate_rows(step.shape().rows())?;
        draft_ops::conditional_selector(inputs, output, step)
    }

    fn draft_primitives_supported(&self) -> bool {
        true
    }

    fn dense_project(
        &mut self,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::backend::DenseProjection,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        plan.validate_rows(shape.batch_rows())?;
        draft_ops::dense_project(weights, input, output, shape)
    }

    fn copy_f32_rows(
        &mut self,
        source: &Self::Buffer,
        destination: &mut Self::Buffer,
        copy: crate::backend::F32RowCopy,
    ) -> Result<(), BackendError> {
        draft_ops::copy_f32_rows(source, destination, copy)
    }

    fn block_attention(
        &mut self,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        input: crate::backend::BlockAttentionInputs<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: crate::backend::BlockAttentionShape,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        plan.validate_attention(shape)?;
        draft_ops::block_attention(input, output, shape)
    }

    fn prepare_draft_execution(
        &mut self,
        spec: crate::backend::DraftExecutionSpec,
    ) -> Result<crate::backend::DraftExecutionPlan<Self::Buffer>, BackendError> {
        draft_ops::prepare_execution(self, spec)
    }

    fn draft_rope(
        &mut self,
        values: &mut Self::Buffer,
        plan: &crate::backend::DraftExecutionPlan<Self::Buffer>,
        batch: crate::backend::DraftRotaryBatch,
    ) -> Result<(), BackendError> {
        draft_ops::validate_plan(self, plan)?;
        draft_ops::rotary(values, plan, batch)
    }

    fn hybrid_activation_supported(&self) -> bool {
        true
    }

    fn quantized_gemv_supported(&self, format: QuantFormat) -> bool {
        match format {
            QuantFormat::Q4K | QuantFormat::Q6K | QuantFormat::Q8Zero => true,
        }
    }

    fn quantized_embedding_supported(&self, format: QuantFormat) -> bool {
        match format {
            QuantFormat::Q4K | QuantFormat::Q6K | QuantFormat::Q8Zero => true,
        }
    }

    fn hybrid_attention_supported(
        &self,
        shape: AttentionShape,
        dtype: crate::KvCacheDtype,
    ) -> bool {
        shape.query_elements().and_then(BufferLayout::f32).is_ok()
            && shape
                .cache_elements()
                .and_then(|count| dtype.layout(count))
                .is_ok()
            && (dtype != crate::KvCacheDtype::Q8 || shape.head_dim().is_multiple_of(32))
    }

    fn split_query_gate(
        &mut self,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        gate: &mut Self::Buffer,
        shape: crate::backend::QueryGateShape,
    ) -> Result<(), BackendError> {
        hybrid_ops::split_query_gate(input, query, gate, shape)
    }

    fn sigmoid_gate(
        &mut self,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: VectorShape,
    ) -> Result<(), BackendError> {
        hybrid_ops::sigmoid_gate(input, gate, output, shape)
    }

    fn head_norm_rope(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::backend::HeadNormRopeShape,
        position: crate::backend::MropePosition<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let positions = match position {
            crate::backend::MropePosition::Text(position) => [self.resolve_position(position)?; 3],
            crate::backend::MropePosition::Axes(positions) => positions,
        };
        hybrid_ops::head_norm_rope(input, weights, output, shape, positions)
    }

    fn unpack_recurrent_qkv(
        &mut self,
        input: &Self::Buffer,
        query: &mut Self::Buffer,
        key: &mut Self::Buffer,
        value: &mut Self::Buffer,
        layout: crate::backend::HeadLayout,
    ) -> Result<(), BackendError> {
        hybrid_ops::unpack_recurrent_qkv(input, query, key, value, layout)
    }

    fn reorder_recurrent_values(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        layout: crate::backend::HeadLayout,
        direction: crate::backend::HeadDirection,
    ) -> Result<(), BackendError> {
        hybrid_ops::reorder_recurrent_values(input, output, layout, direction)
    }

    fn recurrent_gates(
        &mut self,
        inputs: crate::backend::RecurrentGateInputs<'_, Self::Buffer>,
        log_decay: &mut Self::Buffer,
        beta: &mut Self::Buffer,
        layout: crate::backend::HeadLayout,
    ) -> Result<(), BackendError> {
        hybrid_ops::recurrent_gates(inputs, log_decay, beta, layout)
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
        hybrid_ops::gated_rms_norm(input, gate, weights, output, shape, epsilon)
    }

    fn recurrent_gated_delta(
        &mut self,
        step: crate::GatedDeltaStep<'_, Self::Buffer>,
        state: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::GatedDeltaShape,
    ) -> Result<(), BackendError> {
        recurrent::gated_delta(step, state, output, shape)
    }

    fn recurrent_transition_scratch_bytes(&self) -> Result<usize, BackendError> {
        Ok(0)
    }

    fn prepare_recurrent_transitions(&mut self) -> Result<(), BackendError> {
        Ok(())
    }

    fn recurrent_gated_delta_into(
        &mut self,
        step: crate::GatedDeltaStep<'_, Self::Buffer>,
        previous: &Self::Buffer,
        next: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::GatedDeltaShape,
    ) -> Result<(), BackendError> {
        recurrent::gated_delta_into(step, previous, next, output, shape)
    }

    fn causal_conv_silu(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        history: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::CausalConvShape,
    ) -> Result<(), BackendError> {
        recurrent::causal_conv_silu(input, weights, history, output, shape)
    }

    fn causal_conv_silu_into(
        &mut self,
        input: &Self::Buffer,
        weights: &Self::Buffer,
        previous: &Self::Buffer,
        next: &mut Self::Buffer,
        output: &mut Self::Buffer,
        shape: crate::CausalConvShape,
    ) -> Result<(), BackendError> {
        recurrent::causal_conv_silu_into(input, weights, previous, next, output, shape)
    }

    #[cfg(test)]
    fn prefill_method(&self) -> PrefillMethod {
        if self.prefill_routing_stub {
            PrefillMethod::ChunkedGpu
        } else {
            PrefillMethod::SequentialDecode
        }
    }

    #[cfg(test)]
    fn hybrid_prefill_supported(&self) -> bool {
        self.prefill_routing_stub
    }

    #[cfg(test)]
    fn decode_equivalent_prefill_supported(&self) -> bool {
        self.prefill_routing_stub
    }

    fn verify_supported(&self) -> bool {
        true
    }

    fn verify_attention_supported(
        &self,
        shape: AttentionShape,
        dtype: crate::KvCacheDtype,
        positions: usize,
    ) -> bool {
        crate::backend::validate_verify_attention_admission(shape, positions).is_ok()
            && self.hybrid_attention_supported(shape, dtype)
    }

    fn verify_attention_scratch_bytes(
        &self,
        shape: AttentionShape,
        dtype: crate::KvCacheDtype,
        positions: usize,
    ) -> Result<usize, BackendError> {
        crate::backend::validate_verify_attention_admission(shape, positions)?;
        if !self.hybrid_attention_supported(shape, dtype) {
            return Err(BackendError::operation(
                "plan verifier attention",
                "the backend does not support this attention shape or KV dtype",
            ));
        }
        Ok(0)
    }

    fn gemm_rows(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        verify_ops::gemv(
            weights,
            input,
            None,
            output,
            shape,
            positions,
            self.q8_1_activations,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_residual(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        positions: usize,
    ) -> Result<(), BackendError> {
        verify_ops::gemv(
            weights,
            input,
            Some(residual),
            output,
            shape,
            positions,
            self.q8_1_activations,
        )
    }

    fn memory_accounting(&self) -> MemoryAccounting {
        self.memory.snapshot()
    }

    fn allocation_context(&mut self) -> Result<&mut AllocationContext, BackendError> {
        Ok(self.memory.allocation_context())
    }

    fn device_to_host_transfers(&self) -> u64 {
        self.memory.device_to_host_transfers()
    }

    fn memory_tracker_root(&self) -> MemoryTrackerRoot {
        self.memory.root()
    }

    fn memory_topology(&self) -> MemoryTopology {
        MemoryTopology::Unified
    }

    fn validate_buffer_owner(&self, buffer: &Self::Buffer) -> Result<(), BackendError> {
        if buffer.allocation.belongs_to(&self.memory) {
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

    fn memory_capacity(&mut self) -> Result<MemoryCapacity, BackendError> {
        Ok(MemoryCapacity::Unbounded)
    }

    fn allocate_classified(
        &mut self,
        layout: BufferLayout,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        #[cfg(test)]
        if let Some(remaining) = self.allocation_fail_after.as_mut() {
            if *remaining == 0 {
                return Err(BackendError::operation(
                    "allocate CPU buffer",
                    "injected allocation failure",
                ));
            }
            *remaining -= 1;
        }
        let bytes = u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
            field: "CPU buffer bytes",
        })?;
        let reservation = self.memory.reserve(class, bytes)?;
        let storage = allocate_cpu_storage(layout)?;
        let allocation = reservation.commit()?;
        Ok(CpuBuffer {
            layout,
            storage,
            allocation,
        })
    }

    fn upload(&mut self, layout: BufferLayout, bytes: &[u8]) -> Result<Self::Buffer, BackendError> {
        exact_len("uploaded bytes", layout.bytes(), bytes.len())?;
        let tracked_bytes =
            u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
                field: "CPU buffer bytes",
            })?;
        let reservation = self
            .memory
            .reserve(MemoryClass::ModelWeight, tracked_bytes)?;
        let storage = parse_cpu_storage(layout, bytes)?;
        let allocation = reservation.commit()?;
        Ok(CpuBuffer {
            layout,
            storage,
            allocation,
        })
    }

    fn clone_buffer(&mut self, source: &Self::Buffer) -> Result<Self::Buffer, BackendError> {
        let class = source.allocation.class();
        let bytes =
            u64::try_from(source.layout.bytes()).map_err(|_| BackendError::SizeOverflow {
                field: "CPU buffer bytes",
            })?;
        let reservation = self.memory.reserve(class, bytes)?;
        let storage = clone_cpu_storage(&source.storage)?;
        let allocation = reservation.commit()?;
        Ok(CpuBuffer {
            layout: source.layout,
            storage,
            allocation,
        })
    }

    fn buffer_layout(&self, buffer: &Self::Buffer) -> BufferLayout {
        buffer.layout
    }

    fn download_buffer(&mut self, source: &Self::Buffer) -> Result<BufferSnapshot, BackendError> {
        let bytes = encode_cpu_storage(&source.storage, source.layout.bytes())?;
        let snapshot = BufferSnapshot::new(source.layout, bytes)?;
        self.memory.record_device_to_host_transfer();
        Ok(snapshot)
    }

    fn restore_buffer_classified(
        &mut self,
        source: &BufferSnapshot,
        class: MemoryClass,
    ) -> Result<Self::Buffer, BackendError> {
        let layout = source.layout();
        let bytes = u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
            field: "CPU buffer bytes",
        })?;
        let reservation = self.memory.reserve(class, bytes)?;
        let storage = parse_cpu_storage(layout, source.bytes())?;
        let allocation = reservation.commit()?;
        Ok(CpuBuffer {
            layout,
            storage,
            allocation,
        })
    }

    fn write_u32(&mut self, buffer: &mut Self::Buffer, values: &[u32]) -> Result<(), BackendError> {
        let destination = buffer.u32_mut()?;
        exact_len("u32 write", destination.len(), values.len())?;
        destination.copy_from_slice(values);
        Ok(())
    }

    fn read_u32(&mut self, buffer: &Self::Buffer, values: &mut [u32]) -> Result<(), BackendError> {
        #[cfg(test)]
        self.record_sampling_event(SamplingEvent::ReadU32(values.len()));
        let source = buffer.u32()?;
        exact_len("u32 read", source.len(), values.len())?;
        values.copy_from_slice(source);
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_u32_at(
        &mut self,
        buffer: &Self::Buffer,
        offset: usize,
        host: &mut [u32],
    ) -> Result<(), BackendError> {
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_read_u32_at) {
            return Err(BackendError::operation(
                "read u32 at",
                "injected read failure",
            ));
        }
        let source = buffer.u32()?;
        let range = u32_range("u32 read range", offset, host.len(), source.len())?;
        host.copy_from_slice(&source[range]);
        #[cfg(test)]
        self.record_sampling_event(SamplingEvent::ReadU32(host.len()));
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_f16(&mut self, buffer: &Self::Buffer, values: &mut [u16]) -> Result<(), BackendError> {
        let source = match &buffer.storage {
            CpuStorage::F16(source) => source,
            _ => return Err(storage_error("read f16", buffer.layout.storage())),
        };
        exact_len("f16 read", source.len(), values.len())?;
        for (destination, source) in values.iter_mut().zip(source) {
            *destination = source.to_bits();
        }
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn read_f32(&mut self, buffer: &Self::Buffer, values: &mut [f32]) -> Result<(), BackendError> {
        #[cfg(test)]
        self.record_sampling_event(SamplingEvent::ReadF32(values.len()));
        let source = buffer.f32()?;
        exact_len("f32 read", source.len(), values.len())?;
        values.copy_from_slice(source);
        self.memory.record_device_to_host_transfer();
        Ok(())
    }

    fn prefill_gemm(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        let (input, output) = prefill_gemm_buffers(weights, input, output, shape, tokens)?;
        let quantized_input = self.q8_1_activations.then(|| emulate_q8_1(input));
        let input = quantized_input.as_deref().unwrap_or(input);
        gemm_rows(input, output, weights.bytes()?, shape, shape.row_bytes()?)
    }

    fn gemv(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        let (input, output) = gemv_buffers(weights, input, output, shape)?;
        let quantized_input = self.q8_1_activations.then(|| emulate_q8_1(input));
        let input = quantized_input.as_deref().unwrap_or(input);
        gemv_rows(input, output, weights.bytes()?, shape, shape.row_bytes()?)?;
        Ok(())
    }

    fn gemv_residual(
        &mut self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        residual: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        self.gemv(weights, input, output, shape)?;
        let residual = residual.f32()?;
        let output = output.f32_mut()?;
        exact_len("GEMV residual", output.len(), residual.len())?;
        for (output, residual) in output.iter_mut().zip(residual) {
            *output += residual;
        }
        Ok(())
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
        let input = input.f32()?;
        let weight = weight.f32()?;
        let output = output.f32_mut()?;
        let elements = shape.elements()?;
        exact_len("RMSNorm input", elements, input.len())?;
        exact_len("RMSNorm weight", shape.columns(), weight.len())?;
        exact_len("RMSNorm output", elements, output.len())?;
        rms_norm_rows(input, weight, output, shape, epsilon);
        Ok(())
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
        let RmsResidualBuffers {
            left,
            right,
            weight,
            output,
        } = rms_residual_buffers(left, right, weight, output)?;
        validate_rms_residual_lengths(left, right, weight, output, shape)?;
        rms_residual_rows(left, right, weight, output, shape, epsilon);
        Ok(())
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
        let RmsResidualStoreBuffers {
            left,
            right,
            weight,
            residual,
            output,
        } = rms_residual_store_buffers(left, right, weight, residual, output)?;
        validate_rms_residual_store_lengths(left, right, weight, residual, output, shape)?;
        rms_residual_store_rows(left, right, weight, residual, output, shape, epsilon);
        Ok(())
    }

    fn rope(
        &mut self,
        values: &mut Self::Buffer,
        position: usize,
        shape: RopeShape,
        _theta: f32,
    ) -> Result<(), BackendError> {
        let values = values.f32_mut()?;
        exact_len("RoPE values", shape.elements()?, values.len())?;
        let half = shape.head_dim() / 2;
        exact_len(
            "RoPE inverse frequencies",
            half,
            self.rope_inverse_frequencies.len(),
        )?;
        rope_values(
            values,
            position,
            shape,
            half,
            &self.rope_inverse_frequencies,
            self.rope_pairing,
        )?;
        Ok(())
    }

    fn swiglu(
        &mut self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let gate = gate.f32()?;
        let up = up.f32()?;
        let output = output.f32_mut()?;
        exact_len("SwiGLU up", gate.len(), up.len())?;
        exact_len("SwiGLU output", gate.len(), output.len())?;
        for ((destination, gate), up) in output.iter_mut().zip(gate).zip(up) {
            *destination = (*gate / (1.0 + math::exp(-*gate))) * *up;
        }
        Ok(())
    }

    fn residual_add(
        &mut self,
        left: &Self::Buffer,
        right: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let left = left.f32()?;
        let right = right.f32()?;
        let output = output.f32_mut()?;
        exact_len("residual right", left.len(), right.len())?;
        exact_len("residual output", left.len(), output.len())?;
        for ((destination, left), right) in output.iter_mut().zip(left).zip(right) {
            *destination = left + right;
        }
        Ok(())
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
        let position = self.resolve_position(position)?;
        validate_kv_position(position, shape)?;
        let (key, value, cached) = kv_append_buffers(key, value, shape)?;
        let spec = KvChunkSpec::new(cached, shape, position, 1);
        append_kv_by_storage(key, value, key_cache, value_cache, spec, "write KV cache")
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
        validate_kv_chunk_position(start_position, tokens, shape)?;
        let (key, value, cached) = kv_append_chunk_buffers(key, value, shape, tokens)?;
        let spec = KvChunkSpec::new(cached, shape, start_position, tokens);
        append_kv_by_storage(
            key,
            value,
            key_cache,
            value_cache,
            spec,
            "write prefill KV cache",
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
        #[cfg(test)]
        self.record_attention_event(AttentionEvent::Append);
        let position = self.resolve_position(position)?;
        validate_kv_position(position, shape)?;
        let local_position = target.local_position(position)?;
        let physical_shape = shape.with_max_context(target.capacity_token_count())?;
        let (key, value, _) = kv_append_buffers(key, value, shape)?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        validate_kv_span_buffers(key_cache, value_cache, physical_shape)?;
        let spec = KvChunkSpec::new(
            physical_shape.cache_elements()?,
            physical_shape,
            local_position,
            1,
        );
        append_kv_by_storage(key, value, key_cache, value_cache, spec, "write KV cache")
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
        if tokens == 0 {
            return Err(BackendError::Zero {
                field: "KV append tokens",
            });
        }
        let (physical_shape, local_start) =
            prepare_kv_chunk_span(&target, shape, start_position, tokens)?;
        let (key, value, _) = kv_append_chunk_buffers(key, value, shape, tokens)?;
        let (key_cache, value_cache, _, _) = target.into_parts();
        validate_kv_span_buffers(key_cache, value_cache, physical_shape)?;
        let spec = KvChunkSpec::new(
            physical_shape.cache_elements()?,
            physical_shape,
            local_start,
            tokens,
        );
        append_kv_by_storage(
            key,
            value,
            key_cache,
            value_cache,
            spec,
            "write span KV cache",
        )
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
        let position = self.resolve_position(position)?;
        let context_length = position.checked_add(1).ok_or(BackendError::SizeOverflow {
            field: "attention context length",
        })?;
        if !(1..=shape.max_context()).contains(&context_length) {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: shape.max_context(),
            });
        }
        let query = query.f32()?;
        let output = output.f32_mut()?;
        validate_attention_buffers(query, output, key_cache, value_cache, shape)?;
        if key_cache.layout.storage() != value_cache.layout.storage() {
            return Err(BackendError::operation(
                "read KV cache",
                "key and value storage differ",
            ));
        }
        attention_rows(
            query,
            key_cache,
            value_cache,
            output,
            shape,
            context_length - 1..context_length,
            ("read attention key cache", "read attention value cache"),
        )?;
        Ok(())
    }

    #[cfg(test)]
    fn prepare_attention_decode_batch_spans(
        &mut self,
        rows: &[crate::AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        self.record_attention_event(AttentionEvent::Prepare {
            rows: rows.len(),
            device_positions: rows
                .iter()
                .all(|row| matches!(row.position, Position::Device(_))),
        });
        self.fail_attention_preparation()?;
        for row in rows {
            self.prepare_kv_read_view(row.cache, row.shape)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn attention_decode_batch_spans(
        &mut self,
        rows: &mut [crate::AttentionDecodeRow<'_, Self::Buffer>],
    ) -> Result<(), BackendError> {
        self.record_attention_event(AttentionEvent::Dispatch { rows: rows.len() });
        for row in rows {
            self.attention_decode_spans(row.query, row.cache, row.output, row.shape, row.position)?;
        }
        Ok(())
    }

    fn attention_decode_spans(
        &mut self,
        query: &Self::Buffer,
        cache: KvReadView<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        shape: AttentionShape,
        position: Position<'_, Self::Buffer>,
    ) -> Result<(), BackendError> {
        let position = self.resolve_position(position)?;
        let context_length = position.checked_add(1).ok_or(BackendError::SizeOverflow {
            field: "attention context length",
        })?;
        if context_length > shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: shape.max_context(),
            });
        }
        if context_length > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: cache.mapped_tokens(),
            });
        }
        let query = query.f32()?;
        let output = output.f32_mut()?;
        validate_span_attention_buffers(query, output, &cache, shape, 1)?;
        attention_span_rows(query, &cache, output, shape, position..context_length)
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
        let end_position = validate_attention_range(
            start_position,
            tokens,
            &[shape.max_context()],
            "prefill attention end position",
        )?;
        let query = query.f32()?;
        let output = output.f32_mut()?;
        validate_prefill_attention_buffers(query, output, key_cache, value_cache, shape, tokens)?;
        if key_cache.layout.storage() != value_cache.layout.storage() {
            return Err(BackendError::operation(
                "read prefill KV cache",
                "key and value storage differ",
            ));
        }
        attention_rows(
            query,
            key_cache,
            value_cache,
            output,
            shape,
            start_position..end_position,
            (
                "read prefill attention key cache",
                "read prefill attention value cache",
            ),
        )?;
        Ok(())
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
        if tokens == 0 {
            return Err(BackendError::Zero {
                field: "prefill attention tokens",
            });
        }
        let end_position = validate_attention_range(
            start_position,
            tokens,
            &[shape.max_context(), cache.mapped_tokens()],
            "prefill attention end position",
        )?;
        let query = query.f32()?;
        let output = output.f32_mut()?;
        let (query, output) = prefill_span_buffers(query, output, shape, tokens)?;
        validate_span_attention_buffers(query, output, &cache, shape, tokens)?;
        attention_span_rows(query, &cache, output, shape, start_position..end_position)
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
        if positions == 0 {
            return Err(BackendError::Zero {
                field: "verifier attention positions",
            });
        }
        let end_position = validate_attention_range(
            start_position,
            positions,
            &[shape.max_context(), cache.mapped_tokens()],
            "verifier attention end position",
        )?;
        let query = query.f32()?;
        let output = output.f32_mut()?;
        validate_span_attention_buffers(query, output, &cache, shape, positions)?;
        attention_span_rows(query, &cache, output, shape, start_position..end_position)
    }

    fn embed_gather(
        &mut self,
        table: &Self::Buffer,
        row: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        let rows = row.u32()?;
        let row = embedding_row(rows, shape.rows())?;
        check_layout("embedding table", shape.layout()?, table.layout)?;
        let table = table.bytes()?;
        let output = output.f32_mut()?;
        exact_len("embedding output", shape.columns(), output.len())?;
        let row_bytes = shape.row_bytes()?;
        let start = row * row_bytes;
        let decoded = dequant(
            &table[start..start + row_bytes],
            shape.columns(),
            shape.format(),
        )?;
        output.copy_from_slice(&decoded);
        Ok(())
    }

    fn embed_gather_batch(
        &mut self,
        table: &Self::Buffer,
        rows: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        let EmbedBatchBuffers {
            rows,
            table,
            output,
            row_bytes,
        } = embed_batch_buffers(table, rows, output, shape, tokens)?;
        embed_rows_batch(rows, table, output, shape, row_bytes, tokens)?;
        Ok(())
    }

    fn copy_f32_row(
        &mut self,
        input: &Self::Buffer,
        row: usize,
        columns: usize,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let input = input.f32()?;
        let output = output.f32_mut()?;
        exact_len("copied f32 row output", columns, output.len())?;
        let start = row.checked_mul(columns).ok_or(BackendError::SizeOverflow {
            field: "copied f32 row offset",
        })?;
        let end = start
            .checked_add(columns)
            .ok_or(BackendError::SizeOverflow {
                field: "copied f32 row end",
            })?;
        if end > input.len() {
            return Err(BackendError::RowOutOfBounds {
                row,
                rows: input.len() / columns,
            });
        }
        output.copy_from_slice(&input[start..end]);
        Ok(())
    }

    fn write_f32_row(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
        row: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        #[cfg(test)]
        self.record_attention_event(AttentionEvent::Scatter);
        let input = input.f32()?;
        exact_len("written f32 row input", columns, input.len())?;
        let output = output.f32_mut()?;
        let start = row.checked_mul(columns).ok_or(BackendError::SizeOverflow {
            field: "written f32 row offset",
        })?;
        let end = start
            .checked_add(columns)
            .ok_or(BackendError::SizeOverflow {
                field: "written f32 row end",
            })?;
        let rows = output.len() / columns;
        let target = output
            .get_mut(start..end)
            .ok_or(BackendError::RowOutOfBounds { row, rows })?;
        target.copy_from_slice(input);
        Ok(())
    }

    fn argmax(
        &mut self,
        input: &Self::Buffer,
        output: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        #[cfg(test)]
        self.record_sampling_event(SamplingEvent::Argmax);
        let input = input.f32()?;
        let output = output.u32_mut()?;
        exact_len("argmax output", 1, output.len())?;
        u32::try_from(input.len())
            .map_err(|error| BackendError::operation("validate argmax elements", error))?;
        output[0] = finite_argmax(input);
        Ok(())
    }

    fn argmax_rows(
        &mut self,
        input: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        let source = active_f32_rows(input)?;
        u32::try_from(input.width())
            .map_err(|error| BackendError::operation("validate argmax elements", error))?;
        let output = output.u32_mut()?;
        let range = u32_range("row u32 output", output_offset, input.rows(), output.len())?;
        for (row, word) in source.chunks_exact(input.width()).zip(&mut output[range]) {
            #[cfg(test)]
            self.record_sampling_event(SamplingEvent::Argmax);
            *word = finite_argmax(row);
        }
        Ok(())
    }

    fn logit_digest_rows(
        &mut self,
        logits: Rows<'_, Self::Buffer>,
        output: &mut Self::Buffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        let source = active_f32_rows(logits)?;
        let count = logits
            .rows()
            .checked_mul(8)
            .ok_or(BackendError::SizeOverflow {
                field: "logit digest words",
            })?;
        let output = output.u32_mut()?;
        let range = u32_range("row u32 output", output_offset, count, output.len())?;
        for (row, words) in source
            .chunks_exact(logits.width())
            .zip(output[range].chunks_exact_mut(8))
        {
            crate::backend::fallback::logit_digest_words(row, words);
        }
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), BackendError> {
        #[cfg(test)]
        if let Some(probe) = self.completion_probe.as_mut() {
            probe.calls += 1;
            if probe.fail {
                return Err(BackendError::operation(
                    "synchronize CPU backend",
                    "injected completion failure",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
