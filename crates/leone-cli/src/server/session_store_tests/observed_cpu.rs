use leone::backend::*;
use leone::{CpuBackend, CpuBuffer, HostStaging};
use std::num::NonZeroUsize;

pub(super) struct ObservedCpuBackend {
    cpu: CpuBackend,
    pub(super) widths: Vec<usize>,
}

impl ObservedCpuBackend {
    pub(super) fn new() -> Self {
        Self {
            cpu: CpuBackend::new(),
            widths: Vec::new(),
        }
    }
}

macro_rules! delegate_cpu {
    (shared { $(fn $shared:ident(&self $(, $arg:ident: $ty:ty)* $(,)?) -> $result:ty;)* }
     mutable { $(fn $mutable:ident(&mut self $(, $mut_arg:ident: $mut_ty:ty)* $(,)?) -> $mut_result:ty;)* }) => {
        $(fn $shared(&self, $($arg: $ty),*) -> $result {
            self.cpu.$shared($($arg),*)
        })*
        $(fn $mutable(&mut self, $($mut_arg: $mut_ty),*) -> $mut_result {
            self.cpu.$mutable($($mut_arg),*)
        })*
    };
}

impl Backend for ObservedCpuBackend {
    type Buffer = CpuBuffer;

    fn max_batch_size(&self) -> NonZeroUsize {
        NonZeroUsize::new(5).unwrap()
    }

    fn embed_gather(
        &mut self,
        table: &Self::Buffer,
        row: &Self::Buffer,
        output: &mut Self::Buffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        self.cpu.embed_gather(table, row, output, shape)?;
        self.widths.push(1);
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
        self.cpu
            .embed_gather_batch(table, rows, output, shape, tokens)?;
        self.widths.push(tokens);
        Ok(())
    }

    delegate_cpu! {
        shared {
            fn name(&self) -> &'static str;
            fn determinism(&self) -> Determinism;
            fn verify_supported(&self) -> bool;
            fn memory_accounting(&self) -> MemoryAccounting;
            fn device_to_host_transfers(&self) -> u64;
            fn memory_tracker_root(&self) -> MemoryTrackerRoot;
            fn validate_buffer_owner(&self, _buffer: &Self::Buffer) -> Result<(), BackendError>;
            fn buffer_layout(&self, buffer: &Self::Buffer) -> BufferLayout;
        }
        mutable {
            fn kv_append_span(
                &mut self,
                key: &Self::Buffer,
                value: &Self::Buffer,
                target: KvWriteSpan<'_, Self::Buffer>,
                shape: AttentionShape,
                position: Position<'_, Self::Buffer>,
            ) -> Result<(), BackendError>;
            fn kv_append_chunk_span(
                &mut self,
                key: &Self::Buffer,
                value: &Self::Buffer,
                target: KvWriteSpan<'_, Self::Buffer>,
                shape: AttentionShape,
                start_position: usize,
                tokens: usize,
            ) -> Result<(), BackendError>;
            fn attention_decode_spans(
                &mut self,
                query: &Self::Buffer,
                cache: KvReadView<'_, Self::Buffer>,
                output: &mut Self::Buffer,
                shape: AttentionShape,
                position: Position<'_, Self::Buffer>,
            ) -> Result<(), BackendError>;
            fn attention_prefill_spans(
                &mut self,
                query: &Self::Buffer,
                cache: KvReadView<'_, Self::Buffer>,
                output: &mut Self::Buffer,
                shape: AttentionShape,
                start_position: usize,
                tokens: usize,
            ) -> Result<(), BackendError>;
            fn allocation_context(&mut self) -> Result<&mut AllocationContext, BackendError>;
            fn classify_buffer(
                &mut self,
                buffer: &Self::Buffer,
                class: MemoryClass,
            ) -> Result<(), BackendError>;
            fn set_memory_tracker(&mut self, tracker: MemoryTracker) -> Result<(), BackendError>;
            fn set_memory_budget(&mut self, budget: MemoryBudget) -> Result<(), BackendError>;
            fn allocate_classified(
                &mut self,
                layout: BufferLayout,
                class: MemoryClass,
            ) -> Result<Self::Buffer, BackendError>;
            fn memory_capacity(&mut self) -> Result<MemoryCapacity, BackendError>;
            fn upload(&mut self, layout: BufferLayout, bytes: &[u8]) -> Result<Self::Buffer, BackendError>;
            fn clone_buffer(&mut self, source: &Self::Buffer) -> Result<Self::Buffer, BackendError>;
            fn download_buffer(&mut self, source: &Self::Buffer) -> Result<BufferSnapshot, BackendError>;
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
            ) -> Result<(), BackendError>;
            fn configure_rope_with_host_staging(
                &mut self,
                head_dim: usize,
                theta: f32,
                frequency_factors: Option<&[f32]>,
                pairing: RopePairing,
                staging: &HostStaging,
            ) -> Result<(), BackendError>;
            fn write_u32(&mut self, buffer: &mut Self::Buffer, values: &[u32]) -> Result<(), BackendError>;
            fn read_u32(&mut self, buffer: &Self::Buffer, values: &mut [u32]) -> Result<(), BackendError>;
            fn read_f16(&mut self, buffer: &Self::Buffer, values: &mut [u16]) -> Result<(), BackendError>;
            fn read_f32(&mut self, buffer: &Self::Buffer, values: &mut [f32]) -> Result<(), BackendError>;
            fn prefill_gemm(
                &mut self,
                weights: &Self::Buffer,
                input: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: QuantMatrix,
                tokens: usize,
            ) -> Result<(), BackendError>;
            fn gemm_rows(
                &mut self,
                _weights: &Self::Buffer,
                _input: &Self::Buffer,
                _output: &mut Self::Buffer,
                _shape: QuantMatrix,
                _positions: usize,
            ) -> Result<(), BackendError>;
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
            ) -> Result<(), BackendError>;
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
            ) -> Result<(), BackendError>;
            fn gemm_rows_residual(
                &mut self,
                _weights: &Self::Buffer,
                _input: &Self::Buffer,
                _residual: &Self::Buffer,
                _output: &mut Self::Buffer,
                _shape: QuantMatrix,
                _positions: usize,
            ) -> Result<(), BackendError>;
            fn gemv(
                &mut self,
                weights: &Self::Buffer,
                input: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: QuantMatrix,
            ) -> Result<(), BackendError>;
            fn gemv_residual(
                &mut self,
                weights: &Self::Buffer,
                input: &Self::Buffer,
                residual: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: QuantMatrix,
            ) -> Result<(), BackendError>;
            fn rms_norm(
                &mut self,
                input: &Self::Buffer,
                weight: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: VectorShape,
                epsilon: f32,
            ) -> Result<(), BackendError>;
            fn rms_norm_residual(
                &mut self,
                left: &Self::Buffer,
                right: &Self::Buffer,
                weight: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: VectorShape,
                epsilon: f32,
            ) -> Result<(), BackendError>;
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
            fn kv_append(
                &mut self,
                key: &Self::Buffer,
                value: &Self::Buffer,
                key_cache: &mut Self::Buffer,
                value_cache: &mut Self::Buffer,
                shape: AttentionShape,
                position: Position<'_, Self::Buffer>,
            ) -> Result<(), BackendError>;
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
            fn attention_decode_batch_spans(
                &mut self,
                rows: &mut [AttentionDecodeRow<'_, Self::Buffer>],
            ) -> Result<(), BackendError>;
            fn attention_decode(
                &mut self,
                query: &Self::Buffer,
                key_cache: &Self::Buffer,
                value_cache: &Self::Buffer,
                output: &mut Self::Buffer,
                shape: AttentionShape,
                position: Position<'_, Self::Buffer>,
            ) -> Result<(), BackendError>;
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
            fn copy_f32_row(
                &mut self,
                input: &Self::Buffer,
                row: usize,
                columns: usize,
                output: &mut Self::Buffer,
            ) -> Result<(), BackendError>;
            fn write_f32_row(
                &mut self,
                input: &Self::Buffer,
                output: &mut Self::Buffer,
                row: usize,
                columns: usize,
            ) -> Result<(), BackendError>;
            fn argmax(
                &mut self,
                input: &Self::Buffer,
                output: &mut Self::Buffer,
            ) -> Result<(), BackendError>;
            fn synchronize(&mut self) -> Result<(), BackendError>;
        }
    }
}
