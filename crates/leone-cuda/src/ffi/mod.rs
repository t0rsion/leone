use std::ffi::{c_char, c_int, c_uint, c_void};

mod attention;
mod hybrid;
pub(crate) mod sampler;

pub(crate) use attention::*;
pub(crate) use hybrid::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DraftKvRows {
    pub keys: *const f32,
    pub values: *const f32,
    pub start: usize,
    pub rows: usize,
    pub offset: usize,
}

#[repr(C)]
pub(crate) struct DraftAttention {
    pub query: *const f32,
    pub spans: [DraftKvRows; 3],
    pub output: *mut f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub start: usize,
    pub rows: usize,
    pub window: usize,
    pub causal: c_int,
}

// SAFETY: Each declaration matches the `extern "C"` definition in
// `cuda/ie_cuda.cu` and its includes. The `cuda` module checks pointers and sizes.
unsafe extern "C" {
    pub(crate) fn ie_nvtx_push(name: *const c_char);
    pub(crate) fn ie_nvtx_pop();
    pub(crate) fn ie_launch_draft_dense_project(
        weights: *const u8,
        input: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        batch: usize,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_draft_copy_rows(
        source: *const f32,
        destination: *mut f32,
        rows: usize,
        width: usize,
        source_offset: usize,
        source_stride: usize,
        destination_offset: usize,
        destination_stride: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_draft_rope(
        values: *mut f32,
        frequencies: *const f32,
        rows: usize,
        heads: usize,
        head_dim: usize,
        start: usize,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_draft_attention(
        args: DraftAttention,
        validation_elements: usize,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;

    pub(crate) fn ie_cuda_error_string(code: c_int) -> *const c_char;
    pub(crate) fn ie_cuda_set_device(device: c_int) -> c_int;
    pub(crate) fn ie_cuda_initialize() -> c_int;
    pub(crate) fn ie_cuda_device_info(
        device: c_int,
        name: *mut c_char,
        name_capacity: usize,
        total_global_mem: *mut usize,
        compute_major: *mut c_int,
        compute_minor: *mut c_int,
        sm_count: *mut c_int,
        driver_version: *mut c_int,
        runtime_version: *mut c_int,
    ) -> c_int;

    pub(crate) fn ie_cuda_mem_get_info(free_bytes: *mut usize, total_bytes: *mut usize) -> c_int;
    pub(crate) fn ie_cuda_malloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    pub(crate) fn ie_cuda_malloc_mapped_host(
        device_pointer: *mut *mut c_void,
        host_pointer: *mut *mut c_void,
        bytes: usize,
    ) -> c_int;
    pub(crate) fn ie_cuda_free_host(pointer: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_zero_memory(pointer: *mut c_void, bytes: usize) -> c_int;
    pub(crate) fn ie_cuda_get_last_error() -> c_int;
    pub(crate) fn ie_cuda_free(pointer: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_host_alloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    pub(crate) fn ie_cuda_host_free(pointer: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_copy_h2d(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
    ) -> c_int;
    pub(crate) fn ie_cuda_copy_h2d_async(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_cuda_copy_d2h(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
    ) -> c_int;
    pub(crate) fn ie_cuda_copy_d2h_async(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_cuda_copy_d2d_async(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_cuda_stream_create(stream: *mut *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_stream_synchronize(stream: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_stream_is_capturing(stream: *mut c_void, capturing: *mut c_int) -> c_int;
    pub(crate) fn ie_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_graph_capture_begin(stream: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_graph_capture_end(stream: *mut c_void, graph: *mut *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_graph_launch(graph: *mut c_void, stream: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_graph_destroy(graph: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_query(event: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_create(event: *mut *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_create_disabled(event: *mut *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_destroy(event: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_synchronize(event: *mut c_void) -> c_int;
    pub(crate) fn ie_cuda_event_elapsed_ms(
        milliseconds: *mut f32,
        start: *mut c_void,
        end: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_cublaslt_error_string(code: c_int) -> *const c_char;
    pub(crate) fn ie_cublaslt_create(handle: *mut *mut c_void) -> c_int;
    pub(crate) fn ie_cublaslt_destroy(handle: *mut c_void) -> c_int;

    pub(crate) fn ie_launch_dequant_k_f16(
        weights: *const u8,
        output: *mut u16,
        rows: usize,
        columns: usize,
        format: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_cublaslt_prefill_gemm(
        handle: *mut c_void,
        weights: *const u8,
        input: *const f32,
        output: *mut f32,
        dequantized_weights: *mut u16,
        converted_input: *mut u16,
        rows: usize,
        columns: usize,
        tokens: usize,
        format: c_int,
        workspace: *mut u8,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub(crate) fn ie_launch_quantize_q8_1(
        input: *const f32,
        output: *mut u8,
        quantized_sums: *mut u32,
        elements: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q4_k_gemv(
        weights: *const u8,
        input: *const u8,
        quantized_sums: *const u32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q4_k_gemv_residual(
        weights: *const u8,
        input: *const u8,
        residual: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q4_k_gemv_multi(
        weights: *const u8,
        input: *const u8,
        residual: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        positions: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q4_k_gemv_pair(
        first_weights: *const u8,
        second_weights: *const u8,
        input: *const u8,
        quantized_sums: *const u32,
        first_output: *mut f32,
        second_output: *mut f32,
        first_rows: usize,
        second_rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q4_k_gemv_swiglu(
        gate_weights: *const u8,
        up_weights: *const u8,
        input: *const u8,
        gate_output: *mut f32,
        up_output: *mut f32,
        output: *mut f32,
        quantized_output: *mut u8,
        quantized_sums: *mut u32,
        epilogue_ready: *mut u32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q6_k_gemv(
        weights: *const u8,
        input: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q6_k_gemv_residual(
        weights: *const u8,
        input: *const u8,
        residual: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q6_k_gemv_multi(
        weights: *const u8,
        input: *const u8,
        residual: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        positions: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_q8_0_gemv_multi(
        weights: *const u8,
        input: *const u8,
        residual: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        positions: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_quant_gemv_group_multi(
        first_weights: *const u8,
        second_weights: *const u8,
        third_weights: *const u8,
        input: *const u8,
        first_output: *mut f32,
        second_output: *mut f32,
        third_output: *mut f32,
        first_rows: usize,
        second_rows: usize,
        third_rows: usize,
        columns: usize,
        first_q4: c_int,
        second_q4: c_int,
        third_q4: c_int,
        positions: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qkv_gemv(
        query_weights: *const u8,
        key_weights: *const u8,
        value_weights: *const u8,
        input: *const f32,
        quantized_input: *const u8,
        quantized_sums: *const u32,
        query: *mut f32,
        key: *mut f32,
        value: *mut f32,
        query_rows: usize,
        key_rows: usize,
        value_rows: usize,
        columns: usize,
        query_q4: c_int,
        key_q4: c_int,
        value_q4: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm(
        input: *const f32,
        weight: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm_q8_parallel(
        input: *const f32,
        weight: *const f32,
        output: *mut f32,
        quantized_output: *mut u8,
        quantized_sums: *mut u32,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm_residual(
        left: *const f32,
        right: *const f32,
        weight: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm_residual_store(
        left: *const f32,
        right: *const f32,
        weight: *const f32,
        residual: *mut f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm_rope(
        input: *const f32,
        weight: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        position: usize,
        epsilon: f32,
        theta: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rms_norm_rope_device_position(
        input: *const f32,
        weight: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        position: *const c_uint,
        epsilon: f32,
        theta: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        columns: usize,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        columns: usize,
        max_context: usize,
        position: usize,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_f16(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        columns: usize,
        max_context: usize,
        position: usize,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_device_position(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        columns: usize,
        max_context: usize,
        position: *const c_uint,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_f16_device_position(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        columns: usize,
        max_context: usize,
        position: *const c_uint,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_span(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        position: usize,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_span_f16(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        position: usize,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_span_device_position(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        position: *const c_uint,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_qk_norm_rope_kv_append_span_f16_device_position(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        position: *const c_uint,
        rope_table: *const f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_verify_qk_norm_rope_kv_append(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        columns: usize,
        max_context: usize,
        start_position: usize,
        positions: usize,
        inverse_frequencies: *const f64,
        rope_table: *mut f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_verify_qk_norm_rope_kv_append_f16(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        columns: usize,
        max_context: usize,
        start_position: usize,
        positions: usize,
        inverse_frequencies: *const f64,
        rope_table: *mut f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_verify_qk_norm_rope_kv_append_span(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        start_position: usize,
        positions: usize,
        inverse_frequencies: *const f64,
        rope_table: *mut f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_verify_qk_norm_rope_kv_append_span_f16(
        query: *const f32,
        query_weight: *const f32,
        query_output: *mut f32,
        query_rows: usize,
        key: *const f32,
        key_weight: *const f32,
        key_output: *mut f32,
        key_rows: usize,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        columns: usize,
        start_position: usize,
        positions: usize,
        inverse_frequencies: *const f64,
        rope_table: *mut f32,
        epsilon: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_prepare_rope_table(
        inverse_frequencies: *const f64,
        table: *mut f32,
        pairs: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_prepare_rope_table_device_position(
        inverse_frequencies: *const f64,
        table: *mut f32,
        pairs: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rope_neox(
        values: *mut f32,
        positions: *const c_uint,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        theta: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rope_at_frequencies(
        values: *mut f32,
        position: usize,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        inverse_frequencies: *const f64,
        adjacent_pairs: bool,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_rope_at_frequencies_device_position(
        values: *mut f32,
        position: *const c_uint,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        inverse_frequencies: *const f64,
        adjacent_pairs: bool,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_swiglu(
        gate: *const f32,
        up: *const f32,
        output: *mut f32,
        elements: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_swiglu_q8(
        gate: *const f32,
        up: *const f32,
        output: *mut f32,
        quantized_output: *mut u8,
        quantized_sums: *mut u32,
        elements: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_residual_add(
        left: *const f32,
        right: *const f32,
        output: *mut f32,
        elements: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_write_u32(
        output: *mut c_uint,
        value: c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_increment_u32(output: *mut c_uint, stream: *mut c_void) -> c_int;
    pub(crate) fn ie_launch_kv_append(
        key: *const f32,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_device_position(
        key: *const f32,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_f16(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_f16_device_position(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_q8(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u8,
        value_cache: *mut u8,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_q8_device_position(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u8,
        value_cache: *mut u8,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk(
        key: *const f32,
        value: *const f32,
        key_cache: *mut f32,
        value_cache: *mut f32,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk_f16(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u16,
        value_cache: *mut u16,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk_q8(
        key: *const f32,
        value: *const f32,
        key_cache: *mut u8,
        value_cache: *mut u8,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span_device_position(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span_f16(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span_f16_device_position(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span_q8(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_span_q8_device_position(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        position: *const c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk_span(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk_span_f16(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_kv_append_chunk_span_q8(
        key: *const f32,
        value: *const f32,
        target: *const crate::cuda::KvSpanDescriptor,
        n_head_kv: usize,
        head_dim: usize,
        start_position: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q4_k(
        table: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        row: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q6_k(
        table: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        row: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q8_0(
        table: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        row: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q4_k_device_row(
        table: *const u8,
        row: *const c_uint,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q6_k_device_row(
        table: *const u8,
        row: *const c_uint,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q8_0_device_row(
        table: *const u8,
        row: *const c_uint,
        output: *mut f32,
        rows: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q4_k_batch(
        table: *const u8,
        rows: *const c_uint,
        output: *mut f32,
        table_rows: usize,
        columns: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q6_k_batch(
        table: *const u8,
        rows: *const c_uint,
        output: *mut f32,
        table_rows: usize,
        columns: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_embedding_q8_0_batch(
        table: *const u8,
        rows: *const c_uint,
        output: *mut f32,
        table_rows: usize,
        columns: usize,
        tokens: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_copy_f32_row(
        input: *const f32,
        output: *mut f32,
        row: usize,
        columns: usize,
        stream: *mut c_void,
    ) -> c_int;

    pub(crate) fn ie_validate_device_position(
        position: *const c_uint,
        max_context: usize,
        mapped_tokens: usize,
        error: *mut c_uint,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_validate_device_span_position(
        position: *const c_uint,
        target: *const crate::cuda::KvSpanDescriptor,
        max_context: usize,
        error: *mut c_uint,
        stream: *mut c_void,
    ) -> c_int;

    pub(crate) fn ie_launch_argmax(
        input: *const f32,
        elements: usize,
        rows: usize,
        output: *mut c_uint,
        output_offset: usize,
        partial_values: *mut f32,
        partial_indices: *mut c_uint,
        stream: *mut c_void,
    ) -> c_int;
}
