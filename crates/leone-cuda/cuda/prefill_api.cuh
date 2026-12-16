// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_dequant_k_f16(
    const uint8_t *weights,
    uint16_t *output,
    size_t rows,
    size_t columns,
    int format,
    void *stream) {
    const size_t elements = rows * columns;
    launch_dequant_f16(weights, output, elements, format,
                       reinterpret_cast<cudaStream_t>(stream));
    return static_cast<int>(launch_status());
}

extern "C" int ie_cublaslt_prefill_gemm(
    void *handle,
    const uint8_t *weights,
    const float *input,
    float *output,
    uint16_t *dequantized_weights,
    uint16_t *converted_input,
    size_t rows,
    size_t columns,
    size_t tokens,
    int format,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    const size_t weight_elements = rows * columns;
    const size_t input_elements = tokens * columns;
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    launch_dequant_f16(weights, dequantized_weights, weight_elements, format,
                       cuda_stream);
    f32_to_f16_kernel<<<element_grid(input_elements), kBlockThreads, 0,
                        cuda_stream>>>(
        input, reinterpret_cast<__half *>(converted_input), input_elements);
    if (cudaGetLastError() != cudaSuccess) {
        return static_cast<int>(CUBLAS_STATUS_EXECUTION_FAILED);
    }
    const cublasStatus_t status = prefill_matmul(
        static_cast<LeoneCublasLt *>(handle),
        reinterpret_cast<const __half *>(converted_input),
        reinterpret_cast<const __half *>(dequantized_weights),
        output, tokens, rows, columns, 1, 0, 0, 0, true, 1.0f,
        workspace, workspace_bytes, cuda_stream);
    return static_cast<int>(status);
}

extern "C" int ie_cublaslt_attention_prefill_f16(
    void *handle,
    const float *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    return static_cast<int>(launch_prefill_attention<true>(
        static_cast<LeoneCublasLt *>(handle), query, key_cache,
        value_cache, output, reinterpret_cast<__half *>(converted_query),
        scores, reinterpret_cast<__half *>(probabilities), head_output,
        nullptr, n_head, n_head_kv, head_dim, max_context, start_position,
        tokens, workspace, workspace_bytes,
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cublaslt_attention_prefill_f32(
    void *handle,
    const float *query,
    const float *key_cache,
    const float *value_cache,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    uint16_t *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    return static_cast<int>(launch_prefill_attention<false>(
        static_cast<LeoneCublasLt *>(handle), query, key_cache,
        value_cache, output, reinterpret_cast<__half *>(converted_query),
        scores, reinterpret_cast<__half *>(probabilities), head_output,
        reinterpret_cast<__half *>(converted_kv), n_head, n_head_kv,
        head_dim, max_context, start_position, tokens, workspace,
        workspace_bytes, reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cublaslt_attention_prefill_q8(
    void *handle,
    const uint8_t *key_cache,
    const uint8_t *value_cache,
    const float *query,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    uint16_t *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    const size_t context_length = start_position + tokens;
    const size_t compact_elements = n_head_kv * context_length * head_dim;
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    prefill_q8_cache_to_f16_kernel<<<
        element_grid(compact_elements), kBlockThreads, 0, cuda_stream>>>(
        reinterpret_cast<const Q8KVBlock *>(key_cache),
        reinterpret_cast<const Q8KVBlock *>(value_cache),
        reinterpret_cast<__half *>(converted_kv),
        reinterpret_cast<__half *>(converted_kv) + compact_elements,
        n_head_kv, head_dim, max_context, context_length);
    if (cudaGetLastError() != cudaSuccess) {
        return static_cast<int>(CUBLAS_STATUS_EXECUTION_FAILED);
    }
    return static_cast<int>(launch_prefill_attention<true>(
        static_cast<LeoneCublasLt *>(handle), query, converted_kv,
        converted_kv + compact_elements, output,
        reinterpret_cast<__half *>(converted_query), scores,
        reinterpret_cast<__half *>(probabilities), head_output, nullptr,
        n_head, n_head_kv, head_dim, context_length, start_position, tokens,
        workspace, workspace_bytes, cuda_stream));
}

extern "C" int ie_cublaslt_attention_prefill_spans_f16(
    void *handle,
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    uint16_t *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    return static_cast<int>(launch_prefill_attention_spans<true, false>(
        static_cast<LeoneCublasLt *>(handle), query, spans, span_count,
        output, reinterpret_cast<__half *>(converted_query), scores,
        reinterpret_cast<__half *>(probabilities), head_output,
        reinterpret_cast<__half *>(converted_kv), n_head, n_head_kv,
        head_dim, max_context, start_position, tokens, workspace,
        workspace_bytes, reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cublaslt_attention_prefill_spans_f32(
    void *handle,
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    uint16_t *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    return static_cast<int>(launch_prefill_attention_spans<false, false>(
        static_cast<LeoneCublasLt *>(handle), query, spans, span_count,
        output, reinterpret_cast<__half *>(converted_query), scores,
        reinterpret_cast<__half *>(probabilities), head_output,
        reinterpret_cast<__half *>(converted_kv), n_head, n_head_kv,
        head_dim, max_context, start_position, tokens, workspace,
        workspace_bytes, reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cublaslt_attention_prefill_spans_q8(
    void *handle,
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    uint16_t *converted_query,
    float *scores,
    uint16_t *probabilities,
    float *head_output,
    uint16_t *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    uint8_t *workspace,
    size_t workspace_bytes,
    void *stream) {
    return static_cast<int>(launch_prefill_attention_spans<false, true>(
        static_cast<LeoneCublasLt *>(handle), query, spans, span_count,
        output, reinterpret_cast<__half *>(converted_query), scores,
        reinterpret_cast<__half *>(probabilities), head_output,
        reinterpret_cast<__half *>(converted_kv), n_head, n_head_kv,
        head_dim, max_context, start_position, tokens, workspace,
        workspace_bytes, reinterpret_cast<cudaStream_t>(stream)));
}
