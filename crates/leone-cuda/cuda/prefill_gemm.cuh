// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
struct PrefillMatmulResources {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatrixLayout_t d_layout = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
};

void prefill_matmul_cleanup(PrefillMatmulResources *resources) {
    if (resources->preference != nullptr) {
        cublasLtMatmulPreferenceDestroy(resources->preference);
    }
    if (resources->d_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(resources->d_layout);
    }
    if (resources->c_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(resources->c_layout);
    }
    if (resources->b_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(resources->b_layout);
    }
    if (resources->a_layout != nullptr) {
        cublasLtMatrixLayoutDestroy(resources->a_layout);
    }
    if (resources->operation != nullptr) {
        cublasLtMatmulDescDestroy(resources->operation);
    }
}

cublasStatus_t prefill_matmul_create_operation(
    PrefillMatmulResources *resources,
    bool transpose_b) {
    cublasStatus_t status = cublasLtMatmulDescCreate(
        &resources->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    const cublasOperation_t trans_a = CUBLAS_OP_N;
    const cublasOperation_t trans_b =
        transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    status = cublasLtMatmulDescSetAttribute(
        resources->operation, CUBLASLT_MATMUL_DESC_TRANSA,
        &trans_a, sizeof(trans_a));
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(
            resources->operation, CUBLASLT_MATMUL_DESC_TRANSB,
            &trans_b, sizeof(trans_b));
    }
    return status;
}

cublasStatus_t prefill_matmul_create_layouts(
    PrefillMatmulResources *resources,
    size_t m,
    size_t n,
    size_t k,
    bool transpose_b) {
    const size_t b_rows = transpose_b ? n : k;
    const size_t b_columns = transpose_b ? k : n;
    cublasStatus_t status = cublasLtMatrixLayoutCreate(
        &resources->a_layout, CUDA_R_16F, m, k, k);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &resources->b_layout, CUDA_R_16F, b_rows, b_columns, b_columns);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &resources->c_layout, CUDA_R_32F, m, n, n);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(
            &resources->d_layout, CUDA_R_32F, m, n, n);
    }
    const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (cublasLtMatrixLayout_t layout : {resources->a_layout,
                                           resources->b_layout,
                                           resources->c_layout,
                                           resources->d_layout}) {
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasLtMatrixLayoutSetAttribute(
                layout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                &order, sizeof(order));
        }
    }
    return status;
}

cublasStatus_t prefill_matmul_set_batch(
    PrefillMatmulResources *resources,
    int batch_count,
    int64_t a_stride,
    int64_t b_stride,
    int64_t d_stride) {
    if (batch_count <= 1) {
        return CUBLAS_STATUS_SUCCESS;
    }
    for (cublasLtMatrixLayout_t layout : {resources->a_layout,
                                           resources->b_layout,
                                           resources->c_layout,
                                           resources->d_layout}) {
        const cublasStatus_t status = cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            &batch_count, sizeof(batch_count));
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    cublasStatus_t status = cublasLtMatrixLayoutSetAttribute(
        resources->a_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &a_stride, sizeof(a_stride));
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutSetAttribute(
            resources->b_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &b_stride, sizeof(b_stride));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutSetAttribute(
            resources->c_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &d_stride, sizeof(d_stride));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutSetAttribute(
            resources->d_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &d_stride, sizeof(d_stride));
    }
    return status;
}

cublasStatus_t prefill_matmul_create_preference(
    PrefillMatmulResources *resources,
    size_t workspace_bytes) {
    cublasStatus_t status =
        cublasLtMatmulPreferenceCreate(&resources->preference);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulPreferenceSetAttribute(
            resources->preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes, sizeof(workspace_bytes));
    }
    const uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulPreferenceSetAttribute(
            resources->preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            &reduction_mask, sizeof(reduction_mask));
    }
    return status;
}

cublasStatus_t prefill_matmul_choose_algorithm(
    LeoneCublasLt *owner,
    const PrefillMatmulKey &key,
    const PrefillMatmulResources *resources,
    cublasLtMatmulAlgo_t *algorithm) {
    const auto cached = owner->algorithms.find(key);
    if (cached != owner->algorithms.end()) {
        *algorithm = cached->second;
        return CUBLAS_STATUS_SUCCESS;
    }
    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        owner->handle, resources->operation, resources->a_layout,
        resources->b_layout, resources->c_layout, resources->d_layout,
        resources->preference, 1, &heuristic, &returned);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (returned == 0) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    *algorithm = heuristic.algo;
    owner->algorithms.emplace(key, *algorithm);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t prefill_matmul(
    LeoneCublasLt *owner,
    const __half *a,
    const __half *b,
    float *d,
    size_t m,
    size_t n,
    size_t k,
    int batch_count,
    int64_t a_stride,
    int64_t b_stride,
    int64_t d_stride,
    bool transpose_b,
    float alpha,
    void *workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (owner == nullptr || owner->handle == nullptr) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    PrefillMatmulResources resources;
    const PrefillMatmulKey key{
        m, n, k, batch_count, a_stride, b_stride, d_stride, transpose_b};
    cublasStatus_t status = prefill_matmul_create_operation(
        &resources, transpose_b);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = prefill_matmul_create_layouts(
            &resources, m, n, k, transpose_b);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = prefill_matmul_set_batch(
            &resources, batch_count, a_stride, b_stride, d_stride);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = prefill_matmul_create_preference(
            &resources, workspace_bytes);
    }
    cublasLtMatmulAlgo_t algorithm{};
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = prefill_matmul_choose_algorithm(
            owner, key, &resources, &algorithm);
    }
    const float beta = 0.0f;
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmul(
            owner->handle, resources.operation, &alpha, a, resources.a_layout,
            b, resources.b_layout, &beta, d, resources.c_layout, d,
            resources.d_layout, &algorithm, workspace, workspace_bytes, stream);
    }
    prefill_matmul_cleanup(&resources);
    return status;

}

struct PrefillAttentionCache {
    const __half *key;
    const __half *value;
    size_t head_stride;
};

template <typename PrepareCache>
cublasStatus_t launch_prefill_attention_tile(
    LeoneCublasLt *handle,
    const float *query,
    float *output,
    __half *converted_query,
    float *scores,
    __half *probabilities,
    float *head_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens,
    void *workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    const PrepareCache &prepare_cache) {
    const size_t context_length = start_position + tokens;
    const size_t query_elements = tokens * n_head * head_dim;
    prefill_query_to_head_kernel<<<
        static_cast<unsigned int>((query_elements + kBlockThreads - 1) /
                                  kBlockThreads),
        kBlockThreads, 0, stream>>>(
        query, converted_query, tokens, n_head, head_dim);
    const PrefillAttentionCache cache = prepare_cache(context_length);
    if (cudaGetLastError() != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    const int group_size = static_cast<int>(n_head / n_head_kv);
    const float score_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    for (size_t kv_head = 0; kv_head < n_head_kv; ++kv_head) {
        const size_t query_head = kv_head * static_cast<size_t>(group_size);
        const cublasStatus_t status = prefill_matmul(
            handle, converted_query + query_head * tokens * head_dim,
            cache.key + kv_head * cache.head_stride,
            scores + query_head * tokens * context_length,
            tokens * static_cast<size_t>(group_size), context_length,
            head_dim, 1, 0, 0, 0, true,
            score_scale, workspace, workspace_bytes, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    prefill_causal_softmax_kernel<<<
        static_cast<unsigned int>(n_head * tokens),
        kPrefillSoftmaxThreads, 0, stream>>>(
        scores, probabilities, n_head, tokens, context_length,
        start_position);
    if (cudaGetLastError() != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    for (size_t kv_head = 0; kv_head < n_head_kv; ++kv_head) {
        const size_t query_head = kv_head * static_cast<size_t>(group_size);
        const cublasStatus_t status = prefill_matmul(
            handle, probabilities + query_head * tokens * context_length,
            cache.value + kv_head * cache.head_stride,
            head_output + query_head * tokens * head_dim,
            tokens * static_cast<size_t>(group_size), head_dim,
            context_length, 1, 0, 0, 0, false,
            1.0f, workspace, workspace_bytes, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    prefill_head_to_token_kernel<<<
        static_cast<unsigned int>((query_elements + kBlockThreads - 1) /
                                  kBlockThreads),
        kBlockThreads, 0, stream>>>(
        head_output, output, tokens, n_head, head_dim);
    return cudaGetLastError() == cudaSuccess
               ? CUBLAS_STATUS_SUCCESS
               : CUBLAS_STATUS_EXECUTION_FAILED;
}

template <typename PrepareCache>
cublasStatus_t launch_prefill_attention_tiles(
    LeoneCublasLt *handle,
    const float *query,
    float *output,
    __half *converted_query,
    float *scores,
    __half *probabilities,
    float *head_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens,
    void *workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    const PrepareCache &prepare_cache) {
    constexpr size_t kQueryTile = 1024;
    const size_t token_stride = n_head * head_dim;
    for (size_t offset = 0; offset < tokens; offset += kQueryTile) {
        const size_t tile_tokens =
            tokens - offset < kQueryTile ? tokens - offset : kQueryTile;
        const cublasStatus_t status = launch_prefill_attention_tile(
            handle, query + offset * token_stride,
            output + offset * token_stride, converted_query, scores,
            probabilities, head_output, n_head, n_head_kv, head_dim,
            start_position + offset, tile_tokens, workspace,
            workspace_bytes, stream, prepare_cache);
        if (status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

template <bool F16Cache>
cublasStatus_t launch_prefill_attention(
    LeoneCublasLt *handle,
    const float *query,
    const void *key_cache,
    const void *value_cache,
    float *output,
    __half *converted_query,
    float *scores,
    __half *probabilities,
    float *head_output,
    __half *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    void *workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    const auto prepare_cache = [=](size_t context_length)
        -> PrefillAttentionCache {
        if constexpr (F16Cache) {
            return {static_cast<const __half *>(key_cache),
                    static_cast<const __half *>(value_cache),
                    max_context * head_dim};
        } else {
            const size_t compact_elements = n_head_kv * context_length * head_dim;
            __half *const value_half = converted_kv + compact_elements;
            prefill_cache_to_f16_kernel<<<
                static_cast<unsigned int>((compact_elements + kBlockThreads - 1) /
                                          kBlockThreads),
                kBlockThreads, 0, stream>>>(
                static_cast<const float *>(key_cache),
                static_cast<const float *>(value_cache),
                converted_kv, value_half,
                n_head_kv, head_dim, max_context, context_length);
            return {converted_kv, value_half, context_length * head_dim};
        }
    };
    return launch_prefill_attention_tiles(
        handle, query, output, converted_query, scores, probabilities,
        head_output, n_head, n_head_kv, head_dim, start_position, tokens,
        workspace, workspace_bytes, stream, prepare_cache);
}

template <bool F16Cache, bool Q8Cache>
cublasStatus_t launch_prefill_attention_spans(
    LeoneCublasLt *handle,
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    __half *converted_query,
    float *scores,
    __half *probabilities,
    float *head_output,
    __half *converted_kv,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    void *workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    (void)max_context;
    const auto prepare_cache = [=](size_t context_length)
        -> PrefillAttentionCache {
        const size_t compact_elements = n_head_kv * context_length * head_dim;
        __half *const value_half = converted_kv + compact_elements;
        prefill_span_cache_to_f16_kernel<F16Cache, Q8Cache><<<
            static_cast<unsigned int>((compact_elements + kBlockThreads - 1) /
                                      kBlockThreads),
            kBlockThreads, 0, stream>>>(
            spans, span_count, converted_kv, value_half, n_head_kv, head_dim,
            context_length);
        return {converted_kv, value_half, context_length * head_dim};
    };
    return launch_prefill_attention_tiles(
        handle, query, output, converted_query, scores, probabilities,
        head_output, n_head, n_head_kv, head_dim, start_position, tokens,
        workspace, workspace_bytes, stream, prepare_cache);
}
