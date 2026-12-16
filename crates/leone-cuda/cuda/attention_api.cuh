// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_attention_split_count(int cache_format,
                                        size_t n_head,
                                        size_t max_context,
                                        size_t *split_count) {
    if (split_count == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    switch (cache_format) {
        case 0:
            return static_cast<int>(attention_split_count<false>(
                n_head, max_context, split_count));
        case 1:
            return static_cast<int>(attention_split_count<true>(
                n_head, max_context, split_count));
        case 2:
            return static_cast<int>(attention_split_count<false, true>(
                n_head, max_context, split_count));
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
}

extern "C" int ie_launch_attention_decode(const float *query,
                                           const float *key_cache,
                                           const float *value_cache,
                                           float *output,
                                           float *partial_max,
                                           float *partial_sum,
                                           float *partial_output,
                                           uint8_t *quantized_output,
                                           int32_t *quantized_sums,
                                           size_t n_head,
                                           size_t n_head_kv,
                                           size_t head_dim,
                                           size_t max_context,
                                           size_t context_length,
                                           void *stream) {
    return launch_attention<false, false, false>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, stream);
}

extern "C" int ie_launch_attention_decode_device_position(
    const float *query,
    const float *key_cache,
    const float *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention<false, false, true>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, stream);
}

extern "C" int ie_launch_attention_decode_f16(
    const float *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length,
    void *stream) {
    return launch_attention<true, false, false>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, stream);
}

extern "C" int ie_launch_attention_decode_f16_device_position(
    const float *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention<true, false, true>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, stream);
}

extern "C" int ie_launch_attention_decode_q8(
    const float *query,
    const uint8_t *key_cache,
    const uint8_t *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length,
    void *stream) {
    return launch_attention<false, true, false>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, stream);
}

extern "C" int ie_launch_attention_decode_q8_device_position(
    const float *query,
    const uint8_t *key_cache,
    const uint8_t *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention<false, true, true>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, stream);
}

extern "C" int ie_launch_attention_decode_spans(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length,
    void *stream) {
    return launch_attention_spans<false, false, false, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, 1, stream);
}

extern "C" int ie_launch_attention_decode_spans_device_position(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention_spans<false, false, true, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, 1, stream);
}

extern "C" int ie_launch_attention_decode_spans_f16(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length,
    void *stream) {
    return launch_attention_spans<true, false, false, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, 1, stream);
}

extern "C" int ie_launch_attention_decode_spans_f16_device_position(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention_spans<true, false, true, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, 1, stream);
}

extern "C" int ie_launch_attention_decode_spans_q8(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length,
    void *stream) {
    return launch_attention_spans<false, true, false, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, context_length, nullptr, 1, stream);
}

extern "C" int ie_launch_attention_decode_spans_q8_device_position(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    return launch_attention_spans<false, true, true, false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, 0, position, 1, stream);
}

extern "C" int ie_validate_device_position(
    const uint32_t *position,
    size_t max_context,
    size_t mapped_tokens,
    uint32_t *error,
    void *stream) {
    validate_device_position_kernel<<<1, 1, 0,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
        position, max_context, mapped_tokens, error);
    return static_cast<int>(launch_status());
}

extern "C" int ie_validate_device_span_position(
    const uint32_t *position,
    const KvSpanDescriptor *target,
    size_t max_context,
    uint32_t *error,
    void *stream) {
    validate_device_span_position_kernel<<<1, 1, 0,
                                           reinterpret_cast<cudaStream_t>(stream)>>>(
        position, target, max_context, error);
    return static_cast<int>(launch_status());
}

template <bool F16, typename Cache>
int launch_verify_attention(
    const float *query,
    const Cache *key_cache,
    const Cache *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    if (head_dim > 128) {
        return launch_wide_attention<F16, false, false, false>(WideAttention{
            query, key_cache, value_cache, nullptr, 0, output, partial_max, partial_sum, partial_output,
            n_head, n_head_kv, head_dim, max_context, start_position + 1, nullptr, positions}, stream);
    }
    size_t split_count = 0;
    cudaError_t status =
        attention_split_count<F16>(n_head, max_context, &split_count);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 partial_grid(
        static_cast<unsigned int>(n_head),
        static_cast<unsigned int>(split_count),
        static_cast<unsigned int>(positions));
    const size_t positions_per_split =
        (max_context + split_count - 1) / split_count;
    if constexpr (F16) {
        if (head_dim == 128 && positions_per_split <= kAttentionKvTile) {
            attention_partial_tiled_f16_kernel<false, true><<<
                partial_grid, kAttentionTileThreads, 0, cuda_stream>>>(
                query, reinterpret_cast<const __half *>(key_cache),
                reinterpret_cast<const __half *>(value_cache), partial_max,
                partial_sum, partial_output, n_head, n_head_kv, head_dim,
                max_context, split_count, start_position + 1, nullptr);
        } else {
            attention_partial_kernel<F16, false, false, true><<<
                partial_grid, kAttentionThreads, 0, cuda_stream>>>(
                query, key_cache, value_cache, partial_max, partial_sum,
                partial_output, n_head, n_head_kv, head_dim, max_context,
                split_count, start_position + 1, nullptr);
        }
    } else {
        attention_partial_kernel<F16, false, false, true><<<
            partial_grid, kAttentionThreads, 0, cuda_stream>>>(
            query, key_cache, value_cache, partial_max, partial_sum,
            partial_output, n_head, n_head_kv, head_dim, max_context,
            split_count, start_position + 1, nullptr);
    }
    status = launch_status();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    attention_reduce_kernel<<<
        dim3(static_cast<unsigned int>(n_head),
             static_cast<unsigned int>(positions)),
        kAttentionThreads, 0, cuda_stream>>>(
        partial_max, partial_sum, partial_output, output,
        reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
        n_head, head_dim, split_count, positions);
    return static_cast<int>(launch_status());
}

template <bool F16>
int launch_verify_attention_spans(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    return launch_attention_spans<F16, false, false, true>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums, n_head, n_head_kv,
        head_dim, max_context, start_position + 1, nullptr, positions,
        stream);
}

extern "C" int ie_launch_verify_attention(
    const float *query,
    const float *key_cache,
    const float *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    return launch_verify_attention<false>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums,
        n_head, n_head_kv, head_dim, max_context,
        start_position, positions, stream);
}

extern "C" int ie_launch_verify_attention_f16(
    const float *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    return launch_verify_attention<true>(
        query, key_cache, value_cache, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums,
        n_head, n_head_kv, head_dim, max_context,
        start_position, positions, stream);
}

extern "C" int ie_launch_verify_attention_spans(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    return launch_verify_attention_spans<false>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums,
        n_head, n_head_kv, head_dim, max_context,
        start_position, positions, stream);
}

extern "C" int ie_launch_verify_attention_spans_f16(
    const float *query,
    const KvSpanDescriptor *spans,
    size_t span_count,
    float *output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t positions,
    void *stream) {
    return launch_verify_attention_spans<true>(
        query, spans, span_count, output, partial_max, partial_sum,
        partial_output, quantized_output, quantized_sums,
        n_head, n_head_kv, head_dim, max_context,
        start_position, positions, stream);
}

__device__ __forceinline__ uint32_t prefix_batch_context_end(
    const BatchDecodeRow &row) {
    const uint32_t position = row.device_position != 0
                                  ? *row.position
                                  : row.host_position;
    return position + 1;
}

__device__ __forceinline__ float prefix_batch_score(
    const float *query, const __half *key, size_t cache_base,
    size_t head_dim, float scale) {
    float result = 0.0f;
    for (size_t dimension = 0; dimension < head_dim; ++dimension) {
        result = fmaf(query[dimension], __half2float(key[cache_base + dimension]),
                      result);
    }
    return result * scale;
}

__device__ __forceinline__ void prefix_batch_update(
    float score, const __half *value, size_t cache_base, size_t head_dim,
    float *maximum, float *normalizer, float *output) {
    const float next_max = fmaxf(*maximum, score);
    const float old_scale = isinf(*maximum) ? 0.0f : expf(*maximum - next_max);
    const float score_scale = expf(score - next_max);
    *normalizer = *normalizer * old_scale + score_scale;
    for (size_t dimension = 0; dimension < head_dim; ++dimension) {
        output[dimension] =
            output[dimension] * old_scale +
            score_scale * __half2float(value[cache_base + dimension]);
    }
    *maximum = next_max;
}

template <bool FixedReduction>
__device__ void prefix_batch_shared_span(
    const BatchDecodeRow *rows, const KvSpanDescriptor *spans,
    const BatchDecodeGroup &group, const uint32_t *row_ids,
    uint32_t span_index, size_t n_head_kv, size_t head_dim,
    size_t tile_tokens, float scale, float *query, float *maximum,
    float *normalizer, float *output, __half *shared_key, __half *shared_value) {
    const KvSpanDescriptor span = spans[group.shared_span_offset + span_index];
    const uint32_t tile_count =
        static_cast<uint32_t>((span.mapped_tokens + tile_tokens - 1) /
                              tile_tokens);
    for (uint32_t order = 0; order < tile_count; ++order) {
        const uint32_t tile = FixedReduction || (group.row_offset % 2 == 0)
                                  ? order
                                  : tile_count - 1 - order;
        const uint32_t tile_start = static_cast<uint32_t>(tile * tile_tokens);
        const uint32_t valid = static_cast<uint32_t>(
            min(tile_tokens, span.mapped_tokens - tile_start));
        const uint32_t elements = valid * static_cast<uint32_t>(head_dim);
        for (uint32_t index = threadIdx.x; index < elements;
             index += blockDim.x) {
            const uint32_t token = index / static_cast<uint32_t>(head_dim);
            const uint32_t dimension = index % static_cast<uint32_t>(head_dim);
            const size_t cache_base =
                (static_cast<size_t>(group.kv_head) * span.capacity_tokens +
                 tile_start + token) *
                head_dim;
            shared_key[index] =
                static_cast<const __half *>(span.key)[cache_base + dimension];
            shared_value[index] =
                static_cast<const __half *>(span.value)[cache_base + dimension];
        }
        __syncthreads();
        if (threadIdx.x < group.row_count) {
            const BatchDecodeRow row = rows[row_ids[group.row_offset + threadIdx.x]];
            const uint32_t context_end = prefix_batch_context_end(row);
            const uint32_t span_end = static_cast<uint32_t>(
                span.logical_start + span.mapped_tokens);
            const uint32_t read_end = min(context_end, span_end);
            const float *row_query = row.query + group.query_head * head_dim;
            const uint32_t first = static_cast<uint32_t>(span.logical_start) +
                                   tile_start;
            for (uint32_t token = 0; token < valid && first + token < read_end;
                 ++token) {
                const size_t shared_base = static_cast<size_t>(token) * head_dim;
                prefix_batch_update(
                    prefix_batch_score(row_query, shared_key, shared_base,
                                       head_dim, scale),
                    shared_value, shared_base, head_dim,
                    &maximum[threadIdx.x],
                    &normalizer[threadIdx.x], &output[threadIdx.x * 128]);
            }
        }
        __syncthreads();
    }
}

__device__ void prefix_batch_initialize_row(
    const BatchDecodeRow *rows, const uint32_t *row_ids,
    const BatchDecodeGroup &group, size_t head_dim, float *query,
    float *maximum, float *normalizer, float *output) {
    if (threadIdx.x >= group.row_count) {
        return;
    }
    const BatchDecodeRow row = rows[row_ids[group.row_offset + threadIdx.x]];
    const float *source = row.query + group.query_head * head_dim;
    for (size_t dimension = 0; dimension < head_dim; ++dimension) {
        query[dimension] = source[dimension];
        output[threadIdx.x * 128 + dimension] = 0.0f;
    }
    maximum[threadIdx.x] = -CUDART_INF_F;
    normalizer[threadIdx.x] = 0.0f;
}

__device__ void prefix_batch_process_private_row(
    const BatchDecodeRow &row, const KvSpanDescriptor *spans,
    const BatchDecodeGroup &group, size_t head_dim, float *query,
    float *maximum, float *normalizer, float *output) {
    const float *row_query = query;
    const uint32_t context_end = prefix_batch_context_end(row);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    for (uint32_t span_index = group.shared_span_count;
         span_index < row.span_count; ++span_index) {
        const KvSpanDescriptor span = spans[row.spans_offset + span_index];
        const uint32_t span_end = static_cast<uint32_t>(
            span.logical_start + span.mapped_tokens);
        const uint32_t begin = static_cast<uint32_t>(span.logical_start);
        const uint32_t end = min(context_end, span_end);
        for (uint32_t absolute = begin; absolute < end; ++absolute) {
            const size_t local = absolute - span.logical_start;
            const size_t cache_base =
                (static_cast<size_t>(group.kv_head) * span.capacity_tokens +
                 local) *
                head_dim;
            prefix_batch_update(
                prefix_batch_score(row_query,
                                   static_cast<const __half *>(span.key),
                                   cache_base, head_dim, scale),
                static_cast<const __half *>(span.value), cache_base, head_dim,
                maximum, normalizer, output);
        }
    }
}

__device__ void prefix_batch_write_row(
    const BatchDecodeRow *rows, const uint32_t *row_ids,
    const BatchDecodeGroup &group, size_t head_dim, float *output,
    const float *normalizer) {
    if (threadIdx.x >= group.row_count) {
        return;
    }
    const BatchDecodeRow row = rows[row_ids[group.row_offset + threadIdx.x]];
    const float divisor = normalizer[threadIdx.x];
    float *destination = row.output + group.query_head * head_dim;
    for (size_t dimension = 0; dimension < head_dim; ++dimension) {
        destination[dimension] = output[threadIdx.x * 128 + dimension] / divisor;
    }
}

template <bool FixedReduction>
__global__ void prefix_batch_attention_kernel(
    const BatchDecodeRow *rows, const KvSpanDescriptor *spans,
    const uint32_t *row_ids, const BatchDecodeGroup *groups,
    size_t n_head_kv, size_t head_dim, size_t max_context,
    size_t tile_tokens) {
    const BatchDecodeGroup group = groups[blockIdx.x];
    if (group.row_count == 0 || group.row_count > 32 || head_dim > 128) {
        return;
    }
    extern __shared__ __half shared[];
    __half *shared_key = shared;
    __half *shared_value = shared + tile_tokens * head_dim;
    float query[128];
    float output[32 * 128];
    float maximum[32];
    float normalizer[32];
    prefix_batch_initialize_row(rows, row_ids, group, head_dim, query,
                                maximum, normalizer, output);
    __syncthreads();
    for (uint32_t span_index = 0; span_index < group.shared_span_count;
         ++span_index) {
        prefix_batch_shared_span<FixedReduction>(
            rows, spans, group, row_ids, span_index, n_head_kv, head_dim,
            tile_tokens, rsqrtf(static_cast<float>(head_dim)), query,
            maximum, normalizer, output, shared_key, shared_value);
    }
    for (uint32_t row_slot = 0; row_slot < group.row_count; ++row_slot) {
        if (threadIdx.x == row_slot) {
            const BatchDecodeRow row = rows[row_ids[group.row_offset + row_slot]];
            prefix_batch_process_private_row(
                row, spans, group, head_dim,
                query, &maximum[row_slot], &normalizer[row_slot],
                &output[row_slot * 128]);
        }
        __syncthreads();
    }
    prefix_batch_write_row(rows, row_ids, group, head_dim, output, normalizer);
    (void)n_head_kv;
    (void)max_context;
}

static bool prefix_batch_valid_pointers(
    const BatchDecodeRow *rows, const KvSpanDescriptor *spans,
    const uint32_t *row_ids, const BatchDecodeGroup *groups) {
    return rows != nullptr && spans != nullptr && row_ids != nullptr &&
           groups != nullptr;
}

static bool prefix_batch_valid_sizes(
    size_t row_count, size_t span_count, size_t row_id_count,
    size_t group_count, size_t tile_tokens, size_t max_context) {
    return row_count != 0 && span_count != 0 && row_id_count != 0 &&
           group_count != 0 && tile_tokens != 0 && tile_tokens <= 32 &&
           max_context != 0;
}

static bool prefix_batch_valid_shape(
    size_t n_head, size_t n_head_kv, size_t head_dim) {
    return n_head != 0 && n_head_kv != 0 && head_dim != 0 && head_dim <= 128 &&
           n_head % n_head_kv == 0;
}

template <bool FixedReduction>
static void prefix_batch_launch(
    const BatchDecodeRow *rows, size_t row_count,
    const KvSpanDescriptor *spans, const uint32_t *row_ids,
    const BatchDecodeGroup *groups, size_t group_count, size_t n_head_kv,
    size_t head_dim, size_t max_context, size_t tile_tokens,
    cudaStream_t cuda_stream, size_t shared_bytes) {
    prefix_batch_attention_kernel<FixedReduction>
        <<<static_cast<unsigned int>(group_count), 128, shared_bytes,
           cuda_stream>>>(rows, spans, row_ids, groups, n_head_kv, head_dim,
                          max_context, tile_tokens);
}

extern "C" int ie_launch_attention_decode_batch_spans_f16(
    const BatchDecodeRow *rows, size_t row_count,
    const KvSpanDescriptor *spans, size_t span_count,
    const uint32_t *row_ids, size_t row_id_count,
    const BatchDecodeGroup *groups, size_t group_count,
    size_t n_head, size_t n_head_kv, size_t head_dim, size_t max_context,
    size_t tile_tokens, int fixed_reduction, void *stream) {
    if (!prefix_batch_valid_pointers(rows, spans, row_ids, groups) ||
        !prefix_batch_valid_sizes(row_count, span_count, row_id_count,
                                  group_count, tile_tokens, max_context) ||
        !prefix_batch_valid_shape(n_head, n_head_kv, head_dim)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t shared_bytes = 2 * tile_tokens * head_dim * sizeof(__half);
    if (fixed_reduction != 0) {
        prefix_batch_launch<true>(
            rows, row_count, spans, row_ids, groups, group_count, n_head_kv,
            head_dim, max_context, tile_tokens, cuda_stream, shared_bytes);
    } else {
        prefix_batch_launch<false>(
            rows, row_count, spans, row_ids, groups, group_count, n_head_kv,
            head_dim, max_context, tile_tokens, cuda_stream, shared_bytes);
    }
    return static_cast<int>(launch_status());
}
