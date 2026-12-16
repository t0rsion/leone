// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
struct AttentionTileState {
    const __half *key_cache;
    const __half *value_cache;
    float4 *query4;
    float *tile_score;
    float *reduction;
    float *numerator_part;
    float *block_max;
    float *block_sum;
    size_t kv_head;
    size_t max_context;
    size_t head_dim;
    size_t start;
    size_t count;
    float scale;
};

struct AttentionTileOutput {
    float *partial_max;
    float *partial_sum;
    float *partial_output;
    size_t partial_row;
};

__device__ __forceinline__ void attention_load_query4(
    const float *__restrict__ query_row,
    int lane,
    float4 (&query4)[4]) {
    const float4 *query_vectors = reinterpret_cast<const float4 *>(
        query_row + static_cast<size_t>(lane) * 16);
#pragma unroll
    for (int vector = 0; vector < 4; ++vector) {
        query4[vector] = query_vectors[vector];
    }
}

__device__ __forceinline__ float attention_f16_dot_128(
    const float4 *query4,
    const __half *__restrict__ key_cache,
    size_t cache_base,
    int lane) {
    const size_t lane_base = static_cast<size_t>(lane) * 16;
    const uint4 *key_vectors = reinterpret_cast<const uint4 *>(
        key_cache + cache_base + lane_base);
    const uint4 packed0 = key_vectors[0];
    const uint4 packed1 = key_vectors[1];
    const uint32_t packed[8] = {
        packed0.x, packed0.y, packed0.z, packed0.w,
        packed1.x, packed1.y, packed1.z, packed1.w,
    };
    float dot = 0.0f;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        __half2_raw raw;
        raw.x = static_cast<unsigned short>(packed[pair]);
        raw.y = static_cast<unsigned short>(packed[pair] >> 16);
        const float2 key2 = __half22float2(raw);
        const float4 query_values = query4[pair / 2];
        const float query0 = (pair & 1) == 0
                                 ? query_values.x
                                 : query_values.z;
        const float query1 = (pair & 1) == 0
                                 ? query_values.y
                                 : query_values.w;
        dot = fmaf(query0, key2.x, dot);
        dot = fmaf(query1, key2.y, dot);
    }
    return dot;
}

__device__ __forceinline__ float attention_f32_dot_128(
    const float4 *query4,
    const float *__restrict__ key_cache,
    size_t cache_base,
    int lane) {
    const size_t lane_base = static_cast<size_t>(lane) * 16;
    const float4 *key_vectors = reinterpret_cast<const float4 *>(
        key_cache + cache_base + lane_base);
    float dot = 0.0f;
#pragma unroll
    for (int vector = 0; vector < 4; ++vector) {
        const float4 query_values = query4[vector];
        const float4 key_values = key_vectors[vector];
        dot = fmaf(query_values.x, key_values.x, dot);
        dot = fmaf(query_values.y, key_values.y, dot);
        dot = fmaf(query_values.z, key_values.z, dot);
        dot = fmaf(query_values.w, key_values.w, dot);
    }
    return dot;
}

__device__ __forceinline__ float attention_q8_dot_128(
    const float *__restrict__ query_row,
    const void *__restrict__ key_cache,
    size_t cache_base,
    int lane) {
    const size_t lane_base = static_cast<size_t>(lane) * 16;
    float dot = 0.0f;
#pragma unroll
    for (int item = 0; item < 16; ++item) {
        dot = fmaf(
            query_row[lane_base + item],
            q8_kv_value(key_cache, cache_base + lane_base + item), dot);
    }
    return dot;
}

template <bool F16, bool Q8>
__device__ __forceinline__ float attention_cache_value(
    const void *__restrict__ cache,
    size_t index) {
    if constexpr (Q8) {
        return q8_kv_value(cache, index);
    } else if constexpr (F16) {
        return __half2float(static_cast<const __half *>(cache)[index]);
    } else {
        return static_cast<const float *>(cache)[index];
    }
}

template <bool F16, bool Q8>
__device__ __forceinline__ float attention_dot(
    const float *__restrict__ query_row,
    const void *__restrict__ key_cache,
    size_t cache_base,
    size_t head_dim,
    int lane,
    const float4 (&query4)[4]) {
    float dot = 0.0f;
    if (head_dim == 128) {
        if constexpr (F16) {
            dot = attention_f16_dot_128(
                query4, static_cast<const __half *>(key_cache), cache_base,
                lane);
        } else if constexpr (Q8) {
            dot = attention_q8_dot_128(query_row, key_cache, cache_base, lane);
        } else {
            dot = attention_f32_dot_128(
                query4, static_cast<const float *>(key_cache), cache_base,
                lane);
        }
    } else {
        for (size_t index = lane; index < head_dim; index += 8) {
            dot = fmaf(
                query_row[index],
                attention_cache_value<F16, Q8>(key_cache, cache_base + index),
                dot);
        }
    }
    return dot;
}

template <bool F16, bool Q8>
__device__ __forceinline__ void attention_update_numerator(
    const void *__restrict__ value_cache,
    size_t cache_base,
    size_t head_dim,
    int lane,
    float previous_scale,
    float score_scale,
    float (&numerator)[16]) {
    if (head_dim == 128) {
        const size_t lane_base = static_cast<size_t>(lane) * 16;
        if constexpr (F16) {
            const uint4 *value_vectors = reinterpret_cast<const uint4 *>(
                static_cast<const __half *>(value_cache) + cache_base +
                lane_base);
            const uint4 packed0 = value_vectors[0];
            const uint4 packed1 = value_vectors[1];
            const uint32_t packed[8] = {
                packed0.x, packed0.y, packed0.z, packed0.w,
                packed1.x, packed1.y, packed1.z, packed1.w,
            };
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                __half2_raw raw;
                raw.x = static_cast<unsigned short>(packed[pair]);
                raw.y = static_cast<unsigned short>(packed[pair] >> 16);
                const float2 value2 = __half22float2(raw);
                numerator[2 * pair] =
                    numerator[2 * pair] * previous_scale +
                    score_scale * value2.x;
                numerator[2 * pair + 1] =
                    numerator[2 * pair + 1] * previous_scale +
                    score_scale * value2.y;
            }
        } else if constexpr (Q8) {
#pragma unroll
            for (int item = 0; item < 16; ++item) {
                const float value =
                    q8_kv_value(value_cache, cache_base + lane_base + item);
                numerator[item] =
                    numerator[item] * previous_scale + score_scale * value;
            }
        } else {
            const float4 *value_vectors = reinterpret_cast<const float4 *>(
                static_cast<const float *>(value_cache) + cache_base +
                lane_base);
#pragma unroll
            for (int vector = 0; vector < 4; ++vector) {
                const float4 values = value_vectors[vector];
                const int base = 4 * vector;
                numerator[base] =
                    numerator[base] * previous_scale + score_scale * values.x;
                numerator[base + 1] = numerator[base + 1] * previous_scale +
                                      score_scale * values.y;
                numerator[base + 2] = numerator[base + 2] * previous_scale +
                                      score_scale * values.z;
                numerator[base + 3] = numerator[base + 3] * previous_scale +
                                      score_scale * values.w;
            }
        }
    } else {
        int item = 0;
        for (size_t index = lane; index < head_dim;
             index += 8, ++item) {
            const float value =
                attention_cache_value<F16, Q8>(value_cache, cache_base + index);
            numerator[item] =
                numerator[item] * previous_scale + score_scale * value;
        }
    }
}

template <bool F16, bool Q8>
__device__ __forceinline__ void attention_accumulate_group(
    const float *__restrict__ query_row,
    const void *__restrict__ key_cache,
    const void *__restrict__ value_cache,
    size_t kv_head,
    size_t max_context,
    size_t head_dim,
    size_t start,
    size_t end,
    int lane,
    unsigned int group_mask,
    float scale,
    const float4 (&query4)[4],
    float (&numerator)[16],
    float *running_max,
    float *running_sum) {
    for (size_t position = start + threadIdx.x / 8; position < end;
         position += kAttentionThreads / 8) {
        const size_t cache_base =
            (kv_head * max_context + position) * head_dim;
        float dot = attention_dot<F16, Q8>(
            query_row, key_cache, cache_base, head_dim, lane, query4);
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(group_mask, dot, offset, 8);
        }
        const float score =
            __shfl_sync(group_mask, dot, 0, 8) * scale;
        const float next_max = fmaxf(*running_max, score);
        const float previous_scale = *running_sum == 0.0f
                                         ? 0.0f
                                         : expf(*running_max - next_max);
        const float score_scale = expf(score - next_max);
        *running_sum = *running_sum * previous_scale + score_scale;
        attention_update_numerator<F16, Q8>(
            value_cache, cache_base, head_dim, lane, previous_scale,
            score_scale, numerator);
        *running_max = next_max;
    }
}

__device__ __forceinline__ void attention_store_group(
    float *group_max,
    float *group_sum,
    float *group_output,
    int group,
    int lane,
    size_t head_dim,
    float running_max,
    float running_sum,
    const float (&numerator)[16]) {
    if (lane == 0) {
        group_max[group] = running_max;
        group_sum[group] = running_sum;
    }
    if (head_dim == 128) {
#pragma unroll
        for (int item = 0; item < 16; ++item) {
            group_output[lane * 16 + item] = numerator[item];
        }
    } else {
        int item = 0;
        for (size_t index = lane; index < head_dim;
             index += 8, ++item) {
            group_output[index] = numerator[item];
        }
    }
}

__device__ __forceinline__ void attention_reduce_group_stats(
    const float *group_max,
    const float *group_sum,
    float *group_scale,
    float *block_max,
    float *block_sum) {
    float local_max = threadIdx.x < 16
                          ? group_max[threadIdx.x]
                          : -CUDART_INF_F;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_max = fmaxf(
            local_max,
            __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (threadIdx.x == 0) {
        *block_max = local_max;
    }
    __syncthreads();

    float local_sum = 0.0f;
    float local_scale = 0.0f;
    if (threadIdx.x < 16 && group_sum[threadIdx.x] != 0.0f) {
        local_scale = expf(group_max[threadIdx.x] - *block_max);
        local_sum = group_sum[threadIdx.x] * local_scale;
    }
    if (threadIdx.x < 16) {
        group_scale[threadIdx.x] = local_scale;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    if (threadIdx.x == 0) {
        *block_sum = local_sum;
    }
    __syncthreads();
}

__device__ __forceinline__ void attention_write_partial(
    const float *group_sum,
    const float *group_scale,
    const float *group_output,
    float *partial_max,
    float *partial_sum,
    float *partial_output,
    size_t partial_row,
    size_t head_dim,
    float block_max,
    float block_sum) {
    if (threadIdx.x == 0) {
        partial_max[partial_row] = block_max;
        partial_sum[partial_row] = block_sum;
    }
    const size_t dimension = threadIdx.x;
    if (dimension < head_dim) {
        float block_numerator = 0.0f;
#pragma unroll
        for (int source_group = 0; source_group < 16; ++source_group) {
            if (group_sum[source_group] != 0.0f) {
                block_numerator +=
                    group_output[source_group * kAttentionThreads + dimension] *
                    group_scale[source_group];
            }
        }
        partial_output[partial_row * head_dim + dimension] = block_numerator;
    }
}

template <int Threads>
__device__ __forceinline__ void attention_tile_scores(
    const AttentionTileState &state) {
    const int group = threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    const unsigned int group_mask =
        0xffu << ((threadIdx.x % 32) / 8 * 8);
    for (size_t local_position = group; local_position < state.count;
         local_position += Threads / 8) {
        const size_t position = state.start + local_position;
        const size_t cache_base =
            (state.kv_head * state.max_context + position) * state.head_dim;
        float dot = attention_f16_dot_128(
            state.query4, state.key_cache, cache_base, lane);
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(group_mask, dot, offset, 8);
        }
        if (lane == 0) {
            state.tile_score[local_position] = dot * state.scale;
        }
    }
}

template <int Threads>
__device__ __forceinline__ void attention_tile_reduce_max(
    const AttentionTileState &state) {
    float local_max = -CUDART_INF_F;
    for (size_t position = threadIdx.x; position < state.count;
         position += Threads) {
        local_max = fmaxf(local_max, state.tile_score[position]);
    }
    state.reduction[threadIdx.x] = local_max;
    __syncthreads();
    for (int offset = Threads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            state.reduction[threadIdx.x] = fmaxf(
                state.reduction[threadIdx.x],
                state.reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *state.block_max = state.reduction[0];
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_tile_reduce_sum(
    const AttentionTileState &state) {
    float local_sum = 0.0f;
    for (size_t position = threadIdx.x; position < state.count;
         position += Threads) {
        const float weight = expf(
            state.tile_score[position] - *state.block_max);
        state.tile_score[position] = weight;
        local_sum += weight;
    }
    state.reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (int offset = Threads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            state.reduction[threadIdx.x] +=
                state.reduction[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *state.block_sum = state.reduction[0];
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_tile_numerator(
    const AttentionTileState &state) {
    const size_t dimension = threadIdx.x % state.head_dim;
    const size_t midpoint = (state.count + 1) / 2;
    const size_t local_start = Threads == kAttentionThreads
                                   ? 0
                                   : (threadIdx.x < state.head_dim ? 0 : midpoint);
    const size_t local_end = Threads == kAttentionThreads
                                 ? state.count
                                 : (threadIdx.x < state.head_dim ? midpoint
                                                                  : state.count);
    float numerator = 0.0f;
    for (size_t local_position = local_start; local_position < local_end;
         ++local_position) {
        const size_t position = state.start + local_position;
        const size_t cache_index =
            (state.kv_head * state.max_context + position) * state.head_dim +
            dimension;
        numerator = fmaf(state.tile_score[local_position],
                         __half2float(state.value_cache[cache_index]),
                         numerator);
    }
    state.numerator_part[threadIdx.x] = numerator;
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_write_tile_partial(
    const AttentionTileState &state,
    const AttentionTileOutput &output) {
    if (threadIdx.x == 0) {
        output.partial_max[output.partial_row] = *state.block_max;
        output.partial_sum[output.partial_row] = *state.block_sum;
    }
    if (threadIdx.x < state.head_dim) {
        if constexpr (Threads == kAttentionThreads) {
            output.partial_output[output.partial_row * state.head_dim +
                                  threadIdx.x] =
                state.numerator_part[threadIdx.x];
        } else {
            output.partial_output[output.partial_row * state.head_dim +
                                  threadIdx.x] =
                state.numerator_part[threadIdx.x] +
                state.numerator_part[threadIdx.x + state.head_dim];
        }
    }
}

template <int Threads>
__device__ __forceinline__ void attention_partial_f16_tile(
    const AttentionTileState &state,
    const AttentionTileOutput &output) {
    attention_tile_scores<Threads>(state);
    __syncthreads();
    attention_tile_reduce_max<Threads>(state);
    attention_tile_reduce_sum<Threads>(state);
    attention_tile_numerator<Threads>(state);
    attention_write_tile_partial<Threads>(state, output);
}

struct AttentionSpanTileState {
    const KvSpanDescriptor *spans;
    size_t span_count;
    float4 *query4;
    float *tile_score;
    float *reduction;
    float *numerator_part;
    float *block_max;
    float *block_sum;
    size_t kv_head;
    size_t head_dim;
    size_t start;
    size_t count;
    float scale;
};

template <int Threads>
__device__ __forceinline__ void attention_span_tile_scores(
    const AttentionSpanTileState &state) {
    const int group = threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    const unsigned int group_mask =
        0xffu << ((threadIdx.x % 32) / 8 * 8);
    for (size_t local_position = group; local_position < state.count;
         local_position += Threads / 8) {
        const size_t position = state.start + local_position;
        const KvSpanDescriptor *span = find_kv_span(
            state.spans, state.span_count, position);
        float dot = 0.0f;
        if (span != nullptr) {
            const size_t cache_base = span_cache_index(
                *span, state.kv_head, state.head_dim, position, 0);
            dot = attention_f16_dot_128(
                state.query4, static_cast<const __half *>(span->key),
                cache_base, lane);
        }
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(group_mask, dot, offset, 8);
        }
        if (lane == 0) {
            state.tile_score[local_position] = dot * state.scale;
        }
    }
}

template <int Threads>
__device__ __forceinline__ void attention_span_tile_numerator(
    const AttentionSpanTileState &state) {
    const size_t dimension = threadIdx.x % state.head_dim;
    const size_t midpoint = (state.count + 1) / 2;
    const size_t local_start = Threads == kAttentionThreads
                                   ? 0
                                   : (threadIdx.x < state.head_dim ? 0 : midpoint);
    const size_t local_end = Threads == kAttentionThreads
                                 ? state.count
                                 : (threadIdx.x < state.head_dim ? midpoint
                                                                  : state.count);
    float numerator = 0.0f;
    for (size_t local_position = local_start; local_position < local_end;
         ++local_position) {
        const size_t position = state.start + local_position;
        const KvSpanDescriptor *span = find_kv_span(
            state.spans, state.span_count, position);
        if (span != nullptr) {
            const size_t cache_index = span_cache_index(
                *span, state.kv_head, state.head_dim, position, dimension);
            numerator = fmaf(
                state.tile_score[local_position],
                __half2float(static_cast<const __half *>(span->value)[cache_index]),
                numerator);
        }
    }
    state.numerator_part[threadIdx.x] = numerator;
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_span_tile_reduce_max(
    const AttentionSpanTileState &state) {
    float local_max = -CUDART_INF_F;
    for (size_t position = threadIdx.x; position < state.count;
         position += Threads) {
        local_max = fmaxf(local_max, state.tile_score[position]);
    }
    state.reduction[threadIdx.x] = local_max;
    __syncthreads();
    for (int offset = Threads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            state.reduction[threadIdx.x] = fmaxf(
                state.reduction[threadIdx.x],
                state.reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *state.block_max = state.reduction[0];
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_span_tile_reduce_sum(
    const AttentionSpanTileState &state) {
    float local_sum = 0.0f;
    for (size_t position = threadIdx.x; position < state.count;
         position += Threads) {
        const float weight = expf(
            state.tile_score[position] - *state.block_max);
        state.tile_score[position] = weight;
        local_sum += weight;
    }
    state.reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (int offset = Threads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            state.reduction[threadIdx.x] +=
                state.reduction[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *state.block_sum = state.reduction[0];
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void attention_span_tile_write_partial(
    const AttentionSpanTileState &state,
    const AttentionTileOutput &output) {
    if (threadIdx.x == 0) {
        output.partial_max[output.partial_row] = *state.block_max;
        output.partial_sum[output.partial_row] = *state.block_sum;
    }
    if (threadIdx.x < state.head_dim) {
        if constexpr (Threads == kAttentionThreads) {
            output.partial_output[output.partial_row * state.head_dim +
                                  threadIdx.x] =
                state.numerator_part[threadIdx.x];
        } else {
            output.partial_output[output.partial_row * state.head_dim +
                                  threadIdx.x] =
                state.numerator_part[threadIdx.x] +
                state.numerator_part[threadIdx.x + state.head_dim];
        }
    }
}

template <int Threads>
__device__ __forceinline__ void attention_partial_f16_span_tile(
    const AttentionSpanTileState &state,
    const AttentionTileOutput &output) {
    attention_span_tile_scores<Threads>(state);
    __syncthreads();
    attention_span_tile_reduce_max<Threads>(state);
    attention_span_tile_reduce_sum<Threads>(state);
    attention_span_tile_numerator<Threads>(state);
    attention_span_tile_write_partial<Threads>(state, output);
}

template <bool F16, bool Q8>
__device__ __forceinline__ void attention_accumulate_span_group(
    const float *__restrict__ query_row,
    const KvSpanDescriptor *__restrict__ spans,
    size_t span_count,
    size_t kv_head,
    size_t head_dim,
    size_t start,
    size_t end,
    int lane,
    unsigned int group_mask,
    float scale,
    const float4 (&query4)[4],
    float (&numerator)[16],
    float *running_max,
    float *running_sum) {
    for (size_t position = start + threadIdx.x / 8; position < end;
         position += kAttentionThreads / 8) {
        const KvSpanDescriptor *span = find_kv_span(
            spans, span_count, position);
        if (span == nullptr) {
            continue;
        }
        const size_t cache_base = span_cache_index(
            *span, kv_head, head_dim, position, 0);
        float dot = attention_dot<F16, Q8>(
            query_row, span->key, cache_base, head_dim, lane, query4);
#pragma unroll
        for (int offset = 4; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(group_mask, dot, offset, 8);
        }
        const float score =
            __shfl_sync(group_mask, dot, 0, 8) * scale;
        const float next_max = fmaxf(*running_max, score);
        const float previous_scale = *running_sum == 0.0f
                                         ? 0.0f
                                         : expf(*running_max - next_max);
        const float score_scale = expf(score - next_max);
        *running_sum = *running_sum * previous_scale + score_scale;
        attention_update_numerator<F16, Q8>(
            span->value, cache_base, head_dim, lane, previous_scale,
            score_scale, numerator);
        *running_max = next_max;
    }
}

template <bool DevicePosition>
__device__ __forceinline__ bool attention_span_context_length(
    size_t max_context,
    size_t mapped_tokens,
    size_t host_context_length,
    size_t query_index,
    const uint32_t *__restrict__ device_position,
    size_t *context_length) {
    *context_length = DevicePosition
                          ? static_cast<size_t>(device_position[0]) + 1
                          : host_context_length + query_index;
    return *context_length != 0 && *context_length <= max_context &&
           *context_length <= mapped_tokens;
}

__device__ __forceinline__ size_t attention_span_mapped_tokens(
    const KvSpanDescriptor *__restrict__ spans,
    size_t span_count) {
    if (span_count == 0) {
        return 0;
    }
    const KvSpanDescriptor &last = spans[span_count - 1];
    return last.logical_start + last.mapped_tokens;
}

__device__ __forceinline__ void attention_write_invalid_span_partial(
    size_t query_index,
    size_t query_head,
    size_t split,
    size_t n_head,
    size_t split_count,
    size_t head_dim,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum,
    float *__restrict__ partial_output) {
    const size_t partial_row =
        (query_index * n_head + query_head) * split_count + split;
    if (threadIdx.x == 0) {
        partial_max[partial_row] = -CUDART_INF_F;
        partial_sum[partial_row] = 0.0f;
    }
    if (threadIdx.x < head_dim) {
        partial_output[partial_row * head_dim + threadIdx.x] = 0.0f;
    }
}

template <bool F16, bool Q8, bool DevicePosition, bool MultiQuery, int Threads>
__global__ void attention_partial_span_kernel(
    const float *__restrict__ query,
    const KvSpanDescriptor *__restrict__ spans,
    size_t span_count,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum,
    float *__restrict__ partial_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t split_count,
    size_t host_context_length,
    const uint32_t *__restrict__ device_position) {
    constexpr int kDotThreads = 8;
    constexpr int kDotGroups = kAttentionThreads / kDotThreads;
    constexpr int kValuesPerLane = 16;
    __shared__ float group_max[kDotGroups];
    __shared__ float group_sum[kDotGroups];
    __shared__ float group_scale[kDotGroups];
    __shared__ float group_output[kDotGroups][kAttentionThreads];
    __shared__ float tile_score[kAttentionKvTile];
    __shared__ float reduction[kAttentionTileThreads];
    __shared__ float numerator_part[kAttentionTileThreads];
    __shared__ float block_max;
    __shared__ float block_sum;
    const size_t query_head = blockIdx.x;
    const size_t split = blockIdx.y;
    const size_t query_index = MultiQuery ? blockIdx.z : 0;
    if (query_head >= n_head) {
        return;
    }
    const size_t mapped_tokens = attention_span_mapped_tokens(spans, span_count);
    size_t context_length = 0;
    if (!attention_span_context_length<DevicePosition>(
            max_context, mapped_tokens, host_context_length, query_index,
            device_position, &context_length)) {
        attention_write_invalid_span_partial(
            query_index, query_head, split, n_head, split_count, head_dim,
            partial_max, partial_sum, partial_output);
        return;
    }
    const size_t group_size = n_head / n_head_kv;
    const size_t kv_head = query_head / group_size;
    const size_t base_count = context_length / split_count;
    const size_t remainder = context_length % split_count;
    const size_t start = split * base_count +
                         (split < remainder ? split : remainder);
    const size_t count = base_count + (split < remainder ? 1 : 0);
    const size_t end = start + count;
    const int group = threadIdx.x / kDotThreads;
    const int lane = threadIdx.x % kDotThreads;
    const unsigned int group_mask =
        0xffu << ((threadIdx.x % 32) / kDotThreads * kDotThreads);
    const float *query_row =
        query + (query_index * n_head + query_head) * head_dim;
    float running_max = -CUDART_INF_F;
    float running_sum = 0.0f;
    float numerator[kValuesPerLane] = {0.0f};
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    float4 query4[4] = {};
    if (head_dim == 128) {
        attention_load_query4(query_row, lane, query4);
    }
    if constexpr (F16) {
        if (head_dim == 128 && count <= kAttentionKvTile) {
            const size_t partial_row =
                (query_index * n_head + query_head) * split_count + split;
            const AttentionSpanTileState tile_state{
                spans, span_count, query4, tile_score, reduction,
                numerator_part, &block_max, &block_sum, kv_head, head_dim,
                start, count, scale};
            const AttentionTileOutput tile_output{
                partial_max, partial_sum, partial_output, partial_row};
            attention_partial_f16_span_tile<Threads>(
                tile_state, tile_output);
            return;
        }
    }
    attention_accumulate_span_group<F16, Q8>(
        query_row, spans, span_count, kv_head, head_dim, start, end, lane,
        group_mask, scale, query4, numerator, &running_max, &running_sum);
    attention_store_group(
        &group_max[0], &group_sum[0], &group_output[group][0], group, lane,
        head_dim, running_max, running_sum, numerator);
    __syncthreads();
    attention_reduce_group_stats(
        &group_max[0], &group_sum[0], &group_scale[0], &block_max,
        &block_sum);
    const size_t partial_row =
        (query_index * n_head + query_head) * split_count + split;
    attention_write_partial(
        &group_sum[0], &group_scale[0], &group_output[0][0], partial_max,
        partial_sum, partial_output, partial_row, head_dim, block_max,
        block_sum);
}

template <bool F16, bool Q8, bool DevicePosition, bool MultiQuery>
__global__ void attention_partial_kernel(
    const float *__restrict__ query,
    const void *__restrict__ key_cache,
    const void *__restrict__ value_cache,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum,
    float *__restrict__ partial_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t split_count,
    size_t host_context_length,
    const uint32_t *__restrict__ device_position) {
    constexpr int kDotThreads = 8;
    constexpr int kDotGroups = kAttentionThreads / kDotThreads;
    constexpr int kValuesPerLane = 16;
    __shared__ float group_max[kDotGroups];
    __shared__ float group_sum[kDotGroups];
    __shared__ float group_scale[kDotGroups];
    __shared__ float group_output[kDotGroups][kAttentionThreads];
    __shared__ float tile_score[kAttentionKvTile];
    __shared__ float block_max;
    __shared__ float block_sum;
    const size_t query_head = blockIdx.x;
    const size_t split = blockIdx.y;
    const size_t query_index = MultiQuery ? blockIdx.z : 0;
    if (query_head >= n_head) {
        return;
    }
    const size_t context_length = DevicePosition
                                      ? static_cast<size_t>(device_position[0]) + 1
                                      : host_context_length + query_index;
    const size_t group_size = n_head / n_head_kv;
    const size_t kv_head = query_head / group_size;
    const size_t base_count = context_length / split_count;
    const size_t remainder = context_length % split_count;
    const size_t start = split * base_count +
                         (split < remainder ? split : remainder);
    const size_t count = base_count + (split < remainder ? 1 : 0);
    const size_t end = start + count;
    const int group = threadIdx.x / kDotThreads;
    const int lane = threadIdx.x % kDotThreads;
    const unsigned int group_mask =
        0xffu << ((threadIdx.x % 32) / kDotThreads * kDotThreads);
    const float *query_row =
        query + (query_index * n_head + query_head) * head_dim;
    float running_max = -CUDART_INF_F;
    float running_sum = 0.0f;
    float numerator[kValuesPerLane] = {0.0f};
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    float4 query4[4] = {};
    if (head_dim == 128) {
        attention_load_query4(query_row, lane, query4);
    }

    if constexpr (F16) {
        if (head_dim == 128 && count <= kAttentionKvTile) {
            const size_t partial_row =
                (query_index * n_head + query_head) * split_count + split;
            const AttentionTileState tile_state{
                static_cast<const __half *>(key_cache),
                static_cast<const __half *>(value_cache), query4, tile_score,
                group_output[0], group_output[0], &block_max, &block_sum,
                kv_head, max_context, head_dim, start, count, scale};
            const AttentionTileOutput tile_output{
                partial_max, partial_sum, partial_output, partial_row};
            attention_partial_f16_tile<kAttentionThreads>(
                tile_state, tile_output);
            return;
        }
    }

    attention_accumulate_group<F16, Q8>(
        query_row, key_cache, value_cache, kv_head, max_context, head_dim,
        start, end, lane, group_mask, scale, query4, numerator, &running_max,
        &running_sum);
    attention_store_group(
        &group_max[0], &group_sum[0], &group_output[group][0], group, lane,
        head_dim, running_max, running_sum, numerator);
    __syncthreads();
    attention_reduce_group_stats(
        &group_max[0], &group_sum[0], &group_scale[0], &block_max,
        &block_sum);
    const size_t partial_row =
        (query_index * n_head + query_head) * split_count + split;
    attention_write_partial(
        &group_sum[0], &group_scale[0], &group_output[0][0], partial_max,
        partial_sum, partial_output, partial_row, head_dim, block_max,
        block_sum);

}

template <bool DevicePosition, bool MultiQuery>
__global__ void attention_partial_tiled_f16_kernel(
    const float *__restrict__ query,
    const __half *__restrict__ key_cache,
    const __half *__restrict__ value_cache,
    float *__restrict__ partial_max,
    float *__restrict__ partial_sum,
    float *__restrict__ partial_output,
    size_t n_head,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t split_count,
    size_t host_context_length,
    const uint32_t *__restrict__ device_position) {
    __shared__ float tile_score[kAttentionKvTile];
    __shared__ float reduction[kAttentionTileThreads];
    __shared__ float numerator_part[kAttentionTileThreads];
    __shared__ float block_max;
    __shared__ float block_sum;
    const size_t query_head = blockIdx.x;
    const size_t split = blockIdx.y;
    const size_t query_index = MultiQuery ? blockIdx.z : 0;
    if (query_head >= n_head) {
        return;
    }
    const size_t context_length = DevicePosition
                                      ? static_cast<size_t>(device_position[0]) + 1
                                      : host_context_length + query_index;
    const size_t group_size = n_head / n_head_kv;
    const size_t kv_head = query_head / group_size;
    const size_t base_count = context_length / split_count;
    const size_t remainder = context_length % split_count;
    const size_t start = split * base_count +
                         (split < remainder ? split : remainder);
    const size_t count = base_count + (split < remainder ? 1 : 0);
    const float *query_row =
        query + (query_index * n_head + query_head) * head_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    float4 query4[4];
    attention_load_query4(query_row, threadIdx.x % 8, query4);
    const size_t partial_row =
        (query_index * n_head + query_head) * split_count + split;
    const AttentionTileState tile_state{
        key_cache, value_cache, query4, tile_score, reduction, numerator_part,
        &block_max, &block_sum, kv_head, max_context, head_dim, start, count,
        scale};
    const AttentionTileOutput tile_output{
        partial_max, partial_sum, partial_output, partial_row};
    attention_partial_f16_tile<kAttentionTileThreads>(
        tile_state, tile_output);
}

__device__ __forceinline__ void attention_reduce_global_max(
    const float *__restrict__ partial_max,
    size_t base,
    size_t split_count,
    float *__restrict__ reduction,
    float *__restrict__ global_max) {
    if (split_count <= 32) {
        float local_max = threadIdx.x < split_count
                              ? partial_max[base + threadIdx.x]
                              : -CUDART_INF_F;
        if (threadIdx.x < 32) {
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                local_max = fmaxf(
                    local_max,
                    __shfl_down_sync(0xffffffff, local_max, offset));
            }
            if (threadIdx.x == 0) {
                *global_max = local_max;
            }
        }
        __syncthreads();
    } else {
        reduction[threadIdx.x] = threadIdx.x < split_count
                                     ? partial_max[base + threadIdx.x]
                                     : -CUDART_INF_F;
        __syncthreads();
        for (int offset = kAttentionThreads / 2; offset > 0; offset /= 2) {
            if (threadIdx.x < offset) {
                reduction[threadIdx.x] = fmaxf(
                    reduction[threadIdx.x], reduction[threadIdx.x + offset]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            *global_max = reduction[0];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float attention_prepare_partial_scales(
    const float *__restrict__ partial_max,
    const float *__restrict__ partial_sum,
    float *__restrict__ partial_scale,
    size_t base,
    size_t split_count,
    float global_max) {
    float local_sum = 0.0f;
    if (threadIdx.x < split_count) {
        local_sum = partial_sum[base + threadIdx.x];
        if (local_sum != 0.0f) {
            partial_scale[threadIdx.x] =
                expf(partial_max[base + threadIdx.x] - global_max);
            local_sum *= partial_scale[threadIdx.x];
        } else {
            partial_scale[threadIdx.x] = 0.0f;
        }
    }
    return local_sum;
}

__device__ __forceinline__ void attention_reduce_global_sum(
    float local_sum,
    size_t split_count,
    float *__restrict__ reduction,
    float *__restrict__ global_sum) {
    if (split_count <= 32) {
        if (threadIdx.x < 32) {
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                local_sum +=
                    __shfl_down_sync(0xffffffff, local_sum, offset);
            }
            if (threadIdx.x == 0) {
                *global_sum = local_sum;
            }
        }
        __syncthreads();
    } else {
        reduction[threadIdx.x] = local_sum;
        __syncthreads();
        for (int offset = kAttentionThreads / 2; offset > 0; offset /= 2) {
            if (threadIdx.x < offset) {
                reduction[threadIdx.x] += reduction[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            *global_sum = reduction[0];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float attention_output_value(
    const float *__restrict__ partial_sum,
    const float *__restrict__ partial_scale,
    const float *__restrict__ partial_output,
    size_t base,
    size_t head_dim,
    size_t split_count,
    size_t dimension,
    float global_sum) {
    float numerator = 0.0f;
    for (size_t split = 0; split < split_count; ++split) {
        const size_t partial_row = base + split;
        if (partial_sum[partial_row] != 0.0f) {
            numerator += partial_output[partial_row * head_dim + dimension] *
                         partial_scale[split];
        }
    }
    return numerator / global_sum;
}

__device__ __forceinline__ void attention_quantize_output(
    float value,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    size_t query_index,
    size_t query_head,
    size_t n_head,
    size_t head_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float maximum = fabsf(value);
    float source_sum = value;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        maximum = fmaxf(
            maximum,
            __shfl_down_sync(0xffffffff, maximum, offset));
        source_sum +=
            __shfl_down_sync(0xffffffff, source_sum, offset);
    }
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float scale = q8_1_block_scale(value, maximum);
    const int quant = maximum == 0.0f
                          ? 0
                          : __float2int_rn(value / scale);
    const size_t q8_block =
        (query_index * n_head + query_head) *
            (head_dim / kQ8BlockElements) +
        warp;
    quantized_output[q8_block].qs[lane] = static_cast<int8_t>(quant);
    int quantized_sum = quant;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        quantized_sum +=
            __shfl_down_sync(0xffffffff, quantized_sum, offset);
    }
    if (lane == 0) {
        quantized_output[q8_block].ds =
            __floats2half2_rn(scale, source_sum);
        quantized_sums[q8_block] = quantized_sum;
    }
}

__global__ void attention_reduce_kernel(
    const float *__restrict__ partial_max,
    const float *__restrict__ partial_sum,
    const float *__restrict__ partial_output,
    float *__restrict__ output,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    size_t n_head,
    size_t head_dim,
    size_t split_count,
    size_t positions) {
    __shared__ float reduction[kAttentionThreads];
    __shared__ float partial_scale[kAttentionThreads];
    __shared__ float global_max;
    __shared__ float global_sum;
    const size_t query_head = blockIdx.x;
    const size_t query_index = blockIdx.y;
    if (query_head >= n_head || query_index >= positions) {
        return;
    }
    const size_t base =
        (query_index * n_head + query_head) * split_count;
    attention_reduce_global_max(
        partial_max, base, split_count, reduction, &global_max);
    const float local_sum = attention_prepare_partial_scales(
        partial_max, partial_sum, partial_scale, base, split_count, global_max);
    attention_reduce_global_sum(
        local_sum, split_count, reduction, &global_sum);
    const size_t dimension = threadIdx.x;
    float value = 0.0f;
    if (dimension < head_dim) {
        value = attention_output_value(
            partial_sum, partial_scale, partial_output, base, head_dim,
            split_count, dimension, global_sum);
        output[(query_index * n_head + query_head) * head_dim + dimension] =
            value;
    }
    if (quantized_output != nullptr) {
        attention_quantize_output(
            value, quantized_output, quantized_sums, query_index, query_head,
            n_head, head_dim);
    }

}
