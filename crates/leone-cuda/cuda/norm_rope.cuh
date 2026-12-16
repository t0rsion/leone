// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
// The fixed tree matches the reduction order used by all RMS norm kernels.
__device__ __forceinline__ float rms_reduce_sum(
    float square_sum,
    float *__restrict__ reduction) {
    reduction[threadIdx.x] = square_sum;
    __syncthreads();
    if (threadIdx.x < 128) {
        reduction[threadIdx.x] += reduction[threadIdx.x + 128];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        reduction[threadIdx.x] += reduction[threadIdx.x + 64];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float value = reduction[threadIdx.x] + reduction[threadIdx.x + 32];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
        if (threadIdx.x == 0) {
            reduction[0] = value;
        }
    }
    __syncthreads();
    return reduction[0];
}

template <bool Residual>
__device__ __forceinline__ float rms_square_sum(
    const float *__restrict__ left,
    const float *__restrict__ right,
    size_t base,
    size_t columns) {
    float square_sum = 0.0f;
    for (size_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
        float value = left[base + column];
        if constexpr (Residual) {
            value += right[base + column];
        }
        square_sum = fmaf(value, value, square_sum);
    }
    return square_sum;
}

template <bool Residual, bool StoreResidual>
__device__ __forceinline__ void rms_store_normalized(
    const float *__restrict__ left,
    const float *__restrict__ right,
    const float *__restrict__ weight,
    float *__restrict__ stored_residual,
    float *__restrict__ output,
    size_t base,
    size_t columns,
    float inverse_rms) {
    for (size_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
        float value = left[base + column];
        if constexpr (Residual) {
            value += right[base + column];
        }
        if constexpr (StoreResidual) {
            stored_residual[base + column] = value;
        }
        output[base + column] = value * weight[column] * inverse_rms;
    }
}

template <bool DevicePosition>
__device__ __forceinline__ size_t rms_rope_position(
    size_t host_position,
    const uint32_t *__restrict__ device_position) {
    return DevicePosition ? static_cast<size_t>(device_position[0])
                           : host_position;
}

template <bool Precomputed>
__device__ __forceinline__ float2 rms_rotate_pair(
    float first,
    float second,
    size_t pair,
    size_t columns,
    size_t position,
    const float2 *__restrict__ rope_table,
    float theta) {
    if constexpr (Precomputed) {
        const float2 cosine_sine = rope_table[pair];
        return make_float2(
            first * cosine_sine.x - second * cosine_sine.y,
            first * cosine_sine.y + second * cosine_sine.x);
    } else {
        const double exponent = -2.0 * static_cast<double>(pair) /
                                static_cast<double>(columns);
        const double angle = static_cast<double>(position) *
                             pow(static_cast<double>(theta), exponent);
        double sine;
        double cosine;
        sincos(angle, &sine, &cosine);
        return make_float2(
            static_cast<float>(static_cast<double>(first) * cosine -
                               static_cast<double>(second) * sine),
            static_cast<float>(static_cast<double>(first) * sine +
                               static_cast<double>(second) * cosine));
    }
}

template <bool F16Cache>
__device__ __forceinline__ void rms_store_cache_pair(
    void *__restrict__ cache,
    size_t base,
    size_t half,
    float first,
    float second) {
    if constexpr (F16Cache) {
        static_cast<__half *>(cache)[base] = __float2half_rn(first);
        static_cast<__half *>(cache)[base + half] = __float2half_rn(second);
    } else {
        static_cast<float *>(cache)[base] = first;
        static_cast<float *>(cache)[base + half] = second;
    }
}

template <bool F16Cache>
__device__ __forceinline__ void rms_store_cache_value(
    void *__restrict__ cache,
    size_t index,
    float value) {
    if constexpr (F16Cache) {
        static_cast<__half *>(cache)[index] = __float2half_rn(value);
    } else {
        static_cast<float *>(cache)[index] = value;
    }
}

template <bool AppendKv, bool F16Cache>
__device__ __forceinline__ void rms_append_key_pair(
    bool use_second,
    void *__restrict__ key_cache,
    size_t row,
    size_t position,
    size_t max_context,
    size_t columns,
    size_t pair,
    size_t half,
    float first,
    float second) {
    if constexpr (AppendKv) {
        if (use_second) {
            const size_t cache_base =
                (row * max_context + position) * columns;
            rms_store_cache_pair<F16Cache>(
                key_cache, cache_base + pair, half, first, second);
        }
    }
}

template <bool AppendKv, bool F16Cache>
__device__ __forceinline__ void rms_append_value(
    bool use_second,
    void *__restrict__ value_cache,
    const float *__restrict__ value_input,
    size_t row,
    size_t position,
    size_t max_context,
    size_t columns,
    size_t base) {
    if constexpr (AppendKv) {
        if (use_second && threadIdx.x < columns) {
            const size_t cache_index =
                (row * max_context + position) * columns + threadIdx.x;
            rms_store_cache_value<F16Cache>(
                value_cache, cache_index, value_input[base + threadIdx.x]);
        }
    }
}

template <bool AppendKv, bool F16Cache>
__device__ __forceinline__ void rms_append_key_pair_span(
    bool use_second,
    const KvSpanDescriptor *__restrict__ target,
    size_t row,
    size_t position,
    size_t columns,
    size_t pair,
    size_t half,
    float first,
    float second) {
    if constexpr (AppendKv) {
        if (use_second) {
            const KvSpanDescriptor &span = target[0];
            if (position < span.logical_start ||
                position - span.logical_start >= span.capacity_tokens) {
                return;
            }
            const size_t cache_base = span_cache_index(
                span, row, columns, position, 0);
            rms_store_cache_pair<F16Cache>(
                const_cast<void *>(span.key), cache_base + pair, half,
                first, second);
        }
    }
}

template <bool AppendKv, bool F16Cache>
__device__ __forceinline__ void rms_append_value_span(
    bool use_second,
    const KvSpanDescriptor *__restrict__ target,
    const float *__restrict__ value_input,
    size_t row,
    size_t position,
    size_t columns,
    size_t base) {
    if constexpr (AppendKv) {
        if (use_second && threadIdx.x < columns) {
            const KvSpanDescriptor &span = target[0];
            if (position < span.logical_start ||
                position - span.logical_start >= span.capacity_tokens) {
                return;
            }
            const size_t cache_index = span_cache_index(
                span, row, columns, position, threadIdx.x);
            rms_store_cache_value<F16Cache>(
                const_cast<void *>(span.value), cache_index,
                value_input[base + threadIdx.x]);
        }
    }
}

__device__ __forceinline__ void rms_quantize_warp(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ output,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    size_t base,
    size_t columns,
    size_t row,
    size_t q8_block,
    float inverse_rms) {
    const int lane = threadIdx.x & 31;
    const float value = input[base + q8_block * kQ8BlockElements + lane] *
                        weight[q8_block * kQ8BlockElements + lane] *
                        inverse_rms;
    const size_t column = q8_block * kQ8BlockElements + lane;
    output[base + column] = value;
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
    const size_t output_block = row * (columns / kQ8BlockElements) + q8_block;
    quantized_output[output_block].qs[lane] = static_cast<int8_t>(quant);
    int quantized_sum = quant;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        quantized_sum +=
            __shfl_down_sync(0xffffffff, quantized_sum, offset);
    }
    if (lane == 0) {
        quantized_output[output_block].ds =
            __floats2half2_rn(scale, source_sum);
        quantized_sums[output_block] = quantized_sum;
    }
}

template <bool Residual, bool StoreResidual>
__global__ void rms_norm_kernel(const float *__restrict__ left,
                                const float *__restrict__ right,
                                const float *__restrict__ weight,
                                float *__restrict__ stored_residual,
                                float *__restrict__ output,
                                size_t rows,
                                size_t columns,
                                float epsilon) {
    __shared__ float reduction[kBlockThreads];
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t base = row * columns;
    const float square_sum =
        rms_square_sum<Residual>(left, right, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    rms_store_normalized<Residual, StoreResidual>(
        left, right, weight, stored_residual, output, base, columns,
        inverse_rms);
}

template <bool DevicePosition>
__global__ void prepare_rope_table_kernel(
    const double *__restrict__ inverse_frequencies,
    float2 *__restrict__ table,
    size_t pairs,
    size_t host_position,
    const uint32_t *__restrict__ device_position) {
    const size_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) {
        return;
    }
    const size_t position = DevicePosition
                                ? static_cast<size_t>(device_position[0])
                                : host_position;
    const double angle = static_cast<double>(position) * inverse_frequencies[pair];
    double sine;
    double cosine;
    sincos(angle, &sine, &cosine);
    table[pair] = make_float2(static_cast<float>(cosine),
                              static_cast<float>(sine));
}

__global__ void prepare_verify_rope_tables_kernel(
    const double *__restrict__ inverse_frequencies,
    float2 *__restrict__ tables,
    size_t pairs,
    size_t start_position,
    size_t positions) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = pairs * positions;
    if (index >= elements) {
        return;
    }
    const size_t position = index / pairs;
    const size_t pair = index - position * pairs;
    const double angle = static_cast<double>(start_position + position) *
                         inverse_frequencies[pair];
    double sine;
    double cosine;
    sincos(angle, &sine, &cosine);
    tables[index] = make_float2(static_cast<float>(cosine),
                                static_cast<float>(sine));
}

template <bool DevicePosition, bool Precomputed, bool AppendKv, bool F16Cache>
__global__ void rms_norm_rope_kernel(const float *__restrict__ input,
                                     const float *__restrict__ weight,
                                     float *__restrict__ output,
                                     size_t rows,
                                     const float *__restrict__ second_input,
                                     const float *__restrict__ second_weight,
                                     float *__restrict__ second_output,
                                     size_t second_rows,
                                     size_t columns,
                                     size_t host_position,
                                     const uint32_t *__restrict__ device_position,
                                     const float2 *__restrict__ rope_table,
                                     const float *__restrict__ value_input,
                                     void *__restrict__ key_cache,
                                     void *__restrict__ value_cache,
                                     size_t max_context,
                                     float epsilon,
                                     float theta) {
    __shared__ float reduction[kBlockThreads];
    const size_t global_row = blockIdx.x;
    if (global_row >= rows + second_rows) {
        return;
    }
    const bool use_second = global_row >= rows;
    const size_t row = use_second ? global_row - rows : global_row;
    const float *selected_input = use_second ? second_input : input;
    const float *selected_weight = use_second ? second_weight : weight;
    float *selected_output = use_second ? second_output : output;
    const size_t base = row * columns;
    const float square_sum =
        rms_square_sum<false>(selected_input, nullptr, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    const size_t pair = threadIdx.x;
    const size_t half = columns / 2;
    const size_t position =
        rms_rope_position<DevicePosition>(host_position, device_position);
    if (pair < half) {
        const float first = selected_input[base + pair] *
                            selected_weight[pair] * inverse_rms;
        const float second =
            selected_input[base + pair + half] *
            selected_weight[pair + half] * inverse_rms;
        const float2 rotated = rms_rotate_pair<Precomputed>(
            first, second, pair, columns, position, rope_table, theta);
        const float rotated_first = rotated.x;
        const float rotated_second = rotated.y;
        selected_output[base + pair] = rotated_first;
        selected_output[base + pair + half] = rotated_second;
        rms_append_key_pair<AppendKv, F16Cache>(
            use_second, key_cache, row, position, max_context, columns, pair,
            half, rotated_first, rotated_second);
    }
    rms_append_value<AppendKv, F16Cache>(
        use_second, value_cache, value_input, row, position, max_context,
        columns, base);
}

template <bool DevicePosition, bool Precomputed, bool F16Cache>
__global__ void rms_norm_rope_span_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ output,
    size_t rows,
    const float *__restrict__ second_input,
    const float *__restrict__ second_weight,
    float *__restrict__ second_output,
    size_t second_rows,
    size_t columns,
    size_t host_position,
    const uint32_t *__restrict__ device_position,
    const float2 *__restrict__ rope_table,
    const float *__restrict__ value_input,
    const KvSpanDescriptor *__restrict__ target,
    float epsilon,
    float theta) {
    __shared__ float reduction[kBlockThreads];
    const size_t global_row = blockIdx.x;
    if (global_row >= rows + second_rows) {
        return;
    }
    const bool use_second = global_row >= rows;
    const size_t row = use_second ? global_row - rows : global_row;
    const float *selected_input = use_second ? second_input : input;
    const float *selected_weight = use_second ? second_weight : weight;
    float *selected_output = use_second ? second_output : output;
    const size_t base = row * columns;
    const float square_sum =
        rms_square_sum<false>(selected_input, nullptr, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    const size_t pair = threadIdx.x;
    const size_t half = columns / 2;
    const size_t position = rms_rope_position<DevicePosition>(
        host_position, device_position);
    const KvSpanDescriptor &span = target[0];
    if (!span_position_in_capacity(span, position)) {
        return;
    }
    if (pair < half) {
        const float first = selected_input[base + pair] *
                            selected_weight[pair] * inverse_rms;
        const float second = selected_input[base + pair + half] *
                             selected_weight[pair + half] * inverse_rms;
        const float2 rotated = rms_rotate_pair<Precomputed>(
            first, second, pair, columns, position, rope_table, theta);
        const float rotated_first = rotated.x;
        const float rotated_second = rotated.y;
        selected_output[base + pair] = rotated_first;
        selected_output[base + pair + half] = rotated_second;
        rms_append_key_pair_span<true, F16Cache>(
            use_second, target, row, position, columns, pair, half,
            rotated_first, rotated_second);
    }
    rms_append_value_span<true, F16Cache>(
        use_second, target, value_input, row, position, columns, base);
}

template <bool F16Cache>
__device__ __forceinline__ void rms_verify_store_key_span(
    bool use_key,
    const KvSpanDescriptor *__restrict__ target,
    size_t row,
    size_t position,
    size_t columns,
    size_t pair,
    size_t half,
    float rotated_first,
    float rotated_second) {
    if (!use_key) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t cache_base = span_cache_index(
        span, row, columns, position, 0);
    rms_store_cache_pair<F16Cache>(
        const_cast<void *>(span.key), cache_base + pair, half,
        rotated_first, rotated_second);
}

template <bool F16Cache>
__device__ __forceinline__ void rms_verify_store_value_span(
    bool use_key,
    const KvSpanDescriptor *__restrict__ target,
    const float *__restrict__ value,
    size_t row,
    size_t position,
    size_t position_index,
    size_t key_rows,
    size_t columns,
    size_t lane) {
    if (!use_key || lane >= columns) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t cache_index = span_cache_index(
        span, row, columns, position, lane);
    const size_t value_index =
        (position_index * key_rows + row) * columns + lane;
    rms_store_cache_value<F16Cache>(
        const_cast<void *>(span.value), cache_index, value[value_index]);
}

template <bool F16Cache>
__global__ void rms_norm_rope_verify_span_kernel(
    const float *__restrict__ query,
    const float *__restrict__ query_weight,
    float *__restrict__ query_output,
    size_t query_rows,
    const float *__restrict__ key,
    const float *__restrict__ key_weight,
    float *__restrict__ key_output,
    size_t key_rows,
    const float *__restrict__ value,
    const KvSpanDescriptor *__restrict__ target,
    size_t columns,
    size_t start_position,
    size_t positions,
    const float2 *__restrict__ rope_tables,
    float epsilon) {
    __shared__ float reduction[kBlockThreads];
    const size_t rows_per_position = query_rows + key_rows;
    const size_t global_row = blockIdx.x;
    const size_t position_index = global_row / rows_per_position;
    if (position_index >= positions) {
        return;
    }
    const size_t position_row = global_row - position_index * rows_per_position;
    const bool use_key = position_row >= query_rows;
    const size_t row = use_key ? position_row - query_rows : position_row;
    const float *selected_input = use_key
                                      ? key + position_index * key_rows * columns
                                      : query + position_index * query_rows * columns;
    const float *selected_weight = use_key ? key_weight : query_weight;
    float *selected_output = use_key
                                 ? key_output + position_index * key_rows * columns
                                 : query_output + position_index * query_rows * columns;
    const size_t base = row * columns;
    const float square_sum =
        rms_square_sum<false>(selected_input, nullptr, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    const size_t pair = threadIdx.x;
    const size_t half = columns / 2;
    if (pair < half) {
        const float first = selected_input[base + pair] *
                            selected_weight[pair] * inverse_rms;
        const float second = selected_input[base + pair + half] *
                             selected_weight[pair + half] * inverse_rms;
        const float2 rotated = rms_rotate_pair<true>(
            first, second, pair, columns, 0,
            rope_tables + position_index * half, 0.0f);
        const float rotated_first = rotated.x;
        const float rotated_second = rotated.y;
        selected_output[base + pair] = rotated_first;
        selected_output[base + pair + half] = rotated_second;
        rms_verify_store_key_span<F16Cache>(
            use_key, target, row, start_position + position_index,
            columns, pair, half, rotated_first, rotated_second);
    }
    rms_verify_store_value_span<F16Cache>(
        use_key, target, value, row, start_position + position_index,
        position_index, key_rows, columns, threadIdx.x);
}

template <bool F16Cache>
__global__ void rms_norm_rope_verify_kernel(
    const float *__restrict__ query,
    const float *__restrict__ query_weight,
    float *__restrict__ query_output,
    size_t query_rows,
    const float *__restrict__ key,
    const float *__restrict__ key_weight,
    float *__restrict__ key_output,
    size_t key_rows,
    const float *__restrict__ value,
    void *__restrict__ key_cache,
    void *__restrict__ value_cache,
    size_t columns,
    size_t max_context,
    size_t start_position,
    size_t positions,
    const float2 *__restrict__ rope_tables,
    float epsilon) {
    __shared__ float reduction[kBlockThreads];
    const size_t rows_per_position = query_rows + key_rows;
    const size_t global_row = blockIdx.x;
    const size_t position_index = global_row / rows_per_position;
    if (position_index >= positions) {
        return;
    }
    const size_t position_row = global_row - position_index * rows_per_position;
    const bool use_key = position_row >= query_rows;
    const size_t row = use_key ? position_row - query_rows : position_row;
    const float *selected_input = use_key
                                      ? key + position_index * key_rows * columns
                                      : query + position_index * query_rows * columns;
    const float *selected_weight = use_key ? key_weight : query_weight;
    float *selected_output = use_key
                                 ? key_output + position_index * key_rows * columns
                                 : query_output + position_index * query_rows * columns;
    const size_t base = row * columns;
    const float square_sum =
        rms_square_sum<false>(selected_input, nullptr, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    const size_t pair = threadIdx.x;
    const size_t half = columns / 2;
    if (pair < half) {
        const float first = selected_input[base + pair] *
                            selected_weight[pair] * inverse_rms;
        const float second = selected_input[base + pair + half] *
                             selected_weight[pair + half] * inverse_rms;
        const float2 rotated = rms_rotate_pair<true>(
            first, second, pair, columns, 0,
            rope_tables + position_index * half, 0.0f);
        const float rotated_first = rotated.x;
        const float rotated_second = rotated.y;
        selected_output[base + pair] = rotated_first;
        selected_output[base + pair + half] = rotated_second;
        if (use_key) {
            const size_t position = start_position + position_index;
            const size_t cache_base =
                (row * max_context + position) * columns;
            rms_store_cache_pair<F16Cache>(
                key_cache, cache_base + pair, half, rotated_first,
                rotated_second);
        }
    }
    if (use_key && threadIdx.x < columns) {
        const size_t position = start_position + position_index;
        const size_t cache_index =
            (row * max_context + position) * columns + threadIdx.x;
        const size_t value_index =
            (position_index * key_rows + row) * columns + threadIdx.x;
        rms_store_cache_value<F16Cache>(
            value_cache, cache_index, value[value_index]);
    }
}

template <bool FullTile>
__global__ void rms_norm_q8_parallel_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    float *__restrict__ output,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    size_t columns,
    float epsilon) {
    __shared__ float reduction[kBlockThreads];
    const size_t q8_groups = FullTile ? columns / kBlockThreads
                                         : (columns + kBlockThreads - 1) / kBlockThreads;
    const size_t row = blockIdx.x / q8_groups;
    const size_t group = blockIdx.x % q8_groups;
    const size_t base = row * columns;
    const float square_sum = rms_square_sum<false>(input, nullptr, base, columns);
    const float reduction_sum = rms_reduce_sum(square_sum, reduction);
    const float inverse_rms =
        1.0f / sqrtf(reduction_sum / static_cast<float>(columns) + epsilon);
    const int warp = threadIdx.x >> 5;
    const size_t q8_block = group * (kBlockThreads / 32) + warp;
    if constexpr (!FullTile) {
        if (q8_block >= columns / kQ8BlockElements) {
            return;
        }
    }
    rms_quantize_warp(input, weight, output, quantized_output, quantized_sums,
                      base, columns, row, q8_block, inverse_rms);
}

__global__ void rope_neox_kernel(float *__restrict__ values,
                                 const uint32_t *__restrict__ positions,
                                 size_t tokens,
                                 size_t heads,
                                 size_t head_dim,
                                 float theta) {
    const size_t half = head_dim / 2;
    const size_t pairs = tokens * heads * half;
    const size_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) {
        return;
    }
    const size_t pair_in_head = pair % half;
    const size_t head_linear = pair / half;
    const size_t token = head_linear / heads;
    const size_t base = head_linear * head_dim;
    const double exponent = -2.0 * static_cast<double>(pair_in_head) /
                            static_cast<double>(head_dim);
    const double angle = static_cast<double>(positions[token]) *
                         pow(static_cast<double>(theta), exponent);
    double sine;
    double cosine;
    sincos(angle, &sine, &cosine);
    const float first = values[base + pair_in_head];
    const float second = values[base + pair_in_head + half];
    values[base + pair_in_head] = static_cast<float>(
        static_cast<double>(first) * cosine - static_cast<double>(second) * sine);
    values[base + pair_in_head + half] = static_cast<float>(
        static_cast<double>(first) * sine + static_cast<double>(second) * cosine);
}

template <bool DevicePosition>
__global__ void rope_at_frequencies_kernel(
    float *__restrict__ values,
    size_t host_position,
    const uint32_t *__restrict__ device_position,
    size_t tokens,
    size_t heads,
    size_t head_dim,
    const double *__restrict__ inverse_frequencies,
    bool adjacent_pairs) {
    const size_t half = head_dim / 2;
    const size_t pairs = tokens * heads * half;
    const size_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) {
        return;
    }
    const size_t pair_in_head = pair % half;
    const size_t head_linear = pair / half;
    const size_t token = head_linear / heads;
    const size_t base = head_linear * head_dim;
    const size_t first_index = base +
        (adjacent_pairs ? pair_in_head * 2 : pair_in_head);
    const size_t second_index = adjacent_pairs ? first_index + 1
                                                : first_index + half;
    const size_t position = DevicePosition
                                ? static_cast<size_t>(device_position[0])
                                : host_position;
    const double angle = static_cast<double>(position + token) *
                         inverse_frequencies[pair_in_head];
    double sine;
    double cosine;
    sincos(angle, &sine, &cosine);
    const float first = values[first_index];
    const float second = values[second_index];
    values[first_index] = static_cast<float>(
        static_cast<double>(first) * cosine - static_cast<double>(second) * sine);
    values[second_index] = static_cast<float>(
        static_cast<double>(first) * sine + static_cast<double>(second) * cosine);
}
