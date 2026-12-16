// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
// The baseline occupancy records are in fixtures/cuda-sm89-sequential.json.
// Fixed reference waves preserve the 4090 schedule without querying the device.
constexpr int kAttentionCanonicalSms = 128;
constexpr int kAttentionCanonicalF32Blocks = 8;
constexpr int kAttentionCanonicalF16Q8Blocks = 9;

size_t attention_choose_split_count(
    size_t n_head,
    size_t kv_tiles,
    int max_blocks_per_sm,
    int multiprocessors) {
    size_t selected = static_cast<size_t>(max_blocks_per_sm) < kv_tiles
                          ? static_cast<size_t>(max_blocks_per_sm)
                          : kv_tiles;
    selected = selected == 0 ? 1 : selected;
    const size_t blocks_per_wave =
        static_cast<size_t>(multiprocessors) * max_blocks_per_sm;
    size_t best_efficiency = 0;
    size_t best_waves = 0;
    for (size_t test = selected; test <= kv_tiles; ++test) {
        const size_t total_blocks = n_head * test;
        const size_t waves =
            (total_blocks + blocks_per_wave - 1) / blocks_per_wave;
        const size_t efficiency =
            100 * total_blocks / (waves * blocks_per_wave);
        if (best_efficiency >= 95 && waves > best_waves) {
            break;
        }
        if (efficiency > best_efficiency) {
            selected = test;
            best_efficiency = efficiency;
            best_waves = waves;
        }
    }
    return selected;
}

template <bool F16, bool Q8 = false>
cudaError_t attention_split_count(size_t n_head,
                                  size_t max_context,
                                  size_t *split_count) {
    constexpr int max_blocks_per_sm = F16 || Q8
        ? kAttentionCanonicalF16Q8Blocks : kAttentionCanonicalF32Blocks;
    const size_t bucket_tiles =
        (max_context + kAttentionKvTile - 1) / kAttentionKvTile;
    const size_t kv_tiles =
        bucket_tiles < static_cast<size_t>(kAttentionMaxSplitKv)
            ? bucket_tiles
            : static_cast<size_t>(kAttentionMaxSplitKv);
    if (n_head == 0 || kv_tiles == 0) {
        return cudaErrorInvalidConfiguration;
    }
    *split_count = attention_choose_split_count(
        n_head, kv_tiles, max_blocks_per_sm, kAttentionCanonicalSms);
    return cudaSuccess;
}

template <bool F16, bool Q8, bool DevicePosition, typename Cache>
int launch_attention(const float *query,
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
                     size_t context_length,
                     const uint32_t *position,
                     void *stream) {
    if (head_dim > 128) {
        return launch_wide_attention<F16, Q8, false, DevicePosition>(WideAttention{
            query, key_cache, value_cache, nullptr, 0, output, partial_max, partial_sum, partial_output,
            n_head, n_head_kv, head_dim, max_context, context_length, position, 1}, stream);
    }
    size_t split_count = 0;
    cudaError_t status =
        attention_split_count<F16, Q8>(n_head, max_context, &split_count);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t positions_per_split =
        (max_context + split_count - 1) / split_count;
    if constexpr (F16) {
        if (head_dim == 128 && positions_per_split <= kAttentionKvTile) {
            attention_partial_tiled_f16_kernel<DevicePosition, false><<<
                dim3(static_cast<unsigned int>(n_head),
                     static_cast<unsigned int>(split_count)),
                kAttentionTileThreads, 0, cuda_stream>>>(
                query, reinterpret_cast<const __half *>(key_cache),
                reinterpret_cast<const __half *>(value_cache), partial_max,
                partial_sum, partial_output, n_head, n_head_kv, head_dim,
                max_context, split_count, context_length, position);
        } else {
            attention_partial_kernel<F16, Q8, DevicePosition, false><<<
                dim3(static_cast<unsigned int>(n_head),
                     static_cast<unsigned int>(split_count)),
                kAttentionThreads, 0, cuda_stream>>>(
                query, key_cache, value_cache, partial_max, partial_sum,
                partial_output, n_head, n_head_kv, head_dim, max_context,
                split_count, context_length, position);
        }
    } else {
        attention_partial_kernel<F16, Q8, DevicePosition, false><<<
            dim3(static_cast<unsigned int>(n_head),
                 static_cast<unsigned int>(split_count)),
            kAttentionThreads, 0, cuda_stream>>>(
            query, key_cache, value_cache, partial_max, partial_sum,
            partial_output, n_head, n_head_kv, head_dim, max_context,
            split_count, context_length, position);
    }
    status = launch_status();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    attention_reduce_kernel<<<dim3(static_cast<unsigned int>(n_head), 1),
                              kAttentionThreads, 0, cuda_stream>>>(
        partial_max, partial_sum, partial_output, output,
        reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
        n_head, head_dim, split_count, 1);
    return static_cast<int>(launch_status());
}

template <bool F16, bool Q8, bool DevicePosition, bool MultiQuery>
int launch_attention_spans(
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
    const uint32_t *position,
    size_t positions,
    void *stream) {
    if (head_dim > 128) {
        return launch_wide_attention<F16, Q8, true, DevicePosition>(WideAttention{
            query, nullptr, nullptr, spans, span_count, output, partial_max, partial_sum, partial_output,
            n_head, n_head_kv, head_dim, max_context, context_length, position, positions}, stream);
    }
    size_t split_count = 0;
    cudaError_t status =
        attention_split_count<F16, Q8>(n_head, max_context, &split_count);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t positions_per_split =
        (max_context + split_count - 1) / split_count;
    if constexpr (F16) {
        if (head_dim == 128 && positions_per_split <= kAttentionKvTile) {
            attention_partial_span_kernel<
                F16, Q8, DevicePosition, MultiQuery, kAttentionTileThreads>
                <<<dim3(static_cast<unsigned int>(n_head),
                        static_cast<unsigned int>(split_count),
                        static_cast<unsigned int>(positions)),
                   kAttentionTileThreads, 0, cuda_stream>>>(
                    query, spans, span_count, partial_max, partial_sum,
                    partial_output, n_head, n_head_kv, head_dim, max_context,
                    split_count, context_length, position);
        } else {
            attention_partial_span_kernel<
                F16, Q8, DevicePosition, MultiQuery, kAttentionThreads>
                <<<dim3(static_cast<unsigned int>(n_head),
                        static_cast<unsigned int>(split_count),
                        static_cast<unsigned int>(positions)),
                   kAttentionThreads, 0, cuda_stream>>>(
                    query, spans, span_count, partial_max, partial_sum,
                    partial_output, n_head, n_head_kv, head_dim, max_context,
                    split_count, context_length, position);
        }
    } else {
        attention_partial_span_kernel<
            F16, Q8, DevicePosition, MultiQuery, kAttentionThreads>
            <<<dim3(static_cast<unsigned int>(n_head),
                    static_cast<unsigned int>(split_count),
                    static_cast<unsigned int>(positions)),
               kAttentionThreads, 0, cuda_stream>>>(
                query, spans, span_count, partial_max, partial_sum,
                partial_output, n_head, n_head_kv, head_dim, max_context,
                split_count, context_length, position);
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

__global__ void validate_device_position_kernel(
    const uint32_t *__restrict__ position,
    size_t max_context,
    size_t mapped_tokens,
    uint32_t *__restrict__ error) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const size_t value = static_cast<size_t>(position[0]);
    if (value >= max_context || value >= mapped_tokens) {
        const size_t end = max_context < mapped_tokens ? max_context : mapped_tokens;
        record_span_error(error, value, 0, end, 0);
    }
}

__global__ void validate_device_span_position_kernel(
    const uint32_t *__restrict__ position,
    const KvSpanDescriptor *__restrict__ target,
    size_t max_context,
    uint32_t *__restrict__ error) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const size_t value = static_cast<size_t>(position[0]);
    if (value >= max_context || !span_position_in_capacity(target[0], value)) {
        const KvSpanDescriptor &span = target[0];
        const size_t physical_end = span.logical_start + span.capacity_tokens;
        const size_t end = max_context < physical_end ? max_context : physical_end;
        record_span_error(error, value, span.logical_start, end, 1);
    }
}
