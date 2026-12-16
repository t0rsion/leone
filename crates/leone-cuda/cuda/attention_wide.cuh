struct WideAttention {
    const float *query;
    const void *key;
    const void *value;
    const KvSpanDescriptor *spans;
    size_t span_count;
    float *output;
    float *partial_max;
    float *partial_sum;
    float *partial_output;
    size_t heads;
    size_t kv_heads;
    size_t head_dim;
    size_t max_context;
    size_t context_length;
    const uint32_t *position;
    size_t positions;
};

struct WideCacheRow {
    const void *key;
    const void *value;
    size_t offset;
};

template <bool Spans>
__device__ bool wide_cache_row(const WideAttention &args, size_t head,
                              size_t position, WideCacheRow *row) {
    if constexpr (Spans) {
        const KvSpanDescriptor *span = find_kv_span(args.spans, args.span_count, position);
        if (span == nullptr) {
            return false;
        }
        *row = {span->key, span->value, span_cache_index(*span, head, args.head_dim, position, 0)};
    } else {
        *row = {args.key, args.value, (head * args.max_context + position) * args.head_dim};
    }
    return true;
}

__device__ float wide_reduce_dot(float product, float *reduction) {
    reduction[threadIdx.x] = product;
    __syncthreads();
    for (int stride = 128; stride != 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float sum = reduction[0];
    __syncthreads();
    return sum;
}

template <bool F16, bool Q8>
__device__ float wide_dot(const float *query, const WideCacheRow &row,
                         size_t head_dim, float *reduction) {
    float product = 0.0f;
    if (threadIdx.x < head_dim) {
        product = query[threadIdx.x] * attention_cache_value<F16, Q8>(row.key, row.offset + threadIdx.x);
    }
    return wide_reduce_dot(product, reduction) / sqrtf(static_cast<float>(head_dim));
}

template <bool F16, bool Q8, bool Spans>
__device__ void wide_accumulate(const WideAttention &args, size_t kv_head,
                               size_t start, size_t count, const float *query,
                               float *reduction, float *maximum, float *sum,
                               float *numerator) {
    for (size_t position = start; position < start + count; ++position) {
        WideCacheRow row;
        if (!wide_cache_row<Spans>(args, kv_head, position, &row)) {
            continue;
        }
        const float score = wide_dot<F16, Q8>(query, row, args.head_dim, reduction);
        const float next_max = fmaxf(*maximum, score);
        const float previous_scale = *sum == 0.0f ? 0.0f : expf(*maximum - next_max);
        const float score_scale = expf(score - next_max);
        *sum = *sum * previous_scale + score_scale;
        *maximum = next_max;
        if (threadIdx.x < args.head_dim) {
            const float value = attention_cache_value<F16, Q8>(row.value, row.offset + threadIdx.x);
            *numerator = *numerator * previous_scale + value * score_scale;
        }
    }
}

template <bool F16, bool Q8, bool Spans, bool DevicePosition>
__global__ void wide_attention_partial_kernel(WideAttention args, size_t splits) {
    __shared__ float reduction[256];
    const size_t head = blockIdx.x;
    const size_t split = blockIdx.y;
    const size_t query_index = blockIdx.z;
    const size_t partial = (query_index * args.heads + head) * splits + split;
    const size_t mapped = Spans ? attention_span_mapped_tokens(args.spans, args.span_count) : args.max_context;
    size_t context = 0;
    if (!attention_span_context_length<DevicePosition>(args.max_context, mapped,
            args.context_length, query_index, args.position, &context)) {
        attention_write_invalid_span_partial(query_index, head, split, args.heads, splits,
            args.head_dim, args.partial_max, args.partial_sum, args.partial_output);
        return;
    }
    const size_t quotient = context / splits;
    const size_t remainder = context % splits;
    const size_t start = split * quotient + (split < remainder ? split : remainder);
    const size_t count = quotient + (split < remainder ? 1 : 0);
    float maximum = -CUDART_INF_F;
    float sum = 0.0f;
    float numerator = 0.0f;
    wide_accumulate<F16, Q8, Spans>(args, head / (args.heads / args.kv_heads), start, count,
        args.query + (query_index * args.heads + head) * args.head_dim,
        reduction, &maximum, &sum, &numerator);
    if (threadIdx.x == 0) {
        args.partial_max[partial] = maximum;
        args.partial_sum[partial] = sum;
    }
    if (threadIdx.x < args.head_dim) {
        args.partial_output[partial * args.head_dim + threadIdx.x] = numerator;
    }
}

__global__ void wide_attention_reduce_kernel(WideAttention args, size_t splits) {
    const size_t dimension = threadIdx.x;
    if (dimension >= args.head_dim) {
        return;
    }
    const size_t query = static_cast<size_t>(blockIdx.y) * args.heads + blockIdx.x;
    const size_t base = query * splits;
    float maximum = -CUDART_INF_F;
    for (size_t split = 0; split < splits; ++split) {
        maximum = fmaxf(maximum, args.partial_max[base + split]);
    }
    float sum = 0.0f;
    float numerator = 0.0f;
    for (size_t split = 0; split < splits; ++split) {
        const size_t partial = base + split;
        if (args.partial_sum[partial] != 0.0f) {
            const float scale = expf(args.partial_max[partial] - maximum);
            sum += args.partial_sum[partial] * scale;
            numerator += args.partial_output[partial * args.head_dim + dimension] * scale;
        }
    }
    args.output[query * args.head_dim + dimension] = numerator / sum;
}

template <bool F16, bool Q8, bool Spans, bool DevicePosition>
int launch_wide_attention(WideAttention args, void *stream) {
    // Rust bounds head dimensions to 256 and allocates this split capacity per query.
    const size_t splits = std::min<size_t>(64, (args.max_context + kAttentionKvTile - 1) / kAttentionKvTile);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    wide_attention_partial_kernel<F16, Q8, Spans, DevicePosition><<<
        dim3(static_cast<unsigned int>(args.heads), static_cast<unsigned int>(splits),
             static_cast<unsigned int>(args.positions)), 256, 0, cuda_stream>>>(args, splits);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    wide_attention_reduce_kernel<<<dim3(static_cast<unsigned int>(args.heads),
        static_cast<unsigned int>(args.positions)), 256, 0, cuda_stream>>>(args, splits);
    return static_cast<int>(cudaGetLastError());
}
