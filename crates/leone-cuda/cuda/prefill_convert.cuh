// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
__host__ __device__ constexpr size_t dequant_element_index(uint32_t block, uint32_t lane) {
    return static_cast<size_t>(block) * kBlockThreads + lane;
}

static_assert(dequant_element_index(0x00ffffffu, 255u) == UINT64_C(0xffffffff));
static_assert(dequant_element_index(0x01000000u, 0u) == UINT64_C(0x100000000));
static_assert(dequant_element_index(0x7ffffffeu, 255u) == UINT64_C(0x7ffffffeff));

template <bool Q4>
__global__ void dequant_k_f16_kernel(const uint8_t *__restrict__ weights,
                                     __half *__restrict__ output,
                                     size_t elements) {
    const size_t index = dequant_element_index(blockIdx.x, threadIdx.x);
    if (index >= elements) {
        return;
    }
    const size_t block_index = index / kQuantBlockElements;
    const int within = static_cast<int>(index % kQuantBlockElements);
    float value;
    if constexpr (Q4) {
        const size_t blocks = elements / kQuantBlockElements;
        const uint8_t *codes = weights + block_index * kQ4CodeBytes;
        const uint8_t *metadata = weights + blocks * kQ4CodeBytes +
                                  block_index * kQ4MetadataBytes;
        value = dequant_q4_repacked_value(codes, metadata, within);
    } else {
        const uint8_t *block = weights + block_index * kQ6BlockBytes;
        value = dequant_q6_value(block, within);
    }
    output[index] = __float2half_rn(value);
}

__global__ void dequant_q8_0_f16_kernel(
    const Q8ZeroBlock *__restrict__ weights,
    __half *__restrict__ output,
    size_t elements) {
    const size_t index = dequant_element_index(blockIdx.x, threadIdx.x);
    if (index < elements) {
        output[index] = __float2half_rn(q8_0_value(weights, index));
    }
}

void launch_dequant_f16(const uint8_t *weights,
                        uint16_t *output,
                        size_t elements,
                        int format,
                        cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((elements + kBlockThreads - 1) /
                                             kBlockThreads));
    auto *target = reinterpret_cast<__half *>(output);
    switch (format) {
    case 0:
        dequant_k_f16_kernel<false><<<grid, kBlockThreads, 0, stream>>>(
            weights, target, elements);
        break;
    case 1:
        dequant_k_f16_kernel<true><<<grid, kBlockThreads, 0, stream>>>(
            weights, target, elements);
        break;
    case 2:
        dequant_q8_0_f16_kernel<<<grid, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const Q8ZeroBlock *>(weights), target, elements);
        break;
    }
}

__global__ void f32_to_f16_kernel(const float *__restrict__ input,
                                  __half *__restrict__ output,
                                  size_t elements) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) {
        output[index] = __float2half_rn(input[index]);
    }
}

__global__ void prefill_query_to_head_kernel(
    const float *__restrict__ query,
    __half *__restrict__ output,
    size_t tokens,
    size_t heads,
    size_t head_dim) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = tokens * heads * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t token_head = index / head_dim;
    const size_t head = token_head / tokens;
    const size_t token = token_head % tokens;
    const size_t source = (token * heads + head) * head_dim + dimension;
    output[index] = __float2half_rn(query[source]);
}

__global__ void prefill_cache_to_f16_kernel(
    const float *__restrict__ key_cache,
    const float *__restrict__ value_cache,
    __half *__restrict__ key_output,
    __half *__restrict__ value_output,
    size_t heads,
    size_t head_dim,
    size_t max_context,
    size_t context_length) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = heads * context_length * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t position_head = index / head_dim;
    const size_t head = position_head / context_length;
    const size_t position = position_head % context_length;
    const size_t source =
        (head * max_context + position) * head_dim + dimension;
    key_output[index] = __float2half_rn(key_cache[source]);
    value_output[index] = __float2half_rn(value_cache[source]);
}

__global__ void prefill_q8_cache_to_f16_kernel(
    const Q8KVBlock *__restrict__ key_cache,
    const Q8KVBlock *__restrict__ value_cache,
    __half *__restrict__ key_output,
    __half *__restrict__ value_output,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t context_length) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = n_head_kv * context_length * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t position_head = index / head_dim;
    const size_t position = position_head % context_length;
    const size_t head = position_head / context_length;
    const size_t source =
        (head * max_context + position) * head_dim + dimension;
    key_output[index] = __float2half_rn(q8_kv_value(key_cache, source));
    value_output[index] = __float2half_rn(q8_kv_value(value_cache, source));
}

template <bool F16Cache, bool Q8Cache>
__global__ void prefill_span_cache_to_f16_kernel(
    const KvSpanDescriptor *__restrict__ spans,
    size_t span_count,
    __half *__restrict__ key_output,
    __half *__restrict__ value_output,
    size_t n_head_kv,
    size_t head_dim,
    size_t context_length) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = n_head_kv * context_length * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t position_head = index / head_dim;
    const size_t head = position_head / context_length;
    const size_t position = position_head % context_length;
    const KvSpanDescriptor *span = find_kv_span(
        spans, span_count, position);
    if (span == nullptr) {
        key_output[index] = __float2half_rn(0.0f);
        value_output[index] = __float2half_rn(0.0f);
        return;
    }
    const size_t source = span_cache_index(
        *span, head, head_dim, position, dimension);
    if constexpr (F16Cache) {
        key_output[index] = static_cast<const __half *>(span->key)[source];
        value_output[index] = static_cast<const __half *>(span->value)[source];
    } else if constexpr (Q8Cache) {
        key_output[index] = __float2half_rn(
            q8_kv_value(span->key, source));
        value_output[index] = __float2half_rn(
            q8_kv_value(span->value, source));
    } else {
        key_output[index] = __float2half_rn(
            static_cast<const float *>(span->key)[source]);
        value_output[index] = __float2half_rn(
            static_cast<const float *>(span->value)[source]);
    }
}

__global__ void prefill_causal_softmax_kernel(
    const float *__restrict__ scores,
    __half *__restrict__ probabilities,
    size_t heads,
    size_t tokens,
    size_t context_length,
    size_t start_position) {
    __shared__ float reduction[kPrefillSoftmaxThreads];
    const size_t row = blockIdx.x;
    if (row >= heads * tokens) {
        return;
    }
    const size_t token = row % tokens;
    const size_t causal_length = start_position + token + 1;
    const size_t base = row * context_length;
    float maximum = -CUDART_INF_F;
    for (size_t column = threadIdx.x; column < causal_length;
         column += blockDim.x) {
        maximum = fmaxf(maximum, scores[base + column]);
    }
    reduction[threadIdx.x] = maximum;
    __syncthreads();
    for (int offset = kPrefillSoftmaxThreads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            reduction[threadIdx.x] =
                fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }
    maximum = reduction[0];
    // All threads must capture the maximum before lane zero reuses slot zero
    // for the sum reduction.
    __syncthreads();
    float sum = 0.0f;
    for (size_t column = threadIdx.x; column < causal_length;
         column += blockDim.x) {
        sum += expf(scores[base + column] - maximum);
    }
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int offset = kPrefillSoftmaxThreads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            reduction[threadIdx.x] += reduction[threadIdx.x + offset];
        }
        __syncthreads();
    }
    const float inverse_sum = 1.0f / reduction[0];
    for (size_t column = threadIdx.x; column < context_length;
         column += blockDim.x) {
        const float value = column < causal_length
                                ? expf(scores[base + column] - maximum) * inverse_sum
                                : 0.0f;
        probabilities[base + column] = __float2half_rn(value);
    }
}

__global__ void prefill_head_to_token_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    size_t tokens,
    size_t heads,
    size_t head_dim) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = tokens * heads * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t token_head = index / head_dim;
    const size_t token = token_head / heads;
    const size_t head = token_head % heads;
    const size_t source = (head * tokens + token) * head_dim + dimension;
    output[index] = input[source];
}
