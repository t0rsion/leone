// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
template <bool F16, bool DevicePosition>
__global__ void kv_append_kernel(const float *__restrict__ key,
                                 const float *__restrict__ value,
                                 void *__restrict__ key_cache,
                                 void *__restrict__ value_cache,
                                 size_t n_head_kv,
                                 size_t head_dim,
                                 size_t max_context,
                                 size_t host_position,
                                 const uint32_t *__restrict__ device_position) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = n_head_kv * head_dim;
    if (index < elements) {
        const size_t position = DevicePosition
                                    ? static_cast<size_t>(device_position[0])
                                    : host_position;
        // The host path checks the position in Rust. A device position lives
        // on the device and cannot be checked there, so guard the store here.
        // The caller keeps position below max_context; this only stops an
        // out-of-bounds write if that invariant ever breaks.
        if (position >= max_context) {
            return;
        }
        const size_t head = index / head_dim;
        const size_t dimension = index % head_dim;
        const size_t cache_index =
            (head * max_context + position) * head_dim + dimension;
        if constexpr (F16) {
            static_cast<__half *>(key_cache)[cache_index] =
                __float2half_rn(key[index]);
            static_cast<__half *>(value_cache)[cache_index] =
                __float2half_rn(value[index]);
        } else {
            static_cast<float *>(key_cache)[cache_index] = key[index];
            static_cast<float *>(value_cache)[cache_index] = value[index];
        }
    }
}

template <bool DevicePosition>
__global__ void kv_append_q8_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    Q8KVBlock *__restrict__ key_cache,
    Q8KVBlock *__restrict__ value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t host_position,
    const uint32_t *__restrict__ device_position) {
    const size_t warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t source_block =
        blockIdx.x * (blockDim.x / 32) + warp;
    const size_t blocks_per_head = head_dim / kQ8BlockElements;
    const size_t blocks = n_head_kv * blocks_per_head;
    if (source_block >= blocks) {
        return;
    }
    const size_t position = DevicePosition
                                ? static_cast<size_t>(device_position[0])
                                : host_position;
    if (position >= max_context) {
        return;
    }
    const size_t head = source_block / blocks_per_head;
    const size_t block_in_head = source_block % blocks_per_head;
    const size_t source = source_block * kQ8BlockElements + lane;
    float key_max = fabsf(key[source]);
    float value_max = fabsf(value[source]);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        key_max = fmaxf(key_max, __shfl_down_sync(0xffffffff, key_max, offset));
        value_max = fmaxf(value_max, __shfl_down_sync(0xffffffff, value_max, offset));
    }
    key_max = __shfl_sync(0xffffffff, key_max, 0);
    value_max = __shfl_sync(0xffffffff, value_max, 0);
    const __half key_scale_half = __float2half_rn(key_max / 127.0f);
    const __half value_scale_half = __float2half_rn(value_max / 127.0f);
    const float key_scale = __half2float(key_scale_half);
    const float value_scale = __half2float(value_scale_half);
    const size_t cache_block =
        (head * max_context + position) * blocks_per_head + block_in_head;
    key_cache[cache_block].qs[lane] = key_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(key[source] / key_scale))));
    value_cache[cache_block].qs[lane] = value_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(value[source] / value_scale))));
    if (lane == 0) {
        key_cache[cache_block].d = key_scale_half;
        value_cache[cache_block].d = value_scale_half;
    }
}

template <bool F16, bool DevicePosition>
__global__ void kv_append_span_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    const KvSpanDescriptor *__restrict__ target,
    size_t n_head_kv,
    size_t head_dim,
    size_t host_position,
    const uint32_t *__restrict__ device_position) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = n_head_kv * head_dim;
    if (index >= elements) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    const size_t position = DevicePosition
                                ? static_cast<size_t>(device_position[0])
                                : host_position;
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t head = index / head_dim;
    const size_t dimension = index % head_dim;
    const size_t cache_index = span_cache_index(
        span, head, head_dim, position, dimension);
    if constexpr (F16) {
        static_cast<__half *>(const_cast<void *>(span.key))[cache_index] =
            __float2half_rn(key[index]);
        static_cast<__half *>(const_cast<void *>(span.value))[cache_index] =
            __float2half_rn(value[index]);
    } else {
        static_cast<float *>(const_cast<void *>(span.key))[cache_index] =
            key[index];
        static_cast<float *>(const_cast<void *>(span.value))[cache_index] =
            value[index];
    }
}

__global__ void kv_append_span_q8_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    const KvSpanDescriptor *__restrict__ target,
    size_t n_head_kv,
    size_t head_dim,
    size_t host_position,
    const uint32_t *__restrict__ device_position) {
    const size_t warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t source_block =
        blockIdx.x * (blockDim.x / 32) + warp;
    const size_t blocks_per_head = head_dim / kQ8BlockElements;
    const size_t blocks = n_head_kv * blocks_per_head;
    if (source_block >= blocks) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    const size_t position = device_position == nullptr
                                ? host_position
                                : static_cast<size_t>(device_position[0]);
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t head = source_block / blocks_per_head;
    const size_t block_in_head = source_block % blocks_per_head;
    const size_t source = source_block * kQ8BlockElements + lane;
    float key_max = fabsf(key[source]);
    float value_max = fabsf(value[source]);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        key_max = fmaxf(key_max, __shfl_down_sync(0xffffffff, key_max, offset));
        value_max = fmaxf(value_max, __shfl_down_sync(0xffffffff, value_max, offset));
    }
    key_max = __shfl_sync(0xffffffff, key_max, 0);
    value_max = __shfl_sync(0xffffffff, value_max, 0);
    const __half key_scale_half = __float2half_rn(key_max / 127.0f);
    const __half value_scale_half = __float2half_rn(value_max / 127.0f);
    const float key_scale = __half2float(key_scale_half);
    const float value_scale = __half2float(value_scale_half);
    const size_t cache_index = span_cache_index(
        span, head, blocks_per_head, position, block_in_head);
    auto *key_cache = static_cast<Q8KVBlock *>(const_cast<void *>(span.key));
    auto *value_cache = static_cast<Q8KVBlock *>(const_cast<void *>(span.value));
    key_cache[cache_index].qs[lane] = key_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(key[source] / key_scale))));
    value_cache[cache_index].qs[lane] = value_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(value[source] / value_scale))));
    if (lane == 0) {
        key_cache[cache_index].d = key_scale_half;
        value_cache[cache_index].d = value_scale_half;
    }
}

template <bool F16>
__global__ void kv_append_chunk_span_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    const KvSpanDescriptor *__restrict__ target,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = tokens * n_head_kv * head_dim;
    if (index >= elements) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    const size_t token_head = index / head_dim;
    const size_t token = token_head / n_head_kv;
    const size_t head = token_head % n_head_kv;
    const size_t position = start_position + token;
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t cache_index = span_cache_index(
        span, head, head_dim, position, dimension);
    if constexpr (F16) {
        static_cast<__half *>(const_cast<void *>(span.key))[cache_index] =
            __float2half_rn(key[index]);
        static_cast<__half *>(const_cast<void *>(span.value))[cache_index] =
            __float2half_rn(value[index]);
    } else {
        static_cast<float *>(const_cast<void *>(span.key))[cache_index] =
            key[index];
        static_cast<float *>(const_cast<void *>(span.value))[cache_index] =
            value[index];
    }
}

__global__ void kv_append_chunk_span_q8_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    const KvSpanDescriptor *__restrict__ target,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens) {
    const size_t warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t source_block = blockIdx.x * (blockDim.x / 32) + warp;
    const size_t blocks_per_head = head_dim / kQ8BlockElements;
    const size_t blocks_per_token = n_head_kv * blocks_per_head;
    const size_t total_blocks = tokens * blocks_per_token;
    if (source_block >= total_blocks) {
        return;
    }
    const KvSpanDescriptor &span = target[0];
    const size_t token = source_block / blocks_per_token;
    const size_t within_token = source_block % blocks_per_token;
    const size_t head = within_token / blocks_per_head;
    const size_t block_in_head = within_token % blocks_per_head;
    const size_t position = start_position + token;
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t source = source_block * kQ8BlockElements + lane;
    float key_max = fabsf(key[source]);
    float value_max = fabsf(value[source]);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        key_max = fmaxf(key_max, __shfl_down_sync(0xffffffff, key_max, offset));
        value_max = fmaxf(value_max, __shfl_down_sync(0xffffffff, value_max, offset));
    }
    key_max = __shfl_sync(0xffffffff, key_max, 0);
    value_max = __shfl_sync(0xffffffff, value_max, 0);
    const __half key_scale_half = __float2half_rn(key_max / 127.0f);
    const __half value_scale_half = __float2half_rn(value_max / 127.0f);
    const float key_scale = __half2float(key_scale_half);
    const float value_scale = __half2float(value_scale_half);
    const size_t cache_index = span_cache_index(
        span, head, blocks_per_head, position, block_in_head);
    auto *key_cache = static_cast<Q8KVBlock *>(const_cast<void *>(span.key));
    auto *value_cache = static_cast<Q8KVBlock *>(const_cast<void *>(span.value));
    key_cache[cache_index].qs[lane] = key_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(key[source] / key_scale))));
    value_cache[cache_index].qs[lane] = value_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(value[source] / value_scale))));
    if (lane == 0) {
        key_cache[cache_index].d = key_scale_half;
        value_cache[cache_index].d = value_scale_half;
    }
}

template <bool F16>
__global__ void kv_append_chunk_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    void *__restrict__ key_cache,
    void *__restrict__ value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = tokens * n_head_kv * head_dim;
    if (index >= elements) {
        return;
    }
    const size_t dimension = index % head_dim;
    const size_t token_head = index / head_dim;
    const size_t token = token_head / n_head_kv;
    const size_t head = token_head % n_head_kv;
    const size_t cache_index =
        (head * max_context + start_position + token) * head_dim + dimension;
    if constexpr (F16) {
        static_cast<__half *>(key_cache)[cache_index] =
            __float2half_rn(key[index]);
        static_cast<__half *>(value_cache)[cache_index] =
            __float2half_rn(value[index]);
    } else {
        static_cast<float *>(key_cache)[cache_index] = key[index];
        static_cast<float *>(value_cache)[cache_index] = value[index];
    }
}

__global__ void kv_append_chunk_q8_kernel(
    const float *__restrict__ key,
    const float *__restrict__ value,
    Q8KVBlock *__restrict__ key_cache,
    Q8KVBlock *__restrict__ value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens) {
    const size_t warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t source_block = blockIdx.x * (blockDim.x / 32) + warp;
    const size_t blocks_per_head = head_dim / kQ8BlockElements;
    const size_t blocks_per_token = n_head_kv * blocks_per_head;
    const size_t total_blocks = tokens * blocks_per_token;
    if (source_block >= total_blocks) {
        return;
    }
    const size_t token = source_block / blocks_per_token;
    const size_t within_token = source_block % blocks_per_token;
    const size_t head = within_token / blocks_per_head;
    const size_t block_in_head = within_token % blocks_per_head;
    const size_t source = source_block * kQ8BlockElements + lane;
    float key_max = fabsf(key[source]);
    float value_max = fabsf(value[source]);
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        key_max = fmaxf(key_max, __shfl_down_sync(0xffffffff, key_max, offset));
        value_max = fmaxf(value_max, __shfl_down_sync(0xffffffff, value_max, offset));
    }
    key_max = __shfl_sync(0xffffffff, key_max, 0);
    value_max = __shfl_sync(0xffffffff, value_max, 0);
    const __half key_scale_half = __float2half_rn(key_max / 127.0f);
    const __half value_scale_half = __float2half_rn(value_max / 127.0f);
    const float key_scale = __half2float(key_scale_half);
    const float value_scale = __half2float(value_scale_half);
    const size_t position = start_position + token;
    const size_t cache_block =
        (head * max_context + position) * blocks_per_head + block_in_head;
    key_cache[cache_block].qs[lane] = key_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(key[source] / key_scale))));
    value_cache[cache_block].qs[lane] = value_scale == 0.0f
        ? 0
        : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(value[source] / value_scale))));
    if (lane == 0) {
        key_cache[cache_block].d = key_scale_half;
        value_cache[cache_block].d = value_scale_half;
    }
}
