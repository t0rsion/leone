// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_kv_append(const float *key,
                                     const float *value,
                                     float *key_cache,
                                     float *value_cache,
                                     size_t n_head_kv,
                                     size_t head_dim,
                                     size_t max_context,
                                     size_t position,
                                     void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_kernel<false, false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_device_position(
    const float *key,
    const float *value,
    float *key_cache,
    float *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_kernel<false, true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_f16(
    const float *key,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_kernel<true, false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_f16_device_position(
    const float *key,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_kernel<true, true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_q8(
    const float *key,
    const float *value,
    uint8_t *key_cache,
    uint8_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t position,
    void *stream) {
    const size_t blocks = n_head_kv * head_dim / kQ8BlockElements;
    kv_append_q8_kernel<false><<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, reinterpret_cast<Q8KVBlock *>(key_cache),
        reinterpret_cast<Q8KVBlock *>(value_cache), n_head_kv, head_dim,
        max_context, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_q8_device_position(
    const float *key,
    const float *value,
    uint8_t *key_cache,
    uint8_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    const uint32_t *position,
    void *stream) {
    const size_t blocks = n_head_kv * head_dim / kQ8BlockElements;
    kv_append_q8_kernel<true><<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, reinterpret_cast<Q8KVBlock *>(key_cache),
        reinterpret_cast<Q8KVBlock *>(value_cache), n_head_kv, head_dim,
        max_context, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk(
    const float *key,
    const float *value,
    float *key_cache,
    float *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * n_head_kv * head_dim;
    kv_append_chunk_kernel<false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, start_position, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk_f16(
    const float *key,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * n_head_kv * head_dim;
    kv_append_chunk_kernel<true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, key_cache, value_cache, n_head_kv, head_dim,
        max_context, start_position, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk_q8(
    const float *key,
    const float *value,
    uint8_t *key_cache,
    uint8_t *value_cache,
    size_t n_head_kv,
    size_t head_dim,
    size_t max_context,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t blocks = tokens * n_head_kv * head_dim / kQ8BlockElements;
    kv_append_chunk_q8_kernel<<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, reinterpret_cast<Q8KVBlock *>(key_cache),
        reinterpret_cast<Q8KVBlock *>(value_cache), n_head_kv, head_dim,
        max_context, start_position, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_span_kernel<false, false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span_device_position(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    const uint32_t *position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_span_kernel<false, true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span_f16(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_span_kernel<true, false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span_f16_device_position(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    const uint32_t *position,
    void *stream) {
    const size_t elements = n_head_kv * head_dim;
    kv_append_span_kernel<true, true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span_q8(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t position,
    void *stream) {
    const size_t blocks = n_head_kv * head_dim / kQ8BlockElements;
    kv_append_span_q8_kernel<<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_span_q8_device_position(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    const uint32_t *position,
    void *stream) {
    const size_t blocks = n_head_kv * head_dim / kQ8BlockElements;
    kv_append_span_q8_kernel<<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, 0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk_span(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * n_head_kv * head_dim;
    kv_append_chunk_span_kernel<false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, start_position, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk_span_f16(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * n_head_kv * head_dim;
    kv_append_chunk_span_kernel<true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, start_position, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_kv_append_chunk_span_q8(
    const float *key,
    const float *value,
    const KvSpanDescriptor *target,
    size_t n_head_kv,
    size_t head_dim,
    size_t start_position,
    size_t tokens,
    void *stream) {
    const size_t blocks = tokens * n_head_kv * head_dim / kQ8BlockElements;
    kv_append_chunk_span_q8_kernel<<<
        element_grid(blocks * 32), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        key, value, target, n_head_kv, head_dim, start_position, tokens);
    return static_cast<int>(launch_status());
}
