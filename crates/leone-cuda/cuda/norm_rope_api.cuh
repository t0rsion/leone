// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_rms_norm(const float *input,
                                   const float *weight,
                                   float *output,
                                   size_t rows,
                                   size_t columns,
                                   float epsilon,
                                   void *stream) {
    rms_norm_kernel<false, false><<<
        static_cast<unsigned int>(rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        input, nullptr, weight, nullptr, output, rows, columns, epsilon);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rms_norm_q8_parallel(
    const float *input,
    const float *weight,
    float *output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t rows,
    size_t columns,
    float epsilon,
    void *stream) {
    const size_t q8_groups = (columns + kBlockThreads - 1) / kBlockThreads;
    if (columns % kBlockThreads == 0) {
        rms_norm_q8_parallel_kernel<true><<<
            static_cast<unsigned int>(rows * q8_groups), kBlockThreads, 0,
            reinterpret_cast<cudaStream_t>(stream)>>>(
            input, weight, output,
            reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
            columns, epsilon);
    } else {
        rms_norm_q8_parallel_kernel<false><<<
            static_cast<unsigned int>(rows * q8_groups), kBlockThreads, 0,
            reinterpret_cast<cudaStream_t>(stream)>>>(
            input, weight, output,
            reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
            columns, epsilon);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rms_norm_residual(const float *left,
                                            const float *right,
                                            const float *weight,
                                            float *output,
                                            size_t rows,
                                            size_t columns,
                                            float epsilon,
                                            void *stream) {
    rms_norm_kernel<true, false><<<
        static_cast<unsigned int>(rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        left, right, weight, nullptr, output, rows, columns, epsilon);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rms_norm_residual_store(
    const float *left,
    const float *right,
    const float *weight,
    float *residual,
    float *output,
    size_t rows,
    size_t columns,
    float epsilon,
    void *stream) {
    rms_norm_kernel<true, true><<<
        static_cast<unsigned int>(rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        left, right, weight, residual, output, rows, columns, epsilon);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rms_norm_rope(
    const float *input,
    const float *weight,
    float *output,
    size_t rows,
    size_t columns,
    size_t position,
    float epsilon,
    float theta,
    void *stream) {
    rms_norm_rope_kernel<false, false, false, false><<<
        static_cast<unsigned int>(rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, rows, nullptr, nullptr, nullptr, 0,
        columns, position, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        epsilon, theta);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rms_norm_rope_device_position(
    const float *input,
    const float *weight,
    float *output,
    size_t rows,
    size_t columns,
    const uint32_t *position,
    float epsilon,
    float theta,
    void *stream) {
    rms_norm_rope_kernel<true, false, false, false><<<
        static_cast<unsigned int>(rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, rows, nullptr, nullptr, nullptr, 0,
        columns, 0, position, nullptr, nullptr, nullptr, nullptr, 0,
        epsilon, theta);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_qk_norm_rope(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    size_t columns,
    const float *rope_table,
    float epsilon,
    void *stream) {
    rms_norm_rope_kernel<false, true, false, false><<<
        static_cast<unsigned int>(query_rows + key_rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        query, query_weight, query_output, query_rows,
        key, key_weight, key_output, key_rows, columns, 0, nullptr,
        reinterpret_cast<const float2 *>(rope_table), nullptr, nullptr,
        nullptr, 0, epsilon, 0.0f);
    return static_cast<int>(launch_status());
}

template <bool DevicePosition, bool F16Cache>
int launch_qk_norm_rope_kv_append(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    void *key_cache,
    void *value_cache,
    size_t columns,
    size_t max_context,
    size_t host_position,
    const uint32_t *device_position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    rms_norm_rope_kernel<DevicePosition, true, true, F16Cache><<<
        static_cast<unsigned int>(query_rows + key_rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        query, query_weight, query_output, query_rows,
        key, key_weight, key_output, key_rows, columns, host_position,
        device_position, reinterpret_cast<const float2 *>(rope_table),
        value, key_cache, value_cache, max_context, epsilon, 0.0f);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_qk_norm_rope_kv_append(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    float *key_cache,
    float *value_cache,
    size_t columns,
    size_t max_context,
    size_t position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append<false, false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, position, nullptr, rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_f16(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t columns,
    size_t max_context,
    size_t position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append<false, true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, position, nullptr, rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_device_position(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    float *key_cache,
    float *value_cache,
    size_t columns,
    size_t max_context,
    const uint32_t *position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append<true, false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, 0, position, rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_f16_device_position(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t columns,
    size_t max_context,
    const uint32_t *position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append<true, true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, 0, position, rope_table, epsilon, stream);
}

template <bool DevicePosition, bool F16Cache>
int launch_qk_norm_rope_kv_append_span(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t host_position,
    const uint32_t *device_position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    rms_norm_rope_span_kernel<DevicePosition, true, F16Cache><<<
        static_cast<unsigned int>(query_rows + key_rows), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        query, query_weight, query_output, query_rows,
        key, key_weight, key_output, key_rows, columns, host_position,
        device_position, reinterpret_cast<const float2 *>(rope_table), value,
        target, epsilon, 0.0f);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_qk_norm_rope_kv_append_span(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append_span<false, false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, position, nullptr,
        rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_span_f16(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append_span<false, true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, position, nullptr,
        rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_span_device_position(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    const uint32_t *position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append_span<true, false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, 0, position,
        rope_table, epsilon, stream);
}

extern "C" int ie_launch_qk_norm_rope_kv_append_span_f16_device_position(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    const uint32_t *position,
    const float *rope_table,
    float epsilon,
    void *stream) {
    return launch_qk_norm_rope_kv_append_span<true, true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, 0, position,
        rope_table, epsilon, stream);
}

template <bool F16Cache, typename Cache>
int launch_verify_qk_norm_rope_kv_append(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    Cache *key_cache,
    Cache *value_cache,
    size_t columns,
    size_t max_context,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t pairs = columns / 2;
    prepare_verify_rope_tables_kernel<<<
        element_grid(pairs * positions), kBlockThreads, 0, cuda_stream>>>(
        inverse_frequencies, reinterpret_cast<float2 *>(rope_table), pairs,
        start_position, positions);
    cudaError_t status = launch_status();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    rms_norm_rope_verify_kernel<F16Cache><<<
        static_cast<unsigned int>((query_rows + key_rows) * positions),
        kBlockThreads, 0, cuda_stream>>>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, start_position, positions,
        reinterpret_cast<const float2 *>(rope_table), epsilon);
    return static_cast<int>(launch_status());
}

template <bool F16Cache>
int launch_verify_qk_norm_rope_kv_append_span(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t pairs = columns / 2;
    prepare_verify_rope_tables_kernel<<<
        element_grid(pairs * positions), kBlockThreads, 0, cuda_stream>>>(
        inverse_frequencies, reinterpret_cast<float2 *>(rope_table), pairs,
        start_position, positions);
    cudaError_t status = launch_status();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    rms_norm_rope_verify_span_kernel<F16Cache><<<
        static_cast<unsigned int>((query_rows + key_rows) * positions),
        kBlockThreads, 0, cuda_stream>>>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, start_position,
        positions, reinterpret_cast<const float2 *>(rope_table), epsilon);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_verify_qk_norm_rope_kv_append(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    float *key_cache,
    float *value_cache,
    size_t columns,
    size_t max_context,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    return launch_verify_qk_norm_rope_kv_append<false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, start_position, positions, inverse_frequencies,
        rope_table, epsilon, stream);
}

extern "C" int ie_launch_verify_qk_norm_rope_kv_append_f16(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    uint16_t *key_cache,
    uint16_t *value_cache,
    size_t columns,
    size_t max_context,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    return launch_verify_qk_norm_rope_kv_append<true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, key_cache, value_cache, columns,
        max_context, start_position, positions, inverse_frequencies,
        rope_table, epsilon, stream);
}

extern "C" int ie_launch_verify_qk_norm_rope_kv_append_span(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    return launch_verify_qk_norm_rope_kv_append_span<false>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, start_position,
        positions, inverse_frequencies, rope_table, epsilon, stream);
}

extern "C" int ie_launch_verify_qk_norm_rope_kv_append_span_f16(
    const float *query,
    const float *query_weight,
    float *query_output,
    size_t query_rows,
    const float *key,
    const float *key_weight,
    float *key_output,
    size_t key_rows,
    const float *value,
    const KvSpanDescriptor *target,
    size_t columns,
    size_t start_position,
    size_t positions,
    const double *inverse_frequencies,
    float *rope_table,
    float epsilon,
    void *stream) {
    return launch_verify_qk_norm_rope_kv_append_span<true>(
        query, query_weight, query_output, query_rows, key, key_weight,
        key_output, key_rows, value, target, columns, start_position,
        positions, inverse_frequencies, rope_table, epsilon, stream);
}

extern "C" int ie_launch_prepare_rope_table(
    const double *inverse_frequencies,
    float *table,
    size_t pairs,
    size_t position,
    void *stream) {
    prepare_rope_table_kernel<false><<<element_grid(pairs), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        inverse_frequencies, reinterpret_cast<float2 *>(table), pairs,
        position, nullptr);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_prepare_rope_table_device_position(
    const double *inverse_frequencies,
    float *table,
    size_t pairs,
    const uint32_t *position,
    void *stream) {
    prepare_rope_table_kernel<true><<<element_grid(pairs), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        inverse_frequencies, reinterpret_cast<float2 *>(table), pairs,
        0, position);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rope_neox(float *values,
                                    const uint32_t *positions,
                                    size_t tokens,
                                    size_t heads,
                                    size_t head_dim,
                                    float theta,
                                    void *stream) {
    const size_t pairs = tokens * heads * head_dim / 2;
    rope_neox_kernel<<<element_grid(pairs), kBlockThreads, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
        values, positions, tokens, heads, head_dim, theta);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rope_at_frequencies(
    float *values,
    size_t position,
    size_t tokens,
    size_t heads,
    size_t head_dim,
    const double *inverse_frequencies,
    bool adjacent_pairs,
    void *stream) {
    const size_t pairs = tokens * heads * head_dim / 2;
    rope_at_frequencies_kernel<false><<<
        element_grid(pairs), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        values, position, nullptr, tokens, heads, head_dim, inverse_frequencies,
        adjacent_pairs);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_rope_at_frequencies_device_position(
    float *values,
    const uint32_t *position,
    size_t tokens,
    size_t heads,
    size_t head_dim,
    const double *inverse_frequencies,
    bool adjacent_pairs,
    void *stream) {
    const size_t pairs = tokens * heads * head_dim / 2;
    rope_at_frequencies_kernel<true><<<
        element_grid(pairs), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        values, 0, position, tokens, heads, head_dim, inverse_frequencies,
        adjacent_pairs);
    return static_cast<int>(launch_status());
}
