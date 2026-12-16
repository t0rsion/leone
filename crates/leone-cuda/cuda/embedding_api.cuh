// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_embedding_q4_k(const uint8_t *table,
                                         float *output,
                                         size_t rows,
                                         size_t columns,
                                         size_t row,
                                         void *stream) {
    embedding_kernel<true><<<1, kBlockThreads, 0,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
        table, nullptr, output, rows, columns, row);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q6_k(const uint8_t *table,
                                         float *output,
                                         size_t rows,
                                         size_t columns,
                                         size_t row,
                                         void *stream) {
    embedding_kernel<false><<<1, kBlockThreads, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        table, nullptr, output, rows, columns, row);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q4_k_device_row(
    const uint8_t *table,
    const uint32_t *row,
    float *output,
    size_t rows,
    size_t columns,
    void *stream) {
    embedding_kernel<true><<<1, kBlockThreads, 0,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
        table, row, output, rows, columns, 0);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q6_k_device_row(
    const uint8_t *table,
    const uint32_t *row,
    float *output,
    size_t rows,
    size_t columns,
    void *stream) {
    embedding_kernel<false><<<1, kBlockThreads, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        table, row, output, rows, columns, 0);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q4_k_batch(
    const uint8_t *table,
    const uint32_t *rows,
    float *output,
    size_t table_rows,
    size_t columns,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * columns;
    embedding_batch_kernel<true><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        table, rows, output, table_rows, columns, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q6_k_batch(
    const uint8_t *table,
    const uint32_t *rows,
    float *output,
    size_t table_rows,
    size_t columns,
    size_t tokens,
    void *stream) {
    const size_t elements = tokens * columns;
    embedding_batch_kernel<false><<<
        element_grid(elements), kBlockThreads, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        table, rows, output, table_rows, columns, tokens);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q8_0(
    const uint8_t *table,
    float *output,
    size_t rows,
    size_t columns,
    size_t row,
    void *stream) {
    embedding_q8_0_kernel<<<element_grid(columns), kBlockThreads, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Q8ZeroBlock *>(table), nullptr, output,
        rows, columns, 1, row);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q8_0_device_row(
    const uint8_t *table,
    const uint32_t *row,
    float *output,
    size_t rows,
    size_t columns,
    void *stream) {
    embedding_q8_0_kernel<<<element_grid(columns), kBlockThreads, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Q8ZeroBlock *>(table), row, output,
        rows, columns, 1, 0);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_embedding_q8_0_batch(
    const uint8_t *table,
    const uint32_t *rows,
    float *output,
    size_t table_rows,
    size_t columns,
    size_t tokens,
    void *stream) {
    embedding_q8_0_kernel<<<element_grid(tokens * columns), kBlockThreads, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Q8ZeroBlock *>(table), rows, output,
        table_rows, columns, tokens, 0);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_copy_f32_row(const float *input,
                                        float *output,
                                        size_t row,
                                        size_t columns,
                                        void *stream) {
    copy_f32_row_kernel<<<element_grid(columns), kBlockThreads, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(
        input, output, row, columns);
    return static_cast<int>(launch_status());
}
