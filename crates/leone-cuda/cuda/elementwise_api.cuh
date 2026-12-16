// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_swiglu(const float *gate,
                                 const float *up,
                                 float *output,
                                 size_t elements,
                                 void *stream) {
    swiglu_kernel<<<element_grid(elements), kBlockThreads, 0,
                    reinterpret_cast<cudaStream_t>(stream)>>>(
        gate, up, output, elements);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_swiglu_q8(
    const float *gate,
    const float *up,
    float *output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    size_t elements,
    void *stream) {
    if (elements % kBlockThreads == 0) {
        swiglu_q8_kernel<true><<<element_grid(elements), kBlockThreads, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
            gate, up, output, reinterpret_cast<Q8_1Block *>(quantized_output),
            quantized_sums, elements);
    } else {
        swiglu_q8_kernel<false><<<element_grid(elements), kBlockThreads, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
            gate, up, output, reinterpret_cast<Q8_1Block *>(quantized_output),
            quantized_sums, elements);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_residual_add(const float *left,
                                       const float *right,
                                       float *output,
                                       size_t elements,
                                       void *stream) {
    residual_add_kernel<<<element_grid(elements), kBlockThreads, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(
        left, right, output, elements);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_write_u32(uint32_t *output,
                                    uint32_t value,
                                    void *stream) {
    write_u32_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        output, value);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_increment_u32(uint32_t *output,
                                         void *stream) {
    increment_u32_kernel<<<1, 1, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(output);
    return static_cast<int>(launch_status());
}
