// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_argmax(const float *input,
                                 size_t elements,
                                 size_t rows,
                                 uint32_t *output,
                                 size_t output_offset,
                                 float *partial_values,
                                 uint32_t *partial_indices,
                                 void *stream) {
    if (elements == 0 || elements > UINT32_MAX || rows == 0 || rows > 65535) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    output += output_offset;
    const size_t values_per_block =
        kBlockThreads * kArgmaxItemsPerThread;
    const size_t partial_count =
        (elements + values_per_block - 1) / values_per_block;
    argmax_partial_kernel<<<dim3(static_cast<unsigned int>(partial_count),
                                 static_cast<unsigned int>(rows)),
                            kBlockThreads, 0, cuda_stream>>>(
        input, elements, partial_values, partial_indices);
    cudaError_t status = launch_status();
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    argmax_reduce_kernel<<<static_cast<unsigned int>(rows), kBlockThreads, 0, cuda_stream>>>(
        partial_values, partial_indices, partial_count, output);
    return static_cast<int>(launch_status());
}
