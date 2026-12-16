// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
__device__ __forceinline__ bool better_argmax(float candidate_value,
                                              uint32_t candidate_index,
                                              float best_value,
                                              uint32_t best_index) {
    if (!isfinite(candidate_value)) {
        return false;
    }
    return best_index == UINT32_MAX || candidate_value > best_value ||
           (candidate_value == best_value && candidate_index < best_index);
}

__device__ __forceinline__ void reduce_argmax(float *values,
                                              uint32_t *indices) {
    __syncthreads();
    for (int offset = kBlockThreads / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset &&
            better_argmax(values[threadIdx.x + offset],
                          indices[threadIdx.x + offset],
                          values[threadIdx.x], indices[threadIdx.x])) {
            values[threadIdx.x] = values[threadIdx.x + offset];
            indices[threadIdx.x] = indices[threadIdx.x + offset];
        }
        __syncthreads();
    }
}

__global__ void argmax_partial_kernel(const float *__restrict__ input,
                                      size_t elements,
                                      float *__restrict__ partial_values,
                                      uint32_t *__restrict__ partial_indices) {
    __shared__ float values[kBlockThreads];
    __shared__ uint32_t indices[kBlockThreads];
    input += static_cast<size_t>(blockIdx.y) * elements;
    partial_values += static_cast<size_t>(blockIdx.y) * gridDim.x;
    partial_indices += static_cast<size_t>(blockIdx.y) * gridDim.x;
    const size_t block_start =
        blockIdx.x * kBlockThreads * kArgmaxItemsPerThread;
    float best_value = -CUDART_INF_F;
    uint32_t best_index = UINT32_MAX;
    for (int item = 0; item < kArgmaxItemsPerThread; ++item) {
        const size_t index = block_start + threadIdx.x + item * kBlockThreads;
        if (index < elements && index < UINT32_MAX) {
            const float candidate = input[index];
            if (better_argmax(candidate, static_cast<uint32_t>(index),
                              best_value, best_index)) {
                best_value = candidate;
                best_index = static_cast<uint32_t>(index);
            }
        }
    }
    values[threadIdx.x] = best_value;
    indices[threadIdx.x] = best_index;
    reduce_argmax(values, indices);
    if (threadIdx.x == 0) {
        partial_values[blockIdx.x] = values[0];
        partial_indices[blockIdx.x] = indices[0];
    }
}

__global__ void argmax_reduce_kernel(const float *__restrict__ partial_values,
                                     const uint32_t *__restrict__ partial_indices,
                                     size_t partial_count,
                                     uint32_t *__restrict__ output) {
    __shared__ float values[kBlockThreads];
    __shared__ uint32_t indices[kBlockThreads];
    partial_values += static_cast<size_t>(blockIdx.x) * partial_count;
    partial_indices += static_cast<size_t>(blockIdx.x) * partial_count;
    float best_value = -CUDART_INF_F;
    uint32_t best_index = UINT32_MAX;
    for (size_t index = threadIdx.x; index < partial_count;
         index += blockDim.x) {
        if (better_argmax(partial_values[index], partial_indices[index],
                          best_value, best_index)) {
            best_value = partial_values[index];
            best_index = partial_indices[index];
        }
    }
    values[threadIdx.x] = best_value;
    indices[threadIdx.x] = best_index;
    reduce_argmax(values, indices);
    if (threadIdx.x == 0) {
        output[blockIdx.x] = indices[0];
    }
}
