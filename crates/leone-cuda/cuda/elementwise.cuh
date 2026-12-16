// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
__global__ void swiglu_kernel(const float *__restrict__ gate,
                              const float *__restrict__ up,
                              float *__restrict__ output,
                              size_t elements) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) {
        const float value = gate[index];
        const float silu = value / (1.0f + expf(-value));
        output[index] = silu * up[index];
    }
}

template <bool FullTile>
__global__ void swiglu_q8_kernel(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    float *__restrict__ output,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    size_t elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (!FullTile) {
        // The wrapper requires complete 32-value blocks, so each warp is whole.
        if (index >= elements) {
            return;
        }
    }
    const float gate_value = index < elements ? gate[index] : 0.0f;
    const float up_value = index < elements ? up[index] : 0.0f;
    const float value =
        gate_value / (1.0f + expf(-gate_value)) * up_value;
    if (index < elements) {
        output[index] = value;
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float maximum = fabsf(value);
    float source_sum = value;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        maximum = fmaxf(
            maximum,
            __shfl_down_sync(0xffffffff, maximum, offset));
        source_sum +=
            __shfl_down_sync(0xffffffff, source_sum, offset);
    }
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float scale = q8_1_block_scale(value, maximum);
    const int quant = maximum == 0.0f
                          ? 0
                          : __float2int_rn(value / scale);
    const size_t q8_block =
        blockIdx.x * (kBlockThreads / 32) + warp;
    quantized_output[q8_block].qs[lane] = static_cast<int8_t>(quant);
    int quantized_sum = quant;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        quantized_sum +=
            __shfl_down_sync(0xffffffff, quantized_sum, offset);
    }
    if (lane == 0) {
        quantized_output[q8_block].ds =
            __floats2half2_rn(scale, source_sum);
        quantized_sums[q8_block] = quantized_sum;
    }
}

__global__ void residual_add_kernel(const float *__restrict__ left,
                                    const float *__restrict__ right,
                                    float *__restrict__ output,
                                    size_t elements) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) {
        output[index] = left[index] + right[index];
    }
}

__global__ void write_u32_kernel(uint32_t *__restrict__ output,
                                 uint32_t value) {
    output[0] = value;
}

__global__ void increment_u32_kernel(uint32_t *__restrict__ output) {
    output[0] += 1;
}
