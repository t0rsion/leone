// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
// fmaxf drops NaN and an infinite maximum quantizes every element to 0, so a
// block with a non-finite element takes a NaN scale. The dot products then
// return NaN instead of a finite value.
__device__ __forceinline__ float q8_1_block_scale(float value, float maximum) {
    const bool finite = __all_sync(0xffffffff, isfinite(value));
    return finite ? maximum / 127.0f : NAN;
}

__global__ void quantize_q8_1_warp(const float *__restrict__ input,
                                   Q8_1Block *__restrict__ output,
                                   int32_t *__restrict__ quantized_sums,
                                   size_t blocks) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t block = blockIdx.x * (kBlockThreads / 32) + warp;
    if (block >= blocks) {
        return;
    }

    const float value = input[block * kQ8BlockElements + lane];
    float maximum = fabsf(value);
    float sum = value;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum,
                        __shfl_down_sync(0xffffffff, maximum, offset));
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    const float scale = q8_1_block_scale(value, maximum);
    const int quant = maximum == 0.0f
                          ? 0
                          : __float2int_rn(value / scale);
    output[block].qs[lane] = static_cast<int8_t>(quant);
    int quantized_sum = quant;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        quantized_sum +=
            __shfl_down_sync(0xffffffff, quantized_sum, offset);
    }
    if (lane == 0) {
        output[block].ds = __floats2half2_rn(scale, sum);
        quantized_sums[block] = quantized_sum;
    }
}

__device__ __forceinline__ uint32_t q4_group_parameters(
    const uint8_t *__restrict__ metadata,
    int group) {
    return static_cast<uint32_t>(__ldcs(metadata + 4 + group)) |
           (static_cast<uint32_t>(__ldcs(metadata + 8 + group)) << 8) |
           (static_cast<uint32_t>(__ldcs(metadata + 12 + group)) << 16);
}

template <bool FullWarp = true>
__device__ __forceinline__ float q4_q8_block_dot(
    const uint8_t *__restrict__ row_codes,
    const uint8_t *__restrict__ row_metadata,
    const Q8_1Block *__restrict__ input,
    size_t quant_block,
    int lane,
    int local,
    int q8_offset,
    int item) {
    // An odd block count leaves only one 16-lane group in the final warp.
    const unsigned int mask = FullWarp ? 0xffffffffu : (0xffffu << (lane & 16));
    const uint2 packed = __ldcs(reinterpret_cast<const uint2 *>(
        row_codes + quant_block * kQ4CodeBytes + local * 8));
    const uint8_t *metadata =
        row_metadata + quant_block * kQ4MetadataBytes;
    uint32_t parameters = 0;
    if (item == 0) {
        parameters = q4_group_parameters(metadata, q8_offset / 2);
    }
    parameters = __shfl_sync(mask, parameters, lane - item);

    uint32_t half_scales = 0;
    if (local == 0) {
        half_scales = __ldcs(
            reinterpret_cast<const uint32_t *>(metadata));
    }
    half_scales = __shfl_sync(mask, half_scales, lane & 16);
    __half_raw d_raw;
    __half_raw dmin_raw;
    d_raw.x = static_cast<uint16_t>(half_scales);
    dmin_raw.x = static_cast<uint16_t>(half_scales >> 16);
    const float d = __half2float(d_raw);
    const float dmin = __half2float(dmin_raw);

    float scaled_dot = 0.0f;
    float minimum_dot = 0.0f;
#pragma unroll
    for (int index = 0; index < 2; ++index) {
        const size_t q8_block =
            quant_block * (kQuantBlockElements / kQ8BlockElements) +
            q8_offset + index;
        const Q8_1Block *q8 = input + q8_block;
        const int *values =
            reinterpret_cast<const int *>(q8->qs) + item;
        const int dot = __dp4a(
            static_cast<int>((packed.y >> (4 * index)) & 0x0f0f0f0f),
            values[4],
            __dp4a(static_cast<int>(
                       (packed.x >> (4 * index)) & 0x0f0f0f0f),
                   values[0], 0));
        const int input_sum = __dp4a(
            0x01010101, values[4],
            __dp4a(0x01010101, values[0], 0));
        const float input_scale = __low2float(q8->ds);
        const int scale = static_cast<int>(
            (parameters >> (6 * index)) & 63);
        const int minimum = static_cast<int>(
            (parameters >> (12 + 6 * index)) & 63);
        scaled_dot += input_scale * static_cast<float>(dot * scale);
        minimum_dot += input_scale * static_cast<float>(input_sum * minimum);
    }
    return d * scaled_dot - dmin * minimum_dot;
}

template <int FixedBlocksPerRow, int WarpsPerRow>
__device__ __forceinline__ float q4_q8_row_dot_long_k(
    const uint8_t *__restrict__ row_codes,
    const uint8_t *__restrict__ row_metadata,
    const Q8_1Block *__restrict__ input,
    size_t columns,
    float *__restrict__ warp_partials) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int thread = warp * 32 + lane;
    const int block_offset = thread / 16;
    const int local = thread % 16;
    const int q8_offset = 2 * (local / 4);
    const int item = local % 4;
    float sum = 0.0f;
    if constexpr (FixedBlocksPerRow > 0) {
#pragma unroll
        for (int quant_block = block_offset;
             quant_block < FixedBlocksPerRow;
             quant_block += WarpsPerRow * 2) {
            sum += q4_q8_block_dot(
                row_codes, row_metadata, input, quant_block, lane, local,
                q8_offset, item);
        }
    } else {
        const size_t blocks_per_row = columns / kQuantBlockElements;
        for (size_t quant_block = block_offset;
             quant_block < blocks_per_row;
             quant_block += WarpsPerRow * 2) {
            sum += q4_q8_block_dot<false>(
                row_codes, row_metadata, input, quant_block, lane, local,
                q8_offset, item);
        }
    }
    if (warp > 0) {
        warp_partials[(warp - 1) * 32 + lane] = sum;
    }
    __syncthreads();
    if (warp > 0) {
        return sum;
    }
#pragma unroll
    for (int source_warp = 0; source_warp < WarpsPerRow - 1;
         ++source_warp) {
        sum += warp_partials[source_warp * 32 + lane];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

template <int Positions, bool FullWarp = true>
__device__ __forceinline__ void q4_q8_block_dots_multi(
    const uint8_t *__restrict__ row_codes,
    const uint8_t *__restrict__ row_metadata,
    const Q8_1Block *__restrict__ input,
    size_t input_blocks,
    size_t quant_block,
    int lane,
    int local,
    int q8_offset,
    int item,
    float (&sums)[Positions]) {
    // An odd block count leaves only one 16-lane group in the final warp.
    const unsigned int mask = FullWarp ? 0xffffffffu : (0xffffu << (lane & 16));
    const uint2 packed = __ldcs(reinterpret_cast<const uint2 *>(
        row_codes + quant_block * kQ4CodeBytes + local * 8));
    const uint8_t *metadata = row_metadata + quant_block * kQ4MetadataBytes;
    uint32_t parameters = 0;
    if (item == 0) {
        parameters = q4_group_parameters(metadata, q8_offset / 2);
    }
    parameters = __shfl_sync(mask, parameters, lane - item);
    uint32_t half_scales = 0;
    if (local == 0) {
        half_scales = __ldcs(reinterpret_cast<const uint32_t *>(metadata));
    }
    half_scales = __shfl_sync(mask, half_scales, lane & 16);
    __half_raw d_raw;
    __half_raw dmin_raw;
    d_raw.x = static_cast<uint16_t>(half_scales);
    dmin_raw.x = static_cast<uint16_t>(half_scales >> 16);
    const float d = __half2float(d_raw);
    const float dmin = __half2float(dmin_raw);

#pragma unroll
    for (int position = 0; position < Positions; ++position) {
        float scaled_dot = 0.0f;
        float minimum_dot = 0.0f;
#pragma unroll
        for (int index = 0; index < 2; ++index) {
            const size_t q8_block =
                quant_block * (kQuantBlockElements / kQ8BlockElements) +
                q8_offset + index;
            const Q8_1Block *q8 = input + position * input_blocks + q8_block;
            const int *values = reinterpret_cast<const int *>(q8->qs) + item;
            const int dot = __dp4a(
                static_cast<int>((packed.y >> (4 * index)) & 0x0f0f0f0f),
                values[4],
                __dp4a(static_cast<int>(
                           (packed.x >> (4 * index)) & 0x0f0f0f0f),
                       values[0], 0));
            const int input_sum = __dp4a(
                0x01010101, values[4],
                __dp4a(0x01010101, values[0], 0));
            const float input_scale = __low2float(q8->ds);
            const int scale = static_cast<int>((parameters >> (6 * index)) & 63);
            const int minimum =
                static_cast<int>((parameters >> (12 + 6 * index)) & 63);
            scaled_dot += input_scale * static_cast<float>(dot * scale);
            minimum_dot += input_scale * static_cast<float>(input_sum * minimum);
        }
        sums[position] += d * scaled_dot - dmin * minimum_dot;
    }
}

template <int FixedBlocksPerRow, int WarpsPerRow, int Positions>
__device__ __forceinline__ void q4_q8_accumulate_multi(
    const uint8_t *__restrict__ row_codes,
    const uint8_t *__restrict__ row_metadata,
    const Q8_1Block *__restrict__ input,
    size_t input_blocks,
    size_t blocks_per_row,
    int lane,
    int local,
    int q8_offset,
    int item,
    float (&sums)[Positions]) {
    if constexpr (FixedBlocksPerRow > 0) {
#pragma unroll
        for (int quant_block = (threadIdx.x / 16);
             quant_block < FixedBlocksPerRow;
             quant_block += WarpsPerRow * 2) {
            q4_q8_block_dots_multi(
                row_codes, row_metadata, input, input_blocks, quant_block,
                lane, local, q8_offset, item, sums);
        }
    } else {
        const int block_offset = threadIdx.x / 16;
        for (size_t quant_block = block_offset;
             quant_block < blocks_per_row;
             quant_block += WarpsPerRow * 2) {
            q4_q8_block_dots_multi<Positions, false>(
                row_codes, row_metadata, input, input_blocks, quant_block,
                lane, local, q8_offset, item, sums);
        }
    }
}

template <int WarpsPerRow, int Positions>
__device__ __forceinline__ void reduce_gemv_multi(
    float (&sums)[Positions],
    float (&warp_partials)[Positions][WarpsPerRow - 1][32]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int position = 0; position < Positions; ++position) {
        if (warp > 0) {
            warp_partials[position][warp - 1][lane] = sums[position];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int position = 0; position < Positions; ++position) {
#pragma unroll
            for (int source_warp = 0; source_warp < WarpsPerRow - 1;
                 ++source_warp) {
                sums[position] +=
                    warp_partials[position][source_warp][lane];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                sums[position] +=
                    __shfl_down_sync(0xffffffff, sums[position], offset);
            }
        }
    }
}

template <int FixedBlocksPerRow, int WarpsPerRow, int Positions>
__global__ void q4_q8_gemv_multi_warp(
    const uint8_t *__restrict__ weights,
    const Q8_1Block *__restrict__ input,
    const float *__restrict__ residual,
    float *__restrict__ output,
    size_t rows,
    size_t columns) {
    __shared__ float warp_partials[Positions][WarpsPerRow - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int thread = warp * 32 + lane;
    const int local = thread % 16;
    const int q8_offset = 2 * (local / 4);
    const int item = local % 4;
    const size_t row = blockIdx.x;
    const size_t blocks_per_row = FixedBlocksPerRow > 0
                                      ? FixedBlocksPerRow
                                      : columns / kQuantBlockElements;
    const size_t input_blocks = columns / kQ8BlockElements;
    const uint8_t *metadata =
        weights + rows * blocks_per_row * kQ4CodeBytes;
    const uint8_t *row_codes =
        weights + row * blocks_per_row * kQ4CodeBytes;
    const uint8_t *row_metadata =
        metadata + row * blocks_per_row * kQ4MetadataBytes;
    float sums[Positions] = {};
    q4_q8_accumulate_multi<FixedBlocksPerRow, WarpsPerRow, Positions>(
        row_codes, row_metadata, input, input_blocks, blocks_per_row, lane,
        local, q8_offset, item, sums);
    reduce_gemv_multi<WarpsPerRow, Positions>(sums, warp_partials);
    if (warp == 0 && lane == 0) {
#pragma unroll
        for (int position = 0; position < Positions; ++position) {
            const size_t index = static_cast<size_t>(position) * rows + row;
            output[index] = residual == nullptr
                                ? sums[position]
                                : sums[position] + residual[index];
        }
    }
}

template <int FixedBlocksPerRow, int WarpsPerRow>
__device__ __forceinline__ float2 q4_q8_two_row_dots_long_k(
    const uint8_t *__restrict__ first_codes,
    const uint8_t *__restrict__ first_metadata,
    const uint8_t *__restrict__ second_codes,
    const uint8_t *__restrict__ second_metadata,
    const Q8_1Block *__restrict__ input,
    size_t columns,
    float *__restrict__ first_warp_partials,
    float *__restrict__ second_warp_partials) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int thread = warp * 32 + lane;
    const int block_offset = thread / 16;
    const int local = thread % 16;
    const int q8_offset = 2 * (local / 4);
    const int item = local % 4;
    float first_sum = 0.0f;
    float second_sum = 0.0f;
    if constexpr (FixedBlocksPerRow > 0) {
#pragma unroll
        for (int quant_block = block_offset;
             quant_block < FixedBlocksPerRow;
             quant_block += WarpsPerRow * 2) {
            first_sum += q4_q8_block_dot(
                first_codes, first_metadata, input, quant_block, lane, local,
                q8_offset, item);
            second_sum += q4_q8_block_dot(
                second_codes, second_metadata, input, quant_block, lane,
                local, q8_offset, item);
        }
    } else {
        const size_t blocks_per_row = columns / kQuantBlockElements;
        for (size_t quant_block = block_offset;
             quant_block < blocks_per_row;
             quant_block += WarpsPerRow * 2) {
            first_sum += q4_q8_block_dot<false>(
                first_codes, first_metadata, input, quant_block, lane, local,
                q8_offset, item);
            second_sum += q4_q8_block_dot<false>(
                second_codes, second_metadata, input, quant_block, lane,
                local, q8_offset, item);
        }
    }
    if (warp > 0) {
        first_warp_partials[(warp - 1) * 32 + lane] = first_sum;
        second_warp_partials[(warp - 1) * 32 + lane] = second_sum;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int source_warp = 0; source_warp < WarpsPerRow - 1;
             ++source_warp) {
            first_sum += first_warp_partials[source_warp * 32 + lane];
            second_sum += second_warp_partials[source_warp * 32 + lane];
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            first_sum += __shfl_down_sync(0xffffffff, first_sum, offset);
            second_sum += __shfl_down_sync(0xffffffff, second_sum, offset);
        }
    }
    return make_float2(first_sum, second_sum);
}

__device__ __forceinline__ int load_i32_aligned2(
    const uint8_t *__restrict__ source,
    int index) {
    const uint16_t *values = reinterpret_cast<const uint16_t *>(source);
    return static_cast<int>(__ldcs(values + 2 * index)) |
           (static_cast<int>(__ldcs(values + 2 * index + 1)) << 16);
}

__device__ __forceinline__ float q6_q8_row_dot(
    const uint8_t *__restrict__ row_weights,
    const Q8_1Block *__restrict__ input,
    size_t columns,
    float *__restrict__ warp_partials) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int input_index = lane % 8;
    const size_t blocks_per_row = columns / kQuantBlockElements;
    float sum = 0.0f;
    for (size_t quant_block = warp;
         quant_block < blocks_per_row;
         quant_block += kGemvWarpsPerBlock) {
        const uint8_t *source =
            row_weights + quant_block * kQ6BlockBytes;
        const int q8_offset = 4 * (lane / 16) + (lane % 16) / 8;
        const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
        const int high_shift = 2 * ((lane % 16) / 8);
        const int low = load_i32_aligned2(source, lane);
        const int high_index = 8 * (lane / 16) + lane % 8;
        const int high =
            load_i32_aligned2(source + 128, high_index) >> high_shift;
        float block_sum = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int low_codes =
                (low >> (4 * half)) & 0x0f0f0f0f;
            const int high_codes =
                ((high >> (4 * half)) << 4) & 0x30303030;
            const int codes =
                __vsubss4(low_codes | high_codes, 0x20202020);
            const Q8_1Block *q8 =
                input + quant_block * 8 + q8_offset + 2 * half;
            const int q8_values =
                reinterpret_cast<const int *>(q8->qs)[input_index];
            const int scale = static_cast<int8_t>(
                __ldcs(source + 192 + scale_offset + 4 * half));
            block_sum += __low2float(q8->ds) *
                         static_cast<float>(
                             __dp4a(codes, q8_values, 0) * scale);
        }
        const uint16_t block_scale = __ldcs(
            reinterpret_cast<const uint16_t *>(source + 208));
        __half_raw block_scale_raw;
        block_scale_raw.x = block_scale;
        sum += __half2float(block_scale_raw) * block_sum;
    }
    if (warp > 0) {
        warp_partials[(warp - 1) * 32 + lane] = sum;
    }
    __syncthreads();
    if (warp > 0) {
        return sum;
    }
#pragma unroll
    for (int source_warp = 0; source_warp < kGemvWarpsPerBlock - 1;
         ++source_warp) {
        sum += warp_partials[source_warp * 32 + lane];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

template <int Positions>
__device__ __forceinline__ void q6_q8_accumulate_multi(
    const uint8_t *__restrict__ row_weights,
    const Q8_1Block *__restrict__ input,
    size_t blocks_per_row,
    size_t input_blocks,
    int lane,
    int warp,
    float (&sums)[Positions]) {
    const int input_index = lane % 8;
    for (size_t quant_block = warp;
         quant_block < blocks_per_row;
         quant_block += kGemvWarpsPerBlock) {
        const uint8_t *source =
            row_weights + quant_block * kQ6BlockBytes;
        const int q8_offset = 4 * (lane / 16) + (lane % 16) / 8;
        const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
        const int high_shift = 2 * ((lane % 16) / 8);
        const int low = load_i32_aligned2(source, lane);
        const int high_index = 8 * (lane / 16) + lane % 8;
        const int high =
            load_i32_aligned2(source + 128, high_index) >> high_shift;
        const uint16_t block_scale =
            __ldcs(reinterpret_cast<const uint16_t *>(source + 208));
        __half_raw block_scale_raw;
        block_scale_raw.x = block_scale;
#pragma unroll
        for (int position = 0; position < Positions; ++position) {
            float block_sum = 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int low_codes =
                    (low >> (4 * half)) & 0x0f0f0f0f;
                const int high_codes =
                    ((high >> (4 * half)) << 4) & 0x30303030;
                const int codes =
                    __vsubss4(low_codes | high_codes, 0x20202020);
                const Q8_1Block *q8 =
                    input + position * input_blocks + quant_block * 8 +
                    q8_offset + 2 * half;
                const int q8_values =
                    reinterpret_cast<const int *>(q8->qs)[input_index];
                const int scale = static_cast<int8_t>(
                    __ldcs(source + 192 + scale_offset + 4 * half));
                block_sum += __low2float(q8->ds) *
                             static_cast<float>(
                                 __dp4a(codes, q8_values, 0) * scale);
            }
            sums[position] += __half2float(block_scale_raw) * block_sum;
        }
    }
}

template <int Positions>
__global__ void q6_q8_gemv_multi_warp(
    const uint8_t *__restrict__ weights,
    const Q8_1Block *__restrict__ input,
    const float *__restrict__ residual,
    float *__restrict__ output,
    size_t rows,
    size_t columns) {
    __shared__ float warp_partials[Positions][kGemvWarpsPerBlock - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t row = blockIdx.x;
    const size_t blocks_per_row = columns / kQuantBlockElements;
    const size_t input_blocks = columns / kQ8BlockElements;
    const uint8_t *row_weights =
        weights + row * blocks_per_row * kQ6BlockBytes;
    float sums[Positions] = {};
    q6_q8_accumulate_multi<Positions>(
        row_weights, input, blocks_per_row, input_blocks, lane, warp, sums);
    reduce_gemv_multi<kGemvWarpsPerBlock, Positions>(sums, warp_partials);
    if (warp == 0 && lane == 0) {
#pragma unroll
        for (int position = 0; position < Positions; ++position) {
            const size_t index = static_cast<size_t>(position) * rows + row;
            output[index] = residual == nullptr
                                ? sums[position]
                                : sums[position] + residual[index];
        }
    }
}

struct QuantGemvGroupSelection {
    const uint8_t *weights;
    float *output;
    size_t row;
    size_t rows;
    int q4;
};

__device__ __forceinline__ QuantGemvGroupSelection select_quant_gemv_group(
    size_t global_row,
    const uint8_t *first_weights,
    const uint8_t *second_weights,
    const uint8_t *third_weights,
    float *first_output,
    float *second_output,
    float *third_output,
    size_t first_rows,
    size_t second_rows,
    size_t third_rows,
    int first_q4,
    int second_q4,
    int third_q4) {
    if (global_row < first_rows) {
        return {first_weights, first_output, global_row, first_rows, first_q4};
    }
    if (global_row < first_rows + second_rows) {
        return {second_weights, second_output, global_row - first_rows,
                second_rows, second_q4};
    }
    return {third_weights, third_output, global_row - first_rows - second_rows,
            third_rows, third_q4};
}

template <int Positions>
__global__ void quant_gemv_group_multi_warp(
    const uint8_t *__restrict__ first_weights,
    const uint8_t *__restrict__ second_weights,
    const uint8_t *__restrict__ third_weights,
    const Q8_1Block *__restrict__ input,
    float *__restrict__ first_output,
    float *__restrict__ second_output,
    float *__restrict__ third_output,
    size_t first_rows,
    size_t second_rows,
    size_t third_rows,
    size_t columns,
    int first_q4,
    int second_q4,
    int third_q4) {
    __shared__ float warp_partials[Positions][kGemvWarpsPerBlock - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t global_row = blockIdx.x;
    const QuantGemvGroupSelection selection = select_quant_gemv_group(
        global_row, first_weights, second_weights, third_weights,
        first_output, second_output, third_output, first_rows, second_rows,
        third_rows, first_q4, second_q4, third_q4);
    const uint8_t *weights = selection.weights;
    float *output = selection.output;
    const size_t row = selection.row;
    const size_t rows = selection.rows;
    const int q4 = selection.q4;
    const size_t blocks_per_row = columns / kQuantBlockElements;
    const size_t input_blocks = columns / kQ8BlockElements;
    float sums[Positions] = {};
    if (q4 != 0) {
        const int local = threadIdx.x % 16;
        const int q8_offset = 2 * (local / 4);
        const int item = local % 4;
        const uint8_t *metadata =
            weights + rows * blocks_per_row * kQ4CodeBytes;
        const uint8_t *row_codes =
            weights + row * blocks_per_row * kQ4CodeBytes;
        const uint8_t *row_metadata =
            metadata + row * blocks_per_row * kQ4MetadataBytes;
        q4_q8_accumulate_multi<0, kGemvWarpsPerBlock, Positions>(
            row_codes, row_metadata, input, input_blocks, blocks_per_row,
            lane, local, q8_offset, item, sums);
    } else {
        const uint8_t *row_weights =
            weights + row * blocks_per_row * kQ6BlockBytes;
        q6_q8_accumulate_multi<Positions>(
            row_weights, input, blocks_per_row, input_blocks, lane, warp,
            sums);
    }
    reduce_gemv_multi<kGemvWarpsPerBlock, Positions>(sums, warp_partials);
    if (warp == 0 && lane == 0) {
#pragma unroll
        for (int position = 0; position < Positions; ++position) {
            output[static_cast<size_t>(position) * rows + row] =
                sums[position];
        }
    }
}

template <int FixedBlocksPerRow, int WarpsPerRow>
__global__ void q4_q8_gemv_warp(
    const uint8_t *__restrict__ weights,
    const Q8_1Block *__restrict__ input,
    const float *__restrict__ residual,
    float *__restrict__ output,
    size_t columns) {
    __shared__ float warp_partials[WarpsPerRow - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t row = blockIdx.x;
    const size_t blocks_per_row = FixedBlocksPerRow > 0
                                      ? FixedBlocksPerRow
                                      : columns / kQuantBlockElements;
    const uint8_t *metadata =
        weights + gridDim.x * blocks_per_row * kQ4CodeBytes;
    const float sum = q4_q8_row_dot_long_k<FixedBlocksPerRow, WarpsPerRow>(
        weights + row * blocks_per_row * kQ4CodeBytes,
        metadata + row * blocks_per_row * kQ4MetadataBytes,
        input, columns,
        &warp_partials[0][0]);
    if (warp == 0 && lane == 0) {
        output[row] = residual == nullptr ? sum : sum + residual[row];
    }
}

__global__ void q6_q8_gemv_warp(
    const uint8_t *__restrict__ weights,
    const Q8_1Block *__restrict__ input,
    const float *__restrict__ residual,
    float *__restrict__ output,
    size_t columns) {
    __shared__ float warp_partials[kGemvWarpsPerBlock - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t row = blockIdx.x;
    const size_t row_bytes =
        columns / kQuantBlockElements * kQ6BlockBytes;
    const float sum = q6_q8_row_dot(
        weights + row * row_bytes, input, columns,
        &warp_partials[0][0]);
    if (warp == 0 && lane == 0) {
        output[row] = residual == nullptr ? sum : sum + residual[row];
    }
}

__global__ void q8_0_q8_gemv_warp(
    const Q8ZeroBlock *__restrict__ weights,
    const Q8_1Block *__restrict__ input,
    const float *__restrict__ residual,
    float *__restrict__ output,
    size_t rows,
    size_t columns) {
    const size_t blocks_per_row = columns / kQ8BlockElements;
    const size_t row = blockIdx.x;
    const size_t position = blockIdx.y;
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (size_t block = lane; block < blocks_per_row; block += 32) {
        const Q8ZeroBlock &weight = weights[row * blocks_per_row + block];
        const Q8_1Block &activation = input[position * blocks_per_row + block];
        int dot = 0;
        #pragma unroll
        for (int index = 0; index < kQ8BlockElements; ++index) {
            dot += static_cast<int>(weight.qs[index]) *
                   static_cast<int>(activation.qs[index]);
        }
        const float scale = __half2float(weight.d) *
                            __half2float(__low2half(activation.ds));
        sum = __fadd_rn(sum, __fmul_rn(scale, static_cast<float>(dot)));
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    }
    if (lane == 0) {
        const size_t index = position * rows + row;
        output[index] = residual == nullptr ? sum : sum + residual[index];
    }
}

template <int FixedBlocksPerRow>
__global__ void q4_q8_gemv_pair_warp(
    const uint8_t *__restrict__ first_weights,
    const uint8_t *__restrict__ second_weights,
    const Q8_1Block *__restrict__ input,
    float *__restrict__ first_output,
    float *__restrict__ second_output,
    size_t first_rows,
    size_t second_rows,
    size_t columns) {
    __shared__ float warp_partials[kGemvWarpsPerBlock - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t global_row = blockIdx.x;
    const bool first = global_row < first_rows;
    const size_t row = first ? global_row : global_row - first_rows;
    const uint8_t *weights = first ? first_weights : second_weights;
    float *output = first ? first_output : second_output;
    const size_t rows = first ? first_rows : second_rows;
    const size_t blocks_per_row = FixedBlocksPerRow > 0
                                      ? FixedBlocksPerRow
                                      : columns / kQuantBlockElements;
    const uint8_t *metadata =
        weights + rows * blocks_per_row * kQ4CodeBytes;
    const float sum = q4_q8_row_dot_long_k<FixedBlocksPerRow,
                                              kGemvWarpsPerBlock>(
        weights + row * blocks_per_row * kQ4CodeBytes,
        metadata + row * blocks_per_row * kQ4MetadataBytes,
        input, columns,
        &warp_partials[0][0]);
    if (warp == 0 && lane == 0) {
        output[row] = sum;
    }
}

template <int FixedBlocksPerRow>
__global__ void q4_q8_gemv_swiglu_warp(
    const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,
    const Q8_1Block *__restrict__ input,
    float *__restrict__ gate_output,
    float *__restrict__ up_output,
    float *__restrict__ output,
    Q8_1Block *__restrict__ quantized_output,
    int32_t *__restrict__ quantized_sums,
    uint32_t *__restrict__ epilogue_ready,
    size_t rows,
    size_t columns) {
    __shared__ float warp_partials[2][kGemvWarpsPerBlock - 1][32];
    __shared__ int quantize_block;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t row = blockIdx.x;
    const size_t blocks_per_row = FixedBlocksPerRow > 0
                                      ? FixedBlocksPerRow
                                      : columns / kQuantBlockElements;
    const size_t code_bytes = rows * blocks_per_row * kQ4CodeBytes;
    const float2 sums = q4_q8_two_row_dots_long_k<
        FixedBlocksPerRow, kGemvWarpsPerBlock>(
        gate_weights + row * blocks_per_row * kQ4CodeBytes,
        gate_weights + code_bytes + row * blocks_per_row * kQ4MetadataBytes,
        up_weights + row * blocks_per_row * kQ4CodeBytes,
        up_weights + code_bytes + row * blocks_per_row * kQ4MetadataBytes,
        input, columns, &warp_partials[0][0][0],
        &warp_partials[1][0][0]);
    if (threadIdx.x == 0) {
        gate_output[row] = sums.x;
        up_output[row] = sums.y;
        const float value = sums.x / (1.0f + expf(-sums.x)) * sums.y;
        output[row] = value;
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(
            epilogue_ready[row / 32]);
        quantize_block =
            ready.fetch_add(1, cuda::memory_order_acq_rel) == 31;
    }
    __syncthreads();
    if (quantize_block == 0 || warp != 0) {
        return;
    }

    const size_t q8_block = row / 32;
    const float value = output[q8_block * 32 + lane];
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
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(
            epilogue_ready[q8_block]);
        ready.store(0, cuda::memory_order_release);
    }
}

template <int FixedBlocksPerRow>
__global__ void quant_qkv_gemv_warp(
    const uint8_t *__restrict__ query_weights,
    const uint8_t *__restrict__ key_weights,
    const uint8_t *__restrict__ value_weights,
    const float *__restrict__ input,
    const Q8_1Block *__restrict__ quantized_input,
    float *__restrict__ query,
    float *__restrict__ key,
    float *__restrict__ value,
    size_t query_rows,
    size_t key_rows,
    size_t value_rows,
    size_t columns,
    int query_q4,
    int key_q4,
    int value_q4) {
    __shared__ float warp_partials[kGemvWarpsPerBlock - 1][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const size_t global_row = blockIdx.x;

    const uint8_t *weights;
    float *output;
    size_t row;
    size_t rows;
    int q4;
    if (global_row < query_rows) {
        weights = query_weights;
        output = query;
        row = global_row;
        rows = query_rows;
        q4 = query_q4;
    } else if (global_row < query_rows + key_rows) {
        weights = key_weights;
        output = key;
        row = global_row - query_rows;
        rows = key_rows;
        q4 = key_q4;
    } else {
        weights = value_weights;
        output = value;
        row = global_row - query_rows - key_rows;
        rows = value_rows;
        q4 = value_q4;
    }

    const size_t blocks_per_row = FixedBlocksPerRow > 0
                                      ? FixedBlocksPerRow
                                      : columns / kQuantBlockElements;
    float sum = 0.0f;
    if (q4 != 0) {
        const uint8_t *metadata =
            weights + rows * blocks_per_row * kQ4CodeBytes;
        sum = q4_q8_row_dot_long_k<FixedBlocksPerRow,
                                       kGemvWarpsPerBlock>(
            weights + row * blocks_per_row * kQ4CodeBytes,
            metadata + row * blocks_per_row * kQ4MetadataBytes,
            quantized_input, columns, &warp_partials[0][0]);
    } else {
        const uint8_t *row_weights =
            weights + row * blocks_per_row * kQ6BlockBytes;
        sum = q6_q8_row_dot(
            row_weights, quantized_input, columns,
            &warp_partials[0][0]);
    }
    if (warp == 0 && lane == 0) {
        output[row] = sum;
    }
}
