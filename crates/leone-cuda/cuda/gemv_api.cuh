// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_launch_quantize_q8_1(const float *input,
                                       uint8_t *output,
                                       int32_t *quantized_sums,
                                       size_t elements,
                                       void *stream) {
    const size_t quant_blocks = elements / kQ8BlockElements;
    const size_t thread_blocks =
        (quant_blocks + kBlockThreads / 32 - 1) / (kBlockThreads / 32);
    quantize_q8_1_warp<<<static_cast<unsigned int>(thread_blocks),
                         kBlockThreads, 0,
                         reinterpret_cast<cudaStream_t>(stream)>>>(
        input, reinterpret_cast<Q8_1Block *>(output), quantized_sums,
        quant_blocks);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q4_k_gemv(const uint8_t *weights,
                                    const uint8_t *input,
                                    const int32_t *quantized_sums,
                                    float *output,
                                    size_t rows,
                                    size_t columns,
                                    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (columns == 4096) {
        q4_q8_gemv_warp<16, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), nullptr,
            output, columns);
    } else if (columns == 12288) {
        q4_q8_gemv_warp<48, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), nullptr,
            output, columns);
    } else {
        q4_q8_gemv_warp<0, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), nullptr,
            output, columns);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q4_k_gemv_residual(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (columns == 4096) {
        q4_q8_gemv_warp<16, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), residual,
            output, columns);
    } else if (columns == 12288) {
        q4_q8_gemv_warp<48, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), residual,
            output, columns);
    } else {
        q4_q8_gemv_warp<0, kGemvWarpsPerBlock><<<
            static_cast<unsigned int>(rows),
            kGemvWarpsPerBlock * 32, 0, cuda_stream>>>(
            weights, reinterpret_cast<const Q8_1Block *>(input), residual,
            output, columns);
    }
    return static_cast<int>(launch_status());
}

template <int FixedBlocksPerRow, int Positions>
void launch_q4_k_gemv_multi_width(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    cudaStream_t stream) {
    q4_q8_gemv_multi_warp<FixedBlocksPerRow, kGemvWarpsPerBlock, Positions><<<
        static_cast<unsigned int>(rows), kGemvWarpsPerBlock * 32, 0,
        stream>>>(weights, reinterpret_cast<const Q8_1Block *>(input),
                  residual, output, rows, columns);
}

template <int FixedBlocksPerRow>
int launch_q4_k_gemv_multi(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    size_t positions,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (positions) {
    case 1: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 1>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 2: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 2>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 3: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 3>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 4: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 4>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 5: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 5>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 6: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 6>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 7: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 7>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 8: launch_q4_k_gemv_multi_width<FixedBlocksPerRow, 8>(weights, input, residual, output, rows, columns, cuda_stream); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q4_k_gemv_multi(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    size_t positions,
    void *stream) {
    if (columns == 4096) {
        return launch_q4_k_gemv_multi<16>(
            weights, input, residual, output, rows, columns, positions, stream);
    }
    if (columns == 12288) {
        return launch_q4_k_gemv_multi<48>(
            weights, input, residual, output, rows, columns, positions, stream);
    }
    return launch_q4_k_gemv_multi<0>(
        weights, input, residual, output, rows, columns, positions, stream);
}

extern "C" int ie_launch_q4_k_gemv_pair(
    const uint8_t *first_weights,
    const uint8_t *second_weights,
    const uint8_t *input,
    const int32_t *quantized_sums,
    float *first_output,
    float *second_output,
    size_t first_rows,
    size_t second_rows,
    size_t columns,
    void *stream) {
    const size_t total_rows = first_rows + second_rows;
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (columns == 4096) {
        q4_q8_gemv_pair_warp<16><<<static_cast<unsigned int>(total_rows),
                                    kGemvWarpsPerBlock * 32, 0,
                                    cuda_stream>>>(
            first_weights, second_weights,
            reinterpret_cast<const Q8_1Block *>(input),
            first_output, second_output, first_rows, second_rows, columns);
    } else {
        q4_q8_gemv_pair_warp<0><<<static_cast<unsigned int>(total_rows),
                                   kGemvWarpsPerBlock * 32, 0,
                                   cuda_stream>>>(
            first_weights, second_weights,
            reinterpret_cast<const Q8_1Block *>(input),
            first_output, second_output, first_rows, second_rows, columns);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q4_k_gemv_swiglu(
    const uint8_t *gate_weights,
    const uint8_t *up_weights,
    const uint8_t *input,
    float *gate_output,
    float *up_output,
    float *output,
    uint8_t *quantized_output,
    int32_t *quantized_sums,
    uint32_t *epilogue_ready,
    size_t rows,
    size_t columns,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (columns == 4096) {
        q4_q8_gemv_swiglu_warp<16><<<static_cast<unsigned int>(rows),
                                      kGemvWarpsPerBlock * 32, 0,
                                      cuda_stream>>>(
            gate_weights, up_weights,
            reinterpret_cast<const Q8_1Block *>(input), gate_output,
            up_output, output,
            reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
            epilogue_ready, rows, columns);
    } else {
        q4_q8_gemv_swiglu_warp<0><<<static_cast<unsigned int>(rows),
                                     kGemvWarpsPerBlock * 32, 0,
                                     cuda_stream>>>(
            gate_weights, up_weights,
            reinterpret_cast<const Q8_1Block *>(input), gate_output,
            up_output, output,
            reinterpret_cast<Q8_1Block *>(quantized_output), quantized_sums,
            epilogue_ready, rows, columns);
    }
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q8_0_gemv_multi(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    size_t positions,
    void *stream) {
    const dim3 grid(static_cast<unsigned int>(rows),
                    static_cast<unsigned int>(positions));
    q8_0_q8_gemv_warp<<<grid, 32, 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Q8ZeroBlock *>(weights),
        reinterpret_cast<const Q8_1Block *>(input), residual, output,
        rows, columns);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q6_k_gemv(const uint8_t *weights,
                                    const uint8_t *input,
                                    float *output,
                                    size_t rows,
                                    size_t columns,
                                    void *stream) {
    q6_q8_gemv_warp<<<static_cast<unsigned int>(rows),
                       kGemvWarpsPerBlock * 32, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
        weights, reinterpret_cast<const Q8_1Block *>(input), nullptr, output,
        columns);
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_q6_k_gemv_residual(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    void *stream) {
    q6_q8_gemv_warp<<<static_cast<unsigned int>(rows),
                       kGemvWarpsPerBlock * 32, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
        weights, reinterpret_cast<const Q8_1Block *>(input), residual,
        output, columns);
    return static_cast<int>(launch_status());
}

template <int Positions>
void launch_q6_k_gemv_multi_width(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    cudaStream_t stream) {
    q6_q8_gemv_multi_warp<Positions><<<
        static_cast<unsigned int>(rows), kGemvWarpsPerBlock * 32, 0,
        stream>>>(weights, reinterpret_cast<const Q8_1Block *>(input),
                  residual, output, rows, columns);
}

extern "C" int ie_launch_q6_k_gemv_multi(
    const uint8_t *weights,
    const uint8_t *input,
    const float *residual,
    float *output,
    size_t rows,
    size_t columns,
    size_t positions,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (positions) {
    case 1: launch_q6_k_gemv_multi_width<1>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 2: launch_q6_k_gemv_multi_width<2>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 3: launch_q6_k_gemv_multi_width<3>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 4: launch_q6_k_gemv_multi_width<4>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 5: launch_q6_k_gemv_multi_width<5>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 6: launch_q6_k_gemv_multi_width<6>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 7: launch_q6_k_gemv_multi_width<7>(weights, input, residual, output, rows, columns, cuda_stream); break;
    case 8: launch_q6_k_gemv_multi_width<8>(weights, input, residual, output, rows, columns, cuda_stream); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(launch_status());
}

template <int Positions>
void launch_quant_gemv_group_multi_width(
    const uint8_t *first_weights,
    const uint8_t *second_weights,
    const uint8_t *third_weights,
    const uint8_t *input,
    float *first_output,
    float *second_output,
    float *third_output,
    size_t first_rows,
    size_t second_rows,
    size_t third_rows,
    size_t columns,
    int first_q4,
    int second_q4,
    int third_q4,
    cudaStream_t stream) {
    quant_gemv_group_multi_warp<Positions><<<
        static_cast<unsigned int>(first_rows + second_rows + third_rows),
        kGemvWarpsPerBlock * 32, 0, stream>>>(
        first_weights, second_weights, third_weights,
        reinterpret_cast<const Q8_1Block *>(input), first_output,
        second_output, third_output, first_rows, second_rows, third_rows,
        columns, first_q4, second_q4, third_q4);
}

int launch_quant_gemv_group_multi(
    const uint8_t *first_weights,
    const uint8_t *second_weights,
    const uint8_t *third_weights,
    const uint8_t *input,
    float *first_output,
    float *second_output,
    float *third_output,
    size_t first_rows,
    size_t second_rows,
    size_t third_rows,
    size_t columns,
    int first_q4,
    int second_q4,
    int third_q4,
    size_t positions,
    void *stream) {
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
#define LAUNCH_GROUP(POSITIONS) \
    launch_quant_gemv_group_multi_width<POSITIONS>( \
        first_weights, second_weights, third_weights, input, first_output, \
        second_output, third_output, first_rows, second_rows, third_rows, \
        columns, first_q4, second_q4, third_q4, cuda_stream)
    switch (positions) {
    case 1: LAUNCH_GROUP(1); break;
    case 2: LAUNCH_GROUP(2); break;
    case 3: LAUNCH_GROUP(3); break;
    case 4: LAUNCH_GROUP(4); break;
    case 5: LAUNCH_GROUP(5); break;
    case 6: LAUNCH_GROUP(6); break;
    case 7: LAUNCH_GROUP(7); break;
    case 8: LAUNCH_GROUP(8); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
#undef LAUNCH_GROUP
    return static_cast<int>(launch_status());
}

extern "C" int ie_launch_quant_gemv_group_multi(
    const uint8_t *first_weights,
    const uint8_t *second_weights,
    const uint8_t *third_weights,
    const uint8_t *input,
    float *first_output,
    float *second_output,
    float *third_output,
    size_t first_rows,
    size_t second_rows,
    size_t third_rows,
    size_t columns,
    int first_q4,
    int second_q4,
    int third_q4,
    size_t positions,
    void *stream) {
    return launch_quant_gemv_group_multi(
        first_weights, second_weights, third_weights, input, first_output,
        second_output, third_output, first_rows, second_rows, third_rows,
        columns, first_q4, second_q4, third_q4, positions, stream);
}

extern "C" int ie_launch_qkv_gemv(
    const uint8_t *query_weights,
    const uint8_t *key_weights,
    const uint8_t *value_weights,
    const float *input,
    const uint8_t *quantized_input,
    const int32_t *quantized_sums,
    float *query,
    float *key,
    float *value,
    size_t query_rows,
    size_t key_rows,
    size_t value_rows,
    size_t columns,
    int query_q4,
    int key_q4,
    int value_q4,
    void *stream) {
    const size_t total_rows = query_rows + key_rows + value_rows;
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (columns == 4096) {
        quant_qkv_gemv_warp<16><<<static_cast<unsigned int>(total_rows),
                                   kGemvWarpsPerBlock * 32, 0,
                                   cuda_stream>>>(
            query_weights, key_weights, value_weights, input,
            reinterpret_cast<const Q8_1Block *>(quantized_input),
            query, key, value, query_rows, key_rows, value_rows, columns,
            query_q4, key_q4, value_q4);
    } else {
        quant_qkv_gemv_warp<0><<<static_cast<unsigned int>(total_rows),
                                  kGemvWarpsPerBlock * 32, 0,
                                  cuda_stream>>>(
            query_weights, key_weights, value_weights, input,
            reinterpret_cast<const Q8_1Block *>(quantized_input),
            query, key, value, query_rows, key_rows, value_rows, columns,
            query_q4, key_q4, value_q4);
    }
    return static_cast<int>(launch_status());
}
