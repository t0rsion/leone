// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
template <bool Q4>
__global__ void embedding_kernel(const uint8_t *__restrict__ table,
                                 const uint32_t *__restrict__ device_row,
                                 float *__restrict__ output,
                                 size_t rows,
                                 size_t columns,
                                 size_t host_row) {
    const size_t row = device_row == nullptr ? host_row : device_row[0];
    if (row >= rows) {
        return;
    }
    const size_t blocks_per_row = columns / kQuantBlockElements;
    for (size_t quant_block = 0; quant_block < blocks_per_row; ++quant_block) {
        if constexpr (Q4) {
            const size_t linear_block = row * blocks_per_row + quant_block;
            const uint8_t *codes = table + linear_block * kQ4CodeBytes;
            const uint8_t *metadata =
                table + rows * blocks_per_row * kQ4CodeBytes +
                linear_block * kQ4MetadataBytes;
            output[quant_block * kQuantBlockElements + threadIdx.x] =
                dequant_q4_repacked_value(codes, metadata, threadIdx.x);
        } else {
            __shared__ __align__(16) uint8_t block[kQ6BlockBytes];
            const uint8_t *row_data =
                table + row * blocks_per_row * kQ6BlockBytes;
            const uint8_t *source =
                row_data + quant_block * kQ6BlockBytes;
            load_q6_block(source, block);
            __syncthreads();
            output[quant_block * kQuantBlockElements + threadIdx.x] =
                dequant_q6_value(block, threadIdx.x);
            __syncthreads();
        }
    }
}

template <bool Q4>
__global__ void embedding_batch_kernel(
    const uint8_t *__restrict__ table,
    const uint32_t *__restrict__ rows,
    float *__restrict__ output,
    size_t table_rows,
    size_t columns,
    size_t tokens) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t elements = tokens * columns;
    if (index >= elements) {
        return;
    }
    const size_t token = index / columns;
    const size_t column = index % columns;
    const size_t row = static_cast<size_t>(rows[token]);
    if (row >= table_rows) {
        output[index] = 0.0f;
        return;
    }
    const size_t blocks_per_row = columns / kQuantBlockElements;
    const size_t block_in_row = column / kQuantBlockElements;
    const int within = static_cast<int>(column % kQuantBlockElements);
    const size_t block_index = row * blocks_per_row + block_in_row;
    if constexpr (Q4) {
        const uint8_t *codes = table + block_index * kQ4CodeBytes;
        const uint8_t *metadata = table +
            table_rows * blocks_per_row * kQ4CodeBytes +
            block_index * kQ4MetadataBytes;
        output[index] = dequant_q4_repacked_value(codes, metadata, within);
    } else {
        output[index] = dequant_q6_value(
            table + block_index * kQ6BlockBytes, within);
    }
}

__global__ void embedding_q8_0_kernel(
    const Q8ZeroBlock *__restrict__ table,
    const uint32_t *__restrict__ rows,
    float *__restrict__ output,
    size_t table_rows,
    size_t columns,
    size_t tokens,
    size_t host_row) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= tokens * columns) {
        return;
    }
    const size_t row = rows == nullptr ? host_row : rows[index / columns];
    output[index] = row < table_rows
                        ? q8_0_value(table, row * columns + index % columns)
                        : 0.0f;
}

__global__ void copy_f32_row_kernel(const float *__restrict__ input,
                                    float *__restrict__ output,
                                    size_t row,
                                    size_t columns) {
    const size_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < columns) {
        output[column] = input[row * columns + column];
    }
}
