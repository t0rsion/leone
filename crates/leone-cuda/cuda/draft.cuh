struct DraftKvRows {
    const float *keys;
    const float *values;
    size_t start;
    size_t rows;
    size_t offset;
};

struct DraftAttention {
    const float *query;
    DraftKvRows spans[3];
    float *output;
    size_t heads;
    size_t kv_heads;
    size_t head_dim;
    size_t start;
    size_t rows;
    size_t window;
    int causal;
};

namespace leone_draft {

constexpr int kThreads = 256;
constexpr uint32_t kInputError = 128;
constexpr uint32_t kOutputError = 256;
constexpr uint32_t kPhaseError = 512;
constexpr uint32_t kFrequencyError = 1024;
constexpr uint32_t kScoreError = 2048;

unsigned int grid(size_t elements) {
    return static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
}

__device__ float bf16(const uint16_t *values, size_t index) {
    return __uint_as_float(static_cast<uint32_t>(values[index]) << 16);
}

__global__ void validate_projection(const uint16_t *weights, const float *input,
                                    size_t weight_elements, size_t input_elements,
                                    uint32_t *status) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool invalid = index < weight_elements && !isfinite(bf16(weights, index));
    invalid |= index < input_elements && !isfinite(input[index]);
    if (invalid) {
        atomicOr(status, kInputError);
    }
}

__global__ void dense_project(const uint16_t *weights, const float *input, float *output,
                             size_t rows, size_t columns, size_t batch, uint32_t *status) {
    __shared__ uint32_t entry_status;
    if (threadIdx.x == 0) {
        entry_status = *status;
    }
    __syncthreads();
    const size_t row = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (entry_status != 0 || row >= batch * rows) {
        return;
    }
    const size_t lane = threadIdx.x % 32;
    const size_t weight_base = (row % rows) * columns;
    const size_t input_base = (row / rows) * columns;
    float sum = 0.0f;
    for (size_t column = lane; column < columns; column += 32) {
        sum = __fadd_rn(sum, __fmul_rn(bf16(weights, weight_base + column), input[input_base + column]));
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        if (!isfinite(sum)) {
            atomicOr(status, kOutputError);
        }
        output[row] = sum;
    }
}

__global__ void copy_rows(const uint32_t *source, uint32_t *destination, size_t rows,
                         size_t width, size_t source_offset, size_t source_stride,
                         size_t destination_offset, size_t destination_stride) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < rows * width) {
        const size_t row = index / width;
        const size_t column = index % width;
        destination[destination_offset + row * destination_stride + column] =
            source[source_offset + row * source_stride + column];
    }
}

__global__ void validate_rotary(const float *values, const float *frequencies,
                               size_t elements, size_t pairs, size_t last_position,
                               uint32_t *status) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t invalid = index < elements && !isfinite(values[index]) ? kInputError : 0;
    if (index < pairs) {
        const float frequency = frequencies[index];
        if (!(frequency > 0.0f) || !isfinite(frequency)) {
            invalid |= kFrequencyError;
        } else if (!isfinite(static_cast<float>(last_position) * frequency)) {
            invalid |= kPhaseError;
        }
    }
    if (invalid != 0) {
        atomicOr(status, invalid);
    }
}

__global__ void rotary(float *values, const float *frequencies, size_t pairs,
                       size_t heads, size_t half, size_t start, uint32_t *status) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= pairs || *status != 0) {
        return;
    }
    const size_t pair = index % half;
    const size_t base = (index / half) * half * 2;
    const size_t position = start + index / (heads * half);
    float sine;
    float cosine;
    sincosf(__fmul_rn(static_cast<float>(position), frequencies[pair]), &sine, &cosine);
    const float left = values[base + pair];
    const float right = values[base + pair + half];
    const float first = __fsub_rn(__fmul_rn(left, cosine), __fmul_rn(right, sine));
    const float second = __fadd_rn(__fmul_rn(right, cosine), __fmul_rn(left, sine));
    if (!isfinite(first) || !isfinite(second)) {
        atomicOr(status, kOutputError);
    }
    values[base + pair] = first;
    values[base + pair + half] = second;
}

__global__ void validate_attention(DraftAttention args, uint32_t *status) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool invalid = index < args.rows * args.heads * args.head_dim && !isfinite(args.query[index]);
    const size_t width = args.kv_heads * args.head_dim;
    for (int span = 0; span < 3; ++span) {
        const DraftKvRows &rows = args.spans[span];
        if (index < rows.rows * width) {
            const size_t offset = rows.offset * width + index;
            invalid |= !isfinite(rows.keys[offset]) || !isfinite(rows.values[offset]);
        }
    }
    if (invalid) {
        atomicOr(status, kInputError);
    }
}

__device__ bool visible(const DraftAttention &args, size_t query, size_t key) {
    const size_t distance = query > key ? query - key : key - query;
    return (!args.causal || key <= query) && (args.window == 0 || distance < args.window);
}

__device__ float dot(const float *query, const float *key, size_t width, float *reduction) {
    float sum = 0.0f;
    for (size_t index = threadIdx.x; index < width; index += blockDim.x) {
        sum = __fadd_rn(sum, __fmul_rn(query[index], key[index]));
    }
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    sum = reduction[0];
    __syncthreads();
    return sum;
}

struct Accumulator {
    float maximum;
    float mass;
    float mean;
};

__device__ bool add_row(const DraftAttention &args, const float *query, const float *key,
                        const float *value, size_t dimension, float *reduction,
                        Accumulator *sum, uint32_t *status) {
    const float score = dot(query, key, args.head_dim, reduction) / sqrtf(static_cast<float>(args.head_dim));
    if (!isfinite(score)) {
        if (threadIdx.x == 0) {
            atomicOr(status, kScoreError);
        }
        return false;
    }
    const float maximum = fmaxf(sum->maximum, score);
    const float old_scale = sum->mass == 0.0f ? 0.0f : expf(sum->maximum - maximum);
    const float probability = expf(score - maximum);
    const float old_mass = sum->mass * old_scale;
    const float mass = old_mass + probability;
    sum->mass = mass;
    sum->maximum = maximum;
    if (dimension < args.head_dim) {
        // Normalize before multiplying values so equal finite maxima remain finite.
        sum->mean = sum->mean * (old_mass / mass) + value[dimension] * (probability / mass);
    }
    return true;
}

__device__ bool attend_span(const DraftAttention &args, const DraftKvRows &span,
                            size_t row, size_t head, size_t dimension, float *reduction,
                            Accumulator *sum, uint32_t *status) {
    const size_t kv_head = head / (args.heads / args.kv_heads);
    const float *query = args.query + (row * args.heads + head) * args.head_dim;
    for (size_t key = 0; key < span.rows; ++key) {
        if (!visible(args, args.start + row, span.start + key)) {
            continue;
        }
        const size_t offset = ((span.offset + key) * args.kv_heads + kv_head) * args.head_dim;
        if (!add_row(args, query, span.keys + offset, span.values + offset,
                     dimension, reduction, sum, status)) {
            return false;
        }
    }
    return true;
}

__global__ void block_attention(DraftAttention args, uint32_t *status) {
    __shared__ float reduction[kThreads];
    __shared__ uint32_t entry_status;
    if (threadIdx.x == 0) {
        entry_status = *status;
    }
    __syncthreads();
    if (entry_status != 0) {
        return;
    }
    const size_t tiles = (args.head_dim + kThreads - 1) / kThreads;
    const size_t dimension = (blockIdx.x % tiles) * kThreads + threadIdx.x;
    const size_t head_row = blockIdx.x / tiles;
    Accumulator sum{-CUDART_INF_F, 0.0f, 0.0f};
    for (int span = 0; span < 3; ++span) {
        if (!attend_span(args, args.spans[span], head_row / args.heads, head_row % args.heads,
                         dimension, reduction, &sum, status)) {
            return;
        }
    }
    if (dimension < args.head_dim) {
        const float output = sum.mean;
        if (!isfinite(output)) {
            atomicOr(status, kOutputError);
        }
        args.output[head_row * args.head_dim + dimension] = output;
    }
}

} // namespace leone_draft

extern "C" int ie_launch_draft_dense_project(const uint8_t *weights, const float *input,
                                            float *output, size_t rows, size_t columns,
                                            size_t batch, uint32_t *status, void *stream) {
    using namespace leone_draft;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto *words = reinterpret_cast<const uint16_t *>(weights);
    validate_projection<<<grid(std::max(rows * columns, batch * columns)), kThreads, 0, cuda_stream>>>(
        words, input, rows * columns, batch * columns, status);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return static_cast<int>(error);
    }
    dense_project<<<static_cast<unsigned int>((rows * batch + 7) / 8), kThreads, 0, cuda_stream>>>(
        words, input, output, rows, columns, batch, status);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_draft_copy_rows(const float *source, float *destination, size_t rows,
                                        size_t width, size_t source_offset, size_t source_stride,
                                        size_t destination_offset, size_t destination_stride,
                                        void *stream) {
    using namespace leone_draft;
    copy_rows<<<grid(rows * width), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t *>(source), reinterpret_cast<uint32_t *>(destination),
        rows, width, source_offset, source_stride, destination_offset, destination_stride);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_draft_rope(float *values, const float *frequencies, size_t rows,
                                   size_t heads, size_t head_dim, size_t start,
                                   uint32_t *status, void *stream) {
    using namespace leone_draft;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t elements = rows * heads * head_dim;
    validate_rotary<<<grid(elements), kThreads, 0, cuda_stream>>>(
        values, frequencies, elements, head_dim / 2, start + rows - 1, status);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return static_cast<int>(error);
    }
    rotary<<<grid(elements / 2), kThreads, 0, cuda_stream>>>(
        values, frequencies, elements / 2, heads, head_dim / 2, start, status);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_draft_attention(DraftAttention args, size_t validation_elements,
                                        uint32_t *status, void *stream) {
    using namespace leone_draft;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    validate_attention<<<grid(validation_elements), kThreads, 0, cuda_stream>>>(args, status);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return static_cast<int>(error);
    }
    const size_t blocks = args.rows * args.heads * ((args.head_dim + kThreads - 1) / kThreads);
    block_attention<<<static_cast<unsigned int>(blocks), kThreads, 0, cuda_stream>>>(args, status);
    return static_cast<int>(cudaGetLastError());
}
