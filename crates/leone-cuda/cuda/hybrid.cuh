namespace leone_hybrid {

constexpr int kThreads = 256;

struct ValidationInputs {
    const float *values[3];
    size_t counts[3];
    size_t elements;
};

__global__ void validate_inputs_kernel(ValidationInputs inputs, uint32_t *status) {
    bool invalid = false;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < inputs.elements; index += static_cast<size_t>(gridDim.x) * blockDim.x) {
        for (int input = 0; input < 3; ++input) {
            if (index < inputs.counts[input] && !isfinite(inputs.values[input][index])) {
                invalid = true;
            }
        }
    }
    const bool block_invalid = __syncthreads_or(invalid) != 0;
    if (threadIdx.x == 0 && block_invalid) {
        atomicOr(status, 4u);
    }
}

cudaError_t validate_inputs(ValidationInputs inputs, uint32_t *status, void *stream) {
    const size_t blocks = (inputs.elements + kThreads - 1) / kThreads;
    validate_inputs_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(inputs, status);
    return cudaGetLastError();
}

__device__ size_t stored_head(size_t grouped, size_t key_heads, size_t value_heads, bool tiled) {
    const size_t ratio = value_heads / key_heads;
    return tiled ? (grouped % ratio) * key_heads + grouped / ratio : grouped;
}

__device__ void checked_output(float value, float *output, uint32_t *status) {
    if (isfinite(value)) {
        *output = value;
    } else {
        atomicOr(status, 64u);
    }
}

__global__ void split_query_gate_kernel(const float *input, float *query, float *gate,
                                      size_t elements, size_t head_dim) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements) {
        const size_t source = (index / head_dim) * head_dim * 2 + index % head_dim;
        query[index] = input[source];
        gate[index] = input[source + head_dim];
    }
}

__global__ void sigmoid_gate_kernel(const float *input, const float *gate, float *output,
                                   size_t elements, uint32_t *status) {
    if (status[0] != 0) {
        return;
    }
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    checked_output(input[index] / (1.0f + expf(-gate[index])), output + index, status);
}

__device__ float row_inverse_rms(const float *input, size_t columns, float epsilon) {
    float sum = 0.0f;
    for (size_t column = 0; column < columns; ++column) {
        sum = __fadd_rn(sum, __fmul_rn(input[column], input[column]));
    }
    return 1.0f / sqrtf(sum / static_cast<float>(columns) + epsilon);
}

__global__ void gated_rms_norm_kernel(const float *input, const float *gate, const float *weights,
                                     float *output, size_t columns, float epsilon, uint32_t *status) {
    __shared__ uint32_t previous_status;
    if (threadIdx.x == 0) {
        previous_status = status[0];
    }
    __syncthreads();
    if (previous_status != 0) {
        return;
    }
    const size_t base = static_cast<size_t>(blockIdx.x) * columns;
    __shared__ float scale;
    if (threadIdx.x == 0) {
        scale = row_inverse_rms(input + base, columns, epsilon);
    }
    __syncthreads();
    for (size_t column = threadIdx.x; column < columns; column += blockDim.x) {
        const float z = gate[base + column];
        const float normalized = (input[base + column] * scale) * weights[column];
        checked_output(normalized * (z / (1.0f + expf(-z))), output + base + column, status);
    }
}

struct RopeParameters {
    size_t heads;
    const uint32_t *row_positions;
    size_t head_dim;
    size_t rotary_dim;
    size_t height_section;
    size_t width_section;
    size_t axes[3];
    const uint32_t *device_position;
    float theta;
    float epsilon;
};

__device__ size_t rotary_axis(size_t pair, const RopeParameters &parameters) {
    if (pair % 3 == 1 && pair / 3 < parameters.height_section) {
        return 1;
    }
    if (pair % 3 == 2 && pair / 3 < parameters.width_section) {
        return 2;
    }
    return 0;
}

__device__ void rotary_pair(const float *input, const float *weights, float *output,
                           size_t pair, float scale, const RopeParameters &parameters,
                           uint32_t *status) {
    const size_t half = parameters.rotary_dim / 2;
    const size_t position = parameters.device_position == nullptr
        ? parameters.axes[rotary_axis(pair, parameters)] : parameters.device_position[0];
    const float frequency = 1.0f / powf(parameters.theta, 2.0f * pair / parameters.rotary_dim);
    const float phase = static_cast<float>(position) * frequency;
    if (!isfinite(phase)) {
        atomicOr(status, 32u);
        return;
    }
    float sine, cosine;
    sincosf(phase, &sine, &cosine);
    const float left = (input[pair] * scale) * weights[pair];
    const float right = (input[pair + half] * scale) * weights[pair + half];
    checked_output(__fsub_rn(left * cosine, right * sine), output + pair, status);
    checked_output(__fadd_rn(right * cosine, left * sine), output + pair + half, status);
}

__global__ void head_norm_rope_kernel(const float *input, const float *weights, float *output,
                                     RopeParameters parameters, uint32_t *status) {
    __shared__ uint32_t previous_status;
    if (threadIdx.x == 0) {
        previous_status = status[0];
    }
    __syncthreads();
    if (previous_status != 0) {
        return;
    }
    const size_t row = blockIdx.x / parameters.heads;
    const size_t head = blockIdx.x % parameters.heads;
    const size_t base = (row * parameters.heads + head) * parameters.head_dim;
    if (parameters.row_positions != nullptr) {
        parameters.device_position = parameters.row_positions + row;
    }
    __shared__ float scale;
    if (threadIdx.x == 0) {
        scale = row_inverse_rms(input + base, parameters.head_dim, parameters.epsilon);
    }
    __syncthreads();
    for (size_t pair = threadIdx.x; pair < parameters.rotary_dim / 2; pair += blockDim.x) {
        rotary_pair(input + base, weights, output + base, pair, scale, parameters, status);
    }
    for (size_t column = parameters.rotary_dim + threadIdx.x; column < parameters.head_dim; column += blockDim.x) {
        checked_output((input[base + column] * scale) * weights[column], output + base + column, status);
    }
}

}

extern "C" int ie_launch_split_query_gate(const float *input, float *query, float *gate,
                                          size_t elements, size_t head_dim, void *stream) {
    leone_hybrid::split_query_gate_kernel<<<static_cast<unsigned int>((elements + 255) / 256),
        256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(input, query, gate, elements, head_dim);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_sigmoid_gate(const float *input, const float *gate, float *output,
                                      size_t elements, uint32_t *status, void *stream) {
    const cudaError_t validation = leone_hybrid::validate_inputs(
        {{input, gate, nullptr}, {elements, elements, 0}, elements}, status, stream);
    if (validation != cudaSuccess) {
        return static_cast<int>(validation);
    }
    leone_hybrid::sigmoid_gate_kernel<<<static_cast<unsigned int>((elements + 255) / 256),
        256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(input, gate, output, elements, status);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_gated_rms_norm(const float *input, const float *gate, const float *weights,
                                       float *output, size_t rows, size_t columns, float epsilon,
                                       uint32_t *status, void *stream) {
    const size_t elements = rows * columns;
    const cudaError_t validation = leone_hybrid::validate_inputs(
        {{input, gate, weights}, {elements, elements, columns}, elements}, status, stream);
    if (validation != cudaSuccess) {
        return static_cast<int>(validation);
    }
    leone_hybrid::gated_rms_norm_kernel<<<static_cast<unsigned int>(rows), 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(input, gate, weights, output, columns, epsilon, status);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_launch_head_norm_rope(const float *input, const float *weights, float *output,
                                       size_t rows, size_t heads, size_t head_dim, size_t rotary_dim,
                                       size_t height_section, size_t width_section,
                                       const size_t *axes, const uint32_t *device_position,
                                       const uint32_t *row_positions,
                                       float theta, float epsilon, uint32_t *status, void *stream) {
    const size_t elements = rows * heads * head_dim;
    const cudaError_t validation = leone_hybrid::validate_inputs(
        {{input, weights, nullptr}, {elements, head_dim, 0}, elements}, status, stream);
    if (validation != cudaSuccess) {
        return static_cast<int>(validation);
    }
    const leone_hybrid::RopeParameters parameters{heads, row_positions, head_dim, rotary_dim, height_section, width_section,
        {axes[0], axes[1], axes[2]}, device_position, theta, epsilon};
    leone_hybrid::head_norm_rope_kernel<<<static_cast<unsigned int>(rows * heads), 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(input, weights, output, parameters, status);
    return static_cast<int>(cudaGetLastError());
}

namespace leone_logit_digest {

__device__ __forceinline__ uint32_t rotate(uint32_t value, unsigned int bits) {
    return __funnelshift_r(value, value, bits);
}

__device__ __forceinline__ uint32_t byte_swap(uint32_t value) {
    return __byte_perm(value, 0, 0x0123);
}

template <int Round>
__device__ __forceinline__ uint32_t schedule(uint32_t (&words)[16]) {
    constexpr int slot = Round % 16;
    if constexpr (Round >= 16) {
        const uint32_t x = words[(Round + 1) % 16];
        const uint32_t y = words[(Round + 14) % 16];
        const uint32_t s0 = rotate(x, 7) ^ rotate(x, 18) ^ (x >> 3);
        const uint32_t s1 = rotate(y, 17) ^ rotate(y, 19) ^ (y >> 10);
        words[slot] += s0 + words[(Round + 9) % 16] + s1;
    }
    return words[slot];
}

template <int Round, uint32_t Constant>
__device__ __forceinline__ void sha_round(uint32_t (&words)[16],
    uint32_t a, uint32_t b, uint32_t c, uint32_t &d,
    uint32_t e, uint32_t f, uint32_t g, uint32_t &h) {
    const uint32_t s1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
    const uint32_t choice = g ^ (e & (f ^ g));
    const uint32_t t1 = h + s1 + choice + Constant + schedule<Round>(words);
    const uint32_t s0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
    const uint32_t majority = (a & b) | (c & (a | b));
    d += t1;
    h = t1 + s0 + majority;
}

__device__ __forceinline__ void compress(uint32_t (&state)[8], uint32_t (&words)[16]) {
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    sha_round<0, 0x428a2f98u>(words, a, b, c, d, e, f, g, h);
    sha_round<1, 0x71374491u>(words, h, a, b, c, d, e, f, g);
    sha_round<2, 0xb5c0fbcfu>(words, g, h, a, b, c, d, e, f);
    sha_round<3, 0xe9b5dba5u>(words, f, g, h, a, b, c, d, e);
    sha_round<4, 0x3956c25bu>(words, e, f, g, h, a, b, c, d);
    sha_round<5, 0x59f111f1u>(words, d, e, f, g, h, a, b, c);
    sha_round<6, 0x923f82a4u>(words, c, d, e, f, g, h, a, b);
    sha_round<7, 0xab1c5ed5u>(words, b, c, d, e, f, g, h, a);
    sha_round<8, 0xd807aa98u>(words, a, b, c, d, e, f, g, h);
    sha_round<9, 0x12835b01u>(words, h, a, b, c, d, e, f, g);
    sha_round<10, 0x243185beu>(words, g, h, a, b, c, d, e, f);
    sha_round<11, 0x550c7dc3u>(words, f, g, h, a, b, c, d, e);
    sha_round<12, 0x72be5d74u>(words, e, f, g, h, a, b, c, d);
    sha_round<13, 0x80deb1feu>(words, d, e, f, g, h, a, b, c);
    sha_round<14, 0x9bdc06a7u>(words, c, d, e, f, g, h, a, b);
    sha_round<15, 0xc19bf174u>(words, b, c, d, e, f, g, h, a);
    sha_round<16, 0xe49b69c1u>(words, a, b, c, d, e, f, g, h);
    sha_round<17, 0xefbe4786u>(words, h, a, b, c, d, e, f, g);
    sha_round<18, 0x0fc19dc6u>(words, g, h, a, b, c, d, e, f);
    sha_round<19, 0x240ca1ccu>(words, f, g, h, a, b, c, d, e);
    sha_round<20, 0x2de92c6fu>(words, e, f, g, h, a, b, c, d);
    sha_round<21, 0x4a7484aau>(words, d, e, f, g, h, a, b, c);
    sha_round<22, 0x5cb0a9dcu>(words, c, d, e, f, g, h, a, b);
    sha_round<23, 0x76f988dau>(words, b, c, d, e, f, g, h, a);
    sha_round<24, 0x983e5152u>(words, a, b, c, d, e, f, g, h);
    sha_round<25, 0xa831c66du>(words, h, a, b, c, d, e, f, g);
    sha_round<26, 0xb00327c8u>(words, g, h, a, b, c, d, e, f);
    sha_round<27, 0xbf597fc7u>(words, f, g, h, a, b, c, d, e);
    sha_round<28, 0xc6e00bf3u>(words, e, f, g, h, a, b, c, d);
    sha_round<29, 0xd5a79147u>(words, d, e, f, g, h, a, b, c);
    sha_round<30, 0x06ca6351u>(words, c, d, e, f, g, h, a, b);
    sha_round<31, 0x14292967u>(words, b, c, d, e, f, g, h, a);
    sha_round<32, 0x27b70a85u>(words, a, b, c, d, e, f, g, h);
    sha_round<33, 0x2e1b2138u>(words, h, a, b, c, d, e, f, g);
    sha_round<34, 0x4d2c6dfcu>(words, g, h, a, b, c, d, e, f);
    sha_round<35, 0x53380d13u>(words, f, g, h, a, b, c, d, e);
    sha_round<36, 0x650a7354u>(words, e, f, g, h, a, b, c, d);
    sha_round<37, 0x766a0abbu>(words, d, e, f, g, h, a, b, c);
    sha_round<38, 0x81c2c92eu>(words, c, d, e, f, g, h, a, b);
    sha_round<39, 0x92722c85u>(words, b, c, d, e, f, g, h, a);
    sha_round<40, 0xa2bfe8a1u>(words, a, b, c, d, e, f, g, h);
    sha_round<41, 0xa81a664bu>(words, h, a, b, c, d, e, f, g);
    sha_round<42, 0xc24b8b70u>(words, g, h, a, b, c, d, e, f);
    sha_round<43, 0xc76c51a3u>(words, f, g, h, a, b, c, d, e);
    sha_round<44, 0xd192e819u>(words, e, f, g, h, a, b, c, d);
    sha_round<45, 0xd6990624u>(words, d, e, f, g, h, a, b, c);
    sha_round<46, 0xf40e3585u>(words, c, d, e, f, g, h, a, b);
    sha_round<47, 0x106aa070u>(words, b, c, d, e, f, g, h, a);
    sha_round<48, 0x19a4c116u>(words, a, b, c, d, e, f, g, h);
    sha_round<49, 0x1e376c08u>(words, h, a, b, c, d, e, f, g);
    sha_round<50, 0x2748774cu>(words, g, h, a, b, c, d, e, f);
    sha_round<51, 0x34b0bcb5u>(words, f, g, h, a, b, c, d, e);
    sha_round<52, 0x391c0cb3u>(words, e, f, g, h, a, b, c, d);
    sha_round<53, 0x4ed8aa4au>(words, d, e, f, g, h, a, b, c);
    sha_round<54, 0x5b9cca4fu>(words, c, d, e, f, g, h, a, b);
    sha_round<55, 0x682e6ff3u>(words, b, c, d, e, f, g, h, a);
    sha_round<56, 0x748f82eeu>(words, a, b, c, d, e, f, g, h);
    sha_round<57, 0x78a5636fu>(words, h, a, b, c, d, e, f, g);
    sha_round<58, 0x84c87814u>(words, g, h, a, b, c, d, e, f);
    sha_round<59, 0x8cc70208u>(words, f, g, h, a, b, c, d, e);
    sha_round<60, 0x90befffau>(words, e, f, g, h, a, b, c, d);
    sha_round<61, 0xa4506cebu>(words, d, e, f, g, h, a, b, c);
    sha_round<62, 0xbef9a3f7u>(words, c, d, e, f, g, h, a, b);
    sha_round<63, 0xc67178f2u>(words, b, c, d, e, f, g, h, a);
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

template <bool Leaf>
__device__ __forceinline__ uint32_t source_word(const uint32_t *source, size_t index) {
    if constexpr (Leaf) {
        return byte_swap(source[index]);
    }
    return source[index];
}

// Source words are canonical SHA words; the prefix shifts their bytes by one.
template <bool Leaf>
__device__ __forceinline__ uint32_t message_word(const uint32_t *source, size_t index) {
    const uint32_t previous = index == 0 ? (Leaf ? 0u : 1u) : source_word<Leaf>(source, index - 1);
    return (previous << 24) | (source_word<Leaf>(source, index) >> 8);
}

template <bool Leaf>
__device__ __forceinline__ uint32_t padded_word(
    const uint32_t *source, size_t count, size_t index, size_t padded_words) {
    if (index < count) {
        return message_word<Leaf>(source, index);
    }
    if (index == count) {
        return (source_word<Leaf>(source, count - 1) << 24) | 0x00800000u;
    }
    const uint64_t bit_length = (uint64_t(count) * 4 + 1) * 8;
    if (index == padded_words - 2) {
        return static_cast<uint32_t>(bit_length >> 32);
    }
    return index == padded_words - 1 ? static_cast<uint32_t>(bit_length) : 0u;
}

template <bool Leaf>
__device__ __forceinline__ void load_block(
    uint32_t (&words)[16], const uint32_t *source, size_t block) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        words[j] = message_word<Leaf>(source, block * 16 + j);
    }
}

template <bool Leaf>
__device__ __forceinline__ void load_padding(
    uint32_t (&words)[16], const uint32_t *source, size_t count, size_t block, size_t blocks) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        words[j] = padded_word<Leaf>(source, count, block * 16 + j, blocks * 16);
    }
}

template <bool Leaf>
__device__ __forceinline__ void hash(const uint32_t *source, size_t count, uint32_t *output) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint32_t words[16];
    const size_t blocks = (count * 4 + 1 + 9 + 63) / 64;
    for (size_t block = 0; block < count / 16; ++block) {
        load_block<Leaf>(words, source, block);
        compress(state, words);
    }
    for (size_t block = count / 16; block < blocks; ++block) {
        load_padding<Leaf>(words, source, count, block, blocks);
        compress(state, words);
    }
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        output[word] = Leaf ? state[word] : byte_swap(state[word]);
    }
}

__global__ void logit_digest_rows_kernel(
    const float *logits, size_t width, size_t leaves, uint32_t *output) {
    extern __shared__ uint32_t leaf_digests[];
    const uint32_t *row = reinterpret_cast<const uint32_t *>(logits) + size_t(blockIdx.x) * width;
    for (size_t leaf = threadIdx.x; leaf < leaves; leaf += blockDim.x) {
        const size_t start = leaf * 1024;
        const size_t count = width - start < 1024 ? width - start : 1024;
        hash<true>(row + start, count, leaf_digests + leaf * 8);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        hash<false>(leaf_digests, leaves * 8, output + size_t(blockIdx.x) * 8);
    }
}

}

extern "C" int ie_launch_logit_digest_rows(
    const float *logits, size_t width, size_t rows, uint32_t *output,
    size_t output_offset, void *stream) {
    if (width == 0 || rows == 0 || rows > INT32_MAX || width > size_t(1536) * 1024) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t leaves = (width + 1023) / 1024;
    leone_logit_digest::logit_digest_rows_kernel<<<static_cast<unsigned int>(rows), 256,
        leaves * 32, reinterpret_cast<cudaStream_t>(stream)>>>(
            logits, width, leaves, output + output_offset);
    return static_cast<int>(cudaGetLastError());
}
