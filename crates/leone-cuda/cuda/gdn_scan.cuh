#include <cuda_pipeline_primitives.h>

namespace leone_gdn_scan {

constexpr uint32_t kMaxSequences = 8;
constexpr uint32_t kMaxConvWidth = 4;
constexpr uint32_t kMaxKeyDim = 128;
constexpr uint32_t kAlphaError = 4096;
constexpr uint32_t kBetaError = 8192;
constexpr uint32_t kBiasError = 16384;
constexpr uint32_t kNegativeExpError = 32768;

struct RecurrentSequence {
    float *matrix;
    float *window;
    uint32_t first_row;
    uint32_t rows;
};

struct RecurrentRowsLaunch {
    RecurrentSequence sequences[kMaxSequences];
    uint32_t sequence_count;
    uint32_t rows;
    uint32_t key_heads;
    uint32_t value_heads;
    uint32_t key_dim;
    uint32_t value_dim;
    uint32_t width;
    uint32_t tiled;
    const float *qkv;
    const float *alpha;
    const float *beta;
    const float *conv;
    const float *negative_exp_a;
    const float *dt_bias;
    float *output;
    float *convolved;
    float *staged_window;
    float *decay;
    float *gate_beta;
    float *query_scale;
    float *key_scale;
    uint32_t *status;
};

static_assert(sizeof(RecurrentRowsLaunch) == 336);

__device__ float convolve_row(float *window, const float *weights, float input, uint32_t width) {
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t tap = 0; tap < kMaxConvWidth; ++tap) {
        if (tap < width) {
            window[tap] = tap + 1 < width ? window[(tap + 1) % kMaxConvWidth] : input;
            sum = __fadd_rn(sum, __fmul_rn(window[tap], weights[tap]));
        }
    }
    return sum / (1.0f + expf(-sum));
}

__global__ void causal_conv_rows_kernel(RecurrentRowsLaunch launch) {
    const size_t channels = 2 * size_t(launch.key_heads) * launch.key_dim
        + size_t(launch.value_heads) * launch.value_dim;
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    const auto sequence = launch.sequences[blockIdx.y];
    const size_t base = channel * launch.width;
    float window[kMaxConvWidth];
    float weights[kMaxConvWidth];
    #pragma unroll
    for (uint32_t tap = 0; tap < kMaxConvWidth; ++tap) {
        window[tap] = tap < launch.width ? sequence.window[base + tap] : 0.0f;
        weights[tap] = tap < launch.width ? launch.conv[base + tap] : 0.0f;
    }
    for (uint32_t position = 0; position < sequence.rows; ++position) {
        const size_t row = size_t(sequence.first_row) + position;
        const float input = launch.qkv[row * channels + channel];
        launch.convolved[row * channels + channel] = convolve_row(window, weights, input, launch.width);
    }
    #pragma unroll
    for (uint32_t tap = 0; tap < kMaxConvWidth; ++tap) {
        if (tap < launch.width) {
            launch.staged_window[size_t(blockIdx.y) * channels * launch.width + base + tap] = window[tap];
        }
    }
}

__device__ uint32_t raw_gate_status(float alpha, float beta, float bias, float negative_exp) {
    uint32_t invalid = 0;
    if (!isfinite(alpha)) invalid |= kAlphaError;
    if (!isfinite(beta)) invalid |= kBetaError;
    if (!isfinite(bias)) invalid |= kBiasError;
    if (!isfinite(negative_exp)) invalid |= kNegativeExpError;
    return invalid;
}

__device__ void recurrent_gate_prepass(const RecurrentRowsLaunch &launch, size_t index) {
    const size_t row = index / launch.value_heads;
    const size_t head = index % launch.value_heads;
    const size_t stored = leone_hybrid::stored_head(
        head, launch.key_heads, launch.value_heads, launch.tiled);
    const float alpha = launch.alpha[row * launch.value_heads + stored];
    const float beta = launch.beta[row * launch.value_heads + stored];
    const float bias = launch.dt_bias[stored];
    const float negative_exp = launch.negative_exp_a[stored];
    uint32_t invalid = raw_gate_status(alpha, beta, bias, negative_exp);
    if (negative_exp > 0.0f) invalid |= 8;
    const float shifted = __fadd_rn(alpha, bias);
    const float softplus = __fadd_rn(fmaxf(shifted, 0.0f), log1pf(expf(-fabsf(shifted))));
    const float log_decay = __fmul_rn(negative_exp, softplus);
    if (isnan(log_decay)) {
        invalid |= 16;
    } else if (!(log_decay <= 0.0f)) {
        invalid |= 1;
    }
    const float b = 1.0f / (1.0f + expf(-beta));
    if (!(b >= 0.0f && b <= 1.0f)) invalid |= 2;
    launch.decay[index] = expf(log_decay);
    launch.gate_beta[index] = b;
    if (invalid != 0) atomicOr(launch.status, invalid);
}

__device__ void recurrent_norm_prepass(const RecurrentRowsLaunch &launch, size_t norm) {
    const uint32_t key_dim = launch.key_dim;
    const uint32_t lane = threadIdx.x;
    const size_t query_elements = size_t(launch.key_heads) * key_dim;
    const size_t channels = 2 * query_elements + size_t(launch.value_heads) * launch.value_dim;
    const float *q = launch.convolved + (norm / launch.key_heads) * channels
        + (norm % launch.key_heads) * key_dim;
    __shared__ float values[2 * kMaxKeyDim];
    #pragma unroll
    for (uint32_t r = lane; r < key_dim; r += 32) {
        values[r] = q[r];
        values[key_dim + r] = q[query_elements + r];
    }
    __syncwarp();
    if (lane < 2) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t r = 0; r < key_dim; ++r) {
            const float x = values[lane * key_dim + r];
            sum = __fadd_rn(sum, __fmul_rn(x, x));
        }
        const float scale = 1.0f / sqrtf(sum + 1e-6f);
        if (lane == 0) {
            launch.query_scale[norm] = scale / sqrtf(static_cast<float>(launch.key_dim));
        } else {
            launch.key_scale[norm] = scale;
        }
    }
}

__global__ void recurrent_gate_prepass_kernel(RecurrentRowsLaunch launch) {
    const size_t gate_blocks = (size_t(launch.rows) * launch.value_heads + 31) / 32;
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blockIdx.x < gate_blocks) {
        if (index < size_t(launch.rows) * launch.value_heads) recurrent_gate_prepass(launch, index);
    } else {
        recurrent_norm_prepass(launch, blockIdx.x - gate_blocks);
    }
}

template <uint32_t Columns, uint32_t KeyDim>
__device__ void stage_scan_state(float *state, const float *matrix,
                                 uint32_t key_dim, uint32_t value_dim, uint32_t column) {
    if constexpr (KeyDim != 0) {
        #pragma unroll
        for (uint32_t chunk = 0; chunk < KeyDim / 4; ++chunk) {
            const uint32_t index = (chunk * Columns + threadIdx.x) * 4;
            __pipeline_memcpy_async(state + index,
                matrix + size_t(index / Columns) * value_dim + index % Columns, 16);
            if ((chunk + 1) % 8 == 0) __pipeline_commit();
        }
    } else {
        for (uint32_t r = 0; r < key_dim; ++r) {
            if (column < value_dim) {
                __pipeline_memcpy_async(state + r * Columns + threadIdx.x,
                    matrix + size_t(r) * value_dim + threadIdx.x, 4);
            }
            if ((r + 1) % 8 == 0) __pipeline_commit();
        }
        __pipeline_commit();
    }
}

template <uint32_t Columns>
__device__ float scan_prediction(const float *state, const float *keys,
                                  uint32_t key_dim, float decay) {
    float predicted = 0.0f;
    #pragma unroll 1
    for (uint32_t base = 0; base < key_dim; base += 32) {
        float products[32];
        #pragma unroll
        for (uint32_t r = 0; r < 32; ++r) {
            if (base + r < key_dim) {
                const float decayed = __fmul_rn(state[size_t(base + r) * Columns + threadIdx.x], decay);
                products[r] = __fmul_rn(decayed, keys[base + r]);
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 32; ++r) {
            if (base + r < key_dim) predicted = __fadd_rn(predicted, products[r]);
        }
    }
    return predicted;
}

template <uint32_t Columns>
__device__ float scan_update(float *state, const float *keys, const float *queries,
                             uint32_t key_dim, float decay, float correction) {
    float result = 0.0f;
    #pragma unroll 1
    for (uint32_t base = 0; base < key_dim; base += 32) {
        float cells[32], products[32];
        #pragma unroll
        for (uint32_t r = 0; r < 32; ++r) {
            if (base + r < key_dim) {
                const size_t index = size_t(base + r) * Columns + threadIdx.x;
                cells[r] = __fadd_rn(__fmul_rn(state[index], decay), __fmul_rn(keys[base + r], correction));
                products[r] = __fmul_rn(cells[r], queries[base + r]);
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < 32; ++r) {
            if (base + r < key_dim) {
                state[size_t(base + r) * Columns + threadIdx.x] = cells[r];
                result = __fadd_rn(result, products[r]);
            }
        }
    }
    return result;
}

template <uint32_t Columns, uint32_t KeyDim>
__device__ void publish_scan_state(const RecurrentRowsLaunch &launch, float *state,
                                   float *matrix, uint32_t column, size_t channels) {
    const auto sequence = launch.sequences[blockIdx.y];
    const size_t window_elements = channels * launch.width;
    if constexpr (KeyDim != 0) {
        #pragma unroll
        for (uint32_t chunk = 0; chunk < KeyDim / 4; ++chunk) {
            const uint32_t index = (chunk * Columns + threadIdx.x) * 4;
            *reinterpret_cast<float4 *>(matrix + size_t(index / Columns) * launch.value_dim + index % Columns)
                = *reinterpret_cast<const float4 *>(state + index);
        }
        for (size_t index = size_t(blockIdx.x) * Columns + threadIdx.x;
             index < window_elements / 4; index += size_t(gridDim.x) * Columns) {
            reinterpret_cast<float4 *>(sequence.window)[index]
                = reinterpret_cast<const float4 *>(launch.staged_window + size_t(blockIdx.y) * window_elements)[index];
        }
    } else {
        if (column < launch.value_dim) {
            for (uint32_t r = 0; r < launch.key_dim; ++r) {
                matrix[size_t(r) * launch.value_dim + threadIdx.x] = state[r * Columns + threadIdx.x];
            }
        }
        for (size_t index = size_t(blockIdx.x) * Columns + threadIdx.x;
             index < window_elements; index += size_t(gridDim.x) * Columns) {
            sequence.window[index] = launch.staged_window[size_t(blockIdx.y) * window_elements + index];
        }
    }
}

template <uint32_t Columns, uint32_t KeyDim>
__device__ void stage_scan_qk(const RecurrentRowsLaunch &launch, size_t row, uint32_t key_head,
                              float *queries, float *keys) {
    const uint32_t key_dim = KeyDim == 0 ? launch.key_dim : KeyDim;
    const size_t query_elements = size_t(launch.key_heads) * key_dim;
    const size_t channels = 2 * query_elements + size_t(launch.value_heads) * launch.value_dim;
    #pragma unroll
    for (uint32_t i = 0; i < (kMaxKeyDim + Columns - 1) / Columns; ++i) {
        const uint32_t r = i * Columns + threadIdx.x;
        if (KeyDim != 0 || r < key_dim) {
            const size_t source = row * channels + size_t(key_head) * key_dim + r;
            queries[r] = __fmul_rn(launch.convolved[source], launch.query_scale[row * launch.key_heads + key_head]);
            keys[r] = __fmul_rn(launch.convolved[source + query_elements], launch.key_scale[row * launch.key_heads + key_head]);
        }
    }
}

template <uint32_t Columns>
struct ScanPrefetch {
    float query[(kMaxKeyDim + Columns - 1) / Columns];
    float key[(kMaxKeyDim + Columns - 1) / Columns];
    float query_scale, key_scale, value, decay, beta;
};

template <uint32_t Columns, uint32_t KeyDim>
__device__ __forceinline__ void prefetch_scan_row(
        const RecurrentRowsLaunch &launch, size_t row, uint32_t key_head,
        uint32_t head, size_t stored, uint32_t column, ScanPrefetch<Columns> &next) {
    const uint32_t key_dim = KeyDim == 0 ? launch.key_dim : KeyDim;
    const size_t query_elements = size_t(launch.key_heads) * key_dim;
    const size_t channels = 2 * query_elements + size_t(launch.value_heads) * launch.value_dim;
    next.query_scale = launch.query_scale[row * launch.key_heads + key_head];
    next.key_scale = launch.key_scale[row * launch.key_heads + key_head];
    #pragma unroll
    for (uint32_t i = 0; i < (kMaxKeyDim + Columns - 1) / Columns; ++i) {
        const uint32_t r = i * Columns + threadIdx.x;
        if (KeyDim != 0 || r < key_dim) {
            const size_t source = row * channels + size_t(key_head) * key_dim + r;
            next.query[i] = launch.convolved[source];
            next.key[i] = launch.convolved[source + query_elements];
        }
    }
    next.value = KeyDim != 0 || column < launch.value_dim
        ? launch.convolved[row * channels + 2 * query_elements + stored * launch.value_dim + column] : 0.0f;
    next.decay = launch.decay[row * launch.value_heads + head];
    next.beta = launch.gate_beta[row * launch.value_heads + head];
}

template <uint32_t Columns, uint32_t KeyDim>
__device__ __forceinline__ void stage_prefetched_qk(const ScanPrefetch<Columns> &next,
                                                   uint32_t key_dim, float *queries, float *keys) {
    #pragma unroll
    for (uint32_t i = 0; i < (kMaxKeyDim + Columns - 1) / Columns; ++i) {
        const uint32_t r = i * Columns + threadIdx.x;
        if (KeyDim != 0 || r < key_dim) {
            queries[r] = __fmul_rn(next.query[i], next.query_scale);
            keys[r] = __fmul_rn(next.key[i], next.key_scale);
        }
    }
}

template <uint32_t Columns, uint32_t KeyDim>
__global__ void gated_delta_scan_kernel(RecurrentRowsLaunch launch) {
    __shared__ uint32_t status;
    if (threadIdx.x == 0) status = launch.status[0];
    __syncthreads();
    if (status != 0) return;

    const uint32_t key_dim = KeyDim == 0 ? launch.key_dim : KeyDim;
    extern __shared__ __align__(16) float shared[];
    float *state = shared;
    float *queries = state + key_dim * Columns;
    float *keys = queries + 2 * key_dim;
    const auto sequence = launch.sequences[blockIdx.y];
    const uint32_t slices = (size_t(launch.value_dim) + Columns - 1) / Columns;
    const uint32_t head = blockIdx.x / slices;
    const uint32_t first_column = (blockIdx.x % slices) * Columns;
    const uint32_t column = first_column + threadIdx.x;
    const bool active = KeyDim != 0 || column < launch.value_dim;
    const uint32_t key_head = head / (launch.value_heads / launch.key_heads);
    const size_t stored = leone_hybrid::stored_head(head, launch.key_heads, launch.value_heads, launch.tiled);
    const size_t query_elements = size_t(launch.key_heads) * key_dim;
    const size_t value_elements = size_t(launch.value_heads) * launch.value_dim;
    const size_t channels = 2 * query_elements + value_elements;
    float *matrix = sequence.matrix + size_t(head) * key_dim * launch.value_dim + first_column;
    stage_scan_state<Columns, KeyDim>(state, matrix, key_dim, launch.value_dim, column);
    const size_t first = sequence.first_row;
    stage_scan_qk<Columns, KeyDim>(launch, first, key_head, queries, keys);
    float value = active
        ? launch.convolved[first * channels + 2 * query_elements + stored * launch.value_dim + column] : 0.0f;
    float decay = launch.decay[first * launch.value_heads + head];
    float beta = launch.gate_beta[first * launch.value_heads + head];
    __pipeline_wait_prior(0);
    __syncthreads();
    for (uint32_t position = 0; position < sequence.rows; ++position) {
        const size_t row = first + position;
        const uint32_t buffer = position & 1;
        const float *qs = queries + buffer * key_dim;
        const float *ks = keys + buffer * key_dim;
        ScanPrefetch<Columns> next;
        if (position + 1 < sequence.rows) {
            prefetch_scan_row<Columns, KeyDim>(launch, row + 1, key_head, head, stored, column, next);
        }
        if (active) {
            const float predicted = scan_prediction<Columns>(state, ks, key_dim, decay);
            const float correction = __fmul_rn(__fsub_rn(value, predicted), beta);
            const float result = scan_update<Columns>(state, ks, qs, key_dim, decay, correction);
            launch.output[row * value_elements + stored * launch.value_dim + column] = result;
        }
        if (position + 1 < sequence.rows) {
            stage_prefetched_qk<Columns, KeyDim>(next, key_dim,
                queries + (buffer ^ 1) * key_dim, keys + (buffer ^ 1) * key_dim);
            value = next.value;
            decay = next.decay;
            beta = next.beta;
        }
        // All columns finish before the next row reads q/k or writeback reads state.
        __syncthreads();
    }
    publish_scan_state<Columns, KeyDim>(launch, state, matrix, column, channels);
}

static bool fast_scan(const RecurrentRowsLaunch &p) {
    return p.key_dim == 128 && p.value_dim % 64 == 0;
}

static bool valid_scan_shape(const RecurrentRowsLaunch &p) {
    return p.sequence_count > 0 && p.sequence_count <= kMaxSequences && p.rows > 0
        && p.width > 0 && p.width <= kMaxConvWidth && p.key_heads > 0 && p.value_heads > 0;
}

static bool valid_scan_heads(const RecurrentRowsLaunch &p) {
    return p.key_dim > 0 && p.key_dim <= kMaxKeyDim && p.value_dim > 0
        && p.value_heads % p.key_heads == 0 && p.tiled <= 1;
}

static bool valid_scan_inputs(const RecurrentRowsLaunch &p) {
    return p.qkv != nullptr && p.alpha != nullptr && p.beta != nullptr && p.conv != nullptr
        && p.negative_exp_a != nullptr && p.dt_bias != nullptr && p.output != nullptr;
}

static bool valid_scan_workspace(const RecurrentRowsLaunch &p) {
    return p.convolved != nullptr && p.staged_window != nullptr && p.decay != nullptr
        && p.gate_beta != nullptr && p.query_scale != nullptr && p.key_scale != nullptr && p.status != nullptr;
}

static bool valid_scan_sequences(const RecurrentRowsLaunch &p) {
    size_t end = 0;
    for (uint32_t sequence = 0; sequence < p.sequence_count; ++sequence) {
        const auto &s = p.sequences[sequence];
        if (s.matrix == nullptr || s.window == nullptr || s.rows == 0 || s.first_row != end) return false;
        end += s.rows;
    }
    return end == p.rows;
}

static bool valid_scan_grid(const RecurrentRowsLaunch &p) {
    const size_t channels = 2 * size_t(p.key_heads) * p.key_dim + size_t(p.value_heads) * p.value_dim;
    const size_t conv_blocks = (channels + 255) / 256;
    const size_t gate_blocks = (size_t(p.rows) * p.value_heads + 31) / 32
        + size_t(p.rows) * p.key_heads;
    const size_t columns = fast_scan(p) ? 64 : 32;
    const size_t scan_blocks = size_t(p.value_heads) * ((size_t(p.value_dim) + columns - 1) / columns);
    return conv_blocks <= 0x7fffffff && gate_blocks <= 0x7fffffff && scan_blocks <= 0x7fffffff;
}

static int prepare_recurrent_rows(const RecurrentRowsLaunch *launch) {
    if (launch == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const auto &p = *launch;
    if (!valid_scan_shape(p) || !valid_scan_heads(p) || !valid_scan_inputs(p)
        || !valid_scan_workspace(p) || !valid_scan_sequences(p) || !valid_scan_grid(p)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaSuccess);
}

static int launch_conv_rows(const RecurrentRowsLaunch &p, cudaStream_t stream) {
    const size_t channels = 2 * size_t(p.key_heads) * p.key_dim + size_t(p.value_heads) * p.value_dim;
    const size_t blocks = (channels + 255) / 256;
    causal_conv_rows_kernel<<<dim3(blocks, p.sequence_count), 256, 0, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

static int launch_gate_prepass(const RecurrentRowsLaunch &p, cudaStream_t stream) {
    const size_t blocks = (size_t(p.rows) * p.value_heads + 31) / 32
        + size_t(p.rows) * p.key_heads;
    recurrent_gate_prepass_kernel<<<blocks, 32, 0, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

static int launch_scan(const RecurrentRowsLaunch &p, cudaStream_t stream) {
    const size_t columns = fast_scan(p) ? 64 : 32;
    const size_t scan_blocks = size_t(p.value_heads) * ((size_t(p.value_dim) + columns - 1) / columns);
    const size_t shared_bytes = size_t(p.key_dim) * (columns + 4) * sizeof(float);
    const dim3 grid(scan_blocks, p.sequence_count);
    if (fast_scan(p)) {
        gated_delta_scan_kernel<64, 128><<<grid, 64, shared_bytes, stream>>>(p);
    } else {
        gated_delta_scan_kernel<32, 0><<<grid, 32, shared_bytes, stream>>>(p);
    }
    return static_cast<int>(cudaGetLastError());
}

}

extern "C" int ie_launch_recurrent_rows(const leone_gdn_scan::RecurrentRowsLaunch *launch, void *stream) {
    using namespace leone_gdn_scan;
    int error = prepare_recurrent_rows(launch);
    if (error != cudaSuccess) return error;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    error = launch_conv_rows(*launch, cuda_stream);
    if (error != cudaSuccess) return error;
    error = launch_gate_prepass(*launch, cuda_stream);
    if (error != cudaSuccess) return error;
    return launch_scan(*launch, cuda_stream);
}
