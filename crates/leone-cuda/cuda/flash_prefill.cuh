#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>

constexpr uint32_t kFlashPrefillHeadDim = 256;
constexpr uint32_t kFlashPrefillQueryTile = 64;
constexpr uint32_t kFlashPrefillKeyTile = 32;

struct FlashPrefillArgs {
    const float *query;  // [tokens][heads][256], rounded to F16 by the kernel
    const KvSpanDescriptor *spans;
    float *output;      // [tokens][heads][256]
    uint32_t tokens;
    uint32_t start_position;
    uint32_t mapped_tokens;
    uint32_t span_count;
    uint32_t heads;
    uint32_t kv_heads;
};

static_assert(sizeof(FlashPrefillArgs) == 48);

namespace flash_prefill_detail {

constexpr uint32_t kTileElements = kFlashPrefillKeyTile * kFlashPrefillHeadDim;
constexpr uint32_t kSharedBytes = (kFlashPrefillQueryTile * kFlashPrefillHeadDim +
                                  4 * kTileElements) * sizeof(__half) + 64 * sizeof(KvSpanDescriptor);

// Each 16-byte chunk stays contiguous. Eight consecutive rows use eight bank groups.
__device__ __forceinline__ uint32_t offset(uint32_t row, uint32_t col) {
    return row * 256 + (col ^ ((row & 7) * 8));
}

__device__ __forceinline__ uint32_t shared_address(const __half *base,
                                                  uint32_t row, uint32_t col) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(base + offset(row, col)));
}

__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], uint32_t address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ void load_matrix_trans(uint32_t (&r)[4], uint32_t address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ void mma(float *c, const uint32_t *a, const uint32_t *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack(float x, float y) {
    const __half2_raw bits = __floats2half2_rn(x, y);
    return uint32_t(bits.x) | (uint32_t(bits.y) << 16);
}

__device__ __forceinline__ void copy_contiguous_tile(__half *key, __half *value,
                                         const __half *global_key, const __half *global_value,
                                         uint32_t first, uint32_t mapped_tokens) {
    #pragma unroll
    for (uint32_t chunk = threadIdx.x; chunk < 32 * 32; chunk += 128) {
        const uint32_t row = chunk / 32;
        const uint32_t col = (chunk % 32) * 8;
        const bool valid = first + row < mapped_tokens;
        // Invalid rows use a valid source address and cp.async's zero-fill operand.
        const size_t source = size_t(valid ? first + row : 0) * 256 + col;
        const uint32_t bytes = valid ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(shared_address(key, row, col)), "l"(global_key + source), "r"(bytes)
                     : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(shared_address(value, row, col)), "l"(global_value + source), "r"(bytes)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool SingleSpan>
__device__ __forceinline__ void copy_tile(__half *key, __half *value,
                                         const KvSpanDescriptor *spans, uint32_t span_count,
                                         uint32_t head, uint32_t first, uint32_t mapped_tokens,
                                         const __half *global_key, const __half *global_value) {
    if constexpr (SingleSpan) {
        copy_contiguous_tile(key, value, global_key, global_value, first, mapped_tokens);
    } else {
        #pragma unroll
        for (uint32_t chunk = threadIdx.x; chunk < 32 * 32; chunk += 128) {
            const uint32_t row = chunk / 32;
            const uint32_t col = (chunk % 32) * 8;
            const uint32_t token = first + row;
            const KvSpanDescriptor *span = find_kv_span(spans, span_count, token);
            const bool valid = token < mapped_tokens && span != nullptr;
            // Invalid rows use a valid source address and cp.async's zero-fill operand.
            if (!valid) span = spans;
            const size_t source = valid ? span_cache_index(*span, head, 256, token, col) : col;
            const auto *global_key = static_cast<const __half *>(span->key);
            const auto *global_value = static_cast<const __half *>(span->value);
            const uint32_t bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(shared_address(key, row, col)), "l"(global_key + source), "r"(bytes)
                         : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(shared_address(value, row, col)), "l"(global_value + source), "r"(bytes)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
}

__device__ __forceinline__ void wait_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}

__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

__device__ __forceinline__ void copy_query(__half *q, const FlashPrefillArgs &args, uint32_t first_row, uint32_t head) {
    #pragma unroll 1
    for (uint32_t chunk = threadIdx.x; chunk < 64 * 32; chunk += 128) {
        const uint32_t row = chunk / 32;
        const uint32_t col = (chunk % 32) * 8;
        uint4 converted = make_uint4(0, 0, 0, 0);
        if (first_row + row < args.tokens) {
            const float *source = args.query + (size_t(first_row + row) * args.heads + head) * 256 + col;
            const float4 lo = *reinterpret_cast<const float4 *>(source);
            const float4 hi = *reinterpret_cast<const float4 *>(source + 4);
            converted = make_uint4(pack(lo.x, lo.y), pack(lo.z, lo.w),
                                   pack(hi.x, hi.y), pack(hi.z, hi.w));
        }
        *reinterpret_cast<uint4 *>(q + offset(row, col)) = converted;
    }
}

__device__ __forceinline__ void compute_scores(float score[4][4], const __half *q, const __half *key, uint32_t warp, uint32_t lane) {
    #pragma unroll 4
    for (uint32_t k = 0; k < 256; k += 16) {
        uint32_t a[4];
        load_matrix(a, shared_address(q, warp * 16 + lane % 16, k + (lane / 16) * 8));
        #pragma unroll
        for (uint32_t n = 0; n < 4; n += 2) {
            uint32_t b[4];
            load_matrix(b, shared_address(key, n * 8 + lane % 8 + (lane / 16) * 8,
                                           k + ((lane / 8) % 2) * 8));
            mma(score[n], a, b);
            mma(score[n + 1], a, b + 2);
        }
    }
}

__device__ __forceinline__ void mask_scores(float score[4][4], const FlashPrefillArgs &args, uint32_t tile,
                                           uint32_t first_row, uint32_t row0, uint32_t lane) {
    // Only the diagonal and mapped tail need elementwise visibility checks.
    const bool masked = tile * 32 + 31 > args.start_position + first_row ||
                        tile * 32 + 31 >= args.mapped_tokens;
    #pragma unroll
    for (uint32_t n = 0; n < 4; ++n) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t column = tile * 32 + n * 8 + (lane % 4) * 2 + i % 2;
            score[n][i] *= 0.09016844005556021f; // log2(e) / sqrt(256)
            if (masked && (column > args.start_position + row0 + (i / 2) * 8 ||
                           column >= args.mapped_tokens)) score[n][i] = -CUDART_INF_F;
        }
    }
}

__device__ __forceinline__ void online_softmax(float score[4][4], float *maximum, float *sum, float *alpha) {
    #pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
        float next_max = maximum[r];
        #pragma unroll
        for (uint32_t n = 0; n < 4; ++n) {
            next_max = fmaxf(next_max, fmaxf(score[n][2 * r], score[n][2 * r + 1]));
        }
        next_max = quad_max(next_max);
        const float reference = next_max == -CUDART_INF_F ? 0.0f : next_max;
        alpha[r] = exp2f(maximum[r] - reference);
        maximum[r] = next_max;
        sum[r] *= alpha[r];
        #pragma unroll
        for (uint32_t n = 0; n < 4; ++n) {
            score[n][2 * r] = exp2f(score[n][2 * r] - reference);
            score[n][2 * r + 1] = exp2f(score[n][2 * r + 1] - reference);
            sum[r] += score[n][2 * r] + score[n][2 * r + 1];
        }
    }
}

__device__ __forceinline__ void pack_probabilities(uint32_t probability[2][4], const float score[4][4]) {
    // Two adjacent n8 C fragments become one k16 A fragment after F16 packing.
    #pragma unroll
    for (uint32_t k = 0; k < 2; ++k) {
        probability[k][0] = pack(score[2 * k][0], score[2 * k][1]);
        probability[k][1] = pack(score[2 * k][2], score[2 * k][3]);
        probability[k][2] = pack(score[2 * k + 1][0], score[2 * k + 1][1]);
        probability[k][3] = pack(score[2 * k + 1][2], score[2 * k + 1][3]);
    }
}

__device__ __forceinline__ void accumulate_output(float output[32][4], const float *alpha,
                                                 const uint32_t probability[2][4],
                                                 const __half *value, uint32_t lane) {
    #pragma unroll
    for (uint32_t n = 0; n < 32; n += 2) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            output[n][i] *= alpha[i / 2];
            output[n + 1][i] *= alpha[i / 2];
        }
        #pragma unroll
        for (uint32_t k = 0; k < 2; ++k) {
            uint32_t b[4];
            load_matrix_trans(b, shared_address(value, k * 16 + lane % 16,
                                                 n * 8 + (lane / 16) * 8));
            mma(output[n], probability[k], b);
            mma(output[n + 1], probability[k], b + 2);
        }
    }
}

__device__ __forceinline__ void store_output(const FlashPrefillArgs &args, const float output[32][4], const float *sum,
                                            uint32_t row0, uint32_t head, uint32_t lane) {
    const float inverse0 = 1.0f / quad_sum(sum[0]);
    const float inverse1 = 1.0f / quad_sum(sum[1]);
    #pragma unroll
    for (uint32_t n = 0; n < 32; ++n) {
        const uint32_t col = n * 8 + (lane % 4) * 2;
        if (row0 < args.tokens) {
            float *destination = args.output + (size_t(row0) * args.heads + head) * 256 + col;
            *reinterpret_cast<float2 *>(destination) = make_float2(output[n][0] * inverse0,
                                                                  output[n][1] * inverse0);
        }
        if (row0 + 8 < args.tokens) {
            float *destination = args.output + (size_t(row0 + 8) * args.heads + head) * 256 + col;
            *reinterpret_cast<float2 *>(destination) = make_float2(output[n][2] * inverse1,
                                                                  output[n][3] * inverse1);
        }
    }
}

template <bool SingleSpan>
static __global__ __launch_bounds__(128, 1) void kernel(FlashPrefillArgs args) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto *q = reinterpret_cast<__half *>(storage);
    __half *key = q + 64 * 256;
    __half *value = key + 2 * kTileElements;
    auto *spans = reinterpret_cast<KvSpanDescriptor *>(value + 2 * kTileElements);
    if (threadIdx.x < args.span_count) spans[threadIdx.x] = args.spans[threadIdx.x];
    __syncthreads();
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t head = blockIdx.x % args.heads;
    const uint32_t query_block = (args.tokens - 1) / 64 - blockIdx.x / args.heads;
    const uint32_t first_row = query_block * 64;
    const uint32_t row0 = first_row + warp * 16 + lane / 4;
    const uint32_t last_row = min(first_row + 63, args.tokens - 1);
    const uint32_t key_end = min(args.mapped_tokens, args.start_position + last_row + 1);
    const uint32_t tiles = (key_end - 1) / 32 + 1;
    const uint32_t kv_head = head / (args.heads / args.kv_heads);

    const __half *global_key = nullptr;
    const __half *global_value = nullptr;
    if constexpr (SingleSpan) {
        const size_t base = span_cache_index(spans[0], kv_head, 256, 0, 0);
        global_key = static_cast<const __half *>(spans[0].key) + base;
        global_value = static_cast<const __half *>(spans[0].value) + base;
    }
    // Mapped rows beyond the causal end may be unwritten; zero times NaN is still NaN in PV.
    copy_tile<SingleSpan>(key, value, spans, args.span_count, kv_head, 0, key_end,
                          global_key, global_value);
    copy_query(q, args, first_row, head);
    float output[32][4] = {};
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float sum[2] = {};
    wait_tile();

    #pragma unroll 1
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t buffer = (tile & 1) * kTileElements;
        if (tile + 1 < tiles) {
            const uint32_t next_buffer = ((tile + 1) & 1) * kTileElements;
            copy_tile<SingleSpan>(key + next_buffer, value + next_buffer,
                      spans, args.span_count, kv_head, (tile + 1) * 32, key_end,
                      global_key, global_value);
        }
        float score[4][4] = {};
        compute_scores(score, q, key + buffer, warp, lane);

        mask_scores(score, args, tile, first_row, row0, lane);
        float alpha[2];
        online_softmax(score, maximum, sum, alpha);

        uint32_t probability[2][4];
        pack_probabilities(probability, score);
        accumulate_output(output, alpha, probability, value + buffer, lane);
        // All warps finish reading the old buffer before any warp reuses it.
        wait_tile();
    }

    store_output(args, output, sum, row0, head, lane);
}

template <bool SingleSpan>
int launch(const FlashPrefillArgs &args, cudaStream_t stream) {
    const cudaError_t configured = cudaFuncSetAttribute(kernel<SingleSpan>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    if (configured != cudaSuccess) return static_cast<int>(configured);
    const uint32_t blocks = ((args.tokens - 1) / 64 + 1) * args.heads;
    kernel<SingleSpan><<<blocks, 128, kSharedBytes, stream>>>(args);
    return static_cast<int>(cudaGetLastError());
}

}

inline bool flash_prefill_shape_valid(const FlashPrefillArgs &args) {
    if (args.kv_heads == 0 || args.heads == 0 || args.heads % args.kv_heads != 0 ||
        uint64_t(args.start_position) + args.tokens > args.mapped_tokens ||
        ((uint64_t(args.tokens) + 63) / 64) * args.heads > INT32_MAX) {
        return false;
    }
    return true;
}

// Row r attends keys 0..=start_position+r, bounded by mapped tokens. Operands Q, K, and V are FP16;
// scores, online softmax, and accumulation are FP32. Probabilities round to
// F16 for PV, matching the materialized cuBLASLt prefill precision class.
// Returns a cudaError_t value as int.
inline int flash_prefill_launch(const FlashPrefillArgs &args, cudaStream_t stream) {
    if (!flash_prefill_shape_valid(args)) return static_cast<int>(cudaErrorInvalidValue);
    if (args.tokens == 0) return static_cast<int>(cudaSuccess);
    if (!args.query || !args.spans || !args.output || args.mapped_tokens == 0 ||
        args.span_count == 0 || args.span_count > 64) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return args.span_count == 1 ? flash_prefill_detail::launch<true>(args, stream) :
                                  flash_prefill_detail::launch<false>(args, stream);
}

extern "C" int ie_flash_prefill_f16(const FlashPrefillArgs *args, void *stream) {
    if (!args) return static_cast<int>(cudaErrorInvalidValue);
    return flash_prefill_launch(*args, static_cast<cudaStream_t>(stream));
}
