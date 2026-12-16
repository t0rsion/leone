#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

constexpr uint32_t kAttentionRowsHeadDim = 256;
constexpr uint32_t kAttentionRowsTile = 32;
constexpr uint32_t kAttentionRowsMaxRows = 8;
constexpr uint32_t kAttentionRowsGroup = 4;
// Splits follow logical token positions, independent of cache allocation boundaries.
constexpr uint32_t kAttentionRowsTargetSplits = 32;
constexpr uint32_t kAttentionRowsMaxBlockChunks = 16;
constexpr uint32_t kAttentionRowsPartialPlanes = 3;
constexpr uint32_t kAttentionRowsMinSplitTiles = 8;
static_assert(kAttentionRowsPartialPlanes == 3);

struct AttentionRowsSpan {
    const __half *key;
    const __half *value;
    uint32_t logical_start;
    uint32_t mapped_tokens;
    uint32_t capacity_tokens;
};

// One CTA covers consecutive logical tiles for one KV head. Shared work
// covers every row; private work covers one.
struct AttentionRowsWork {
    uint32_t first_tile;
    uint32_t tile_count;
    uint32_t first_row;
    uint32_t row_count;
    uint32_t kv_head;
    uint32_t split;
};

struct AttentionRowsArgs {
    const float *query;             // [rows][heads][head_dim]
    float *output;                  // [rows][heads][head_dim]
    const uint32_t *const *positions; // [rows], inclusive logical position pointers
    const uint32_t *view_tokens;    // [rows], mapped token counts
    uint32_t *span_error;           // seven words, optional
    const AttentionRowsSpan *spans; // device table
    const uint32_t *views;          // packed span indices, row lengths in span_counts
    const uint32_t *span_counts;    // [rows]
    const AttentionRowsWork *work;  // device table
    uint32_t work_count;
    const uint32_t *split_count;    // [rows], device
    const uint32_t *split_chunks;   // [rows][split_capacity], aligned tree node sizes
    float *partial_max;             // [plane][rows][heads][split_capacity]
    float *partial_sum;             // [plane][rows][heads][split_capacity]
    float *partial_output;          // [plane][rows][heads][split_capacity][head_dim]
    uint32_t rows;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t split_capacity;
    uint32_t head_dim;
    uint32_t shared_tokens;
};

namespace attention_rows_detail {
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kWarps = 8;
constexpr int kStages = 2;
constexpr int kPhasedStages = 1;
constexpr int kUnroll = 4;
constexpr int kPrefetchDistance = 2;

struct Float8 {
    float x[8];
};

__device__ __forceinline__ Float8 load_half8(const __half *source) {
    union {
        uint4 words;
        __half halves[8];
    } packed;
    packed.words = *reinterpret_cast<const uint4 *>(source);
    Float8 result;
#pragma unroll
    for (int e = 0; e < 8; ++e) result.x[e] = __half2float(packed.halves[e]);
    return result;
}

// Each query retains its serial dimension order across all CTA shapes.
__device__ __forceinline__ float score_chunk(float acc, const float *query, const Float8 &key) {
    const float4 a = *reinterpret_cast<const float4 *>(query);
    const float4 b = *reinterpret_cast<const float4 *>(query + 4);
    acc = __fmaf_rn(a.x, key.x[0], acc);
    acc = __fmaf_rn(a.y, key.x[1], acc);
    acc = __fmaf_rn(a.z, key.x[2], acc);
    acc = __fmaf_rn(a.w, key.x[3], acc);
    acc = __fmaf_rn(b.x, key.x[4], acc);
    acc = __fmaf_rn(b.y, key.x[5], acc);
    acc = __fmaf_rn(b.z, key.x[6], acc);
    return __fmaf_rn(b.w, key.x[7], acc);
}

template <int HeadDim> struct QueryState {
    float maximum;
    float sum;
    float output[HeadDim / 32];
};

// The two upper tree levels use the dynamic shared-memory tail for larger
// query groups. The output plane is followed by two floats (maximum, sum) per
// query. Each CTA owns its scratch, so query indices are local to the work item.
template <int HeadDim> struct SharedTree {
    float *storage;
    uint32_t query_count;
};

template <int HeadDim>
__device__ __forceinline__ void clear_state(QueryState<HeadDim> &state) {
    state.maximum = -CUDART_INF_F;
    state.sum = 0.0f;
#pragma unroll
    for (int e = 0; e < HeadDim / 32; ++e) state.output[e] = 0.0f;
}

// Empty right subtrees are exact identities, including their output bits.
template <int HeadDim>
__device__ __forceinline__ void merge_state(QueryState<HeadDim> &left,
                                           const QueryState<HeadDim> &right) {
    if (right.sum == 0.0f) return;
    if (left.sum == 0.0f) { left = right; return; }
    const float maximum = fmaxf(left.maximum, right.maximum);
    const float a = expf(__fadd_rn(left.maximum, -maximum));
    const float b = expf(__fadd_rn(right.maximum, -maximum));
    left.sum = __fadd_rn(__fmul_rn(left.sum, a), __fmul_rn(right.sum, b));
#pragma unroll
    for (int e = 0; e < HeadDim / 32; ++e)
        left.output[e] = __fadd_rn(__fmul_rn(left.output[e], a), __fmul_rn(right.output[e], b));
    left.maximum = maximum;
}

template <int HeadDim>
__device__ __forceinline__ void store_tree_state(const AttentionRowsArgs &args,
                                                size_t partial, const QueryState<HeadDim> &state) {
    const unsigned lane = threadIdx.x % 32;
    if (lane == 0) {
        args.partial_max[partial] = state.maximum;
        args.partial_sum[partial] = state.sum;
    }
#pragma unroll
    for (int e = 0; e < HeadDim / 32; e += 4) {
        const float4 value = make_float4(state.output[e], state.output[e + 1],
                                         state.output[e + 2], state.output[e + 3]);
        *reinterpret_cast<float4 *>(args.partial_output + partial * HeadDim + lane * (HeadDim / 32) + e) = value;
    }
}

template <int HeadDim>
__device__ __forceinline__ QueryState<HeadDim> load_tree_state(const AttentionRowsArgs &args,
                                                              size_t partial) {
    QueryState<HeadDim> state{args.partial_max[partial], args.partial_sum[partial], {}};
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (int e = 0; e < HeadDim / 32; e += 4) {
        const float4 value = *reinterpret_cast<const float4 *>(args.partial_output +
            partial * HeadDim + lane * (HeadDim / 32) + e);
        state.output[e] = value.x;
        state.output[e + 1] = value.y;
        state.output[e + 2] = value.z;
        state.output[e + 3] = value.w;
    }
    return state;
}

template <int HeadDim>
__device__ __forceinline__ size_t shared_tree_index(const SharedTree<HeadDim> &tree,
                                                    uint32_t level, uint32_t query) {
    return size_t(level - 2) * tree.query_count + query;
}

template <int HeadDim>
__device__ __forceinline__ void store_shared_tree_state(const SharedTree<HeadDim> &tree,
                                                        uint32_t level, uint32_t query,
                                                        const QueryState<HeadDim> &state) {
    const size_t index = shared_tree_index(tree, level, query);
    const size_t metadata = size_t(2) * tree.query_count * HeadDim + index * 2;
    const unsigned lane = threadIdx.x % 32;
    if (lane == 0) {
        tree.storage[metadata] = state.maximum;
        tree.storage[metadata + 1] = state.sum;
    }
#pragma unroll
    for (int e = 0; e < HeadDim / 32; e += 4) {
        const float4 value = make_float4(state.output[e], state.output[e + 1],
                                         state.output[e + 2], state.output[e + 3]);
        *reinterpret_cast<float4 *>(tree.storage + index * HeadDim + lane * (HeadDim / 32) + e) = value;
    }
}

template <int HeadDim>
__device__ __forceinline__ QueryState<HeadDim> load_shared_tree_state(
    const SharedTree<HeadDim> &tree, uint32_t level, uint32_t query) {
    const size_t index = shared_tree_index(tree, level, query);
    const size_t metadata = size_t(2) * tree.query_count * HeadDim + index * 2;
    QueryState<HeadDim> state{tree.storage[metadata], tree.storage[metadata + 1], {}};
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (int e = 0; e < HeadDim / 32; e += 4) {
        const float4 value = *reinterpret_cast<const float4 *>(tree.storage + index * HeadDim +
            lane * (HeadDim / 32) + e);
        state.output[e] = value.x;
        state.output[e + 1] = value.y;
        state.output[e + 2] = value.z;
        state.output[e + 3] = value.w;
    }
    return state;
}

__device__ __forceinline__ size_t tree_partial(const AttentionRowsArgs &args,
    const AttentionRowsWork &work, uint32_t query, uint32_t level) {
    const size_t head = size_t(work.first_row + query / 4) * args.heads + work.kv_head * 4 + query % 4;
    const size_t plane = size_t(level - 1) * args.rows * args.heads;
    return (plane + head) * args.split_capacity + work.split;
}

// Larger query groups keep the upper two levels in admitted scratch planes.
// Tile barriers order each warp's stores before its later subtree loads.
template <bool UseSharedTree, int Level, int HeadDim, int QPW>
__device__ __forceinline__ void finish_scratch_chunk(QueryState<HeadDim> (&state)[QPW],
    uint32_t chunk, const AttentionRowsArgs &args, const AttentionRowsWork &work,
    unsigned warp, unsigned active, const SharedTree<HeadDim> *scratch) {
    if constexpr (Level < 4) {
        const bool merge = (chunk & (1u << Level)) != 0;
#pragma unroll
        for (int i = 0; i < QPW; ++i) {
            if (i >= active) continue;
            if (merge) {
                QueryState<HeadDim> left;
                if constexpr (UseSharedTree) {
                    left = load_shared_tree_state(*scratch, Level, warp + i * kWarps);
                } else {
                    const size_t partial = tree_partial(args, work, warp + i * kWarps, Level);
                    left = load_tree_state<HeadDim>(args, partial);
                }
                merge_state(left, state[i]);
                state[i] = left;
            } else if (chunk + 1 < work.tile_count / kAttentionRowsMinSplitTiles) {
                if constexpr (UseSharedTree) {
                    store_shared_tree_state(*scratch, Level, warp + i * kWarps, state[i]);
                } else {
                    const size_t partial = tree_partial(args, work, warp + i * kWarps, Level);
                    store_tree_state(args, partial, state[i]);
                }
            }
        }
        if (merge)
            finish_scratch_chunk<UseSharedTree, Level + 1>(state, chunk, args, work, warp,
                                                            active, scratch);
    }
}

// Static indices keep the lower tree levels in registers.
template <bool UseSharedTree, int Level = 0, int HeadDim, int QPW>
__device__ __forceinline__ void finish_chunk(QueryState<HeadDim> (&state)[QPW],
    QueryState<HeadDim> (&stack)[QPW >= 3 ? 2 : 4][QPW], uint32_t chunk,
    const AttentionRowsArgs &args, const AttentionRowsWork &work, unsigned warp, unsigned active,
    const SharedTree<HeadDim> *scratch) {
    if constexpr (Level < (QPW >= 3 ? 2 : 4)) {
        if ((chunk & (1u << Level)) != 0) {
#pragma unroll
            for (int i = 0; i < QPW; ++i) {
                merge_state(stack[Level][i], state[i]);
                state[i] = stack[Level][i];
            }
            finish_chunk<UseSharedTree, Level + 1>(state, stack, chunk, args, work, warp,
                                                   active, scratch);
        } else {
#pragma unroll
            for (int i = 0; i < QPW; ++i) stack[Level][i] = state[i];
        }
    } else if constexpr (QPW >= 3) {
        finish_scratch_chunk<UseSharedTree, Level>(state, chunk, args, work, warp, active,
                                                   scratch);
    }
}

template <int HeadDim>
__device__ __forceinline__ float softmax_tile(QueryState<HeadDim> &state,
                                             float acc, bool valid, float scale) {
    float score = -CUDART_INF_F;
    if (valid) score = __fmul_rn(acc, scale);
    float maximum = score;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(kFullWarp, maximum, offset));
    if (maximum == -CUDART_INF_F) return 0.0f;
    maximum = fmaxf(state.maximum, maximum);
    const float alpha = state.maximum == -CUDART_INF_F ? 0.0f :
                       expf(__fadd_rn(state.maximum, -maximum));
    const float probability = valid ? expf(__fadd_rn(score, -maximum)) : 0.0f;
    float sum = probability;
    // The xor order is part of the row-independence contract.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_xor_sync(kFullWarp, sum, offset));
    state.sum = __fadd_rn(__fmul_rn(state.sum, alpha), sum);
#pragma unroll
    for (int e = 0; e < HeadDim / 32; ++e)
        state.output[e] = __fmul_rn(state.output[e], alpha);
    state.maximum = maximum;
    return probability;
}

template <int HeadDim>
__device__ __forceinline__ void accumulate_weight(QueryState<HeadDim> &state,
                                                 float p, const Float8 &value) {
#pragma unroll
    for (int e = 0; e < HeadDim / 32; ++e)
        state.output[e] = __fmaf_rn(p, value.x[e], state.output[e]);
}

template <int HeadDim>
__device__ __forceinline__ Float8 load_value(const __half *value, unsigned lane) {
    constexpr int dims = HeadDim / 32;
    // At 128 dimensions, adjacent lanes share a 16-byte load.
    const Float8 packed = load_half8(value + (lane * dims / 8) * 8);
    Float8 result;
#pragma unroll
    for (int e = 0; e < dims; ++e) result.x[e] = packed.x[(lane * dims % 8) + e];
    return result;
}

template <int HeadDim, int Active>
__device__ __forceinline__ void full_tile_scores(float *acc, const float *queries,
                                                const __half *key, unsigned lane) {
    // Independent loads precede each ordered run of score FMAs.
#pragma unroll 1
    for (int base = 0; base < HeadDim / 8; base += kUnroll) {
        Float8 keys[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            keys[u] = load_half8(key + lane * HeadDim + ((base + u) ^ (lane & 7)) * 8);
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
            for (int i = 0; i < Active; ++i)
                acc[i] = score_chunk(acc[i], queries + i * kWarps * HeadDim + (base + u) * 8, keys[u]);
        }
    }
}

// Active is exact, so neither loop contains query-count or token-validity guards.
template <int HeadDim, int Active>
__device__ __forceinline__ void full_tile_scores_softmax(
    QueryState<HeadDim> *state, const float *queries, const __half *key,
    float *probability, float scale) {
    const unsigned lane = threadIdx.x % 32;
    float acc[Active] = {};
    full_tile_scores<HeadDim, Active>(acc, queries, key, lane);
#pragma unroll
    for (int i = 0; i < Active; ++i)
        probability[i] = softmax_tile(state[i], acc[i], true, scale);
}

template <int HeadDim, int Active>
__device__ __forceinline__ void full_tile_values(
    QueryState<HeadDim> *state, const float *probability, const __half *value) {
    const unsigned lane = threadIdx.x % 32;
    // Loads and shuffles for the group are independent of the PV recurrence.
#pragma unroll 1
    for (int base = 0; base < 32; base += kUnroll) {
        Float8 values[kUnroll];
        float weights[kUnroll][Active];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            values[u] = load_value<HeadDim>(value + (base + u) * HeadDim, lane);
#pragma unroll
            for (int i = 0; i < Active; ++i)
                weights[u][i] = __shfl_sync(kFullWarp, probability[i], base + u);
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
            for (int i = 0; i < Active; ++i)
                accumulate_weight(state[i], weights[u][i], values[u]);
        }
    }
}

template <int HeadDim, int Active>
__device__ __forceinline__ void full_tile(QueryState<HeadDim> *state, const float *queries,
                                         const __half *key, const __half *value, float scale) {
    float probability[Active];
    full_tile_scores_softmax<HeadDim, Active>(state, queries, key, probability, scale);
    full_tile_values<HeadDim, Active>(state, probability, value);
}

template <int HeadDim, int Active>
__device__ __forceinline__ void dispatch_full_tile_scores_softmax(
    unsigned count, QueryState<HeadDim> *state, const float *queries, const __half *key,
    float *probability, float scale) {
    if (count == Active) {
        full_tile_scores_softmax<HeadDim, Active>(state, queries, key, probability, scale);
    } else if constexpr (Active > 1) {
        dispatch_full_tile_scores_softmax<HeadDim, Active - 1>(
            count, state, queries, key, probability, scale);
    }
}

template <int HeadDim, int Active>
__device__ __forceinline__ void dispatch_full_tile_values(
    unsigned count, QueryState<HeadDim> *state, const float *probability,
    const __half *value) {
    if (count == Active) {
        full_tile_values<HeadDim, Active>(state, probability, value);
    } else if constexpr (Active > 1) {
        dispatch_full_tile_values<HeadDim, Active - 1>(count, state, probability, value);
    }
}

template <int HeadDim, int Active>
__device__ __forceinline__ void dispatch_full_tile(unsigned count, QueryState<HeadDim> *state,
                                                  const float *queries, const __half *key,
                                                  const __half *value, float scale) {
    if (count == Active) {
        full_tile<HeadDim, Active>(state, queries, key, value, scale);
    } else if constexpr (Active > 1) {
        dispatch_full_tile<HeadDim, Active - 1>(count, state, queries, key, value, scale);
    }
}

template <int HeadDim, int QPW>
__device__ __forceinline__ unsigned guarded_tile_scores(float *acc, const uint32_t *valid,
                                                       unsigned active, const float *queries,
                                                       const __half *key) {
    const unsigned lane = threadIdx.x % 32;
    uint32_t warp_valid = 0;
#pragma unroll
    for (int i = 0; i < QPW; ++i) warp_valid = max(warp_valid, valid[i]);
#pragma unroll 1
    for (int chunk = 0; chunk < HeadDim / 8; ++chunk) {
        if (lane < warp_valid) {
            const Float8 k = load_half8(key + lane * HeadDim + (chunk ^ (lane & 7)) * 8);
#pragma unroll
            for (int i = 0; i < QPW; ++i) {
                if (i < active && lane < valid[i])
                    acc[i] = score_chunk(acc[i], queries + i * kWarps * HeadDim + chunk * 8, k);
            }
        }
    }
    return warp_valid;
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void guarded_tile_scores_softmax(
    QueryState<HeadDim> *state, const uint32_t *valid, unsigned active,
    const float *queries, const __half *key, float scale, float *probability,
    unsigned *warp_valid_out) {
    const unsigned lane = threadIdx.x % 32;
    float acc[QPW] = {};
    const unsigned warp_valid = guarded_tile_scores<HeadDim, QPW>(
        acc, valid, active, queries, key);
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        if (i < active)
            probability[i] = softmax_tile(state[i], acc[i], lane < valid[i], scale);
    }
    *warp_valid_out = warp_valid;
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void guarded_tile_values(
    QueryState<HeadDim> *state, const uint32_t *valid, unsigned active,
    const float *probability, const __half *value, unsigned warp_valid) {
    const unsigned lane = threadIdx.x % 32;
#pragma unroll 1
    for (int token = 0; token < 32; ++token) {
        if (token < warp_valid) {
            const Float8 v = load_value<HeadDim>(value + token * HeadDim, lane);
#pragma unroll
            for (int i = 0; i < QPW; ++i) {
                if (i < active && token < valid[i]) {
                    const float p = __shfl_sync(kFullWarp, probability[i], token);
                    accumulate_weight(state[i], p, v);
                }
            }
        }
    }
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void guarded_tile(QueryState<HeadDim> *state, const uint32_t *valid,
                                            unsigned active, const float *queries,
                                            const __half *key, const __half *value, float scale) {
    float probability[QPW];
    unsigned warp_valid;
    guarded_tile_scores_softmax<HeadDim, QPW>(state, valid, active, queries, key, scale,
                                              probability, &warp_valid);
    guarded_tile_values<HeadDim, QPW>(state, valid, active, probability, value, warp_valid);
}

__device__ __forceinline__ void copy_async(__half *destination, const __half *source, bool valid) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(source), "r"(valid ? 16 : 0) : "memory");
}

struct CacheView {
    const AttentionRowsSpan *spans;
    const uint32_t *indices;
    uint32_t count;
    uint32_t tokens;
    const AttentionRowsSpan *single;
};

__device__ __forceinline__ const AttentionRowsSpan &cache_span(const CacheView &view,
                                                               uint32_t token) {
    uint32_t low = 0;
    uint32_t high = view.count;
    while (low + 1 < high) {
        const uint32_t middle = low + (high - low) / 2;
        if (view.spans[view.indices[middle]].logical_start <= token) low = middle;
        else high = middle;
    }
    return view.spans[view.indices[low]];
}

__device__ __forceinline__ CacheView narrow_view(CacheView view, uint32_t first,
                                                  uint32_t end) {
    if (view.single != nullptr) return view;
    const auto &span = cache_span(view, min(first, view.tokens - 1));
    if (min(end, view.tokens) <= span.logical_start + span.mapped_tokens)
        view.single = &span;
    return view;
}

// One lane per warp searches the tile start. Straddling tiles leave single null.
__device__ __forceinline__ CacheView tile_view(CacheView view, uint32_t tile) {
    if (view.single != nullptr) return view;
    unsigned long long address = 0;
    if ((threadIdx.x & 31) == 0) {
        const uint32_t first = tile * 32;
        const auto &span = cache_span(view, min(first, view.tokens - 1));
        if (min(first + 32, view.tokens) <= span.logical_start + span.mapped_tokens)
            address = reinterpret_cast<unsigned long long>(&span);
    }
    address = __shfl_sync(kFullWarp, address, 0);
    if (address != 0)
        view.single = reinterpret_cast<const AttentionRowsSpan *>(address);
    return view;
}

// A tile crossing a span boundary resolves each token once per producer warp.
template <int Width>
__device__ __forceinline__ const AttentionRowsSpan &token_span(const CacheView &view,
                                                               uint32_t token) {
    if (view.single != nullptr) return *view.single;
    unsigned long long address = 0;
    if (threadIdx.x % Width == 0)
        address = reinterpret_cast<unsigned long long>(&cache_span(view, token));
    address = __shfl_sync(kFullWarp, address, 0, Width);
    return *reinterpret_cast<const AttentionRowsSpan *>(address);
}

// view is the tile_view result. Straddling tiles keep per-token lookup.
template <int HeadDim, bool LoadKey = true, bool LoadValue = true>
__device__ __forceinline__ void load_tile(__half *stage, const CacheView &view,
                                         uint32_t kv_head, uint32_t tile) {
    constexpr unsigned chunks = HeadDim / 8;
    constexpr unsigned tile_elements = 32 * HeadDim;
#pragma unroll
    for (unsigned index = threadIdx.x; index < 32 * chunks; index += kWarps * 32) {
        const unsigned token = index / chunks;
        const unsigned chunk = index % chunks;
        const uint32_t logical = tile * 32 + token;
        const bool valid = logical < view.tokens;
        const auto &span = token_span<chunks>(view, valid ? logical : 0);
        const uint32_t local = valid ? logical - span.logical_start : 0;
        // A zero-fill copy still receives an address within the allocation.
        const size_t source = valid ? (size_t(kv_head) * span.capacity_tokens + local) * HeadDim + chunk * 8 : 0;
        if constexpr (LoadKey)
            copy_async(stage + token * HeadDim + (chunk ^ (token & 7)) * 8, span.key + source, valid);
        if constexpr (LoadValue)
            copy_async(stage + tile_elements + index * 8, span.value + source, valid);
    }
}

// L2 prefetch extends the shared-memory pipeline without more shared memory.
template <int HeadDim>
__device__ __forceinline__ void prefetch_tile(const CacheView &view, uint32_t kv_head, uint32_t tile) {
    constexpr unsigned lines_per_token = HeadDim * sizeof(__half) / 128;
    for (unsigned index = threadIdx.x; index < 32 * lines_per_token; index += kWarps * 32) {
        const uint32_t logical = tile * 32 + index / lines_per_token;
        if (logical >= view.tokens) continue;
        const auto &span = view.single != nullptr ? *view.single : cache_span(view, logical);
        const uint32_t local = logical - span.logical_start;
        const size_t offset = (size_t(kv_head) * span.capacity_tokens + local) * HeadDim +
                              (index % lines_per_token) * 64;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(span.key + offset));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(span.value + offset));
    }
}

__device__ __forceinline__ bool row_valid(const AttentionRowsArgs &args, uint32_t row) {
    const uint32_t position = *args.positions[row];
    const bool valid = position < args.view_tokens[row];
    if (!valid && threadIdx.x == 0 && args.span_error != nullptr)
        record_span_error(args.span_error, position, 0, args.view_tokens[row], 0);
    return valid;
}

template <int HeadDim, int QPW>
__device__ __forceinline__ uint32_t initialize_partial_state(
    QueryState<HeadDim> *state, uint32_t *visible, const CacheView &view,
    const AttentionRowsArgs &args, const AttentionRowsWork &work, unsigned warp,
    unsigned query_count) {
    uint32_t full_visible = view.tokens;
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const unsigned j = warp + i * kWarps;
        clear_state(state[i]);
        visible[i] = 0;
        if (j < query_count) {
            const uint32_t row = work.first_row + j / 4;
            const uint32_t position = *args.positions[row];
            if (position < args.view_tokens[row])
                visible[i] = position + 1;
            full_visible = min(full_visible, visible[i]);
        }
    }
    return full_visible;
}

template <int HeadDim>
__device__ __forceinline__ void prefetch_partial_tile(__half *stages,
                                                      const CacheView &view,
                                                      const AttentionRowsWork &work,
                                                      uint32_t future) {
    constexpr int stage_elements = 2 * 32 * HeadDim;
    if (future < work.tile_count) {
        const uint32_t tile = work.first_tile + future;
        load_tile<HeadDim>(stages + (future % kStages) * stage_elements,
                           tile_view(view, tile), work.kv_head, tile);
    }
    if (future + kPrefetchDistance < work.tile_count) {
        const uint32_t tile = work.first_tile + future + kPrefetchDistance;
        prefetch_tile<HeadDim>(tile_view(view, tile), work.kv_head, tile);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void compute_partial_tile(
    const AttentionRowsWork &work, QueryState<HeadDim> *state, uint32_t *visible,
    const float *queries, const __half *key, const __half *value, unsigned active,
    uint32_t full_tiles, uint32_t tile, float scale) {
    if (active != 0) {
        if (work.first_tile + tile < full_tiles) {
            dispatch_full_tile<HeadDim, QPW>(active, state, queries, key, value, scale);
        } else {
            const uint32_t first_token = (work.first_tile + tile) * 32;
            uint32_t valid[QPW];
#pragma unroll
            for (int i = 0; i < QPW; ++i)
                valid[i] = visible[i] > first_token ? min(32u, visible[i] - first_token) : 0;
            guarded_tile<HeadDim, QPW>(state, valid, active, queries, key, value, scale);
        }
    }
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void compute_partial_scores(
    const AttentionRowsWork &work, QueryState<HeadDim> *state, uint32_t *visible,
    const float *queries, const __half *key, unsigned active, uint32_t full_tiles,
    uint32_t tile, float scale, float *probability, uint32_t *valid,
    unsigned *warp_valid) {
    *warp_valid = 0;
    if (active != 0) {
        if (work.first_tile + tile < full_tiles) {
            dispatch_full_tile_scores_softmax<HeadDim, QPW>(
                active, state, queries, key, probability, scale);
        } else {
            const uint32_t first_token = (work.first_tile + tile) * 32;
#pragma unroll
            for (int i = 0; i < QPW; ++i)
                valid[i] = visible[i] > first_token ? min(32u, visible[i] - first_token) : 0;
            guarded_tile_scores_softmax<HeadDim, QPW>(
                state, valid, active, queries, key, scale, probability, warp_valid);
        }
    }
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void compute_partial_values(
    const AttentionRowsWork &work, QueryState<HeadDim> *state, const uint32_t *valid,
    const float *probability, const __half *value, unsigned active, uint32_t full_tiles,
    uint32_t tile, unsigned warp_valid) {
    if (active != 0) {
        if (work.first_tile + tile < full_tiles) {
            dispatch_full_tile_values<HeadDim, QPW>(active, state, probability, value);
        } else {
            guarded_tile_values<HeadDim, QPW>(
                state, valid, active, probability, value, warp_valid);
        }
    }
}

template <int HeadDim, int QPW, bool UseSharedTree>
__device__ __forceinline__ void process_partial_tiles(
    const AttentionRowsArgs &args, const AttentionRowsWork &work,
    QueryState<HeadDim> (&state)[QPW], uint32_t *visible,
    __half *stages, const CacheView &view, const float *queries, unsigned active,
    unsigned warp, uint32_t full_tiles, float scale,
    const SharedTree<HeadDim> *scratch) {
    constexpr int stage_elements = 2 * 32 * HeadDim;
    QueryState<HeadDim> stack[QPW >= 3 ? 2 : 4][QPW];
    for (uint32_t tile = 0; tile < work.tile_count; ++tile) {
        if (tile % kAttentionRowsMinSplitTiles == 0) {
#pragma unroll
            for (int i = 0; i < QPW; ++i) clear_state(state[i]);
        }
        const uint32_t future = tile + kStages - 1;
        prefetch_partial_tile<HeadDim>(stages, view, work, future);
        asm volatile("cp.async.wait_group %0;" :: "n"(kStages - 1) : "memory");
        __syncthreads();
        const __half *key = stages + (tile % kStages) * stage_elements;
        const __half *value = key + 32 * HeadDim;
        compute_partial_tile<HeadDim, QPW>(work, state, visible, queries + warp * HeadDim,
                                          key, value, active, full_tiles, tile, scale);
        if ((tile + 1) % kAttentionRowsMinSplitTiles == 0)
            finish_chunk<UseSharedTree>(state, stack, tile / kAttentionRowsMinSplitTiles,
                                        args, work, warp, active, scratch);
        // Every consumer finishes before a producer reuses this stage.
        __syncthreads();
    }
}

// Shared-tree work uses one KV tile. QK and softmax overlap the current V copy;
// PV overlaps the next K copy before the next iteration starts the next V copy.
template <int HeadDim, int QPW, bool UseSharedTree>
__device__ __forceinline__ void process_partial_tiles_phased(
    const AttentionRowsArgs &args, const AttentionRowsWork &work,
    QueryState<HeadDim> (&state)[QPW], uint32_t *visible,
    __half *stage, const CacheView &view, const float *queries, unsigned active,
    unsigned warp, uint32_t full_tiles, float scale,
    const SharedTree<HeadDim> *scratch) {
    QueryState<HeadDim> stack[QPW >= 3 ? 2 : 4][QPW];
    float probability[QPW];
    uint32_t valid[QPW];
    if (work.tile_count == 0) return;
    CacheView current = tile_view(view, work.first_tile);
    load_tile<HeadDim, true, false>(stage, current, work.kv_head, work.first_tile);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (uint32_t tile = 0; tile < work.tile_count; ++tile) {
        if (tile % kAttentionRowsMinSplitTiles == 0) {
#pragma unroll
            for (int i = 0; i < QPW; ++i) clear_state(state[i]);
        }
        load_tile<HeadDim, false, true>(stage, current, work.kv_head,
                                        work.first_tile + tile);
        asm volatile("cp.async.commit_group;" ::: "memory");
        unsigned warp_valid = 0;
        compute_partial_scores<HeadDim, QPW>(
            work, state, visible, queries + warp * HeadDim, stage, active,
            full_tiles, tile, scale, probability, valid, &warp_valid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tile + 1 < work.tile_count) {
            current = tile_view(view, work.first_tile + tile + 1);
            load_tile<HeadDim, true, false>(stage, current, work.kv_head,
                                            work.first_tile + tile + 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        compute_partial_values<HeadDim, QPW>(
            work, state, valid, probability, stage + 32 * HeadDim, active,
            full_tiles, tile, warp_valid);
        if ((tile + 1) % kAttentionRowsMinSplitTiles == 0)
            finish_chunk<UseSharedTree>(state, stack, tile / kAttentionRowsMinSplitTiles,
                                        args, work, warp, active, scratch);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
}

__device__ __forceinline__ CacheView row_view(const AttentionRowsArgs &args, uint32_t row) {
    uint32_t offset = 0;
    for (uint32_t previous = 0; previous < row; ++previous) offset += args.span_counts[previous];
    return {args.spans, args.views + offset,
            args.span_counts[row], args.view_tokens[row], nullptr};
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void mixed_tile(const AttentionRowsArgs &args,
    const AttentionRowsWork &work, QueryState<HeadDim> *state, const uint32_t *visible,
    __half *stage, const float *queries, unsigned active, unsigned warp,
    uint32_t tile, uint32_t row, bool shared, float scale) {
    const CacheView view = row_view(args, row);
    load_tile<HeadDim>(stage, tile_view(view, tile), work.kv_head, tile);
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    uint32_t valid[QPW];
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const bool selected = shared || work.first_row + (warp + i * kWarps) / 4 == row;
        valid[i] = selected && visible[i] > tile * 32 ? min(32u, visible[i] - tile * 32) : 0;
    }
    guarded_tile<HeadDim, QPW>(state, valid, active, queries + warp * HeadDim,
                               stage, stage + 32 * HeadDim, scale);
    __syncthreads();
}

// The one chunk crossing shared_tokens retains a single state per query.
// Whole shared tiles load once; the boundary tile and private tiles load per row.
template <int HeadDim, int QPW>
__device__ __forceinline__ void process_mixed_chunk(const AttentionRowsArgs &args,
    const AttentionRowsWork &work, QueryState<HeadDim> *state, const uint32_t *visible,
    __half *stage, const float *queries, unsigned active, unsigned warp, float scale) {
    for (uint32_t tile = work.first_tile; tile < work.first_tile + work.tile_count; ++tile) {
        const bool shared = (tile + 1) * 32 <= args.shared_tokens;
        const uint32_t rows = shared ? 1 : work.row_count;
        for (uint32_t row = work.first_row; row < work.first_row + rows; ++row)
            mixed_tile<HeadDim, QPW>(args, work, state, visible, stage, queries,
                                     active, warp, tile, row, shared, scale);
    }
}

template <int HeadDim, int QPW>
__device__ __forceinline__ void store_partial_results(
    const AttentionRowsArgs &args, const AttentionRowsWork &work,
    QueryState<HeadDim> *state, unsigned warp, unsigned lane, unsigned query_count) {
    constexpr int dims_per_lane = HeadDim / 32;
#pragma unroll
    for (int i = 0; i < QPW; ++i) {
        const unsigned j = warp + i * kWarps;
        if (j < query_count) {
            const size_t head = size_t(work.first_row + j / 4) * args.heads + work.kv_head * 4 + j % 4;
            const size_t partial = head * args.split_capacity + work.split;
            if (!row_valid(args, work.first_row + j / 4)) {
                state[i].maximum = CUDART_NAN_F;
                state[i].sum = CUDART_NAN_F;
#pragma unroll
                for (int e = 0; e < dims_per_lane; ++e) state[i].output[e] = CUDART_NAN_F;
            }
            if (lane == 0) {
                args.partial_max[partial] = state[i].maximum;
                args.partial_sum[partial] = state[i].sum;
            }
#pragma unroll
            for (int e = 0; e < dims_per_lane; ++e)
                args.partial_output[partial * HeadDim + lane * dims_per_lane + e] = state[i].output[e];
        }
    }
}

__device__ __forceinline__ bool partial_work_valid(
    const AttentionRowsArgs &args, const AttentionRowsWork &work) {
    bool any_valid = false;
    for (uint32_t row = work.first_row; row < work.first_row + work.row_count; ++row)
        any_valid |= row_valid(args, row);
    return any_valid;
}

template <int HeadDim>
__device__ __forceinline__ void load_partial_queries(
    const AttentionRowsArgs &args, const AttentionRowsWork &work,
    float *queries, unsigned query_count) {
    for (unsigned index = threadIdx.x; index < query_count * (HeadDim / 4);
         index += kWarps * 32) {
        const unsigned j = index / (HeadDim / 4);
        const unsigned d = (index % (HeadDim / 4)) * 4;
        const size_t head = size_t(work.first_row + j / 4) * args.heads + work.kv_head * 4 + j % 4;
        *reinterpret_cast<float4 *>(queries + j * HeadDim + d) =
            *reinterpret_cast<const float4 *>(args.query + head * HeadDim + d);
    }
}

template <int HeadDim, bool UseSharedTree>
__device__ __forceinline__ const SharedTree<HeadDim> *partial_scratch(
    __half *stages, SharedTree<HeadDim> &tree) {
    if constexpr (UseSharedTree) {
        constexpr int stage_elements = 2 * 32 * HeadDim;
        tree.storage = reinterpret_cast<float *>(stages + kPhasedStages * stage_elements);
        return &tree;
    }
    return nullptr;
}

template <int HeadDim, int QPW, bool UseSharedTree>
__device__ __forceinline__ void process_partial_work(
    const AttentionRowsArgs &args, const AttentionRowsWork &work,
    QueryState<HeadDim> (&state)[QPW], uint32_t *visible,
    __half *stages, const CacheView &view, const float *queries, unsigned active,
    unsigned warp, uint32_t full_tiles, float scale, bool mixed,
    const SharedTree<HeadDim> *scratch) {
    if (mixed) {
        process_mixed_chunk<HeadDim, QPW>(args, work, state, visible, stages,
                                          queries, active, warp, scale);
    } else if constexpr (UseSharedTree) {
        process_partial_tiles_phased<HeadDim, QPW, UseSharedTree>(
            args, work, state, visible, stages, view, queries, active, warp, full_tiles, scale,
            scratch);
    } else {
        constexpr int stage_elements = 2 * 32 * HeadDim;
        // Empty groups keep wait_group's distance fixed while the pipeline drains.
#pragma unroll
        for (int stage = 0; stage < kStages - 1; ++stage) {
            if (stage < work.tile_count) {
                const uint32_t tile = work.first_tile + stage;
                load_tile<HeadDim>(stages + stage * stage_elements, tile_view(view, tile),
                                   work.kv_head, tile);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        process_partial_tiles<HeadDim, QPW, UseSharedTree>(
            args, work, state, visible, stages, view, queries, active, warp, full_tiles, scale,
            scratch);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
}

template <int HeadDim, int QPW, bool UseSharedTree>
__global__ __launch_bounds__(kWarps * 32)
void partial_kernel(AttentionRowsArgs args, float scale) {
    static_assert(HeadDim == 256 || HeadDim == 128);
    extern __shared__ __align__(16) unsigned char storage[];
    float *queries = reinterpret_cast<float *>(storage);
    AttentionRowsWork work = args.work[blockIdx.x];
    if (!partial_work_valid(args, work)) work.tile_count = 0;
    const CacheView raw_view = row_view(args, work.first_row);
    const CacheView view = narrow_view(raw_view, work.first_tile * 32,
                                      (work.first_tile + work.tile_count) * 32);
    const unsigned warp = threadIdx.x / 32;
    const unsigned query_count = work.row_count * 4;
    const unsigned active = warp < query_count ? (query_count - warp + kWarps - 1) / kWarps : 0;
    __half *stages = reinterpret_cast<__half *>(queries + query_count * HeadDim);
    load_partial_queries<HeadDim>(args, work, queries, query_count);
    QueryState<HeadDim> state[QPW];
    uint32_t visible[QPW];
    SharedTree<HeadDim> tree{nullptr, query_count};
    const SharedTree<HeadDim> *scratch = partial_scratch<HeadDim, UseSharedTree>(
        stages, tree);
    const uint32_t full_visible = initialize_partial_state<HeadDim, QPW>(
        state, visible, view, args, work, warp, query_count);
    const uint32_t full_tiles = full_visible / 32;
    const bool mixed = work.row_count > 1 &&
        (work.first_tile + work.tile_count) * 32 > args.shared_tokens;
    process_partial_work<HeadDim, QPW, UseSharedTree>(
        args, work, state, visible, stages, view, queries, active, warp, full_tiles, scale,
        mixed, scratch);
    store_partial_results<HeadDim, QPW>(args, work, state, warp, threadIdx.x % 32,
                                       query_count);
}

template <int HeadDim>
__global__ __launch_bounds__(HeadDim)
void combine_kernel(AttentionRowsArgs args) {
    const size_t head = size_t(blockIdx.y) * args.heads + blockIdx.x;
    if (!row_valid(args, blockIdx.y)) {
        args.output[head * HeadDim + threadIdx.x] = CUDART_NAN_F;
        return;
    }
    const size_t base = head * args.split_capacity;
    const uint32_t count = args.split_count[blockIdx.y];
    QueryState<32> stack[25];
    uint32_t occupied = 0;
    for (uint32_t split = 0; split < count; ++split) {
        QueryState<32> state{args.partial_max[base + split], args.partial_sum[base + split],
                            {args.partial_output[(base + split) * HeadDim + threadIdx.x]}};
        unsigned level = __ffs(args.split_chunks[blockIdx.y * args.split_capacity + split]) - 1;
        while ((occupied & (1u << level)) != 0) {
            merge_state(stack[level], state);
            state = stack[level];
            occupied ^= 1u << level++;
        }
        stack[level] = state;
        occupied |= 1u << level;
    }
    QueryState<32> state;
    clear_state(state);
    // The incomplete right edge is padded with exact empty subtrees.
    while (occupied != 0) {
        const unsigned level = __ffs(occupied) - 1;
        merge_state(stack[level], state);
        state = stack[level];
        occupied ^= 1u << level;
    }
    args.output[head * HeadDim + threadIdx.x] = state.sum == 0.0f ? CUDART_NAN_F :
        __fdiv_rn(state.output[0], state.sum);
}

constexpr size_t kAttentionRowsSharedMemoryBudget = 99 * 1024;

template <int HeadDim>
constexpr size_t base_shared_bytes(uint32_t rows) {
    const size_t query_count = size_t(rows) * 4;
    return query_count * HeadDim * sizeof(float) + kStages * 2 * 32 * HeadDim * sizeof(__half);
}

template <int HeadDim>
constexpr size_t phased_base_shared_bytes(uint32_t rows) {
    const size_t query_count = size_t(rows) * 4;
    return query_count * HeadDim * sizeof(float) +
           kPhasedStages * 2 * 32 * HeadDim * sizeof(__half);
}

template <int HeadDim>
constexpr size_t shared_tree_bytes(uint32_t rows) {
    const size_t query_count = size_t(rows) * 4;
    const size_t output = size_t(2) * query_count * HeadDim * sizeof(float);
    const size_t metadata = size_t(2) * query_count * 2 * sizeof(float);
    return output + metadata;
}

template <int dim, int QPW, bool UseSharedTree>
inline cudaError_t launch_partial_variant(const AttentionRowsArgs &args, cudaStream_t stream,
                                          float scale) {
    // A mixed grid reserves its largest work item's shared memory for every CTA.
    const size_t base_bytes = UseSharedTree ? phased_base_shared_bytes<dim>(args.rows) :
                              base_shared_bytes<dim>(args.rows);
    const size_t shared_bytes = base_bytes +
        (UseSharedTree ? shared_tree_bytes<dim>(args.rows) : 0);
    const auto kernel = partial_kernel<dim, QPW, UseSharedTree>;
    if (shared_bytes > 48 * 1024) {
        const cudaError_t error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                      static_cast<int>(shared_bytes));
        if (error != cudaSuccess) return error;
    }
    kernel<<<args.work_count, kWarps * 32, shared_bytes, stream>>>(args, scale);
    return cudaGetLastError();
}

template <int dim, int QPW>
inline cudaError_t launch_partial(const AttentionRowsArgs &args, cudaStream_t stream, float scale) {
    if constexpr (QPW >= 3) {
        if (phased_base_shared_bytes<dim>(args.rows) + shared_tree_bytes<dim>(args.rows) <=
            kAttentionRowsSharedMemoryBudget)
            return launch_partial_variant<dim, QPW, true>(args, stream, scale);
    }
    return launch_partial_variant<dim, QPW, false>(args, stream, scale);
}

template <int dim, int QPW = 1>
inline cudaError_t dispatch_partial(const AttentionRowsArgs &args, cudaStream_t stream, float scale) {
    if constexpr (QPW < (kAttentionRowsMaxRows * 4 / kWarps)) {
        if (args.rows * 4 > QPW * kWarps)
            return dispatch_partial<dim, QPW + 1>(args, stream, scale);
    }
    return launch_partial<dim, QPW>(args, stream, scale);
}
}

template <int HeadDim>
inline int attention_rows_launch_dim(const AttentionRowsArgs &args, cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(float(HeadDim));
    const cudaError_t error = attention_rows_detail::dispatch_partial<HeadDim>(args, stream, scale);
    if (error != cudaSuccess) return static_cast<int>(error);
    attention_rows_detail::combine_kernel<HeadDim>
        <<<dim3(args.heads, args.rows), HeadDim, 0, stream>>>(args);
    return static_cast<int>(cudaGetLastError());
}

// Output r is causal attention over its ordered, gap-free span view through
// positions[r]. Arithmetic per (row, head) depends only on the visible KV values,
// position, and query. Logical tiles and a fixed binary tree ignore span boundaries,
// reservation capacity, batch composition, and shared_tokens.
// Returns a cudaError_t value as int.
inline int attention_rows_launch(const AttentionRowsArgs &args, cudaStream_t stream) {
    if (args.rows == 0 || args.rows > kAttentionRowsMaxRows || args.work_count == 0 ||
        args.heads != args.kv_heads * kAttentionRowsGroup || args.kv_heads == 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (args.head_dim == 256) return attention_rows_launch_dim<256>(args, stream);
    if (args.head_dim == 128) return attention_rows_launch_dim<128>(args, stream);
    return static_cast<int>(cudaErrorInvalidValue);
}

extern "C" int ie_attention_rows_f16(const AttentionRowsArgs *args, void *stream) {
    return attention_rows_launch(*args, static_cast<cudaStream_t>(stream));
}

struct AttentionRowsAppendArgs {
    const float *key;
    const float *value;
    const KvSpanDescriptor *targets;
    const uint32_t *const *positions;
    const uint32_t *status;
    uint32_t *span_error;
    size_t rows;
    size_t kv_heads;
    size_t head_dim;
};

__device__ void attention_rows_append_validate(const AttentionRowsAppendArgs &args) {
    // One thread publishes the first invalid row, so error fields cannot interleave.
    for (size_t row = 0; row < args.rows; ++row) {
        const KvSpanDescriptor &span = args.targets[row];
        const size_t position = *args.positions[row];
        if (position < span.logical_start ||
            position - span.logical_start >= span.capacity_tokens) {
            record_span_error(args.span_error, position, span.logical_start,
                              span.logical_start + span.capacity_tokens, 1);
            return;
        }
    }
}

__global__ void attention_rows_append_kernel(AttentionRowsAppendArgs args) {
    if (args.status != nullptr && *args.status != 0) {
        return;
    }
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t width = args.kv_heads * args.head_dim;
    if (index >= args.rows * width) {
        return;
    }
    if (index == 0) {
        attention_rows_append_validate(args);
    }
    const size_t row = index / width;
    const size_t element = index % width;
    const KvSpanDescriptor &span = args.targets[row];
    const size_t position = *args.positions[row];
    if (position < span.logical_start ||
        position - span.logical_start >= span.capacity_tokens) {
        return;
    }
    const size_t cache_index = span_cache_index(
        span, element / args.head_dim, args.head_dim, position, element % args.head_dim);
    static_cast<__half *>(const_cast<void *>(span.key))[cache_index] =
        __float2half_rn(args.key[index]);
    static_cast<__half *>(const_cast<void *>(span.value))[cache_index] =
        __float2half_rn(args.value[index]);
}

extern "C" int ie_attention_rows_append_f16(
    const AttentionRowsAppendArgs *args, void *stream) {
    const size_t elements = args->rows * args->kv_heads * args->head_dim;
    const unsigned blocks = static_cast<unsigned>((elements + 255) / 256);
    attention_rows_append_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(*args);
    return static_cast<int>(cudaGetLastError());
}
