#define RECURRENT_ROWS_MAX_WIDTH 4
#define RECURRENT_ROWS_MAX_KEY_DIM 128
#define RECURRENT_SCAN_COLUMNS 32

// Workspace regions follow the host layout in `backend/rows.rs`: convolved
// rows, decay, beta, query scales, then key scales, each row-major.
inline uint recurrent_rows_channels(constant DispatchArgs &args) {
    return 2 * args.table_rows + args.n_head * args.columns;
}

inline ulong recurrent_rows_decay(constant DispatchArgs &args) {
    return ulong(args.rows) * recurrent_rows_channels(args);
}

inline ulong recurrent_rows_beta(constant DispatchArgs &args) {
    return recurrent_rows_decay(args) + ulong(args.rows) * args.n_head;
}

inline ulong recurrent_rows_query_scale(constant DispatchArgs &args) {
    return recurrent_rows_beta(args) + ulong(args.rows) * args.n_head;
}

inline ulong recurrent_rows_key_scale(constant DispatchArgs &args) {
    return recurrent_rows_query_scale(args) + ulong(args.rows) * args.n_head_kv;
}

// Each value repeats `leone_recurrent_gates` for one row and grouped value
// head. The gate checks imply the delta checks: finite inputs with a
// nonpositive `negative_exp_a` give a nonpositive or NaN log decay and a beta
// in [0, 1], so the delta flags never add an error.
kernel void leone_recurrent_gate_rows(
    device const float *alpha [[buffer(1)]],
    device const float *beta [[buffer(3)]],
    device atomic_uint *status [[buffer(8)]],
    device const float *negative_exp_a [[buffer(9)]],
    device const float *dt_bias [[buffer(10)]],
    device float *workspace [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= args.rows * args.n_head) {
        return;
    }
    uint stored = hybrid_stored_head(gid % args.n_head, args);
    device const float *row_alpha = alpha + ulong(gid / args.n_head) * args.n_head;
    device const float *row_beta = beta + ulong(gid / args.n_head) * args.n_head;
    hybrid_validate_gates(row_alpha, row_beta, negative_exp_a, dt_bias, status, stored);
    float log_decay = negative_exp_a[stored] * hybrid_softplus(row_alpha[stored] + dt_bias[stored]);
    workspace[recurrent_rows_decay(args) + gid] = exp(log_decay);
    workspace[recurrent_rows_beta(args) + gid] = hybrid_sigmoid(row_beta[stored]);
}

// One thread carries one channel's window through the sequence rows in token
// order. Each row repeats the arithmetic of `leone_causal_conv`.
kernel void leone_recurrent_conv_rows(
    device const float *qkv [[buffer(1)]],
    device const float *weights [[buffer(3)]],
    device float *slab [[buffer(4)]],
    device atomic_uint *status [[buffer(8)]],
    device float *workspace [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint channels = recurrent_rows_channels(args);
    if (gid >= channels || hybrid_pending(status)) {
        return;
    }
    uint width = args.recurrent_width;
    device float *window = slab + args.recurrent_window_offset + ulong(gid) * width;
    device const float *taps = weights + ulong(gid) * width;
    float history[RECURRENT_ROWS_MAX_WIDTH];
    for (uint tap = 0; tap < width; ++tap) {
        history[tap] = window[tap];
    }
    for (uint token = 0; token < args.tokens; ++token) {
        ulong index = ulong(args.recurrent_first_row + token) * channels + gid;
        for (uint tap = 0; tap + 1 < width; ++tap) {
            history[tap] = history[tap + 1];
        }
        history[width - 1] = qkv[index];
        float sum = 0.0f;
        for (uint tap = 0; tap < width; ++tap) {
            sum += history[tap] * taps[tap];
        }
        workspace[index] = sum / (1.0f + exp(-sum));
    }
    for (uint tap = 0; tap < width; ++tap) {
        window[tap] = history[tap];
    }
}

// Thread 2 * (row * key_heads + head) + part scales the query (part 0) or key
// (part 1) as `leone_gated_delta` does.
kernel void leone_recurrent_norm_rows(
    device float *workspace [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 2 * args.rows * args.n_head_kv) {
        return;
    }
    uint pair = gid / 2;
    uint part = gid % 2;
    uint row = pair / args.n_head_kv;
    uint head = pair % args.n_head_kv;
    device const float *values = workspace + ulong(row) * recurrent_rows_channels(args)
        + part * args.table_rows + head * args.head_dim;
    float inverse = hybrid_l2_inverse(values, args.head_dim);
    if (part == 0) {
        workspace[recurrent_rows_query_scale(args) + pair] = inverse / sqrt(float(args.head_dim));
    } else {
        workspace[recurrent_rows_key_scale(args) + pair] = inverse;
    }
}

inline void recurrent_scan_stage_qk(
    device const float *workspace,
    constant DispatchArgs &args,
    threadgroup float *queries,
    threadgroup float *keys,
    ulong row,
    uint key_head,
    uint lane
) {
    ulong scale = row * args.n_head_kv + key_head;
    float query_scale = workspace[recurrent_rows_query_scale(args) + scale];
    float key_scale = workspace[recurrent_rows_key_scale(args) + scale];
    device const float *query = workspace + row * recurrent_rows_channels(args) + key_head * args.head_dim;
    for (uint index = lane; index < args.head_dim; index += RECURRENT_SCAN_COLUMNS) {
        queries[index] = query[index] * query_scale;
        keys[index] = query[args.table_rows + index] * key_scale;
    }
}

// Repeats `hybrid_decay_predict` and `hybrid_delta_update` for one column,
// with the column of the state held in threadgroup memory.
inline float recurrent_scan_column(
    threadgroup float *state,
    threadgroup const float *queries,
    threadgroup const float *keys,
    uint key_dim,
    uint lane,
    float value,
    float decay,
    float beta
) {
    float predicted = 0.0f;
    for (uint row = 0; row < key_dim; ++row) {
        uint index = row * RECURRENT_SCAN_COLUMNS + lane;
        state[index] = state[index] * decay;
        predicted += state[index] * keys[row];
    }
    float correction = (value - predicted) * beta;
    float output = 0.0f;
    for (uint row = 0; row < key_dim; ++row) {
        uint index = row * RECURRENT_SCAN_COLUMNS + lane;
        state[index] += keys[row] * correction;
        output += state[index] * queries[row];
    }
    return output;
}

// Repeats `recurrent_scan_column` with the column held in registers.
inline float recurrent_scan_registers(
    thread float *state,
    threadgroup const float *queries,
    threadgroup const float *keys,
    float value,
    float decay,
    float beta
) {
    float predicted = 0.0f;
    for (uint row = 0; row < RECURRENT_ROWS_MAX_KEY_DIM; ++row) {
        state[row] = state[row] * decay;
        predicted += state[row] * keys[row];
    }
    float correction = (value - predicted) * beta;
    float output = 0.0f;
    for (uint row = 0; row < RECURRENT_ROWS_MAX_KEY_DIM; ++row) {
        state[row] += keys[row] * correction;
        output += state[row] * queries[row];
    }
    return output;
}

// Matches `leone_recurrent_scan_rows` bit for bit when key_dim equals
// RECURRENT_ROWS_MAX_KEY_DIM, the only shape the host dispatches it for.
[[max_total_threads_per_threadgroup(RECURRENT_SCAN_COLUMNS)]]
kernel void leone_recurrent_scan_rows_registers(
    device float *output [[buffer(2)]],
    device float *slab [[buffer(4)]],
    device atomic_uint *status [[buffer(8)]],
    device const float *workspace [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float queries[RECURRENT_ROWS_MAX_KEY_DIM];
    threadgroup float keys[RECURRENT_ROWS_MAX_KEY_DIM];
    threadgroup uint pending;
    uint lane = gid % RECURRENT_SCAN_COLUMNS;
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    uint slices = (args.columns + RECURRENT_SCAN_COLUMNS - 1) / RECURRENT_SCAN_COLUMNS;
    uint head = group / slices;
    uint column = (group % slices) * RECURRENT_SCAN_COLUMNS + lane;
    bool active = column < args.columns;
    uint key_head = head / (args.n_head / args.n_head_kv);
    uint stored = hybrid_stored_head(head, args);
    uint channels = recurrent_rows_channels(args);
    ulong value_elements = ulong(args.n_head) * args.columns;
    device float *matrix = slab + args.recurrent_matrix_offset + ulong(head) * args.head_dim * args.columns;
    float state[RECURRENT_ROWS_MAX_KEY_DIM];
    for (uint row = 0; row < RECURRENT_ROWS_MAX_KEY_DIM; ++row) {
        state[row] = active ? matrix[ulong(row) * args.columns + column] : 0.0f;
    }
    for (uint token = 0; token < args.tokens; ++token) {
        ulong row = args.recurrent_first_row + token;
        recurrent_scan_stage_qk(workspace, args, queries, keys, row, key_head, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            ulong gate = row * args.n_head + head;
            float value = workspace[row * channels + 2 * args.table_rows + stored * args.columns + column];
            output[row * value_elements + stored * args.columns + column] = recurrent_scan_registers(
                state, queries, keys, value,
                workspace[recurrent_rows_decay(args) + gate], workspace[recurrent_rows_beta(args) + gate]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint row = 0; row < RECURRENT_ROWS_MAX_KEY_DIM; ++row) {
            matrix[ulong(row) * args.columns + column] = state[row];
        }
    }
}

// Threadgroup (head, slice) owns value columns [32 * slice, 32 * slice + 32)
// of one grouped value head and scans the sequence rows in token order.
[[max_total_threads_per_threadgroup(RECURRENT_SCAN_COLUMNS)]]
kernel void leone_recurrent_scan_rows(
    device float *output [[buffer(2)]],
    device float *slab [[buffer(4)]],
    device atomic_uint *status [[buffer(8)]],
    device const float *workspace [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float state[RECURRENT_ROWS_MAX_KEY_DIM * RECURRENT_SCAN_COLUMNS];
    threadgroup float queries[RECURRENT_ROWS_MAX_KEY_DIM];
    threadgroup float keys[RECURRENT_ROWS_MAX_KEY_DIM];
    threadgroup uint pending;
    uint lane = gid % RECURRENT_SCAN_COLUMNS;
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    uint slices = (args.columns + RECURRENT_SCAN_COLUMNS - 1) / RECURRENT_SCAN_COLUMNS;
    uint head = group / slices;
    uint column = (group % slices) * RECURRENT_SCAN_COLUMNS + lane;
    bool active = column < args.columns;
    uint key_head = head / (args.n_head / args.n_head_kv);
    uint stored = hybrid_stored_head(head, args);
    uint channels = recurrent_rows_channels(args);
    ulong value_elements = ulong(args.n_head) * args.columns;
    device float *matrix = slab + args.recurrent_matrix_offset + ulong(head) * args.head_dim * args.columns;
    for (uint row = 0; row < args.head_dim; ++row) {
        state[row * RECURRENT_SCAN_COLUMNS + lane] = active ? matrix[ulong(row) * args.columns + column] : 0.0f;
    }
    for (uint token = 0; token < args.tokens; ++token) {
        ulong row = args.recurrent_first_row + token;
        recurrent_scan_stage_qk(workspace, args, queries, keys, row, key_head, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            ulong gate = row * args.n_head + head;
            float value = workspace[row * channels + 2 * args.table_rows + stored * args.columns + column];
            output[row * value_elements + stored * args.columns + column] = recurrent_scan_column(
                state, queries, keys, args.head_dim, lane, value,
                workspace[recurrent_rows_decay(args) + gate], workspace[recurrent_rows_beta(args) + gate]);
        }
        // Every lane finishes this row before the next row overwrites q and k.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint row = 0; row < args.head_dim; ++row) {
            matrix[ulong(row) * args.columns + column] = state[row * RECURRENT_SCAN_COLUMNS + lane];
        }
    }
}

#define ATTENTION_ROWS_TOKENS 8
#define ATTENTION_ROWS_KEYS 16
#define ATTENTION_ROWS_MAX_DIM 256
#define ATTENTION_ROWS_MAX_GROUP 8
#define ATTENTION_ROWS_PARTITION 512
#define ATTENTION_ROWS_MAX_LANE_DIMS (ATTENTION_ROWS_MAX_DIM / 32)

struct AttentionRowsSpans {
    device const half *key[4];
    device const half *value[4];
};

// Returns the element offset of `position` in its span, or 0xffffffff when
// no span maps it. Descriptors hold (logical start, tokens, capacity).
inline ulong attention_rows_offset(
    constant DispatchArgs &args,
    uint position,
    uint kv_head,
    thread uint &span
) {
    for (span = 0; span < args.attention_span_count; ++span) {
        uint start = args.attention_spans[span * 3];
        if (position >= start && position - start < args.attention_spans[span * 3 + 1]) {
            ulong row = ulong(kv_head) * args.attention_spans[span * 3 + 2] + (position - start);
            return row * args.head_dim;
        }
    }
    return 0xffffffff;
}

inline void attention_rows_stage(
    AttentionRowsSpans spans,
    constant DispatchArgs &args,
    threadgroup half *keys,
    threadgroup half *values,
    uint tile_start,
    uint context_end,
    uint kv_head,
    uint lane
) {
    for (uint index = lane; index < ATTENTION_ROWS_KEYS * args.head_dim; index += 256) {
        uint key = index / args.head_dim;
        uint dim = index % args.head_dim;
        uint position = tile_start + key;
        half key_value = 0.0h;
        half value_value = 0.0h;
        uint span = 0;
        ulong offset = position < context_end ? attention_rows_offset(args, position, kv_head, span) : 0xffffffff;
        if (offset != 0xffffffff) {
            key_value = spans.key[span][offset + dim];
            value_value = spans.value[span][offset + dim];
        }
        keys[index] = key_value;
        values[index] = value_value;
    }
}

// Online softmax over one staged tile for query head `g` of this simdgroup.
// Keys enter in ascending position order; `count` keys of the tile are visible.
inline void attention_rows_tile(
    thread float (&query)[ATTENTION_ROWS_MAX_LANE_DIMS],
    thread float (&numerator)[ATTENTION_ROWS_MAX_LANE_DIMS],
    thread float &maximum,
    thread float &denominator,
    threadgroup const half *keys,
    threadgroup const half *values,
    uint count,
    uint lane_dims,
    uint head_dim,
    float scale,
    uint simd_lane
) {
    float scores[ATTENTION_ROWS_KEYS];
    float tile_maximum = -INFINITY;
    for (uint key = 0; key < count; ++key) {
        float partial = 0.0f;
        for (uint d = 0; d < lane_dims; ++d) {
            partial += query[d] * float(keys[key * head_dim + d * 32 + simd_lane]);
        }
        scores[key] = simd_sum(partial) * scale;
        tile_maximum = max(tile_maximum, scores[key]);
    }
    float next = max(maximum, tile_maximum);
    float correction = exp(maximum - next);
    denominator *= correction;
    for (uint d = 0; d < lane_dims; ++d) {
        numerator[d] *= correction;
    }
    for (uint key = 0; key < count; ++key) {
        float probability = exp(scores[key] - next);
        denominator += probability;
        for (uint d = 0; d < lane_dims; ++d) {
            numerator[d] += probability * float(values[key * head_dim + d * 32 + simd_lane]);
        }
    }
    maximum = next;
}

// One token's query heads and online-softmax state, each lane holding
// dimensions simd_lane, simd_lane + 32, and so on.
struct AttentionRowsState {
    float queries[ATTENTION_ROWS_MAX_GROUP][ATTENTION_ROWS_MAX_LANE_DIMS];
    float numerators[ATTENTION_ROWS_MAX_GROUP][ATTENTION_ROWS_MAX_LANE_DIMS];
    float maxima[ATTENTION_ROWS_MAX_GROUP];
    float denominators[ATTENTION_ROWS_MAX_GROUP];
};

inline void attention_rows_load(
    thread AttentionRowsState &state,
    device const float *query,
    ulong row_base,
    bool active,
    uint group_size,
    uint lane_dims,
    uint head_dim,
    uint simd_lane
) {
    for (uint g = 0; g < group_size; ++g) {
        state.maxima[g] = -INFINITY;
        state.denominators[g] = 0.0f;
        for (uint d = 0; d < lane_dims; ++d) {
            state.queries[g][d] = active ? query[row_base + g * head_dim + d * 32 + simd_lane] : 0.0f;
            state.numerators[g][d] = 0.0f;
        }
    }
}

// Writes one partition partial: the numerator row, then the maximum and the
// denominator. `partials` holds [row][head][partition][head_dim + 2].
inline void attention_rows_store(
    thread const AttentionRowsState &state,
    device float *partials,
    ulong base,
    ulong head_stride,
    uint group_size,
    uint lane_dims,
    uint head_dim,
    uint simd_lane
) {
    for (uint g = 0; g < group_size; ++g) {
        ulong head = base + g * head_stride;
        for (uint d = 0; d < lane_dims; ++d) {
            partials[head + d * 32 + simd_lane] = state.numerators[g][d];
        }
        if (simd_lane == 0) {
            partials[head + head_dim] = state.maxima[g];
            partials[head + head_dim + 1] = state.denominators[g];
        }
    }
}

// Threadgroup (kv_head, block, partition) serves tokens [8 * block,
// 8 * block + 8) of the run over keys [partition * P, partition * P + P),
// with P = ATTENTION_ROWS_PARTITION and `args.tile_count` partitions per
// row. Simdgroup s owns token 8 * block + s and every query head of the KV
// group. Key tiles start at absolute multiples of ATTENTION_ROWS_KEYS and a
// token skips every key past its position, so a token's partials do not
// depend on the other tokens of its run.
kernel void leone_attention_rows(
    device const float *query [[buffer(1)]],
    device const half *key0 [[buffer(3)]],
    device const half *key1 [[buffer(4)]],
    device const half *key2 [[buffer(5)]],
    device const half *key3 [[buffer(6)]],
    device const half *value0 [[buffer(7)]],
    device const half *value1 [[buffer(8)]],
    device const half *value2 [[buffer(9)]],
    device const half *value3 [[buffer(10)]],
    device float *partials [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]],
    ushort simd_lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half keys[ATTENTION_ROWS_KEYS * ATTENTION_ROWS_MAX_DIM];
    threadgroup half values[ATTENTION_ROWS_KEYS * ATTENTION_ROWS_MAX_DIM];
    AttentionRowsSpans spans = {{key0, key1, key2, key3}, {value0, value1, value2, value3}};
    uint blocks = (args.tokens + ATTENTION_ROWS_TOKENS - 1) / ATTENTION_ROWS_TOKENS;
    uint partition = group % args.tile_count;
    uint block = (group / args.tile_count) % blocks;
    uint kv_head = group / args.tile_count / blocks;
    uint first = block * ATTENTION_ROWS_TOKENS;
    uint last = min(first + ATTENTION_ROWS_TOKENS, args.tokens) - 1;
    uint key_start = partition * ATTENTION_ROWS_PARTITION;
    if (key_start > args.start_position + last) {
        return;
    }
    uint key_end = min(key_start + ATTENTION_ROWS_PARTITION, args.start_position + last + 1);
    uint token = first + simdgroup;
    uint position = args.start_position + token;
    bool active = token <= last && key_start <= position;
    uint group_size = args.n_head / args.n_head_kv;
    uint lane_dims = args.head_dim / 32;
    float scale = rsqrt(float(args.head_dim));
    ulong row_base = ulong(args.row + token) * args.n_head * args.head_dim + ulong(kv_head) * group_size * args.head_dim;
    AttentionRowsState state;
    attention_rows_load(state, query, row_base, active, group_size, lane_dims, args.head_dim, simd_lane);
    for (uint tile = key_start; tile < key_end; tile += ATTENTION_ROWS_KEYS) {
        attention_rows_stage(spans, args, keys, values, tile, key_end, kv_head, gid % 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && tile <= position) {
            uint count = min(uint(ATTENTION_ROWS_KEYS), position + 1 - tile);
            for (uint g = 0; g < group_size; ++g) {
                attention_rows_tile(state.queries[g], state.numerators[g], state.maxima[g], state.denominators[g],
                    keys, values, count, lane_dims, args.head_dim, scale, simd_lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        ulong head_stride = ulong(args.tile_count) * (args.head_dim + 2);
        ulong base = (ulong(token) * args.n_head + kv_head * group_size) * head_stride + ulong(partition) * (args.head_dim + 2);
        attention_rows_store(state, partials, base, head_stride, group_size, lane_dims, args.head_dim, simd_lane);
    }
}

// Merges the partition partials of one (token, head) in ascending partition
// order. A simdgroup owns one pair; lane l holds dimensions l, l + 32, and so on.
kernel void leone_attention_rows_combine(
    device float *output [[buffer(2)]],
    device const float *partials [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pair = gid / 32;
    uint lane = gid % 32;
    uint token = pair / args.n_head;
    if (token >= args.tokens) {
        return;
    }
    uint head = pair % args.n_head;
    uint lane_dims = args.head_dim / 32;
    uint partitions = (args.start_position + token) / ATTENTION_ROWS_PARTITION + 1;
    ulong base = ulong(pair) * args.tile_count * (args.head_dim + 2);
    float numerator[ATTENTION_ROWS_MAX_LANE_DIMS];
    for (uint d = 0; d < lane_dims; ++d) {
        numerator[d] = 0.0f;
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint partition = 0; partition < partitions; ++partition) {
        device const float *partial = partials + base + ulong(partition) * (args.head_dim + 2);
        float next = max(maximum, partial[args.head_dim]);
        float old_scale = exp(maximum - next);
        float new_scale = exp(partial[args.head_dim] - next);
        denominator = denominator * old_scale + partial[args.head_dim + 1] * new_scale;
        for (uint d = 0; d < lane_dims; ++d) {
            numerator[d] = numerator[d] * old_scale + partial[d * 32 + lane] * new_scale;
        }
        maximum = next;
    }
    ulong out = (ulong(args.row + token) * args.n_head + head) * args.head_dim;
    for (uint d = 0; d < lane_dims; ++d) {
        output[out + d * 32 + lane] = numerator[d] / denominator;
    }
}

// Threadgroup r reduces row r exactly as `leone_argmax` reduces one row.
// `args.row` is the output offset in u32 words.
kernel void leone_argmax_rows(
    device const float *input [[buffer(1)]],
    device uint *output [[buffer(8)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float partial_values[256];
    threadgroup uint partial_indices[256];
    op_argmax(input + ulong(group) * args.columns, output + ulong(args.row) + group, args, partial_values, partial_indices, gid % 256);
}
