inline void hybrid_error(device atomic_uint *status, uint flag) {
    atomic_fetch_or_explicit(status, flag, memory_order_relaxed);
}

inline bool hybrid_pending(device atomic_uint *status) {
    return atomic_load_explicit(status, memory_order_relaxed) != 0;
}

inline bool hybrid_group_pending(
    device atomic_uint *status,
    threadgroup uint &pending,
    uint lane
) {
    if (lane == 0) {
        pending = atomic_load_explicit(status, memory_order_relaxed);
    }
    // Every lane takes the same branch before a later threadgroup barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return pending != 0;
}

inline void hybrid_finite_input(float value, device atomic_uint *status) {
    if (!isfinite(value)) {
        hybrid_error(status, 4);
    }
}

inline void hybrid_finite_output(float value, device atomic_uint *status) {
    if (!isfinite(value)) {
        hybrid_error(status, 64);
    }
}

inline float hybrid_sigmoid(float value) {
    return 1.0f / (1.0f + exp(-value));
}

inline float hybrid_log_one_plus(float value) {
    float rounded = 1.0f + value;
    // The correction retains small positive inputs when 1 + value rounds to 1.
    return log(rounded) - ((rounded - 1.0f) - value) / rounded;
}

inline float hybrid_softplus(float value) {
    return max(value, 0.0f) + hybrid_log_one_plus(exp(-abs(value)));
}

inline uint hybrid_stored_head(uint grouped, constant DispatchArgs &args) {
    if (args.pairing == 0) {
        return grouped;
    }
    uint ratio = args.n_head / args.n_head_kv;
    return (grouped % ratio) * args.n_head_kv + grouped / ratio;
}

// Returns the rotary coordinate of head vector `vector` on `axis`.
// `hybrid_device_position` selects the source: 0 host axes, 1 one device
// position, 2 consecutive host rows from `start_position` at vector `row`,
// 3 one device position per row. Rows hold `batch_rows` head vectors.
inline float hybrid_coordinate(
    uint axis,
    uint vector,
    device const uint *position,
    constant DispatchArgs &args
) {
    switch (args.hybrid_device_position) {
    case 0:
        return args.hybrid_position[axis];
    case 1:
        return float(position[0]);
    case 2:
        return float(args.start_position + (vector - args.row) / args.batch_rows);
    default:
        return float(position[vector / args.batch_rows]);
    }
}

inline float hybrid_phase(
    uint pair,
    uint vector,
    device const uint *position,
    constant DispatchArgs &args
) {
    uint axis = pair % 3;
    if (axis == 0 || pair / 3 >= args.hybrid_sections[axis]) {
        axis = 0;
    }
    float coordinate = hybrid_coordinate(axis, vector, position, args);
    float exponent = 2.0f * float(pair) / float(args.hybrid_rotary_dim);
    float inverse_frequency = 1.0f / pow(args.theta, exponent);
    return coordinate * inverse_frequency;
}

inline void hybrid_validate_head_norm(
    device const float *input,
    device const float *weights,
    device const uint *position,
    device atomic_uint *status,
    constant DispatchArgs &args,
    uint gid
) {
    // Row dispatches start at head vector `args.row`; single-row ones at 0.
    uint vector = gid / args.columns + args.row;
    uint column = gid % args.columns;
    hybrid_finite_input(input[ulong(vector) * args.columns + column], status);
    if (gid < args.columns) {
        hybrid_finite_input(weights[gid], status);
    }
    bool first = args.hybrid_device_position < 2 ? vector == 0 : (vector - args.row) % args.batch_rows == 0;
    if (first && column < args.hybrid_rotary_dim / 2) {
        if (!isfinite(hybrid_phase(column, vector, position, args))) {
            hybrid_error(status, 32);
        }
    }
}

inline float hybrid_rotated_component(
    device const float *input,
    device const float *weights,
    device const uint *position,
    constant DispatchArgs &args,
    uint row,
    uint column,
    float inverse
) {
    float value = normalized_value(input, weights, row, column, args.columns, inverse);
    if (column >= args.hybrid_rotary_dim) {
        return value;
    }
    uint half_width = args.hybrid_rotary_dim / 2;
    uint pair = column % half_width;
    uint mate = column < half_width ? column + half_width : column - half_width;
    float other = normalized_value(input, weights, row, mate, args.columns, inverse);
    float phase = hybrid_phase(pair, row, position, args);
    float cosine = cos(phase);
    float sine = sin(phase);
    return column < half_width ? value * cosine - other * sine : value * cosine + other * sine;
}

inline void hybrid_head_norm_output(
    device const float *input,
    device const float *weights,
    device const uint *position,
    device float *output,
    device atomic_uint *status,
    constant DispatchArgs &args,
    uint row,
    uint lane,
    float inverse
) {
    for (ulong offset = lane; offset < args.columns; offset += 256) {
        uint column = uint(offset);
        float value = hybrid_rotated_component(input, weights, position, args, row, column, inverse);
        output[row * args.columns + column] = value;
        hybrid_finite_output(value, status);
    }
}

inline void hybrid_validate_gated_norm(
    device const float *input,
    device const float *gate,
    device const float *weights,
    device atomic_uint *status,
    constant DispatchArgs &args,
    uint gid
) {
    hybrid_finite_input(input[gid], status);
    hybrid_finite_input(gate[gid], status);
    if (gid < args.columns) {
        hybrid_finite_input(weights[gid], status);
    }
}

inline void hybrid_gated_norm_output(
    device const float *input,
    device const float *gate,
    device const float *weights,
    device float *output,
    device atomic_uint *status,
    constant DispatchArgs &args,
    uint row,
    uint lane,
    float inverse
) {
    for (ulong offset = lane; offset < args.columns; offset += 256) {
        uint column = uint(offset);
        uint index = row * args.columns + column;
        float normalized = normalized_value(input, weights, row, column, args.columns, inverse);
        float value = normalized * (gate[index] * hybrid_sigmoid(gate[index]));
        output[index] = value;
        hybrid_finite_output(value, status);
    }
}

inline void hybrid_validate_gates(
    device const float *alpha,
    device const float *beta,
    device const float *negative_exp_a,
    device const float *dt_bias,
    device atomic_uint *status,
    uint head
) {
    hybrid_finite_input(alpha[head], status);
    hybrid_finite_input(beta[head], status);
    hybrid_finite_input(negative_exp_a[head], status);
    hybrid_finite_input(dt_bias[head], status);
    if (negative_exp_a[head] > 0.0f) {
        hybrid_error(status, 8);
    }
    float decay = negative_exp_a[head] * hybrid_softplus(alpha[head] + dt_bias[head]);
    if (isnan(decay)) {
        hybrid_error(status, 16);
    }
}

inline void hybrid_validate_delta(
    device const float *decay,
    device const float *beta,
    device atomic_uint *status,
    uint head
) {
    if (isnan(decay[head]) || decay[head] > 0.0f) {
        hybrid_error(status, 1);
    }
    if (!(beta[head] >= 0.0f && beta[head] <= 1.0f)) {
        hybrid_error(status, 2);
    }
}

inline float hybrid_l2_inverse(device const float *input, uint width) {
    float sum = 0.0f;
    for (uint index = 0; index < width; ++index) {
        sum += input[index] * input[index];
    }
    return 1.0f / sqrt(sum + 1.0e-6f);
}

struct HybridDeltaHead {
    float query_scale;
    float key_scale;
    float decay;
    float beta;
};

inline float hybrid_decay_predict(
    device const float *previous,
    device float *state,
    device const float *key,
    constant DispatchArgs &args,
    HybridDeltaHead head,
    uint column
) {
    float predicted = 0.0f;
    for (uint row = 0; row < args.head_dim; ++row) {
        uint index = row * args.columns + column;
        state[index] = previous[index] * head.decay;
        predicted += state[index] * (key[row] * head.key_scale);
    }
    return predicted;
}

inline float hybrid_delta_update(
    device float *state,
    device const float *query,
    device const float *key,
    constant DispatchArgs &args,
    HybridDeltaHead head,
    uint column,
    float correction
) {
    float output = 0.0f;
    for (uint row = 0; row < args.head_dim; ++row) {
        uint index = row * args.columns + column;
        state[index] += (key[row] * head.key_scale) * correction;
        output += state[index] * (query[row] * head.query_scale);
    }
    return output;
}

inline void hybrid_delta_columns(
    device const float *query,
    device const float *key,
    device const float *value,
    device const float *previous,
    device float *state,
    device float *output,
    constant DispatchArgs &args,
    HybridDeltaHead head,
    uint lane
) {
    for (ulong offset = lane; offset < args.columns; offset += 256) {
        uint column = uint(offset);
        float predicted = hybrid_decay_predict(previous, state, key, args, head, column);
        float correction = (value[column] - predicted) * head.beta;
        output[column] = hybrid_delta_update(state, query, key, args, head, column, correction);
    }
}

#define LEONE_HYBRID_ARGS \
    device const uint *position [[buffer(0)]], \
    device const float *input [[buffer(1)]], \
    device float *output [[buffer(2)]], \
    device const float *second [[buffer(3)]], \
    device float *state [[buffer(4)]], \
    device const float *previous [[buffer(5)]], \
    device atomic_uint *status [[buffer(8)]], \
    device const float *third [[buffer(9)]], \
    device const float *fourth [[buffer(10)]], \
    device float *fifth [[buffer(11)]], \
    constant DispatchArgs &args [[buffer(12)]], \
    uint gid [[thread_position_in_grid]]

kernel void leone_split_query_gate(
    device const uint *input [[buffer(1)]],
    device uint *query [[buffer(2)]],
    device uint *gate [[buffer(4)]],
    device atomic_uint *status [[buffer(8)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (hybrid_pending(status)) {
        return;
    }
    uint packed = (gid / args.columns) * args.columns * 2 + gid % args.columns;
    query[gid] = input[packed];
    gate[gid] = input[packed + args.columns];
}

kernel void leone_sigmoid_gate(LEONE_HYBRID_ARGS) {
    if (args.format == 0) {
        hybrid_finite_input(input[gid], status);
        hybrid_finite_input(second[gid], status);
        return;
    }
    if (hybrid_pending(status)) {
        return;
    }
    float value = input[gid] * hybrid_sigmoid(second[gid]);
    output[gid] = value;
    hybrid_finite_output(value, status);
}

kernel void leone_head_norm_rope(LEONE_HYBRID_ARGS) {
    if (args.format == 0) {
        hybrid_validate_head_norm(input, second, position, status, args, gid);
        return;
    }
    threadgroup uint pending;
    threadgroup float inverse;
    uint lane = gid % 256;
    uint row = gid / 256 + args.row;
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    if (lane == 0) {
        inverse = rms_inverse(input, row, args.columns, args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hybrid_head_norm_output(input, second, position, output, status, args, row, lane, inverse);
}

kernel void leone_unpack_recurrent_qkv(
    device const uint *input [[buffer(1)]],
    device uint *query [[buffer(2)]],
    device uint *key [[buffer(4)]],
    device atomic_uint *status [[buffer(8)]],
    device uint *value [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (hybrid_pending(status)) {
        return;
    }
    if (gid < args.table_rows) {
        query[gid] = input[gid];
        key[gid] = input[args.table_rows + gid];
    }
    if (gid < args.n_head * args.columns) {
        uint stored = hybrid_stored_head(gid / args.columns, args);
        value[gid] = input[args.table_rows * 2 + stored * args.columns + gid % args.columns];
    }
}

kernel void leone_reorder_recurrent_values(
    device const uint *input [[buffer(1)]],
    device uint *output [[buffer(2)]],
    device atomic_uint *status [[buffer(8)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (hybrid_pending(status)) {
        return;
    }
    uint stored = hybrid_stored_head(gid / args.columns, args) * args.columns + gid % args.columns;
    uint source = args.row == 0 ? stored : gid;
    uint target = args.row == 0 ? gid : stored;
    output[target] = input[source];
}

kernel void leone_recurrent_gates(LEONE_HYBRID_ARGS) {
    if (args.format == 0) {
        hybrid_validate_gates(input, second, third, fourth, status, gid);
        return;
    }
    if (hybrid_pending(status)) {
        return;
    }
    uint stored = hybrid_stored_head(gid, args);
    output[gid] = third[stored] * hybrid_softplus(input[stored] + fourth[stored]);
    state[gid] = hybrid_sigmoid(second[stored]);
}

kernel void leone_gated_rms_norm(LEONE_HYBRID_ARGS) {
    if (args.format == 0) {
        hybrid_validate_gated_norm(input, second, third, status, args, gid);
        return;
    }
    threadgroup uint pending;
    threadgroup float inverse;
    uint lane = gid % 256;
    uint row = gid / 256;
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    if (lane == 0) {
        inverse = rms_inverse(input, row, args.columns, args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hybrid_gated_norm_output(input, second, third, output, status, args, row, lane, inverse);
}

kernel void leone_gated_delta(LEONE_HYBRID_ARGS) {
    if (args.format == 0) {
        hybrid_validate_delta(fourth, fifth, status, gid);
        return;
    }
    threadgroup uint pending;
    threadgroup HybridDeltaHead head;
    uint lane = gid % 256;
    uint value_head = gid / 256;
    uint key_head = value_head / (args.n_head / args.n_head_kv);
    device const float *query = input + key_head * args.head_dim;
    device const float *key = second + key_head * args.head_dim;
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    if (lane == 0) {
        head.query_scale = hybrid_l2_inverse(query, args.head_dim) / sqrt(float(args.head_dim));
        head.key_scale = hybrid_l2_inverse(key, args.head_dim);
        head.decay = exp(fourth[value_head]);
        head.beta = fifth[value_head];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *prior = args.row == 0 ? state : previous;
    hybrid_delta_columns(query, key, third + value_head * args.columns,
        prior + value_head * args.head_dim * args.columns,
        state + value_head * args.head_dim * args.columns, output + value_head * args.columns,
        args, head, lane);
}

kernel void leone_causal_conv(LEONE_HYBRID_ARGS) {
    if (hybrid_pending(status)) {
        return;
    }
    uint base = gid * args.columns;
    device const float *prior = args.row == 0 ? state : previous;
    for (uint tap = 0; tap + 1 < args.columns; ++tap) {
        state[base + tap] = prior[base + tap + 1];
    }
    state[base + args.columns - 1] = input[gid];
    float sum = 0.0f;
    for (uint tap = 0; tap < args.columns; ++tap) {
        sum += state[base + tap] * second[base + tap];
    }
    output[gid] = sum / (1.0f + exp(-sum));
}
