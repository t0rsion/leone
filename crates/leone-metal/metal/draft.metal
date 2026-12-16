inline float draft_bf16(device const ushort *weights, uint index) {
    return as_type<float>(uint(weights[index]) << 16);
}

inline ulong draft_round_shift(ulong magnitude, int shift) {
    if (shift <= 0) {
        return magnitude << uint(-shift);
    }
    // Products and aligned sums contain at most 49 significant bits.
    if (shift >= 64) {
        return 0;
    }
    ulong quotient = magnitude >> uint(shift);
    ulong remainder = magnitude & ((1ul << uint(shift)) - 1);
    ulong midpoint = 1ul << uint(shift - 1);
    return quotient + ulong(remainder > midpoint || (remainder == midpoint && (quotient & 1) != 0));
}

inline uint draft_highest_bit(ulong magnitude) {
    uint high = uint(magnitude >> 32);
    return high == 0 ? 31 - clz(uint(magnitude)) : 63 - clz(high);
}

inline float draft_pack_float(uint sign, ulong magnitude, int power) {
    if (magnitude == 0) {
        return as_type<float>(sign);
    }
    int leading = int(draft_highest_bit(magnitude));
    int exponent = leading + power;
    if (exponent < -126) {
        uint fraction = uint(draft_round_shift(magnitude, -149 - power));
        return as_type<float>(sign | fraction);
    }
    ulong significand = draft_round_shift(magnitude, leading - 23);
    if (significand >= 0x1000000ul) {
        significand >>= 1;
        exponent += 1;
    }
    if (exponent > 127) {
        return as_type<float>(sign | 0x7f800000u);
    }
    uint bits = uint(exponent + 127) << 23;
    return as_type<float>(sign | bits | (uint(significand) & 0x7fffffu));
}

inline float draft_product(float left, float right) {
    uint left_bits = as_type<uint>(left);
    uint right_bits = as_type<uint>(right);
    uint left_exponent = (left_bits >> 23) & 255;
    uint right_exponent = (right_bits >> 23) & 255;
    if (left_exponent != 0 && right_exponent != 0 && left_exponent + right_exponent >= 128) {
        return left * right;
    }
    uint left_significand = (left_bits & 0x7fffff) | (left_exponent == 0 ? 0 : 0x800000);
    uint right_significand = (right_bits & 0x7fffff) | (right_exponent == 0 ? 0 : 0x800000);
    int left_power = left_exponent == 0 ? -149 : int(left_exponent) - 150;
    int right_power = right_exponent == 0 ? -149 : int(right_exponent) - 150;
    uint sign = (left_bits ^ right_bits) & 0x80000000u;
    return draft_pack_float(sign, ulong(left_significand) * right_significand, left_power + right_power);
}

inline ulong draft_aligned_significand(uint bits) {
    uint exponent = (bits >> 23) & 255;
    uint fraction = bits & 0x7fffff;
    return exponent == 0 ? ulong(fraction) : ulong(fraction | 0x800000) << (exponent - 1);
}

inline float draft_add_small(uint left_bits, uint right_bits) {
    ulong left = draft_aligned_significand(left_bits);
    ulong right = draft_aligned_significand(right_bits);
    uint sign = left_bits & 0x80000000u;
    ulong magnitude;
    if (((left_bits ^ right_bits) & 0x80000000u) == 0) {
        magnitude = left + right;
    } else if (left >= right) {
        magnitude = left - right;
    } else {
        magnitude = right - left;
        sign = right_bits & 0x80000000u;
    }
    if (magnitude == 0) {
        sign = left_bits & right_bits & 0x80000000u;
    }
    return draft_pack_float(sign, magnitude, -149);
}

inline float draft_add(float left, float right) {
    uint left_bits = as_type<uint>(left);
    uint right_bits = as_type<uint>(right);
    uint maximum_exponent = max((left_bits >> 23) & 255, (right_bits >> 23) & 255);
    // Larger operands cannot cancel to a subnormal or round from one.
    if (maximum_exponent > 25) {
        return left + right;
    }
    return draft_add_small(left_bits, right_bits);
}

inline void draft_validate_value(float value, device atomic_uint *status, uint flag) {
    if (!isfinite(value)) {
        hybrid_error(status, flag);
    }
}

inline float draft_reduce(threadgroup float *partial, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride /= 2) {
        if (lane < stride) {
            partial[lane] = draft_add(partial[lane], partial[lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

inline void draft_validate_projection(
    device const ushort *weights, device const float *input,
    device atomic_uint *status, constant DispatchArgs &args, uint gid
) {
    if (gid < args.rows * args.columns) {
        draft_validate_value(draft_bf16(weights, gid), status, 128);
    }
    if (gid < args.tokens * args.columns) {
        draft_validate_value(input[gid], status, 128);
    }
}

kernel void leone_draft_dense(
    device const ushort *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device atomic_uint *status [[buffer(8)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (args.format == 0) {
        draft_validate_projection(weights, input, status, args, gid);
        return;
    }
    uint lane = gid % 256;
    uint row = gid / 256;
    threadgroup uint pending;
    threadgroup float partial[256];
    if (hybrid_group_pending(status, pending, lane)) {
        return;
    }
    uint weight_base = (row % args.rows) * args.columns;
    uint input_base = (row / args.rows) * args.columns;
    float sum = 0.0f;
    for (ulong offset = lane; offset < args.columns; offset += 256) {
        uint column = uint(offset);
        float product = draft_product(draft_bf16(weights, weight_base + column), input[input_base + column]);
        sum = draft_add(sum, product);
    }
    partial[lane] = sum;
    sum = draft_reduce(partial, lane);
    if (lane == 0) {
        draft_validate_value(sum, status, 256);
        output[row] = sum;
    }
}

inline void draft_validate_rotary(
    device const float *values, device const float *frequencies,
    device atomic_uint *status, constant DispatchArgs &args, uint gid
) {
    draft_validate_value(values[gid], status, 128);
    if (gid < args.head_dim / 2) {
        float frequency = frequencies[gid];
        if (!(frequency > 0.0f) || !isfinite(frequency)) {
            hybrid_error(status, 1024);
        } else {
            float phase = float(args.start_position + args.tokens - 1) * frequency;
            draft_validate_value(phase, status, 512);
        }
    }
}

kernel void leone_draft_rope(
    device float *values [[buffer(2)]],
    device const float *frequencies [[buffer(3)]],
    device atomic_uint *status [[buffer(8)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (args.format == 0) {
        draft_validate_rotary(values, frequencies, status, args, gid);
        return;
    }
    if (hybrid_pending(status)) {
        return;
    }
    uint half_width = args.head_dim / 2;
    uint pair = gid % half_width;
    uint base = (gid / half_width) * args.head_dim;
    uint position = args.start_position + gid / (args.n_head * half_width);
    float phase = float(position) * frequencies[pair];
    float sine = sin(phase);
    float cosine = cos(phase);
    float left = values[base + pair];
    float right = values[base + pair + half_width];
    float first = left * cosine - right * sine;
    float second = right * cosine + left * sine;
    draft_validate_value(first, status, 256);
    draft_validate_value(second, status, 256);
    values[base + pair] = first;
    values[base + pair + half_width] = second;
}

kernel void leone_draft_copy_rows(
    device const uint *source [[buffer(1)]],
    device uint *destination [[buffer(2)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint row = gid / args.columns;
    uint column = gid % args.columns;
    destination[args.start_position + row * args.max_context + column] =
        source[args.position + row * args.gather_stride + column];
}

struct DraftKvRows {
    device const float *keys;
    device const float *values;
    uint start;
    uint rows;
    uint offset;
};

struct DraftAttentionBuffers {
    device const float *query;
    DraftKvRows spans[3];
    device float *output;
};

inline void draft_validate_attention(
    DraftAttentionBuffers buffers, device atomic_uint *status,
    constant DispatchArgs &args, uint gid
) {
    if (gid < args.tokens * args.n_head * args.head_dim) {
        draft_validate_value(buffers.query[gid], status, 128);
    }
    uint width = args.n_head_kv * args.head_dim;
    for (uint span = 0; span < 3; ++span) {
        DraftKvRows rows = buffers.spans[span];
        if (gid < rows.rows * width) {
            uint offset = rows.offset * width + gid;
            draft_validate_value(rows.keys[offset], status, 128);
            draft_validate_value(rows.values[offset], status, 128);
        }
    }
}

inline bool draft_visible(constant DispatchArgs &args, uint query, uint key) {
    uint distance = query > key ? query - key : key - query;
    return (args.draft_causal == 0 || key <= query)
        && (args.draft_window == 0 || distance < args.draft_window);
}

inline float draft_attention_score(
    device const float *query, device const float *key, uint width,
    threadgroup float *partial, uint lane
) {
    float sum = 0.0f;
    for (ulong offset = lane; offset < width; offset += 256) {
        uint index = uint(offset);
        sum += query[index] * key[index];
    }
    partial[lane] = sum;
    return draft_reduce(partial, lane) / sqrt(float(width));
}

struct DraftAccumulator {
    float maximum;
    float mass;
    float mean;
};

inline void draft_add_value(thread DraftAccumulator &sum, float score, float value) {
    float maximum = max(sum.maximum, score);
    float old_scale = sum.mass == 0.0f ? 0.0f : exp(sum.maximum - maximum);
    float probability = exp(score - maximum);
    float old_mass = sum.mass * old_scale;
    float mass = old_mass + probability;
    // Normalize before multiplying values so equal finite maxima remain finite.
    sum.mean = sum.mean * (old_mass / mass) + value * (probability / mass);
    sum.mass = mass;
    sum.maximum = maximum;
}

struct DraftQuery {
    device const float *values;
    uint position;
    uint kv_head;
    uint dimension;
    uint lane;
};

inline bool draft_attend_span(
    DraftKvRows span, DraftQuery query, constant DispatchArgs &args,
    threadgroup float *partial, thread DraftAccumulator &sum, device atomic_uint *status
) {
    for (uint key = 0; key < span.rows; ++key) {
        if (!draft_visible(args, query.position, span.start + key)) {
            continue;
        }
        uint offset = ((span.offset + key) * args.n_head_kv + query.kv_head) * args.head_dim;
        float score = draft_attention_score(query.values, span.keys + offset, args.head_dim, partial, query.lane);
        if (!isfinite(score)) {
            hybrid_error(status, 2048);
            return false;
        }
        float value = query.dimension < args.head_dim ? span.values[offset + query.dimension] : 0.0f;
        draft_add_value(sum, score, value);
    }
    return true;
}

inline void draft_attention_output(
    DraftAttentionBuffers buffers, constant DispatchArgs &args,
    device atomic_uint *status, threadgroup float *partial, uint gid
) {
    uint tiles = (args.head_dim - 1) / 256 + 1;
    uint head_row = (gid / 256) / tiles;
    uint dimension = ((gid / 256) % tiles) * 256 + gid % 256;
    DraftQuery query = {
        buffers.query + head_row * args.head_dim,
        args.start_position + head_row / args.n_head,
        (head_row % args.n_head) / (args.n_head / args.n_head_kv),
        dimension,
        gid % 256,
    };
    DraftAccumulator sum = {-INFINITY, 0.0f, 0.0f};
    for (uint span = 0; span < 3; ++span) {
        if (!draft_attend_span(buffers.spans[span], query, args, partial, sum, status)) {
            return;
        }
    }
    if (dimension < args.head_dim) {
        draft_validate_value(sum.mean, status, 256);
        buffers.output[head_row * args.head_dim + dimension] = sum.mean;
    }
}

kernel void leone_draft_attention(
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *noise_keys [[buffer(3)]],
    device const float *noise_values [[buffer(4)]],
    device const float *first_keys [[buffer(5)]],
    device const float *first_values [[buffer(6)]],
    device const float *second_keys [[buffer(7)]],
    device atomic_uint *status [[buffer(8)]],
    device const float *second_values [[buffer(9)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    DraftAttentionBuffers buffers = {input, {
        {first_keys, first_values, args.draft_span_start[0], args.draft_span_rows[0], args.draft_span_offset[0]},
        {second_keys, second_values, args.draft_span_start[1], args.draft_span_rows[1], args.draft_span_offset[1]},
        {noise_keys, noise_values, args.start_position, args.tokens, 0},
    }, output};
    if (args.format == 0) {
        draft_validate_attention(buffers, status, args, gid);
        return;
    }
    threadgroup uint pending;
    threadgroup float partial[256];
    if (hybrid_group_pending(status, pending, gid % 256)) {
        return;
    }
    draft_attention_output(buffers, args, status, partial, gid);
}
