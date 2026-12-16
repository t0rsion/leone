#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)
// Every supported quantized row contains a whole number of 32-column tiles.
#define PREFILL_MATRIX_K_TILE 32
#define PREFILL_MATRIX_DIM 8
#define PREFILL_MATRIX_THREADS 128

struct DispatchArgs {
    uint op;
    uint format;
    uint rows;
    uint columns;
    uint tokens;
    uint position;
    uint start_position;
    uint max_context;
    uint gather_stride;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint table_rows;
    uint row;
    uint pairing;
    float epsilon;
    float theta;
    uint threads;
    uint batch_rows;
    uint tile_tokens;
    uint tile_count;
    uint group_count;
    uint threadgroup_bytes;
    uint prefill_tile_rows;
    uint prefill_k_tile;
    uint hybrid_rotary_dim;
    uint hybrid_sections[3];
    float hybrid_position[3];
    uint hybrid_device_position;
    uint draft_span_start[2];
    uint draft_span_rows[2];
    uint draft_span_offset[2];
    uint draft_window;
    uint draft_causal;
    uint residual;
    uint recurrent_first_row;
    uint recurrent_matrix_offset;
    uint recurrent_window_offset;
    uint recurrent_width;
    uint attention_span_count;
    uint attention_spans[12];
};

static_assert(sizeof(DispatchArgs) == 236, "Metal dispatch layout mismatch");

inline float f16_value(device const uchar *bytes, uint offset) {
    ushort bits = ushort(bytes[offset]) | (ushort(bytes[offset + 1]) << 8);
    return float(as_type<half>(bits));
}

inline float q4_value(device const uchar *weights, uint index) {
    uint block = index / 256;
    uint local = index & 255;
    device const uchar *source = weights + block * 144;
    float d = f16_value(source, 0);
    float dmin = f16_value(source, 2);
    uint chunk = local / 64;
    uint within = local & 31;
    uint scale_index = chunk * 2;
    uint scale0;
    uint min0;
    uint scale1;
    uint min1;
    if (scale_index < 4) {
        scale0 = source[4 + scale_index] & 63;
        min0 = source[8 + scale_index] & 63;
        scale1 = source[4 + scale_index + 1] & 63;
        min1 = source[8 + scale_index + 1] & 63;
    } else {
        scale0 = (source[8 + scale_index] & 15) | ((source[4 + scale_index - 4] >> 6) << 4);
        min0 = (source[8 + scale_index] >> 4) | ((source[4 + scale_index] >> 6) << 4);
        scale1 = (source[8 + scale_index + 1] & 15) | ((source[4 + scale_index + 1 - 4] >> 6) << 4);
        min1 = (source[8 + scale_index + 1] >> 4) | ((source[4 + scale_index + 1] >> 6) << 4);
    }
    uchar packed = source[16 + chunk * 32 + within];
    if ((local & 32) == 0) {
        return d * float(scale0) * float(packed & 15) - dmin * float(min0);
    }
    return d * float(scale1) * float(packed >> 4) - dmin * float(min1);
}

inline float q6_value(device const uchar *weights, uint index) {
    uint block = index / 256;
    uint local = index & 255;
    device const uchar *source = weights + block * 210;
    uint half_index = local / 128;
    uint within = local & 127;
    uint group = within / 32;
    uint lane = within & 31;
    uint low_offset = half_index * 64;
    uint high_offset = 128 + half_index * 32;
    uchar low = source[low_offset + (group & 1) * 32 + lane];
    uchar high = source[high_offset + lane];
    uint shift = (group & 3) * 2;
    int quant = int((group < 2 ? low & 15 : low >> 4) | (((high >> shift) & 3) << 4)) - 32;
    uint scale_index = half_index * 8 + group * 2;
    if ((within & 31) >= 16) {
        scale_index += 1;
    }
    int scale = int(source[192 + scale_index]);
    if (scale >= 128) {
        scale -= 256;
    }
    ushort d_bits = ushort(source[208]) | (ushort(source[209]) << 8);
    return float(as_type<half>(d_bits)) * float(scale) * float(quant);
}

inline float q8_zero_value(device const uchar *weights, uint index) {
    uint block = index / 32;
    uint local = index & 31;
    device const uchar *source = weights + ulong(block) * 34;
    int quant = int(source[2 + local]);
    if (quant >= 128) {
        quant -= 256;
    }
    return f16_value(source, 0) * float(quant);
}

inline float weight_value(device const uchar *weights, uint index, uint format) {
    if (format == 0) {
        return q4_value(weights, index);
    }
    if (format == 1) {
        return q6_value(weights, index);
    }
    return q8_zero_value(weights, index);
}

inline float inverse_frequency(constant DispatchArgs &args, device const float *frequencies, uint pair) {
    return frequencies[pair];
}

inline float rotate_component(
    float value,
    float mate,
    uint pair,
    uint position,
    uint component,
    constant DispatchArgs &args,
    device const float *frequencies
) {
    float angle = float(position) * inverse_frequency(args, frequencies, pair);
    float cosine = cos(angle);
    float sine = sin(angle);
    return component == 0 ? value * cosine - mate * sine : value * cosine + mate * sine;
}

inline float normalized_value(
    device const float *input,
    device const float *weight,
    uint row,
    uint column,
    uint columns,
    float inverse_norm
) {
    return input[row * columns + column] * inverse_norm * weight[column];
}

inline float rms_inverse(
    device const float *input,
    uint row,
    uint columns,
    float epsilon
) {
    float sum = 0.0f;
    for (uint index = 0; index < columns; ++index) {
        float value = input[row * columns + index];
        sum += value * value;
    }
    return rsqrt(sum / float(columns) + epsilon);
}

inline float rms_residual_inverse(
    device const float *left,
    device const float *right,
    uint row,
    uint columns,
    float epsilon
) {
    float sum = 0.0f;
    for (uint index = 0; index < columns; ++index) {
        float value = left[row * columns + index] + right[row * columns + index];
        sum += value * value;
    }
    return rsqrt(sum / float(columns) + epsilon);
}

struct GemvValues {
    float4 low;
    float4 high;
};

inline uint load_packed_word(device const uchar *source) {
    // Q6_K and Q8_0 blocks have only two-byte alignment.
    device const ushort *halves = reinterpret_cast<device const ushort *>(source);
    return uint(halves[0]) | (uint(halves[1]) << 16);
}

inline GemvValues q4_weights(device const uchar *block, uint lane) {
    device const uint *words = reinterpret_cast<device const uint *>(block);
    uint chunk = lane / 8;
    uint quant_offset = 4 * (lane % 8);
    float2 scales = float2(as_type<half2>(words[0]));
    uint scale_low = words[1];
    uint minimum_low = words[2];
    uint packed_high = words[3];
    uint scale_word = chunk < 2 ? (scale_low & 0x3f3f3f3fu)
        : ((packed_high & 0x0f0f0f0fu) | ((scale_low & 0xc0c0c0c0u) >> 2));
    uint minimum_word = chunk < 2 ? (minimum_low & 0x3f3f3f3fu)
        : (((packed_high >> 4) & 0x0f0f0f0fu) | ((minimum_low & 0xc0c0c0c0u) >> 2));
    uint shift = (chunk % 2) * 16;
    float low_scale = scales.x * float((scale_word >> shift) & 255u);
    float high_scale = scales.x * float((scale_word >> (shift + 8)) & 255u);
    float low_minimum = scales.y * float((minimum_word >> shift) & 255u);
    float high_minimum = scales.y * float((minimum_word >> (shift + 8)) & 255u);
    uint quants = words[4 + 8 * chunk + quant_offset / 4];
    float4 low = float4(as_type<uchar4>(quants & 0x0f0f0f0fu));
    float4 high = float4(as_type<uchar4>((quants >> 4) & 0x0f0f0f0fu));
    return {low_scale * low - low_minimum, high_scale * high - high_minimum};
}

inline GemvValues q6_weights(device const uchar *block, uint lane) {
    uint half_index = lane / 16;
    uint quant_offset = 4 * (lane % 16);
    uint within = quant_offset % 32;
    uint group = quant_offset / 32;
    uint low_bits = load_packed_word(block + ulong(64 * half_index + quant_offset));
    uint high_bits = load_packed_word(block + ulong(128 + 32 * half_index + within));
    float scale = float(as_type<half>(*reinterpret_cast<device const ushort *>(block + 208ul)));
    device const char *scales = reinterpret_cast<device const char *>(
        block + ulong(192 + 8 * half_index + within / 16));
    float low_scale = scale * float(scales[2 * group]);
    float high_scale = scale * float(scales[2 * group + 4]);
    uint shift = 2 * group;
    uint low_high_bits = ((high_bits >> shift) & 0x03030303u) << 4;
    uint high_high_bits = ((high_bits >> (shift + 4)) & 0x03030303u) << 4;
    float4 low = float4(as_type<uchar4>((low_bits & 0x0f0f0f0fu) | low_high_bits)) - 32.0f;
    float4 high = float4(as_type<uchar4>(((low_bits >> 4) & 0x0f0f0f0fu) | high_high_bits)) - 32.0f;
    return {low_scale * low, high_scale * high};
}

inline GemvValues q8_weights(device const uchar *block, uint lane) {
    float scale = float(as_type<half>(*reinterpret_cast<device const ushort *>(block)));
    device const uchar *quants = block + ulong(2 + 8 * (lane % 4));
    float4 low = float4(as_type<char4>(load_packed_word(quants)));
    float4 high = float4(as_type<char4>(load_packed_word(quants + 4ul)));
    return {low * scale, high * scale};
}

inline uint q4_column(uint lane, uint accumulator) {
    uint chunk = lane / 8;
    uint quant_offset = 4 * (lane % 8);
    return 64 * chunk + quant_offset + accumulator % 4 + (accumulator / 4) * 32;
}

inline uint q6_column(uint lane, uint accumulator) {
    uint half_index = lane / 16;
    uint quant_offset = 4 * (lane % 16);
    uint within = quant_offset % 32;
    uint group = quant_offset / 32;
    return 128 * half_index + 32 * group + within + accumulator % 4 + (accumulator / 4) * 64;
}

template <uint FORMAT>
inline uint2 gemv_columns(uint lane) {
    if (FORMAT == 0) {
        return uint2(q4_column(lane, 0), q4_column(lane, 4));
    }
    if (FORMAT == 1) {
        return uint2(q6_column(lane, 0), q6_column(lane, 4));
    }
    uint column = 32 * (lane / 4) + 8 * (lane % 4);
    return uint2(column, column + 4);
}

template <uint FORMAT>
inline GemvValues gemv_weights(device const uchar *block, uint lane) {
    if (FORMAT == 0) {
        return q4_weights(block, lane);
    }
    if (FORMAT == 1) {
        return q6_weights(block, lane);
    }
    return q8_weights(block, lane);
}

template <uint VECTORS, uint ROWS>
inline void gemv_store(
    thread const GemvValues *accumulators,
    device float *output,
    device const float *residual,
    constant DispatchArgs &args,
    uint row_start,
    ulong vector_start,
    ushort lane
) {
    _Pragma("unroll") for (uint vector = 0; vector < VECTORS; ++vector) {
        _Pragma("unroll") for (uint row = 0; row < ROWS; ++row) {
            // Eight lane accumulators fold before the fixed 32-lane shuffle tree.
            GemvValues accumulator = accumulators[vector * ROWS + row];
            float4 folded = accumulator.low + accumulator.high;
            float2 pair = folded.xy + folded.zw;
            float sum = pair.x + pair.y;
            for (ushort offset = 16; offset > 0; offset >>= 1) {
                sum += simd_shuffle_down(sum, offset);
            }
            if (lane == 0 && row_start + row < args.rows && vector_start + vector < args.tokens) {
                ulong index = (vector_start + vector) * ulong(args.rows) + ulong(row_start + row);
                if (args.residual != 0) {
                    sum += residual[index];
                }
                output[index] = sum;
            }
        }
    }
}

template <uint VECTORS, uint ROWS>
struct GemvSources {
    device const uchar *rows[ROWS];
    device const float *inputs[VECTORS];
};

template <uint FORMAT, uint VECTORS, uint ROWS>
inline void gemv_accumulate(
    thread const GemvSources<VECTORS, ROWS> &sources,
    thread GemvValues *accumulators,
    uint column_count,
    uint2 columns,
    ushort lane
) {
    constexpr uint step_bytes = FORMAT == 0 ? 144 : (FORMAT == 1 ? 210 : 8 * 34);
    uint steps = (column_count - 1) / 256 + 1;
    for (uint step = 0; step < steps; ++step) {
        uint base = step * 256;
        // Missing Q8_0 blocks perform no FMA, including no zero product.
        if (FORMAT == 2 && base + columns.x >= column_count) {
            continue;
        }
        GemvValues inputs[VECTORS];
        _Pragma("unroll") for (uint vector = 0; vector < VECTORS; ++vector) {
            device const float *source = sources.inputs[vector] + ulong(base);
            inputs[vector] = {
                *reinterpret_cast<device const float4 *>(source + ulong(columns.x)),
                *reinterpret_cast<device const float4 *>(source + ulong(columns.y))
            };
        }
        _Pragma("unroll") for (uint row = 0; row < ROWS; ++row) {
            device const uchar *block = sources.rows[row] + ulong(step) * ulong(step_bytes);
            GemvValues values = gemv_weights<FORMAT>(block, lane);
            _Pragma("unroll") for (uint vector = 0; vector < VECTORS; ++vector) {
                uint index = vector * ROWS + row;
                accumulators[index].low = fma(values.low, inputs[vector].low, accumulators[index].low);
                accumulators[index].high = fma(values.high, inputs[vector].high, accumulators[index].high);
            }
        }
    }
}

template <uint FORMAT, uint VECTORS, uint ROWS>
kernel void gemv_rows(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint thread_index [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint simd_group = thread_index / 32;
    // Adjacent SIMD-groups share rows, so vector groups reuse cached weight blocks.
    uint vector_groups = (args.tokens - 1) / VECTORS + 1;
    uint row_start = (simd_group / vector_groups) * ROWS;
    ulong vector_start = ulong(simd_group % vector_groups) * VECTORS;
    constexpr uint block_elements = FORMAT == 2 ? 32 : 256;
    constexpr uint block_bytes = FORMAT == 0 ? 144 : (FORMAT == 1 ? 210 : 34);
    ulong row_bytes = ulong(args.columns / block_elements) * ulong(block_bytes);
    uint2 columns = gemv_columns<FORMAT>(lane);
    ulong lane_offset = FORMAT == 2 ? ulong(lane / 4) * 34ul : 0ul;
    GemvValues accumulators[VECTORS * ROWS];
    _Pragma("unroll") for (uint index = 0; index < VECTORS * ROWS; ++index) {
        accumulators[index] = {float4(0.0f), float4(0.0f)};
    }
    GemvSources<VECTORS, ROWS> sources;
    _Pragma("unroll") for (uint row = 0; row < ROWS; ++row) {
        sources.rows[row] = weights + ulong(min(row_start + row, args.rows - 1)) * row_bytes + lane_offset;
    }
    _Pragma("unroll") for (uint vector = 0; vector < VECTORS; ++vector) {
        ulong token = min(vector_start + ulong(vector), ulong(args.tokens - 1));
        sources.inputs[vector] = input + token * ulong(args.columns);
    }
    gemv_accumulate<FORMAT, VECTORS, ROWS>(sources, accumulators, args.columns, columns, lane);
    gemv_store<VECTORS, ROWS>(accumulators, output, residual, args, row_start, vector_start, lane);
}

template [[host_name("leone_gemv_q4_1")]] kernel void gemv_rows<0, 1, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);
template [[host_name("leone_gemv_q4_2")]] kernel void gemv_rows<0, 2, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);
template [[host_name("leone_gemv_q6_1")]] kernel void gemv_rows<1, 1, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);
template [[host_name("leone_gemv_q6_2")]] kernel void gemv_rows<1, 2, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);
template [[host_name("leone_gemv_q8_1")]] kernel void gemv_rows<2, 1, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);
template [[host_name("leone_gemv_q8_2")]] kernel void gemv_rows<2, 2, 2>(device const uchar *, device const float *, device float *, device const float *, constant DispatchArgs &, uint, ushort);

// Each value keeps the scalar decoder's rounding order: (d * scale) * q - (dmin * min).
template <uint SPAN>
inline void stage_q4_span(device const uchar *block, uint local, threadgroup float4 *tile) {
    float d = f16_value(block, 0);
    float dmin = f16_value(block, 2);
    uint chunk = local / 64;
    uint scale_index = chunk * 2 + ((local & 32) != 0 ? 1 : 0);
    uint scale;
    uint minimum;
    if (scale_index < 4) {
        scale = block[4 + scale_index] & 63;
        minimum = block[8 + scale_index] & 63;
    } else {
        scale = (block[8 + scale_index] & 15) | ((block[4 + scale_index - 4] >> 6) << 4);
        minimum = (block[8 + scale_index] >> 4) | ((block[4 + scale_index] >> 6) << 4);
    }
    float scaled = d * float(scale);
    float offset = dmin * float(minimum);
    device const uint *packed = reinterpret_cast<device const uint *>(block + 16 + chunk * 32 + (local & 31));
    for (uint quad = 0; quad < SPAN / 4; ++quad) {
        uint word = packed[quad];
        uint quants = (local & 32) == 0 ? (word & 0x0f0f0f0fu) : ((word >> 4) & 0x0f0f0f0fu);
        tile[quad] = scaled * float4(as_type<uchar4>(quants)) - offset;
    }
}

// Each value keeps the scalar decoder's rounding order: (d * scale) * (q - 32).
template <uint SPAN>
inline void stage_q6_span(device const uchar *block, uint local, threadgroup float4 *tile) {
    uint half_index = local / 128;
    uint group = (local & 127) / 32;
    uint lane = local & 31;
    uint scale_index = half_index * 8 + group * 2 + (lane >= 16 ? 1 : 0);
    float d = float(as_type<half>(*reinterpret_cast<device const ushort *>(block + 208)));
    float scaled = d * float(as_type<char>(block[192 + scale_index]));
    uint shift = group * 2;
    for (uint quad = 0; quad < SPAN / 4; ++quad) {
        uint low = load_packed_word(block + half_index * 64 + (group & 1) * 32 + lane + quad * 4);
        uint high = load_packed_word(block + 128 + half_index * 32 + lane + quad * 4);
        uint low_bits = group < 2 ? (low & 0x0f0f0f0fu) : ((low >> 4) & 0x0f0f0f0fu);
        uint quants = low_bits | (((high >> shift) & 0x03030303u) << 4);
        tile[quad] = scaled * (float4(as_type<uchar4>(quants)) - 32.0f);
    }
}

template <uint SPAN>
inline void stage_q8_span(device const uchar *block, uint local, threadgroup float4 *tile) {
    float d = f16_value(block, 0);
    for (uint quad = 0; quad < SPAN / 4; ++quad) {
        float4 quants = float4(as_type<char4>(load_packed_word(block + 2 + local + quad * 4)));
        tile[quad] = d * quants;
    }
}

template <uint SPAN>
inline void stage_weight_span(
    device const uchar *bytes0,
    constant DispatchArgs &args,
    threadgroup float4 *weights_tile,
    uint global_row,
    uint global_column
) {
    uint block_elements = args.format == 2 ? 32 : 256;
    uint block_bytes = args.format == 0 ? 144 : (args.format == 1 ? 210 : 34);
    device const uchar *block = bytes0
        + (ulong(global_row) * ulong(args.columns / block_elements) + ulong(global_column / block_elements))
            * block_bytes;
    uint local = global_column % block_elements;
    if (args.format == 0) {
        stage_q4_span<SPAN>(block, local, weights_tile);
    } else if (args.format == 1) {
        stage_q6_span<SPAN>(block, local, weights_tile);
    } else {
        stage_q8_span<SPAN>(block, local, weights_tile);
    }
}

template <uint ROWS, uint THREADS>
inline void prefill_matrix_stage_weights(
    device const uchar *bytes0,
    constant DispatchArgs &args,
    threadgroup float4 *weights_tile,
    uint row_start,
    uint k_base,
    uint lane
) {
    constexpr uint span = ROWS * PREFILL_MATRIX_K_TILE / THREADS;
    // A span that starts on a multiple of itself shares one Q4_K scale, one
    // Q6_K scale (16 values), and one Q8_0 block.
    static_assert(span % 4 == 0 && span <= 16, "weight span must stay inside one scale group");
    uint offset = lane * span;
    uint global_row = row_start + offset / PREFILL_MATRIX_K_TILE;
    uint global_column = k_base + offset % PREFILL_MATRIX_K_TILE;
    threadgroup float4 *destination = weights_tile + offset / 4;
    if (global_row < args.rows) {
        stage_weight_span<span>(bytes0, args, destination, global_row, global_column);
        return;
    }
    for (uint quad = 0; quad < span / 4; ++quad) {
        destination[quad] = float4(0.0f);
    }
}

template <uint TOKENS, uint THREADS>
inline void prefill_matrix_stage_activation(
    device const float *f0,
    constant DispatchArgs &args,
    threadgroup float *activation_tile,
    uint token_start,
    uint k_base,
    uint lane
) {
    constexpr uint quads = PREFILL_MATRIX_K_TILE / 4;
    for (uint index = lane; index < TOKENS * quads; index += THREADS) {
        uint token = index / quads;
        uint column = (index % quads) * 4;
        uint global_token = token_start + token;
        float4 value = float4(0.0f);
        if (global_token < args.tokens) {
            value = *reinterpret_cast<device const float4 *>(
                f0 + ulong(global_token) * args.columns + k_base + column
            );
        }
        *reinterpret_cast<threadgroup float4 *>(activation_tile + token * PREFILL_MATRIX_K_TILE + column) = value;
    }
}

template <uint TOKENS, uint ROWS>
inline void op_prefill_gemm_simdgroup_matrix(
    device const uchar *bytes0,
    device const float *f0,
    device float *f1,
    constant DispatchArgs &args,
    threadgroup float4 *weights_tile,
    threadgroup float *activation_tile,
    uint lane,
    ushort simdgroup,
    uint group_id
) {
    constexpr uint token_blocks = TOKENS / PREFILL_MATRIX_DIM;
    constexpr uint threads = PREFILL_MATRIX_THREADS;
    static_assert(ROWS == threads / 32 * PREFILL_MATRIX_DIM, "each SIMD group owns eight rows");
    uint row_tiles = (args.rows - 1) / ROWS + 1;
    uint row_start = (group_id % row_tiles) * ROWS;
    uint token_start = (group_id / row_tiles) * TOKENS;
    uint row = simdgroup * PREFILL_MATRIX_DIM;
    threadgroup const float *weight_matrix = reinterpret_cast<threadgroup const float *>(weights_tile)
        + row * PREFILL_MATRIX_K_TILE;
    simdgroup_float8x8 accumulators[token_blocks];
    _Pragma("unroll") for (uint block = 0; block < token_blocks; ++block) {
        accumulators[block] = make_filled_simdgroup_matrix<float, PREFILL_MATRIX_DIM>(0.0f);
    }
    for (uint k_base = 0; k_base < args.columns; k_base += PREFILL_MATRIX_K_TILE) {
        prefill_matrix_stage_weights<ROWS, threads>(bytes0, args, weights_tile, row_start, k_base, lane);
        prefill_matrix_stage_activation<TOKENS, threads>(f0, args, activation_tile, token_start, k_base, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Reuse each weight block across tokens without changing the ascending K order.
        for (uint k = 0; k < PREFILL_MATRIX_K_TILE; k += PREFILL_MATRIX_DIM) {
            simdgroup_float8x8 weights;
            simdgroup_load(weights, weight_matrix + k, PREFILL_MATRIX_K_TILE, 0, true);
            _Pragma("unroll") for (uint block = 0; block < token_blocks; ++block) {
                simdgroup_float8x8 activation;
                uint offset = block * PREFILL_MATRIX_DIM * PREFILL_MATRIX_K_TILE + k;
                simdgroup_load(activation, activation_tile + offset, PREFILL_MATRIX_K_TILE, 0, false);
                simdgroup_multiply_accumulate(accumulators[block], activation, weights, accumulators[block]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The last K barrier releases the activation tile for masked output stores.
    static_assert(ROWS <= PREFILL_MATRIX_K_TILE, "results must fit in the activation tile");
    _Pragma("unroll") for (uint block = 0; block < token_blocks; ++block) {
        uint offset = block * PREFILL_MATRIX_DIM * ROWS + row;
        simdgroup_store(accumulators[block], activation_tile + offset, ROWS, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = lane; index < TOKENS * ROWS; index += threads) {
        uint global_token = token_start + index / ROWS;
        uint global_row = row_start + index % ROWS;
        if (global_token < args.tokens && global_row < args.rows) {
            f1[global_token * args.rows + global_row] = activation_tile[index];
        }
    }
}

inline void op_rms_norm(
    device const float *f0,
    device float *f1,
    device const float *f5,
    constant DispatchArgs &args,
    threadgroup float *partial,
    uint lane,
    uint row
) {
    float sum = 0.0f;
    for (uint column = lane; column < args.columns;) {
        float value = f0[row * args.columns + column];
        sum += value * value;
        if (args.columns - column <= 256) {
            break;
        }
        column += 256;
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse_norm = rsqrt(partial[0] / float(args.columns) + args.epsilon);
    // The barrier separates reduction reads from disjoint per-lane input/output accesses.
    for (uint column = lane; column < args.columns;) {
        uint index = row * args.columns + column;
        f1[index] = f0[index] * inverse_norm * f5[column];
        if (args.columns - column <= 256) {
            break;
        }
        column += 256;
    }
}

inline void op_rms_norm_rope(
    device const float *f0,
    device float *f1,
    device const float *f4,
    device const float *f5,
    constant DispatchArgs &args,
    uint gid
) {
    uint row = gid / args.columns;
    uint column = gid % args.columns;
    float inverse_norm = rms_inverse(f0, row, args.columns, args.epsilon);
    uint half_dim = args.columns / 2;
    uint pair;
    uint component;
    uint mate;
    if (args.pairing == 0) {
        pair = column < half_dim ? column : column - half_dim;
        component = column < half_dim ? 0 : 1;
        mate = column < half_dim ? column + half_dim : column - half_dim;
    } else {
        pair = column / 2;
        component = column & 1;
        mate = column ^ 1;
    }
    float value = normalized_value(f0, f5, row, column, args.columns, inverse_norm);
    float mate_value = normalized_value(f0, f5, row, mate, args.columns, inverse_norm);
    f1[row * args.columns + column] = rotate_component(
        value, mate_value, pair, args.position, component, args, f4);
}

inline void op_prefill_rms_norm_rope(
    device const float *f0,
    device float *f1,
    device const float *f4,
    device const float *f5,
    constant DispatchArgs &args,
    uint gid
) {
    uint row = gid / args.columns;
    uint column = gid % args.columns;
    float inverse_norm = rms_inverse(f0, row, args.columns, args.epsilon);
    uint half_dim = args.columns / 2;
    uint pair;
    uint component;
    uint mate;
    if (args.pairing == 0) {
        pair = column < half_dim ? column : column - half_dim;
        component = column < half_dim ? 0 : 1;
        mate = column < half_dim ? column + half_dim : column - half_dim;
    } else {
        pair = column / 2;
        component = column & 1;
        mate = column ^ 1;
    }
    float value = normalized_value(f0, f5, row, column, args.columns, inverse_norm);
    float mate_value = normalized_value(f0, f5, row, mate, args.columns, inverse_norm);
    uint position = args.start_position + row / args.n_head;
    f1[row * args.columns + column] = rotate_component(
        value, mate_value, pair, position, component, args, f4);
}

inline void op_rms_norm_residual(
    device const float *f0,
    device float *f1,
    device const float *f2,
    device const float *f5,
    constant DispatchArgs &args,
    uint gid
) {
    uint row = gid / args.columns;
    uint column = gid % args.columns;
    float inverse_norm = rms_residual_inverse(f0, f2, row, args.columns, args.epsilon);
    float value = f0[row * args.columns + column] + f2[row * args.columns + column];
    f1[row * args.columns + column] = value * inverse_norm * f5[column];
}

inline void op_rms_norm_residual_store(
    device const float *f0,
    device float *f1,
    device const float *f2,
    device float *f3,
    device const float *f5,
    constant DispatchArgs &args,
    uint gid
) {
    uint row = gid / args.columns;
    uint column = gid % args.columns;
    float inverse_norm = rms_residual_inverse(f0, f2, row, args.columns, args.epsilon);
    float value = f0[row * args.columns + column] + f2[row * args.columns + column];
    f3[row * args.columns + column] = value;
    f1[row * args.columns + column] = value * inverse_norm * f5[column];
}

inline void op_rope(
    device float *f1,
    device const float *f4,
    constant DispatchArgs &args,
    uint gid
) {
    uint pair_count = args.head_dim / 2;
    uint row = gid / pair_count;
    uint pair = gid % pair_count;
    uint position = args.position + row / args.n_head;
    uint first;
    uint second;
    if (args.pairing == 0) {
        first = pair;
        second = pair + pair_count;
    } else {
        first = pair * 2;
        second = first + 1;
    }
    float first_value = f1[row * args.head_dim + first];
    float second_value = f1[row * args.head_dim + second];
    float angle = float(position) * inverse_frequency(args, f4, pair);
    float cosine = cos(angle);
    float sine = sin(angle);
    f1[row * args.head_dim + first] = first_value * cosine - second_value * sine;
    f1[row * args.head_dim + second] = first_value * sine + second_value * cosine;
}

inline void op_swiglu(
    device const float *f0,
    device float *f1,
    device const float *f2,
    uint gid
) {
    float gate = f0[gid];
    f1[gid] = gate / (1.0f + exp(-gate)) * f2[gid];
}

inline void op_residual_add(
    device const float *f0,
    device float *f1,
    device const float *f2,
    uint gid
) {
    f1[gid] = f0[gid] + f2[gid];
}

inline void op_kv_append(
    device const float *f0,
    device const float *f2,
    device half *h1,
    device half *h2,
    constant DispatchArgs &args,
    uint gid
) {
    uint elements_per_token = args.n_head_kv * args.head_dim;
    uint head_element = gid % elements_per_token;
    uint head = head_element / args.head_dim;
    uint column = head_element % args.head_dim;
    uint source = args.row * elements_per_token + head_element;
    uint destination = (head * args.max_context + args.start_position) * args.head_dim + column;
    h1[destination] = half(f0[source]);
    h2[destination] = half(f2[source]);
}

inline void op_kv_append_chunk(
    device const float *f0,
    device const float *f2,
    device half *h1,
    device half *h2,
    constant DispatchArgs &args,
    uint gid
) {
    uint elements_per_token = args.n_head_kv * args.head_dim;
    uint token = gid / elements_per_token;
    uint head_element = gid % elements_per_token;
    uint head = head_element / args.head_dim;
    uint column = head_element % args.head_dim;
    uint position = args.start_position + token;
    uint source = token * elements_per_token + head_element;
    uint destination = (head * args.max_context + position) * args.head_dim + column;
    h1[destination] = half(f0[source]);
    h2[destination] = half(f2[source]);
}

inline float reduce_attention_dot(
    threadgroup float *partial,
    uint lane,
    uint simd_lane,
    uint simdgroup,
    uint threads_per_simdgroup
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The shared prefix preserves the decode reduction order before the SIMD tail.
    for (uint stride = 128; stride > 16; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Other SIMD widths use the barrier tail because shuffle lanes differ.
    if (threads_per_simdgroup == 32) {
        if (simdgroup == 0) {
            float reduced = partial[simd_lane];
            for (uint stride = 16; stride > 0; stride >>= 1) {
                float other = simd_shuffle_down(reduced, stride);
                if (simd_lane < stride) {
                    reduced += other;
                }
            }
            if (simd_lane == 0) {
                partial[0] = reduced;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint stride = 16; stride > 0; stride >>= 1) {
            if (lane < stride) {
                partial[lane] += partial[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return partial[0];
}

struct AttentionKvPosition {
    device const half *key;
    device const half *value;
    uint base;
};

struct AttentionContiguousKv {
    device const half *key;
    device const half *value;
    uint max_context;
    uint head_dim;
};

struct AttentionSpanKv {
    device const uint *descriptors;
    device const half *key0;
    device const half *key1;
    device const half *key2;
    device const half *key3;
    device const half *value0;
    device const half *value1;
    device const half *value2;
    device const half *value3;
    uint span_count;
    uint head_dim;
};

inline uint span_for_position(
    device const uint *descriptors,
    uint span_count,
    uint position
) {
    for (uint span = 0; span < span_count; ++span) {
        uint start = descriptors[span * 3];
        uint tokens = descriptors[span * 3 + 1];
        if (position >= start && position - start < tokens) {
            return span;
        }
    }
    return 0xffffffff;
}

inline AttentionKvPosition attention_kv_position(
    thread const AttentionContiguousKv &kv,
    uint position,
    uint kv_head
) {
    AttentionKvPosition result;
    result.key = kv.key;
    result.value = kv.value;
    result.base = (kv_head * kv.max_context + position) * kv.head_dim;
    return result;
}

inline AttentionKvPosition attention_kv_position(
    thread const AttentionSpanKv &kv,
    uint position,
    uint kv_head
) {
    uint span = span_for_position(kv.descriptors, kv.span_count, position);
    uint local = position - kv.descriptors[span * 3];
    uint capacity = kv.descriptors[span * 3 + 2];
    device const half *key = kv.key3;
    device const half *value = kv.value3;
    if (span == 0) {
        key = kv.key0;
        value = kv.value0;
    } else if (span == 1) {
        key = kv.key1;
        value = kv.value1;
    } else if (span == 2) {
        key = kv.key2;
        value = kv.value2;
    }
    AttentionKvPosition result;
    result.key = key;
    result.value = value;
    result.base = (kv_head * capacity + local) * kv.head_dim;
    return result;
}

inline float attention_dot(
    device const float *query,
    device const half *key,
    uint query_base,
    uint key_base,
    uint head_dim,
    uint lane,
    uint simd_lane,
    uint simdgroup,
    uint threads_per_simdgroup,
    threadgroup float *partial
) {
    float sum = 0.0f;
    for (uint index = lane; index < head_dim; index += 256) {
        sum += query[query_base + index] * float(key[key_base + index]);
    }
    partial[lane] = sum;
    return reduce_attention_dot(
        partial,
        lane,
        simd_lane,
        simdgroup,
        threads_per_simdgroup
    );
}

template <typename Kv>
inline void attention_tiled(
    device const float *query,
    device float *output,
    thread const Kv &kv,
    uint query_base,
    uint output_base,
    uint context,
    uint kv_head,
    threadgroup float *partial,
    threadgroup float *state,
    uint lane,
    uint simd_lane,
    uint simdgroup,
    uint threads_per_simdgroup
) {
    uint head_dim = kv.head_dim;
    float scale = rsqrt(float(head_dim));
    if (lane == 0) {
        state[0] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint key_position = 0; key_position < context; ++key_position) {
        AttentionKvPosition position = attention_kv_position(kv, key_position, kv_head);
        float score = attention_dot(
            query,
            position.key,
            query_base,
            position.base,
            head_dim,
            lane,
            simd_lane,
            simdgroup,
            threads_per_simdgroup,
            partial
        );
        if (lane == 0) {
            state[0] = max(state[0], score * scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = state[0];
    float result = 0.0f;
    float denominator = 0.0f;
    for (uint key_position = 0; key_position < context; ++key_position) {
        AttentionKvPosition position = attention_kv_position(kv, key_position, kv_head);
        float score = attention_dot(
            query,
            position.key,
            query_base,
            position.base,
            head_dim,
            lane,
            simd_lane,
            simdgroup,
            threads_per_simdgroup,
            partial
        );
        if (lane == 0) {
            partial[0] = exp(score * scale - maximum);
            denominator += partial[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float probability = partial[0];
        if (lane < head_dim) {
            result += probability * float(position.value[position.base + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        state[0] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < head_dim) {
        output[output_base + lane] = result / state[0];
    }
}

template <typename Kv>
inline void attention_scalar(
    device const float *f0,
    device float *f1,
    thread const Kv &kv,
    uint query_base,
    uint column,
    uint context,
    uint kv_head
) {
    float scale = rsqrt(float(kv.head_dim));
    float maximum = -INFINITY;
    for (uint key_position = 0; key_position < context; ++key_position) {
        AttentionKvPosition position = attention_kv_position(kv, key_position, kv_head);
        float score = 0.0f;
        for (uint index = 0; index < kv.head_dim; ++index) {
            score += f0[query_base + index]
                * float(position.key[position.base + index]);
        }
        maximum = max(maximum, score * scale);
    }
    float denominator = 0.0f;
    float result = 0.0f;
    for (uint key_position = 0; key_position < context; ++key_position) {
        AttentionKvPosition position = attention_kv_position(kv, key_position, kv_head);
        float score = 0.0f;
        for (uint index = 0; index < kv.head_dim; ++index) {
            score += f0[query_base + index]
                * float(position.key[position.base + index]);
        }
        float probability = exp(score * scale - maximum);
        denominator += probability;
        result += probability * float(position.value[position.base + column]);
    }
    f1[query_base + column] = result / denominator;
}

template <bool PREFILL, typename Kv>
inline void attention_dispatch(
    device const float *query,
    device float *output,
    thread const Kv &kv,
    constant DispatchArgs &args,
    threadgroup float *partial,
    threadgroup float *state,
    uint lane,
    uint simd_lane,
    uint simdgroup,
    uint threads_per_simdgroup,
    uint gid,
    uint group
) {
    uint head_index = args.pairing == 1 ? group : gid / args.head_dim;
    uint head = head_index % args.n_head;
    uint token = PREFILL ? head_index / args.n_head : 0;
    uint query_base = (token * args.n_head + head) * args.head_dim;
    uint context = (PREFILL ? args.start_position + token : args.position) + 1;
    uint kv_head = head / (args.n_head / args.n_head_kv);
    if (args.pairing == 1) {
        attention_tiled(
            query,
            output,
            kv,
            query_base,
            query_base,
            context,
            kv_head,
            partial,
            state,
            lane,
            simd_lane,
            simdgroup,
            threads_per_simdgroup
        );
    } else {
        attention_scalar(
            query,
            output,
            kv,
            query_base,
            gid % args.head_dim,
            context,
            kv_head
        );
    }
}

struct PrefixTile {
    uint absolute_start;
    uint valid_tokens;
    uint key_offset_elements;
    uint value_offset_elements;
    uint row_offset;
    uint row_count;
};

struct QueryGroup {
    uint row_offset;
    uint row_count;
    uint query_head;
    uint kv_head;
    uint tile_offset;
    uint tile_count;
};

inline float batch_score(
    device const float *queries,
    device const half *keys,
    uint query_offset,
    uint key_offset,
    constant DispatchArgs &args
) {
    float total = 0.0f;
    for (uint index = 0; index < args.head_dim; ++index) {
        total += queries[query_offset + index] * float(keys[key_offset + index]);
    }
    return total * rsqrt(float(args.head_dim));
}

inline void finish_batch_head(
    device float *output,
    uint output_offset,
    thread float *state,
    uint head_dim,
    float denominator
) {
    for (uint index = 0; index < head_dim; ++index) {
        output[output_offset + index] = state[index] / denominator;
    }
}

inline void batch_fixed_tile_body(
    device const float *queries,
    device float *output,
    device const half *keys,
    device const half *values,
    device const uint *tile_words,
    device const uint *positions,
    constant DispatchArgs &args,
    uint gid
) {
    uint total = args.batch_rows * args.n_head;
    if (gid >= total) {
        return;
    }
    uint row = gid / args.n_head;
    uint query_head = gid % args.n_head;
    uint kv_head = query_head / (args.n_head / args.n_head_kv);
    uint query_stride = args.n_head * args.head_dim;
    uint query_offset = row * query_stride + query_head * args.head_dim;
    uint kv_base = kv_head * args.gather_stride * args.head_dim;
    uint position = positions[row];
    float state[128] = {};
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint tile_index = 0; tile_index < args.tile_count; ++tile_index) {
        PrefixTile tile = {
            tile_words[tile_index * 6], tile_words[tile_index * 6 + 1],
            tile_words[tile_index * 6 + 2], tile_words[tile_index * 6 + 3],
            tile_words[tile_index * 6 + 4], tile_words[tile_index * 6 + 5]};
        for (uint offset = 0; offset < tile.valid_tokens; ++offset) {
            uint token = tile.absolute_start + offset;
            if (token > position) {
                continue;
            }
            uint key_offset = kv_base + tile.key_offset_elements + offset * args.head_dim;
            float score = batch_score(queries, keys, query_offset, key_offset, args);
            float next_max = max(maximum, score);
            float old_scale = maximum == -INFINITY ? 0.0f : exp(maximum - next_max);
            float score_scale = exp(score - next_max);
            denominator = denominator * old_scale + score_scale;
            for (uint index = 0; index < args.head_dim; ++index) {
                uint value_offset = kv_base + tile.value_offset_elements + offset * args.head_dim + index;
                state[index] = state[index] * old_scale + score_scale * float(values[value_offset]);
            }
            maximum = next_max;
        }
    }
    finish_batch_head(output, query_offset, state, args.head_dim, denominator);
}

inline void update_shared_batch_row(
    device const float *queries,
    threadgroup const half *key_tile,
    threadgroup const half *value_tile,
    constant DispatchArgs &args,
    thread float *state,
    thread float &maximum,
    thread float &denominator,
    uint query_offset,
    uint position,
    PrefixTile tile
) {
    for (uint offset = 0; offset < tile.valid_tokens; ++offset) {
        uint token = tile.absolute_start + offset;
        if (token > position) {
            continue;
        }
        float score = 0.0f;
        for (uint index = 0; index < args.head_dim; ++index) {
            score += queries[query_offset + index] *
                float(key_tile[offset * args.head_dim + index]);
        }
        score *= rsqrt(float(args.head_dim));
        float next_max = max(maximum, score);
        float old_scale = maximum == -INFINITY ? 0.0f : exp(maximum - next_max);
        float score_scale = exp(score - next_max);
        denominator = denominator * old_scale + score_scale;
        for (uint index = 0; index < args.head_dim; ++index) {
            state[index] = state[index] * old_scale +
                score_scale * float(value_tile[offset * args.head_dim + index]);
        }
        maximum = next_max;
    }
}

inline uint shared_tile_initialized_tokens(
    QueryGroup group,
    PrefixTile tile,
    device const uint *row_ids,
    device const uint *positions
) {
    uint initialized_tokens = 0;
    if (tile.row_count == 1) {
        uint row = row_ids[group.row_offset + tile.row_offset];
        uint position = positions[row];
        if (position >= tile.absolute_start) {
            initialized_tokens = min(
                tile.valid_tokens,
                position - tile.absolute_start + 1
            );
        }
    } else {
        for (uint row_index = 0; row_index < tile.row_count; ++row_index) {
            uint row = row_ids[group.row_offset + row_index];
            uint position = positions[row];
            if (position >= tile.absolute_start) {
                initialized_tokens = max(
                    initialized_tokens,
                    min(tile.valid_tokens, position - tile.absolute_start + 1)
                );
            }
        }
    }
    return initialized_tokens;
}

inline void load_shared_batch_tile(
    device const half *keys,
    device const half *values,
    threadgroup half *key_tile,
    threadgroup half *value_tile,
    constant DispatchArgs &args,
    PrefixTile tile,
    uint kv_base,
    uint initialized_tokens,
    uint thread_index,
    uint threads_per_group
) {
    uint elements = tile.valid_tokens * args.head_dim;
    for (uint index = thread_index; index < elements; index += threads_per_group) {
        if (index / args.head_dim < initialized_tokens) {
            key_tile[index] = keys[kv_base + tile.key_offset_elements + index];
            value_tile[index] = values[kv_base + tile.value_offset_elements + index];
        }
    }
}

inline void update_shared_batch_thread(
    device const float *queries,
    device const uint *row_ids,
    device const uint *positions,
    constant DispatchArgs &args,
    QueryGroup group,
    PrefixTile tile,
    threadgroup const half *key_tile,
    threadgroup const half *value_tile,
    thread float *state,
    thread float &maximum,
    thread float &denominator,
    uint query_stride,
    uint thread_index
) {
    if (thread_index >= tile.row_offset &&
        thread_index < tile.row_offset + tile.row_count &&
        thread_index < group.row_count) {
        uint row = row_ids[group.row_offset + thread_index];
        uint query_offset = row * query_stride + group.query_head * args.head_dim;
        uint position = positions[row];
        update_shared_batch_row(
            queries,
            key_tile,
            value_tile,
            args,
            state,
            maximum,
            denominator,
            query_offset,
            position,
            tile
        );
    }
}

inline void shared_batch_body(
    device const float *queries,
    device float *output,
    device const half *keys,
    device const half *values,
    device const uint *tile_words,
    device const uint *group_words,
    device const uint *row_ids,
    device const uint *positions,
    constant DispatchArgs &args,
    threadgroup half *shared,
    uint thread_index,
    uint threads_per_group,
    uint group_index
) {
    if (group_index >= args.group_count) {
        return;
    }
    QueryGroup group = {
        group_words[group_index * 6], group_words[group_index * 6 + 1],
        group_words[group_index * 6 + 2], group_words[group_index * 6 + 3],
        group_words[group_index * 6 + 4], group_words[group_index * 6 + 5]};
    threadgroup half *key_tile = shared;
    threadgroup half *value_tile = key_tile + args.tile_tokens * args.head_dim;
    uint query_stride = args.n_head * args.head_dim;
    uint kv_base = group.kv_head * args.gather_stride * args.head_dim;
    float state[128] = {};
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint tile_index = 0; tile_index < group.tile_count; ++tile_index) {
        PrefixTile tile = {
            tile_words[(group.tile_offset + tile_index) * 6],
            tile_words[(group.tile_offset + tile_index) * 6 + 1],
            tile_words[(group.tile_offset + tile_index) * 6 + 2],
            tile_words[(group.tile_offset + tile_index) * 6 + 3],
            tile_words[(group.tile_offset + tile_index) * 6 + 4],
            tile_words[(group.tile_offset + tile_index) * 6 + 5]};
        uint initialized_tokens = shared_tile_initialized_tokens(
            group, tile, row_ids, positions
        );
        load_shared_batch_tile(
            keys,
            values,
            key_tile,
            value_tile,
            args,
            tile,
            kv_base,
            initialized_tokens,
            thread_index,
            threads_per_group
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);
        update_shared_batch_thread(
            queries,
            row_ids,
            positions,
            args,
            group,
            tile,
            key_tile,
            value_tile,
            state,
            maximum,
            denominator,
            query_stride,
            thread_index
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (thread_index < group.row_count) {
        uint row = row_ids[group.row_offset + thread_index];
        uint query_offset = row * query_stride + group.query_head * args.head_dim;
        finish_batch_head(output, query_offset, state, args.head_dim, denominator);
    }
}

inline void op_embed_gather(
    device const uchar *bytes0,
    device float *f1,
    device const uint *u0,
    constant DispatchArgs &args,
    uint gid
) {
    uint index = u0[0] * args.columns + gid;
    f1[gid] = weight_value(bytes0, index, args.format);
}

inline void op_embed_gather_batch(
    device const uchar *bytes0,
    device float *f1,
    device const uint *u0,
    constant DispatchArgs &args,
    uint gid
) {
    uint token = gid / args.columns;
    uint column = gid % args.columns;
    f1[gid] = weight_value(bytes0, u0[token] * args.columns + column, args.format);
}

inline void op_copy_row(
    device const float *f0,
    device float *f1,
    constant DispatchArgs &args,
    uint gid
) {
    f1[gid] = f0[args.row * args.columns + gid];
}

inline void op_write_row(
    device const float *f0,
    device float *f1,
    constant DispatchArgs &args,
    uint gid
) {
    f1[args.row * args.columns + gid] = f0[gid];
}

inline bool argmax_candidate_wins(
    float candidate_value,
    uint candidate_index,
    float best_value,
    uint best_index
) {
    return isfinite(candidate_value) && (best_index == UINT_MAX || candidate_value > best_value
        || (candidate_value == best_value && candidate_index < best_index));
}

inline void op_argmax(
    device const float *f0,
    device uint *u0,
    constant DispatchArgs &args,
    threadgroup float *partial_values,
    threadgroup uint *partial_indices,
    uint lane
) {
    uint best = UINT_MAX;
    float best_value = -INFINITY;
    for (uint index = lane; index < args.columns;) {
        float value = f0[index];
        if (argmax_candidate_wins(value, index, best_value, best)) {
            best = index;
            best_value = value;
        }
        if (args.columns - index <= 256) {
            break;
        }
        index += 256;
    }
    partial_values[lane] = best_value;
    partial_indices[lane] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) {
            float value = partial_values[lane + stride];
            uint index = partial_indices[lane + stride];
            if (argmax_candidate_wins(
                value, index, partial_values[lane], partial_indices[lane]
            )) {
                partial_values[lane] = value;
                partial_indices[lane] = index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        u0[0] = partial_indices[0];
    }
}

inline void op_increment(device uint *u0) {
    u0[0] += 1;
}

#define LEONE_KERNEL_ARGS     device const uchar *bytes0 [[buffer(0)]],     device const float *f0 [[buffer(1)]],     device float *f1 [[buffer(2)]],     device const float *f2 [[buffer(3)]],     device float *f3 [[buffer(4)]],     device const half *h0 [[buffer(5)]],     device half *h1 [[buffer(6)]],     device half *h2 [[buffer(7)]],     device uint *u0 [[buffer(8)]],     device const float *f4 [[buffer(9)]],     device const float *f5 [[buffer(10)]],     device float *f6 [[buffer(11)]],     constant DispatchArgs &args [[buffer(12)]],     uint gid [[thread_position_in_grid]]

#define LEONE_REDUCTION_KERNEL_ARGS     device const uchar *bytes0 [[buffer(0)]],     device const float *f0 [[buffer(1)]],     device float *f1 [[buffer(2)]],     device const float *f2 [[buffer(3)]],     device float *f3 [[buffer(4)]],     device const half *h0 [[buffer(5)]],     device half *h1 [[buffer(6)]],     device half *h2 [[buffer(7)]],     device uint *u0 [[buffer(8)]],     device const float *f4 [[buffer(9)]],     device const float *f5 [[buffer(10)]],     device float *f6 [[buffer(11)]],     constant DispatchArgs &args [[buffer(12)]],     uint3 gid [[thread_position_in_grid]],     uint3 group [[threadgroup_position_in_grid]]

#define LEONE_SPAN_KERNEL_ARGS     device const float *f0 [[buffer(1)]],     device float *f1 [[buffer(2)]],     device const uint *u0 [[buffer(3)]],     device const half *h0 [[buffer(5)]],     device const half *h1 [[buffer(6)]],     device const half *h2 [[buffer(7)]],     device const half *h3 [[buffer(8)]],     device const half *h4 [[buffer(9)]],     device const half *h5 [[buffer(10)]],     device const half *h6 [[buffer(11)]],     device const half *h7 [[buffer(12)]],     constant DispatchArgs &args [[buffer(13)]],     uint3 gid [[thread_position_in_grid]],     uint3 group [[threadgroup_position_in_grid]]

#define LEONE_PREFILL_GEMM_KERNEL(NAME, TOKENS, ROWS)                                       \
    [[max_total_threads_per_threadgroup(PREFILL_MATRIX_THREADS)]]                           \
    kernel void NAME(LEONE_REDUCTION_KERNEL_ARGS) {                                         \
        constexpr uint threads = PREFILL_MATRIX_THREADS;                                    \
        threadgroup float4 weights_tile[ROWS * PREFILL_MATRIX_K_TILE / 4];                  \
        threadgroup float activation_tile[TOKENS * PREFILL_MATRIX_K_TILE];                  \
        if (args.tile_tokens == TOKENS && args.prefill_tile_rows == ROWS                    \
            && args.prefill_k_tile == PREFILL_MATRIX_K_TILE) {                              \
            op_prefill_gemm_simdgroup_matrix<TOKENS, ROWS>(                                 \
                bytes0, f0, f1, args, weights_tile, activation_tile,                        \
                gid.x % threads, ushort((gid.x % threads) / 32), group.x);                  \
        }                                                                                   \
    }

LEONE_PREFILL_GEMM_KERNEL(leone_prefill_gemm_t8, 8, 32)
LEONE_PREFILL_GEMM_KERNEL(leone_prefill_gemm_t32, 32, 32)

kernel void leone_rms_norm(LEONE_REDUCTION_KERNEL_ARGS) {
    threadgroup float partial[256];
    op_rms_norm(f0, f1, f5, args, partial, gid.x % 256, group.x);
}

kernel void leone_rms_norm_rope(LEONE_KERNEL_ARGS) {
    op_rms_norm_rope(f0, f1, f4, f5, args, gid);
}

kernel void leone_prefill_rms_norm_rope(LEONE_KERNEL_ARGS) {
    op_prefill_rms_norm_rope(f0, f1, f4, f5, args, gid);
}

kernel void leone_rms_norm_residual(LEONE_KERNEL_ARGS) {
    op_rms_norm_residual(f0, f1, f2, f5, args, gid);
}

kernel void leone_rms_norm_residual_store(LEONE_KERNEL_ARGS) {
    op_rms_norm_residual_store(f0, f1, f2, f3, f5, args, gid);
}

kernel void leone_rope(LEONE_KERNEL_ARGS) {
    op_rope(f1, f4, args, gid);
}

kernel void leone_swiglu(LEONE_KERNEL_ARGS) {
    op_swiglu(f0, f1, f2, gid);
}

kernel void leone_residual_add(LEONE_KERNEL_ARGS) {
    op_residual_add(f0, f1, f2, gid);
}

kernel void leone_kv_append(LEONE_KERNEL_ARGS) {
    op_kv_append(f0, f2, h1, h2, args, gid);
}

kernel void leone_kv_append_chunk(LEONE_KERNEL_ARGS) {
    op_kv_append_chunk(f0, f2, h1, h2, args, gid);
}

kernel void leone_attention_decode(
    LEONE_REDUCTION_KERNEL_ARGS,
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_simdgroup [[threads_per_simdgroup]]
) {
    threadgroup float partial[256];
    threadgroup float state[1];
    uint lane = gid.x % 256;
    AttentionContiguousKv kv = {
        h0,
        h1,
        args.max_context,
        args.head_dim
    };
    attention_dispatch<false>(
        f0,
        f1,
        kv,
        args,
        partial,
        state,
        lane,
        simd_lane,
        simdgroup,
        threads_per_simdgroup,
        gid.x,
        group.x
    );
}

kernel void leone_attention_prefill(
    LEONE_REDUCTION_KERNEL_ARGS,
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_simdgroup [[threads_per_simdgroup]]
) {
    threadgroup float partial[256];
    threadgroup float state[1];
    uint lane = gid.x % 256;
    AttentionContiguousKv kv = {
        h0,
        h1,
        args.max_context,
        args.head_dim
    };
    attention_dispatch<true>(
        f0,
        f1,
        kv,
        args,
        partial,
        state,
        lane,
        simd_lane,
        simdgroup,
        threads_per_simdgroup,
        gid.x,
        group.x
    );
}

kernel void leone_attention_decode_spans(
    LEONE_SPAN_KERNEL_ARGS,
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_simdgroup [[threads_per_simdgroup]]
) {
    threadgroup float partial[256];
    threadgroup float state[1];
    uint lane = gid.x % 256;
    AttentionSpanKv kv = {
        u0,
        h0,
        h2,
        h4,
        h6,
        h1,
        h3,
        h5,
        h7,
        args.row,
        args.head_dim
    };
    attention_dispatch<false>(
        f0,
        f1,
        kv,
        args,
        partial,
        state,
        lane,
        simd_lane,
        simdgroup,
        threads_per_simdgroup,
        gid.x,
        group.x
    );
}

kernel void leone_attention_prefill_spans(
    LEONE_SPAN_KERNEL_ARGS,
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_simdgroup [[threads_per_simdgroup]]
) {
    threadgroup float partial[256];
    threadgroup float state[1];
    uint lane = gid.x % 256;
    AttentionSpanKv kv = {
        u0,
        h0,
        h2,
        h4,
        h6,
        h1,
        h3,
        h5,
        h7,
        args.row,
        args.head_dim
    };
    attention_dispatch<true>(
        f0,
        f1,
        kv,
        args,
        partial,
        state,
        lane,
        simd_lane,
        simdgroup,
        threads_per_simdgroup,
        gid.x,
        group.x
    );
}

inline void op_kv_copy_span(
    device const half *source,
    device half *destination,
    constant DispatchArgs &args,
    uint gid
) {
    uint elements_per_token = args.n_head_kv * args.head_dim;
    uint token = gid / elements_per_token;
    uint head_element = gid % elements_per_token;
    uint head = head_element / args.head_dim;
    uint column = head_element % args.head_dim;
    uint source_index = (head * args.row + token) * args.head_dim + column;
    uint destination_index =
        (head * args.max_context + args.start_position + token) * args.head_dim + column;
    destination[destination_index] = source[source_index];
}

kernel void leone_kv_copy_span(LEONE_KERNEL_ARGS) {
    op_kv_copy_span(h0, h1, args, gid);
}

kernel void leone_attention_batch_fixed_tile(
    device const float *queries [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const half *keys [[buffer(5)]],
    device const half *values [[buffer(6)]],
    device const uint *tiles [[buffer(8)]],
    device const uint *positions [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    uint gid [[thread_position_in_grid]]) {
    batch_fixed_tile_body(queries, output, keys, values, tiles, positions, args, gid);
}

kernel void leone_attention_batch_shared(
    device const float *queries [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const half *keys [[buffer(5)]],
    device const half *values [[buffer(6)]],
    device const uint *tiles [[buffer(8)]],
    device const uint *groups [[buffer(9)]],
    device const uint *row_ids [[buffer(10)]],
    device const uint *positions [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads_per_group [[threads_per_threadgroup]],
    uint group_index [[threadgroup_position_in_grid]]) {
    shared_batch_body(queries, output, keys, values, tiles, groups, row_ids,
                      positions, args, shared, thread_index, threads_per_group,
                      group_index);
}

kernel void leone_attention_batch_fixed_shared(
    device const float *queries [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const half *keys [[buffer(5)]],
    device const half *values [[buffer(6)]],
    device const uint *tiles [[buffer(8)]],
    device const uint *groups [[buffer(9)]],
    device const uint *row_ids [[buffer(10)]],
    device const uint *positions [[buffer(11)]],
    constant DispatchArgs &args [[buffer(12)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads_per_group [[threads_per_threadgroup]],
    uint group_index [[threadgroup_position_in_grid]]) {
    shared_batch_body(queries, output, keys, values, tiles, groups, row_ids,
                      positions, args, shared, thread_index, threads_per_group,
                      group_index);
}

kernel void leone_embed_gather(LEONE_KERNEL_ARGS) {
    op_embed_gather(bytes0, f1, u0, args, gid);
}

kernel void leone_embed_gather_batch(LEONE_KERNEL_ARGS) {
    op_embed_gather_batch(bytes0, f1, u0, args, gid);
}

kernel void leone_copy_row(LEONE_KERNEL_ARGS) {
    op_copy_row(f0, f1, args, gid);
}

kernel void leone_write_row(LEONE_KERNEL_ARGS) {
    op_write_row(f0, f1, args, gid);
}

kernel void leone_argmax(LEONE_KERNEL_ARGS) {
    threadgroup float partial_values[256];
    threadgroup uint partial_indices[256];
    op_argmax(f0, u0, args, partial_values, partial_indices, gid);
}

kernel void leone_increment(LEONE_KERNEL_ARGS) {
    op_increment(u0);
}
