// Part of ie_cuda.cu, included inside its anonymous namespace; not a standalone header.
struct PrefillMatmulKey {
    size_t m;
    size_t n;
    size_t k;
    int batch_count;
    int64_t a_stride;
    int64_t b_stride;
    int64_t d_stride;
    bool transpose_b;

    bool operator<(const PrefillMatmulKey &other) const {
        return std::tie(m, n, k, batch_count, a_stride, b_stride, d_stride,
                        transpose_b) <
               std::tie(other.m, other.n, other.k, other.batch_count,
                        other.a_stride, other.b_stride, other.d_stride,
                        other.transpose_b);
    }
};

struct LeoneCublasLt {
    cublasLtHandle_t handle = nullptr;
    std::map<PrefillMatmulKey, cublasLtMatmulAlgo_t> algorithms;
};

struct __align__(4) Q8_1Block {
    __half2 ds;
    int8_t qs[kQ8BlockElements];
};

static_assert(sizeof(Q8_1Block) == 36);

struct __align__(2) Q8KVBlock {
    __half d;
    int8_t qs[kQ8BlockElements];
};

static_assert(sizeof(Q8KVBlock) == 34);

struct __align__(2) Q8ZeroBlock {
    __half d;
    int8_t qs[kQ8BlockElements];
};

static_assert(sizeof(Q8ZeroBlock) == 34);

__device__ __forceinline__ float q8_0_value(const Q8ZeroBlock *weights,
                                           size_t index) {
    const Q8ZeroBlock &block = weights[index / kQ8BlockElements];
    return __half2float(block.d) *
           static_cast<float>(block.qs[index % kQ8BlockElements]);
}

struct KvSpanDescriptor {
    const void *key;
    const void *value;
    size_t logical_start;
    size_t mapped_tokens;
    size_t capacity_tokens;
};

struct BatchDecodeRow {
    const float *query;
    float *output;
    const uint32_t *position;
    uint32_t host_position;
    uint32_t spans_offset;
    uint32_t span_count;
    uint32_t device_position;
};

struct BatchDecodeGroup {
    uint32_t row_offset;
    uint32_t row_count;
    uint32_t shared_span_offset;
    uint32_t shared_span_count;
    uint32_t query_head;
    uint32_t kv_head;
};

__device__ __forceinline__ void record_span_error(
    uint32_t *error,
    size_t position,
    size_t start,
    size_t end,
    uint32_t kind) {
    if (atomicCAS(error, 0, 1) != 0) {
        return;
    }
    error[1] = static_cast<uint32_t>(position);
    error[2] = static_cast<uint32_t>(start);
    error[3] = static_cast<uint32_t>(start >> 32);
    error[4] = static_cast<uint32_t>(end);
    error[5] = static_cast<uint32_t>(end >> 32);
    error[6] = kind;
}

// Span tables come from `KvReadView` (or a contiguous range of one), so
// `logical_start` ascends and mapped ranges do not overlap. The binary search
// takes the last span that starts at or before `position`.
__device__ __forceinline__ const KvSpanDescriptor *find_kv_span(
    const KvSpanDescriptor *spans,
    size_t span_count,
    size_t position) {
    size_t low = 0;
    size_t high = span_count;
    while (low < high) {
        const size_t middle = low + (high - low) / 2;
        if (spans[middle].logical_start <= position) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low == 0) {
        return nullptr;
    }
    const KvSpanDescriptor &span = spans[low - 1];
    return position - span.logical_start < span.mapped_tokens ? &span : nullptr;
}

__device__ __forceinline__ size_t span_cache_index(
    const KvSpanDescriptor &span,
    size_t head,
    size_t head_dim,
    size_t position,
    size_t dimension) {
    const size_t local_position = position - span.logical_start;
    return (head * span.capacity_tokens + local_position) * head_dim + dimension;
}

__device__ __forceinline__ bool span_position_in_capacity(
    const KvSpanDescriptor &span,
    size_t position) {
    return position >= span.logical_start &&
           position - span.logical_start < span.capacity_tokens;
}

__device__ __forceinline__ float q8_kv_value(const void *cache,
                                              size_t index) {
    const Q8KVBlock &block =
        static_cast<const Q8KVBlock *>(cache)[index / kQ8BlockElements];
    return __half2float(block.d) *
           static_cast<float>(block.qs[index % kQ8BlockElements]);
}

struct DecodeGraph {
    cudaGraphExec_t executable;
};

__device__ __forceinline__ float half_from_bytes(const uint8_t *source) {
    __half_raw raw;
    raw.x = static_cast<uint16_t>(source[0]) |
            (static_cast<uint16_t>(source[1]) << 8);
    return __half2float(raw);
}

__device__ __forceinline__ float dequant_q4_repacked_value(
    const uint8_t *codes,
    const uint8_t *metadata,
    int index) {
    const float d = half_from_bytes(metadata);
    const float dmin = half_from_bytes(metadata + 2);
    const int group = index / 64;
    const int within = index % 64;
    const int half = within / 32;
    const int original = within % 32;
    const int striped = (original % 16) / 4 * 8 +
                        original / 16 * 4 + original % 4;
    const uint8_t packed = codes[group * 32 + striped];
    const int quant = half == 0 ? packed & 15 : packed >> 4;
    const uint32_t parameters =
        static_cast<uint32_t>(metadata[4 + group]) |
        (static_cast<uint32_t>(metadata[8 + group]) << 8) |
        (static_cast<uint32_t>(metadata[12 + group]) << 16);
    const int scale = static_cast<int>(
        (parameters >> (6 * half)) & 63);
    const int minimum = static_cast<int>(
        (parameters >> (12 + 6 * half)) & 63);
    return d * static_cast<float>(scale) * static_cast<float>(quant) -
           dmin * static_cast<float>(minimum);
}

__device__ __forceinline__ float dequant_q6_value(const uint8_t *block,
                                                   int index) {
    const int half = index / 128;
    const int within = index % 128;
    const int group = within / 32;
    const int lane = within % 32;
    const int low_index = half * 64 + lane + ((group & 1) == 0 ? 0 : 32);
    const uint8_t low_byte = block[low_index];
    const int low = group < 2 ? low_byte & 15 : low_byte >> 4;
    const uint8_t high_byte = block[128 + half * 32 + lane];
    const int high = (high_byte >> (group * 2)) & 3;
    const int quant = (low | (high << 4)) - 32;
    const int scale_index = half * 8 + lane / 16 + group * 2;
    const int scale = static_cast<int8_t>(block[192 + scale_index]);
    const float d = half_from_bytes(block + 208);
    return d * static_cast<float>(scale) * static_cast<float>(quant);
}

__device__ __forceinline__ void store_u32_bytes(uint8_t *destination,
                                                uint32_t value) {
    destination[0] = static_cast<uint8_t>(value);
    destination[1] = static_cast<uint8_t>(value >> 8);
    destination[2] = static_cast<uint8_t>(value >> 16);
    destination[3] = static_cast<uint8_t>(value >> 24);
}

__device__ __forceinline__ void load_q6_block(const uint8_t *source,
                                               uint8_t *destination) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(source);
    const int prefix = static_cast<int>((16 - (address & 15)) & 15);
    const int vector_count = (kQ6BlockBytes - prefix) / 16;
    const int vector_bytes = vector_count * 16;
    const int suffix = kQ6BlockBytes - prefix - vector_bytes;

    if (threadIdx.x < prefix) {
        destination[threadIdx.x] = source[threadIdx.x];
    }
    if (threadIdx.x < vector_count) {
        const uint4 value = *reinterpret_cast<const uint4 *>(
            source + prefix + threadIdx.x * 16);
        uint8_t *target = destination + prefix + threadIdx.x * 16;
        store_u32_bytes(target, value.x);
        store_u32_bytes(target + 4, value.y);
        store_u32_bytes(target + 8, value.z);
        store_u32_bytes(target + 12, value.w);
    }
    if (threadIdx.x < suffix) {
        const int offset = prefix + vector_bytes + threadIdx.x;
        destination[offset] = source[offset];
    }
}
