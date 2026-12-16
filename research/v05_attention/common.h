#pragma once
#include "ie_cuda.cu"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace experiment {
constexpr uint32_t kHeads = 16;
constexpr uint32_t kKvHeads = 4;
constexpr uint32_t kDim = 256;
constexpr uint64_t kSeed = 0x5eeda771ULL;

struct CudaError : std::runtime_error {
    int code;
    CudaError(cudaError_t error, const char *expression, const char *file, int line)
        : std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": " + expression + ": " + cudaGetErrorString(error)),
          code(static_cast<int>(error)) {}
};

inline void cuda_check(cudaError_t error, const char *expression, const char *file, int line) {
    if (error != cudaSuccess) throw CudaError(error, expression, file, line);
}
#define CUDA_CHECK(expression) \
    ::experiment::cuda_check(static_cast<cudaError_t>(expression), #expression, __FILE__, __LINE__)

__host__ __device__ inline uint64_t hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ inline float random_signed(uint64_t seed, uint64_t tensor, uint64_t index) {
    const uint64_t bits = hash64(seed ^ hash64(tensor) ^ hash64(index));
    return static_cast<float>(bits >> 40) * (2.0f / 16777215.0f) - 1.0f;
}

__host__ __device__ inline __half to_half(float value) { return __float2half_rn(value); }
__host__ __device__ inline double from_half(__half value) { return static_cast<double>(__half2float(value)); }

class Json {
    std::string text_;
    explicit Json(std::string text, int) : text_(std::move(text)) {}
public:
    Json() : text_("null") {}
    Json(bool value) : text_(value ? "true" : "false") {}
    Json(double value) {
        if (!std::isfinite(value)) { text_ = "null"; return; }
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.17g", value);
        text_ = buffer;
    }
    Json(uint32_t value) : Json(static_cast<double>(value)) {}
    Json(uint64_t value) : Json(static_cast<double>(value)) {}
    Json(int value) : Json(static_cast<double>(value)) {}
    Json(const char *value) : Json(std::string(value)) {}
    Json(const std::string &value) : text_("\"") {
        for (unsigned char c : value) {
            if (c == '"' || c == '\\') { text_ += '\\'; text_ += c; }
            else if (c < 32) {
                char buffer[7];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                text_ += buffer;
            } else text_ += c;
        }
        text_ += '"';
    }
    static Json array(const std::vector<Json> &values) {
        std::string text = "[";
        for (const auto &value : values) {
            if (text.size() > 1) text += ',';
            text += value.text_;
        }
        return Json(text + "]", 0);
    }
    template <class T> static Json numbers(const std::vector<T> &values) {
        std::vector<Json> items;
        for (T value : values) items.emplace_back(value);
        return array(items);
    }
    static Json object(std::initializer_list<std::pair<std::string, Json>> fields) {
        std::string text = "{";
        for (const auto &field : fields) {
            if (text.size() > 1) text += ',';
            text += Json(field.first).text_ + ":" + field.second.text_;
        }
        return Json(text + "}", 0);
    }
    const std::string &str() const { return text_; }
};

template <class F> void parallel_for(size_t count, F function) {
    const size_t threads = std::min(count, static_cast<size_t>(
        std::max(1u, std::thread::hardware_concurrency())));
    std::atomic<size_t> next{0};
    std::exception_ptr failure;
    std::mutex mutex;
    std::vector<std::thread> workers;
    auto worker = [&] {
        try {
            for (size_t i = next.fetch_add(1); i < count; i = next.fetch_add(1)) function(i);
        } catch (...) {
            std::lock_guard<std::mutex> guard(mutex);
            if (!failure) failure = std::current_exception();
            next.store(count);
        }
    };
    try {
        for (size_t i = 0; i < threads; ++i) workers.emplace_back(worker);
    } catch (...) {
        next.store(count);
        for (auto &thread : workers) thread.join();
        throw;
    }
    for (auto &thread : workers) thread.join();
    if (failure) std::rethrow_exception(failure);
}

struct HostSpan {
    uint32_t logical_start;
    uint32_t mapped_tokens;
    uint32_t capacity_tokens;
    std::vector<__half> key;
    std::vector<__half> value;
};
using Views = std::vector<std::vector<uint32_t>>;

inline size_t kv_index(uint32_t head, uint32_t capacity, uint32_t local) {
    return (static_cast<size_t>(head) * capacity + local) * kDim;
}

inline uint32_t visible_tokens(const HostSpan &span, uint32_t position) {
    if (position < span.logical_start) return 0;
    return std::min<uint64_t>(span.mapped_tokens, uint64_t(position) - span.logical_start + 1);
}

// Scores retain span order, so the reference reduction does not depend on planning.
inline std::vector<double> oracle_one(const float *query, uint32_t head,
                                     const std::vector<uint32_t> &view, uint32_t position,
                                     const std::vector<HostSpan> &spans) {
    std::vector<double> scores;
    double maximum = -std::numeric_limits<double>::infinity();
    for (uint32_t id : view) {
        const auto &span = spans.at(id);
        for (uint32_t token = 0; token < visible_tokens(span, position); ++token) {
            const size_t base = kv_index(head / 4, span.capacity_tokens, token);
            double score = 0;
            for (uint32_t d = 0; d < kDim; ++d) score += double(query[d]) * from_half(span.key[base + d]);
            score *= 1.0 / 16.0;
            scores.push_back(score);
            maximum = std::max(maximum, score);
        }
    }
    if (scores.empty()) throw std::runtime_error("oracle view has no visible tokens");
    std::vector<double> output(kDim, 0.0);
    double sum = 0;
    size_t index = 0;
    for (uint32_t id : view) {
        const auto &span = spans.at(id);
        for (uint32_t token = 0; token < visible_tokens(span, position); ++token) {
            const double weight = std::exp(scores[index++] - maximum);
            sum += weight;
            const size_t base = kv_index(head / 4, span.capacity_tokens, token);
            for (uint32_t d = 0; d < kDim; ++d) output[d] += weight * from_half(span.value[base + d]);
        }
    }
    for (double &value : output) value /= sum;
    return output;
}

inline std::vector<double> oracle(const std::vector<float> &query, const Views &views,
                                  const std::vector<uint32_t> &positions,
                                  const std::vector<HostSpan> &spans,
                                  const std::vector<uint32_t> &checked_rows) {
    std::vector<double> output(checked_rows.size() * kHeads * kDim);
    parallel_for(checked_rows.size() * kHeads, [&](size_t task) {
        const uint32_t row = checked_rows[task / kHeads];
        const uint32_t head = task % kHeads;
        const auto values = oracle_one(query.data() + (size_t(row) * kHeads + head) * kDim,
                                       head, views.at(row), positions.at(row), spans);
        std::copy(values.begin(), values.end(), output.begin() + task * kDim);
    });
    return output;
}

// This reference uses logical-token lookup and online rescaling independently
// of the two-pass reference's span traversal and score buffer.
inline std::vector<double> naive_online(const float *query, uint32_t head,
                                       const std::vector<uint32_t> &view, uint32_t position,
                                       const std::vector<HostSpan> &spans) {
    std::vector<double> result(kDim, 0);
    double maximum = -std::numeric_limits<double>::infinity();
    double denominator = 0;
    for (uint32_t token = 0; token <= position; ++token) {
        const HostSpan *found = nullptr;
        for (uint32_t id : view) {
            const auto &candidate = spans.at(id);
            if (token >= candidate.logical_start &&
                token - candidate.logical_start < candidate.mapped_tokens) found = &candidate;
        }
        if (!found) throw std::runtime_error("online reference found a gap");
        const size_t offset = ((size_t(head / 4) * found->capacity_tokens) +
                               token - found->logical_start) * 256;
        double dot = 0;
        for (size_t d = 0; d < 256; ++d) dot += double(query[d]) * double(__half2float(found->key[offset + d]));
        const double score = dot / std::sqrt(256.0);
        const double new_maximum = std::max(maximum, score);
        const double old_weight = std::exp(maximum - new_maximum);
        const double new_weight = std::exp(score - new_maximum);
        denominator = denominator * old_weight + new_weight;
        for (size_t d = 0; d < 256; ++d) {
            result[d] = result[d] * old_weight + new_weight * double(__half2float(found->value[offset + d]));
        }
        maximum = new_maximum;
    }
    for (double &value : result) value /= denominator;
    return result;
}

inline std::vector<uint32_t> row_indices(uint32_t count) {
    std::vector<uint32_t> rows(count);
    std::iota(rows.begin(), rows.end(), 0u);
    return rows;
}

inline double oracle_self_test_error(const std::vector<float> &query, const Views &views,
                                      const std::vector<uint32_t> &positions,
                                      const std::vector<HostSpan> &spans,
                                      const std::vector<double> &expected) {
    double error = 0;
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t head = 0; head < kHeads; ++head) {
            const size_t base = (row * kHeads + head) * kDim;
            const auto actual = naive_online(query.data() + base, head, views[row], positions[row], spans);
            for (uint32_t d = 0; d < kDim; ++d) {
                const double difference = std::abs(actual[d] - expected[base + d]);
                if (!std::isfinite(difference)) throw std::runtime_error("nonfinite FP64 self-test result");
                error = std::max(error, difference);
            }
        }
    }
    return error;
}

inline Json oracle_self_test() {
    std::vector<HostSpan> spans;
    for (uint32_t s = 0; s < 2; ++s) {
        HostSpan span{s * 3, s == 0 ? 3u : 4u, 9, {}, {}};
        span.key.resize(kKvHeads * span.capacity_tokens * kDim);
        span.value.resize(span.key.size());
        for (size_t i = 0; i < span.key.size(); ++i) {
            span.key[i] = to_half(random_signed(kSeed, 1 + 2 * s, i));
            span.value[i] = to_half(random_signed(kSeed, 2 + 2 * s, i));
        }
        spans.push_back(std::move(span));
    }
    std::vector<float> query(4 * kHeads * kDim);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = random_signed(kSeed, 0, i) * ((i / kDim) % kHeads < 8 ? 0.5f : 6.0f);
    }
    const Views views(4, {0, 1});
    const std::vector<uint32_t> positions{0, 2, 3, 6};
    const auto expected = oracle(query, views, positions, spans, row_indices(4));
    const double error = oracle_self_test_error(query, views, positions, spans, expected);
    if (!std::isfinite(error) || error > 1e-12) throw std::runtime_error("FP64 oracle self-test failed");
    return Json::object({{"name", "oracle_self_test"}, {"pass", true}, {"max_abs_error", error},
                         {"tolerance", 1e-12}, {"checked_elements", uint32_t(expected.size())}});
}

struct Plan {
    std::vector<AttentionRowsWork> work;
    std::vector<uint32_t> split_count;
    std::vector<std::vector<uint32_t>> split_chunks;
    uint32_t shared_items = 0;
    uint32_t private_items = 0;
};

inline uint64_t checked_view_span_end(uint32_t id, const std::vector<AttentionRowsSpan> &spans,
                                      uint64_t end) {
    if (id >= spans.size()) throw std::runtime_error("span index out of range");
    const auto &span = spans[id];
    if (span.logical_start != end || span.mapped_tokens == 0 ||
        span.mapped_tokens > span.capacity_tokens) throw std::runtime_error("invalid gap-free span view");
    end += span.mapped_tokens;
    if (end > UINT32_MAX) throw std::runtime_error("span view exceeds uint32 range");
    return end;
}

inline std::vector<uint32_t> validate_view(const std::vector<uint32_t> &view,
                                         const std::vector<AttentionRowsSpan> &spans,
                                         uint32_t shared_tokens) {
    uint64_t end = 0;
    std::vector<uint32_t> leading;
    bool boundary = shared_tokens == 0;
    if (view.empty())
        throw std::runtime_error("invalid row view span count");
    for (uint32_t id : view) {
        end = checked_view_span_end(id, spans, end);
        if (end <= shared_tokens) leading.push_back(id);
        if (end == shared_tokens) boundary = true;
    }
    if (!boundary) throw std::runtime_error("shared_tokens is not a span boundary in every row");
    return leading;
}

inline uint32_t block_chunks(uint32_t chunks) {
    uint32_t block = 1;
    const uint32_t needed = (chunks + kAttentionRowsTargetSplits - 1) / kAttentionRowsTargetSplits;
    while (block < needed && block < kAttentionRowsMaxBlockChunks) block *= 2;
    return block;
}

inline uint32_t aligned_chunks(uint32_t first, uint32_t remaining, uint32_t maximum) {
    while (maximum > remaining || first % maximum != 0) maximum /= 2;
    return maximum;
}

inline void append_chunk_range(Plan &plan, std::vector<AttentionRowsWork> &private_work,
                               uint32_t row, uint32_t rows, uint32_t first,
                               uint32_t end, bool shared) {
    const uint32_t maximum = block_chunks(end - first);
    while (first < end) {
        const uint32_t chunks = aligned_chunks(first, end - first, maximum);
        const uint32_t split = plan.split_count[row]++;
        plan.split_chunks[row].push_back(chunks);
        if (!shared || row == 0) {
            for (uint32_t head = 0; head < kKvHeads; ++head) {
                AttentionRowsWork item{first * kAttentionRowsMinSplitTiles,
                    chunks * kAttentionRowsMinSplitTiles, shared ? 0u : row,
                    shared ? rows : 1u, head, split};
                (shared ? plan.work : private_work).push_back(item);
            }
        }
        first += chunks;
    }
}

inline void append_row_work(Plan &plan, std::vector<AttentionRowsWork> &private_work,
                            uint32_t row, uint32_t rows, uint32_t tokens,
                            uint32_t shared_tokens) {
    constexpr uint32_t chunk_tokens = kAttentionRowsTile * kAttentionRowsMinSplitTiles;
    const uint32_t shared = shared_tokens / chunk_tokens;
    const uint32_t private_start = (shared_tokens + chunk_tokens - 1) / chunk_tokens;
    const uint32_t end = (tokens + chunk_tokens - 1) / chunk_tokens;
    append_chunk_range(plan, private_work, row, rows, 0, shared, true);
    append_chunk_range(plan, private_work, row, rows, shared, private_start, true);
    append_chunk_range(plan, private_work, row, rows, private_start, end, false);
}

inline Plan plan_rows(const Views &views, const std::vector<AttentionRowsSpan> &spans,
                      uint32_t shared_tokens) {
    if (views.empty() || views.size() > kAttentionRowsMaxRows) throw std::runtime_error("invalid row count");
    const auto leading = validate_view(views[0], spans, shared_tokens);
    for (const auto &view : views) {
        if (validate_view(view, spans, shared_tokens) != leading) throw std::runtime_error("false shared_tokens claim");
    }
    Plan plan;
    plan.split_count.resize(views.size(), 0);
    plan.split_chunks.resize(views.size());
    std::vector<AttentionRowsWork> private_work;
    for (uint32_t row = 0; row < views.size(); ++row) {
        const auto &last = spans.at(views[row].back());
        append_row_work(plan, private_work, row, views.size(),
                        last.logical_start + last.mapped_tokens, shared_tokens);
    }
    plan.shared_items = plan.work.size();
    plan.private_items = private_work.size();
    plan.work.insert(plan.work.end(), private_work.begin(), private_work.end());
    return plan;
}

template <class T> class DeviceBuffer {
    T *data_ = nullptr;
    size_t size_ = 0;
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t size) : size_(size) {
        if (size) CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&data_), size * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T> &values) : DeviceBuffer(values.size()) { upload(values); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    T *get() const { return data_; }
    size_t size() const { return size_; }
    void upload(const std::vector<T> &values) {
        if (values.size() != size_) throw std::runtime_error("upload size mismatch");
        if (size_) CUDA_CHECK(cudaMemcpy(data_, values.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> values(size_);
        if (size_) CUDA_CHECK(cudaMemcpy(values.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }
};

static __global__ void fill_query(float *data, size_t count, uint64_t seed, uint64_t tensor) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(blockDim.x) * gridDim.x) {
        const float amplitude = (i / kDim) % kHeads < 8 ? 0.5f : 6.0f;
        data[i] = random_signed(seed, tensor, i) * amplitude;
    }
}

static __global__ void fill_half(__half *data, size_t count, uint64_t seed, uint64_t tensor) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(blockDim.x) * gridDim.x) data[i] = to_half(random_signed(seed, tensor, i));
}

// One spike per query head of each GQA group uses row zero's sign pattern.
static __global__ void plant_spikes(__half *key, uint32_t capacity, uint32_t prefix_tokens,
                                    const float *query) {
    const uint32_t head = blockIdx.x;
    const uint32_t token = (head % 4 + 1) * (prefix_tokens / 5);
    const uint32_t d = threadIdx.x;
    key[(size_t(head / 4) * capacity + token) * kDim + d] =
        to_half(query[head * kDim + d] >= 0 ? 1.0f : -1.0f);
}

inline void generate_query(DeviceBuffer<float> &query, uint64_t seed, uint64_t tensor = 0) {
    fill_query<<<std::min<size_t>(4096, (query.size() + 255) / 256), 256>>>(query.get(), query.size(), seed, tensor);
    CUDA_CHECK(cudaGetLastError());
}

struct DeviceSpan {
    DeviceBuffer<__half> key;
    DeviceBuffer<__half> value;
    AttentionRowsSpan descriptor;
    DeviceSpan(uint32_t start, uint32_t mapped, uint32_t capacity, uint64_t seed, uint64_t tensor)
        : key(size_t(kKvHeads) * capacity * kDim), value(key.size()),
          descriptor{key.get(), value.get(), start, mapped, capacity} {
        const uint32_t grid = std::min<size_t>(4096, (key.size() + 255) / 256);
        fill_half<<<grid, 256>>>(key.get(), key.size(), seed, tensor);
        CUDA_CHECK(cudaGetLastError());
        fill_half<<<grid, 256>>>(value.get(), value.size(), seed, tensor + 1);
        CUDA_CHECK(cudaGetLastError());
    }
    HostSpan download() const {
        return {descriptor.logical_start, descriptor.mapped_tokens, descriptor.capacity_tokens,
                key.download(), value.download()};
    }
};

struct ErrorStats {
    double maximum = 0;
    double mean = 0;
    bool finite = true;
};

inline ErrorStats output_error(const std::vector<float> &output, const std::vector<double> &expected,
                               const std::vector<uint32_t> &rows) {
    ErrorStats stats;
    size_t index = 0;
    for (uint32_t row : rows) {
        for (size_t i = 0; i < kHeads * kDim; ++i) {
            const double error = std::abs(double(output.at(size_t(row) * kHeads * kDim + i)) - expected.at(index++));
            stats.finite = stats.finite && std::isfinite(error);
            stats.maximum = std::max(stats.maximum, error);
            stats.mean += error;
        }
    }
    if (index != expected.size() || index == 0) throw std::runtime_error("oracle output size mismatch");
    stats.mean /= index;
    return stats;
}

inline Json error_check(const std::string &name, const ErrorStats &error,
                         double max_tolerance, double mean_tolerance,
                         const std::vector<uint32_t> &rows) {
    return Json::object({{"name", name}, {"kind", "oracle"},
        {"pass", error.finite && error.maximum <= max_tolerance && error.mean <= mean_tolerance},
        {"finite", error.finite}, {"max_abs_error", error.maximum}, {"mean_abs_error", error.mean},
        {"checked_rows", Json::numbers(rows)}, {"checked_heads", kHeads},
        {"checked_elements", uint64_t(rows.size() * kHeads * kDim)}});
}

struct Samples {
    std::vector<double> us;
    double median = 0;
    double minimum = 0;
    double maximum = 0;
    void finish() {
        if (us.empty()) throw std::runtime_error("empty timing samples");
        auto sorted = us;
        std::sort(sorted.begin(), sorted.end());
        minimum = sorted.front();
        maximum = sorted.back();
        median = (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2;
        if (!(minimum > 0) || !std::isfinite(maximum)) throw std::runtime_error("invalid timing sample");
    }
};

class Event {
    cudaEvent_t event_ = nullptr;
public:
    Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() { if (event_) cudaEventDestroy(event_); }
    cudaEvent_t get() const { return event_; }
};

template <class F> Samples measure(uint32_t calls, F launch) {
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t layer = 0; layer < calls; ++layer) launch(layer);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    Event start, end;
    Samples samples;
    for (uint32_t repetition = 0; repetition < 5; ++repetition) {
        CUDA_CHECK(cudaEventRecord(start.get()));
        for (uint32_t layer = 0; layer < calls; ++layer) launch(layer);
        CUDA_CHECK(cudaEventRecord(end.get()));
        CUDA_CHECK(cudaEventSynchronize(end.get()));
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.get(), end.get()));
        samples.us.push_back(double(milliseconds) * 1000 / calls);
    }
    samples.finish();
    return samples;
}

struct Options {
    bool correctness = true;
    bool timing = true;
    bool self_test = false;
};

inline Options parse_options(int argc, char **argv) {
    Options options;
    if (argc > 2) throw std::runtime_error("select at most one mode flag");
    if (argc == 1) return options;
    const std::string flag = argv[1];
    if (flag == "--correctness-only") options.timing = false;
    else if (flag == "--timing-only") options.correctness = false;
    else if (flag == "--oracle-self-test") { options.self_test = true; options.timing = false; }
    else throw std::runtime_error("unknown flag: " + flag);
    return options;
}

inline const char *result_mode(const Options &options) {
    return options.self_test ? "oracle_self_test" : !options.correctness ? "timing_only" :
           !options.timing ? "correctness_only" : "both";
}

struct Report {
    std::vector<Json> checks;
    std::vector<Json> timings;
    std::vector<Json> errors;
    bool oracle_pass = true;
    bool correctness_pass = true;
    bool performance_pass = false;
    bool correctness_complete = false;
    bool timing_complete = false;
    Json criteria;
    Json tolerances;
    void add_oracle(const std::string &name, const ErrorStats &stats, double maximum, double mean,
                    const std::vector<uint32_t> &rows) {
        checks.push_back(error_check(name, stats, maximum, mean, rows));
        oracle_pass = oracle_pass && stats.finite && stats.maximum <= maximum && stats.mean <= mean;
        correctness_pass = correctness_pass && oracle_pass;
    }
    void add_check(const std::string &name, bool pass) {
        checks.push_back(Json::object({{"name", name}, {"kind", "bitwise"}, {"pass", pass}}));
        correctness_pass = correctness_pass && pass;
    }
    Json result_summary(const Options &options, bool quality) const {
        const bool passed = quality && errors.empty() && (!options.timing || (timing_complete && performance_pass));
        return Json::object({
            {"oracle_pass", options.correctness ? Json(correctness_complete && oracle_pass) : Json()},
            {"correctness_pass", options.correctness ? Json(quality) : Json()},
            {"performance_pass", options.timing ? Json(timing_complete && performance_pass) : Json()},
            {"overall_pass", passed}});
    }
    Json result(const char *experiment, const Options &options) const {
        const bool quality = options.correctness && correctness_complete && correctness_pass;
        const Json summary = result_summary(options, quality);
        return Json::object({{"experiment", experiment},
            {"mode", result_mode(options)},
            {"quality", quality ? "verified" : "unverified"}, {"checks", Json::array(checks)},
            {"timings", Json::array(timings)}, {"errors", Json::array(errors)},
            {"correctness_complete", correctness_complete}, {"timing_complete", timing_complete},
            {"timing_skipped", options.timing && !timing_complete}, {"tolerances", tolerances},
            {"criteria", criteria}, {"summary", summary}});
    }
};

template <class F> int harness_main(const char *name, int argc, char **argv, F run) {
    Options options;
    Report report;
    try {
        options = parse_options(argc, argv);
        if (options.correctness) report.checks.push_back(oracle_self_test());
        run(options, report);
    } catch (const CudaError &error) {
        std::fprintf(stderr, "%s\n", error.what());
        report.errors.push_back(Json::object({{"message", error.what()}, {"cuda_error", error.code}}));
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        report.errors.push_back(Json::object({{"message", error.what()}}));
    }
    std::puts(report.result(name, options).str().c_str());
    const bool correctness_ok = !options.correctness || (report.correctness_complete && report.correctness_pass);
    return report.errors.empty() && correctness_ok ? 0 : 1;
}
}
