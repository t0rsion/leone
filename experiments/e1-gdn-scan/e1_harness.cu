#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../crates/leone-cuda/cuda/hybrid.cuh"
#include "../../crates/leone-cuda/cuda/gdn_scan.cuh"

namespace {

constexpr uint32_t kKeyHeads = 16;
constexpr uint32_t kValueHeads = 32;
constexpr uint32_t kKeyDim = 128;
constexpr uint32_t kValueDim = 128;
constexpr uint32_t kWidth = 4;
constexpr uint32_t kColumns = 64;
constexpr size_t kQueryElements = size_t(kKeyHeads) * kKeyDim;
constexpr size_t kValueElements = size_t(kValueHeads) * kValueDim;
constexpr size_t kChannels = 2 * kQueryElements + kValueElements;
constexpr size_t kMatrixElements = size_t(kValueHeads) * kKeyDim * kValueDim;
constexpr size_t kWindowElements = kChannels * kWidth;

void check_cuda(int error, const char *expression, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s (%d)\n", line, expression,
                     cudaGetErrorString(static_cast<cudaError_t>(error)), error);
        exit(1);
    }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression, __LINE__)

struct DeviceMemory {
    std::vector<void *> allocations;

    template <typename T>
    T *allocate(size_t count) {
        T *pointer = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&pointer), count * sizeof(T)));
        allocations.push_back(pointer);
        return pointer;
    }

    float *upload(const std::vector<float> &values) {
        float *pointer = allocate<float>(values.size());
        CUDA_CHECK(cudaMemcpy(pointer, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        return pointer;
    }

    ~DeviceMemory() {
        for (void *pointer : allocations) CUDA_CHECK(cudaFree(pointer));
    }
};

struct Random {
    uint64_t state = UINT64_C(0x9a3b71d654c820ef);

    uint64_t next() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }

    std::vector<float> values(size_t count, float low, float high) {
        std::vector<float> result(count);
        for (float &value : result) {
            const float unit = static_cast<float>(next() >> 40) * 0x1p-24f;
            value = low + (high - low) * unit;
        }
        return result;
    }
};

void compare(const char *name, uint32_t columns, const char *buffer, uint32_t sequence,
             const float *actual, const float *expected, size_t count) {
    std::vector<float> left(count), right(count);
    CUDA_CHECK(cudaMemcpy(left.data(), actual, count * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(right.data(), expected, count * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(left.data(), right.data(), count * sizeof(float)) == 0) return;
    for (size_t index = 0; index < count; ++index) {
        uint32_t a, b;
        std::memcpy(&a, &left[index], sizeof(a));
        std::memcpy(&b, &right[index], sizeof(b));
        if (a != b) {
            std::fprintf(stderr,
                "case=%s columns=%u sequence=%u buffer=%s index=%zu scan=0x%08x oracle=0x%08x\n",
                name, columns, sequence, buffer, index, a, b);
            exit(1);
        }
    }
}

void check_status(const char *name, uint32_t columns, const uint32_t *scan, const uint32_t *oracle) {
    uint32_t a, b;
    CUDA_CHECK(cudaMemcpy(&a, scan, sizeof(a), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&b, oracle, sizeof(b), cudaMemcpyDeviceToHost));
    if (a != 0 || b != 0) {
        std::fprintf(stderr, "case=%s columns=%u buffer=status index=0 scan=0x%08x oracle=0x%08x\n",
                     name, columns, a, b);
        exit(1);
    }
}

struct OracleResult {
    float *matrix;
    float *window;
};

OracleResult run_oracle(DeviceMemory &memory, const leone_gdn_scan::RecurrentRowsLaunch &p,
                        uint32_t sequence, const std::vector<float> &initial_matrix,
                        const std::vector<float> &initial_window, float *output,
                        uint32_t *status, cudaStream_t stream) {
    auto one = p;
    one.sequence_count = 1;
    one.rows = 1;
    one.sequences[0] = {memory.upload(initial_matrix), memory.upload(initial_window), 0, 1};
    one.convolved = memory.allocate<float>(kChannels);
    one.staged_window = memory.allocate<float>(kWindowElements);
    one.decay = memory.allocate<float>(kValueHeads);
    one.gate_beta = memory.allocate<float>(kValueHeads);
    one.query_scale = memory.allocate<float>(kKeyHeads);
    one.key_scale = memory.allocate<float>(kKeyHeads);
    one.status = status;
    const auto &s = p.sequences[sequence];
    for (uint32_t position = 0; position < s.rows; ++position) {
        const size_t row = size_t(s.first_row) + position;
        one.qkv = p.qkv + row * kChannels;
        one.alpha = p.alpha + row * kValueHeads;
        one.beta = p.beta + row * kValueHeads;
        one.output = output + row * kValueElements;
        CUDA_CHECK(ie_launch_recurrent_rows(&one, stream));
    }
    return {one.sequences[0].matrix, one.sequences[0].window};
}

leone_gdn_scan::RecurrentRowsLaunch make_launch(DeviceMemory &memory, Random &random,
        bool tiled, uint32_t rows, uint32_t sequences) {
    leone_gdn_scan::RecurrentRowsLaunch p{};
    p.sequence_count = sequences;
    p.rows = rows;
    p.key_heads = kKeyHeads;
    p.value_heads = kValueHeads;
    p.key_dim = kKeyDim;
    p.value_dim = kValueDim;
    p.width = kWidth;
    p.tiled = tiled;
    p.qkv = memory.upload(random.values(size_t(p.rows) * kChannels, -2.0f, 2.0f));
    p.conv = memory.upload(random.values(kWindowElements, -0.5f, 0.5f));
    p.alpha = memory.upload(random.values(size_t(p.rows) * kValueHeads, -3.0f, 3.0f));
    p.beta = memory.upload(random.values(size_t(p.rows) * kValueHeads, -4.0f, 4.0f));
    p.negative_exp_a = memory.upload(random.values(kValueHeads, -2.0f, -0.01f));
    p.dt_bias = memory.upload(random.values(kValueHeads, -1.0f, 1.0f));
    p.output = memory.allocate<float>(size_t(p.rows) * kValueElements);
    p.convolved = memory.allocate<float>(size_t(p.rows) * kChannels);
    p.staged_window = memory.allocate<float>(size_t(p.sequence_count) * kWindowElements);
    p.decay = memory.allocate<float>(size_t(p.rows) * kValueHeads);
    p.gate_beta = memory.allocate<float>(size_t(p.rows) * kValueHeads);
    p.query_scale = memory.allocate<float>(size_t(p.rows) * kKeyHeads);
    p.key_scale = memory.allocate<float>(size_t(p.rows) * kKeyHeads);
    p.status = memory.allocate<uint32_t>(1);
    CUDA_CHECK(cudaMemset(p.status, 0, sizeof(uint32_t)));
    return p;
}

void run_case(const char *base_name, uint32_t columns, bool tiled,
              const std::vector<uint32_t> &row_counts, uint32_t split) {
    char name[96];
    std::snprintf(name, sizeof(name), "%s-%s", base_name, tiled ? "tiled" : "untiled");
    DeviceMemory memory;
    Random random;
    uint32_t rows = 0;
    for (uint32_t count : row_counts) rows += count;
    auto p = make_launch(memory, random, tiled, rows,
                         static_cast<uint32_t>(row_counts.size()));
    uint32_t *oracle_status = memory.allocate<uint32_t>(1);
    CUDA_CHECK(cudaMemset(oracle_status, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(p.output, 0xff, size_t(p.rows) * kValueElements * sizeof(float)));
    std::vector<std::vector<float>> matrices, windows;
    uint32_t first = 0;
    for (uint32_t sequence = 0; sequence < p.sequence_count; ++sequence) {
        matrices.push_back(random.values(kMatrixElements, -0.1f, 0.1f));
        windows.push_back(random.values(kWindowElements, -2.0f, 2.0f));
        p.sequences[sequence] = {memory.upload(matrices.back()), memory.upload(windows.back()),
                                 first, row_counts[sequence]};
        first += row_counts[sequence];
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    if (split == 0) {
        CUDA_CHECK(ie_launch_recurrent_rows(&p, stream));
    } else {
        auto part = p;
        part.rows = split;
        part.sequences[0].rows = split;
        CUDA_CHECK(ie_launch_recurrent_rows(&part, stream));
        part.rows = p.rows - split;
        part.sequences[0].rows = part.rows;
        part.qkv += size_t(split) * kChannels;
        part.alpha += size_t(split) * kValueHeads;
        part.beta += size_t(split) * kValueHeads;
        part.output += size_t(split) * kValueElements;
        CUDA_CHECK(ie_launch_recurrent_rows(&part, stream));
    }
    float *oracle_output = memory.allocate<float>(size_t(p.rows) * kValueElements);
    CUDA_CHECK(cudaMemset(oracle_output, 0xff, size_t(p.rows) * kValueElements * sizeof(float)));
    std::vector<OracleResult> results;
    for (uint32_t sequence = 0; sequence < p.sequence_count; ++sequence) {
        results.push_back(run_oracle(memory, p, sequence, matrices[sequence], windows[sequence],
                                     oracle_output, oracle_status, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_status(name, columns, p.status, oracle_status);
    for (uint32_t sequence = 0; sequence < p.sequence_count; ++sequence) {
        const auto &s = p.sequences[sequence];
        const size_t offset = size_t(s.first_row) * kValueElements;
        compare(name, columns, "output", sequence, p.output + offset, oracle_output + offset,
                size_t(s.rows) * kValueElements);
        compare(name, columns, "matrix", sequence, s.matrix, results[sequence].matrix, kMatrixElements);
        compare(name, columns, "window", sequence, s.window, results[sequence].window, kWindowElements);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("{\"case\":\"%s\",\"columns\":%u,\"rows\":%u,\"sequences\":%u,\"bitwise\":true}\n",
                name, columns, p.rows, p.sequence_count);
}

constexpr size_t kRepetitions = 5;

struct TimingEvents {
    cudaEvent_t start, scan, stop;

    TimingEvents() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&scan));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    ~TimingEvents() {
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(scan));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    double elapsed_us(cudaEvent_t begin) {
        float milliseconds;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, stop));
        return double(milliseconds) * 1000.0;
    }
};

void print_samples(const char *name, const std::array<double, kRepetitions> &samples,
                   double divisor = 1.0) {
    std::printf("\"%s\":[", name);
    for (size_t i = 0; i < samples.size(); ++i) {
        std::printf("%s%.17g", i == 0 ? "" : ",", samples[i] / divisor);
    }
    std::printf("]");
}

void print_timing(const leone_gdn_scan::RecurrentRowsLaunch &p, bool decode, uint32_t layers,
                  size_t eviction_bytes, const std::array<double, kRepetitions> &scan_us,
                  const std::array<double, kRepetitions> &complete_us) {
    const uint32_t columns = kColumns;
    const uint32_t sequences = p.sequence_count;
    const uint32_t rows_per_sequence = p.rows / sequences;
    uint32_t status;
    CUDA_CHECK(cudaMemcpy(&status, p.status, sizeof(status), cudaMemcpyDeviceToHost));
    if (status != 0) {
        std::fprintf(stderr, "time row=%c columns=%u status=0x%08x\n", decode ? 'b' : 'a', columns, status);
        exit(1);
    }
    std::printf("{\"row\":\"%c\",\"columns\":%u,\"sequences\":%u,\"rows_per_sequence\":%u,"
                "\"layers_per_slab\":%u,\"state_bytes\":%zu,\"eviction_bytes\":%zu,"
                "\"warmup_calls\":2,\"status\":%u,\"samples_us\":{",
                decode ? 'b' : 'a', columns, sequences, rows_per_sequence, layers,
                size_t(sequences) * layers * (kMatrixElements + kWindowElements) * sizeof(float),
                eviction_bytes, status);
    print_samples("scan_total", scan_us);
    std::printf(",");
    print_samples("complete_total", complete_us);
    if (!decode) {
        std::printf(",");
        print_samples("scan_per_row", scan_us, rows_per_sequence);
        std::printf(",");
        print_samples("complete_per_row", complete_us, rows_per_sequence);
    }
    std::printf("}}\n");
}

void warmup_timing(const leone_gdn_scan::RecurrentRowsLaunch &p, cudaStream_t stream) {
    for (uint32_t warmup = 0; warmup < 2; ++warmup) {
        CUDA_CHECK(ie_launch_recurrent_rows(&p, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void run_time(bool decode) {
    DeviceMemory memory;
    Random random;
    const uint32_t sequences = decode ? 5 : 1;
    const uint32_t rows_per_sequence = decode ? 1 : 4096;
    const uint32_t layers = decode ? 24 : 1;
    const size_t eviction_bytes = decode ? size_t(256) * 1024 * 1024 : 0;
    auto p = make_launch(memory, random, true, sequences * rows_per_sequence, sequences);
    std::vector<float *> slabs;
    for (uint32_t sequence = 0; sequence < sequences; ++sequence) {
        slabs.push_back(memory.upload(random.values(
            size_t(layers) * (kMatrixElements + kWindowElements), -0.1f, 0.1f)));
        p.sequences[sequence] = {slabs.back(), slabs.back() + size_t(layers) * kMatrixElements,
                                 sequence * rows_per_sequence, rows_per_sequence};
    }
    auto *eviction = decode ? memory.allocate<unsigned char>(eviction_bytes) : nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    TimingEvents events;
    warmup_timing(p, stream);
    std::array<double, kRepetitions> scan_us{}, complete_us{};
    for (size_t i = 0; i < kRepetitions; ++i) {
        const size_t layer = i % layers;
        for (uint32_t sequence = 0; sequence < sequences; ++sequence) {
            p.sequences[sequence].matrix = slabs[sequence] + layer * kMatrixElements;
            p.sequences[sequence].window = slabs[sequence] + size_t(layers) * kMatrixElements
                + layer * kWindowElements;
        }
        if (decode) CUDA_CHECK(cudaMemsetAsync(eviction, 0, eviction_bytes, stream));
        CUDA_CHECK(cudaEventRecord(events.start, stream));
        CUDA_CHECK(leone_gdn_scan::prepare_recurrent_rows(&p));
        CUDA_CHECK(leone_gdn_scan::launch_conv_rows(p, stream));
        CUDA_CHECK(leone_gdn_scan::launch_gate_prepass(p, stream));
        CUDA_CHECK(cudaEventRecord(events.scan, stream));
        CUDA_CHECK(leone_gdn_scan::launch_scan(p, stream));
        CUDA_CHECK(cudaEventRecord(events.stop, stream));
        CUDA_CHECK(cudaEventSynchronize(events.stop));
        scan_us[i] = events.elapsed_us(events.scan);
        complete_us[i] = events.elapsed_us(events.start);
    }
    print_timing(p, decode, layers, eviction_bytes, scan_us, complete_us);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

}

int main(int argc, char **argv) {
    const bool timing = argc >= 2 && std::strcmp(argv[1], "time") == 0;
    if (argc != 2 || (std::strcmp(argv[1], "check") != 0 && !timing)) {
        std::fprintf(stderr, "usage: %s check | time\n", argv[0]);
        return 1;
    }
    if (timing) {
        run_time(false);
        run_time(true);
        return 0;
    }
    for (bool tiled : {true, false}) {
        run_case("one-row", kColumns, tiled, {1}, 0);
        run_case("seven-rows", kColumns, tiled, {7}, 0);
        run_case("64-rows", kColumns, tiled, {64}, 0);
        run_case("4096-rows-split-1537", kColumns, tiled, {4096}, 1537);
        run_case("4096-rows", kColumns, tiled, {4096}, 0);
        run_case("five-sequences", kColumns, tiled, {1, 1, 1, 1, 1}, 0);
        run_case("unequal-ranges", kColumns, tiled, {3, 1, 7}, 0);
    }
    return 0;
}
