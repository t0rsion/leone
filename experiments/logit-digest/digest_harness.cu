#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../crates/leone-cuda/cuda/hybrid.cuh"

namespace {

constexpr size_t kWidth = 248320;
constexpr size_t kSamples = 200;
constexpr size_t kWarmup = 20;

void check_cuda(int error, const char *expression, int line) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s (%d)\n", line, expression,
                     cudaGetErrorString(static_cast<cudaError_t>(error)), error);
        std::exit(1);
    }
}

#define CUDA_CHECK(expression) check_cuda((expression), #expression, __LINE__)

uint32_t input_bits(uint32_t index) {
    uint32_t value = index + 0x9e3779b9u;
    value = (value ^ (value >> 16)) * 0x21f0aaadu;
    value = (value ^ (value >> 15)) * 0x735a2d97u;
    value ^= value >> 15;
    return (value & 0x807fffffu) | 0x3f000000u;
}

struct Buffers {
    float *logits = nullptr;
    uint32_t *output = nullptr;
    cudaStream_t stream;
    size_t rows;

    explicit Buffers(size_t count) : rows(count) {
        std::vector<uint32_t> bits(rows * kWidth);
        for (size_t index = 0; index < bits.size(); ++index) {
            bits[index] = input_bits(static_cast<uint32_t>(index));
        }
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&logits), bits.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&output), rows * 32));
        CUDA_CHECK(cudaMemcpy(logits, bits.data(), bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void launch() const {
        CUDA_CHECK(ie_launch_logit_digest_rows(logits, kWidth, rows, output, stream));
    }

    ~Buffers() {
        CUDA_CHECK(cudaFree(output));
        CUDA_CHECK(cudaFree(logits));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
};

struct Events {
    cudaEvent_t start, stop;

    Events() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    float sample(const Buffers &buffers) const {
        CUDA_CHECK(cudaEventRecord(start, buffers.stream));
        buffers.launch();
        CUDA_CHECK(cudaEventRecord(stop, buffers.stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float milliseconds;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        return milliseconds;
    }

    ~Events() {
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaEventDestroy(start));
    }
};

void run_check(size_t rows) {
    Buffers buffers(rows);
    buffers.launch();
    CUDA_CHECK(cudaStreamSynchronize(buffers.stream));
    std::vector<unsigned char> bytes(rows * 32);
    CUDA_CHECK(cudaMemcpy(bytes.data(), buffers.output, bytes.size(), cudaMemcpyDeviceToHost));
    for (size_t row = 0; row < rows; ++row) {
        std::printf("{\"rows\":%zu,\"width\":%zu,\"row\":%zu,\"digest\":\"", rows, kWidth, row);
        for (size_t byte = 0; byte < 32; ++byte) {
            std::printf("%02x", static_cast<unsigned int>(bytes[row * 32 + byte]));
        }
        std::printf("\"}\n");
    }
}

void run_time(size_t rows) {
    Buffers buffers(rows);
    Events events;
    for (size_t call = 0; call < kWarmup; ++call) {
        buffers.launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(buffers.stream));
    std::array<float, kSamples> samples{};
    for (float &sample : samples) {
        sample = events.sample(buffers);
    }
    std::printf("{\"rows\":%zu,\"width\":%zu,\"warmup_calls\":%zu,\"launches_per_sample\":1,"
                "\"samples_ms\":[", rows, kWidth, kWarmup);
    for (size_t index = 0; index < samples.size(); ++index) {
        std::printf("%s%.9g", index == 0 ? "" : ",", samples[index]);
    }
    std::printf("]}\n");
}

}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s check | time\n", argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "check") == 0) {
        for (size_t rows : {1, 5}) run_check(rows);
        return 0;
    }
    if (std::strcmp(argv[1], "time") == 0) {
        for (size_t rows : {1, 5, 8}) run_time(rows);
        return 0;
    }
    std::fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 1;
}
