// The include path selects CUDA sources extracted from the fixture's baseline.
#include "ie_cuda.cu"
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template <bool F16, bool Q8>
void report(const char *format) {
    int blocks = 0, sms = 0;
    const auto status = attention_query_occupancy<F16, Q8>(&blocks, &sms);
    check(status);
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, attention_partial_kernel<F16, Q8, true, false>));
    std::printf("{\"format\":\"%s\",\"status\":%d,\"blocks_per_sm\":%d,"
                "\"sms\":%d,\"registers\":%d,\"shared_bytes\":%zu}\n",
                format, static_cast<int>(status), blocks, sms,
                attrs.numRegs, attrs.sharedSizeBytes);
}

int main() {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 8 || device.minor != 9 ||
        std::strcmp(device.name, "NVIDIA GeForce RTX 4090") != 0) {
        std::fprintf(stderr, "requires RTX 4090 SM89; found %s SM%d%d\n",
                     device.name, device.major, device.minor);
        return EXIT_FAILURE;
    }
    report<false, false>("f32");
    report<true, false>("f16");
    report<false, true>("q8");
}
