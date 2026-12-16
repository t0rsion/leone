#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cublasLt.h>
#include <cuda/atomic>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <new>
#include <tuple>
#include "hybrid.cuh"
#include "gdn_scan.cuh"
#include "draft.cuh"
#include "sampler.cuh"

extern "C" void ie_nvtx_push(const char *name) { nvtxRangePushA(name); }
extern "C" void ie_nvtx_pop() { nvtxRangePop(); }

namespace {

constexpr int kBlockThreads = 256;
constexpr int kGemvWarpsPerBlock = 4;
constexpr int kAttentionThreads = 128;
constexpr int kAttentionTileThreads = 256;
static_assert(kAttentionThreads / 8 == 16);
static_assert(kAttentionTileThreads == 2 * kAttentionThreads);
constexpr int kAttentionKvTile = 192;
constexpr int kAttentionMaxSplitKv = 64;
constexpr int kArgmaxItemsPerThread = 4;
constexpr int kQuantBlockElements = 256;
constexpr int kQ8BlockElements = 32;
constexpr int kQ4CodeBytes = 128;
constexpr int kQ4MetadataBytes = 16;
constexpr int kQ6BlockBytes = 210;
constexpr int kPrefillSoftmaxThreads = 256;

#include "kernel_common.cuh"

#include "gemv.cuh"

#include "norm_rope.cuh"

#include "elementwise.cuh"

#include "kv_append.cuh"

#include "embedding.cuh"

#include "prefill_convert.cuh"

#include "attention.cuh"

#include "attention_wide.cuh"
#include "attention_rows.cuh"
#include "flash_prefill.cuh"

#include "argmax.cuh"

#include "prefill_gemm.cuh"

cudaError_t launch_status() {
    return cudaGetLastError();
}

#include "attention_schedule.cuh"

dim3 element_grid(size_t elements) {
    return dim3(static_cast<unsigned int>(
        (elements + kBlockThreads - 1) / kBlockThreads));
}

bool valid_device_info_outputs(const char *name,
                               size_t name_capacity,
                               size_t *total_global_mem,
                               int *compute_major,
                               int *compute_minor,
                               int *driver_version,
                               int *runtime_version) {
    return name != nullptr && name_capacity != 0 &&
           total_global_mem != nullptr && compute_major != nullptr &&
           compute_minor != nullptr && driver_version != nullptr &&
           runtime_version != nullptr;
}

int query_cuda_versions(int *driver_version, int *runtime_version) {
    cudaError_t status = cudaDriverGetVersion(driver_version);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    status = cudaRuntimeGetVersion(runtime_version);
    return static_cast<int>(status);
}

}

#include "runtime_api.cuh"

#include "prefill_api.cuh"

#include "memory_api.cuh"

#include "gemv_api.cuh"

#include "norm_rope_api.cuh"

#include "elementwise_api.cuh"

#include "kv_append_api.cuh"

#include "embedding_api.cuh"

#include "attention_api.cuh"

#include "argmax_api.cuh"
