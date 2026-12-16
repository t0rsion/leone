// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" const char *ie_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int ie_cuda_set_device(int device) {
    return static_cast<int>(cudaSetDevice(device));
}

extern "C" int ie_cuda_initialize() {
    const cudaError_t flags = cudaSetDeviceFlags(cudaDeviceMapHost);
    if (flags != cudaSuccess && flags != cudaErrorSetOnActiveProcess) {
        return static_cast<int>(flags);
    }
    return static_cast<int>(cudaFree(nullptr));
}

extern "C" int ie_cuda_device_info(int device,
                                    char *name,
                                    size_t name_capacity,
                                    size_t *total_global_mem,
                                    int *compute_major,
                                    int *compute_minor,
                                    int *sm_count,
                                    int *driver_version,
                                    int *runtime_version) {
    if (sm_count == nullptr ||
        !valid_device_info_outputs(name, name_capacity, total_global_mem,
                                   compute_major, compute_minor,
                                   driver_version, runtime_version)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaDeviceProp properties{};
    cudaError_t status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    status = static_cast<cudaError_t>(
        query_cuda_versions(driver_version, runtime_version));
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    std::memset(name, 0, name_capacity);
    std::memcpy(name, properties.name,
                std::min(name_capacity - 1, sizeof(properties.name) - 1));
    *total_global_mem = properties.totalGlobalMem;
    *compute_major = properties.major;
    *compute_minor = properties.minor;
    return static_cast<int>(cudaDeviceGetAttribute(
        sm_count, cudaDevAttrMultiProcessorCount, device));
}

extern "C" const char *ie_cublaslt_error_string(int code) {
    return cublasGetStatusString(static_cast<cublasStatus_t>(code));
}

extern "C" int ie_cublaslt_create(void **handle) {
    if (handle == nullptr) {
        return static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
    }
    auto *owner = new (std::nothrow) LeoneCublasLt;
    if (owner == nullptr) {
        return static_cast<int>(CUBLAS_STATUS_ALLOC_FAILED);
    }
    const cublasStatus_t status = cublasLtCreate(&owner->handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        delete owner;
        return static_cast<int>(status);
    }
    *handle = owner;
    return static_cast<int>(CUBLAS_STATUS_SUCCESS);
}

extern "C" int ie_cublaslt_destroy(void *handle) {
    auto *owner = static_cast<LeoneCublasLt *>(handle);
    if (owner == nullptr) {
        return static_cast<int>(CUBLAS_STATUS_NOT_INITIALIZED);
    }
    const cublasStatus_t status = cublasLtDestroy(owner->handle);
    delete owner;
    return static_cast<int>(status);
}
