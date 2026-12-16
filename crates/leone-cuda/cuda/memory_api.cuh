// Part of ie_cuda.cu, included after its anonymous namespace; not a standalone header.
extern "C" int ie_cuda_mem_get_info(size_t *free_bytes,
                                      size_t *total_bytes) {
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" int ie_cuda_malloc(void **pointer, size_t bytes) {
    return static_cast<int>(cudaMalloc(pointer, bytes));
}

extern "C" int ie_cuda_malloc_mapped_host(void **device_pointer,
                                           void **host_pointer,
                                           size_t bytes) {
    if (device_pointer == nullptr || host_pointer == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    void *host = nullptr;
    cudaError_t status = cudaHostAlloc(
        &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    void *device = nullptr;
    status = cudaHostGetDevicePointer(&device, host, 0);
    if (status != cudaSuccess) {
        cudaFreeHost(host);
        return static_cast<int>(status);
    }
    *device_pointer = device;
    *host_pointer = host;
    return static_cast<int>(cudaSuccess);
}

extern "C" int ie_cuda_free_host(void *pointer) {
    return static_cast<int>(cudaFreeHost(pointer));
}

extern "C" int ie_cuda_zero_memory(void *pointer, size_t bytes) {
    const cudaError_t status = cudaMemset(pointer, 0, bytes);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    // Nonblocking execution streams cannot depend on the legacy stream.
    return static_cast<int>(cudaStreamSynchronize(nullptr));
}

extern "C" int ie_cuda_get_last_error() {
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ie_cuda_free(void *pointer) {
    return static_cast<int>(cudaFree(pointer));
}

// Host staging only writes this memory, so write-combined pages suit it.
extern "C" int ie_cuda_host_alloc(void **pointer, size_t bytes) {
    return static_cast<int>(
        cudaHostAlloc(pointer, bytes, cudaHostAllocWriteCombined));
}

extern "C" int ie_cuda_host_free(void *pointer) {
    return static_cast<int>(cudaFreeHost(pointer));
}

extern "C" int ie_cuda_copy_h2d(void *destination,
                                const void *source,
                                size_t bytes) {
    cudaError_t status =
        cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    // Pageable H2D copies can return after host staging. Fence the legacy
    // stream before a nonblocking Leone stream consumes the allocation.
    return static_cast<int>(cudaStreamSynchronize(nullptr));
}

extern "C" int ie_cuda_copy_h2d_async(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      void *stream) {
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, bytes, cudaMemcpyHostToDevice,
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_copy_d2h(void *destination,
                                const void *source,
                                size_t bytes) {
    return static_cast<int>(
        cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost));
}

extern "C" int ie_cuda_copy_d2h_async(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      void *stream) {
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, bytes, cudaMemcpyDeviceToHost,
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_copy_d2d_async(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      void *stream) {
    return static_cast<int>(cudaMemcpyAsync(
        destination, source, bytes, cudaMemcpyDeviceToDevice,
        reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_stream_create(void **stream) {
    return static_cast<int>(cudaStreamCreateWithFlags(
        reinterpret_cast<cudaStream_t *>(stream), cudaStreamNonBlocking));
}

extern "C" int ie_cuda_stream_destroy(void *stream) {
    return static_cast<int>(
        cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_stream_synchronize(void *stream) {
    return static_cast<int>(
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_stream_is_capturing(void *stream, int *capturing) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaError_t error = cudaStreamIsCapturing(
        reinterpret_cast<cudaStream_t>(stream), &status);
    *capturing = status != cudaStreamCaptureStatusNone;
    return static_cast<int>(error);
}

extern "C" int ie_cuda_stream_wait_event(void *stream, void *event) {
    return static_cast<int>(cudaStreamWaitEvent(
        reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<cudaEvent_t>(event), 0));
}

extern "C" int ie_cuda_graph_capture_begin(void *stream) {
    return static_cast<int>(cudaStreamBeginCapture(
        reinterpret_cast<cudaStream_t>(stream),
        cudaStreamCaptureModeThreadLocal));
}

extern "C" int ie_cuda_graph_capture_end(void *stream, void **graph) {
    cudaGraph_t captured = nullptr;
    cudaError_t status = cudaStreamEndCapture(
        reinterpret_cast<cudaStream_t>(stream), &captured);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    cudaGraphExec_t executable = nullptr;
    status = cudaGraphInstantiate(&executable, captured, 0);
    const cudaError_t destroy_status = cudaGraphDestroy(captured);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    if (destroy_status != cudaSuccess) {
        cudaGraphExecDestroy(executable);
        return static_cast<int>(destroy_status);
    }
    DecodeGraph *owned = new (std::nothrow) DecodeGraph{executable};
    if (owned == nullptr) {
        cudaGraphExecDestroy(executable);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    *graph = owned;
    return static_cast<int>(cudaSuccess);
}

extern "C" int ie_cuda_graph_launch(void *graph, void *stream) {
    DecodeGraph *owned = static_cast<DecodeGraph *>(graph);
    return static_cast<int>(cudaGraphLaunch(
        owned->executable, reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_graph_destroy(void *graph) {
    DecodeGraph *owned = static_cast<DecodeGraph *>(graph);
    const cudaError_t status = cudaGraphExecDestroy(owned->executable);
    delete owned;
    return static_cast<int>(status);
}

extern "C" int ie_cuda_event_create(void **event) {
    return static_cast<int>(
        cudaEventCreate(reinterpret_cast<cudaEvent_t *>(event)));
}

extern "C" int ie_cuda_event_create_disabled(void **event) {
    return static_cast<int>(cudaEventCreateWithFlags(
        reinterpret_cast<cudaEvent_t *>(event), cudaEventDisableTiming));
}

extern "C" int ie_cuda_event_query(void *event) {
    return static_cast<int>(cudaEventQuery(reinterpret_cast<cudaEvent_t>(event)));
}

extern "C" int ie_cuda_event_destroy(void *event) {
    return static_cast<int>(
        cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event)));
}

extern "C" int ie_cuda_event_record(void *event, void *stream) {
    return static_cast<int>(cudaEventRecord(reinterpret_cast<cudaEvent_t>(event),
                                            reinterpret_cast<cudaStream_t>(stream)));
}

extern "C" int ie_cuda_event_synchronize(void *event) {
    return static_cast<int>(
        cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

extern "C" int ie_cuda_event_elapsed_ms(float *milliseconds,
                                         void *start,
                                         void *end) {
    return static_cast<int>(cudaEventElapsedTime(
        milliseconds, reinterpret_cast<cudaEvent_t>(start),
        reinterpret_cast<cudaEvent_t>(end)));
}
