/* Logs failed cudaMalloc calls during cold prefill only. It excludes successful,
 * asynchronous, and driver allocation calls. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static int (*allocate)(void **, size_t);
static pthread_once_t allocate_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t log_mutex = PTHREAD_MUTEX_INITIALIZER;

static void resolve_cuda_malloc(void) {
    *(void **)(&allocate) = dlsym(RTLD_NEXT, "cudaMalloc");
}

static void log_failure(int result, size_t bytes) {
    const char *path = getenv("I1_MALLOC_FAILURES");
    if (!path) {
        return;
    }
    if (pthread_mutex_lock(&log_mutex) != 0) {
        abort();
    }
    FILE *log = fopen(path, "a");
    if (!log) {
        pthread_mutex_unlock(&log_mutex);
        abort();
    }
    fprintf(log, "{\"bytes\":%zu,\"result\":%d}\n", bytes, result);
    if (fclose(log) != 0 || pthread_mutex_unlock(&log_mutex) != 0) {
        abort();
    }
}

int cudaMalloc(void **pointer, size_t bytes) {
    if (pthread_once(&allocate_once, resolve_cuda_malloc) != 0 || !allocate) {
        abort();
    }
    int result = allocate(pointer, bytes);
    if (result) {
        log_failure(result, bytes);
    }
    return result;
}
