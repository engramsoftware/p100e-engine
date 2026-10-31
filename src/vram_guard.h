// VRAM lock guard.
//
// The server allocates every device buffer at load and then runs a warm-up through every path (engine_tp::warmup).
// After that, vram::lock() marks VRAM as locked: any later device allocation through vram::dev_malloc (the engine's
// own sites that could allocate after load: checkpoint staging, decode attention scratch, MTP carry vectors, KL
// rows, wire stats) prints one loud line per allocation. Allocations the engine cannot see (CUDA graphs, lazily loaded
// kernel code, cuBLAS workspaces, driver internals) are caught by the free-memory check: the engine compares
// cudaMemGetInfo with the value at lock time after each request (engine_tp::vram_check).
//
// P100E_ALLOC_GUARD: 0 = off, 1 = warn (default), 2 = fatal (abort: for tests that must prove nothing allocates).
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace p100e {
namespace vram {

inline int guard_level() {
    static const int v = getenv("P100E_ALLOC_GUARD") && *getenv("P100E_ALLOC_GUARD") ? atoi(getenv("P100E_ALLOC_GUARD")) : 1;
    return v;
}

struct state {
    std::atomic<bool> locked{false};
    std::atomic<long long> late_allocs{0};    // engine allocations after lock()
    std::atomic<long long> late_bytes{0};
    std::atomic<long long> late_graphs{0};    // CUDA graph captures after lock() (a shape the warm-up missed)
    std::atomic<long long> drift_events{0};   // free-memory drops seen by the per-request check
};
inline state & st() {
    static state s;
    return s;
}

inline bool locked() { return st().locked.load(std::memory_order_relaxed); }
inline void lock() { st().locked.store(true); }
inline void unlock() { st().locked.store(false); }

// a device allocation is about to happen at `tag` (bytes on the current device)
inline void note_alloc(const char * tag, size_t bytes) {
    if (!locked() || guard_level() <= 0) return;
    int dev = -1;
    cudaGetDevice(&dev);
    st().late_allocs++;
    st().late_bytes += (long long) bytes;
    fprintf(stderr, "VRAM GUARD: device allocation after the VRAM lock: %s, %.2f MiB on GPU %d (%lld so far)\n", tag,
            bytes / 1048576.0, dev, st().late_allocs.load());
    fflush(stderr);
    if (guard_level() >= 2) {
        fprintf(stderr, "VRAM GUARD: P100E_ALLOC_GUARD=2: fatal\n");
        abort();
    }
}

// a CUDA graph is being captured after the lock (its executable takes device memory)
inline void note_graph(const char * what, int T) {
    if (!locked() || guard_level() <= 0) return;
    st().late_graphs++;
    fprintf(stderr, "VRAM GUARD: CUDA graph captured after the VRAM lock: %s T=%d (%lld so far; the warm-up missed this "
                    "shape)\n", what, T, st().late_graphs.load());
    fflush(stderr);
}

inline cudaError_t dev_malloc(void ** p, size_t bytes, const char * tag) {
    note_alloc(tag, bytes);
    return cudaMalloc(p, bytes);
}
template <class T>
inline cudaError_t dev_malloc(T ** p, size_t bytes, const char * tag) {
    return dev_malloc(reinterpret_cast<void **>(p), bytes, tag);
}

}  // namespace vram
}  // namespace p100e
