// Flash-Next two-GPU allreduce by peer (or mapped host) stores + a flag spin, graph-capturable (see fn_ar.cuh)
#include "fn_ar.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace p100e::fnar {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("fn allreduce: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned long long g_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Latency-bound at decode sizes (T <= 8: 10-80 KB, one pass of the grid). Plain float4 stores into the other GPU's
// slot, then the last-block pattern: each block fences its stores system-wide before counting itself done, so the
// last block raises the flag after every byte is visible to the other GPU.
__global__ void publish_k(const float4 * __restrict__ src, float4 * __restrict__ dst_base, size_t n4, size_t slot_f, int * ctr, int * flag) {
    const int seq = *((volatile int *) ctr) + 1;   // ctr[0] changes only at the very end (last block)
    float4 * dst = dst_base + (size_t) (((unsigned) seq) % 2u) * (slot_f / 4);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(ctr + 1, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    ctr[1] = 0;
    ctr[0] = seq;
    __threadfence_system();
    *((volatile int *) flag) = seq;
}

// thread 0 of every block spins until the other rank's flag word reached this rank's seq (bounded by ctl[4] ms; a
// timeout is counted in ctl[1] and every later wait skips its spin: results are then invalid and the host stops using
// the exchange), fences (acquire), then the block adds its share. The slot is read with ld.global.cv (__ldcv).
__global__ void wait_add_k(float4 * __restrict__ x, const float4 * __restrict__ src_base, size_t n4, size_t slot_f, const int * ctr,
                           const int * flag, int * ctl) {
    const int seq = *((volatile const int *) ctr);
    if (threadIdx.x == 0) {
        if ((int) ((unsigned) *((volatile const int *) flag) - (unsigned) seq) < 0 && *((volatile int *) (ctl + 1)) == 0) {
            const int ms = ctl[4];
            const unsigned long long lim = (unsigned long long) (ms > 0 ? ms : 2000) * 1000000ull, t0 = g_ns();
            const long long c0 = clock64();
            while ((int) ((unsigned) *((volatile const int *) flag) - (unsigned) seq) < 0) {
                if (g_ns() - t0 > lim || clock64() - c0 > (long long) (4 * lim)) { atomicAdd(ctl + 1, 1); break; }
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float4 * src = src_base + (size_t) (((unsigned) seq) % 2u) * (slot_f / 4);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        float4 a = x[i];
        const float4 b = __ldcv(src + i);
        a.x = a.x + b.x; a.y = a.y + b.y; a.z = a.z + b.z; a.w = a.w + b.w;   // = k::add(x, y): x += y, no FMA
        x[i] = a;
    }
}

int grid(size_t n4) { return (int) std::max<size_t>(1, std::min<size_t>((n4 + 255) / 256, 64)); }

} // namespace

void exchange::init(const exchange_opts & o) {
    free();
    if (o.devices.size() != 2 || o.slot_floats == 0) throw std::runtime_error("fn allreduce: needs two devices and a slot size");
    dev_[0] = o.devices[0]; dev_[1] = o.devices[1];
    same_dev_ = dev_[0] == dev_[1];
    slot_f_ = (o.slot_floats + 3) / 4 * 4;
    int cur = 0;
    ck(cudaGetDevice(&cur), "cudaGetDevice");
    ck(cudaHostAlloc((void **) &ctl_h_, 64 * 4, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(ctl)");
    memset(ctl_h_, 0, 64 * 4);
    ctl_h_[4] = o.timeout_ms;
    ck(cudaHostGetDevicePointer((void **) &ctl_d_, ctl_h_, 0), "cudaHostGetDevicePointer(ctl)");
    // peer access both ways, else (host_mode 1) mapped host slots; host_mode 2 forces them (tests)
    bool peer = !same_dev_;
    for (int r = 0; r < 2 && peer; ++r) {
        int can = 0;
        ck(cudaDeviceCanAccessPeer(&can, dev_[r], dev_[1 - r]), "cudaDeviceCanAccessPeer");
        peer = can != 0;
    }
    host_ = o.host_mode == 2 || (!same_dev_ && !peer && o.host_mode == 1);
    if (host_) peer = false;
    if (!same_dev_ && !peer && !host_) throw std::runtime_error("fn allreduce: needs peer access between the two GPUs");
    if (host_) {
        // one block: [rank][DEPTH][slot_f] floats, then 64 flag ints per rank. Portable: mapped on every device; the
        // kernels use the device pointer, which unified addressing makes the same on both GPUs (checked).
        const size_t fl0 = (size_t) 2 * DEPTH * slot_f_, bytes = fl0 * 4 + 2 * 64 * 4;
        ck(cudaHostAlloc((void **) &hbuf_, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(slots)");
        memset(hbuf_, 0, bytes);
        float * d[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(dev_[r]), "cudaSetDevice");
            ck(cudaHostGetDevicePointer((void **) &d[r], hbuf_, 0), "cudaHostGetDevicePointer(slots)");
        }
        if (d[0] != d[1]) throw std::runtime_error("fn allreduce: mapped host slots have different device addresses on the two GPUs");
        for (int r = 0; r < 2; ++r) {
            rbuf_[r] = d[0] + (size_t) r * DEPTH * slot_f_;
            rfl_[r] = (int *) (d[0] + fl0) + r * 64;
        }
    }
    for (int r = 0; r < 2; ++r) {
        ck(cudaSetDevice(dev_[r]), "cudaSetDevice");
        if (peer) {
            const cudaError_t e = cudaDeviceEnablePeerAccess(dev_[1 - r], 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError(); else ck(e, "cudaDeviceEnablePeerAccess");
        }
        if (!host_) {
            ck(cudaMalloc((void **) &rbuf_[r], (size_t) DEPTH * slot_f_ * 4), "cudaMalloc(rbuf)");
            ck(cudaMemset(rbuf_[r], 0, (size_t) DEPTH * slot_f_ * 4), "cudaMemset(rbuf)");
            ck(cudaMalloc((void **) &rfl_[r], 64 * 4), "cudaMalloc(rflags)");
            ck(cudaMemset(rfl_[r], 0, 64 * 4), "cudaMemset(rflags)");
        }
        ck(cudaMalloc((void **) &ctr_[r], 64 * 4), "cudaMalloc(ctr)");
        ck(cudaMemset(ctr_[r], 0, 64 * 4), "cudaMemset(ctr)");
        ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }
    ck(cudaSetDevice(cur), "cudaSetDevice");
    on_ = true;
}

void exchange::free() {
    if (!on_ && !ctl_h_) return;
    int cur = 0;
    cudaGetDevice(&cur);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(dev_[r]);
        cudaDeviceSynchronize();
        if (ctr_[r]) cudaFree(ctr_[r]);
        if (rbuf_[r] && !host_) cudaFree(rbuf_[r]);
        if (rfl_[r] && !host_) cudaFree(rfl_[r]);
        ctr_[r] = nullptr; rbuf_[r] = nullptr; rfl_[r] = nullptr;
    }
    cudaSetDevice(cur);
    if (ctl_h_) cudaFreeHost(ctl_h_);
    if (hbuf_) cudaFreeHost(hbuf_);
    ctl_h_ = nullptr; ctl_d_ = nullptr; hbuf_ = nullptr;
    on_ = false; host_ = false;
}

// rank r stores into rank 1-r's slots and its flag word [16 + r]; rank r's wait reads its own slots and word [16 + 1-r]
void exchange::publish(int r, const float * part, size_t n, cudaStream_t s) {
    if (n > slot_f_ || n % 4) throw std::runtime_error("fn allreduce: partial larger than the slot or not a multiple of 4");
    const size_t n4 = n / 4;
    publish_k<<<grid(n4), 256, 0, s>>>((const float4 *) part, (float4 *) rbuf_[1 - r], n4, slot_f_, ctr_[r], rfl_[1 - r] + 16 + r);
    ck(cudaGetLastError(), "publish launch");
}

void exchange::wait_add(int r, float * x, size_t n, cudaStream_t s) {
    if (n > slot_f_ || n % 4) throw std::runtime_error("fn allreduce: partial larger than the slot or not a multiple of 4");
    const size_t n4 = n / 4;
    wait_add_k<<<grid(n4), 256, 0, s>>>((float4 *) x, (const float4 *) rbuf_[r], n4, slot_f_, ctr_[r], rfl_[r] + 16 + (1 - r), ctl_d_);
    ck(cudaGetLastError(), "wait_add launch");
}

} // namespace p100e::fnar
