// Flash-Next two-GPU allreduce without host round trips, inside the segment CUDA graphs (P100E_FN_AR_FLAG,
// the kernels are the allreduce p2p mode).
// publish = store the partial into the OTHER GPU's receive slot (peer stores) + a last-block flag store there;
// wait_add = thread 0 of every block spins on its own VRAM flag word (bounded: a timeout is counted in mapped host
// memory and the wait abandoned; the host then stops using the exchange), then x = x + other (one fp32 add per
// element: the same bits as k::add(part, peer)).
// Sequence numbers are per-rank device counters (no host-known seq: the launches sit in CUDA graphs).
// Slot reuse (depth 2): rank r publishes seq s + 2 into slot s % 2 only after its wait for s + 1, which needs the
// other rank's publish of s + 1, which that rank's stream runs after its wait (its read) of s.
// Deadlock freedom is the caller's: both ranks' publishes of an exchange are enqueued before either wait of it, and
// the host never blocks on a stream between (fn_model::run_layer's graph path does exactly this).
// No peer access (e.g. two GPUs on different root ports / a WDDM pair): the receive slots and flag words live in pinned,
// mapped host memory instead (host_mode); the same kernels store / spin / read through the mapped pointers (PCIe
// round trips instead of a driver-staged cudaMemcpyPeerAsync + cross-device event hops).
// Both ranks on ONE GPU (tests, --devices 0,0): plain local buffers; the spin grids are small (decode sizes only:
// <= max_t rows), so the other rank's publish blocks stay resident next to them.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace p100e::fnar {

struct exchange_opts {
    std::vector<int> devices;   // two CUDA devices (rank 0, rank 1); peer access both ways, or the same device
    size_t slot_floats = 0;     // largest partial (max T x E)
    int timeout_ms = 2000;      // GPU spin bound per wait
    int host_mode = 0;          // 0 = peer access required, 1 = mapped host slots when peer access is missing, 2 = always host
};

class exchange {
public:
    exchange() = default;
    ~exchange() { free(); }
    exchange(const exchange &) = delete;
    exchange & operator=(const exchange &) = delete;

    void init(const exchange_opts & o);   // throws std::runtime_error
    void free();
    bool on() const { return on_; }
    size_t slot_floats() const { return slot_f_; }
    bool host() const { return host_; }   // slots + flags in mapped host memory (no peer access)

    // stream order on rank r's stream (its device current): publish copies part (n floats, n % 4 == 0, 16-byte
    // aligned, n <= slot_floats) to the other GPU and raises its flag there; wait_add waits for the other rank's flag
    // of the same seq, then x[i] = x[i] + other[i]. Every allreduce: publish on both ranks, then wait_add on both.
    // Both are plain kernel launches (graph-capturable).
    void publish(int r, const float * part, size_t n, cudaStream_t s);
    void wait_add(int r, float * x, size_t n, cudaStream_t s);
    int timeouts() const { return ctl_h_ ? ((volatile int *) ctl_h_)[1] : 0; }   // host read of mapped memory

private:
    bool on_ = false, same_dev_ = false, host_ = false;
    float * hbuf_ = nullptr;   // host mode: one pinned mapped block, [2 ranks][DEPTH][slot_f] then the flag blocks
    int dev_[2] = {0, 0};
    size_t slot_f_ = 0;
    static constexpr int DEPTH = 2;
    int * ctl_h_ = nullptr, * ctl_d_ = nullptr;   // mapped: [1] timeout count, [4] timeout ms
    float * rbuf_[2] = {nullptr, nullptr};        // rank r's receive slots [DEPTH][slot_f] (its VRAM)
    int * rfl_[2] = {nullptr, nullptr};           // rank r's flag block (its VRAM): [16 + sender]
    int * ctr_[2] = {nullptr, nullptr};           // per rank, on its device: [0] seq, [1] publish's last-block count
};

} // namespace p100e::fnar
