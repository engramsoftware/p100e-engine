// CPU expert pool for fn_model (P100E_FN_CPU=1): the CPU computes the
// experts that are not on the GPU in place, at the same time as the GPU works on the cached ones.
//
// The pool computes gate / up / SwiGLU / down of the routed rows of non-resident experts directly on the host copy of
// the expert (the pinned gate|up|down record fn_model already keeps for PCIe staging), in that record's fast layout:
//   gate / up: q4kr (Q4_K), iq2sr (IQ2_S), q4r (Q4_0), iq2xxsr / iq2xsr (IQ2_XXS / IQ2_XS), iq3xxsr / iq3sr (IQ3_XXS / IQ3_S);
//   down: q4r (Q4_0), q20 (Q2_0, raw GGUF blocks), iq4nl (IQ4_NL, raw GGUF blocks);
//   both: q8r (Q8_0, [qs plane][d plane]); q6r2 / q6r3 (Q6_K), q5kr (Q5_K)
//         and IQ4_XS (raw GGUF blocks, int16 activations)
// The layouts are per-row byte permutations of the GGUF rows (src/fast/matvec_pack_body.inc, matvec_iq2r.cu), so no
// second copy of the experts is needed and the GPU fallback keeps reading the same bytes.
//
// Numerics: activations are quantized to int16 per 32 values (f32 scale; int8 as in ggml was ~10x further from the GPU's
// result), the weight codes are exact integers, the dot products are exact int32, the scales are applied in f32. This is not the GPU's a16 / fp16
// HFMA2 order, so a CPU-computed expert differs from the GPU-computed one in the last bits (reported by the gate runs).
// Each output value depends only on its own (row, token) inputs: the result does not depend on the worker count or
// on how the work was cut into tasks.
//
// Threads: one worker per physical core except the first (the host thread's), pinned to the first logical processor of
// its core (Windows GetLogicalProcessorInformationEx, Linux /sys topology), at most 32; P100E_FN_CPU_WORKERS=N
// overrides. Workers spin briefly between jobs, then sleep. The host thread works on the job too while it waits.
//
// cpu avx2 switches (all off by default; the int16 path above stays the default):
//   P100E_FN_CPU_Q8=1   int8 activations, one f32 scale per 32 values (ggml Q8_0 style): 32-wide vpmaddubsw + vpmaddwd
//                       for q4kr / q4r jobs (other layouts keep int16)
//   P100E_FN_CPU_Q8=2   as 1, but gate / up (Q4_K) activations get one scale per 256 values (ggml Q8_K style): the
//                       8 sub-block dot products sum in int32 with the 6-bit sub-scales, one f32 FMA per 256 weights
//   P100E_FN_CPU_K16=1  (with Q8=0) gate / up (Q4_K) activations stay int16 but get one scale per 256 values: the
//                       6-bit sub-scales are folded into the int16 weight codes (vpmullw, once per group, shared by
//                       the tokens of the pass), the 8 sub-block sums stay int32, one f32 FMA per 256 weights; down
//                       unchanged
//   P100E_FN_CPU_FAST=1 (with Q8=0, K16=0) the default int16 per-32 numerics (same integer block sums), float work
//                       batched over 8 blocks (vphaddd fold, one FMA per 8 blocks per token), signed Q4_0 codes (no
//                       correction term), Q4_K sub-scales folded into the int16 codes; q4kr / q4r gate/up + q4r down
//   P100E_FN_CPU_PF=B   software prefetch B bytes ahead of each weight row (0 = off)
//   P100E_FN_CPU_SMT=1  the worker list continues on the SMT siblings of the worker cores after the first logical
//                       processors (so P100E_FN_CPU_WORKERS above the core count lands on siblings, not unpinned)
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace p100e {

// fast:: layout ids this pool reads (values of fast::LAYOUT_*; fn_model.cu static_asserts them)
enum { FNCPU_Q4R = 1, FNCPU_Q4KR = 2, FNCPU_IQ2SR = 14, FNCPU_Q20 = 18,
       // the 3-bit Flash-Next file: gate / up IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S
       // (and IQ2_S above), down IQ4_NL (and Q2_0 above)
       FNCPU_IQ2XXSR = 12, FNCPU_IQ2XSR = 13, FNCPU_IQ3XXSR = 15, FNCPU_IQ3SR = 16, FNCPU_IQ4NL = 20,
       // Q8_0 experts (Qwen4-35B-A3B Q8_0), gate / up and down: q8r = [qs plane][d plane] (q8r_convert).
       // A weight layout only: unrelated to P100E_FN_CPU_Q8 (int8 activations), which never applies to q8r jobs
       FNCPU_Q8R = 5,
       FNCPU_IQ4XS = 50,   // raw 136-byte superblocks, distinct from other KQRAW types
       // Qwen4-35B-A3B UD-Q6_K experts, gate / up and down: Q6_K as q6r3 (row bytes % 8 == 0, n_in 2048)
       // or q6r2 (n_in 512: 420-byte rows), Q5_K as q5kr (fast::pack_weight defaults). The q6x / q5x in-place re-orders
       // (P100E_Q6_REPACK=1, P100E_MV_Q5K_H16=2) change the bytes: supports() refuses those layouts while they are set
       FNCPU_Q6R2 = 4, FNCPU_Q6R3 = 7, FNCPU_Q5KR = 8 };

struct fn_cpu_q8 { int16_t q[32]; float d; int32_t s; };   // 32 activations: int16 codes, scale, code sum
struct fn_cpu_q8b { int8_t q[32]; float d; int32_t s; };   // 32 activations: int8 codes, scale, code sum (P100E_FN_CPU_Q8)
struct fn_cpu_q8k { int8_t q[256]; float d; int32_t s[8]; };   // 256 activations, one scale, code sum per 32 (Q8=2)
struct fn_cpu_q16k { int16_t q[256]; float d; int32_t s[8]; };   // 256 activations, int16, one scale (K16=1)

struct fn_cpu_job {               // one expert's routed rows
    const uint8_t * gate = nullptr, * up = nullptr, * down = nullptr;   // packed rows of the expert (host)
    size_t rb_gu = 0, rb_d = 0;   // bytes per row: gate / up rows (n_in = E), down rows (n_in = F)
    int lay_gu = 0, lay_d = 0;    // FNCPU_* layouts
    int n = 0;                    // routed rows
    const int32_t * tok = nullptr; // [n] token row of each routed row (into x)
    float * y = nullptr;          // [n][E] outputs (unweighted expert outputs, as the GPU's S.gout rows)
};

class fn_cpu_pool {
public:
    explicit fn_cpu_pool(int workers = -1);   // -1: one per physical core minus the host's (P100E_FN_CPU_WORKERS wins)
    ~fn_cpu_pool();
    static bool cpu_ok();                      // AVX2 + FMA + F16C at run time
    static bool supports(int lay_gu, int lay_d);
    int workers() const { return (int) th_.size(); }
    const char * placement() const { return placement_.c_str(); }
    // start the job (returns at once): x [T][E] f32 host rows, jobs[i].tok index them; F = expert ffn width
    void submit(const float * x, int T, int E, int F, const fn_cpu_job * jobs, int n_jobs);
    void wait();                               // the calling thread helps, returns when every output is written
    bool busy() const { return active_; }
    double job_seconds() const { return 1e-9 * (double) t_end_ns_.load(std::memory_order_relaxed); }   // the last job, submit to all outputs written
    int q8_mode() const { return q8_; }
    // test (p100e-fn-run P100E_FN_AB_CPU / P100E_FN_CPU_ARMS): switch the kernel mode between jobs (pool idle)
    void set_mode(int q8, bool k16, bool fast, int pf, int spin_us = -1);   // spin_us < 0: keep
    bool smt() const { return smt_; }
    // scheduling (the same bytes either way; off by default):
    //   pipe  P100E_FN_CPU_PIPE=1: one dependency-ordered task list instead of four global phases: a job's SwiGLU and
    //         down tasks start as soon as that job's own gate / up tasks are done (no barrier on the other jobs);
    //         down tasks of 64 rows (not 256) so few-expert jobs spread evenly over the workers. Ryzen 5 5500, 40
    //         layers x 100 tokens, IQ1_M, 1-3 ms gaps: -0.7 ms per token at 1.2 CPU experts per layer, -1.0 at 3.6
    //         (pool overhead above the throughput time 1.4 -> 0.6 ms per token). Quantizing x on the host thread
    //         before the job opens and a 4 ms idle spin were measured too: no gain beyond noise, not kept.
    void set_sched(bool pipe);
    bool pipe() const { return pipe_; }

private:
    using q8g = fn_cpu_q8;
    void worker(int i);
    void run_phases();                          // claim and run tasks of the current job until every phase is done
    void task(int phase, int i);
    // job state
    const float * x_ = nullptr; int T_ = 0, E_ = 0, F_ = 0;
    const fn_cpu_job * jobs_ = nullptr; int nj_ = 0;
    std::vector<q8g> qx_;                        // [T][E/32]
    std::vector<float> g_, u_;                   // [rows][F] gate / up outputs (rows = all routed rows of the job)
    std::vector<q8g> qh_;                        // [rows][F/32]
    std::vector<fn_cpu_q8b> qx8_, qh8_;          // P100E_FN_CPU_Q8: [T][E/32] (Q8=1), [rows][F/32]
    std::vector<fn_cpu_q8k> qxk_;                // P100E_FN_CPU_Q8=2: [T][E/256]
    std::vector<fn_cpu_q16k> qx16k_;             // P100E_FN_CPU_K16=1: [T][E/256]
    bool k16_ = false, needk16_ = false, nx16_ = true;   // K16 on / this job has K16 jobs / int16 per-32 x needed
    bool usek16(const fn_cpu_job & J) const { return k16_ && J.lay_gu == FNCPU_Q4KR; }
    bool fast_ = false, needfast_ = false;      // P100E_FN_CPU_FAST
    bool usefast(const fn_cpu_job & J) const { return fast_ && (J.lay_gu == FNCPU_Q4KR || J.lay_gu == FNCPU_Q4R) && J.lay_d == FNCPU_Q4R; }
    std::vector<int16_t> fxq_, fhq_;             // FAST: [T][E], [rows][F] codes
    std::vector<float> fxd_, fxds_, fhd_, fhds_; // FAST: per-32 d and d * code sum
    int q8_ = 0, pf_ = 0;                        // P100E_FN_CPU_Q8, P100E_FN_CPU_PF
    bool smt_ = false;                           // P100E_FN_CPU_SMT at construction
    bool need16_ = true, need8_ = false;         // this job has int16 / int8 jobs (per job: q4kr|q4r + q4r -> int8)
    bool use8(const fn_cpu_job & J) const;
    std::vector<int> row0_;                      // first row of job j
    bool pipe_ = false;                          // set_sched
    uint64_t job_id_ = 0;                        // process-wide id of the current job (dot_rows' scale cache)
    static constexpr int CH3P = 64;              // pipe: down rows per task
    std::vector<uint32_t> ut_;                   // pipe: task list, phase << 28 | index (P0 token, P1 / P3 t1_ / t3_, P2 job)
    std::unique_ptr<std::atomic<int>[]> jd_;     // pipe: [0] P0 done, [1 + 2 j] job j's P1 done, [2 + 2 j] its P2 done
    std::vector<int> n1_;                        // pipe: P1 tasks of job j
    int jdcap_ = 0;
    void run_pipe();
    struct tk { int j, r0, r1; };
    std::vector<tk> t1_, t3_;                    // phase 1 / 3 tasks: (job, weight rows r0..r1)
    static constexpr int CH1 = 64, CH3 = 256, MAXN = 64;   // gate|up rows / down rows per task, tokens per pass
    static constexpr int NPH = 4;                // 0 quantize x, 1 gate|up, 2 silu*up + quantize, 3 down
    int ntask_[NPH] = {};
    std::atomic<int> next_[NPH], done_[NPH];
    std::atomic<uint64_t> st_{0};                // generation << 32 | workers inside the job; odd generation = open
    std::atomic<bool> stop_{false};
    bool active_ = false;
    std::chrono::steady_clock::time_point t0_;
    std::atomic<int64_t> t_end_ns_{0};
    std::atomic<int> spin_us_{2000};             // P100E_FN_CPU_SPIN_US: idle spin before a worker sleeps (set_mode may change it)
    std::vector<std::thread> th_;
    std::mutex mu_; std::condition_variable cv_;
    std::atomic<int> sleepers_{0};
    std::string placement_;
};

} // namespace p100e
