// p100e-fast-gemm-shapes-bench: every fold GEMM shape of Qwen3.8-27B's prefill on one
// GPU of the TP=2 split (tp_model pf_groups: per-layer launch groups), at T tokens per forward, through
// fast::fold_gemm with each fold_opts::sass arm against the compiled kernel (arm 0):
//   - bitwise: every output (f32, or f16 for the out16 groups) of every arm and launch pattern must equal arm 0's
//     single-launch output (memcmp), so the cubins are exact and the 4-chunk split is T-invariant;
//   - time: a single launch over T tokens, and the serving pattern (P100E_PF_CHUNKS=4: 4 streams, T/4 tokens each,
//     launched together), min over rounds of the mean of R launches; TFLOPS and % of 18.7 TFLOPS (HFMA2 peak).
// usage: p100e-fast-gemm-shapes-bench [T ...]   (default 512 1024 2048; T must be a multiple of 512)
// env: BENCH_ARMS="0 1 2" (fold_opts::sass values; 3 = unpatched cubin), BENCH_SHAPES="ffn_down ..." (names below),
//      BENCH_ROUNDS (default 5), BENCH_MS (target ms per timed batch, default 150), P100E_PF_SASS16 (read by gemm.cu).
// Needs a cc 6.0 GPU for the cubin arms (elsewhere every arm runs the compiled kernel and the times match).
#include "fast/gemm.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace p100e;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct shape {
    const char * name;
    int K;
    std::vector<int> rows;   // segments of one launch
    bool out16;
    int per_model;           // launches of this group per forward (64 layers: 48 GDN, 16 attention)
};

static std::vector<int> ints(const char * s, std::vector<int> def) {
    if (!s || !*s) return def;
    std::vector<int> v;
    std::istringstream is(s);
    for (int x; is >> x;) v.push_back(x);
    return v;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d, %d SMs, %d MHz)%s\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.clockRate / 1000, prop.major == 6 && prop.minor == 0 ? "" : "  (not sm_60: every arm runs the compiled kernel)");
    const char * s16 = getenv("P100E_PF_SASS16");
    printf("P100E_PF_SASS16=%s\n", s16 ? s16 : "(unset: out16 cubin on)");
    // per GPU (TP=2): E 5120, FF 17408 / 2, GDN qkv 10240 / 2, gate 6144 / 2, beta / alpha 48 / 2, attn q(+gate)
    // 12288 / 2, k / v 1024 / 2, row-parallel K = 6144 / 2 (attn_output, ssm_out) and 17408 / 2 (ffn_down)
    const std::vector<shape> all = {
        {"gdn_in", 5120, {5120, 3072, 24, 24}, false, 48},
        {"attn_qkv", 5120, {6144, 512, 512}, false, 16},
        {"ffn_gate_up", 5120, {8704, 8704}, false, 64},
        {"ssm_out", 3072, {5120}, true, 48},
        {"attn_output", 3072, {5120}, true, 16},
        {"ffn_down", 8704, {5120}, true, 64},
    };
    std::vector<int> Ts;
    for (int i = 1; i < argc; ++i) Ts.push_back(atoi(argv[i]));
    if (Ts.empty()) Ts = {512, 1024, 2048};
    for (int T : Ts)
        if (T < 512 || T % 512) { fprintf(stderr, "T must be a multiple of 512\n"); return 1; }
    const std::vector<int> arms = ints(getenv("BENCH_ARMS"), {0, 1, 2});
    const int rounds = std::max(1, atoi(getenv("BENCH_ROUNDS") ? getenv("BENCH_ROUNDS") : "5"));
    const double target_ms = getenv("BENCH_MS") ? atof(getenv("BENCH_MS")) : 150.0;
    std::string only = getenv("BENCH_SHAPES") ? getenv("BENCH_SHAPES") : "";
    const int Tmax = *std::max_element(Ts.begin(), Ts.end());
    const int LDX = 8704;   // tp_model's P.ldx on this model (max(E, FFl, Hl*HD, HVl*DV) rounded to 64)
    const int NCH = 4;      // P100E_PF_CHUNKS default
    const double PEAK = 18.7;

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto dev_half = [&](size_t n, float sc) {
        std::vector<half> h(n);
        for (auto & v : h) v = __float2half(nd(rng) * sc);
        half * d;
        CK(cudaMalloc(&d, n * 2));
        CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
        return d;
    };
    half * x = dev_half((size_t) Tmax * LDX, 4.0f);
    std::vector<float> hcs(Tmax);
    for (auto & v : hcs) v = ldexpf(1.0f, (int) (rng() % 7) - 3);
    float * cs;
    CK(cudaMalloc(&cs, Tmax * 4));
    CK(cudaMemcpy(cs, hcs.data(), Tmax * 4, cudaMemcpyHostToDevice));
    int * sat;
    CK(cudaMalloc(&sat, 4));
    CK(cudaMemset(sat, 0, 4));
    cudaStream_t st[NCH];
    for (auto & s : st) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1, fk[NCH];
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (auto & e : fk) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

    int fails = 0;
    double tot_ms[2][8][16] = {};   // [pattern][arm index][T index]: per-forward GEMM time summed over shapes
    printf("\n%-12s %5s %-7s %4s %10s %8s %6s %10s %8s %6s  %s\n", "shape", "T", "out", "arm", "1x us", "TFLOPS", "%pk",
           "4ch us", "TFLOPS", "%pk", "bitwise vs arm 0 (1x / 4ch)");
    for (const shape & sh : all) {
        if (!only.empty() && (" " + only + " ").find(std::string(" ") + sh.name + " ") == std::string::npos) continue;
        const int ns = (int) sh.rows.size();
        int M = 0;
        for (int r : sh.rows) M += r;
        std::vector<half *> w(ns);
        for (int i = 0; i < ns; ++i) w[i] = dev_half((size_t) sh.rows[i] * sh.K, 0.05f);
        const size_t esz = sh.out16 ? 2 : 4;
        // outputs [T][rows_i] per segment, one set for the reference and one for the arm under test
        std::vector<void *> yr(ns), yt(ns);
        for (int i = 0; i < ns; ++i) {
            CK(cudaMalloc(&yr[i], (size_t) Tmax * sh.rows[i] * esz));
            CK(cudaMalloc(&yt[i], (size_t) Tmax * sh.rows[i] * esz));
        }
        for (size_t ti = 0; ti < Ts.size(); ++ti) {
            const int T = Ts[ti];
            const double flop = 2.0 * M * (double) sh.K * T;
            auto launch = [&](int arm, std::vector<void *> & y, int t0, int n, cudaStream_t s) {
                fast::fold_seg segs[4];
                for (int i = 0; i < ns; ++i) {
                    segs[i].w = w[i];
                    segs[i].ldy = sh.rows[i];
                    segs[i].rows = sh.rows[i];
                    if (sh.out16) segs[i].y16 = (half *) y[i] + (int64_t) t0 * sh.rows[i];
                    else segs[i].y = (float *) y[i] + (int64_t) t0 * sh.rows[i];
                }
                fast::fold_opts o;
                o.raster = 4;
                o.out16 = sh.out16;
                o.sat = sat;
                o.sass = arm;
                fast::fold_gemm(segs, ns, x + (int64_t) t0 * LDX, LDX, cs + t0, n, sh.K, s, o);
            };
            auto run = [&](int arm, std::vector<void *> & y, bool chunked) {
                if (!chunked) { launch(arm, y, 0, T, st[0]); return; }
                CK(cudaEventRecord(fk[0], st[0]));
                for (int c = 1; c < NCH; ++c) CK(cudaStreamWaitEvent(st[c], fk[0], 0));
                for (int c = 0; c < NCH; ++c) launch(arm, y, T / NCH * c, T / NCH, st[c]);
                for (int c = 1; c < NCH; ++c) {
                    CK(cudaEventRecord(fk[c], st[c]));
                    CK(cudaStreamWaitEvent(st[0], fk[c], 0));
                }
            };
            auto clear = [&](std::vector<void *> & y) {
                // on st[0] (the timing streams are non-blocking: a legacy-stream memset would race the launches)
                for (int i = 0; i < ns; ++i) CK(cudaMemsetAsync(y[i], 0xff, (size_t) T * sh.rows[i] * esz, st[0]));
                CK(cudaStreamSynchronize(st[0]));
            };
            auto same = [&](long long & nd_) {
                nd_ = 0;
                for (int i = 0; i < ns; ++i) {
                    const size_t n = (size_t) T * sh.rows[i] * esz;
                    std::vector<unsigned char> a(n), b(n);
                    CK(cudaMemcpy(a.data(), yr[i], n, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(b.data(), yt[i], n, cudaMemcpyDeviceToHost));
                    for (size_t j = 0; j < n; j += esz) nd_ += memcmp(&a[j], &b[j], esz) != 0;
                }
                return nd_ == 0;
            };
            // reference: arm 0, one launch
            clear(yr);
            run(0, yr, false);
            CK(cudaDeviceSynchronize());
            // time: R launches per batch sized to ~target_ms, min over rounds (arms interleaved per round)
            auto time_once = [&](int arm, bool chunked, int R) {
                CK(cudaEventRecord(e0, st[0]));
                for (int i = 0; i < R; ++i) run(arm, yt, chunked);
                CK(cudaEventRecord(e1, st[0]));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return ms / R;
            };
            for (int a : arms) for (int c = 0; c < 2; ++c) time_once(a, c, 2);   // warm (cubin loads, clocks)
            const float est = time_once(0, false, 3);
            const int R = std::max(3, (int) (target_ms / std::max(0.01f, est)));
            std::vector<std::vector<double>> best(arms.size(), std::vector<double>(2, 1e30));
            for (int rd = 0; rd < rounds; ++rd)
                for (size_t ai = 0; ai < arms.size(); ++ai)
                    for (int c = 0; c < 2; ++c) best[ai][c] = std::min(best[ai][c], (double) time_once(arms[ai], c, R));
            for (size_t ai = 0; ai < arms.size(); ++ai) {
                long long d1, d4;
                clear(yt);
                run(arms[ai], yt, false);
                CK(cudaDeviceSynchronize());
                const bool ok1 = same(d1);
                clear(yt);
                run(arms[ai], yt, true);
                CK(cudaDeviceSynchronize());
                const bool ok4 = same(d4);
                if (!ok1 || !ok4) ++fails;
                const double u1 = best[ai][0] * 1000, u4 = best[ai][1] * 1000;
                const double t1 = flop / (u1 * 1e6), t4 = flop / (u4 * 1e6);
                printf("%-12s %5d %-7s %4d %10.1f %8.2f %5.1f%% %10.1f %8.2f %5.1f%%  %s / %s", sh.name, T,
                       sh.out16 ? "f16" : "f32", arms[ai], u1, t1, 100 * t1 / PEAK, u4, t4, 100 * t4 / PEAK,
                       ok1 ? "EXACT" : "DIFF", ok4 ? "EXACT" : "DIFF");
                if (!ok1 || !ok4) printf("  (%lld / %lld values differ)", d1, d4);
                if (ai > 0) printf("  1x %+.2f%% 4ch %+.2f%% vs arm %d", 100 * (best[0][0] / best[ai][0] - 1),
                                   100 * (best[0][1] / best[ai][1] - 1), arms[0]);
                printf("\n");
                tot_ms[0][ai][ti] += best[ai][0] * sh.per_model;
                tot_ms[1][ai][ti] += best[ai][1] * sh.per_model;
            }
        }
        for (int i = 0; i < ns; ++i) { cudaFree(w[i]); cudaFree(yr[i]); cudaFree(yt[i]); }
    }
    if (only.empty()) {
        printf("\nper-forward weight-GEMM time on one GPU (64 layers, sum over the shapes above x launches per forward):\n");
        for (size_t ti = 0; ti < Ts.size(); ++ti)
            for (size_t ai = 0; ai < arms.size(); ++ai)
                printf("  T %5d arm %d: 1x %8.2f ms  4ch %8.2f ms  (%.3f ms/token 4ch)%s\n", Ts[ti], arms[ai],
                       tot_ms[0][ai][ti], tot_ms[1][ai][ti], tot_ms[1][ai][ti] / Ts[ti],
                       ai ? (" " + std::to_string(100 * (tot_ms[1][0][ti] / tot_ms[1][ai][ti] - 1)) + "% 4ch vs arm 0").c_str() : "");
    }
    int hs = 0;
    CK(cudaMemcpy(&hs, sat, 4, cudaMemcpyDeviceToHost));
    printf("saturation count %d (expected 0)\n%s (%d failing checks)\n", hs, fails ? "FAILED" : "ALL PASSED", fails);
    return fails ? 2 : 0;
}
