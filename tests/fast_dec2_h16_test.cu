// P100E_DEC2_H16 correctness (fast/attn_dec2.cu, q8_0 cache, per-GPU Qwen3.8-27B shape Hq 12 / Hkv 2 / D 256):
// random normal keys / values / queries quantized to q8_0 by kv_append, depths 2K / 32K / 128K, modes 0 / 1 / 2.
//  - per mode: the T = 4 call (p0 = n - 4) row t is bitwise the T = 1 call at n - 4 + t (the MTP verify contract)
//  - per mode: a paged cache (256-position pages in shuffled order) gives the contiguous cache's bits
//  - modes 1 / 2 vs mode 0: max abs difference and max abs / max |out| per depth; mode 0 vs an fp64 host reference of
//    the same quantized cache for scale (row 0 only)
// Two query scales: std 1 (flat softmax, scores ~N(0, 1)) and std 4 (peaky, scores ~N(0, 16)).
// usage: p100e-fast-dec2-h16-test (CUDA_VISIBLE_DEVICES picks the GPU). Exit 0 = all bitwise checks pass and the
// mode 1 / 2 differences are under the stated tolerance (max abs / max |out| < 2e-2), finite outputs.
#include "fast/attn.cuh"
#include "fast/attn_dec2.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
namespace F = p100e::fast;
constexpr int Hq = 12, Hkv = 2, D = 256, G = Hq / Hkv;

__device__ __forceinline__ uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }
__global__ void fill_normal(float * p, size_t n, uint32_t seed, float sd) {   // Box-Muller from a counter hash
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t h1 = hash32((uint32_t) i * 2654435761u + seed), h2 = hash32(h1 ^ 0x9e3779b9u ^ seed);
    const float u1 = ((h1 >> 8) + 1) * (1.0f / 16777217.0f), u2 = (h2 >> 8) * (1.0f / 16777216.0f);
    p[i] = sd * sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}
static void fill(float * p, size_t n, uint32_t seed, float sd) { fill_normal<<<(unsigned) ((n + 255) / 256), 256>>>(p, n, seed, sd); }
static std::vector<float> host(const float * d, size_t n) { std::vector<float> h(n); CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h; }
static void set_env(const char * k, int m) {
    char b[8]; snprintf(b, sizeof b, "%d", m);
#ifdef _WIN32
    _putenv_s(k, b);
#else
    setenv(k, b, 1);
#endif
    F::attn_dec2_reload_env();
}
static void set_mode(int m) { set_env("P100E_DEC2_H16", m); }
static uint32_t hash32h(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }
static double normal_h(size_t i, uint32_t seed) {   // host copy of fill_normal (fp64: the unquantized reference)
    const uint32_t h1 = hash32h((uint32_t) i * 2654435761u + seed), h2 = hash32h(h1 ^ 0x9e3779b9u ^ seed);
    const double u1 = ((h1 >> 8) + 1) * (1.0 / 16777217.0), u2 = (h2 >> 8) * (1.0 / 16777216.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
}
static float hf(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }

int main() {
    const int depths[3] = {2048, 32768, 131072};
    const int n_ctx = 131072, PS = 8;   // 256-position pages
    const float scale = 1.0f / 16.0f;
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("device: %s, split %d\n", pr.name, F::attn_dec2_nsplit(Hkv));
    F::kv_cache c = F::kv_alloc(F::KV_Q8_0, n_ctx, Hkv, D);
    if (!c.k) { printf("alloc failed\n"); return 2; }
    const size_t rowb = F::kv_row_bytes(F::KV_Q8_0, Hkv, D);
    const int CH = 4096;
    float * kf, * vf;
    CK(cudaMalloc(&kf, (size_t) CH * Hkv * D * 4)); CK(cudaMalloc(&vf, (size_t) CH * Hkv * D * 4));
    for (int p = 0; p < n_ctx; p += CH) {
        fill(kf, (size_t) CH * Hkv * D, 1000 + p, 1.0f);
        fill(vf, (size_t) CH * Hkv * D, 5000000 + p, 1.0f);
        F::kv_append(c, kf, vf, p, CH, s);
    }
    // paged copy: page i of the sequence at pool page perm[i]
    const int np = n_ctx >> PS;
    std::vector<int32_t> perm(np);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(123));
    const size_t pstride = rowb << PS;
    char * pk, * pv; CK(cudaMalloc(&pk, pstride * np)); CK(cudaMalloc(&pv, pstride * np));
    for (int i = 0; i < np; ++i) {
        CK(cudaMemcpyAsync(pk + perm[i] * pstride, (char *) c.k + i * pstride, pstride, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(pv + perm[i] * pstride, (char *) c.v + i * pstride, pstride, cudaMemcpyDeviceToDevice, s));
    }
    int32_t * dpt; CK(cudaMalloc(&dpt, np * 4)); CK(cudaMemcpy(dpt, perm.data(), np * 4, cudaMemcpyHostToDevice));
    F::kv_cache cp = c;
    cp.k = pk; cp.v = pv; cp.pt = dpt; cp.rtab = nullptr; cp.psh = PS; cp.pstride = pstride;
    // host copy of the quantized cache (fp64 reference)
    std::vector<uint8_t> hk(rowb * n_ctx), hv(rowb * n_ctx);
    CK(cudaMemcpy(hk.data(), c.k, hk.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), c.v, hv.size(), cudaMemcpyDeviceToHost));
    auto deq = [&](const std::vector<uint8_t> & b, int p, int h, int d) {
        const uint8_t * row = b.data() + (size_t) p * rowb + (size_t) h * (D / 32 * 34);
        uint16_t sc; memcpy(&sc, row + (d / 32) * 2, 2);
        return (double) hf(sc) * (double) (int8_t) row[D / 32 * 2 + d];
    };

    float * q, * oT, * o1, * oP;
    CK(cudaMalloc(&q, 4 * Hq * D * 4)); CK(cudaMalloc(&oT, 4 * Hq * D * 4));
    CK(cudaMalloc(&o1, 4 * Hq * D * 4)); CK(cudaMalloc(&oP, 4 * Hq * D * 4));
    int fails = 0;
    const double TOL = 2e-2;
    for (float qsd : {1.0f, 4.0f}) {
        fill(q, 4 * Hq * D, 77 + (uint32_t) qsd, qsd);
        const std::vector<float> hq = host(q, 4 * Hq * D);
        for (int n : depths) {
            const int p0 = n - 4;
            std::vector<float> ref0;   // mode 0 T = 4 output
            // fp64 references for row 0 (position p0, keys 0..p0): ex = the quantized cache (what the kernel reads),
            // exf = the unquantized normal K / V (so the q8_0 cache's own error is printed for scale)
            auto attn64 = [&](auto kval, auto vval) {
                std::vector<double> o((size_t) Hq * D, 0.0), sc(p0 + 1);
                for (int h = 0; h < Hq; ++h) {
                    const int hk_ = h / G;
                    double mx = -1e300, den = 0;
                    for (int p = 0; p <= p0; ++p) {
                        double a = 0;
                        for (int d = 0; d < D; ++d) a += (double) (hq[h * D + d] * scale) * kval(p, hk_, d);
                        sc[p] = a; mx = std::max(mx, a);
                    }
                    for (int p = 0; p <= p0; ++p) { sc[p] = std::exp(sc[p] - mx); den += sc[p]; }
                    for (int p = 0; p <= p0; ++p)
                        for (int d = 0; d < D; ++d) o[(size_t) h * D + d] += sc[p] * vval(p, hk_, d);
                    for (int d = 0; d < D; ++d) o[(size_t) h * D + d] /= den;
                }
                return o;
            };
            const std::vector<double> ex = attn64([&](int p, int h, int d) { return deq(hk, p, h, d); },
                                                  [&](int p, int h, int d) { return deq(hv, p, h, d); });
            const std::vector<double> exf = attn64(
                [&](int p, int h, int d) { return normal_h(((size_t) (p % CH) * Hkv + h) * D + d, 1000 + p / CH * CH); },
                [&](int p, int h, int d) { return normal_h(((size_t) (p % CH) * Hkv + h) * D + d, 5000000 + p / CH * CH); });
            {
                double a = 0, m = 0;
                for (int i = 0; i < Hq * D; ++i) { a = std::max(a, std::fabs(ex[i] - exf[i])); m = std::max(m, std::fabs(exf[i])); }
                printf("qsd %.0f depth %6d q8_0 cache vs unquantized (fp64, row 0): max_abs %.3e max_rel %.3e\n", qsd, n, a, a / m);
            }
            for (int mode = 0; mode <= 2; ++mode) {
                set_mode(mode);
                if (!F::attn_decode2(q, c, oT, 4, p0, nullptr, Hq, scale, s)) { printf("unsupported\n"); return 2; }
                const std::vector<float> hT = host(oT, 4 * Hq * D);
                int tinv_bad = 0, nonfinite = 0;
                for (float x : hT) nonfinite += !std::isfinite(x);
                for (int t = 0; t < 4; ++t) {
                    F::attn_decode2(q + (size_t) t * Hq * D, c, o1, 1, p0 + t, nullptr, Hq, scale, s);
                    const std::vector<float> h1 = host(o1, Hq * D);
                    tinv_bad += memcmp(h1.data(), hT.data() + (size_t) t * Hq * D, Hq * D * 4) != 0;
                }
                F::attn_decode2(q, cp, oP, 4, p0, nullptr, Hq, scale, s);
                CK(cudaGetLastError());
                const std::vector<float> hP = host(oP, 4 * Hq * D);
                bool paged_ok = memcmp(hP.data(), hT.data(), hT.size() * 4) == 0;
                bool pf_ok = true;   // mode 2: the K prefetch off (P100E_DEC2_H16_PF=0) gives the same bits
                if (mode == 2) {
                    set_env("P100E_DEC2_H16_PF", 0);
                    F::attn_decode2(q, c, oP, 4, p0, nullptr, Hq, scale, s);
                    pf_ok = memcmp(host(oP, 4 * Hq * D).data(), hT.data(), hT.size() * 4) == 0;
                    set_env("P100E_DEC2_H16_PF", 1);
                }
                double ea = 0, emax = 0;   // vs fp64 (row 0)
                for (int i = 0; i < Hq * D; ++i) { ea = std::max(ea, std::fabs(hT[i] - ex[i])); emax = std::max(emax, std::fabs(ex[i])); }
                char cmp[160] = "";
                if (mode == 0) ref0 = hT;
                else {
                    double da = 0, dm = 0;
                    for (size_t i = 0; i < hT.size(); ++i) { da = std::max(da, (double) std::fabs(hT[i] - ref0[i])); dm = std::max(dm, (double) std::fabs(ref0[i])); }
                    snprintf(cmp, sizeof cmp, " | vs mode0: max_abs %.3e max_rel %.3e", da, da / dm);
                    if (!(da / dm < TOL)) ++fails;
                }
                const bool ok = tinv_bad == 0 && paged_ok && pf_ok && nonfinite == 0 && emax > 0 && ea / emax < TOL;
                if (!ok) ++fails;
                printf("qsd %.0f depth %6d mode %d: T-inv %s paged %s%s finite %s | vs fp64 row0: max_abs %.3e max_rel %.3e%s\n",
                       qsd, n, mode, tinv_bad ? "FAIL" : "ok", paged_ok ? "ok" : "FAIL",
                       mode == 2 ? (pf_ok ? " pf0=pf1 ok" : " pf0=pf1 FAIL") : "", nonfinite ? "FAIL" : "ok", ea,
                       ea / emax, cmp);
                fflush(stdout);
            }
        }
    }
    set_mode(0);
    printf(fails ? "FAILED (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
