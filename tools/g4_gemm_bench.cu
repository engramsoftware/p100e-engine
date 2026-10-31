// Microbenchmark for the Gemma 4 trainer GEMMs on one P100 (speed S7). Real E4B shapes, synthetic
// data (fp16 weights N(0, 0.02); activations N(0, 1) with 1% outlier channels at 300-1000 x; cotangents 1e-3 x the same
// shape). Errors are against an f64 cuBLAS reference on the same fp16 weights.
//   g4_gemm_bench [T=1800] [reps=5] [parts=shapes,fuse,lora,layer]
#include "g4_gemm.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace p100e;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %d at %d\n", (int) e_, __LINE__); exit(1); } } while (0)

namespace {

cublasHandle_t cb;
cudaStream_t st, st2;
cudaEvent_t ev0, ev1, evj;
int REPS = 5;
constexpr int RT = 1024;
float * w32 = nullptr;   // the trainer's widen tile [RT][maxin]

__global__ void widen_k(const half * __restrict__ a, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(a[i]);
}
__global__ void to_half_k(const float * __restrict__ a, half * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(a[i]);
}
__global__ void h2d_k(const half * __restrict__ a, double * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (double) __half2float(a[i]);
}
__global__ void f2d_k(const float * __restrict__ a, double * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (double) a[i];
}
// prescale for the f16-compute cuBLAS path (same scheme as the fold) and its epilogue y = cs[t] * f32(h)
__global__ void prescale_k(const float * __restrict__ x, half * __restrict__ x16, float * __restrict__ cs, int K) {
    const int t = blockIdx.x;
    float m = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) m = fmaxf(m, fabsf(x[(int64_t) t * K + i]));
    __shared__ float sm[256];
    sm[threadIdx.x] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]); __syncthreads(); }
    m = sm[0];
    const int e = m > 0.0f ? ilogbf(m) - 3 : 0;
    const float s = ldexpf(1.0f, -e);
    for (int i = threadIdx.x; i < K; i += 256) x16[(int64_t) t * K + i] = __float2half_rn(x[(int64_t) t * K + i] * s);
    if (threadIdx.x == 0) cs[t] = ldexpf(1.0f, e);
}
__global__ void epi_k(const half * __restrict__ h, const float * __restrict__ cs, float * __restrict__ y, int O, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(h[i]) * cs[i / O];
}

unsigned nb(int64_t n) { return (unsigned) ((n + 255) / 256); }

template <typename F> double timeit(F f, int reps = -1) {
    if (reps < 0) reps = REPS;
    f(); f();
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < reps; ++i) f();
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms / reps;
}

std::mt19937 rng(12345);
void * dmal(size_t b) { void * p; CK(cudaMalloc(&p, b)); return p; }
half * rand_w(int64_t n, float sd) {
    std::vector<half> h(n);
    std::normal_distribution<float> nd(0.0f, sd);
    for (auto & v : h) v = __float2half(nd(rng));
    half * d = (half *) dmal(n * 2);
    CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
}
float * rand_f(int64_t n, float sd) {
    std::vector<float> h(n);
    std::normal_distribution<float> nd(0.0f, sd > 0 ? sd : 1.0f);
    for (auto & v : h) v = sd > 0 ? nd(rng) : 0.0f;
    float * d = (float *) dmal(n * 4);
    CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}
// rows of K values: N(0, sd), 1% of the channels (the same in every row) scaled by 300..1000
float * rand_act(int T, int K, float sd) {
    std::vector<float> h((size_t) T * K), sc(K, 1.0f);
    std::normal_distribution<float> nd(0.0f, sd);
    std::uniform_real_distribution<float> ud(300.0f, 1000.0f);
    std::uniform_int_distribution<int> ui(0, K - 1);
    for (int j = 0; j < K / 100; ++j) sc[ui(rng)] = ud(rng) / 3.0f;   // ~3 sigma of N(0,1) x sc reaches 300..1000
    for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) h[(size_t) t * K + k] = nd(rng) * sc[k];
    float * d = (float *) dmal(h.size() * 4);
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// the trainer's current paths (g4_train::prod / tprod)
void prod_cur(const half * W, int O, int I, const float * x, float * y, int T) {
    const float one = 1, zero = 0;
    for (int r0 = 0; r0 < O; r0 += RT) {
        const int nr = std::min(RT, O - r0);
        const int64_t n = (int64_t) nr * I;
        widen_k<<<nb(n), 256, 0, st>>>(W + (size_t) r0 * I, w32, n);
        CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, I, &one, w32, I, x, I, &zero, y + r0, O));
    }
}
void tprod_cur(const half * W, int O, int I, const float * yb, float * xb, int T, bool add) {
    const float one = 1;
    float beta = add ? 1.0f : 0.0f;
    for (int r0 = 0; r0 < O; r0 += RT) {
        const int nr = std::min(RT, O - r0);
        const int64_t n = (int64_t) nr * I;
        widen_k<<<nb(n), 256, 0, st>>>(W + (size_t) r0 * I, w32, n);
        CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, nr, &one, w32, I, yb + r0, O, &beta, xb, I));
        beta = 1.0f;
    }
}

struct err { double rel, mx; };
// y [T][n] (f32) vs ref (f64)
err cmp(const float * y, const double * ref, int64_t n) {
    std::vector<float> a(n);
    std::vector<double> b(n);
    CK(cudaMemcpy(a.data(), y, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), ref, n * 8, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0, me = 0, mr = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = a[i] - b[i];
        se += d * d; sr += b[i] * b[i];
        me = std::max(me, std::fabs(d)); mr = std::max(mr, std::fabs(b[i]));
    }
    return {std::sqrt(se / std::max(sr, 1e-300)), me / std::max(mr, 1e-300)};
}

struct shape { const char * name; int O, I; };

void row(const char * what, const char * meth, double ms, double gflop, err e) {
    printf("%-10s %-26s %8.3f ms %7.2f TFLOPS  rel %.2e  max %.2e\n", what, meth, ms, gflop / ms * 1e-9 * 1e3 / 1e3, e.rel, e.mx);
}

g4g::scratch S;

// ---- part 1: one weight, forward and backward, every method ----
void part_shapes(int T) {
    const shape sh[] = {{"q_s", 2048, 2560}, {"kv_s", 512, 2560}, {"o_s", 2560, 2048}, {"q_f", 4096, 2560}, {"kv_f", 1024, 2560},
                        {"o_f", 2560, 4096}, {"gate/up", 10240, 2560}, {"down", 2560, 10240}, {"pl_gate", 256, 2560}, {"pl_proj", 2560, 256}};
    printf("\n== per weight, T = %d (fwd: y = x W^T; bwd: dX = dY W). ms per call, TFLOPS = 2 T O I / time ==\n", T);
    for (const shape & s : sh) {
        const int O = s.O, I = s.I;
        const double gf = 2.0 * T * O * I;
        half * W = rand_w((int64_t) O * I, 0.02f);
        float * Wf = (float *) dmal((size_t) O * I * 4);
        widen_k<<<nb((int64_t) O * I), 256, 0, st>>>(W, Wf, (int64_t) O * I);
        half * Wt = (half *) dmal((size_t) O * I * 2);
        float * x = rand_act(T, I, 1.0f), * yb = rand_act(T, O, 1e-3f);
        float * y = (float *) dmal((size_t) T * std::max(O, I) * 4);
        half * x16 = (half *) dmal((size_t) T * std::max(O, I) * 2), * y16 = (half *) dmal((size_t) T * std::max(O, I) * 2);
        float * cs = (float *) dmal(T * 4);
        double * Wd = (double *) dmal((size_t) O * I * 8), * xd = (double *) dmal((size_t) T * std::max(O, I) * 8), * rd = (double *) dmal((size_t) T * std::max(O, I) * 8);
        h2d_k<<<nb((int64_t) O * I), 256, 0, st>>>(W, Wd, (int64_t) O * I);
        const double one = 1, zero = 0;
        const float onef = 1, zerof = 0;
        // forward reference
        f2d_k<<<nb((int64_t) T * I), 256, 0, st>>>(x, xd, (int64_t) T * I);
        CB(cublasDgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, I, &one, Wd, I, xd, I, &zero, rd, O));
        const int64_t ny = (int64_t) T * O;
        double ms;
        ms = timeit([&] { prod_cur(W, O, I, x, y, T); });                                              row(s.name, "fwd widen1024+SGEMM (now)", ms, gf, cmp(y, rd, ny));
        ms = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, I, &onef, Wf, I, x, I, &zerof, y, O)); });
                                                                                                        row(s.name, "fwd SGEMM cached f32 W", ms, gf, cmp(y, rd, ny));
        const double msw = timeit([&] { widen_k<<<nb((int64_t) O * I), 256, 0, st>>>(W, Wf, (int64_t) O * I); });
        printf("%-10s %-26s %8.3f ms (one widen of the whole W)\n", s.name, "  widen whole W", msw);
        ms = timeit([&] {
            to_half_k<<<nb((int64_t) T * I), 256, 0, st>>>(x, x16, (int64_t) T * I);
            CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, I, &onef, W, CUDA_R_16F, I, x16, CUDA_R_16F, I, &zerof, y, CUDA_R_32F, O,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); });                                row(s.name, "fwd GemmEx f16 in, 32F", ms, gf, cmp(y, rd, ny));
        ms = timeit([&] {
            prescale_k<<<T, 256, 0, st>>>(x, x16, cs, I);
            const half h1 = __float2half(1.0f), h0 = __float2half(0.0f);
            CB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, I, &h1, W, CUDA_R_16F, I, x16, CUDA_R_16F, I, &h0, y16, CUDA_R_16F, O,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
            epi_k<<<nb(ny), 256, 0, st>>>(y16, cs, y, O, ny); });                                         row(s.name, "fwd HGEMM 16F (prescaled)", ms, gf, cmp(y, rd, ny));
        for (int sa = 0; sa <= 2; ++sa) {
            S.sass = sa;
            g4g::fseg fs{W, O, y, O};
            ms = timeit([&] { g4g::fwd(&fs, 1, x, I, T, I, S, st); });
            row(s.name, sa == 0 ? "fwd fold (compiled)" : sa == 1 ? "fwd fold (SASS v0)" : "fwd fold (SASS v1)", ms, gf, cmp(y, rd, ny));
        }
        S.sass = 1;
        for (int ch : {64, 32, 16, 8}) {
            S.chain = ch;
            g4g::fseg fs{W, O, y, O};
            ms = timeit([&] { g4g::fwd(&fs, 1, x, I, T, I, S, st); });
            char b[48]; snprintf(b, sizeof b, "fwd fold chain %d", ch);
            row(s.name, b, ms, gf, cmp(y, rd, ny));
        }
        S.chain = 256;
        // backward reference: dX [T][I] = yb [T][O] W [O][I]
        f2d_k<<<nb(ny), 256, 0, st>>>(yb, xd, ny);
        CB(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, O, &one, Wd, I, xd, O, &zero, rd, I));
        const int64_t nx = (int64_t) T * I;
        ms = timeit([&] { tprod_cur(W, O, I, yb, y, T, false); });                                     row(s.name, "bwd widen1024+SGEMM (now)", ms, gf, cmp(y, rd, nx));
        ms = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, O, &onef, Wf, I, yb, O, &zerof, y, I)); });
                                                                                                        row(s.name, "bwd SGEMM cached f32 W", ms, gf, cmp(y, rd, nx));
        ms = timeit([&] {
            to_half_k<<<nb(ny), 256, 0, st>>>(yb, x16, ny);
            CB(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, O, &onef, W, CUDA_R_16F, I, x16, CUDA_R_16F, O, &zerof, y, CUDA_R_32F, I,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); });                                row(s.name, "bwd GemmEx f16 in, 32F", ms, gf, cmp(y, rd, nx));
        ms = timeit([&] {
            prescale_k<<<T, 256, 0, st>>>(yb, x16, cs, O);
            const half h1 = __float2half(1.0f), h0 = __float2half(0.0f);
            CB(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, O, &h1, W, CUDA_R_16F, I, x16, CUDA_R_16F, O, &h0, y16, CUDA_R_16F, I,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
            epi_k<<<nb(nx), 256, 0, st>>>(y16, cs, y, I, nx); });                                         row(s.name, "bwd HGEMM 16F (prescaled)", ms, gf, cmp(y, rd, nx));
        g4g::bseg bs{W, nullptr, O, yb, O, 1.0f};
        ms = timeit([&] { g4g::bwd(&bs, 1, y, I, T, I, false, S, st); });                              row(s.name, "bwd fold (transpose+fold)", ms, gf, cmp(y, rd, nx));
        for (int ch : {64, 32, 16, 8}) {
            S.chain = ch;
            ms = timeit([&] { g4g::bwd(&bs, 1, y, I, T, I, false, S, st); });
            char b[48]; snprintf(b, sizeof b, "bwd fold chain %d", ch);
            row(s.name, b, ms, gf, cmp(y, rd, nx));
        }
        S.chain = 256;
        g4g::build_wt(&bs, 1, I, Wt, st);
        ms = timeit([&] { g4g::bwd_wt(&bs, 1, Wt, y, I, T, I, false, S, st); });                       row(s.name, "bwd fold (cached W^T)", ms, gf, cmp(y, rd, nx));
        const double mst = timeit([&] { g4g::build_wt(&bs, 1, I, Wt, st); });
        printf("%-10s %-26s %8.3f ms\n", s.name, "  transpose W", mst);
        for (void * p : {(void *) W, (void *) Wf, (void *) Wt, (void *) x, (void *) yb, (void *) y, (void *) x16, (void *) y16, (void *) cs, (void *) Wd, (void *) xd, (void *) rd}) cudaFree(p);
    }
}

// ---- LoRA module: the trainer's 2 fwd + 4 bwd SGEMMs (r = 16) ----
struct lora { int O, I; float * A, * B, * dA, * dB, * t; };
lora mk_lora(int O, int I, int T, int r) {
    lora l{O, I, rand_f((int64_t) r * I, 1.0f / sqrtf((float) I)), rand_f((int64_t) O * r, 1e-3f), rand_f((int64_t) r * I, 0), rand_f((int64_t) O * r, 0),
           rand_f((int64_t) T * r, 1.0f)};
    return l;
}
float * rtmp = nullptr;
int R = 16;
const float sL = 1.0f;
void lora_fwd(lora & m, const float * x, float * y, int T) {
    const float one = 1, zero = 0;
    CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, T, m.I, &one, m.A, m.I, x, m.I, &zero, m.t, R));
    CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.O, T, R, &sL, m.B, R, m.t, R, &one, y, m.O));
}
// the LoRA grads (rtmp = yb B, dA, dB); with_dx: also xb += s rtmp A (the trainer's 4th GEMM)
void lora_bwd(lora & m, const float * x, const float * yb, float * xb, int T, bool with_dx, float * rt) {
    const float one = 1, zero = 0;
    CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, T, m.O, &one, m.B, R, yb, m.O, &zero, rt, R));
    CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, m.I, R, T, &sL, x, m.I, rt, R, &one, m.dA, m.I));
    CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, R, m.O, T, &sL, m.t, R, yb, m.O, &one, m.dB, R));
    if (with_dx) CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, m.I, T, R, &sL, m.A, m.I, rt, R, &one, xb, m.I));
}

void part_lora(int T) {
    printf("\n== LoRA r = %d per module, T = %d (SGEMM, as the trainer) ==\n", R, T);
    const shape sh[] = {{"q_s", 2048, 2560}, {"kv_s", 512, 2560}, {"o_s", 2560, 2048}, {"gate/up", 10240, 2560}, {"down", 2560, 10240}};
    for (const shape & s : sh) {
        lora m = mk_lora(s.O, s.I, T, R);
        float * x = rand_act(T, s.I, 1.0f), * yb = rand_act(T, s.O, 1e-3f), * y = rand_f((int64_t) T * s.O, 1), * xb = rand_f((int64_t) T * s.I, 1);
        const float one = 1, zero = 0;
        const double f1 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, T, m.I, &one, m.A, m.I, x, m.I, &zero, m.t, R)); });
        const double f2 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, m.O, T, R, &sL, m.B, R, m.t, R, &one, y, m.O)); });
        const double b1 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, T, m.O, &one, m.B, R, yb, m.O, &zero, rtmp, R)); });
        const double b2 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, m.I, R, T, &sL, x, m.I, rtmp, R, &one, m.dA, m.I)); });
        const double b3 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, R, m.O, T, &sL, m.t, R, yb, m.O, &one, m.dB, R)); });
        const double b4 = timeit([&] { CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, m.I, T, R, &sL, m.A, m.I, rtmp, R, &one, xb, m.I)); });
        printf("%-10s fwd xA^T %.3f  +tB^T %.3f | bwd ybB %.3f  dA %.3f  dB %.3f  xb+=rA %.3f ms  (fwd %.3f, bwd %.3f)\n", s.name, f1, f2, b1, b2, b3, b4,
               f1 + f2, b1 + b2 + b3 + b4);
        for (void * p : {(void *) m.A, (void *) m.B, (void *) m.dA, (void *) m.dB, (void *) m.t, (void *) x, (void *) yb, (void *) y, (void *) xb}) cudaFree(p);
    }
}

// ---- fusion: q / k / v and gate / up in one fwd launch; the concatenated-K bwd with the LoRA dX terms ----
void part_fuse(int T) {
    printf("\n== fusion, T = %d (sliding layer with its own KV: q 2048, k / v 512; MLP 10240) ==\n", T);
    const int E = 2560, Q = 2048, KV = 512, FF = 10240;
    half * Wq = rand_w((int64_t) Q * E, 0.02f), * Wk = rand_w((int64_t) KV * E, 0.02f), * Wv = rand_w((int64_t) KV * E, 0.02f);
    half * Wg = rand_w((int64_t) FF * E, 0.02f), * Wu = rand_w((int64_t) FF * E, 0.02f);
    float * x = rand_act(T, E, 1.0f), * yq = rand_f((int64_t) T * Q, 1), * yk = rand_f((int64_t) T * KV, 1), * yv = rand_f((int64_t) T * KV, 1);
    float * g = rand_f((int64_t) T * FF, 1), * u = rand_f((int64_t) T * FF, 1);
    float * bq = rand_act(T, Q, 1e-3f), * bk = rand_act(T, KV, 1e-3f), * bv = rand_act(T, KV, 1e-3f), * bg = rand_act(T, FF, 1e-3f), * bu = rand_act(T, FF, 1e-3f);
    float * dc = rand_f((int64_t) T * E, 1), * dc2 = rand_f((int64_t) T * E, 1);
    lora lq = mk_lora(Q, E, T, R), lk = mk_lora(KV, E, T, R), lv = mk_lora(KV, E, T, R), lg = mk_lora(FF, E, T, R), lu = mk_lora(FF, E, T, R);
    float * rt[5];
    for (float *& p : rt) p = rand_f((int64_t) T * R, 1);
    double ms;
    // fwd
    ms = timeit([&] { prod_cur(Wq, Q, E, x, yq, T); prod_cur(Wk, KV, E, x, yk, T); prod_cur(Wv, KV, E, x, yv, T); });
    printf("qkv fwd   now (3 x widen+SGEMM)          %8.3f ms\n", ms);
    ms = timeit([&] { g4g::fseg a{Wq, Q, yq, Q}, b{Wk, KV, yk, KV}, c{Wv, KV, yv, KV};
                      g4g::fwd(&a, 1, x, E, T, E, S, st); g4g::fwd(&b, 1, x, E, T, E, S, st); g4g::fwd(&c, 1, x, E, T, E, S, st); });
    printf("qkv fwd   3 x fold                        %8.3f ms\n", ms);
    ms = timeit([&] { g4g::fseg a[3] = {{Wq, Q, yq, Q}, {Wk, KV, yk, KV}, {Wv, KV, yv, KV}}; g4g::fwd(a, 3, x, E, T, E, S, st); });
    printf("qkv fwd   1 fold, 3 segments              %8.3f ms\n", ms);
    ms = timeit([&] { prod_cur(Wg, FF, E, x, g, T); prod_cur(Wu, FF, E, x, u, T); });
    printf("gate+up   now (2 x widen+SGEMM)           %8.3f ms\n", ms);
    ms = timeit([&] { g4g::fseg a{Wg, FF, g, FF}, b{Wu, FF, u, FF}; g4g::fwd(&a, 1, x, E, T, E, S, st); g4g::fwd(&b, 1, x, E, T, E, S, st); });
    printf("gate+up   2 x fold                        %8.3f ms\n", ms);
    ms = timeit([&] { g4g::fseg a[2] = {{Wg, FF, g, FF}, {Wu, FF, u, FF}}; g4g::fwd(a, 2, x, E, T, E, S, st); });
    printf("gate+up   1 fold, 2 segments              %8.3f ms\n", ms);
    // bwd, no LoRA
    ms = timeit([&] { tprod_cur(Wq, Q, E, bq, dc, T, false); tprod_cur(Wk, KV, E, bk, dc, T, true); tprod_cur(Wv, KV, E, bv, dc, T, true); });
    printf("qkv dX    now (3 x widen+SGEMM, beta 1)   %8.3f ms\n", ms);
    ms = timeit([&] { g4g::bseg a{Wq, nullptr, Q, bq, Q, 1}, b{Wk, nullptr, KV, bk, KV, 1}, c{Wv, nullptr, KV, bv, KV, 1};
                      g4g::bwd(&a, 1, dc2, E, T, E, false, S, st); g4g::bwd(&b, 1, dc2, E, T, E, true, S, st); g4g::bwd(&c, 1, dc2, E, T, E, true, S, st); });
    printf("qkv dX    3 x fold (+add)                 %8.3f ms\n", ms);
    ms = timeit([&] { g4g::bseg a[3] = {{Wq, nullptr, Q, bq, Q, 1}, {Wk, nullptr, KV, bk, KV, 1}, {Wv, nullptr, KV, bv, KV, 1}};
                      g4g::bwd(a, 3, dc2, E, T, E, false, S, st); });
    printf("qkv dX    1 fold, K = 3072 concatenated   %8.3f ms\n", ms);
    ms = timeit([&] { tprod_cur(Wg, FF, E, bg, dc, T, false); tprod_cur(Wu, FF, E, bu, dc, T, true); });
    printf("gate+up dX now (2 x widen+SGEMM)          %8.3f ms\n", ms);
    ms = timeit([&] { g4g::bseg a[2] = {{Wg, nullptr, FF, bg, FF, 1}, {Wu, nullptr, FF, bu, FF, 1}}; g4g::bwd(a, 2, dc2, E, T, E, false, S, st); });
    printf("gate+up dX 1 fold, K = 20480              %8.3f ms\n", ms);
    // bwd with LoRA: now = per module tprod + 4 SGEMM; new = 3 grad SGEMMs per module + one fold over [W..., A...]
    ms = timeit([&] {
        tprod_cur(Wq, Q, E, bq, dc, T, false); lora_bwd(lq, x, bq, dc, T, true, rt[0]);
        tprod_cur(Wk, KV, E, bk, dc, T, true); lora_bwd(lk, x, bk, dc, T, true, rt[1]);
        tprod_cur(Wv, KV, E, bv, dc, T, true); lora_bwd(lv, x, bv, dc, T, true, rt[2]); });
    printf("qkv rev+LoRA now                          %8.3f ms\n", ms);
    auto qkv_new = [&](bool side) {
        if (side) { CK(cudaEventRecord(evj, st)); CK(cudaStreamWaitEvent(st2, evj, 0)); CB(cublasSetStream(cb, st2)); }
        lora_bwd(lq, x, bq, nullptr, T, false, rt[0]); lora_bwd(lk, x, bk, nullptr, T, false, rt[1]); lora_bwd(lv, x, bv, nullptr, T, false, rt[2]);
        if (side) { CB(cublasSetStream(cb, st)); }
        // the dX fold needs rtmp (for the A terms): with the side stream it waits on the ybB GEMMs only in the real
        // wiring; here the whole grad set is on st2 so the fold waits for it (worst case); see the 'overlap' rows
        if (side) { CK(cudaEventRecord(evj, st2)); CK(cudaStreamWaitEvent(st, evj, 0)); }
        g4g::bseg a[6] = {{Wq, nullptr, Q, bq, Q, 1}, {Wk, nullptr, KV, bk, KV, 1}, {Wv, nullptr, KV, bv, KV, 1},
                          {nullptr, lq.A, R, rt[0], R, sL}, {nullptr, lk.A, R, rt[1], R, sL}, {nullptr, lv.A, R, rt[2], R, sL}};
        g4g::bwd(a, 6, dc2, E, T, E, false, S, st);
    };
    ms = timeit([&] { qkv_new(false); });
    printf("qkv rev+LoRA new (grads + 1 fold, K 3120) %8.3f ms\n", ms);
    // overlap: the dX fold (needs ybB only) on st while dA / dB run on st2
    auto qkv_ovl = [&] {
        const float one = 1, zero = 0;
        lora * ls[3] = {&lq, &lk, &lv};
        const float * bs[3] = {bq, bk, bv};
        for (int j = 0; j < 3; ++j) CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, T, ls[j]->O, &one, ls[j]->B, R, bs[j], ls[j]->O, &zero, rt[j], R));
        CK(cudaEventRecord(evj, st)); CK(cudaStreamWaitEvent(st2, evj, 0));
        CB(cublasSetStream(cb, st2));
        for (int j = 0; j < 3; ++j) {
            CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, ls[j]->I, R, T, &sL, x, ls[j]->I, rt[j], R, &one, ls[j]->dA, ls[j]->I));
            CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, R, ls[j]->O, T, &sL, ls[j]->t, R, bs[j], ls[j]->O, &one, ls[j]->dB, R));
        }
        CB(cublasSetStream(cb, st));
        g4g::bseg a[6] = {{Wq, nullptr, Q, bq, Q, 1}, {Wk, nullptr, KV, bk, KV, 1}, {Wv, nullptr, KV, bv, KV, 1},
                          {nullptr, lq.A, R, rt[0], R, sL}, {nullptr, lk.A, R, rt[1], R, sL}, {nullptr, lv.A, R, rt[2], R, sL}};
        g4g::bwd(a, 6, dc2, E, T, E, false, S, st);
        CK(cudaEventRecord(evj, st2)); CK(cudaStreamWaitEvent(st, evj, 0));
    };
    ms = timeit(qkv_ovl);
    printf("qkv rev+LoRA new, dA/dB on 2nd stream     %8.3f ms\n", ms);
    ms = timeit([&] { tprod_cur(Wg, FF, E, bg, dc, T, false); lora_bwd(lg, x, bg, dc, T, true, rt[3]);
                      tprod_cur(Wu, FF, E, bu, dc, T, true); lora_bwd(lu, x, bu, dc, T, true, rt[4]); });
    printf("gate+up rev+LoRA now                      %8.3f ms\n", ms);
    ms = timeit([&] { lora_bwd(lg, x, bg, nullptr, T, false, rt[3]); lora_bwd(lu, x, bu, nullptr, T, false, rt[4]);
                      g4g::bseg a[4] = {{Wg, nullptr, FF, bg, FF, 1}, {Wu, nullptr, FF, bu, FF, 1}, {nullptr, lg.A, R, rt[3], R, sL}, {nullptr, lu.A, R, rt[4], R, sL}};
                      g4g::bwd(a, 4, dc2, E, T, E, false, S, st); });
    printf("gate+up rev+LoRA new                      %8.3f ms\n", ms);
    // accuracy of the fused LoRA bwd vs the f32 'now' path (both against f64 is in part 1; here new vs now, relative)
    {
        tprod_cur(Wq, Q, E, bq, dc, T, false); lora_bwd(lq, x, bq, dc, T, true, rt[0]);
        tprod_cur(Wk, KV, E, bk, dc, T, true); lora_bwd(lk, x, bk, dc, T, true, rt[1]);
        tprod_cur(Wv, KV, E, bv, dc, T, true); lora_bwd(lv, x, bv, dc, T, true, rt[2]);
        qkv_new(false);
        std::vector<float> a((size_t) T * E), b((size_t) T * E);
        CK(cudaMemcpy(a.data(), dc, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), dc2, b.size() * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0;
        for (size_t i = 0; i < a.size(); ++i) { se += (double) (a[i] - b[i]) * (a[i] - b[i]); sr += (double) a[i] * a[i]; }
        printf("qkv rev+LoRA dX: fused fold vs f32 now, rel %.2e\n", sqrt(se / sr));
    }
}

// ---- whole-layer GEMM sequence (every linear of one layer, fwd + bwd, LoRA on all 7) ----
struct layerw { half * q, * k, * v, * o, * g, * u, * d, * pg, * pp; lora lq, lk, lv, lo, lg, lu, ld; };
void part_layer(int T) {
    printf("\n== one layer's linears (LoRA r %d on q k v o gate up down), T = %d ==\n", R, T);
    const int E = 2560, FF = 10240, P = 256;
    struct kind { const char * name; int Q, KV; bool own; int count; };
    const kind ks[] = {{"sliding, own KV", 2048, 512, true, 20}, {"full, own KV", 4096, 1024, true, 4}, {"sliding, shared KV", 2048, 512, false, 15}, {"full, shared KV", 4096, 1024, false, 3}};
    float * x = rand_act(T, E, 1.0f), * q = rand_f((int64_t) T * 4096, 1), * k = rand_f((int64_t) T * 1024, 1), * v = rand_f((int64_t) T * 1024, 1);
    float * ob = rand_act(T, 4096, 1.0f), * out = rand_f((int64_t) T * E, 1), * g = rand_f((int64_t) T * FF, 1), * u = rand_f((int64_t) T * FF, 1), * a = rand_act(T, FF, 1.0f);
    float * pg = rand_f((int64_t) T * P, 1), * pa = rand_act(T, P, 1.0f), * yp = rand_f((int64_t) T * E, 1);
    float * yb = rand_act(T, E, 1e-3f), * dob = rand_f((int64_t) T * 4096, 1), * qb = rand_act(T, 4096, 1e-3f), * kb = rand_act(T, 1024, 1e-3f), * vb = rand_act(T, 1024, 1e-3f);
    float * ab = rand_f((int64_t) T * FF, 1), * gb = rand_act(T, FF, 1e-3f), * ub = rand_act(T, FF, 1e-3f), * dc = rand_f((int64_t) T * E, 1), * xb = rand_f((int64_t) T * E, 1), * dpa = rand_f((int64_t) T * P, 1);
    float * rt[7];
    for (float *& p : rt) p = rand_f((int64_t) T * R, 1);
    double tot_now = 0, tot_new = 0, tot_new_f = 0, tot_now_f = 0;
    for (const kind & kd : ks) {
        layerw w{};
        w.q = rand_w((int64_t) kd.Q * E, 0.02f); w.o = rand_w((int64_t) E * kd.Q, 0.02f);
        if (kd.own) { w.k = rand_w((int64_t) kd.KV * E, 0.02f); w.v = rand_w((int64_t) kd.KV * E, 0.02f); }
        w.g = rand_w((int64_t) FF * E, 0.02f); w.u = rand_w((int64_t) FF * E, 0.02f); w.d = rand_w((int64_t) E * FF, 0.02f);
        w.pg = rand_w((int64_t) P * E, 0.02f); w.pp = rand_w((int64_t) E * P, 0.02f);
        w.lq = mk_lora(kd.Q, E, T, R); w.lo = mk_lora(E, kd.Q, T, R); w.lg = mk_lora(FF, E, T, R); w.lu = mk_lora(FF, E, T, R); w.ld = mk_lora(E, FF, T, R);
        if (kd.own) { w.lk = mk_lora(kd.KV, E, T, R); w.lv = mk_lora(kd.KV, E, T, R); }
        const int Q = kd.Q, KV = kd.KV;
        auto fwd_now = [&] {
            prod_cur(w.q, Q, E, x, q, T); lora_fwd(w.lq, x, q, T);
            if (kd.own) { prod_cur(w.k, KV, E, x, k, T); lora_fwd(w.lk, x, k, T); prod_cur(w.v, KV, E, x, v, T); lora_fwd(w.lv, x, v, T); }
            prod_cur(w.o, E, Q, ob, out, T); lora_fwd(w.lo, ob, out, T);
            prod_cur(w.g, FF, E, x, g, T); lora_fwd(w.lg, x, g, T); prod_cur(w.u, FF, E, x, u, T); lora_fwd(w.lu, x, u, T);
            prod_cur(w.d, E, FF, a, out, T); lora_fwd(w.ld, a, out, T);
            prod_cur(w.pg, P, E, x, pg, T); prod_cur(w.pp, E, P, pa, yp, T);
        };
        auto fwd_new = [&] {
            if (kd.own) { g4g::fseg s3[3] = {{w.q, Q, q, Q}, {w.k, KV, k, KV}, {w.v, KV, v, KV}}; g4g::fwd(s3, 3, x, E, T, E, S, st); }
            else { g4g::fseg s1{w.q, Q, q, Q}; g4g::fwd(&s1, 1, x, E, T, E, S, st); }
            lora_fwd(w.lq, x, q, T);
            if (kd.own) { lora_fwd(w.lk, x, k, T); lora_fwd(w.lv, x, v, T); }
            { g4g::fseg s1{w.o, E, out, E}; g4g::fwd(&s1, 1, ob, Q, T, Q, S, st); } lora_fwd(w.lo, ob, out, T);
            { g4g::fseg s2[2] = {{w.g, FF, g, FF}, {w.u, FF, u, FF}}; g4g::fwd(s2, 2, x, E, T, E, S, st); }
            lora_fwd(w.lg, x, g, T); lora_fwd(w.lu, x, u, T);
            { g4g::fseg s1{w.d, E, out, E}; g4g::fwd(&s1, 1, a, FF, T, FF, S, st); } lora_fwd(w.ld, a, out, T);
            { g4g::fseg s1{w.pg, P, pg, P}; g4g::fwd(&s1, 1, x, E, T, E, S, st); }
            { g4g::fseg s1{w.pp, E, yp, E}; g4g::fwd(&s1, 1, pa, P, T, P, S, st); }
        };
        auto bwd_now = [&] {
            tprod_cur(w.pp, E, P, yb, dpa, T, false); tprod_cur(w.pg, P, E, pg, xb, T, true);
            tprod_cur(w.d, E, FF, yb, ab, T, false); lora_bwd(w.ld, a, yb, ab, T, true, rt[6]);
            tprod_cur(w.g, FF, E, gb, dc, T, false); lora_bwd(w.lg, x, gb, dc, T, true, rt[4]);
            tprod_cur(w.u, FF, E, ub, dc, T, true); lora_bwd(w.lu, x, ub, dc, T, true, rt[5]);
            tprod_cur(w.o, E, Q, yb, dob, T, false); lora_bwd(w.lo, ob, yb, dob, T, true, rt[3]);
            tprod_cur(w.q, Q, E, qb, dc, T, false); lora_bwd(w.lq, x, qb, dc, T, true, rt[0]);
            if (kd.own) { tprod_cur(w.k, KV, E, kb, dc, T, true); lora_bwd(w.lk, x, kb, dc, T, true, rt[1]);
                          tprod_cur(w.v, KV, E, vb, dc, T, true); lora_bwd(w.lv, x, vb, dc, T, true, rt[2]); }
        };
        auto bwd_new = [&] {
            { g4g::bseg b{w.pp, nullptr, E, yb, E, 1}; g4g::bwd(&b, 1, dpa, P, T, P, false, S, st); }
            { g4g::bseg b{w.pg, nullptr, P, pg, P, 1}; g4g::bwd(&b, 1, xb, E, T, E, true, S, st); }
            lora_bwd(w.ld, a, yb, nullptr, T, false, rt[6]);
            { g4g::bseg b[2] = {{w.d, nullptr, E, yb, E, 1}, {nullptr, w.ld.A, R, rt[6], R, sL}}; g4g::bwd(b, 2, ab, FF, T, FF, false, S, st); }
            lora_bwd(w.lg, x, gb, nullptr, T, false, rt[4]); lora_bwd(w.lu, x, ub, nullptr, T, false, rt[5]);
            { g4g::bseg b[4] = {{w.g, nullptr, FF, gb, FF, 1}, {w.u, nullptr, FF, ub, FF, 1}, {nullptr, w.lg.A, R, rt[4], R, sL}, {nullptr, w.lu.A, R, rt[5], R, sL}};
              g4g::bwd(b, 4, dc, E, T, E, false, S, st); }
            lora_bwd(w.lo, ob, yb, nullptr, T, false, rt[3]);
            { g4g::bseg b[2] = {{w.o, nullptr, E, yb, E, 1}, {nullptr, w.lo.A, R, rt[3], R, sL}}; g4g::bwd(b, 2, dob, Q, T, Q, false, S, st); }
            lora_bwd(w.lq, x, qb, nullptr, T, false, rt[0]);
            if (kd.own) {
                lora_bwd(w.lk, x, kb, nullptr, T, false, rt[1]); lora_bwd(w.lv, x, vb, nullptr, T, false, rt[2]);
                g4g::bseg b[6] = {{w.q, nullptr, Q, qb, Q, 1}, {w.k, nullptr, KV, kb, KV, 1}, {w.v, nullptr, KV, vb, KV, 1},
                                  {nullptr, w.lq.A, R, rt[0], R, sL}, {nullptr, w.lk.A, R, rt[1], R, sL}, {nullptr, w.lv.A, R, rt[2], R, sL}};
                g4g::bwd(b, 6, dc, E, T, E, false, S, st);
            } else {
                g4g::bseg b[2] = {{w.q, nullptr, Q, qb, Q, 1}, {nullptr, w.lq.A, R, rt[0], R, sL}};
                g4g::bwd(b, 2, dc, E, T, E, false, S, st);
            }
        };
        const double fn = timeit(fwd_now, 3), fw = timeit(fwd_new, 3), bn = timeit(bwd_now, 3), bw = timeit(bwd_new, 3);
        const double gfl = 2.0 * T * ((double) E * (Q + (kd.own ? 2 * KV : 0)) + (double) Q * E + 3.0 * E * FF + 2.0 * E * P);
        printf("%-20s x%2d  fwd now %7.2f  new %7.2f ms (%.2fx) | bwd now %7.2f  new %7.2f ms (%.2fx) | base GEMM %.0f GFLOP -> fwd new %.1f TFLOPS\n",
               kd.name, kd.count, fn, fw, fn / fw, bn, bw, bn / bw, gfl * 1e-9, gfl / fw * 1e-9);
        tot_now += kd.count * (2 * fn + bn); tot_new += kd.count * (2 * fw + bw);
        tot_now_f += kd.count * fn; tot_new_f += kd.count * fw;
        for (void * p : {(void *) w.q, (void *) w.k, (void *) w.v, (void *) w.o, (void *) w.g, (void *) w.u, (void *) w.d, (void *) w.pg, (void *) w.pp}) cudaFree(p);
        for (lora * l : {&w.lq, &w.lk, &w.lv, &w.lo, &w.lg, &w.lu, &w.ld}) for (float * p : {l->A, l->B, l->dA, l->dB, l->t}) cudaFree(p);
    }
    printf("42 layers, linears only: forward now %.0f ms, new %.0f ms; training step (fwd + recompute + bwd) now %.0f ms, new %.0f ms (%.2fx)\n",
           tot_now_f, tot_new_f, tot_now, tot_new, tot_now / tot_new);
}

// ---- attention: the trainer's per-head SGEMMs (8 heads, GQA 4:1, full T x T scores; softmax kernels not timed) ----
void part_attn(int T) {
    printf("\n== attention GEMMs per layer (trainer's per-head SGEMM loop, full T x T), T = %d ==\n", T);
    const int H = 8, HKV = 2, grp = 4;
    for (int hd : {256, 512}) {
        const int ldq = H * hd, ldk = HKV * hd;
        float * qn = rand_f((int64_t) T * ldq, 1), * K = rand_f((int64_t) T * ldk, 1), * V = rand_f((int64_t) T * ldk, 1), * ob = rand_f((int64_t) T * ldq, 1);
        float * P = rand_f((int64_t) T * T, 0.01f), * cc = rand_f((int64_t) T * T, 0.01f), * KB = rand_f((int64_t) T * ldk, 1), * VB = rand_f((int64_t) T * ldk, 1);
        const float one = 1, zero = 0;
        const double f = timeit([&] {
            for (int h = 0; h < H; ++h) {
                const int hk = h / grp;
                CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hd, &one, K + hk * hd, ldk, qn + h * hd, ldq, &zero, P, T));
                CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, T, T, &one, V + hk * hd, ldk, P, T, &zero, ob + h * hd, ldq));
            } }, 3);
        const double b = timeit([&] {
            for (int h = 0; h < H; ++h) {
                const int hk = h / grp;
                CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, T, T, &one, ob + h * hd, ldq, P, T, &one, VB + hk * hd, ldk));
                CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hd, &one, V + hk * hd, ldk, ob + h * hd, ldq, &zero, cc, T));
                CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, T, T, &one, K + hk * hd, ldk, cc, T, &zero, qn + h * hd, ldq));
                CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, T, T, &one, qn + h * hd, ldq, cc, T, &one, KB + hk * hd, ldk));
            } }, 3);
        const double gf = 2.0 * T * (double) T * hd * H;
        printf("hd %d: fwd %.2f ms (%.1f TFLOPS), bwd %.2f ms (%.1f TFLOPS); a sliding layer's band (512 keys + causal) needs ~%.0f%% of these FLOPs\n",
               hd, f, 2 * gf / f * 1e-9, b, 4 * gf / b * 1e-9, 100.0 * (512.0 * T) / ((double) T * T));
        for (void * p : {(void *) qn, (void *) K, (void *) V, (void *) ob, (void *) P, (void *) cc, (void *) KB, (void *) VB}) cudaFree(p);
    }
}

} // namespace

int main(int argc, char ** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 1800;
    REPS = argc > 2 ? atoi(argv[2]) : 5;
    const std::string parts = argc > 3 ? argv[3] : "shapes,lora,fuse,layer,attn";
    if (argc > 4) S.chain = atoi(argv[4]);   // fold chain for the fuse / layer parts (default 256)
    CK(cudaSetDevice(0));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("%s, %d SMs, T %d, reps %d\n", p.name, p.multiProcessorCount, T, REPS);
    CB(cublasCreate(&cb));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CB(cublasSetStream(cb, st));
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); CK(cudaEventCreateWithFlags(&evj, cudaEventDisableTiming));
    w32 = (float *) dmal((size_t) RT * 10240 * 4);
    rtmp = (float *) dmal((size_t) T * 64 * 4);
    // the largest bwd: gate + up + 2 LoRA terms, K = 20512 -> 20544; wt [2560][20544]; dX of down: I = 10240, K = 2576
    g4g::alloc(S, T, 20544, (int64_t) 2560 * 20544, 10240);
    {   // clocks up before the first measurement (~1 s of SGEMM)
        float * a = rand_f(2048 * 2048, 1), * b = rand_f(2048 * 2048, 1), * c = rand_f(2048 * 2048, 1);
        const float one = 1, zero = 0;
        for (int i = 0; i < 400; ++i) CB(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, 2048, 2048, 2048, &one, a, 2048, b, 2048, &zero, c, 2048));
        CK(cudaStreamSynchronize(st));
        cudaFree(a); cudaFree(b); cudaFree(c);
    }
    if (parts.find("shapes") != std::string::npos) part_shapes(T);
    if (parts.find("lora") != std::string::npos) part_lora(T);
    if (parts.find("fuse") != std::string::npos) part_fuse(T);
    if (parts.find("layer") != std::string::npos) part_layer(T);
    if (parts.find("attn") != std::string::npos) part_attn(T);
    CK(cudaDeviceSynchronize());
    return 0;
}
