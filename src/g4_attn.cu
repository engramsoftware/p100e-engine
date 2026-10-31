// Gemma 4 training attention, chunked and banded (see g4_attn.cuh for the method and the layouts).
#include "g4_attn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace p100e {

#define GA_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define GA_CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS error ") + std::to_string((int) e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace {

// [T][HKV][G hd] <-> [HKV][Tp][G hd] (the 4 query heads of a KV head become 4 Tp uniform rows), in float4
__global__ void ga_perm_k(const float4 * __restrict__ src, float4 * __restrict__ dst, int T, int HKV, int B4, int Tp, bool in) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t) T * HKV * B4;
    if (i >= n) return;
    const int64_t tb = (int64_t) T * B4;
    const int hk = (int) (i / tb);
    const int64_t r = i % tb;
    const int t = (int) (r / B4), e = (int) (r % B4);
    const int64_t o = ((int64_t) t * HKV + hk) * B4 + e;   // [T][HKV] layout
    const int64_t g = ((int64_t) hk * Tp + t) * B4 + e;    // [HKV][Tp] layout
    if (in) dst[g] = src[o]; else dst[o] = src[g];
}

// Score rows -> probabilities in place. The buffer holds HKV x nb blocks of M = G C rows by N cols, contiguous; block
// b of KV head hk covers positions c0 + b C .. (+ C), row rr = (t - its first position) G + j, col = key - (k0 + b C).
// fwd: the row lse is computed and stored; bwd: read. Cells outside the row's causal window, and rows t >= T, = 0.
// One warp per row, 8 rows per block
__global__ void ga_prob_k(float * __restrict__ S, float * __restrict__ lse, int M, int N, int nb, int C, int c0, int k0,
                          int G, int H, int T, int win, float scale, bool fwd) {
    const int64_t R = (int64_t) blockIdx.x * 8 + threadIdx.x / 32;
    const int ln = threadIdx.x % 32, HKV = H / G;
    if (R >= (int64_t) HKV * nb * M) return;
    const int hk = (int) (R / ((int64_t) nb * M)), b = (int) ((R / M) % nb), rr = (int) (R % M);
    const int t = c0 + b * C + rr / G, h = hk * G + rr % G, kb = k0 + b * C;
    float * r = S + R * N;
    if (t >= T) { for (int j = ln; j < N; j += 32) r[j] = 0.0f; return; }
    const int lo = (win > 0 ? max(0, t - win + 1) : 0) - kb, hi = t - kb;
    float l;
    if (fwd) {
        float m = -INFINITY;
        for (int j = lo + ln; j <= hi; j += 32) m = fmaxf(m, r[j]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        m *= scale;
        float z = 0.0f;
        for (int j = lo + ln; j <= hi; j += 32) z += __expf(fmaf(scale, r[j], -m));
        for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        l = m + __logf(z);
        if (ln == 0) lse[(int64_t) t * H + h] = l;
    } else {
        l = lse[(int64_t) t * H + h];
    }
    for (int j = ln; j < N; j += 32) r[j] = j >= lo && j <= hi ? __expf(fmaf(scale, r[j], -l)) : 0.0f;
}

// dS = scale P (dP - D[row]), into dP; same row map as ga_prob_k. One warp per row, 8 rows per block
__global__ void ga_ds_k(const float * __restrict__ P, float * __restrict__ dP, const float * __restrict__ D, int M, int N,
                        int nb, int C, int c0, int G, int H, int T, float scale) {
    const int64_t R = (int64_t) blockIdx.x * 8 + threadIdx.x / 32;
    const int ln = threadIdx.x % 32, HKV = H / G;
    if (R >= (int64_t) HKV * nb * M) return;
    const int hk = (int) (R / ((int64_t) nb * M)), b = (int) ((R / M) % nb), rr = (int) (R % M);
    const int t = c0 + b * C + rr / G, h = hk * G + rr % G;
    const float d = t < T ? D[(int64_t) t * H + h] : 0.0f;
    const float * p = P + R * N;
    float * q = dP + R * N;
    for (int j = ln; j < N; j += 32) q[j] = scale * p[j] * (q[j] - d);
}

// k [T][HKV][hd] -> kp [HKV][F + Tp][hd] with F zero rows in front and zero rows after T (the band path's padded K / V);
// add: the reverse, kd[t] += kp[F + t] (the padded dK / dV back into the caller's accumulators). In float4
__global__ void ga_pad_k(const float4 * __restrict__ k, float4 * __restrict__ kp, int T, int HKV, int hd4, int F, int Kp) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * Kp * hd4) return;
    const int e = (int) (i % hd4);
    const int64_t r = i / hd4;
    const int hk = (int) (r / Kp), t = (int) (r % Kp) - F;
    kp[i] = t >= 0 && t < T ? k[((int64_t) t * HKV + hk) * hd4 + e] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
__global__ void ga_unpad_add_k(const float4 * __restrict__ kp, float4 * __restrict__ k, int T, int HKV, int hd4, int F, int Kp) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * HKV * hd4) return;
    const int e = (int) (i % hd4);
    const int64_t r = i / hd4;
    const int t = (int) (r / HKV), hk = (int) (r % HKV);
    const float4 a = kp[((int64_t) hk * Kp + F + t) * hd4 + e];
    float4 b = k[i];
    b.x += a.x; b.y += a.y; b.z += a.z; b.w += a.w;
    k[i] = b;
}

// D[row] = dout[row] . o[row], rows = T H of hd. One warp per row
__global__ void ga_rowdot_k(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ D, int64_t rows, int hd) {
    const int64_t R = (int64_t) blockIdx.x * 8 + threadIdx.x / 32;
    const int ln = threadIdx.x % 32;
    if (R >= rows) return;
    const float4 * x = (const float4 *) (a + R * hd), * y = (const float4 *) (b + R * hd);
    float s = 0.0f;
    for (int i = ln; i < hd / 4; i += 32) {
        const float4 u = x[i], w = y[i];
        s += u.x * w.x + u.y * w.y + u.z * w.z + u.w * w.w;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (ln == 0) D[R] = s;
}

// Pointer arrays of the band backward's dV / dK products: phase r holds the chunks r, r + ph, ... of both KV heads, dV
// (which 0) and dK (which 1), entry e = (i 2 HKV) + hk 2 + which; arr = [ph][A | B | C][maxe]
__global__ void ga_ptrs_k(const float * dOg, const float * Qg, const float * S, const float * dP, float * dVp, float * dKp,
                          const float ** arr, int nch, int ph, int HKV, int maxe, int64_t sq, int64_t sm, int64_t sk,
                          int64_t qhk, int64_t shk, int64_t khk) {
    for (int idx = threadIdx.x; idx < ph * maxe; idx += blockDim.x) {
        const int r = idx / maxe, e = idx % maxe, which = e % 2, hk = (e / 2) % HKV, i = e / (2 * HKV);
        const int c = r + i * ph;
        if (c >= nch) continue;
        const float ** a = arr + (int64_t) r * 3 * maxe;
        a[e] = (which ? Qg : dOg) + hk * qhk + c * sq;
        a[maxe + e] = (which ? dP : S) + hk * shk + c * sm;
        a[2 * maxe + e] = (which ? dKp : dVp) + hk * khk + c * sk;
    }
}

// Pointer arrays of the chunk backward's paired products, per chunk c: arr[c][pair][A | B | C][4], pair 0 = {S, dP} of
// both KV heads (entry 2 hk + which), pair 1 = {dV, dK}
__global__ void ga_ptrs_full_k(const float * k, const float * v, const float * Qg, const float * dOg, const float * S,
                               const float * dP, float * dv, float * dk, const float ** arr, int T, int C, int G, int hd,
                               int HKV, int64_t sq) {
    const int c = blockIdx.x, e = threadIdx.x;
    if (e >= 2 * HKV) return;
    const int hk = e / 2, which = e % 2, c0 = c * C, Ce = min(C, T - c0), M = G * Ce, N = c0 + Ce;
    const int64_t qo = (int64_t) c0 * G * hd + hk * sq, ss = (int64_t) hk * M * N;
    const int W = 2 * HKV;
    const float ** a = arr + (int64_t) c * 6 * W;
    a[e] = (which ? v : k) + hk * hd;                // S = Q K^T | dP = dO V^T
    a[W + e] = (which ? dOg : Qg) + qo;
    a[2 * W + e] = (which ? dP : S) + ss;
    a[3 * W + e] = (which ? Qg : dOg) + qo;          // dV += P^T dO | dK += dS^T Q
    a[4 * W + e] = (which ? dP : S) + ss;
    a[5 * W + e] = (which ? dk : dv) + hk * hd;
}

struct plan {
    int T, H, HKV, G, hd, win, C;
    float scale;
    bool band;            // sliding: every chunk padded to the same key span (one batched call over all chunks)
    int nch, Tp;          // chunks, T rounded up to a chunk
    int F, Kp, N, ph;     // band: front pad (win - 1), padded K rows, key span C + win - 1, chunks per dK / dV phase
    int maxe;             // band: dV / dK products per phase (2 HKV ceil(nch / ph))
    int64_t ldk;          // HKV hd
    int64_t nq;           // a grouped q / o buffer: HKV Tp G hd
    int64_t nkp;          // band: a padded K buffer: HKV Kp hd
    int64_t sbuf;         // a score buffer
};

plan mk(const g4_attn_shape & sh) {
    if (sh.T <= 0 || sh.H <= 0 || sh.HKV <= 0 || sh.H % sh.HKV || sh.hd % 4)
        throw std::runtime_error("g4_attn: bad shape");
    plan p;
    p.T = sh.T; p.H = sh.H; p.HKV = sh.HKV; p.G = sh.H / sh.HKV; p.hd = sh.hd; p.win = sh.win; p.scale = sh.scale;
    // auto chunk: the fastest measured on the P100 (tests/g4_attn_test.cu: sliding 48-64, full 192-256)
    p.C = sh.chunk > 0 ? sh.chunk : (sh.win > 0 ? 64 : 192);
    p.C = std::min(p.C, p.T);
    if (p.win >= p.T) p.win = 0;              // a window as wide as T is plain causal
    p.band = p.win > 0;
    p.nch = (p.T + p.C - 1) / p.C;
    p.Tp = p.nch * p.C;
    p.ldk = (int64_t) p.HKV * p.hd;
    p.nq = (int64_t) p.HKV * p.Tp * p.G * p.hd;
    if (p.band) {
        p.F = p.win - 1;
        p.Kp = p.F + p.Tp;
        p.N = p.C + p.win - 1;
        p.ph = (p.N + p.C - 1) / p.C;   // chunks c and c + ph touch disjoint key rows
        p.maxe = 2 * p.HKV * ((p.nch + p.ph - 1) / p.ph);
        p.nkp = (int64_t) p.HKV * p.Kp * p.hd;
        p.sbuf = (int64_t) p.HKV * p.nch * p.G * p.C * p.N;
    } else {
        p.F = p.Kp = p.N = p.ph = p.maxe = 0;
        p.nkp = 0;
        p.sbuf = (int64_t) p.HKV * p.G * p.C * p.T;
    }
    return p;
}

unsigned nb(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

// q [T][HKV][G hd] -> [HKV][Tp][G hd] (rows past T zeroed), or back (rows < T)
void perm(cudaStream_t s, const plan & p, const float * src, float * dst, bool in) {
    const int B4 = p.G * p.hd / 4;
    if (in && p.Tp > p.T)
        for (int hk = 0; hk < p.HKV; ++hk)
            GA_CK(cudaMemsetAsync(dst + ((int64_t) hk * p.Tp + p.T) * B4 * 4, 0, (size_t) (p.Tp - p.T) * B4 * 16, s));
    ga_perm_k<<<nb((int64_t) p.T * p.HKV * B4, 256), 256, 0, s>>>((const float4 *) src, (float4 *) dst, p.T, p.HKV, B4, p.Tp, in);
}
void pad(cudaStream_t s, const plan & p, const float * k, float * kp) {
    ga_pad_k<<<nb(p.nkp / 4, 256), 256, 0, s>>>((const float4 *) k, (float4 *) kp, p.T, p.HKV, p.hd / 4, p.F, p.Kp);
}

cublasStatus_t gemm(cublasHandle_t cb, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float * A, int lda,
                    long long sa, const float * B, int ldb, long long sb, float beta, float * C, int ldc, long long sc, int batch) {
    const float one = 1.0f;
    return cublasSgemmStridedBatched(cb, ta, tb, m, n, k, &one, A, lda, sa, B, ldb, sb, &beta, C, ldc, sc, batch);
}

// ---- band path (sliding layers): K / V padded per KV head to [Kp][hd]; chunk b's keys = padded rows b C .. b C + N,
// the same span for every chunk, so each product is one strided-batched call over all chunks
void band_fwd(cublasHandle_t cb, cudaStream_t s, const plan & p, const float * q, const float * k, const float * v,
              float * o, float * lse, float * ws) {
    float * Qg = ws, * Og = Qg + p.nq, * Kp = Og + p.nq, * Vp = Kp + p.nkp, * S = Vp + p.nkp;
    const int hd = p.hd, G = p.G, C = p.C, N = p.N, M = G * C;
    perm(s, p, q, Qg, true);
    pad(s, p, k, Kp);
    pad(s, p, v, Vp);
    const long long sm = (long long) M * N, sq = (long long) M * hd, sk = (long long) C * hd;
    for (int hk = 0; hk < p.HKV; ++hk)     // S = Q K^T
        GA_CB(gemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, hd, Kp + (int64_t) hk * p.Kp * hd, hd, sk, Qg + (int64_t) hk * p.Tp * G * hd,
                   hd, sq, 0.0f, S + (int64_t) hk * p.nch * sm, N, sm, p.nch));
    ga_prob_k<<<nb((int64_t) p.HKV * p.nch * M, 8), 256, 0, s>>>(S, lse, M, N, p.nch, C, 0, -p.F, G, p.H, p.T, p.win, p.scale, true);
    for (int hk = 0; hk < p.HKV; ++hk)     // O = P V
        GA_CB(gemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, M, N, Vp + (int64_t) hk * p.Kp * hd, hd, sk, S + (int64_t) hk * p.nch * sm, N, sm,
                   0.0f, Og + (int64_t) hk * p.Tp * G * hd, hd, sq, p.nch));
    perm(s, p, Og, o, false);
}

void band_bwd(cublasHandle_t cb, cudaStream_t s, const plan & p, const float * q, const float * k, const float * v,
              const float * o, const float * dout, const float * lse, float * dq, float * dk, float * dv, float * ws) {
    float * Qg = ws, * dOg = Qg + p.nq, * dQg = dOg + p.nq, * Kp = dQg + p.nq, * Vp = Kp + p.nkp, * dKp = Vp + p.nkp,
          * dVp = dKp + p.nkp, * S = dVp + p.nkp, * dP = S + p.sbuf, * D = dP + p.sbuf;
    const int hd = p.hd, G = p.G, C = p.C, N = p.N, M = G * C;
    perm(s, p, q, Qg, true);
    perm(s, p, dout, dOg, true);
    pad(s, p, k, Kp);
    pad(s, p, v, Vp);
    GA_CK(cudaMemsetAsync(dKp, 0, (size_t) p.nkp * 8, s));   // dKp and dVp (adjacent)
    ga_rowdot_k<<<nb((int64_t) p.T * p.H, 8), 256, 0, s>>>(dout, o, D, (int64_t) p.T * p.H, p.hd);
    const long long sm = (long long) M * N, sq = (long long) M * hd, sk = (long long) C * hd;
    auto qo = [&](int hk) { return (int64_t) hk * p.Tp * G * hd; };
    auto ko = [&](int hk) { return (int64_t) hk * p.Kp * hd; };
    auto so = [&](int hk) { return (int64_t) hk * p.nch * sm; };
    for (int hk = 0; hk < p.HKV; ++hk)     // S (recomputed)
        GA_CB(gemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, hd, Kp + ko(hk), hd, sk, Qg + qo(hk), hd, sq, 0.0f, S + so(hk), N, sm, p.nch));
    ga_prob_k<<<nb((int64_t) p.HKV * p.nch * M, 8), 256, 0, s>>>(S, const_cast<float *>(lse), M, N, p.nch, C, 0, -p.F, G, p.H,
                                                                 p.T, p.win, p.scale, false);
    for (int hk = 0; hk < p.HKV; ++hk)     // dP = dO V^T
        GA_CB(gemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, hd, Vp + ko(hk), hd, sk, dOg + qo(hk), hd, sq, 0.0f, dP + so(hk), N, sm, p.nch));
    ga_ds_k<<<nb((int64_t) p.HKV * p.nch * M, 8), 256, 0, s>>>(S, dP, D, M, N, p.nch, C, 0, G, p.H, p.T, p.scale);
    for (int hk = 0; hk < p.HKV; ++hk)     // dQ = dS K
        GA_CB(gemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, M, N, Kp + ko(hk), hd, sk, dP + so(hk), N, sm, 0.0f, dQg + qo(hk), hd, sq, p.nch));
    // dV += P^T dO, dK += dS^T Q: chunks r, r + ph, ... write disjoint padded rows, so phase r is one batched call over
    // those chunks, both KV heads and both products (pointer arrays built on the GPU, after D in the workspace)
    const float ** arr = (const float **) (((uintptr_t) (D + (int64_t) p.T * p.H) + 15) & ~(uintptr_t) 15);
    ga_ptrs_k<<<1, 256, 0, s>>>(dOg, Qg, S, dP, dVp, dKp, arr, p.nch, p.ph, p.HKV, p.maxe, sq, sm, sk, qo(1), so(1), ko(1));
    const float one = 1.0f;
    for (int r = 0; r < p.ph && r < p.nch; ++r) {
        const int cnt = 2 * p.HKV * ((p.nch - r + p.ph - 1) / p.ph);
        const float ** a = arr + (int64_t) r * 3 * p.maxe;
        GA_CB(cublasSgemmBatched(cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, N, M, &one, a, hd, a + p.maxe, N, &one,
                                 (float **) (a + 2 * p.maxe), hd, cnt));
    }
    perm(s, p, dQg, dq, false);
    const unsigned nu = nb((int64_t) p.T * p.ldk / 4, 256);
    ga_unpad_add_k<<<nu, 256, 0, s>>>((const float4 *) dKp, (float4 *) dk, p.T, p.HKV, hd / 4, p.F, p.Kp);
    ga_unpad_add_k<<<nu, 256, 0, s>>>((const float4 *) dVp, (float4 *) dv, p.T, p.HKV, hd / 4, p.F, p.Kp);
}

// ---- chunk path (full layers): chunk c meets keys 0 .. c0 + C, in its own calls (both KV heads batched); dK / dV of
// the overlapping chunks accumulate by stream order
void chunk_fwd(cublasHandle_t cb, cudaStream_t s, const plan & p, const float * q, const float * k, const float * v,
               float * o, float * lse, float * ws) {
    float * Qg = ws, * Og = Qg + p.nq, * S = Og + p.nq;
    perm(s, p, q, Qg, true);
    const int hd = p.hd, G = p.G, ldk = (int) p.ldk;
    const long long sq = (long long) p.Tp * G * hd;      // batch stride of the grouped q / o (per KV head)
    for (int c0 = 0; c0 < p.T; c0 += p.C) {
        const int Ce = std::min(p.C, p.T - c0), M = G * Ce, N = c0 + Ce;
        const int64_t qo = (int64_t) c0 * G * hd;
        const long long ss = (long long) M * N;
        GA_CB(gemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, hd, k, ldk, hd, Qg + qo, hd, sq, 0.0f, S, N, ss, p.HKV));
        ga_prob_k<<<nb((int64_t) p.HKV * M, 8), 256, 0, s>>>(S, lse, M, N, 1, p.C, c0, 0, G, p.H, p.T, 0, p.scale, true);
        GA_CB(gemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, M, N, v, ldk, hd, S, N, ss, 0.0f, Og + qo, hd, sq, p.HKV));
    }
    perm(s, p, Og, o, false);
}

void chunk_bwd(cublasHandle_t cb, cudaStream_t s, const plan & p, const float * q, const float * k, const float * v,
               const float * o, const float * dout, const float * lse, float * dq, float * dk, float * dv, float * ws) {
    float * Qg = ws, * dOg = Qg + p.nq, * dQg = dOg + p.nq, * S = dQg + p.nq, * dP = S + p.sbuf, * D = dP + p.sbuf;
    perm(s, p, q, Qg, true);
    perm(s, p, dout, dOg, true);
    ga_rowdot_k<<<nb((int64_t) p.T * p.H, 8), 256, 0, s>>>(dout, o, D, (int64_t) p.T * p.H, p.hd);
    const int hd = p.hd, G = p.G, ldk = (int) p.ldk, W = 2 * p.HKV;
    const long long sq = (long long) p.Tp * G * hd;
    const float ** arr = (const float **) (((uintptr_t) (D + (int64_t) p.T * p.H) + 15) & ~(uintptr_t) 15);
    ga_ptrs_full_k<<<p.nch, 32, 0, s>>>(k, v, Qg, dOg, S, dP, dv, dk, arr, p.T, p.C, G, hd, p.HKV, sq);
    const float one = 1.0f, zero = 0.0f;
    for (int c = 0, c0 = 0; c0 < p.T; ++c, c0 += p.C) {
        const int Ce = std::min(p.C, p.T - c0), M = G * Ce, N = c0 + Ce;
        const int64_t qo = (int64_t) c0 * G * hd;
        const long long ss = (long long) M * N;
        const float ** a = arr + (int64_t) c * 6 * W;
        // S (recomputed) and dP = dO V^T, both KV heads, one call
        GA_CB(cublasSgemmBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, hd, &one, a, ldk, a + W, hd, &zero, (float **) (a + 2 * W), N, W));
        ga_prob_k<<<nb((int64_t) p.HKV * M, 8), 256, 0, s>>>(S, const_cast<float *>(lse), M, N, 1, p.C, c0, 0, G, p.H, p.T, 0,
                                                             p.scale, false);
        ga_ds_k<<<nb((int64_t) p.HKV * M, 8), 256, 0, s>>>(S, dP, D, M, N, 1, p.C, c0, G, p.H, p.T, p.scale);
        // dV += P^T dO and dK += dS^T Q, one call
        GA_CB(cublasSgemmBatched(cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, N, M, &one, a + 3 * W, hd, a + 4 * W, N, &one,
                                 (float **) (a + 5 * W), ldk, W));
        GA_CB(gemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, M, N, k, ldk, hd, dP, N, ss, 0.0f, dQg + qo, hd, sq, p.HKV));   // dQ = dS K
    }
    perm(s, p, dQg, dq, false);
}

} // namespace

size_t g4_attn_ws_floats(const g4_attn_shape & sh) {
    const plan p = mk(sh);
    return (size_t) (3 * p.nq + 4 * p.nkp + 2 * p.sbuf + (int64_t) p.T * p.H + 2 * 3 * p.ph * p.maxe + 2 * 6 * 2 * p.HKV * p.nch + 64);
}

void g4_attn_fwd(cublasHandle_t cb, cudaStream_t s, const g4_attn_shape & sh, const float * q, const float * k,
                 const float * v, float * o, float * lse, float * ws) {
    const plan p = mk(sh);
    GA_CB(cublasSetStream(cb, s));
    if (p.band) band_fwd(cb, s, p, q, k, v, o, lse, ws); else chunk_fwd(cb, s, p, q, k, v, o, lse, ws);
    GA_CK(cudaGetLastError());
}

void g4_attn_bwd(cublasHandle_t cb, cudaStream_t s, const g4_attn_shape & sh, const float * q, const float * k,
                 const float * v, const float * o, const float * dout, const float * lse, float * dq, float * dk,
                 float * dv, float * ws) {
    const plan p = mk(sh);
    GA_CB(cublasSetStream(cb, s));
    if (p.band) band_bwd(cb, s, p, q, k, v, o, dout, lse, dq, dk, dv, ws);
    else chunk_bwd(cb, s, p, q, k, v, o, dout, lse, dq, dk, dv, ws);
    GA_CK(cudaGetLastError());
}

} // namespace p100e
