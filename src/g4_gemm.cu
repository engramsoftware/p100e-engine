// Gemma 4 trainer GEMMs on fast::fold_gemm, see g4_gemm.cuh.
#include "g4_gemm.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace p100e {
namespace g4g {

namespace {

constexpr int XEXP = 3;   // as fast::gemm: max |row| * 2^-e in [8, 16)
constexpr int MAXB = 6;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("g4g: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float to_f(half v) { return __half2float(v); }
__device__ __forceinline__ float to_f(float v) { return v; }

// wt [i * ldw + koff + k] = scale * W [k * I + i] in f16; 32 x 32 tiles through shared memory
template <typename TW>
__global__ void transpose_k(const TW * __restrict__ W, int k, int I, half * __restrict__ wt, int64_t ldw, int koff,
                            float scale) {
    __shared__ float tl[32][33];
    const int i0 = blockIdx.x * 32, k0 = blockIdx.y * 32;
    for (int j = threadIdx.y; j < 32; j += 8) {
        const int kk = k0 + j, ii = i0 + threadIdx.x;
        tl[j][threadIdx.x] = kk < k && ii < I ? to_f(W[(int64_t) kk * I + ii]) * scale : 0.0f;
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += 8) {
        const int ii = i0 + j, kk = k0 + threadIdx.x;
        if (ii < I && kk < k) wt[(int64_t) ii * ldw + koff + kk] = __float2half_rn(tl[threadIdx.x][j]);
    }
}

// the f16 weights: 64 x 64 tiles moved as half2 (I % 2 == 0, koff % 2 == 0, ldw % 2 == 0), scale exact for powers of two
__global__ void transpose_h2_k(const half * __restrict__ W, int k, int I, half * __restrict__ wt, int64_t ldw, int koff,
                               float scale) {
    __shared__ half tl[64][66];
    const int i0 = blockIdx.x * 64, k0 = blockIdx.y * 64, tx = threadIdx.x, ty = threadIdx.y;
    const half hs = __float2half(scale);
    for (int j = ty; j < 64; j += 8) {
        const int kk = k0 + j, ii = i0 + 2 * tx;
        half2 v = __floats2half2_rn(0.0f, 0.0f);
        if (kk < k && ii < I) v = *(const half2 *) (W + (int64_t) kk * I + ii);
        tl[j][2 * tx] = __hmul(__low2half(v), hs);
        tl[j][2 * tx + 1] = __hmul(__high2half(v), hs);
    }
    __syncthreads();
    for (int j = ty; j < 64; j += 8) {
        const int ii = i0 + j, kk = k0 + 2 * tx;
        if (ii < I && kk < k) *(half2 *) (wt + (int64_t) ii * ldw + koff + kk) = __halves2half2(tl[2 * tx][j], tl[2 * tx + 1][j]);
    }
}

struct pre_tab {
    const float * a[MAXB];
    int64_t lda[MAXB];
    int k[MAXB], koff[MAXB];
    float scale[MAXB];
    int n;
};

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// one block per row t: the joint power-of-two prescale of the concatenated scale_j * a_j [t] into x16 [t][Kp]
__global__ void __launch_bounds__(256) prescale_cat_k(const pre_tab tb, half * __restrict__ x16, int64_t ldx,
                                                      float * __restrict__ cs) {
    const int t = blockIdx.x;
    float m = 0.0f;
    for (int j = 0; j < tb.n; ++j) {
        const float4 * p = (const float4 *) (tb.a[j] + (int64_t) t * tb.lda[j]);
        const float sc = fabsf(tb.scale[j]);
        for (int i = threadIdx.x; i < tb.k[j] / 4; i += 256) {
            const float4 v = p[i];
            m = fmaxf(m, sc * fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    __shared__ float sm[8];
    m = wmax(m);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    m = wmax(threadIdx.x < 32 && threadIdx.x < 8 ? sm[threadIdx.x & 7] : 0.0f);
    __shared__ float mb;
    if (threadIdx.x == 0) mb = m;
    __syncthreads();
    m = mb;
    const int e = m > 0.0f && isfinite(m) ? ilogbf(m) - XEXP : 0;
    const float s = ldexpf(1.0f, -e);
    for (int j = 0; j < tb.n; ++j) {
        const float4 * p = (const float4 *) (tb.a[j] + (int64_t) t * tb.lda[j]);
        const float sc = tb.scale[j] * s;
        half2 * y = (half2 *) (x16 + (int64_t) t * ldx + tb.koff[j]);
        for (int i = threadIdx.x; i < tb.k[j] / 4; i += 256) {
            const float4 v = p[i];
            y[2 * i + 0] = __floats2half2_rn(v.x * sc, v.y * sc);
            y[2 * i + 1] = __floats2half2_rn(v.z * sc, v.w * sc);
        }
    }
    if (threadIdx.x == 0) cs[t] = ldexpf(1.0f, e);
}

// ---- the fold GEMM with a selectable chain length (fast::fold_seg_kernel<8, false>'s tiles, loads and swizzle; the
// f16 chains are FK half2 steps = 2 FK values of K long instead of fast's fixed 256). Shorter chains = less f16
// accumulation error, more f32 folds. FK in {4, 8, 16} folds inside a 32-value smem tile, FK = 32 / 128 across tiles.
constexpr int BM = 128, BK2 = 16, JN = 8, BNJ = 16 * JN;
struct gtab {
    const half * w[4];
    float * y[4];
    long long ldy[4];
    int rows[4], tile0[4], nseg;
};
// both lanes widened before the add (fast::fold_h adds them in f16 first: one more f16 rounding per chain)
__device__ __forceinline__ float fold_h(const half2 p) { const float2 f = __half22float2(p); return f.x + f.y; }

template <int FK>
__global__ void __launch_bounds__(256, 1) gfold_k(const gtab tab, const half * __restrict__ X, const int64_t ldx,
                                                  const float * __restrict__ cs, const int N, const int K) {
    constexpr int NLB = (BNJ * 4 + 255) / 256;
    __shared__ __align__(16) uint32_t As[2][BK2][BM];
    __shared__ __align__(16) uint32_t Bs[2][BK2][BNJ];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int bt = blockIdx.x, bn = blockIdx.y;
    const half * W = tab.w[0];
    float * Y = tab.y[0];
    int64_t ldy = tab.ldy[0];
    int M = tab.rows[0], tb = 0;
#pragma unroll
    for (int i = 1; i < 4; i++)
        if (i < tab.nseg && bt >= tab.tile0[i]) { W = tab.w[i]; Y = tab.y[i]; ldy = tab.ldy[i]; M = tab.rows[i]; tb = tab.tile0[i]; }
    const int m0 = (bt - tb) * BM, n0 = bn * BNJ;
    float acc[8][JN];
    half2 h[8][JN];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < JN; j++) { acc[i][j] = 0.0f; h[i][j] = make_half2(0.0f, 0.0f); }
    const uint4 * pa[2];
    bool va[2];
    int soa[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int l = t + 256 * i, r = l >> 2, c = l & 3;
        va[i] = m0 + r < M;
        pa[i] = (const uint4 *) (W + (int64_t) (va[i] ? m0 + r : 0) * K + c * 8);
        soa[i] = (c * 4) * BM + (r ^ (c << 3));
    }
    const uint4 * pb[NLB];
    bool vb[NLB];
    int sob[NLB];
#pragma unroll
    for (int i = 0; i < NLB; i++) {
        const int l = t + 256 * i, r = l >> 2, c = l & 3;
        vb[i] = l < BNJ * 4 && n0 + r < N;
        pb[i] = (const uint4 *) (X + (int64_t) (vb[i] ? n0 + r : 0) * ldx + c * 8);
        sob[i] = l < BNJ * 4 ? (c * 4) * BNJ + (r ^ ((c << 3) & (BNJ - 1))) : 0;
    }
    uint4 ra[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    uint4 rb[NLB];
#pragma unroll
    for (int i = 0; i < NLB; i++) rb[i] = make_uint4(0, 0, 0, 0);
    auto gload = [&](const int it) {
#pragma unroll
        for (int i = 0; i < 2; i++) if (va[i]) ra[i] = pa[i][it * 4];
#pragma unroll
        for (int i = 0; i < NLB; i++) if (vb[i]) rb[i] = pb[i][it * 4];
    };
    auto sstore = [&](const int buf) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uint32_t * a = &As[buf][0][0] + soa[i];
            a[0] = ra[i].x; a[BM] = ra[i].y; a[2 * BM] = ra[i].z; a[3 * BM] = ra[i].w;
        }
#pragma unroll
        for (int i = 0; i < NLB; i++) {
            if (t + 256 * i >= BNJ * 4) break;
            uint32_t * b = &Bs[buf][0][0] + sob[i];
            b[0] = rb[i].x; b[BNJ] = rb[i].y; b[2 * BNJ] = rb[i].z; b[3 * BNJ] = rb[i].w;
        }
    };
    auto fold = [&]() {
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < JN; j++) acc[i][j] += fold_h(h[i][j]);
    };
    auto tile = [&](const int buf, const bool restart) {
#pragma unroll
        for (int k2 = 0; k2 < BK2; k2++) {
            const int sw = (k2 >> 2) << 3, swb = sw & (BNJ - 1);
            const uint4 a0 = *(const uint4 *) &As[buf][k2][(ty * 4) ^ sw];
            const uint4 a1 = *(const uint4 *) &As[buf][k2][(64 + ty * 4) ^ sw];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint4 b0 = *(const uint4 *) &Bs[buf][k2][(tx * 4) ^ swb];
            const uint4 b1 = *(const uint4 *) &Bs[buf][k2][(64 + tx * 4) ^ swb];
            const uint32_t b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            const bool rs = FK < BK2 ? k2 % FK == 0 : (k2 == 0 && restart);
#pragma unroll
            for (int j = 0; j < JN; j++)
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const half2 ai = *(const half2 *) &a[i], bj = *(const half2 *) &b[j];
                    h[i][j] = rs ? __hmul2(bj, ai) : __hfma2(bj, ai, h[i][j]);
                }
            if constexpr (FK < BK2) { if (k2 % FK == FK - 1) fold(); }
        }
    };
    constexpr int TPF = FK > BK2 ? FK / BK2 : 1;
    const int nt = K / (2 * BK2);
    gload(0);
    sstore(0);
    __syncthreads();
    for (int it = 0; it < nt; it += 2) {
        gload(it + 1);
        tile(0, it % TPF == 0);
        if constexpr (FK == BK2) fold();
        sstore(1);
        __syncthreads();
        if (it + 2 < nt) gload(it + 2);
        tile(1, (it + 1) % TPF == 0);
        if constexpr (FK >= BK2) { if ((it + 2) % TPF == 0 || it + 2 >= nt || FK == BK2) fold(); }
        if (it + 2 < nt) sstore(0);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < JN; j++) {
        const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
        if (n >= N) continue;
        const float s = cs[n];
#pragma unroll
        for (int ih = 0; ih < 2; ih++) {
            const int m = m0 + ih * 64 + ty * 4;
            if (m >= M) continue;
            *(float4 *) (Y + n * ldy + m) = make_float4(acc[ih * 4 + 0][j] * s, acc[ih * 4 + 1][j] * s, acc[ih * 4 + 2][j] * s,
                                                        acc[ih * 4 + 3][j] * s);
        }
    }
}

void gfold(const fast::fold_seg * segs, int nseg, const half * x16, int64_t ldx, const float * cs, int T, int K, int chain,
           cudaStream_t st) {
    if (K % 64 || ldx % 8) throw std::runtime_error("g4g: fold needs K % 64 == 0, ldx % 8 == 0");
    gtab tb{};
    int tiles = 0;
    for (int i = 0; i < 4; i++) {
        const fast::fold_seg & g = segs[i < nseg ? i : nseg - 1];
        if (i < nseg && (g.rows % 4 || g.ldy % 4)) throw std::runtime_error("g4g: fold needs rows % 4 == 0, ldy % 4 == 0");
        tb.w[i] = g.w; tb.y[i] = g.y; tb.ldy[i] = g.ldy; tb.rows[i] = g.rows; tb.tile0[i] = tiles;
        if (i < nseg) tiles += (g.rows + BM - 1) / BM;
    }
    tb.nseg = nseg;
    const dim3 gr(tiles, (T + BNJ - 1) / BNJ);
    switch (chain) {
        case 8:   gfold_k<4><<<gr, 256, 0, st>>>(tb, x16, ldx, cs, T, K); break;
        case 16:  gfold_k<8><<<gr, 256, 0, st>>>(tb, x16, ldx, cs, T, K); break;
        case 32:  gfold_k<16><<<gr, 256, 0, st>>>(tb, x16, ldx, cs, T, K); break;
        case 64:  gfold_k<32><<<gr, 256, 0, st>>>(tb, x16, ldx, cs, T, K); break;
        default:  gfold_k<128><<<gr, 256, 0, st>>>(tb, x16, ldx, cs, T, K); break;
    }
    ck(cudaGetLastError(), "gfold");
}

// chain 256 = fast::fold_gemm itself (with its bank-fixed SASS); shorter chains = gfold_k
void run_fold(const fast::fold_seg * fs, int nseg, const half * x16, int64_t ldx, const float * cs, int T, int K,
              const scratch & s, cudaStream_t st) {
    if (s.chain >= 256) {
        fast::fold_opts o;
        o.sass = s.sass;
        fast::fold_gemm(fs, nseg, x16, ldx, cs, T, K, st, o);
    } else {
        gfold(fs, nseg, x16, ldx, cs, T, K, s.chain, st);
    }
}

__global__ void add_k(float * __restrict__ xb, int64_t ldxb, const float * __restrict__ y, int I, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / I, c = i - t * I;
    xb[t * ldxb + c] += y[i];
}

int64_t ksum(const bseg * segs, int nseg) {
    int64_t k = 0;
    for (int j = 0; j < nseg; ++j) k += segs[j].k;
    return k;
}

} // namespace

size_t bytes(int t_max, int64_t kmax, int64_t wtmax, int64_t imax) {
    return (size_t) t_max * kmax * 2 + (size_t) t_max * 4 + (size_t) wtmax * 2 + (size_t) t_max * imax * 4 + 4 * 256;
}

void alloc(scratch & s, int t_max, int64_t kmax, int64_t wtmax, int64_t imax) {
    kmax = (kmax + 63) / 64 * 64;
    s.t_max = t_max;
    s.x16_n = (size_t) t_max * kmax; s.wt_n = (size_t) wtmax; s.y32_n = (size_t) t_max * imax;
    ck(cudaMalloc(&s.x16, s.x16_n * 2), "alloc x16");
    ck(cudaMalloc(&s.cs, (size_t) t_max * 4), "alloc cs");
    if (s.wt_n) ck(cudaMalloc(&s.wt, s.wt_n * 2), "alloc wt");
    if (s.y32_n) ck(cudaMalloc(&s.y32, s.y32_n * 4), "alloc y32");
}

void release(scratch & s) {
    cudaFree(s.x16); cudaFree(s.cs); cudaFree(s.wt); cudaFree(s.y32);
    s = scratch();
}

void fwd(const fseg * segs, int nseg, const float * x, int64_t ldx, int T, int K, scratch & s, cudaStream_t st) {
    if (T > s.t_max || (size_t) T * K > s.x16_n) throw std::runtime_error("g4g::fwd: scratch too small");
    if (nseg < 1 || nseg > 4) throw std::runtime_error("g4g::fwd: 1..4 segments");
    fast::prescale_rows(x, ldx, T, K, s.x16, K, s.cs, st);
    fast::fold_seg fs[4];
    for (int i = 0; i < nseg; ++i) { fs[i].w = segs[i].w; fs[i].rows = segs[i].rows; fs[i].y = segs[i].y; fs[i].ldy = segs[i].ldy; }
    run_fold(fs, nseg, s.x16, K, s.cs, T, K, s, st);
}

int64_t kpad(const bseg * segs, int nseg) { return (ksum(segs, nseg) + 63) / 64 * 64; }

void build_wt(const bseg * segs, int nseg, int I, half * wt, cudaStream_t st) {
    const int64_t Kp = kpad(segs, nseg), K = ksum(segs, nseg);
    int koff = 0;
    for (int j = 0; j < nseg; ++j) {
        const bseg & g = segs[j];
        if (g.w16 && I % 2 == 0 && koff % 2 == 0 && g.k % 2 == 0)
            transpose_h2_k<<<dim3((I + 63) / 64, (g.k + 63) / 64), dim3(32, 8), 0, st>>>(g.w16, g.k, I, wt, Kp, koff, g.scale);
        else if (g.w16)
            transpose_k<half><<<dim3((I + 31) / 32, (g.k + 31) / 32), dim3(32, 8), 0, st>>>(g.w16, g.k, I, wt, Kp, koff, g.scale);
        else
            transpose_k<float><<<dim3((I + 31) / 32, (g.k + 31) / 32), dim3(32, 8), 0, st>>>(g.w32, g.k, I, wt, Kp, koff, 1.0f);
        koff += g.k;
    }
    if (Kp > K) ck(cudaMemset2DAsync(wt + K, Kp * 2, 0, (Kp - K) * 2, I, st), "pad wt");
    ck(cudaGetLastError(), "build_wt");
}

// f16 weights carry their factor in wt (exact for powers of two; LoRA's s = alpha / r is one for the defaults), f32
// ones (LoRA A) carry it in the activations; build_wt and the prescale below agree on this split
void bwd_wt(const bseg * segs, int nseg, const half * wt, float * xb, int64_t ldxb, int T, int I, bool add, scratch & s,
            cudaStream_t st) {
    if (nseg < 1 || nseg > MAXB) throw std::runtime_error("g4g::bwd: 1..6 segments");
    const int64_t Kp = kpad(segs, nseg), K = ksum(segs, nseg);
    if (T > s.t_max || (size_t) T * Kp > s.x16_n || (add && (size_t) T * I > s.y32_n))
        throw std::runtime_error("g4g::bwd: scratch too small");
    pre_tab tb{};
    int koff = 0;
    for (int j = 0; j < nseg; ++j) {
        const bseg & g = segs[j];
        if (g.k % 4 || g.lda % 4 || (!g.w16 == !g.w32)) throw std::runtime_error("g4g::bwd: segment shape / weight");
        tb.a[j] = g.a; tb.lda[j] = g.lda; tb.k[j] = g.k; tb.koff[j] = koff; tb.scale[j] = g.w16 ? 1.0f : g.scale;
        koff += g.k;
    }
    tb.n = nseg;
    if (Kp > K) ck(cudaMemset2DAsync(s.x16 + K, Kp * 2, 0, (Kp - K) * 2, T, st), "pad x16");
    prescale_cat_k<<<T, 256, 0, st>>>(tb, s.x16, Kp, s.cs);
    fast::fold_seg fs;
    fs.w = wt; fs.rows = I;
    fs.y = add ? s.y32 : xb; fs.ldy = add ? I : ldxb;
    run_fold(&fs, 1, s.x16, Kp, s.cs, T, (int) Kp, s, st);
    if (add) {
        const int64_t n = (int64_t) T * I;
        add_k<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(xb, ldxb, s.y32, I, n);
    }
    ck(cudaGetLastError(), "bwd");
}

void bwd(const bseg * segs, int nseg, float * xb, int64_t ldxb, int T, int I, bool add, scratch & s, cudaStream_t st) {
    if ((size_t) I * kpad(segs, nseg) > s.wt_n) throw std::runtime_error("g4g::bwd: wt scratch too small");
    build_wt(segs, nseg, I, s.wt, st);
    bwd_wt(segs, nseg, s.wt, xb, ldxb, T, I, add, s, st);
}

} // namespace g4g
} // namespace p100e
