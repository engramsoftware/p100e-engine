// Flash-Next QSA kernels: see fn_qsa.cuh. Memory-bound glue (pool / combine / select stream NB floats per row) and the
// gathered attention (W cells x 256 floats of K and V per 4 q heads, read once).
#include "fn_qsa.cuh"

#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace p100e::qsa {

#define QCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("qsa: ") + cudaGetErrorString(e_)); } while (0)

__global__ void round_f16_k(float * x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __half2float(__float2half_rn(x[i]));
}
void round_f16(float * x, int64_t n, cudaStream_t s) { round_f16_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n); }

__global__ void pool_k(const float * ring, const float * chunk, int n_past, int b0, int ratio, int ring_n, int D, float * out) {
    const int b = b0 + blockIdx.x;
    const int i = threadIdx.x;
    if (i >= D) return;
    float acc = 0.0f;
    for (int r = 0; r < ratio; ++r) {
        const int p = b * ratio + r;
        const float * k = p < n_past ? ring + (size_t) (p % ring_n) * D : chunk + (size_t) (p - n_past) * D;
        acc += k[i];
    }
    out[(size_t) blockIdx.x * D + i] = acc * (1.0f / (float) ratio);
}
void pool_blocks(const float * ring, const float * chunk, int n_past, int b0, int b1, int ratio, int ring_n, int D, float * out, cudaStream_t s) {
    if (b1 > b0) pool_k<<<b1 - b0, D, 0, s>>>(ring, chunk, n_past, b0, ratio, ring_n, D, out);
}

__global__ void save_tail_k(const float * chunk, int n_past, int p0, int ring_n, int D, float * ring) {
    const int j = blockIdx.x, i = threadIdx.x;
    if (i >= D) return;
    const int p = p0 + j;
    ring[(size_t) (p % ring_n) * D + i] = chunk[(size_t) (p - n_past) * D + i];
}
void save_tail(const float * chunk, int n_past, int T, int ring_n, int D, float * ring, cudaStream_t s) {
    const int p0 = T > ring_n ? n_past + T - ring_n : n_past, n = n_past + T - p0;
    if (n > 0) save_tail_k<<<n, D, 0, s>>>(chunk, n_past, p0, ring_n, D, ring);
}

__global__ void combine_k(const float * S, float * c, const int32_t * pos, int H, int NB, int ratio) {
    const int t = blockIdx.x;
    const int nvis = (pos[t] + 1) / ratio;   // blocks fully before the tail
    const float * Sr = S + (size_t) t * H * NB;
    float * cr = c + (size_t) t * NB;
    for (int b = threadIdx.x; b < NB; b += blockDim.x) {
        float acc = 0.0f;
        for (int h = 0; h < H; ++h) acc += fmaxf(Sr[(size_t) h * NB + b], 0.0f);
        cr[b] = b < nvis ? acc : -INFINITY;
    }
}
void combine(const float * S, float * c, const int32_t * pos, int m, int H, int NB, int ratio, cudaStream_t s) {
    combine_k<<<m, 1024, 0, s>>>(S, c, pos, H, NB, ratio);
}

// float -> order-preserving unsigned key (larger float = larger key)
static __device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int SEL_THREADS = 1024;
constexpr int SEL_MAX_K = 1024;   // top_k / ratio + 1 <= this

// one block per row: radix select of the K largest keys (4 passes of 8 bits over the NB scores, lower index wins ties),
// then the cell list. smem: hist[256], list[SEL_MAX_K], scan storage
// SORT (P100E_FN_QSA_SORT=1): the chosen blocks in block order (the partial one stays last) instead of the order the
// atomicAdd below hands out slots in, which varies run to run (the known QSA nondeterminism: same cells, different
// summation order in the attention)
template <bool SORT>
__global__ void __launch_bounds__(SEL_THREADS) select_k(const float * c, int NB, const int32_t * pos, int ratio, int W, int32_t * sel, int32_t * seln) {
    typedef cub::BlockScan<int, SEL_THREADS> Scan;
    __shared__ typename Scan::TempStorage scan_tmp;
    __shared__ int hist[256];
    __shared__ int list[SEL_MAX_K];
    __shared__ int s_digit, s_krem, s_count, s_base;
    __shared__ unsigned long long s_last;
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * cr = c + (size_t) t * NB;
    const int q = pos[t];
    const int tail_start = (q + 1) / ratio * ratio, tail = q + 1 - tail_start;
    const int nvis = tail_start / ratio, Wr = W - tail;
    int K, rem;
    if (nvis * ratio <= Wr) { K = nvis; rem = ratio; } else { K = (Wr + ratio - 1) / ratio; rem = Wr - (K - 1) * ratio; }
    int32_t * out = sel + (size_t) t * W;
    for (int i = tid; i < tail; i += SEL_THREADS) out[i] = tail_start + i;
    if (K == 0) { if (tid == 0) seln[t] = tail; return; }
    // threshold search over the keys of the visible blocks
    uint32_t prefix = 0, mask = 0;
    int krem = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < nvis; b += SEL_THREADS) {
            const uint32_t k = fkey(cr[b]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, digit = 255;
            for (int bin = 255; bin >= 0; --bin) {
                cum += hist[bin];
                if (cum >= krem) { digit = bin; krem -= cum - hist[bin]; break; }
            }
            s_digit = digit; s_krem = krem;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift; mask |= 0xffu << shift; krem = s_krem;
    }
    const uint32_t thr = prefix;   // K-th largest key; krem of the keys equal to it are taken (lowest index first)
    if (tid == 0) { s_count = 0; s_base = 0; s_last = ~0ull; }
    __syncthreads();
    for (int b0 = 0; b0 < nvis; b0 += SEL_THREADS) {
        const int b = b0 + tid;
        const bool valid = b < nvis;
        const uint32_t k = valid ? fkey(cr[b]) : 0u;
        const int eq = valid && k == thr ? 1 : 0;
        int pre = 0, tot = 0;
        Scan(scan_tmp).ExclusiveSum(eq, pre, tot);
        const bool take = valid && (k > thr || (eq && s_base + pre < krem));
        if (take) {
            const int slot = atomicAdd(&s_count, 1);
            list[slot] = b;
            atomicMin(&s_last, ((unsigned long long) k << 32) | (unsigned long long) (0xffffffffu - (uint32_t) b));   // min key, then max index
        }
        __syncthreads();
        if (tid == 0) s_base += tot;
        __syncthreads();
    }
    // the last block in (score desc, index asc) order is the partial one: move it to list[K - 1]
    if (tid == 0) {
        const int lastb = (int) (0xffffffffu - (uint32_t) (s_last & 0xffffffffu));
        int at = K - 1;
        for (int i = 0; i < K; ++i) if (list[i] == lastb) { at = i; break; }
        const int tmp = list[K - 1]; list[K - 1] = list[at]; list[at] = tmp;
    }
    __syncthreads();
    if (SORT) {   // rank sort of list[0, K - 1) (distinct blocks)
        __shared__ int sorted[SEL_MAX_K];
        for (int i = tid; i < K - 1; i += SEL_THREADS) {
            const int v = list[i];
            int r = 0;
            for (int j = 0; j < K - 1; ++j) r += list[j] < v;
            sorted[r] = v;
        }
        __syncthreads();
        for (int i = tid; i < K - 1; i += SEL_THREADS) list[i] = sorted[i];
        __syncthreads();
    }
    for (int i = tid; i < K * ratio; i += SEL_THREADS) {
        const int m = i / ratio, r = i % ratio;
        if (m == K - 1 && r >= rem) continue;
        out[tail + i] = list[m] * ratio + r;
    }
    if (tid == 0) seln[t] = tail + (K - 1) * ratio + rem;
}
void select(const float * c, int NB, const int32_t * pos, int m, int ratio, int W, int32_t * sel, int32_t * seln, cudaStream_t s) {
    if ((W + ratio - 1) / ratio + 1 > SEL_MAX_K) throw std::runtime_error("qsa: top_k too large for select_k");
    static const bool sort = getenv("P100E_FN_QSA_SORT") && atoi(getenv("P100E_FN_QSA_SORT")) != 0;
    if (sort) select_k<true><<<m, SEL_THREADS, 0, s>>>(c, NB, pos, ratio, W, sel, seln);
    else select_k<false><<<m, SEL_THREADS, 0, s>>>(c, NB, pos, ratio, W, sel, seln);
}

constexpr int ATT_HB = 4;   // q heads per block (one K/V read serves them)

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// KV cache row storage (per cell and kv head, D values): MODE 0 f32, 1 f16, 2 q8 (blocks of 32: half scale + 2 pad +
// 32 int8 = 36 bytes, 4-byte aligned loads). kvrow<MODE>: row bytes, 8 consecutive values from dim d0 (d0 % 8 == 0), one value.
template <int MODE> struct kvrow;
template <> struct kvrow<0> {
    static __host__ __device__ constexpr size_t bytes(int D) { return (size_t) D * 4; }
    static __device__ __forceinline__ void load8(const char * row, int d0, float * o) {
        const float4 a = *(const float4 *) (row + (size_t) d0 * 4), b = *(const float4 *) (row + (size_t) d0 * 4 + 16);
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
    }
    static __device__ __forceinline__ float one(const char * row, int d) { return *(const float *) (row + (size_t) d * 4); }
};
template <> struct kvrow<1> {
    static __host__ __device__ constexpr size_t bytes(int D) { return (size_t) D * 2; }
    static __device__ __forceinline__ void load8(const char * row, int d0, float * o) {
        const uint4 u = *(const uint4 *) (row + (size_t) d0 * 2);
        const half2 * h = (const half2 *) &u;
        for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(h[i]); o[2 * i] = f.x; o[2 * i + 1] = f.y; }
    }
    static __device__ __forceinline__ float one(const char * row, int d) { return __half2float(*(const half *) (row + (size_t) d * 2)); }
};
constexpr int Q8B = 36;   // bytes per block of 32
template <> struct kvrow<2> {
    static __host__ __device__ constexpr size_t bytes(int D) { return (size_t) (D / 32) * Q8B; }
    static __device__ __forceinline__ void load8(const char * row, int d0, float * o) {
        const char * blk = row + (size_t) (d0 >> 5) * Q8B;
        const float sc = __half2float(*(const half *) blk);
        uint32_t u[2];   // the block stride (36) keeps these 4-byte aligned only; no 8-byte load
        u[0] = *(const uint32_t *) (blk + 4 + (d0 & 31)); u[1] = *(const uint32_t *) (blk + 8 + (d0 & 31));
        const int8_t * q = (const int8_t *) u;
        for (int i = 0; i < 8; ++i) o[i] = sc * (float) q[i];
    }
    static __device__ __forceinline__ float one(const char * row, int d) {
        const char * blk = row + (size_t) (d >> 5) * Q8B;
        return __half2float(*(const half *) blk) * (float) *(const int8_t *) (blk + 4 + (d & 31));
    }
};

// block per (head group, query row); 256 threads = 8 warps; smem: sc[HB][W] + qs[HB][D]
// ST (KV streaming): sel holds resolved rows (>= 0 cache row of kc / vc, < 0 host row ~r of kh / vh), else cells of kc / vc
template <bool ST>
static __device__ __forceinline__ const char * kv_row_ptr(const char * c, const char * h, int32_t r, int Hkv, int hk, size_t RB) {
    if (!ST || r >= 0) return c + ((size_t) r * Hkv + hk) * RB;
    return h + ((size_t) (~r) * Hkv + hk) * RB;
}
template <int D, int MODE, bool ST>
__global__ void __launch_bounds__(256) attn_gather_k(const float * q, const char * kc, const char * vc, const char * kh, const char * vh,
                                                     const int32_t * sel, const int32_t * seln, float * out, int Hq, int Hkv, int W, float scale) {
    constexpr size_t RB = kvrow<MODE>::bytes(D);
    extern __shared__ float smem[];
    float * sc = smem;                      // [HB][W]
    float * qs = smem + (size_t) ATT_HB * W; // [HB][D]
    __shared__ float red[2][8];
    __shared__ int32_t scells[64];
    const int t = blockIdx.y, h0 = blockIdx.x * ATT_HB;
    const int nh = min(ATT_HB, Hq - h0);
    const int G = Hq / Hkv, hk = h0 / G;
    const int n = seln[t];
    const int32_t * cells = sel + (size_t) t * W;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < nh * D; i += 256) qs[i] = q[((size_t) t * Hq + h0) * D + i];
    __syncthreads();
    // Register-cache each lane's 8 query dims across all ATT_HB heads (avoids 8x smem LDS per cell)
    float qreg[ATT_HB][8];
#pragma unroll
    for (int hh = 0; hh < ATT_HB; ++hh) {
        if (hh < nh) {
            const float4 * qp = reinterpret_cast<const float4 *>(qs + hh * D + lane * 8);
            const float4 a = qp[0], b = qp[1];
            qreg[hh][0] = a.x; qreg[hh][1] = a.y; qreg[hh][2] = a.z; qreg[hh][3] = a.w;
            qreg[hh][4] = b.x; qreg[hh][5] = b.y; qreg[hh][6] = b.z; qreg[hh][7] = b.w;
        }
    }
    // scores: warp per cell, lane owns dims [lane*8, lane*8+8); exact same dot order
    for (int j0 = 0; j0 < n; j0 += 64) {
        const int jc = min(64, n - j0);
        if (tid < jc) scells[tid] = cells[j0 + tid];
        __syncthreads();
        for (int jj = warp; jj < jc; jj += 8) {
            float kr[8];
            kvrow<MODE>::load8(kv_row_ptr<ST>(kc, kh, scells[jj], Hkv, hk, RB), lane * 8, kr);
#pragma unroll
            for (int hh = 0; hh < ATT_HB; ++hh) {
                if (hh >= nh) break;
                float d = kr[0] * qreg[hh][0] + kr[1] * qreg[hh][1] + kr[2] * qreg[hh][2] + kr[3] * qreg[hh][3]
                        + kr[4] * qreg[hh][4] + kr[5] * qreg[hh][5] + kr[6] * qreg[hh][6] + kr[7] * qreg[hh][7];
                d = warp_sum(d);
                if (lane == 0) sc[hh * W + j0 + jj] = d * scale;
            }
        }
        __syncthreads();
    }
    // softmax per head
    float inv[ATT_HB];
    for (int hh = 0; hh < nh; ++hh) {
        float * s = sc + hh * W;
        float mx = -INFINITY;
        for (int j = tid; j < n; j += 256) mx = fmaxf(mx, s[j]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) red[0][warp] = mx;
        __syncthreads();
        mx = red[0][0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[0][w]);
        float den = 0.0f;
        for (int j = tid; j < n; j += 256) { const float e = expf(s[j] - mx); s[j] = e; den += e; }
        den = warp_sum(den);
        if (lane == 0) red[1][warp] = den;
        __syncthreads();
        den = 0.0f;
        for (int w = 0; w < 8; ++w) den += red[1][w];
        inv[hh] = 1.0f / den;
        __syncthreads();
    }
    // output: thread per dim (D == 256), 4-way pipelined V loads with smem-staged cells;
    // exact same sequential accumulation order j = 0..n-1 (100% bit-identical)
    float acc[ATT_HB] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < n; j0 += 64) {
        const int jc = min(64, n - j0);
        if (tid < jc) scells[tid] = cells[j0 + tid];
        __syncthreads();
        int jj = 0;
        for (; jj + 4 <= jc; jj += 4) {
            const float v0 = kvrow<MODE>::one(kv_row_ptr<ST>(vc, vh, scells[jj + 0], Hkv, hk, RB), tid);
            const float v1 = kvrow<MODE>::one(kv_row_ptr<ST>(vc, vh, scells[jj + 1], Hkv, hk, RB), tid);
            const float v2 = kvrow<MODE>::one(kv_row_ptr<ST>(vc, vh, scells[jj + 2], Hkv, hk, RB), tid);
            const float v3 = kvrow<MODE>::one(kv_row_ptr<ST>(vc, vh, scells[jj + 3], Hkv, hk, RB), tid);
#pragma unroll
            for (int hh = 0; hh < ATT_HB; ++hh) {
                const float * sp = sc + hh * W + j0 + jj;
                acc[hh] += sp[0] * v0;
                acc[hh] += sp[1] * v1;
                acc[hh] += sp[2] * v2;
                acc[hh] += sp[3] * v3;
            }
        }
        for (; jj < jc; ++jj) {
            const float v = kvrow<MODE>::one(kv_row_ptr<ST>(vc, vh, scells[jj], Hkv, hk, RB), tid);
#pragma unroll
            for (int hh = 0; hh < ATT_HB; ++hh) acc[hh] += sc[hh * W + j0 + jj] * v;
        }
        __syncthreads();
    }
    for (int hh = 0; hh < nh; ++hh) out[((size_t) t * Hq + h0 + hh) * D + tid] = acc[hh] * inv[hh];
}

// P100E_FN_QSA_SPLIT=1: decode / verify rows (T <= SPLIT_MAX_T) split over the selected cells.
// attn_gather_k runs one block per (4 heads, row) = 12 blocks per verify on a P100 rank, and its output loop walks
// all ~2051 V rows serially per thread (latency bound). Here block (head group, row, split) takes SPLIT_C cells: scores
// warp per cell (as attn_gather_k), a local max / sum, then the V rows warp per cell too (lane = 8 dims, 4 heads in
// registers), the 8 warps summed in shared memory; a partial (max, sum, acc[D]) per (row, head, split) goes to a
// scratch buffer and attn_split_combine_k merges the splits (online softmax). Not bit-identical to attn_gather_k
// (other summation order; f32).
constexpr int SPLIT_C = 128, SPLIT_MAX_T = 8;
template <int D, int MODE, bool ST>
__global__ void __launch_bounds__(256) attn_split_k(const float * q, const char * kc, const char * vc, const char * kh, const char * vh,
                                                    const int32_t * sel, const int32_t * seln, float * part, int Hq, int Hkv, int W, int NS, float scale) {
    constexpr size_t RB = kvrow<MODE>::bytes(D);
    __shared__ float qs[ATT_HB][D];
    __shared__ float sc[ATT_HB][SPLIT_C];
    __shared__ float red[8][D];   // one head's V partial sums of the 8 warps (heads in turn: 15 KB smem in all)
    __shared__ float mloc[ATT_HB], lloc[ATT_HB];
    __shared__ int32_t rows[SPLIT_C];
    const int t = blockIdx.y, h0 = blockIdx.x * ATT_HB, sp = blockIdx.z;
    const int nh = min(ATT_HB, Hq - h0);
    const int G = Hq / Hkv, hk = h0 / G;
    const int n = seln[t], j0 = sp * SPLIT_C, nc = max(0, min(SPLIT_C, n - j0));
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float * P = part + (((size_t) t * Hq + h0) * NS + sp) * (D + 2);   // [head][split][D + 2]: acc[D], max, sum
    const size_t hstride = (size_t) NS * (D + 2);
    if (nc == 0) {
        if (tid < nh) { P[tid * hstride + D] = -INFINITY; P[tid * hstride + D + 1] = 0.0f; }
        return;
    }
    for (int i = tid; i < nh * D; i += 256) qs[i / D][i % D] = q[((size_t) t * Hq + h0) * D + i];
    for (int i = tid; i < nc; i += 256) rows[i] = sel[(size_t) t * W + j0 + i];
    __syncthreads();
    for (int j = warp; j < nc; j += 8) {
        float kr[8];
        kvrow<MODE>::load8(kv_row_ptr<ST>(kc, kh, rows[j], Hkv, hk, RB), lane * 8, kr);
        for (int hh = 0; hh < ATT_HB; ++hh) {
            const float * qr = &qs[hh][lane * 8];
            float d = kr[0] * qr[0] + kr[1] * qr[1] + kr[2] * qr[2] + kr[3] * qr[3] + kr[4] * qr[4] + kr[5] * qr[5] + kr[6] * qr[6] + kr[7] * qr[7];
            d = warp_sum(d);
            if (lane == 0) sc[hh][j] = d * scale;
        }
    }
    __syncthreads();
    if (warp < ATT_HB) {   // warp hh: max and exp-sum of head hh over the chunk
        const int hh = warp;
        float mx = -INFINITY;
        for (int j = lane; j < nc; j += 32) mx = fmaxf(mx, sc[hh][j]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float l = 0.0f;
        for (int j = lane; j < nc; j += 32) { const float e = expf(sc[hh][j] - mx); sc[hh][j] = e; l += e; }
        l = warp_sum(l);
        if (lane == 0) { mloc[hh] = mx; lloc[hh] = l; }
    }
    __syncthreads();
    float acc[ATT_HB][8];
    for (int hh = 0; hh < ATT_HB; ++hh) for (int i = 0; i < 8; ++i) acc[hh][i] = 0.0f;
    for (int j = warp; j < nc; j += 8) {
        float vr[8];
        kvrow<MODE>::load8(kv_row_ptr<ST>(vc, vh, rows[j], Hkv, hk, RB), lane * 8, vr);
        for (int hh = 0; hh < ATT_HB; ++hh) { const float p = sc[hh][j]; for (int i = 0; i < 8; ++i) acc[hh][i] += p * vr[i]; }
    }
    for (int hh = 0; hh < nh; ++hh) {   // thread per dim
        for (int i = 0; i < 8; ++i) red[warp][lane * 8 + i] = acc[hh][i];
        __syncthreads();
        float a = 0.0f;
        for (int w = 0; w < 8; ++w) a += red[w][tid];
        P[hh * hstride + tid] = a;
        __syncthreads();
    }
    if (tid < nh) { P[tid * hstride + D] = mloc[tid]; P[tid * hstride + D + 1] = lloc[tid]; }
}
// grid (Hq, T), thread per dim: merge the NS partials of (row, head)
template <int D>
__global__ void __launch_bounds__(256) attn_split_combine_k(const float * part, float * out, int Hq, int NS) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float * P = part + ((size_t) t * Hq + h) * NS * (D + 2);
    float M = -INFINITY;
    for (int s = 0; s < NS; ++s) M = fmaxf(M, P[(size_t) s * (D + 2) + D]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < NS; ++s) {
        const float * Ps = P + (size_t) s * (D + 2);
        const float m = Ps[D];
        if (m == -INFINITY) continue;
        const float w = expf(m - M);
        num += w * Ps[d]; den += w * Ps[D + 1];
    }
    out[((size_t) t * Hq + h) * D + d] = num / den;
}
static int g_split = -1, g_dedup = -1;   // -1: from the environment at first use
static bool env_on(const char * n) { return getenv(n) && atoi(getenv(n)) != 0; }
bool split_enabled() { if (g_split < 0) g_split = env_on("P100E_FN_QSA_SPLIT"); return g_split != 0; }
bool dedup_enabled() { if (g_dedup < 0) g_dedup = env_on("P100E_FN_KV_DEDUP"); return g_dedup != 0; }
void set_split(bool on) { g_split = on; }
void set_dedup(bool on) { g_dedup = on; }
static bool split_on() { return split_enabled(); }
// per device scratch for the partials (grown on demand; decode / verify shapes only)
static float * split_scratch(size_t floats) {
    static float * buf[16] = {}; static size_t cap[16] = {};
    int dev = 0; QCK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) throw std::runtime_error("qsa: device id out of range for the split scratch");
    if (cap[dev] < floats) {
        if (buf[dev]) QCK(cudaFree(buf[dev]));
        QCK(cudaMalloc(&buf[dev], floats * 4));
        cap[dev] = floats;
    }
    return buf[dev];
}

template <bool ST>
static void attention_t(const float * q, const void * kc, const void * vc, const void * kh, const void * vh, int kv_mode, const int32_t * sel,
                        const int32_t * seln, float * out, int T, int Hq, int Hkv, int D, int W, float scale, cudaStream_t s) {
    if (D != 256) throw std::runtime_error("qsa: attention needs head dim 256");
    if ((Hq / Hkv) % ATT_HB != 0) throw std::runtime_error("qsa: q heads per kv head must be a multiple of 4");
    const size_t smem = (size_t) ATT_HB * (W + D) * sizeof(float);
    static bool attr = false;
    if (!attr) {
        QCK(cudaFuncSetAttribute(attn_gather_k<256, 0, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        QCK(cudaFuncSetAttribute(attn_gather_k<256, 1, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        QCK(cudaFuncSetAttribute(attn_gather_k<256, 2, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        attr = true;
    }
    const dim3 grid((Hq + ATT_HB - 1) / ATT_HB, T);
    const char * k = (const char *) kc, * v = (const char *) vc, * hk = (const char *) kh, * hv = (const char *) vh;
    if (split_on() && T <= SPLIT_MAX_T) {   // P100E_FN_QSA_SPLIT
        const int NS = (W + SPLIT_C - 1) / SPLIT_C;
        float * part = split_scratch((size_t) T * Hq * NS * (D + 2));
        const dim3 g3(grid.x, T, NS);
        switch (kv_mode) {
            case 0:  attn_split_k<256, 0, ST><<<g3, 256, 0, s>>>(q, k, v, hk, hv, sel, seln, part, Hq, Hkv, W, NS, scale); break;
            case 1:  attn_split_k<256, 1, ST><<<g3, 256, 0, s>>>(q, k, v, hk, hv, sel, seln, part, Hq, Hkv, W, NS, scale); break;
            default: attn_split_k<256, 2, ST><<<g3, 256, 0, s>>>(q, k, v, hk, hv, sel, seln, part, Hq, Hkv, W, NS, scale); break;
        }
        attn_split_combine_k<256><<<dim3(Hq, T), 256, 0, s>>>(part, out, Hq, NS);
        return;
    }
    switch (kv_mode) {
        case 0:  attn_gather_k<256, 0, ST><<<grid, 256, smem, s>>>(q, k, v, hk, hv, sel, seln, out, Hq, Hkv, W, scale); break;
        case 1:  attn_gather_k<256, 1, ST><<<grid, 256, smem, s>>>(q, k, v, hk, hv, sel, seln, out, Hq, Hkv, W, scale); break;
        default: attn_gather_k<256, 2, ST><<<grid, 256, smem, s>>>(q, k, v, hk, hv, sel, seln, out, Hq, Hkv, W, scale); break;
    }
}
void attention(const float * q, const void * kc, const void * vc, int kv_mode, const int32_t * sel, const int32_t * seln, float * out,
               int T, int Hq, int Hkv, int D, int W, float scale, cudaStream_t s) {
    attention_t<false>(q, kc, vc, nullptr, nullptr, kv_mode, sel, seln, out, T, Hq, Hkv, D, W, scale, s);
}
void attention_stream(const float * q, const void * kc, const void * vc, const void * kh, const void * vh, int kv_mode, const int32_t * rsel,
                      const int32_t * seln, float * out, int T, int Hq, int Hkv, int D, int W, float scale, cudaStream_t s) {
    attention_t<true>(q, kc, vc, kh, vh, kv_mode, rsel, seln, out, T, Hq, Hkv, D, W, scale, s);
}

// ---- KV streaming (fn_qsa.cuh): memory-bound copies with 16-byte loads / stores (cell_bytes % 16 == 0) ----
// grid (jobs, 2 = K / V): a block copies its job's `ratio` rows host -> cache; block (0, 0) thread 0 applies the table
// updates in job order (one thread: a later job may take a block an earlier job placed)
__global__ void kv_fill_k(const kv_fill_list L, const uint4 * kh, const uint4 * vh, uint4 * kc, uint4 * vc, int32_t * bslot, int ratio, int cell16) {
    const kv_fill_job & J = L.j[blockIdx.x];
    if (J.copy) {
        const uint4 * src = (blockIdx.y ? vh : kh) + (size_t) J.blk * ratio * cell16;
        uint4 * dst = (blockIdx.y ? vc : kc) + (size_t) J.slot * ratio * cell16;
        for (int i = threadIdx.x; i < ratio * cell16; i += blockDim.x) dst[i] = src[i];
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        for (int k = 0; k < L.n; ++k) { if (L.j[k].old >= 0) bslot[L.j[k].old] = -1; bslot[L.j[k].blk] = L.j[k].slot; }
}
void kv_fill(const kv_fill_list & L, const void * kh, const void * vh, void * kc, void * vc, int32_t * bslot, int ratio, size_t cell_bytes, cudaStream_t s) {
    if (L.n <= 0) return;
    if (cell_bytes % 16) throw std::runtime_error("qsa: kv streaming needs a cell size that is a multiple of 16 bytes");
    kv_fill_k<<<dim3(L.n, 2), 256, 0, s>>>(L, (const uint4 *) kh, (const uint4 *) vh, (uint4 *) kc, (uint4 *) vc, bslot, ratio, (int) (cell_bytes / 16));
}
// grid (T, 2 = K / V): row t -> host row p0 + t and its cache row (when its block is cached)
__global__ void kv_scatter_k(const uint4 * sk, const uint4 * sv, int p0, const int32_t * bslot, int ratio, int cell16, uint4 * kc, uint4 * vc, uint4 * kh, uint4 * vh) {
    const int t = blockIdx.x, p = p0 + t;
    const uint4 * src = (blockIdx.y ? sv : sk) + (size_t) t * cell16;
    uint4 * h = (blockIdx.y ? vh : kh) + (size_t) p * cell16;
    const int bs = bslot[p / ratio];
    uint4 * c = bs >= 0 ? (blockIdx.y ? vc : kc) + ((size_t) bs * ratio + p % ratio) * cell16 : nullptr;
    for (int i = threadIdx.x; i < cell16; i += blockDim.x) {
        const uint4 x = src[i];
        h[i] = x;
        if (c) c[i] = x;
    }
}
void kv_scatter(const void * sk, const void * sv, int T, int p0, const int32_t * bslot, int ratio, size_t cell_bytes, void * kc, void * vc,
                void * kh, void * vh, cudaStream_t s) {
    if (T <= 0) return;
    if (cell_bytes % 16) throw std::runtime_error("qsa: kv streaming needs a cell size that is a multiple of 16 bytes");
    const int c16 = (int) (cell_bytes / 16);
    kv_scatter_k<<<dim3(T, 2), std::min(256, (c16 + 31) / 32 * 32), 0, s>>>((const uint4 *) sk, (const uint4 *) sv, p0, bslot, ratio, c16,
                                                                           (uint4 *) kc, (uint4 *) vc, (uint4 *) kh, (uint4 *) vh);
}
// block per row t (256 threads): resolve each selected cell, count cache hits, per-block selection counts
__global__ void kv_stats_k(const int32_t * sel, const int32_t * seln, int W, int ratio, const int32_t * bslot, uint32_t * cnt, unsigned long long * hm, int32_t * rsel,
                           bool miss_rows, unsigned long long * own, unsigned long long epoch) {
    __shared__ int s_hit;
    const int t = blockIdx.x, n = seln[t];
    if (threadIdx.x == 0) s_hit = 0;
    __syncthreads();
    int hit = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int c = sel[(size_t) t * W + j], b = c / ratio, r = c - b * ratio;
        const int bs = bslot[b];
        hit += bs >= 0;
        if (rsel) rsel[(size_t) t * W + j] = bs >= 0 ? bs * ratio + r : ~(miss_rows ? t * W + j : c);
        if (own && bs < 0) atomicMax(&own[c], (epoch << 16) | (unsigned long long) (0xffff - (t * W + j)));   // dedup: lowest (t, j) of the cell owns its miss row
        if (r == 0) atomicAdd(&cnt[b], 1u);
    }
    for (int o = 16; o > 0; o >>= 1) hit += __shfl_xor_sync(0xffffffffu, hit, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(&s_hit, hit);
    __syncthreads();
    if (threadIdx.x == 0) { atomicAdd(&hm[0], (unsigned long long) s_hit); atomicAdd(&hm[1], (unsigned long long) (n - s_hit)); }
}
void kv_stats(const int32_t * sel, const int32_t * seln, int T, int W, int ratio, const int32_t * bslot, uint32_t * cnt, unsigned long long * hm,
              int32_t * rsel, bool miss_rows, cudaStream_t s, unsigned long long * own, unsigned long long epoch) {
    if (own && (T * W > 0xffff || !miss_rows)) throw std::runtime_error("qsa: miss dedup needs gathered miss rows and T * W <= 65535");
    if (T > 0) kv_stats_k<<<T, 256, 0, s>>>(sel, seln, W, ratio, bslot, cnt, hm, rsel, miss_rows, own, epoch);
}
// grid (W / 8, T), 8 warps: warp per selected cell; a miss copies its K and V rows (16-byte lanes) host -> miss row
__global__ void kv_gather_miss_k(const int32_t * sel, const int32_t * seln, int32_t * rsel, int W, const uint4 * kh, const uint4 * vh,
                                 uint4 * mk, uint4 * mv, int cell16, const unsigned long long * own) {
    const int t = blockIdx.y, j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= seln[t]) return;
    const size_t i = (size_t) t * W + j;
    if (rsel[i] >= 0) return;
    if (own) {   // dedup (P100E_FN_KV_DEDUP): only the owner copies; every other read of the cell points at its row
        const size_t o = 0xffff - (size_t) (own[sel[i]] & 0xffff);
        if (o != i) { if (lane == 0) rsel[i] = ~(int32_t) o; return; }
    }
    const size_t src = (size_t) sel[i] * cell16, dst = i * cell16;
    for (int q = lane; q < cell16; q += 32) { const uint4 a = kh[src + q], b = vh[src + q]; mk[dst + q] = a; mv[dst + q] = b; }
}
void kv_gather_miss(const int32_t * sel, const int32_t * seln, int32_t * rsel, int T, int W, const void * kh, const void * vh,
                    void * mk, void * mv, size_t cell_bytes, cudaStream_t s, const unsigned long long * own) {
    if (T <= 0) return;
    kv_gather_miss_k<<<dim3((W + 7) / 8, T), 256, 0, s>>>(sel, seln, rsel, W, (const uint4 *) kh, (const uint4 *) vh, (uint4 *) mk, (uint4 *) mv,
                                                         (int) (cell_bytes / 16), own);
}
// P100E_FN_KV_DEDUP: per device, a [n cells] table of 64-bit (epoch << 16 | 0xffff - owner index) keys
// (zeroed once; a new epoch per call makes old keys lose every atomicMax, so the table is never cleared)
unsigned long long * kv_dedup_table(int n_cells, unsigned long long & epoch) {
    static unsigned long long * buf[16] = {}; static int cap[16] = {}; static unsigned long long ep[16] = {};
    int dev = 0; QCK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) throw std::runtime_error("qsa: device id out of range for the dedup table");
    if (cap[dev] < n_cells) {
        if (buf[dev]) QCK(cudaFree(buf[dev]));
        QCK(cudaMalloc(&buf[dev], (size_t) n_cells * 8));
        QCK(cudaMemset(buf[dev], 0, (size_t) n_cells * 8));
        cap[dev] = n_cells;
    }
    epoch = ++ep[dev];
    return buf[dev];
}

size_t kv_row_bytes(int kv_mode, int D) { return kv_mode == 0 ? kvrow<0>::bytes(D) : kv_mode == 1 ? kvrow<1>::bytes(D) : kvrow<2>::bytes(D); }

// q8 store: one thread per block of 32 values of a (row, head) pair
__global__ void kv_store_q8_k(const float * k, const float * v, char * kc, char * vc, int p0, int Hkv, int D) {
    const int t = blockIdx.x;
    const int nblk = Hkv * D / 32;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
        const int head = b / (D / 32), bb = b % (D / 32);
        for (int w = 0; w < 2; ++w) {
            const float * src = (w ? v : k) + ((size_t) t * Hkv + head) * D + bb * 32;
            char * dst = (w ? vc : kc) + ((size_t) (p0 + t) * Hkv + head) * kvrow<2>::bytes(D) + (size_t) bb * Q8B;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
            const float sc = amax / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            *(half *) dst = __float2half_rn(sc);
            int8_t * q = (int8_t *) (dst + 4);
            for (int i = 0; i < 32; ++i) { const int r = __float2int_rn(src[i] * inv); q[i] = (int8_t) max(-127, min(127, r)); }
        }
    }
}
__global__ void kv_window_q8_k(const char * kc, const char * vc, float * kf, float * vf, int Hkv, int D, int64_t n) {   // n = N * Hkv * D
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t rowh = i / D; const int d = (int) (i % D);
    const size_t off = (size_t) rowh * kvrow<2>::bytes(D);
    kf[i] = kvrow<2>::one(kc + off, d); vf[i] = kvrow<2>::one(vc + off, d);
}
void kv_store(int kv_mode, const float * k, const float * v, void * kc, void * vc, int T, int p0, int Hkv, int D, cudaStream_t s) {
    if (kv_mode == 1) { kv_store_f16(k, v, kc, vc, T, p0, Hkv * D, s); return; }
    kv_store_q8_k<<<T, 256, 0, s>>>(k, v, (char *) kc, (char *) vc, p0, Hkv, D);
}
void kv_window_f32(int kv_mode, const void * kc, const void * vc, float * kf, float * vf, int N, int Hkv, int D, cudaStream_t s) {
    if (kv_mode == 1) { kv_window_f32(kc, vc, kf, vf, N, Hkv * D, s); return; }
    const int64_t n = (int64_t) N * Hkv * D;
    kv_window_q8_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const char *) kc, (const char *) vc, kf, vf, Hkv, D, n);
}

__global__ void kv_store_f16_k(const float * k, const float * v, half * kc, half * vc, int p0, int row) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        kc[((size_t) p0 + t) * row + i] = __float2half_rn(k[(size_t) t * row + i]);
        vc[((size_t) p0 + t) * row + i] = __float2half_rn(v[(size_t) t * row + i]);
    }
}
void kv_store_f16(const float * k, const float * v, void * kc, void * vc, int T, int p0, int row, cudaStream_t s) {
    kv_store_f16_k<<<T, 256, 0, s>>>(k, v, (half *) kc, (half *) vc, p0, row);
}
__global__ void kv_window_k(const half * kc, const half * vc, float * kf, float * vf, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { kf[i] = __half2float(kc[i]); vf[i] = __half2float(vc[i]); }
}
void kv_window_f32(const void * kc, const void * vc, float * kf, float * vf, int N, int row, cudaStream_t s) {
    const int64_t n = (int64_t) N * row;
    kv_window_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const half *) kc, (const half *) vc, kf, vf, n);
}

__global__ void sel_checksum_k(const int32_t * sel, const int32_t * seln, const int32_t * pos, int W, unsigned long long * acc) {
    const int t = blockIdx.x, n = seln[t];
    unsigned long long a = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        unsigned long long x = ((unsigned long long) (uint32_t) pos[t] << 32) | (uint32_t) sel[(size_t) t * W + j];
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        a += x;
    }
    atomicAdd(acc, a);
}
void sel_checksum(const int32_t * sel, const int32_t * seln, const int32_t * pos, int T, int W, unsigned long long * acc, cudaStream_t s) {
    if (T > 0) sel_checksum_k<<<T, 256, 0, s>>>(sel, seln, pos, W, acc);
}

__global__ void block_pos_k(int32_t * pos, int NB, int ratio) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < NB) pos[b] = b * ratio;
}
void block_positions(int32_t * pos, int NB, int ratio, cudaStream_t s) { block_pos_k<<<(NB + 255) / 256, 256, 0, s>>>(pos, NB, ratio); }

} // namespace p100e::qsa
