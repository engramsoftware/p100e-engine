// IQ4_NL a16 HFMA2 GEMV (T = 1..4 columns) and its grouped (MoE) launch: the ffn_down experts of the 3-bit Flash-Next
// file (a GSQ-RCO IQ3_XXS mix, n_in 640: no 256-wide superblocks, so the generic kernel was the only path;
// q3). IQ4_NL: 32 weights per 18-byte block [d f16][16 bytes], byte i = element i (low nibble) and element
// i + 16 (high nibble), weight = d * kvalues_iq4nl[nibble] (dequantize_row_iq4_nl). Rows stay the untouched GGUF bytes
// (2-byte aligned 18-byte blocks), the structure is matvec_q20.cu's (R rows per warp, a lane per 32-weight group).
// A 256-entry table turns a byte into its two half weights (low nibble | high nibble << 16); the a16 slot pair
// (k, j, off) = elements (16 off + 4k + j, + 2) is then one PRMT of the table words of bytes 4k + j and 4k + j + 2
// (off 0: their low halves, off 1: their high halves). |kvalue| <= 127 and |a| <= 1: 8 products per fp16 partial sum
// stay far below the fp16 range; explicit f32 rounding per group as in q20 (T invariance), d applied per group.
#include "matvec_internal.cuh"
#include <algorithm>
#include <cstdlib>

namespace p100e::fast {

#define IQ4NL_WARPS 8

static __device__ __forceinline__ uint32_t iq4nl_ld_u16(const char * p) { return *((const uint16_t *) p); }

static __device__ __forceinline__ void iq4nl_lut_fill(uint32_t * lut) {
    // kvalues_iq4nl as fp16 bit patterns (exact integers)
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int v = threadIdx.x + threadIdx.y*blockDim.x; v < 256; v += blockDim.x*blockDim.y) {
        const half lo = __int2half_rn((int) kv[v & 15]), hi = __int2half_rn((int) kv[v >> 4]);
        lut[v] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
    }
}

// one row's group t (32 weights) against one a16 column: in = sum of the 16 slot products (f32, fixed rounding order)
static __device__ __forceinline__ float iq4nl_group(const uint32_t * lut, const char * blk, const half2 * a) {
    const char * qp = blk + 2;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = iq4nl_ld_u16(qp + 4*i) | (iq4nl_ld_u16(qp + 4*i + 2) << 16);
    half2 se = make_half2(0.0f, 0.0f), so = make_half2(0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int p = 4*k + j, r = p + 2;   // bytes p and p + 2 of the 16
            const uint32_t L0 = lut[(q[p >> 2] >> (8*(p & 3))) & 0xFFu];
            const uint32_t L1 = lut[(q[r >> 2] >> (8*(r & 3))) & 0xFFu];
            const uint32_t w0 = __byte_perm(L0, L1, 0x5410);   // (elem p, elem p + 2): low nibbles  -> slot 4k + 2j
            const uint32_t w1 = __byte_perm(L0, L1, 0x7632);   // (elem p + 16, p + 18): high nibbles -> slot 4k + 2j + 1
            se = __hfma2(*((const half2 *) &w0), a[4*k + 2*j    ], se);
            so = __hfma2(*((const half2 *) &w1), a[4*k + 2*j + 1], so);
        }
    }
    const float2 fe = __half22float2(se), fo = __half22float2(so);
    return __fadd_rn(__fadd_rn(fe.x, fe.y), __fadd_rn(fo.x, fo.y));
}

template <int NC, int R>
static __device__ __forceinline__ void iq4nl_rows(const uint32_t * lut, const char * __restrict__ vx, const half2 * __restrict__ aq,
                                                  const half2 * __restrict__ ads, float * __restrict__ dst, const int ngroups,
                                                  const int nrows, const int row_bytes, const int stride_aq, const int stride_ads,
                                                  const int stride_dst, const int r_start, const int r_step) {
    const int lane = threadIdx.x & 31;
    for (int row0 = r_start; row0 < nrows; row0 += r_step) {
        float sumf[NC][R];
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < R; ++i) sumf[j][i] = 0.0f;
        const char * const xbase = vx + (size_t) row0*row_bytes;
        for (int t = lane; t < ngroups; t += 32) {
            half2 a[NC][16];
            float yd[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int4 * ap = (const int4 *) (aq + (size_t) j*stride_aq + (size_t) t*16);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int4 av = ap[c];
                    a[j][4*c + 0] = *((const half2 *) &av.x);
                    a[j][4*c + 1] = *((const half2 *) &av.y);
                    a[j][4*c + 2] = *((const half2 *) &av.z);
                    a[j][4*c + 3] = *((const half2 *) &av.w);
                }
                yd[j] = __half22float2(ads[(size_t) j*stride_ads + t]).x;
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const char * blk = xbase + (size_t) i*row_bytes + (size_t) t*18;
                const float d = __half2float(*((const half *) blk));
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float in = iq4nl_group(lut, blk, a[j]);
                    sumf[j][i] = __fmaf_rn(yd[j], __fmul_rn(d, in), sumf[j][i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (lane == 0) dst[(size_t) j*stride_dst + row0 + i] = v;
            }
    }
}

template <int NC, int R>
static __global__ void __launch_bounds__(32*IQ4NL_WARPS)
iq4nl_gemv(const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
           float * __restrict__ dst, const int ngroups, const int nrows, const int row_bytes,
           const int stride_aq, const int stride_ads, const int stride_dst) {
    __shared__ uint32_t lut[256];
    iq4nl_lut_fill(lut);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    iq4nl_rows<NC, R>(lut, vx, aq, ads, dst, ngroups, nrows, row_bytes, stride_aq, stride_ads, stride_dst,
                      (blockIdx.x*IQ4NL_WARPS + warp)*R, gridDim.x*IQ4NL_WARPS*R);
}

// grouped: group g = blockIdx.y reads rows at tab[g].w, a16 column tab[g].col, writes dst column tab[g].out; the per-row
// arithmetic is iq4nl_gemv's with NC = 1 (a group's result is bitwise the single NC = 1 launch)
template <int R>
static __global__ void __launch_bounds__(32*IQ4NL_WARPS)
iq4nl_gemv_grouped(const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
                   float * __restrict__ dst, const int ngroups, const int nrows, const int row_bytes,
                   const int stride_aq, const int stride_ads, const int stride_dst) {
    __shared__ uint32_t lut[256];
    iq4nl_lut_fill(lut);
    __syncthreads();
    const mv_group gr = tab[blockIdx.y];
    const int warp = threadIdx.x >> 5;
    iq4nl_rows<1, R>(lut, (const char *) gr.w, aq + (size_t) gr.col*stride_aq, ads + (size_t) gr.col*stride_ads,
                     dst + (size_t) gr.out*stride_dst, ngroups, nrows, row_bytes, stride_aq, stride_ads, stride_dst,
                     (blockIdx.x*IQ4NL_WARPS + warp)*R, gridDim.x*IQ4NL_WARPS*R);
}

static int iq4nl_sm_count() {
    static int cnt[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!cnt[dev]) { int n = 0; cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); cnt[dev] = n > 0 ? n : 28; }
    return cnt[dev];
}

static int iq4nl_rows_per_warp(int nrows) {
    static const int rf = getenv("P100E_IQ4NL_R") ? atoi(getenv("P100E_IQ4NL_R")) : 0;   // rows per warp: 2 / 4 / 8
    int r = rf ? rf : 8;
    if (r >= 8 && nrows % 8 != 0) r = 4;
    if (r >= 4 && nrows % 4 != 0) r = 2;
    return r >= 8 ? 8 : r >= 4 ? 4 : 2;
}

template <int NC, int R>
static void iq4nl_launch(const char * vx, const a16_args & a, cudaStream_t s) {
    const int per_blk = IQ4NL_WARPS*R;
    const int need = (a.nrows + per_blk - 1)/per_blk;
    const dim3 grid(std::max(1, std::min(need, 2*iq4nl_sm_count())));
    iq4nl_gemv<NC, R><<<grid, 32*IQ4NL_WARPS, 0, s>>>(vx, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes,
                                                     a.ngroups*16, a.ngroups, a.nrows);
}

// ncols 1..4; nrows % 2 == 0, row_bytes = 18 * n_in/32, rows 2-byte aligned (raw GGUF blocks)
void launch_iq4nl(const char * vx, const a16_args & a, int ncols, cudaStream_t s) {
    const int r = iq4nl_rows_per_warp(a.nrows);
#define C(NC) if (r == 8) iq4nl_launch<NC, 8>(vx, a, s); else if (r == 4) iq4nl_launch<NC, 4>(vx, a, s); else iq4nl_launch<NC, 2>(vx, a, s);
    switch (ncols) {
        case 1: C(1) break;
        case 2: C(2) break;
        case 3: C(3) break;
        default: C(4) break;
    }
#undef C
}

void launch_iq4nl_grouped(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    if (G <= 0) return;
    const int r = iq4nl_rows_per_warp(a.nrows);
    const int per_blk = IQ4NL_WARPS*r;
    const int need = (a.nrows + per_blk - 1)/per_blk;
    const int bx = std::max(1, std::min(need, std::max(1, 2*iq4nl_sm_count()/std::max(1, G))));
    const dim3 grid(bx, G);
    if (r == 8)      iq4nl_gemv_grouped<8><<<grid, 32*IQ4NL_WARPS, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes, a.ngroups*16, a.ngroups, a.nrows);
    else if (r == 4) iq4nl_gemv_grouped<4><<<grid, 32*IQ4NL_WARPS, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes, a.ngroups*16, a.ngroups, a.nrows);
    else             iq4nl_gemv_grouped<2><<<grid, 32*IQ4NL_WARPS, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes, a.ngroups*16, a.ngroups, a.nrows);
}

} // namespace p100e::fast
