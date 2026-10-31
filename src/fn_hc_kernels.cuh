// Flash-Next hyper-connection mixer matvecs for decode / MTP verify (T <= 4):
//  - hc down: Q8_0 repacked (fast LAYOUT_Q8R: row = [qs 32*nb bytes][d nb halves]), n_in 10240 -> n_out 320. The fast
//    path runs one warp per row: 320 warps for a 3.3 MB weight, latency bound (74 us on a P100). Split-K: one block of
//    KS warps per row, each warp a strided share of the row's 16-value chunks, partials summed in a fixed order.
//  - hc up: f16 [n_out 10240][n_in 320] (narrow rows dequantized by fn_model::upload_raw). One warp per row read 640
//    bytes with little in flight (37 us). Here each warp takes RPW rows at once (uint4 loads of all of them before the
//    math) with x staged in shared memory.
// Both sum in a different order than the fast kernels, so their bits differ (P100E_FN_HC_FAST=1 switches them on).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace p100e::fnhc {

template <int T, int KS>
__global__ void __launch_bounds__(32 * KS) q8r_splitk_k(const char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
                                                       int nb, int n_in, int n_out, size_t row_bytes) {
    const int row = blockIdx.x, lane = threadIdx.x, wp = threadIdx.y;
    const char * r = w + (size_t) row * row_bytes;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) acc[j] = 0.0f;
    for (int t = wp * 32 + lane; t < 2 * nb; t += 32 * KS) {   // t = 16-value chunk: block t / 2, half t % 2
        const int b = t >> 1, h = t & 1;
        const uint4 q = *((const uint4 *) (r + 32 * b + 16 * h));
        const float d = __half2float(*((const half *) (r + 32 * nb + 2 * b)));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 * xp = (const float4 *) (x + (size_t) j * n_in + 32 * b + 16 * h);
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 xv = xp[c];
                s = fmaf((float) (int8_t) (qw[c]), xv.x, s);
                s = fmaf((float) (int8_t) (qw[c] >> 8), xv.y, s);
                s = fmaf((float) (int8_t) (qw[c] >> 16), xv.z, s);
                s = fmaf((float) (int8_t) (qw[c] >> 24), xv.w, s);
            }
            acc[j] = fmaf(d, s, acc[j]);
        }
    }
    __shared__ float part[KS][T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[wp][j] = v;
    }
    __syncthreads();
    if (wp == 0 && lane < T) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; ++k) v += part[k][lane];
        y[(size_t) lane * n_out + row] = v;
    }
}

// f16 rows of n_in (<= 512, % 8 == 0) values; RPW rows per warp, 8 warps per block
template <int T, int RPW>
__global__ void __launch_bounds__(256) f16_narrow_k(const half * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int n_in, int n_out) {
    extern __shared__ float xs[];   // [T][n_in]
    for (int i = threadIdx.x + 32 * threadIdx.y; i < T * n_in; i += 256) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x;
    const int r0 = (blockIdx.x * 8 + threadIdx.y) * RPW;
    const int nv = n_in / 8;   // uint4 (8 halves) per row
    float acc[RPW][T];
#pragma unroll
    for (int k = 0; k < RPW; ++k)
#pragma unroll
        for (int j = 0; j < T; ++j) acc[k][j] = 0.0f;
    for (int v0 = 0; v0 < nv; v0 += 32) {
        const int v = v0 + lane;
        uint4 q[RPW];
#pragma unroll
        for (int k = 0; k < RPW; ++k) q[k] = (v < nv && r0 + k < n_out) ? ((const uint4 *) (w + (size_t) (r0 + k) * n_in))[v] : make_uint4(0, 0, 0, 0);
        if (v >= nv) continue;
#pragma unroll
        for (int k = 0; k < RPW; ++k) {
            const half2 * h = (const half2 *) &q[k];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 f = __half22float2(h[c]);
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const float * xr = xs + j * n_in + 8 * v + 2 * c;
                    acc[k][j] = fmaf(f.x, xr[0], acc[k][j]);
                    acc[k][j] = fmaf(f.y, xr[1], acc[k][j]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < RPW; ++k)
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float s = acc[k][j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0 && r0 + k < n_out) y[(size_t) j * n_out + r0 + k] = s;
        }
}

// v2 (the one used): blocks of RB rows x one of KB slices of the row; the slice's activations go to shared memory once
// and serve the RB rows (the per-row kernels re-read all T x n_in activations per row: at T = 4 that is 13x the weight
// bytes); partial sums [KB][T][n_out] then one fixed-order reduce. Deterministic (no atomics).
template <int T, int RB, int KB>
__global__ void __launch_bounds__(32 * RB) q8r_tile_k(const char * __restrict__ w, const float * __restrict__ x, float * __restrict__ part,
                                                    int nb, int n_in, int n_out, size_t row_bytes) {
    extern __shared__ float xs[];   // [T][slice]
    const int kb = blockIdx.y, nbs = nb / KB, c0 = kb * nbs * 32, slice = nbs * 32;   // this block's 32-value blocks
    for (int i = threadIdx.x + 32 * threadIdx.y; i < T * slice; i += 32 * RB) { const int j = i / slice, k = i % slice; xs[i] = x[(size_t) j * n_in + c0 + k]; }
    __syncthreads();
    const int row = blockIdx.x * RB + threadIdx.y, lane = threadIdx.x;
    if (row >= n_out) return;
    const char * r = w + (size_t) row * row_bytes;
    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) acc[j] = 0.0f;
    // lane-interleaved: each pass a warp covers 128 consecutive values (4 per lane: one char4 of weights, one float4
    // of activations per column), so the shared-memory reads are conflict-free and the weight reads coalesced
    for (int k0 = 4 * lane; k0 < slice; k0 += 128) {
        const int b = kb * nbs + (k0 >> 5);
        const char4 q = *((const char4 *) (r + (size_t) kb * nbs * 32 + k0));
        const float d = __half2float(*((const half *) (r + 32 * nb + 2 * b)));
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 xv = *((const float4 *) (xs + j * slice + k0));
            float sm = (float) q.x * xv.x;
            sm = fmaf((float) q.y, xv.y, sm);
            sm = fmaf((float) q.z, xv.z, sm);
            sm = fmaf((float) q.w, xv.w, sm);
            acc[j] = fmaf(d, sm, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[((size_t) kb * T + j) * n_out + row] = v;
    }
}
template <int KB>
__global__ void reduce_parts_k(const float * __restrict__ part, float * __restrict__ y, int n) {   // n = T * n_out
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < KB; ++k) v += part[(size_t) k * n + i];
    y[i] = v;
}
constexpr int TILE_RB = 8, TILE_KB = 8;
inline size_t q8r_tile_scratch_bytes(int64_t n_out) { return (size_t) TILE_KB * 4 * n_out * 4; }
// part: scratch of q8r_tile_scratch_bytes(n_out)
inline bool q8r_tile(const void * w, const float * x, float * y, float * part, int T, int64_t n_in, int64_t n_out, cudaStream_t s) {
    const int nb = (int) (n_in / 32);
    if (T < 1 || T > 4 || n_in % 32 != 0 || nb % TILE_KB != 0) return false;
    const size_t rb = (size_t) nb * 34, sh = (size_t) T * (nb / TILE_KB) * 32 * 4;
    const dim3 grid((unsigned) ((n_out + TILE_RB - 1) / TILE_RB), TILE_KB), blk(32, TILE_RB);
    switch (T) {
        case 1: q8r_tile_k<1, TILE_RB, TILE_KB><<<grid, blk, sh, s>>>((const char *) w, x, part, nb, (int) n_in, (int) n_out, rb); break;
        case 2: q8r_tile_k<2, TILE_RB, TILE_KB><<<grid, blk, sh, s>>>((const char *) w, x, part, nb, (int) n_in, (int) n_out, rb); break;
        case 3: q8r_tile_k<3, TILE_RB, TILE_KB><<<grid, blk, sh, s>>>((const char *) w, x, part, nb, (int) n_in, (int) n_out, rb); break;
        default: q8r_tile_k<4, TILE_RB, TILE_KB><<<grid, blk, sh, s>>>((const char *) w, x, part, nb, (int) n_in, (int) n_out, rb); break;
    }
    const int n = T * (int) n_out;
    reduce_parts_k<TILE_KB><<<(n + 255) / 256, 256, 0, s>>>(part, y, n);
    return true;
}

constexpr int KS_DEFAULT = 8, RPW_DEFAULT = 4;

// launchers: false = shape / T not handled (the caller runs fast::matvec)
inline bool q8r_splitk(const void * w, const float * x, float * y, int T, int64_t n_in, int64_t n_out, cudaStream_t s) {
    if (T < 1 || T > 4 || n_in % 32 != 0) return false;
    const int nb = (int) (n_in / 32);
    const size_t rb = (size_t) nb * 34;
    const dim3 grid((unsigned) n_out), blk(32, KS_DEFAULT);
    switch (T) {
        case 1: q8r_splitk_k<1, KS_DEFAULT><<<grid, blk, 0, s>>>((const char *) w, x, y, nb, (int) n_in, (int) n_out, rb); break;
        case 2: q8r_splitk_k<2, KS_DEFAULT><<<grid, blk, 0, s>>>((const char *) w, x, y, nb, (int) n_in, (int) n_out, rb); break;
        case 3: q8r_splitk_k<3, KS_DEFAULT><<<grid, blk, 0, s>>>((const char *) w, x, y, nb, (int) n_in, (int) n_out, rb); break;
        default: q8r_splitk_k<4, KS_DEFAULT><<<grid, blk, 0, s>>>((const char *) w, x, y, nb, (int) n_in, (int) n_out, rb); break;
    }
    return true;
}
inline bool f16_narrow(const void * w, const float * x, float * y, int T, int64_t n_in, int64_t n_out, cudaStream_t s) {
    if (T < 1 || T > 4 || n_in % 8 != 0 || n_in > 512) return false;
    const unsigned rows_per_block = 8 * RPW_DEFAULT;
    const dim3 grid((unsigned) ((n_out + rows_per_block - 1) / rows_per_block)), blk(32, 8);
    const size_t sh = (size_t) T * n_in * 4;
    switch (T) {
        case 1: f16_narrow_k<1, RPW_DEFAULT><<<grid, blk, sh, s>>>((const half *) w, x, y, (int) n_in, (int) n_out); break;
        case 2: f16_narrow_k<2, RPW_DEFAULT><<<grid, blk, sh, s>>>((const half *) w, x, y, (int) n_in, (int) n_out); break;
        case 3: f16_narrow_k<3, RPW_DEFAULT><<<grid, blk, sh, s>>>((const half *) w, x, y, (int) n_in, (int) n_out); break;
        default: f16_narrow_k<4, RPW_DEFAULT><<<grid, blk, sh, s>>>((const half *) w, x, y, (int) n_in, (int) n_out); break;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------- q8n
// Narrow Q8_0 rows (hc up: n_in 320) kept as Q8_0 instead of the f16 copy fn_model::upload_raw makes: 1.1 bytes per
// weight instead of 2 (hc up 3.6 MB instead of 6.6 MB per matrix; ~300 MB less VRAM per GPU over 98 matrices).
// Row layout: [qs plane n_in bytes][d plane nb halves], stride q8n_row_bytes (16-byte multiple).
// Bits: the f16 copy holds __float2half(d * q) (the ggml Q8_0 dequant then f32_to_f16_k); d * q is exact in f32 (an
// fp16 times an int8), so __float2half(d * (float) q) here is the same half and every weight the same f32. The GEMV is
// float_gemv<half, T> (matvec_generic.cu) step for step: lane l takes k = 4l, 4l + 128, ... (4 consecutive weights),
// s = fma(w.x, x.x, s), .. y, z, w per column, then the xor warp tree 16, 8, 4, 2, 1; one warp per row. So y is the
// f16 path's y bit for bit at every T. SILU = 1 also applies hc_mix's silu_scale_k (x = silu(x * s)) to the staged
// activations (same expression, same translation unit flags), which drops that launch.
inline size_t q8n_row_bytes(int64_t n_in) { return (size_t) ((n_in + 2 * (n_in / 32) + 15) / 16) * 16; }
__global__ void q8n_pack_k(const char * __restrict__ raw, char * __restrict__ out, int nb, int n_out, size_t rb) {   // one thread per 32-value block
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) nb * n_out) return;
    const int64_t row = i / nb; const int b = (int) (i - row * nb);
    const char * s = raw + (row * nb + b) * 34;
    char * r = out + row * rb;
    r[32 * nb + 2 * b] = s[0]; r[32 * nb + 2 * b + 1] = s[1];
    for (int k = 0; k < 32; ++k) r[32 * b + k] = s[2 + k];
    if (b == 0) for (size_t k = (size_t) 34 * nb; k < rb; ++k) r[k] = 0;
}
static __device__ __forceinline__ float q8n_w(float d, int q) { return __half2float(__float2half(d * (float) q)); }
static __device__ __forceinline__ float q8n_silu(float v) { return v / (1.0f + expf(-v)); }   // = fn_model.cu silu
// DQ = 1: the same f16 weights from half math (2 weights per op, no quarter-rate I2F / F2F on sm_60): byte b ^ 0x80 under
// the 0x64 exponent byte is the half 1024 + (q + 128) exactly, minus 1152 gives q exactly (|q| <= 128); then
// __hmul2(q, d) = RN_f16(d * q), and d * q is exact in f32, so __float2half(d * (float) q) is that same half (round to
// nearest even both ways, the same overflow to inf and the same signed zero). The bench's memcmp against the f16 copy
// checks it on each GPU.
static __device__ __forceinline__ float4 q8n_w4(uint32_t u, half d) {
    const uint32_t v = u ^ 0x80808080u;
    const uint32_t lo = __byte_perm(v, 0x64646464u, 0x4140), hi = __byte_perm(v, 0x64646464u, 0x4342);
    const half2 bias = __float2half2_rn(1152.0f), d2 = __half2half2(d);
    const float2 a = __half22float2(__hmul2(__hsub2(*((const half2 *) &lo), bias), d2));
    const float2 b = __half22float2(__hmul2(__hsub2(*((const half2 *) &hi), bias), d2));
    return make_float4(a.x, a.y, b.x, b.y);
}
// RPW rows per warp, one after another (each row exactly float_gemv's order); NW warps per block share one staged x
template <int T, int NW, int RPW, bool SILU, int DQ>
__global__ void __launch_bounds__(32 * NW) q8n_gemv_k(const char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
                                                    int n_in, int n_out, size_t rb, float sc) {
    extern __shared__ float q8n_xs[];   // [T][n_in]
    for (int i = threadIdx.x + 32 * threadIdx.y; i < T * n_in; i += 32 * NW) q8n_xs[i] = SILU ? q8n_silu(x[i] * sc) : x[i];
    __syncthreads();
    const int lane = threadIdx.x, nb = n_in / 32;
    for (int rr = 0; rr < RPW; ++rr) {
        const int row = (blockIdx.x * NW + threadIdx.y) * RPW + rr;
        if (row >= n_out) return;
        const char * r = w + (size_t) row * rb;
        float acc[T];
#pragma unroll
        for (int j = 0; j < T; ++j) acc[j] = 0.0f;
        for (int k = 4 * lane; k < n_in; k += 128) {
            float4 wv;
            if constexpr (DQ == 1) {
                wv = q8n_w4(__ldg((const uint32_t *) (r + k)), __ldg((const half *) (r + 32 * nb + 2 * (k >> 5))));
            } else {
                const char4 q = __ldg((const char4 *) (r + k));
                const float d = __half2float(__ldg((const half *) (r + 32 * nb + 2 * (k >> 5))));
                wv = make_float4(q8n_w(d, q.x), q8n_w(d, q.y), q8n_w(d, q.z), q8n_w(d, q.w));
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float4 xv = *((const float4 *) (q8n_xs + j * n_in + k));
                float s = acc[j];
                s = fmaf(wv.x, xv.x, s);
                s = fmaf(wv.y, xv.y, s);
                s = fmaf(wv.z, xv.z, s);
                s = fmaf(wv.w, xv.w, s);
                acc[j] = s;
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
            if (lane == 0) y[(size_t) j * n_out + row] = v;
        }
    }
}
// the f32 weights of the f16 copy (T > 8: gemm_pk's dequant + cuBLAS path), y[row][k]
__global__ void q8n_to_f32_k(const char * __restrict__ w, float * __restrict__ out, int n_in, int n_out, size_t rb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_in * n_out) return;
    const int64_t row = i / n_in; const int k = (int) (i - row * n_in), nb = n_in / 32;
    const char * r = w + row * rb;
    out[i] = q8n_w(__half2float(*((const half *) (r + 32 * nb + 2 * (k >> 5)))), (int) (signed char) r[k]);
}
constexpr int Q8N_NW = 8;
inline bool q8n_ok(int64_t n_in) { return n_in % 32 == 0 && n_in <= 1024; }
inline void q8n_pack(const void * raw, void * out, int64_t n_in, int64_t n_out, cudaStream_t s) {
    const int nb = (int) (n_in / 32); const int64_t n = (int64_t) nb * n_out;
    q8n_pack_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const char *) raw, (char *) out, nb, (int) n_out, q8n_row_bytes(n_in));
}
inline void q8n_to_f32(const void * w, float * out, int64_t n_in, int64_t n_out, cudaStream_t s) {
    const int64_t n = n_in * n_out;
    q8n_to_f32_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const char *) w, out, (int) n_in, (int) n_out, q8n_row_bytes(n_in));
}
// knobs (read once): P100E_FN_HC_Q8N_DQ (1 = half-math dequant, default; 0 = float + __float2half), P100E_FN_HC_Q8N_RPW
// (rows per warp: 1, 2, 4, 8 default), P100E_FN_HC_Q8N_SILU (1 default = hc_mix folds silu_scale into the GEMV; 0 = its own
// launch). P100 hold 2, T = 4 up incl. silu: f16 path 34.1 us, q8n RPW 8 + fold 27.5. All give the same bits.
inline int q8n_env(const char * n, int dflt) { const char * e = getenv(n); return e && *e ? atoi(e) : dflt; }
inline bool q8n_silu_fold() { static const bool v = q8n_env("P100E_FN_HC_Q8N_SILU", 1) != 0; return v; }
// HFMA2 path (P100E_FN_HC_Q8N_HFMA2=1): stages x as half2 (2x less smem) and accumulates in Pascal's 2:1 native __hfma2
// with zero F2F inside the inner loop; widens to f32 once before the warp reduction.
template <int T, int NW, int RPW, bool SILU>
__global__ void __launch_bounds__(32 * NW) q8n_hfma2_k(const char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
                                                       int n_in, int n_out, size_t rb, float sc) {
    extern __shared__ half2 q8n_xh[];   // [T][n_in / 2]
    const int nh = n_in >> 1;
    for (int i = threadIdx.x + 32 * threadIdx.y; i < T * nh; i += 32 * NW) {
        const float a = x[2 * i], b = x[2 * i + 1];
        q8n_xh[i] = SILU ? __floats2half2_rn(q8n_silu(a * sc), q8n_silu(b * sc)) : __floats2half2_rn(a, b);
    }
    __syncthreads();
    const int lane = threadIdx.x, nb = n_in / 32;
    const half2 bias = __float2half2_rn(1152.0f);
    for (int rr = 0; rr < RPW; ++rr) {
        const int row = (blockIdx.x * NW + threadIdx.y) * RPW + rr;
        if (row >= n_out) return;
        const char * r = w + (size_t) row * rb;
        half2 acc[T];
#pragma unroll
        for (int j = 0; j < T; ++j) acc[j] = __float2half2_rn(0.0f);
        for (int k = 4 * lane; k < n_in; k += 128) {
            const uint32_t v = __ldg((const uint32_t *) (r + k)) ^ 0x80808080u;
            const half2 d2 = __half2half2(__ldg((const half *) (r + 32 * nb + 2 * (k >> 5))));
            const uint32_t lo = __byte_perm(v, 0x64646464u, 0x4140);
            const uint32_t hi = __byte_perm(v, 0x64646464u, 0x4342);
            const half2 w0 = __hmul2(__hsub2(*((const half2 *) &lo), bias), d2);
            const half2 w1 = __hmul2(__hsub2(*((const half2 *) &hi), bias), d2);
            const int kh = k >> 1;
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const half2 * xp = q8n_xh + j * nh + kh;
                acc[j] = __hfma2(w0, xp[0], acc[j]);
                acc[j] = __hfma2(w1, xp[1], acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float2 f = __half22float2(acc[j]);
            float v = f.x + f.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
            if (lane == 0) y[(size_t) j * n_out + row] = v;
        }
    }
}
template <int TT, int RPW>
inline void q8n_launch_r(const char * wc, const float * x, float * y, int n_in, int n_out, size_t rb, float silu_scale, int dq, cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + Q8N_NW * RPW - 1) / (Q8N_NW * RPW))), blk(32, Q8N_NW);
    static const bool hfma2 = q8n_env("P100E_FN_HC_Q8N_HFMA2", 0) != 0;
    if (hfma2) {
        const size_t sh = (size_t) TT * (n_in >> 1) * sizeof(half2);
        if (silu_scale > 0.0f) q8n_hfma2_k<TT, Q8N_NW, RPW, true><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, silu_scale);
        else                   q8n_hfma2_k<TT, Q8N_NW, RPW, false><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, 0.0f);
        return;
    }
    const size_t sh = (size_t) TT * n_in * 4;
    if (silu_scale > 0.0f) {
        if (dq) q8n_gemv_k<TT, Q8N_NW, RPW, true, 1><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, silu_scale);
        else    q8n_gemv_k<TT, Q8N_NW, RPW, true, 0><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, silu_scale);
    } else {
        if (dq) q8n_gemv_k<TT, Q8N_NW, RPW, false, 1><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, 0.0f);
        else    q8n_gemv_k<TT, Q8N_NW, RPW, false, 0><<<grid, blk, sh, s>>>(wc, x, y, n_in, n_out, rb, 0.0f);
    }
}
template <int TT>
inline void q8n_launch_t(const char * wc, const float * x, float * y, int n_in, int n_out, size_t rb, float silu_scale, cudaStream_t s) {
    static const int dq = q8n_env("P100E_FN_HC_Q8N_DQ", 1) != 0, rpw = q8n_env("P100E_FN_HC_Q8N_RPW", 8);
    switch (rpw) {
        case 1: q8n_launch_r<TT, 1>(wc, x, y, n_in, n_out, rb, silu_scale, dq, s); break;
        case 2: q8n_launch_r<TT, 2>(wc, x, y, n_in, n_out, rb, silu_scale, dq, s); break;
        case 8: q8n_launch_r<TT, 8>(wc, x, y, n_in, n_out, rb, silu_scale, dq, s); break;
        default: q8n_launch_r<TT, 4>(wc, x, y, n_in, n_out, rb, silu_scale, dq, s); break;
    }
}
// T = 1..8; silu_scale > 0: x = silu(x * silu_scale) first (hc_mix's silu_scale_k fused)
inline bool q8n_gemv(const void * w, const float * x, float * y, int T, int64_t n_in, int64_t n_out, float silu_scale, cudaStream_t s) {
    if (T < 1 || T > 8 || !q8n_ok(n_in)) return false;
    const size_t rb = q8n_row_bytes(n_in);
    const char * wc = (const char *) w;
    switch (T) {
        case 1: q8n_launch_t<1>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 2: q8n_launch_t<2>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 3: q8n_launch_t<3>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 4: q8n_launch_t<4>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 5: q8n_launch_t<5>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 6: q8n_launch_t<6>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        case 7: q8n_launch_t<7>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
        default: q8n_launch_t<8>(wc, x, y, (int) n_in, (int) n_out, rb, silu_scale, s); break;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------- f16s
// Narrow f16 rows (the f16 copy of hc up, n_in 320; PLE 160) with x staged in shared memory once per block of NW warps x
// RPW rows: float_gemv<half, T> (matvec_generic.cu) re-reads every column's activations per row warp (T = 4: 10240 rows x
// 5 KB = 51 MB of L1 traffic). Per row exactly float_gemv's order: lane l takes k = 4l, 4l + 128, .. (4 consecutive
// weights widened exactly to f32), s = fma(w, x, s) in x, y, z, w order per column, the xor tree 16..1, so the same bits.
// P100E_FN_HC_F16S=1 (fn_model::gemm_pk, T <= 8).
template <int T, int NW, int RPW>
__global__ void __launch_bounds__(32 * NW) f16s_gemv_k(const half * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
                                                     int n_in, int n_out) {
    extern __shared__ float f16s_xs[];   // [T][n_in]
    for (int i = threadIdx.x + 32 * threadIdx.y; i < T * n_in; i += 32 * NW) f16s_xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x;
    for (int rr = 0; rr < RPW; ++rr) {
        const int row = (blockIdx.x * NW + threadIdx.y) * RPW + rr;
        if (row >= n_out) return;
        const half * r = w + (size_t) row * n_in;
        float acc[T];
#pragma unroll
        for (int j = 0; j < T; ++j) acc[j] = 0.0f;
        for (int k = 4 * lane; k < n_in; k += 128) {
            const uint2 u = __ldg((const uint2 *) (r + k));
            const float2 a = __half22float2(*((const half2 *) &u.x)), b = __half22float2(*((const half2 *) &u.y));
            const float4 wv = make_float4(a.x, a.y, b.x, b.y);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float4 xv = *((const float4 *) (f16s_xs + j * n_in + k));
                float s = acc[j];
                s = fmaf(wv.x, xv.x, s);
                s = fmaf(wv.y, xv.y, s);
                s = fmaf(wv.z, xv.z, s);
                s = fmaf(wv.w, xv.w, s);
                acc[j] = s;
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
            if (lane == 0) y[(size_t) j * n_out + row] = v;
        }
    }
}
// f16 rows of n_in (% 4, <= 1024, 8-byte aligned), T = 1..8; P100E_FN_HC_F16S_RPW rows per warp (default 4)
inline bool f16s_gemv(const void * w, const float * x, float * y, int T, int64_t n_in, int64_t n_out, cudaStream_t s) {
    if (T < 1 || T > 8 || n_in % 4 != 0 || n_in > 1024 || ((uintptr_t) w) % 8 != 0) return false;
    static const int rpw = q8n_env("P100E_FN_HC_F16S_RPW", 4);
    const int R = rpw == 1 || rpw == 2 || rpw == 8 ? rpw : 4;
    const dim3 grid((unsigned) ((n_out + 8 * R - 1) / (8 * R))), blk(32, 8);
    const size_t sh = (size_t) T * n_in * 4;
    const half * wh = (const half *) w;
#define F16S_L(TT, RR) f16s_gemv_k<TT, 8, RR><<<grid, blk, sh, s>>>(wh, x, y, (int) n_in, (int) n_out)
#define F16S_T(TT) case TT: if (R == 1) F16S_L(TT, 1); else if (R == 2) F16S_L(TT, 2); else if (R == 8) F16S_L(TT, 8); else F16S_L(TT, 4); break;
    switch (T) { F16S_T(1) F16S_T(2) F16S_T(3) F16S_T(4) F16S_T(5) F16S_T(6) F16S_T(7) F16S_T(8) }
#undef F16S_T
#undef F16S_L
    return true;
}

// ------------------------------------------------------------------------------------------------- hc_mix tail
// hc_mixed_k + dot_rows_k (fn_model.cu) as one launch of 1024-thread blocks: blocks x < nbm do hc_mixed_k's elements
// i = 1024 x + tid (per-element, so the block size does not matter), blocks x >= nbm are dot_rows_k's (s = x - nbm, t)
// blocks with the same 1024 threads, the same strided loop and the same block tree. Same source expressions (the
// helpers below are copies of fn_model.cu's sigm / warp_sum / block_sum), compiled in the same translation unit: the
// same bits. P100E_FN_HC_TAIL=1.
static __device__ __forceinline__ float tail_sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
static __device__ __forceinline__ float tail_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ float tail_block_sum(float v) {
    __shared__ float sh[32];
    v = tail_warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) v = tail_warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
__global__ void __launch_bounds__(1024) hc_tail_k(const float * xn, const float * gate, float * mixed, const float * w, float * inject,
                                                 int E, int HC, int nbm) {
    const int t = blockIdx.y;
    if ((int) blockIdx.x < nbm) {   // = hc_mixed_k
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= E) return;
        const int64_t base = (int64_t) t * HC * E;
        float acc = 0.0f;
        for (int s = 0; s < HC; ++s) acc += xn[base + (int64_t) s * E + i] * tail_sigm(gate[base + (int64_t) s * E + i]);
        mixed[(int64_t) t * E + i] = acc * (1.0f / (float) HC);
        return;
    }
    const int s = blockIdx.x - nbm, n = HC * E;   // = dot_rows_k (gridDim.x there = HC)
    const float * wr = w + (int64_t) s * n;
    const float * xr = xn + (int64_t) t * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += wr[i] * xr[i];
    acc = tail_block_sum(acc);
    if (threadIdx.x == 0) inject[(int64_t) t * HC + s] = acc;
}
inline void hc_tail(const float * xn, const float * gate, float * mixed, const float * inject_w, float * inject, int T, int E, int HC, cudaStream_t s) {
    const int nbm = (E + 1023) / 1024;
    hc_tail_k<<<dim3((unsigned) (nbm + (inject_w ? HC : 0)), (unsigned) T), 1024, 0, s>>>(xn, gate, mixed, inject_w, inject, E, HC, nbm);
}

} // namespace p100e::fnhc
