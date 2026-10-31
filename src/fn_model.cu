// Qwen3.8-Flash-Next (qwen4exp) forward on 2 x P100: see fn_model.h. v0 = correctness build:
// batched over T rows (T = 1 decode, T <= FN_MAX_T prefill chunk), dense weights replicated per GPU, experts split by id.
#include <array>
#include <functional>
#include "fn_model.h"
#include "fn_dflash2.h"
#include "fn_cpu_pool.h"
#include "ram_guard.h"
#include "vram_guard.h"
#include "fn_rexp.h"
#include "fn_hc_kernels.cuh"
#include <cuda_fp16.h>
#include "kernels.cuh"
#include "fn_qsa.cuh"
#include "fn_ar.cuh"
#include <sys/stat.h>   // P100E_FN_AR_CTL (stat)
#include "fast/gemm.cuh"
#include "fast/ssm.cuh"
#include "fast/a16q.cuh"
#include "fast/matvec_internal.cuh"
#include "../third_party/ggml/convert.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
// PrefetchVirtualMemory (kernel32, Windows 8+) without <windows.h> (it defines `small`, a method name here)
extern "C" {
typedef struct _WIN32_MEMORY_RANGE_ENTRY { void * VirtualAddress; size_t NumberOfBytes; } WIN32_MEMORY_RANGE_ENTRY;
__declspec(dllimport) int __stdcall PrefetchVirtualMemory(void * hProcess, size_t NumberOfEntries, WIN32_MEMORY_RANGE_ENTRY * VirtualAddresses, unsigned long Flags);
__declspec(dllimport) void * __stdcall GetCurrentProcess(void);
typedef struct MSX_ { unsigned long dwLength, dwMemoryLoad; unsigned long long ullTotalPhys, ullAvailPhys, ullTotalPageFile, ullAvailPageFile,
                      ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual; } MSX_;   // MEMORYSTATUSEX (fn pipe byte plan)
__declspec(dllimport) int __stdcall GlobalMemoryStatusEx(MSX_ * lpBuffer);
__declspec(dllimport) unsigned long __stdcall GetModuleFileNameA(void * hModule, char * lpFilename, unsigned long nSize);   // default draft vocab
}
#else
#include <sys/mman.h>   // madvise (PLE row readahead, P100E_FN_PLE_ASYNC)
#include <unistd.h>
#endif
#include "pdl/pdl_link.h"   // net_transport
#include <climits>
#include <numeric>
#include <queue>
#include <tuple>
#include <stdexcept>

namespace p100e {

struct fn_model_expert_set_alloc_tag;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS error ") + std::to_string((int) e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

static std::string bn(int il, const char * suffix) { return "blk." + std::to_string(il) + "." + suffix; }

// ---------------------------------------------------------------------------------------------------------------------
// glue kernels (f32, exact forms of the llama.cpp reference ops; namespace fnk)
namespace fnk {

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ float block_sum(float v) {
    __shared__ float sh[32];
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
static __device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
static __device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

// y[row] = rmsnorm(x[row]) * w[row % nw_rows] : per-row weights (the hyper-connection grouped norm: HC rows of E, gamma [HC][E])
__global__ void rmsnorm_rows_k(const float * x, const float * w, float * y, int ncols, int nw_rows, float eps) {
    const int64_t off = (int64_t) blockIdx.x * ncols;
    const float * wr = w + (int64_t) (blockIdx.x % nw_rows) * ncols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) ss += x[off + i] * x[off + i];
    ss = block_sum(ss);
    const float sc = rsqrtf(ss / ncols + eps);
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) y[off + i] = x[off + i] * sc * wr[i];
}
// MTP block input: out[(t, c)][0..E) = e[t], out[(t, c)][E..2E) = h[(t, c)]  (concat(enorm(embed), hnorm(h)) per hc stream)
__global__ void mtp_concat_k(const float * e, const float * h, float * out, int E, int HC) {
    const int row = blockIdx.y, t = row / HC;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) out[(size_t) row * 2 * E + i] = e[(size_t) t * E + i];
    else if (i < 2 * E) out[(size_t) row * 2 * E + i] = h[(size_t) row * E + (i - E)];
}
// greedy pick of logit rows on the GPU (P100E_FN_GPU_ARGMAX=1): the first index of the largest value of each row, the
// host loop's rule (strict >, ties to the lower index; an all -inf row gives 0). Block (b, row) scans a chunk of the row
// -> (pm, pi)[row][b]; amax_final_k: one warp per row merges the AMAX_NB partials -> out[row]
constexpr int AMAX_NB = 32;
static __device__ __forceinline__ void amax_merge(float & m, int & i, float om, int oi) {
    if (om > m || (om == m && oi < i)) { m = om; i = oi; }
}
__global__ void __launch_bounds__(256) amax_part_k(const float * __restrict__ l, int n, int chunk, float * __restrict__ pm, int * __restrict__ pi) {
    const float * x = l + (size_t) blockIdx.y * n;
    float m = -INFINITY;
    int bi = INT_MAX;
    const int b0 = blockIdx.x * chunk, b1 = min(n, b0 + chunk);
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) { const float v = x[i]; if (v > m) { m = v; bi = i; } }   // i rises per thread
    for (int o = 16; o > 0; o >>= 1) amax_merge(m, bi, __shfl_xor_sync(0xffffffff, m, o), __shfl_xor_sync(0xffffffff, bi, o));
    __shared__ float sm[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm[wid] = m; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        m = lane < (int) (blockDim.x >> 5) ? sm[lane] : -INFINITY;
        bi = lane < (int) (blockDim.x >> 5) ? si[lane] : INT_MAX;
        for (int o = 16; o > 0; o >>= 1) amax_merge(m, bi, __shfl_xor_sync(0xffffffff, m, o), __shfl_xor_sync(0xffffffff, bi, o));
        if (lane == 0) { pm[(size_t) blockIdx.y * AMAX_NB + blockIdx.x] = m; pi[(size_t) blockIdx.y * AMAX_NB + blockIdx.x] = bi; }
    }
}
__global__ void amax_final_k(const float * __restrict__ pm, const int * __restrict__ pi, int nb, int32_t * __restrict__ out) {
    float m = -INFINITY;
    int bi = INT_MAX;
    for (int j = threadIdx.x; j < nb; j += 32) amax_merge(m, bi, pm[(size_t) blockIdx.x * AMAX_NB + j], pi[(size_t) blockIdx.x * AMAX_NB + j]);
    for (int o = 16; o > 0; o >>= 1) amax_merge(m, bi, __shfl_xor_sync(0xffffffff, m, o), __shfl_xor_sync(0xffffffff, bi, o));
    if (threadIdx.x == 0) out[blockIdx.x] = bi == INT_MAX ? 0 : bi;
}
// top-1 probability of row 0 (P100E_FN_MTP_TAU): p = 1 / sum_i exp(l[i] - l[top]), top = idx[0] from
// amax_final_k; one block of 1024 threads, fixed summation order (strided per thread, then the block tree). Only the
// draft length reads it, never a token.
__global__ void __launch_bounds__(1024) pmax_k(const float * __restrict__ l, int n, const int32_t * __restrict__ idx, float * __restrict__ p) {
    const float m = l[idx[0]];
    float z = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) z += __expf(l[i] - m);
    z = block_sum(z);
    if (threadIdx.x == 0) p[0] = 1.0f / z;
}
// rmsnorm(x) * w * sigmoid(z) per row (delta-net output gate, Flash-Next: sigmoid, the 27B: silu)
__global__ void rmsnorm_sig_gated_k(const float * x, const float * w, const float * z, float * y, int ncols, float eps) {
    const int64_t off = (int64_t) blockIdx.x * ncols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) ss += x[off + i] * x[off + i];
    ss = block_sum(ss);
    const float sc = rsqrtf(ss / ncols + eps);
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) y[off + i] = x[off + i] * sc * w[i] * sigm(z[off + i]);
}
// Fused sigmoid_mul(x, g) -> a16 quantize directly into qbuf (bit-identical to k::sigmoid_mul + fast::matvec_quantize)
__global__ void sigmoid_mul_a16_k(const float * __restrict__ x, const float * __restrict__ g,
                                  void * __restrict__ qbuf, int T, int n_in) {
    const int ng = n_in / 32;
    const int t = blockIdx.y;
    const int g_idx = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int l = threadIdx.x & 7;
    const bool valid = g_idx < ng;
    float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        const size_t off = (size_t) t * n_in + (size_t) g_idx * 32 + l * 4;
        const float4 xv = reinterpret_cast<const float4 *>(x + off)[0];
        const float4 gv = reinterpret_cast<const float4 *>(g + off)[0];
        v4.x = xv.x * (1.0f / (1.0f + expf(-gv.x)));
        v4.y = xv.y * (1.0f / (1.0f + expf(-gv.y)));
        v4.z = xv.z * (1.0f / (1.0f + expf(-gv.z)));
        v4.w = xv.w * (1.0f / (1.0f + expf(-gv.w)));
    }
    fast::a16_quant8(v4,
                     valid ? fast::a16_qs(qbuf, t, g_idx, ng) : nullptr,
                     valid ? fast::a16_ads(qbuf, t, g_idx, ng, T) : nullptr,
                     valid);
}
// lo = silu(lo * s)
__global__ void silu_scale_k(float * x, float s, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] * s);
}
// hc_mix tail: mixed[t][i] = (((g0 + g1) + g2) + g3) * (1/HC), g_s = xn[t][s][i] * sigmoid(gate[t][s][i])
__global__ void hc_mixed_k(const float * xn, const float * gate, float * mixed, int E, int HC) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const int64_t base = (int64_t) t * HC * E;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) acc += xn[base + (int64_t) s * E + i] * sigm(gate[base + (int64_t) s * E + i]);
    mixed[(int64_t) t * E + i] = acc * (1.0f / (float) HC);
}
// inject[t][s] = sum_j w[s][j] * xn[t][j]  (w [HC][HC*E] f32, xn [T][HC*E])
__global__ void dot_rows_k(const float * w, const float * xn, float * out, int n) {
    const int s = blockIdx.x, t = blockIdx.y;
    const float * wr = w + (int64_t) s * n;
    const float * xr = xn + (int64_t) t * n;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) acc += wr[i] * xr[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) out[(int64_t) t * gridDim.x + s] = acc;
}
// res[t][s][i] += out[t][i] * (2 * sigmoid(inject[t][s] / HC))
__global__ void hc_combine_k(float * res, const float * out, const float * inject, int E, int HC) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const float o = out[(int64_t) t * E + i];
    for (int s = 0; s < HC; ++s) {
        const float w = 2.0f * sigm(inject[(int64_t) t * HC + s] * (1.0f / (float) HC));
        res[((int64_t) t * HC + s) * E + i] += o * w;
    }
}
// res[t][s][i] = x[t][i] for every stream (hc_init)
__global__ void hc_init_k(const float * x, float * res, int E, int HC) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    for (int s = 0; s < HC; ++s) res[((int64_t) t * HC + s) * E + i] = x[(int64_t) t * E + i];
}
// y[t][i] += a[t] * x[t][i]  (MoE weighted accumulate; a = per-row weight)
__global__ void axpy_rows_k(float * y, const float * x, const float * a, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[(int64_t) t * n + i] += a[t] * x[(int64_t) t * n + i];
}
// y[t][i] += x[t][i] * sigmoid(g[t])  (shared expert gate)
__global__ void add_sig_rows_k(float * y, const float * x, const float * g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[(int64_t) t * n + i] += x[(int64_t) t * n + i] * sigm(g[t]);
}
// gather rows: dst[j] = src[idx[j]]  (n floats per row)
__global__ void gather_rows_k(const float * src, const int32_t * idx, float * dst, int n) {
    const int j = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(int64_t) j * n + i] = src[(int64_t) idx[j] * n + i];
}
// scatter-add weighted rows: dst[idx[j]] += w[j] * src[j]  (rows of one expert's outputs back to their tokens; the token rows
// of one launch are distinct, so no atomics are needed)
__global__ void scatter_add_rows_k(float * dst, const float * src, const int32_t * idx, const float * w, int n) {
    const int j = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(int64_t) idx[j] * n + i] += w[j] * src[(int64_t) j * n + i];
}
// MoE router: block t = token t, 512 threads = experts: p = softmax(logits), top-K by p (ties: lower id), w = p / sum(top-K
// p) * scale. Same selection rule as the host version (stable sort by p descending); argmax K times with (p, -id) order.
template <int NE>
__global__ void __launch_bounds__(NE) route_k(const float * logits, int32_t * ids, float * wts, int K, float scale) {
    __shared__ float sp[NE];
    __shared__ float red[32];
    __shared__ int   redi[32];
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
    float v = logits[(size_t) t * NE + e];
    // max
    float m = v;
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) { m = lane < NE / 32 ? red[lane] : -INFINITY; for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); if (lane == 0) red[0] = m; }
    __syncthreads();
    const float mx = red[0];
    __syncthreads();
    float pe = expf(v - mx);
    float su = pe;
    for (int o = 16; o; o >>= 1) su += __shfl_xor_sync(0xffffffffu, su, o);
    if (lane == 0) red[warp] = su;
    __syncthreads();
    if (warp == 0) { su = lane < NE / 32 ? red[lane] : 0.0f; for (int o = 16; o; o >>= 1) su += __shfl_xor_sync(0xffffffffu, su, o); if (lane == 0) red[0] = su; }
    __syncthreads();
    pe /= red[0];
    sp[e] = pe;
    __syncthreads();
    float ws = 0.0f;
    for (int k = 0; k < K; ++k) {
        // argmax of sp with ties to the lower id: warp reduce then block reduce
        float bv = sp[e]; int bi = e;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { red[warp] = bv; redi[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = lane < NE / 32 ? red[lane] : -INFINITY; bi = lane < NE / 32 ? redi[lane] : 0x7fffffff;
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { red[0] = bv; redi[0] = bi; }
        }
        __syncthreads();
        const int sel = redi[0]; const float selp = red[0];
        if (e == 0) { ids[(size_t) t * K + k] = sel; wts[(size_t) t * K + k] = selp; }
        ws += selp;
        if (e == sel) sp[e] = -1.0f;   // taken
        __syncthreads();
    }
    if (e < K) { float w = wts[(size_t) t * K + e] / ws; if (scale != 0.0f) w *= scale; wts[(size_t) t * K + e] = w; }
}
// causal softmax over score rows: s[t][j] (ld = n), valid j <= p0 + t, scaled by `scale`; invalid -> 0
__global__ void causal_softmax_k(float * s, int n, int p0, float scale) {
    const int t = blockIdx.x;
    float * row = s + (size_t) t * n;
    const int nv = p0 + t + 1;
    __shared__ float red[32];
    float m = -INFINITY;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) m = fmaxf(m, row[j] * scale);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) { m = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY; for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); if (threadIdx.x == 0) red[0] = m; }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) { const float e = expf(row[j] * scale - m); row[j] = e; sum += e; }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) { sum = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f; for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o); if (threadIdx.x == 0) red[0] = sum; }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] = j < nv ? row[j] * inv : 0.0f;
}
__global__ void f32_to_f16_k(const float * src, half * dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
// combine the K gathered rows of token t (rowof[t][k] = row r or -1): out[t] = sum_k w[r] * src[r], fixed k order
__global__ void combine_rows_k(float * out, const float * src, const int32_t * rowof, const float * w, int n, int K) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int r = rowof[t * K + k];
        if (r >= 0) acc = __fmaf_rn(w[r], src[(int64_t) r * n + i], acc);
    }
    out[(int64_t) t * n + i] = acc;
}
// PLE gate: g[t][s] = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))), d = (sum_i key[t][s][i] * query[t][s][i]) / sqrt(E)
__global__ void ple_gate_k(const float * key, const float * query, float * g, int E) {
    const int s = blockIdx.x, t = blockIdx.y;
    const int64_t off = ((int64_t) t * gridDim.x + s) * E;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) acc += key[off + i] * query[off + i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        const float d = acc * rsqrtf((float) E);
        const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
        const float sg = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
        g[(int64_t) t * gridDim.x + s] = sigm(sg * mag);
    }
}
// gated[t][s][i] = value[t][i] * g[t][s]
__global__ void ple_gated_k(const float * value, const float * g, float * gated, int E, int HC) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    for (int s = 0; s < HC; ++s) gated[((int64_t) t * HC + s) * E + i] = value[(int64_t) t * E + i] * g[(int64_t) t * HC + s];
}
// PLE dilated depthwise conv over tokens for one token row t (in order; the history holds the previous hist rows,
// oldest first, and this row's normalized vector is appended before the taps are read):
//   conv_out[t][c] = silu( sum_k w[c*K + k] * X[(t + hist) - (K-1-k)*dil][c] ), then res[t][c] += gated[t][c] + conv_out[t][c]
// X = hist rows followed by the T normalized rows (xall [hist + T][n]); the caller shifts the history afterwards.
__global__ void ple_conv_k(const float * xall, const float * w, const float * gated, float * res, int n, int hist, int K, int dil, int T) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int row = t + hist - (K - 1 - k) * dil;
        acc += w[(int64_t) c * K + k] * xall[(int64_t) row * n + c];
    }
    const float o = silu(acc);
    res[(int64_t) t * n + c] += gated[(int64_t) t * n + c] + o;
}

} // namespace fnk

static bool pred_stats_on() { static const bool on = getenv("P100E_FN_PRED_STATS") && atoi(getenv("P100E_FN_PRED_STATS")) != 0; return on; }
static unsigned nb256(int64_t n) { return (unsigned) ((n + 255) / 256); }
static int nthreads_for(int ncols) { return ncols >= 1024 ? 1024 : ((ncols + 31) / 32) * 32; }

static void dequant_f32(uint32_t type, const void * src, float * dst, int64_t n, cudaStream_t s) {
    if (type == GGML_TYPE_F32) { CK(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, s)); return; }
    to_fp32_cuda_t f = ggml_get_to_fp32_cuda((ggml_type) type);
    if (!f) throw std::runtime_error(std::string("no dequant for type ") + get_type_info(type).name);
    f(src, dst, n, s);
}

// ---------------------------------------------------------------------------------------------------------------------
// ---- CPU expert pool state (P100E_FN_CPU=1, fn_cpu_pool.h) -----------------------------------------------------------
static_assert(FNCPU_Q4R == fast::LAYOUT_Q4R && FNCPU_Q4KR == fast::LAYOUT_Q4KR && FNCPU_IQ2SR == fast::LAYOUT_IQ2SR && FNCPU_Q20 == fast::LAYOUT_Q20 &&
              FNCPU_IQ2XXSR == fast::LAYOUT_IQ2XXSR && FNCPU_IQ2XSR == fast::LAYOUT_IQ2XSR && FNCPU_IQ3XXSR == fast::LAYOUT_IQ3XXSR &&
              FNCPU_IQ3SR == fast::LAYOUT_IQ3SR && FNCPU_IQ4NL == fast::LAYOUT_IQ4NL && FNCPU_Q8R == fast::LAYOUT_Q8R &&
              FNCPU_Q6R2 == fast::LAYOUT_Q6R2 && FNCPU_Q6R3 == fast::LAYOUT_Q6R3 && FNCPU_Q5KR == fast::LAYOUT_Q5KR &&
              FNCPU_IQ4XS == fast::LAYOUT_IQ4XS,
              "fn_cpu_pool layout ids");
struct fn_model::cpu_moe {
    std::unique_ptr<fn_cpu_pool> pool;
    int maxrows = 8;          // P100E_FN_CPU_MAXROWS: host experts with more routed rows than this stay on the PCIe path
    int cpu_cap = 0;          // P100E_FN_CPU_CAP: max CPU experts per layer across ranks (0 = unlimited; overflow -> GPU PCIe)
    float pcie = 0.0f;        // P100E_FN_CPU_PCIE: share of the CPU-eligible experts (the most-routed ones) still staged over PCIe
    bool pcie_auto = false;   // P100E_FN_CPU_PCIE=auto: the share follows the measured PCIe and CPU speeds (at most 3 changes)
    double bp = 0.0, exp_bytes = 0.0, sum_t = 0.0;   // pinned upload bytes / s, bytes of one expert, pool seconds
    int64_t sum_n = 0, last_exp = 0; int changes = 0;
    void tune() {
        if (!pcie_auto || changes >= 3 || bp <= 0.0 || exp_bytes <= 0.0) return;
        sum_t += pool->job_seconds(); sum_n += last_exp;
        if (sum_n < 2048) return;
        // FreeToken's balance: q / m = B_P / B_H = (seconds per expert on the CPU) / (seconds per expert over PCIe)
        const double s = std::min(0.6, std::round((sum_t / (double) sum_n) * bp / exp_bytes / 0.05) * 0.05);
        sum_t = 0.0; sum_n = 0;
        if (std::fabs(s - pcie) < 0.04) return;
        printf("fn_model: PCIe share %.2f -> %.2f\n", pcie, s);
        pcie = (float) s; ++changes;
    }
    bool stats = false;       // P100E_FN_CPU_STATS=1 (or verbose): totals at exit
    bool decode_on = false;   // P100E_FN_CPU=1: the decode / small-chunk path above (unset: only the prompt share below)
    // ---- prompt share (P100E_FN_CPU_PREFILL): in a prefetched prompt chunk the rarest host
    // experts of the layer are left out of the arena copy (prefetch_layer -> cpu_pf_plan) and their routed rows are
    // computed by the pool while the GPU runs the rest. The share balances the pool's predicted time against the PCIe
    // time of the experts still copied.
    int pf_limit = 0;         // chunks of at most this many rows (0 = off)
    float pf_share = -1.0f;   // P100E_FN_CPU_PREFILL_SHARE: a fixed share of the candidates (rarest first); < 0 = auto
    double ce = 0.0, cr = 0.0;   // calibrated pool seconds per expert and per routed row (cpu_calibrate)
    double ks = 1.0;          // measured / predicted pool time of prompt jobs (decayed mean)
    int64_t bp_n = 0;         // arena copies timed (bp follows them; before the first, bp is the probe's)
    // feedback on the auto budget (pool time <= beta x PCIe time): the GPU went idle waiting for the pool -> smaller;
    // the GPU waited for an arena copy -> larger
    double beta = 1.0;
    bool feedback = false;    // P100E_FN_CPU_PREFILL_FEEDBACK=1 (off: beta stays 1, the counters are still kept)
    int64_t n_idle = 0, n_stall = 0, n_fb_jobs = 0, n_fb_fills = 0;
    std::vector<std::vector<float>> fq; std::vector<float> fq_t;   // [il][e] routed prompt rows, [il] prompt tokens (decayed)
    int pf_chunk = 0, pf_rows = 0, pf_jobs = 1;   // the prompt's chunk rows; rows one arena fill serves; pool jobs per fill
    bool pf_job = false; double pf_pred0 = 0.0;   // this layer's pool job is a prompt-share job; its unscaled prediction
    int64_t pf_fills = 0, pf_skip_n = 0, pf_cpu_exp = 0, pf_cpu_rows = 0, pf_staged = 0, pf_jobs_n = 0;
    double pf_skip_bytes = 0.0, pf_t_cpu = 0.0, pf_t_wait = 0.0, pf_t_pred = 0.0;
    float * x = nullptr;      // pinned [max_t][E]: rank 0's FFN input rows (route() copies them)
    struct rank {
        std::vector<char> pf_skip[2];      // [NEXP] host experts left out of arena k's copy (prompt share)
        int pf_nskip[2] = {0, 0};
        double bp = 0.0; int64_t bp_n = 0;   // per-rank pinned upload bytes / s (heterogeneous PCIe, e.g. P100 x4 + 3070 x16)
        cudaEvent_t pt0[2] = {}, pt1[2] = {}; bool pt_rec[2] = {}; double pt_bytes[2] = {};   // timed arena copies (PCIe speed)
        cudaEvent_t pn[2] = {}; bool pn_rec[2] = {};   // the compute stream first needs arena k (ffn_grouped): PCIe stall = pt1 - pn
        cudaEvent_t fe = nullptr;                      // the GPU part of a prompt-share FFN is done (cpu_finish: did the GPU go idle?)
        std::vector<char> is_cpu;          // [NEXP] this layer's CPU experts of this rank
        float * y[2] = {}; size_t ycap[2] = {};   // pinned CPU output rows [rows][E] (two sets, alternate layers)
        cudaEvent_t ev[2] = {};            // the H2D that read y[k] is done
        bool ev_rec[2] = {};
        int nrows = 0;                     // CPU rows this layer
        const float * cur = nullptr; float * out = nullptr; int nrg = 0, nr = 0;   // deferred combine (ffn_grouped's row counts)
    };
    std::vector<rank> rk;
    int flip = 0;
    bool layer_on = false;
    std::vector<int32_t> tok;   // routed rows' tokens of every job
    std::vector<fn_cpu_job> jobs;
    int64_t n_layers = 0, n_exp = 0, n_rows = 0, n_gpu_host = 0;
    double t_wait = 0.0;
    std::vector<int> devs;
    ~cpu_moe();
};
// remote expert tier state (the code is at the end of this file)
struct fn_model::rexp_moe {
    rexp_sock k;
    std::vector<int> li_of;                 // [NL_] served layer index (-1 = not served)
    std::vector<std::vector<char>> held;    // [NL_][NEXP] node 1 holds the expert
    std::vector<std::vector<int>> want;     // [NL_] the list sent (best first)
    std::vector<int> caps;                  // node 1's slots per layer per GPU
    std::vector<std::string> gpu_names;
    float * x = nullptr;                    // pinned [max_t][E]: rank 0's FFN input rows (route() copies them)
    float * y[2] = {}; size_t ycap[2] = {}; // pinned reply rows (two sets, alternate layers)
    float * ones = nullptr;                 // pinned [max_pairs] 1.0f (sum mode weights)
    std::vector<char> sendbuf;
    struct rank { std::vector<char> is_rem; int nrows = 0, off = 0; const float * cur = nullptr; float * out = nullptr; int nrg = 0, nr = 0, nr2 = 0;
                  cudaEvent_t ev[2] = {}; bool ev_rec[2] = {}; };
    std::vector<rank> rk;
    std::vector<int> pair_tok;              // this layer's pairs: token row of each (rank by rank, expert ascending)
    std::vector<int> tok_x;                 // token -> x row (-1)
    int nx = 0, npairs = 0, flip = 0;
    bool layer_on = false, sum = false;
    uint64_t seq = 0;
    int timeout_ms = 120000;
    std::vector<int> devs;
    // stats
    int64_t n_req = 0, n_pairs = 0, n_rows_routed = 0, bytes_out = 0, bytes_in = 0;
    double t_wait = 0, t_wait_max = 0;
    std::map<int, std::pair<int64_t, int64_t>> by_T;   // forward rows -> (requests, pairs)
    struct hit { int64_t fwd = 0, local = 0, remote = 0, miss = 0; };
    std::map<int, hit> hits_T;              // forward rows -> routed rows resident here / on node 1 / neither (host path)
    // node 1's set follows the routing counts (adaptive files): swaps in flight, stats
    std::vector<std::vector<char>> pending; // [NL_][NEXP] a swap to this expert was sent, not landed yet
    std::vector<std::vector<char>> swap_ok; // [NL_][NEXP] held on a GPU of node 1 that takes swaps
    std::vector<int> il_of;                 // served layer index -> il
    bool adapt = false;
    int adapt_max = 4, adapt_cap = 96;      // swaps per layer / per adapt step (P100E_FN_REXP_ADAPT_MAX / _CAP)
    int64_t swaps_sent = 0, swaps_landed = 0;
    bool early_shared = true;               // P100E_FN_REXP_EARLY_SHARED=0: the shared expert after the reply
    int min_pairs = 0;                      // P100E_FN_REXP_MIN_PAIRS: layers with fewer remote pairs skip node 1
    int64_t n_skipped = 0;
    bool half = false;                      // P100E_FN_REXP_HALF=1 (sum mode): f16 reply rows
    std::vector<__half> hbuf;
    double t_send = 0, t_hdr = 0, t_body = 0;   // ms: request send, wait for the reply header, reply payload
    ~rexp_moe();
};

// VRAM lending (P100E_FN_LEND, fn_model.h): slots are fixed-size pieces of the two prefetch arenas (the largest host
// record of the rank's layers), numbered arena 0 first. A slot is assigned (s_il / s_e) when its copy is queued on the
// lending stream; it joins slot_of (the map ffn_grouped reads) only when the copy group's event has completed, and
// leaves slot_of before any overwrite.
struct fn_model::lend_state {
    struct grp { cudaEvent_t ev = nullptr; std::vector<int> slots; int64_t w = 0; int extra = 0; };   // w, extra: P100E_FN_ADAPT_LAG
    struct rk {
        size_t sb = 0; int n0 = 0, n = 0;                // slot bytes, slots in arena 0, slots in both
        std::vector<std::vector<int>> slot_of;          // [il][e] -> ready lent slot, -1 = none
        std::vector<int> s_il, s_e;                      // slot -> layer / expert (-1 = free)
        std::vector<grp> pend;                           // queued copy groups not yet seen complete
        std::vector<cudaEvent_t> pool;                   // spare events
        cudaStream_t ls = nullptr;                       // lending copies (lowest priority)
        cudaEvent_t ev_s = nullptr, ev_cs = nullptr, ev_ls = nullptr;
        bool filled = false;                             // slots handed out since the last reclaim
        std::vector<std::vector<float>> cnt;             // [il][e] decode rows routed (layers without adaptive counts), decayed
        int since = 0;                                   // decode forwards since the last refresh (P100E_FN_ADAPT=0)
        int64_t fills = 0, reclaims = 0, copies = 0, swaps = 0, rows_lent = 0, rows_miss = 0;
        std::vector<char> s_pend;                        // slot has a queued lending copy (fill / refresh) not yet seen landed
        std::vector<std::pair<float, int>> vq;           // P100E_FN_LEND_MISS: victim queue (value, slot), lowest first, per forward
        size_t vq_at = 0;
        cudaEvent_t ev_m = nullptr;                      // ... S.s at the layer's FFN start, waited by S.cs before a slot copy
        int64_t mfills = 0, mnoadmit = 0;                // misses copied into a slot / misses with no admissible victim
        std::vector<std::pair<char *, int>> xr;           // extra regions after both arenas (base, slots), the VRAM-lock prompt buffers
        std::vector<std::pair<int, int>> fq;             // (il, e) candidates left after the fill, best first
        size_t fq_at = 0; int fs = 0;                    // ... next candidate / first slot that may still be free
        int64_t tfills = 0;                              // ... slots filled by the trickle
    };
    std::vector<rk> r;
};

fn_model::fn_model(const std::string & path, const std::vector<int> & devices, const opts & o) : g_(path), o_(o) {
    const std::string a = g_.get_str("general.architecture", "");
    if (a != "qwen4exp") throw std::runtime_error("fn_model: unsupported architecture '" + a + "' (want qwen4exp)");
    auto gi = [&](const char * k, int64_t def) { return (int) g_.get_int(a + "." + k, def); };
    {   // Qwen4-35B-A3B (llama.cpp's qwen4exp converter) writes weights that read the same input as one [a | b] tensor;
        // this engine loads the parts, so expose each merged tensor as its two row ranges (views, no copy)
        const int64_t hc = gi("hyper_connection.count", 4), vdim = gi("ssm.inner_size", 0), nblk = gi("block_count", 0);
        int nsplit = 0;
        for (int b = 0; b < nblk; ++b) {
            const std::string p = "blk." + std::to_string(b) + ".";
            for (const char * m : {"hc_attn", "hc_ffn"})
                nsplit += g_.add_row_split(p + m + "_down_inject.weight", p + m + "_down.weight", p + m + "_inject.weight", hc);
            if (vdim > 0) nsplit += g_.add_row_split(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight", vdim);
            if (const gguf_tensor * t = g_.find(p + "ssm_beta_alpha.weight"))
                nsplit += g_.add_row_split(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", t->ne[1] / 2);
        }
        if (nsplit) printf("fn_model: %d merged [a | b] weights seen as their parts (hc down|inject, qkv|gate, beta|alpha)\n", nsplit);
    }
    if (const char * e = getenv("P100E_FN_PIN")) o_.pin_host = atoi(e) != 0;
    if (const char * e = getenv("P100E_FN_MTP_TAU")) mtp_tau_ = std::max(0.0f, std::min(1.0f, (float) atof(e)));
    if (const char * e = getenv("P100E_FN_STAGE_MB")) o_.stage_mb = std::max(8, atoi(e));
    if (const char * e = getenv("P100E_FN_PREFETCH_T")) o_.prefetch_min_t = atoi(e);
    if (const char * e = getenv("P100E_FN_TP")) o_.tp = atoi(e) != 0;
    if (const char * e = getenv("P100E_FN_ADAPT")) o_.adapt = atoi(e) != 0;
    if (const char * e = getenv("P100E_FN_DFLASH2"); e && *e) {
        df2_enabled_ = true;
        df2_dir_ = e;
        df2_q4_ = getenv("P100E_FN_DFLASH2_Q4") && atoi(getenv("P100E_FN_DFLASH2_Q4")) != 0;
        if (const char * ce = getenv("P100E_FN_DF2_CONF")) df2_conf_ = std::max(0.0f, std::min(1.0f, (float) atof(ce)));
        // Skip loading the MTP block when DFlash2 is active unless P100E_FN_MTP=1 is explicitly requested
        if (!(getenv("P100E_FN_MTP") && atoi(getenv("P100E_FN_MTP")) == 1)) o_.mtp = false;
    }
    if (const char * e = getenv("P100E_FN_VERIFY_ROWS")) o_.verify_rows = atoi(e);
    {   // verify rows (vr_): opts::verify_rows (4..8) and P100E_FN_MTP_ROWS (2..8;
        // below 4 only without a longer lookup verify); the larger wins. Pipe mode: MTP_ROWS (node 0 sizes its snapshots so)
        int v = std::max((int) MTP_ROWS, std::min((int) VERIFY_ROWS_MAX, o_.verify_rows));
        if (df2_enabled_) v = VERIFY_ROWS_MAX;
        if (const char * e = getenv("P100E_FN_MTP_ROWS")) {
            const int m = std::max(2, std::min((int) MTP_ROWS_MAX, atoi(e)));
            v = (o_.verify_rows > MTP_ROWS || df2_enabled_) ? std::max(v, m) : m;
        }
        vr_ = o_.net_nodes.empty() ? v : MTP_ROWS;
    }
    if (const char * e = getenv("P100E_FN_LAYER_MAJOR")) layer_major_ = std::max(0, std::min(2, atoi(e)));
    prof_hc_ = getenv("P100E_FN_PROF_HC") && atoi(getenv("P100E_FN_PROF_HC")) != 0;
    qprof_ = getenv("P100E_FN_QSA_PROF") && atoi(getenv("P100E_FN_QSA_PROF")) != 0;
    graphs_ = getenv("P100E_FN_GRAPHS") && atoi(getenv("P100E_FN_GRAPHS")) != 0;
    if (const char * e = getenv("P100E_FN_ADAPT_CAP")) adapt_cap_ = std::max(0, atoi(e));
    if (const char * e = getenv("P100E_FN_ADAPT_EVERY")) o_.adapt_every = std::max(1, atoi(e));
    if (const char * e = getenv("P100E_FN_ADAPT_MAX")) o_.adapt_max = std::max(0, atoi(e));
    if (const char * e = getenv("P100E_FN_ADAPT_MIN")) o_.adapt_min = (float) atof(e);
    if (const char * e = getenv("P100E_FN_ADAPT_Q4"); e && *e) adapt_q4_req_ = atoi(e) != 0 ? 1 : 0;
    if (const char * e = getenv("P100E_FN_ADAPT_LAG")) adapt_lag_ = std::max(0, std::min(64, atoi(e)));
    if (const char * e = getenv("P100E_FN_ADAPT_LAG_LEND_G")) lag_lend_g_ = std::max(1, atoi(e));
    if (adapt_lag_ > 0 && o_.adapt) { printf("fn_model: P100E_FN_ADAPT_LAG=%d: promotions and lent groups join by window count (lent groups %d per window)\n", adapt_lag_, lag_lend_g_); fflush(stdout); }
    // heat-balanced ownership, per-layer miss balancing, rank-0 combine
    if (const char * e = getenv("P100E_FN_OWNER"); e && std::string(e) == "heat") owner_heat_ = true;
    mb_on_ = getenv("P100E_FN_MISS_BALANCE") && atoi(getenv("P100E_FN_MISS_BALANCE")) != 0;
    if (const char * e = getenv("P100E_FN_COMBINE0")) combine0_ = std::max(0, std::min(2, atoi(e)));
    E_ = gi("embedding_length", 0); L_ = gi("block_count", 0);
    // P100E_FN_MTP_FILE=<gguf>: a file without a draft block borrows the
    // MTP block of another quant of the same model (e.g. the 4-bit split-og file's blk.48): its blk.<B-1>.* tensors join
    // the model as blk.<L>.* (L = this file's block count). Greedy output is unchanged (the trunk verifies every draft).
    bool mtp_donor = false;
    if (const char * mf = getenv("P100E_FN_MTP_FILE"); mf && *mf && g_.get_int(a + ".nextn_predict_layers", 0) == 0) {
        int64_t dB = 0, dN = 0;
        { gguf_file probe(mf); dB = probe.get_int(probe.get_str("general.architecture", a) + ".block_count", 0); dN = probe.get_int(probe.get_str("general.architecture", a) + ".nextn_predict_layers", 0); }
        if (dN != 1 || dB < 2) throw std::runtime_error(std::string("fn_model: P100E_FN_MTP_FILE ") + mf + " has no single draft block");
        const int n = g_.attach(mf, "blk." + std::to_string(dB - 1) + ".", "blk." + std::to_string(L_) + ".");
        printf("fn_model: draft block from %s (blk.%lld, %d tensors) as blk.%d (P100E_FN_MTP_FILE)\n", mf, (long long) (dB - 1), n, L_);
        mtp_donor = n > 0;
    }
    H_ = gi("attention.head_count", 0); HKV_ = gi("attention.head_count_kv", 0); HD_ = gi("attention.key_length", 0);
    NROT_ = gi("rope.dimension_count", 0);
    HK_ = gi("ssm.group_count", 0); HV_ = gi("ssm.time_step_rank", 0); DK_ = gi("ssm.state_size", 0);
    DV_ = gi("ssm.inner_size", 0) / HV_;
    CONV_C_ = 2 * HK_ * DK_ + HV_ * DV_;
    NEXP_ = gi("expert_count", 0); NEXPU_ = gi("expert_used_count", 0); FFE_ = gi("expert_feed_forward_length", 0);
    FFS_ = gi("expert_shared_feed_forward_length", 0);
    if (const char * e = getenv("P100E_FN_DECODE_PREFETCH"); e && atoi(e) != 0) {
        dpf_k_ = getenv("P100E_FN_DECODE_PREFETCH_K") ? atoi(getenv("P100E_FN_DECODE_PREFETCH_K")) : NEXPU_;
        dpf_k_ = std::max(1, std::min(dpf_k_, 32));
        dpf_max_ = getenv("P100E_FN_DECODE_PREFETCH_MAX") ? atoi(getenv("P100E_FN_DECODE_PREFETCH_MAX")) : dpf_k_;
        dpf_skip_.assign(std::max(L_, 1) + 1, 0);
        if (const char * s = getenv("P100E_FN_DECODE_PREFETCH_SKIP"))
            for (const char * p = s; *p;) { const int l = atoi(p); if (l >= 0 && l < (int) dpf_skip_.size()) dpf_skip_[l] = 1; while (*p && *p != ',') ++p; if (*p) ++p; }
    }
    HC_ = gi("hyper_connection.count", 4); HCLR_ = gi("hyper_connection.low_rank", 0); HCDIM_ = HC_ * E_;
    eps_ = (float) g_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    rope_base_ = (float) g_.get_float(a + ".rope.freq_base", 1e7);
    if (const gguf_value * v = g_.get(a + ".rope.dimension_sections"); v && v->arr_num.size() >= 3) {   // interleaved M-RoPE (images)
        msect_ = 0;
        for (size_t k = 0; k < v->arr_num.size(); ++k) { if (k < 3) msec_[k] = (int) v->arr_num[k]; msect_ += (int) v->arr_num[k]; }
    }
    for (auto & v : seq().rp) v.assign((size_t) o.n_ctx + vr_, 0);
    exp_scale_ = (float) g_.get_float(a + ".expert_weights_scale", 0.0);
    full_attn_interval_ = gi("full_attention_interval", 4);
    // QSA: indexer hparams + the compress ratio of the attention layers (one ratio for all of them)
    IDX_H_ = gi("attention.indexer.head_count", 0); IDX_D_ = gi("attention.indexer.key_length", 0); IDX_TOPK_ = gi("attention.indexer.top_k", 0);
    if (const gguf_value * v = g_.get(a + ".attention.compress_ratios"); v && !v->arr_num.empty()) {
        for (size_t il = 0; il < v->arr_num.size(); ++il) {
            const int r = (int) v->arr_num[il];
            if (r > 0 && RATIO_ == 0) RATIO_ = r;
            if (r > 0 && r != RATIO_) throw std::runtime_error("fn_model: mixed QSA compress ratios");
        }
    }
    qsa_ = IDX_H_ > 0 && IDX_D_ > 0 && IDX_TOPK_ > 0 && RATIO_ > 0 && !(getenv("P100E_FN_QSA") && atoi(getenv("P100E_FN_QSA")) == 0);
    qring_ = std::max((int) QSA_RING_, RATIO_ + vr_);   // a rolled-back verify batch must not overwrite its block's raw keys
    QSA_W_ = qsa_ ? IDX_TOPK_ + RATIO_ - 1 : 0;
    {
        const char * kv = getenv("P100E_FN_KV");
        const std::string m = kv ? kv : "";
        kv_mode_ = m == "f32" ? 0 : m == "f16" ? 1 : m == "q8" ? 2 : (o.n_ctx > 32768 ? 2 : 1);
    }
    // KV streaming: P100E_FN_KV_VRAM_CELLS=N cells per QSA layer in VRAM (0 / unset / >= n_ctx = off)
    if (const char * e = getenv("P100E_FN_KV_VRAM_CELLS"); e && atoi(e) > 0 && qsa_) {
        const int R = RATIO_;
        // a dense forward's window + one batch; P100E_FN_QSA_FORCE (no dense forwards, test): one batch + a few blocks
        const bool force = getenv("P100E_FN_QSA_FORCE") && atoi(getenv("P100E_FN_QSA_FORCE")) != 0;
        const int mn = force ? (std::max(o.max_t, 1) / R + 4) * R : (QSA_W_ + std::max(o.max_t, 1) + 2 * R + R - 1) / R * R;
        const int n = std::max((atoi(e) + R - 1) / R * R, mn);
        if (n < o.n_ctx) {
            kvs_cells_ = n;
            const int NCB = n / R;
            const char * rc = getenv("P100E_FN_KV_RECENT");   // cells of the recent ring
            int ring = rc ? (atoi(rc) + R - 1) / R : NCB / 4;
            ring = std::max(ring, std::max(o.max_t, 1) / R + 2);
            kvs_ring_ = std::min(ring, NCB - 1);
            if (const char * x = getenv("P100E_FN_KV_REFRESH")) kvs_every_ = std::max(1, atoi(x));
            if (const char * x = getenv("P100E_FN_KV_REFRESH_CAP")) kvs_cap_ = std::max(1, atoi(x));
            kvs_win_ = !(getenv("P100E_FN_KV_STREAM_WIN") && atoi(getenv("P100E_FN_KV_STREAM_WIN")) == 0);
            kvs_gather_ = !(getenv("P100E_FN_KV_GATHER") && atoi(getenv("P100E_FN_KV_GATHER")) == 0);
            if (const char * x = getenv("P100E_FN_MC_EXTRA_KV_CELLS")) mc_extra_kv_ = atoi(x);   // slots 1.. (n_seq > 1)
            printf("fn_model: KV streaming: %d of %d cells per QSA layer in VRAM (%d recent + %d most-selected), the rest in pinned host RAM; refresh every %d decode forwards (cap %d blocks); prompt window %s\n",
                   n, o.n_ctx, kvs_ring_ * R, (NCB - kvs_ring_) * R, kvs_every_, kvs_cap_, kvs_win_ ? "on" : "off");
        }
    }
    if (qsa_ && IDX_D_ != 128) throw std::runtime_error("fn_model: indexer head dim 128 expected");
    VOCAB_ = (int) g_.find("token_embd.weight")->ne[1];
    if (DK_ != DV_ || DK_ != 128) throw std::runtime_error("fn_model: delta-net state 128 expected");
    const int n_nextn = mtp_donor ? 1 : (int) g_.get_int(a + ".nextn_predict_layers", 0);
    if (n_nextn > 0 && !mtp_donor) L_ -= n_nextn;   // (a borrowed draft block sits past this file's blocks)
    const int L_file = L_;
    if (o.layer_limit > 0 && o.layer_limit < L_) { printf("fn_model: DEBUG layer limit %d of %d\n", o.layer_limit, L_); L_ = o.layer_limit; }
    // the draft block (MTP) is blk.<L_> when present: loaded unless off (P100E_FN_MTP=0) or a layer limit is active
    // (debug opts::mtp_with_limit keeps it under a limit: logical layer L_, file blk.<L_file>)
    const bool lim_ok = o.layer_limit <= 0 || L_ == L_file || o.mtp_with_limit;
    mtp_il_ = (n_nextn == 1 && o_.mtp && lim_ok && !(getenv("P100E_FN_MTP") && atoi(getenv("P100E_FN_MTP")) == 0)
               && g_.find(bn(L_file, "nextn.eh_proj.weight"))) ? L_ : -1;
    if (mtp_il_ >= 0 && L_ != L_file) { mtp_file_il_ = L_file; printf("fn_model: DEBUG draft block blk.%d as layer %d\n", L_file, L_); }
    NL_ = L_ + (mtp_il_ >= 0 ? 1 : 0);
    draft_vocab_init();
    // PLE
    PLE_LAYER_ = -1; PLE_HEADS_ = 0;
    if (const gguf_value * v = g_.get(a + ".ple.layers"); v && !v->arr_num.empty()) {
        PLE_LAYER_ = (int) v->arr_num[0];
        PLE_NGRAM_ = gi("ple.ngram_size", 3); PLE_PER_ = gi("ple.heads_per_ngram", 8); PLE_KERN_ = gi("ple.conv_kernel", 4);
        PLE_HEADS_ = (PLE_NGRAM_ - 1) * PLE_PER_;
        PLE_DIM_ = gi("embedding_length_per_layer_input", 0);
        PLE_HIST_ = (PLE_KERN_ - 1) * PLE_NGRAM_;
        ple_eos_ = g_.get_int(a + ".ple.eos_token_id", 0);
        img_tok_ = (int32_t) g_.get_int(a + ".ple.image_token_id", 0);
        if (img_tok_ == 0) img_tok_ = (int32_t) ple_eos_;
        for (double d : g_.get(a + ".ple.layer_multipliers")->arr_num) ple_mult_.push_back((uint64_t) d);
        for (double d : g_.get(a + ".ple.head_offsets")->arr_num) ple_off_.push_back((int64_t) d);
        for (double d : g_.get(a + ".ple.head_vocab_sizes")->arr_num) ple_vocab_.push_back((int64_t) d);
        if ((int) ple_mult_.size() < PLE_NGRAM_ || (int) ple_off_.size() < PLE_HEADS_ || PLE_HEADS_ * PLE_DIM_ != E_)
            throw std::runtime_error("fn_model: inconsistent PLE metadata");
    }
    if (const gguf_value * v = g_.get(a + ".expert_hot_count")) for (double d : v->arr_num) hot_count_.push_back((int32_t) d);
    if (hot_count_.empty() && !g_.find("blk.0.ffn_exp_map")) {
        // an unsplit file (every expert in ffn_*_exps, e.g. the all-Q1_0 export with --all-hot): all hot, identity map
        hot_count_.assign(NL_, NEXP_);
        if (o.verbose) printf("fn_model: unsplit expert file: all %d experts hot per layer\n", NEXP_);
        unsplit_adapt_ = o.adapt && adapt_q4_req_ != 0 && !(getenv("P100E_FN_UNSPLIT_ADAPT") && atoi(getenv("P100E_FN_UNSPLIT_ADAPT")) == 0);
    }
    if ((int) hot_count_.size() < NL_) throw std::runtime_error("fn_model: not an expert-split file (no expert_hot_count)");
    // rank_order values index [NEXP] arrays (load_experts, rexp_resident0, rexp_connect): kept only when every full layer
    // of it is a permutation of 0..NEXP-1 (an out-of-range double is dropped before the int conversion)
    if (const gguf_value * v = g_.get("expert_split.rank_order"))
        for (double d : v->arr_num) rank_order_.push_back(d >= 0 && d < NEXP_ ? (int32_t) d : -1);
    if (!rank_order_.empty() && (int64_t) rank_order_.size() < (int64_t) L_ * NEXP_) rank_order_.clear();
    if (!rank_order_.empty() && unsplit_adapt_ && (int64_t) rank_order_.size() < (int64_t) NL_ * NEXP_)   // (a draft block past them)
        for (int64_t i = (int64_t) rank_order_.size(); i < (int64_t) NL_ * NEXP_; ++i) rank_order_.push_back((int32_t) (i % NEXP_));
    if (rank_order_.empty() && unsplit_adapt_) {   // expert id order (the adaptive counts learn the heat)
        rank_order_.resize((size_t) NL_ * NEXP_);
        for (size_t i = 0; i < rank_order_.size(); ++i) rank_order_[i] = (int32_t) (i % NEXP_);
        printf("fn_model: unsplit expert file: adaptive residency from the expert id order (P100E_FN_UNSPLIT_ADAPT=0: off)\n");
    }
    if (const char * pf = getenv("P100E_FN_PROFILE")) profile_path_ = pf;
    if (!profile_path_.empty() && !rank_order_.empty()) {
        std::ifstream f(profile_path_, std::ios::binary);
        int32_t h[3] = {};
        std::vector<int32_t> ord(rank_order_.size());
        if (f.read((char *) h, sizeof h) && h[0] == 0x31525046 && h[1] == (int32_t) rank_order_.size() && h[2] == NEXP_ && f.read((char *) ord.data(), (std::streamsize) ord.size() * 4)) {
            rank_order_ = ord;
            printf("fn_model: expert order from %s\n", profile_path_.c_str());
        }
    }
    for (size_t l0 = 0; l0 + NEXP_ <= rank_order_.size(); l0 += NEXP_) {
        std::vector<char> seen(NEXP_, 0);
        bool ok = true;
        for (int i = 0; i < NEXP_ && ok; ++i) { const int32_t e = rank_order_[l0 + i]; ok = e >= 0 && !seen[e]; if (ok) seen[e] = 1; }
        if (!ok) { printf("fn_model: expert_split.rank_order layer %zu is not a permutation of the experts: ignored\n", l0 / NEXP_); rank_order_.clear(); break; }
    }
    // ffn_exp_map shape (load_experts' check), for every file block before the planners and rexp_resident0 read it
    for (int il = 0; il <= NL_; ++il) {   // blocks 0..NL-1 and the draft block's file index (debug layer limit)
        const int b = il < NL_ ? il : mtp_file_il_;
        if (const gguf_tensor * m = b < 0 ? nullptr : g_.find(bn(b, "ffn_exp_map")); m && (m->type != GGML_TYPE_I32 || m->ne[0] != NEXP_ || m->ne[1] != 2))
            throw std::runtime_error("fn_model: bad ffn_exp_map " + std::to_string(b));
    }
    printf("fn_model: E %d L %d V %d heads %d/%d x %d  gdn %d/%d x %d  experts %d top %d ff %d (shared %d)  hc %d lr %d  ple layer %d heads %d x %d\n",
           E_, L_, VOCAB_, H_, HKV_, HD_, HK_, HV_, DK_, NEXP_, NEXPU_, FFE_, FFS_, HC_, HCLR_, PLE_LAYER_, PLE_HEADS_, PLE_DIM_);
    lb_ = 0; le_ = L_;   // every layer (pipe mode: pipe_init narrows it to this node's)
    if ((owner_heat_ || mb_on_ || combine0_) && (!o_.net_nodes.empty() || o_.pipe_layers != 0 || !o_.rexp_listen.empty())) {
        printf("fn_model: P100E_FN_OWNER / P100E_FN_MISS_BALANCE / P100E_FN_COMBINE0 ignored in the two-machine modes (pipe, remote experts)\n");
        owner_heat_ = mb_on_ = false; combine0_ = 0;
    }
    if (owner_heat_ && rank_order_.empty()) { printf("fn_model: P100E_FN_OWNER=heat ignored: the file has no expert_split.rank_order\n"); owner_heat_ = false; }
    if (devices.size() != 2 && (mb_on_ || combine0_)) { printf("fn_model: P100E_FN_MISS_BALANCE / P100E_FN_COMBINE0 need two GPUs: ignored\n"); mb_on_ = false; combine0_ = 0; }
    if (owner_heat_ || mb_on_ || combine0_)
        printf("fn_model: expert ownership %s, miss balancing %s, rank-0 combine %s\n", owner_heat_ ? "by heat (P100E_FN_OWNER=heat)" : "by id parity",
               mb_on_ ? "on (decode / verify)" : "off", combine0_ == 2 ? "on (every forward)" : combine0_ ? "on (decode / verify)" : "off");
    adapt_q4_ = o_.adapt && adapt_q4_req_ != 0;   // the one-process load below may turn auto off (RAM)
    if (o_.plan_only) return;
    if (!o_.rank_slots.empty()) {
        if (o_.rank_slots.size() != devices.size()) throw std::runtime_error("fn_model: rank_slots needs one value per device");
        slots_ = o_.rank_slots;
    }
    if (!o_.net_nodes.empty() || o_.pipe_layers != 0) { adapt_q4_ = o_.adapt && adapt_q4_req_ == 1; pipe_init(devices); }   // not measured there: only =1
    else {   // one process: the byte plan over every layer (auto slots resolved; refused when the pinned RAM would eat the reserve)
        std::vector<double> fr = gpu_free_per_rank(devices);
        // P100E_FN_ADAPT_Q4: on (required), off, or auto = on when the 4-bit host set of the adaptive layers fits the RAM
        // (the plan's pinned bytes + the reserve), else the 2-bit cold copies with a note. Two-machine modes: off unless =1
        adapt_q4_ = o_.adapt && adapt_q4_req_ != 0;
        node_plan p = plan_node(0, L_, true, fr, slots_, host_free_bytes());
        // Automatic sizing needs the per-slot byte estimate. Once sized, load unsplit models
        // exactly as if those slot counts had been supplied, without pinning resident copies.
        if (o_.fixed_after_sizing && unsplit_adapt_ && adapt_q4_ && !slots_.empty()) {
            for (size_t r = 0; r < slots_.size(); ++r) {
                if (slots_[r] >= 0) continue;
                if (p.rk[r].slots <= 0) throw std::runtime_error("fn_model: no room for automatic expert slots");
                slots_[r] = p.rk[r].slots;
            }
            o_.adapt = unsplit_adapt_ = adapt_q4_ = false;
            p = plan_node(0, L_, true, fr, slots_, host_free_bytes());
        }
        if (adapt_q4_ && adapt_q4_req_ < 0 && p.host + p.reserve > p.host_free) {
            if (unsplit_adapt_)   // no 2-bit copies to fall back to (the plan would make every expert resident)
                throw std::runtime_error("fn_model: not enough RAM for the host expert records of this unsplit file: " +
                                         std::to_string((long long) (p.host / 1048576)) + " MiB pinned needed, " +
                                         std::to_string((long long) ((p.host_free - p.reserve) / 1048576)) + " MiB available above the reserve");
            const double q4h = p.host;
            adapt_q4_ = false;
            p = plan_node(0, L_, true, fr, slots_, host_free_bytes());
            if (p.host != q4h)
                printf("fn_model: P100E_FN_ADAPT_Q4 auto: the 4-bit host experts (%.1f GiB pinned) do not fit %.1f GiB available - reserve %.1f GiB: adaptive misses use the 2-bit copies (%.1f GiB)\n",
                       q4h / 1073741824.0, p.host_free / 1073741824.0, p.reserve / 1073741824.0, p.host / 1073741824.0);
        }
        for (const rank_plan & q : p.rk) { plan_tot_.push_back(q.total); plan_free_.push_back(q.free); slot_b_.push_back(q.per_slot); }
        if (o_.verbose || !slots_.empty() || !p.fits) print_plan("fn_model", 0, L_, p);
        for (size_t r = 0; r < slots_.size(); ++r) slots_[r] = p.rk[r].slots;
        for (size_t r = 0; r < p.rk.size(); ++r) {   // explicit slots that leave too little: say so at load
            const rank_plan & q = p.rk[r];
            const bool expl = r < o_.rank_slots.size() && o_.rank_slots[r] >= 0;
            if (expl && q.keep_free > 0 && q.free - q.total < q.keep_free && q.per_slot > 0)
                printf("fn_model: WARNING rank %zu: explicit %d slots leave %.0f MiB free by the plan, less than the %.0f MiB kept for others (vision) + the free target; about %d slots would fit\n",
                       r, q.slots, (q.free - q.total) / 1048576.0, q.keep_free / 1048576.0,
                       q.slots - (int) std::ceil((q.keep_free - (q.free - q.total)) / q.per_slot));
        }
        if (p.host + p.reserve > p.host_free)
            throw std::runtime_error("fn_model: not enough RAM: " + std::to_string((long long) (p.host / 1048576)) + " MiB pinned needed, " +
                                     std::to_string((long long) (p.host_free / 1048576)) + " MiB available, reserve " +
                                     std::to_string((long long) (p.reserve / 1048576)) + " MiB (P100E_RAM_RESERVE_MB): fewer layers / slots, or free RAM");
    }
    rexp_connect((int) devices.size());   // remote expert tier: node 1 loads its experts while this node loads
    load(devices);
    cpu_init();
    ar_init();
    rexp_ready();
    vram_prealloc();
    if (df2_enabled_) df2_init();
    if (o_.n_seq > 1) seq_alloc_extra();   // docs/FN_MULTICHAT.md piece 2 (test only; n_seq 1 allocates nothing here)
}

fn_model::~fn_model() {
    if (graphs_ && (g_captures_ || graphs_failed_))
        printf("fn_model: segment graphs: %lld captured (%.0f ms), %lld replays%s\n", (long long) g_captures_, g_capture_ms_,
               (long long) g_replays_, graphs_failed_ ? "; a capture failed, eager from then on" : "");
    drop_seg_graphs();
    if (df2_) {
        cudaSetDevice(rk_[0].dev);
        for (int k = 0; k < 8; ++k) if (df2_taps_[k]) { cudaFree(df2_taps_[k]); df2_taps_[k] = nullptr; }
        if (df2_emb_d_) { cudaFree(df2_emb_d_); df2_emb_d_ = nullptr; }
        df2_.reset();
    }
    if (am_out_) { cudaSetDevice(rk_[0].dev); cudaFree(am_pm_); cudaFree(am_pi_); cudaFree(am_out_); cudaFreeHost(am_h_); cudaFree(am_p_); cudaFreeHost(am_ph_); }
    if (bam_out_) { cudaSetDevice(rk_[0].dev); cudaFree(bam_pm_); cudaFree(bam_pi_); cudaFree(bam_out_); cudaFreeHost(bam_h_); cudaFree(bam_p_); cudaFreeHost(bam_ph_); }
    if (prof_hc_ && hc_n_)
        printf("fn_model: hc_mix GPU time per call (rank 0, %lld calls): rmsnorm %.1f us, down matvec %.1f, silu_scale %.1f, up matvec %.1f, mixed %.1f, inject dot %.1f; total %.1f us\n",
               (long long) hc_n_, 1e3 * hc_sum_[0] / hc_n_, 1e3 * hc_sum_[1] / hc_n_, 1e3 * hc_sum_[2] / hc_n_, 1e3 * hc_sum_[3] / hc_n_, 1e3 * hc_sum_[4] / hc_n_,
               1e3 * hc_sum_[5] / hc_n_, 1e3 * (hc_sum_[0] + hc_sum_[1] + hc_sum_[2] + hc_sum_[3] + hc_sum_[4] + hc_sum_[5]) / hc_n_);
    if (pipe() && !pipe_worker()) { try { pipe_quit(); } catch (const std::exception & e) { fprintf(stderr, "fn pipe: quit: %s\n", e.what()); } }
    if (pipe_h_) cudaFreeHost(pipe_h_);
    try { profile_save(); } catch (const std::exception & e) { fprintf(stderr, "fn_model: profile: %s\n", e.what()); }
    cpu_.reset();   // CPU pool threads and buffers first
    arx_.reset();   // P100E_FN_AR_FLAG: peer receive slots (syncs both GPUs)
    rexp_.reset();  // remote expert tier: QUIT to node 1, stats
    if (ple_th_.joinable()) ple_th_.join();
    if (promo_thread_.joinable() || !promo_threads_.empty()) {
        { std::lock_guard<std::mutex> lk(promo_mu_); promo_stop_ = true; }
        promo_cv_.notify_all();
        if (promo_thread_.joinable()) promo_thread_.join();
        for (auto & t : promo_threads_) t.join();
        static const bool pstats = getenv("P100E_FN_PROMO_STATS") && atoi(getenv("P100E_FN_PROMO_STATS")) != 0;
        if ((pstats || o_.verbose || promo_nthreads_ > 0) && promo_n_ > 0)
            printf("fn_model: promotion reads: %lld experts, %.0f MiB read, %.2f s of reader time = %.0f MB/s per reader (%d %s)\n",
                   (long long) promo_n_.load(), promo_rd_bytes_ / 1048576.0, promo_rd_ns_ / 1e9, promo_rd_ns_ ? promo_rd_bytes_ / (promo_rd_ns_ / 1e9) / 1e6 : 0.0,
                   std::max(1, promo_nthreads_), promo_nthreads_ > 0 ? "direct readers" : "buffered-prefetch reader");
        for (auto & S : rk_) { cudaSetDevice(S.dev); cudaDeviceSynchronize(); }
        for (auto & r : ring_) { if (r.buf) cudaFreeHost(r.buf); for (int k = 0; k < 2; ++k) if (r.done[k]) cudaEventDestroy(r.done[k]); }
    }
    if (pred_stats_on()) pred_print();
    {   // adaptive residency: which copy the misses ran on (P100E_FN_ADAPT_Q4: 4-bit only, no 2-bit row may run)
        bool ad = false;
        for (auto & S : rk_) for (auto & L : S.lw) ad = ad || L.adaptive;
        if (ad || cold_rows_ > 0)
            printf("fn_model: adaptive experts: host copies %s; %lld promotions from pinned Q4 host records (%.0f MiB); 2-bit expert rows computed: %lld\n",
                   adapt_q4_ ? "Q4 (P100E_FN_ADAPT_Q4)" : "2-bit cold", (long long) q4_promos_, q4_promo_bytes_ / 1048576.0, (long long) cold_rows_);
        if (adapt_q4_ && cold_rows_ > 0) fprintf(stderr, "fn_model: P100E_FN_ADAPT_Q4: ERROR: %lld rows ran on a 2-bit copy\n", (long long) cold_rows_);
    }
    if (adapt_lag_ > 0)
        printf("fn_model: P100E_FN_ADAPT_LAG=%d: %lld windows; %lld promotions landed, %lld waited for their copy; %lld lent groups landed, %lld waited; %.1f ms waited\n",
               adapt_lag_, (long long) lag_win_, (long long) lag_lands_, (long long) lag_waits_, (long long) lag_lend_lands_, (long long) lag_lend_waits_, lag_wait_ms_);
    if (os_layers_ > 0)   // P100E_FN_OWNER_STATS=1 or one of its switches
        printf("fn_model: decode/verify FFN over %lld layer-steps: staged experts %.2f per layer-step (the busier GPU %.2f), resident rows %.1f%% of %lld routed rows\n",
               (long long) os_layers_, (double) os_sum_ / os_layers_, (double) os_max_ / os_layers_, os_rows_ ? 100.0 * os_res_ / os_rows_ : 0.0, (long long) os_rows_);
    if (mb_layers_ > 0)
        printf("fn_model: miss balancing (P100E_FN_MISS_BALANCE): %lld experts moved over %lld layer-steps; the busier GPU's staged misses %.2f -> %.2f per layer-step\n",
               (long long) mb_moved_, (long long) mb_layers_, (double) mb_max0_ / mb_layers_, (double) mb_max1_ / mb_layers_);
    if (c0_rowof_) { cudaSetDevice(rk_[0].dev); cudaFree(c0_rowof_); cudaFree(c0_w_); cudaFreeHost(c0_rowof_pin_); cudaFreeHost(c0_w_pin_); cudaEventDestroy(c0_ev_); }
    if (dpf_k_ > 0)
        printf("fn_model: decode prefetch: %lld records (%.1f MiB) copied ahead, %lld used (%.1f MiB, %.1f%%)\n", (long long) dpf_n_,
               dpf_bytes_ / 1048576.0, (long long) dpf_hit_, dpf_used_ / 1048576.0, dpf_n_ ? 100.0 * dpf_hit_ / dpf_n_ : 0.0);
    if (o_.verbose) {
        for (auto & S : rk_) {
            int64_t f = 0, d = 0; int n = 0;
            for (auto & [il, st] : S.stage_stats) { f += st.fetches; d += (int64_t) st.seen.size(); ++n; }
            if (n) printf("fn_model: rank %d host-expert fetches %lld over %d layers, distinct experts %lld (%.1f per layer; a cache of that many slots per layer would have served every repeat)\n", (int) (&S - rk_.data()), (long long) f, n, (long long) d, (double) d / n);
            int64_t hits = 0, rows = 0, swaps = 0; bool ad = false;
            for (auto & L : S.lw) { hits += L.hits; rows += L.rows; swaps += L.swaps; ad = ad || L.adaptive; }
            if (ad) printf("fn_model: rank %d adaptive: resident hit rate %.1f%% (%lld of %lld routed rows), %lld swaps\n", (int) (&S - rk_.data()), rows ? 100.0 * hits / rows : 0.0, (long long) hits, (long long) rows, (long long) swaps);
        }
    }
    for (auto & S : rk_) if (S.sel_sum) {
        unsigned long long v = 0;
        cudaSetDevice(S.dev); cudaMemcpy(&v, S.sel_sum, 8, cudaMemcpyDeviceToHost); cudaFree(S.sel_sum);
        printf("fn_model: rank %d QSA selection checksum %016llx over %lld query rows (all sparse layers)\n", (int) (&S - rk_.data()), v, (long long) S.sel_n);
    }
    if (kvs_cells_ > 0) {   // KV streaming: hit rates (cell reads served from the VRAM cache)
        for (auto & S : rk_) {
            if (!S.kvs_hm) continue;
            cudaSetDevice(S.dev);
            unsigned long long hm[4] = {};
            cudaMemcpy(hm, S.kvs_hm, sizeof(hm), cudaMemcpyDeviceToHost);
            int64_t sw = 0, rf = 0;
            for (auto & K : S.sq[cur_].kvs) { sw += K.swaps; rf += K.refreshes; }
            const double cb = (double) kvs_cell_bytes(S.HKVr);
            int n_att = 0;
            for (char * h : S.sq[cur_].kh) n_att += h != nullptr;
            printf("fn_model: rank %d KV streaming: decode / verify %llu of %llu selected cell reads from VRAM (%.1f%%); prompt chunks %llu of %llu would have been (%.1f%%, read from the window: %.1f GiB copied); %lld refreshes, %lld swaps, %lld blocks filled; VRAM %.2f GiB instead of %.2f GiB for %d layers (+ %.2f GiB window)\n",
                   (int) (&S - rk_.data()), hm[0], hm[0] + hm[1], hm[0] + hm[1] ? 100.0 * hm[0] / (hm[0] + hm[1]) : 0.0, hm[2], hm[2] + hm[3],
                   hm[2] + hm[3] ? 100.0 * hm[2] / (hm[2] + hm[3]) : 0.0, S.kvs_win_bytes / 1073741824.0, (long long) rf, (long long) sw,
                   (long long) S.kvs_fill_blocks, 2.0 * n_att * kvs_cells_ * cb / 1073741824.0, 2.0 * n_att * o_.n_ctx * cb / 1073741824.0, n_att,
                   S.kvs_wk ? 2.0 * o_.n_ctx * cb / 1073741824.0 : 0.0);
        }
        fflush(stdout);
    }
    if (lend_) {   // P100E_FN_LEND: stats, then the lending stream and events
        for (size_t r = 0; r < lend_->r.size(); ++r) {
            auto & q = lend_->r[r];
            if (q.n == 0) continue;
            cudaSetDevice(rk_[r].dev);
            cudaDeviceSynchronize();
            size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
            printf("fn_model: rank %zu lend: %d slots, %lld fills, %lld reclaims, %lld record copies (%lld refresh swaps); %lld of %lld non-resident decode / verify rows (%.1f%%) served from lent slots; VRAM free now %.0f MiB of %.0f\n",
                   r, q.n, (long long) q.fills, (long long) q.reclaims, (long long) q.copies, (long long) q.swaps, (long long) q.rows_lent, (long long) q.rows_miss,
                   q.rows_miss ? 100.0 * q.rows_lent / q.rows_miss : 0.0, fr / 1048576.0, tot / 1048576.0);
            if (q.tfills) printf("fn_model: rank %zu lend: %lld slots filled by the trickle (P100E_FN_LEND_TRICKLE)\n", r, (long long) q.tfills);
            if (q.mfills || q.mnoadmit)
                printf("fn_model: rank %zu lend: %lld misses cached in a slot, %lld misses with no admissible victim (P100E_FN_LEND_MISS)\n",
                       r, (long long) q.mfills, (long long) q.mnoadmit);
            for (auto & g : q.pend) q.pool.push_back(g.ev);
            for (cudaEvent_t e : q.pool) cudaEventDestroy(e);
            for (cudaEvent_t e : {q.ev_s, q.ev_cs, q.ev_ls, q.ev_m}) if (e) cudaEventDestroy(e);
            if (q.ls) cudaStreamDestroy(q.ls);
        }
        lend_.reset();
    }
    cur_ = 0;   // the frees below name the primary slot; extra slots are freed first
    for (auto & S : rk_) {
        cudaSetDevice(S.dev);
        cudaDeviceSynchronize();
        for (size_t q = 1; q < S.sq.size(); ++q) seq_dev_free(S.sq[q]);
        for (auto & [n, p] : S.f) cudaFree(p);
        for (auto & w : S.dense) if (w.owns) cudaFree(w.d);
        for (auto & L : S.lw) {
            for (auto * es : {&L.hot_gate, &L.hot_up, &L.hot_down}) cudaFree(es->base);
            for (auto * es : {&L.cold_gate, &L.cold_up, &L.cold_down, &L.hhot_gate, &L.hhot_up, &L.hhot_down}) { if (!es->base || !es->owner) continue; if (es->pinned) cudaFreeHost(es->base); else free(es->base); }
        }
        for (float * p : {S.res, S.cur, S.xn, S.a, S.b, S.c, S.d, S.e, S.g, S.part, S.peer, S.inject, S.router_out, S.logits, S.w_scratch, S.sq[cur_].ple_hist, S.ple_emb, S.gath, S.gout, S.gw})
            cudaFree(p);
        cudaFree(S.mv_scratch); if (S.gdn_fuse_cnt) cudaFree(S.gdn_fuse_cnt); cudaFree(S.qstage); cudaFree(S.pos); cudaFree(S.rpos); cudaFree(S.gidx); cudaFree(S.gtab); cudaFree(S.q2); cudaFree(S.qa); cudaFree(S.rowof);
        for (int k = 0; k < 2; ++k) if (S.tab_pin[k]) cudaFreeHost(S.tab_pin[k]);
        if (S.stab) cudaFree(S.stab); if (S.stab_pin) cudaFreeHost(S.stab_pin); if (S.stab_free) cudaEventDestroy(S.stab_free);
        if (S.rowof_pin) cudaFreeHost(S.rowof_pin);
        if (S.hbounce && cudaFreeHost(S.hbounce) != cudaSuccess) { (void) cudaGetLastError(); free(S.hbounce); }
        if (S.ple_pin) cudaFreeHost(S.ple_pin);
        if (S.gdn_desc_d) cudaFree(S.gdn_desc_d);
        if (S.gdn_desc_h) cudaFreeHost(S.gdn_desc_h);
        cudaFree(S.route_ids); cudaFree(S.route_wts);
        for (int k = 0; k < 2; ++k) { if (S.pf[k]) cudaFree(S.pf[k]); if (S.pf_ready[k]) cudaEventDestroy(S.pf_ready[k]); if (S.pf_free[k]) cudaEventDestroy(S.pf_free[k]); }
        if (S.route_ids_pin) cudaFreeHost(S.route_ids_pin); if (S.route_wts_pin) cudaFreeHost(S.route_wts_pin);
        if (S.dpf_own) for (int k = 0; k < 2; ++k) { cudaFree(S.dpf[k]); cudaEventDestroy(S.dpf_ready[k]); cudaEventDestroy(S.dpf_free[k]); }
        for (void * p : {(void *) S.dpf_logits, (void *) S.dpf_ids, (void *) S.dpf_wts}) if (p) cudaFree(p);
        if (S.dpf_ids_pin) cudaFreeHost(S.dpf_ids_pin);
        for (auto * v : {&S.sq[cur_].conv_state, &S.sq[cur_].ssm_state, &S.sq[cur_].kblk, &S.sq[cur_].ktail}) for (float * p : *v) if (p) cudaFree(p);
        for (auto * v : {&S.sq[cur_].kc, &S.sq[cur_].vc}) for (void * p : *v) if (p) cudaFree(p);
        for (auto * v : {&S.sq[cur_].kh, &S.sq[cur_].vh}) for (char * p : *v) if (p) cudaFreeHost(p);
        for (int32_t * p : S.sq[cur_].kvs_bslot) if (p) cudaFree(p);
        for (uint32_t * p : S.sq[cur_].kvs_cnt) if (p) cudaFree(p);
        for (uint32_t * p : S.sq[cur_].kvs_cnt_h) if (p) cudaFreeHost(p);
        for (cudaEvent_t e : S.sq[cur_].kvs_ev) if (e) cudaEventDestroy(e);
        for (void * p : {(void *) S.kvs_sk, (void *) S.kvs_sv, (void *) S.kvs_wk, (void *) S.kvs_wv, (void *) S.kvs_rsel, (void *) S.kvs_hm, (void *) S.kvs_mk, (void *) S.kvs_mv}) if (p) cudaFree(p);
        for (void * p : {(void *) S.sq[cur_].blk_rpos, (void *) S.qk_raw, (void *) S.qq, (void *) S.qsa_s, (void *) S.qsa_c, (void *) S.sel, (void *) S.seln, (void *) S.kf, (void *) S.vf}) if (p) cudaFree(p);
        if (S.cb) cublasDestroy(S.cb);
        if (S.ev) cudaEventDestroy(S.ev);
        if (S.ev2) cudaEventDestroy(S.ev2);
        for (int k = 0; k < 2; ++k) { if (S.st_ready[k]) cudaEventDestroy(S.st_ready[k]); if (S.st_free[k]) cudaEventDestroy(S.st_free[k]); }
        if (S.hidx_pin) cudaFreeHost(S.hidx_pin);
        if (S.hw_pin) cudaFreeHost(S.hw_pin);
        if (S.cs) cudaStreamDestroy(S.cs);
        if (S.s) cudaStreamDestroy(S.s);
    }
}

// one dense weight (or one expert slice of a 3-D expert tensor) uploaded raw and packed for the fast GEMV
static void load_dbg2(const char * what, size_t bytes) {   // P100E_FN_LOAD_DEBUG=2: VRAM after every dense upload
    static const bool on = getenv("P100E_FN_LOAD_DEBUG") && atoi(getenv("P100E_FN_LOAD_DEBUG")) >= 2;
    if (!on) return;
    size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    printf("  upload %-34s %10.3f MiB, free %.1f MiB\n", what, bytes / 1048576.0, f / 1048576.0);
}
fn_model::dw fn_model::upload_weight(rank_state & S, const gguf_tensor * t, const char * what, int64_t expert, int64_t rows0, int64_t nrows) {
    if (!t) throw std::runtime_error(std::string("fn_model: missing tensor ") + what);
    const int64_t n_in = t->ne[0], n_out = nrows < 0 ? t->ne[1] : nrows;
    const size_t row_bytes = (size_t) tensor_nbytes(t->type, t->ne) / ((size_t) t->ne[1] * t->ne[2] * t->ne[3]);
    const uint8_t * src = t->data + (expert >= 0 ? (size_t) expert * row_bytes * (size_t) t->ne[1] : 0) + (size_t) rows0 * row_bytes;
    return upload_raw(S, t->type, src, n_in, n_out, what);
}

fn_model::dw fn_model::upload_rows(rank_state & S, const gguf_tensor * t, const char * what, const std::vector<std::pair<int64_t, int64_t>> & ranges) {
    if (!t) throw std::runtime_error(std::string("fn_model: missing tensor ") + what);
    const int64_t n_in = t->ne[0];
    const size_t row_bytes = (size_t) tensor_nbytes(t->type, t->ne) / ((size_t) t->ne[1] * t->ne[2] * t->ne[3]);
    int64_t n_out = 0;
    for (auto & [r0, nr] : ranges) n_out += nr;
    std::vector<uint8_t> buf(row_bytes * (size_t) n_out);
    size_t off = 0;
    for (auto & [r0, nr] : ranges) { g_.read_at(buf.data() + off, t->data + (size_t) r0 * row_bytes, row_bytes * (size_t) nr); off += row_bytes * (size_t) nr; }
    return upload_raw(S, t->type, buf.data(), n_in, n_out, what);
}

fn_model::dw fn_model::upload_cols(rank_state & S, const gguf_tensor * t, const char * what, const std::vector<std::pair<int64_t, int64_t>> & cols) {
    if (!t) throw std::runtime_error(std::string("fn_model: missing tensor ") + what);
    const int64_t n_in = t->ne[0], n_out = t->ne[1];
    int blck = 0, bsz = 0;
    if (!fast::type_info(t->type, blck, bsz)) throw std::runtime_error(std::string("fn_model: upload_cols: unknown type for ") + what);
    const size_t row_bytes = (size_t) tensor_nbytes(t->type, t->ne) / ((size_t) t->ne[1] * t->ne[2] * t->ne[3]);
    if (row_bytes != (size_t) (n_in / blck) * bsz) throw std::runtime_error(std::string("fn_model: upload_cols: row layout not block-linear for ") + what);
    int64_t ncols = 0;
    for (auto & cr : cols) { if (cr.first % blck || cr.second % blck) throw std::runtime_error(std::string("fn_model: upload_cols: column range not block aligned for ") + what); ncols += cr.second; }
    const size_t nb = (size_t) (ncols / blck) * bsz;
    std::vector<uint8_t> buf(nb * (size_t) n_out);
    std::vector<uint8_t> full(row_bytes * (size_t) n_out);   // the whole tensor in one ReadFile (per-row slices below)
    g_.read_at(full.data(), t->data, full.size());
    for (int64_t r = 0; r < n_out; ++r) {
        size_t o = 0;
        for (auto & cr : cols) { const size_t b0 = (size_t) (cr.first / blck) * bsz, b = (size_t) (cr.second / blck) * bsz; memcpy(buf.data() + (size_t) r * nb + o, full.data() + (size_t) r * row_bytes + b0, b); o += b; }
    }
    return upload_raw(S, t->type, buf.data(), ncols, n_out, what);
}

const float * fn_model::small_f32(rank_state & S, const std::string & key, const std::vector<float> & v) {
    auto it = S.f.find(key);
    if (it != S.f.end()) return it->second;
    float * d = nullptr;
    CK(cudaMalloc(&d, v.size() * 4));
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    S.f[key] = d;
    return d;
}

void fn_model::h2d(rank_state & S, void * dst, const uint8_t * src, size_t n) {
    if (!g_.mapped(src) || !S.hbounce) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, S.s)); return; }
    for (size_t off = 0; off < n; off += HBOUNCE_) {
        const size_t c = std::min(HBOUNCE_, n - off);
        g_.read_at(S.hbounce, src + off, c);
        CK(cudaMemcpyAsync((char *) dst + off, S.hbounce, c, cudaMemcpyHostToDevice, S.s));
        CK(cudaStreamSynchronize(S.s));   // the bounce buffer is reused by the next chunk
    }
}

// P100E_FN_HC_Q8N=1: narrow Q8_0 rows (the hc up 320 -> 10240) stay Q8_0 in a [qs][d] plane layout
// (fnhc::q8n) instead of the f16 copy: half the bytes (~300 MB less VRAM per GPU), same bits (the kernel rounds each
// weight through f16 exactly as the copy, then float_gemv's order); hc_mix also folds silu_scale into it.
static bool hc_q8n_on() {
    static const bool on = getenv("P100E_FN_HC_Q8N") && atoi(getenv("P100E_FN_HC_Q8N")) != 0;
    return on;
}
fn_model::dw fn_model::upload_raw(rank_state & S, uint32_t type, const uint8_t * src, int64_t n_in, int64_t n_out, const char * what) {
    int blck = 1, bsz = 0;
    if (!fast::type_info(type, blck, bsz)) { const qtype_info & ti = get_type_info(type); blck = (int) ti.blck; bsz = (int) ti.size; }
    const size_t row_bytes = (size_t) (n_in / blck) * bsz;
    const size_t bytes = row_bytes * (size_t) n_out;
    dw w;
    const bool is_float = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    if (type == GGML_TYPE_Q8_0 && n_in % 256 != 0 && hc_q8n_on() && fnhc::q8n_ok(n_in)) {
        const size_t rbn = fnhc::q8n_row_bytes(n_in), nbytes = rbn * (size_t) n_out;
        if (bytes > S.qstage_bytes) throw std::runtime_error(std::string("fn_model: narrow weight too large to repack: ") + what);
        CK(cudaMalloc(&w.d, nbytes));
        h2d(S, S.qstage, src, bytes);
        fnhc::q8n_pack(S.qstage, w.d, n_in, n_out, S.s);
        CK(cudaStreamSynchronize(S.s));   // qstage is reused by the next upload
        w.bytes = nbytes;
        w.raw = false;
        w.pk.type = type; w.pk.n_in = n_in; w.pk.n_out = n_out; w.pk.data = w.d; w.pk.bytes = nbytes; w.pk.layout = fast::LAYOUT_Q8N;
        S.dense.push_back(w);
        load_dbg2(what, nbytes);
        return w;
    }
    if (!is_float && n_in % 256 != 0) {
        // narrow rows (hc up: n_in 320, PLE: 160): no fast quantized GEMV; dequantize once to f16 (float_gemv<half> for
        // T <= 8, f16 -> f32 + cuBLAS above; gemm_pk)
        const int64_t n = n_in * n_out;
        if (bytes > S.qstage_bytes || (size_t) n * 4 > S.w_scratch_bytes) throw std::runtime_error(std::string("fn_model: narrow weight too large to dequantize: ") + what);
        CK(cudaMalloc(&w.d, (size_t) n * 2));
        h2d(S, S.qstage, src, bytes);
        dequant_f32(type, S.qstage, S.w_scratch, n, S.s);
        fnk::f32_to_f16_k<<<(unsigned) ((n + 255) / 256), 256, 0, S.s>>>(S.w_scratch, (half *) w.d, n);
        CK(cudaStreamSynchronize(S.s));   // qstage / w_scratch are reused by the next upload
        w.bytes = (size_t) n * 2;
        w.raw = false;
        w.pk = fast::pack_weight(GGML_TYPE_F16, w.d, n_in, n_out, S.s);
        if (!w.pk.data) throw std::runtime_error(std::string("fn_model: no f16 GEMV path for ") + what);
        S.dense.push_back(w);
        load_dbg2(what, (size_t) n * 2);
        return w;
    }
    CK(cudaMalloc(&w.d, bytes));
    h2d(S, w.d, src, bytes);
    w.bytes = bytes;
    w.raw = needs_raw(type, n_in);
    if (w.raw) { w.pk.type = type; w.pk.n_in = n_in; w.pk.n_out = n_out; w.pk.data = w.d; w.pk.bytes = bytes; w.pk.layout = fast::LAYOUT_RAW; }
    else {
        w.pk = fast::pack_weight(type, w.d, n_in, n_out, S.s);
        if (!w.pk.data) throw std::runtime_error(std::string("fn_model: no GEMV path for ") + what + " type " + get_type_info(type).name);
    }
    S.dense.push_back(w);
    load_dbg2(what, bytes);
    return w;
}

// Concatenate two packed weights of identical type/layout/n_in/stride into one contiguous GPU allocation (0 extra VRAM)
// so T <= 8 decode/verify runs them in ONE bit-identical matvec_prequantized_parts launch (P100E_FN_MERGE_INPROJ=1).
fn_model::dw fn_model::merge_pair(rank_state & S, dw & a, dw & b) {
    dw m{};
    static const bool on = getenv("P100E_FN_MERGE_INPROJ") && atoi(getenv("P100E_FN_MERGE_INPROJ")) != 0;
    if (!on) return m;
    if (a.raw || b.raw || !a.d || !b.d || a.pk.layout != b.pk.layout || a.pk.type != b.pk.type ||
        a.pk.n_in != b.pk.n_in || a.pk.stride != b.pk.stride) return m;
    const size_t rb = fast::row_stride(a.pk);
    if (rb == 0 || rb * (size_t) a.pk.n_out != a.bytes || rb * (size_t) b.pk.n_out != b.bytes) return m;
    void * d = nullptr;
    const size_t tot = a.bytes + b.bytes;
    if (cudaMalloc(&d, tot) != cudaSuccess) { (void) cudaGetLastError(); return m; }
    CK(cudaMemcpyAsync(d, a.d, a.bytes, cudaMemcpyDeviceToDevice, S.s));
    CK(cudaMemcpyAsync((char *) d + a.bytes, b.d, b.bytes, cudaMemcpyDeviceToDevice, S.s));
    CK(cudaStreamSynchronize(S.s));
    void * old_a = a.d, * old_b = b.d;
    for (auto & x : S.dense) {
        if (x.d == old_a || x.d == old_b) { cudaFree(x.d); x.d = nullptr; x.owns = false; }
    }
    a.d = d; a.pk.data = d; a.owns = false;
    b.d = (char *) d + a.bytes; b.pk.data = b.d; b.owns = false;
    m.d = d; m.bytes = tot; m.owns = true; m.raw = false;
    m.pk = a.pk; m.pk.n_out = a.pk.n_out + b.pk.n_out; m.pk.bytes = tot;
    S.dense.push_back(m);
    return m;
}

// types / shapes without a p100e GEMV kernel (IQ4_NL / IQ4_XS / MXFP4 rows need n_in % 256 in the generic kernel)
bool fn_model::needs_raw(uint32_t type, int64_t n_in) {
    if (!fast::has_fast_path(type)) return true;
    if (type == GGML_TYPE_IQ4_NL && n_in % 256 && fast::iq4nl_fast(n_in)) return false;   // the iq4nl kernel (3-bit file's ffn_down experts)
    if ((type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_MXFP4) && n_in % 256) return true;
    return false;
}

// y[T][n_out] = W x: the fast GEMV (T <= 8), the fold GEMM, cuBLAS f32 for f32 rows, or the dequant + cuBLAS fallback
void fn_model::gemm_pk(rank_state & S, const fast::packed_weight & pk, bool raw, const float * x, float * y, int T) {
    const float one = 1.0f, zero = 0.0f;
    // batched forward (docs/FN_MULTICHAT.md piece 4): 8-row slabs, each row keeps its T <= 8 GEMV bits. P100E_FN_MC_EXACT=0
    // (default, speed): only weights without a fold-GEMM path (q8n, raw, f16: whole-weight dequant above 8 rows) take slabs;
    // packed quant weights run every batch row in one fold GEMM (the weight read once per step, rows no longer bit-equal to solo)
    if (T > 8 && (slab_ || (bat_ && !mc_exact() && (pk.layout == fast::LAYOUT_Q8N || raw || pk.type == GGML_TYPE_F16)))) {
        for (int r0 = 0; r0 < T; r0 += 8)
            gemm_pk(S, pk, raw, x + (size_t) r0 * pk.n_in, y + (size_t) r0 * pk.n_out, std::min(8, T - r0));
        return;
    }
    if (pk.layout == fast::LAYOUT_Q8N) {   // P100E_FN_HC_Q8N: the f16 copy's path, same weights (fnhc::q8n)
        if (T <= 8 && fnhc::q8n_gemv(pk.data, x, y, T, pk.n_in, pk.n_out, 0.0f, S.s)) return;
        if ((size_t) pk.n_in * pk.n_out * 4 > S.w_scratch_bytes) throw std::runtime_error("fn_model: q8n weight larger than w_scratch");
        fnhc::q8n_to_f32(pk.data, S.w_scratch, pk.n_in, pk.n_out, S.s);
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) pk.n_out, T, (int) pk.n_in, &one, S.w_scratch, (int) pk.n_in, x, (int) pk.n_in, &zero, y, (int) pk.n_out));
        return;
    }
    if (raw || (pk.type == GGML_TYPE_F16 && T > 8)) {
        const int64_t n = pk.n_in * pk.n_out;
        if ((size_t) n * 4 > S.w_scratch_bytes) throw std::runtime_error("fn_model: fallback weight larger than w_scratch");
        dequant_f32(pk.type, pk.data, S.w_scratch, n, S.s);
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) pk.n_out, T, (int) pk.n_in, &one, S.w_scratch, (int) pk.n_in, x, (int) pk.n_in, &zero, y, (int) pk.n_out));
        return;
    }
    // P100E_FN_HC_F16S=1: narrow f16 rows (hc up's f16 copy, PLE) with x staged per block, same bits
    static const bool f16s = getenv("P100E_FN_HC_F16S") && atoi(getenv("P100E_FN_HC_F16S")) != 0;
    if (T <= 8 && f16s && pk.type == GGML_TYPE_F16 && pk.layout == fast::LAYOUT_RAW && fnhc::f16s_gemv(pk.data, x, y, T, pk.n_in, pk.n_out, S.s)) return;
    if (T <= 8) { fast::matvec(pk, x, y, T, S.mv_scratch, S.s); return; }
    if (pk.type == GGML_TYPE_F32) {
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) pk.n_out, T, (int) pk.n_in, &one, (const float *) pk.data, (int) pk.n_in, x, (int) pk.n_in, &zero, y, (int) pk.n_out));
        return;
    }
    // large chunks: f16 cuBLAS with f32 accumulate (P100E_FN_GEMM_T = min rows; 0 = always the fold GEMM).
    // On Pascal (sm_60, no tensor cores) the fold GEMM beats cuBLAS fp16, so default 0; on cc >= 7.0 (RTX 3070 sm_86)
    // Tensor Cores crush fold_gemm, so default 16 unless P100E_FN_GEMM_T overrides it.
    static const int cublas_env = getenv("P100E_FN_GEMM_T") ? atoi(getenv("P100E_FN_GEMM_T")) : -1;
    const int cublas_min_t = cublas_env >= 0 ? cublas_env : (S.has_tc ? 16 : 0);
    if (cublas_min_t > 0 && T >= cublas_min_t && pk.type != GGML_TYPE_F16) {
        fast::gemm_packed_cublas32(pk, x, y, T, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
        return;
    }
    fast::gemm_packed(pk, x, y, T, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
}

const float * fn_model::small(rank_state & S, const std::string & name, bool required) {
    auto it = S.f.find(name);
    if (it != S.f.end()) return it->second;
    const gguf_tensor * t = g_.find(name);
    if (!t) { if (required) throw std::runtime_error("fn_model: missing tensor " + name); return nullptr; }
    float * d = nullptr;
    CK(cudaMalloc(&d, t->nelements() * 4));
    if (t->nbytes > S.qstage_bytes) throw std::runtime_error("fn_model: small tensor too large " + name);
    h2d(S, S.qstage, t->data, t->nbytes);
    dequant_f32(t->type, S.qstage, d, t->nelements(), S.s);
    CK(cudaStreamSynchronize(S.s));
    S.f[name] = d;
    load_dbg2(name.c_str(), (size_t) t->nelements() * 4);
    return d;
}

// this rank's share of the layer's experts: hot local ids [r*HOTR, (r+1)*HOTR) resident on the GPU (packed), every other
// hot/cold expert owned by this rank (cold local id % R == r; hot ids past R*HOTR also go here) packed in pinned host RAM
static size_t g_host_pinned_bytes = 0, g_host_pageable_bytes = 0;   // expert host memory by kind (reported at load end)
static int64_t g_ram_reserve_mb = 0;   // host-RAM reserve of the loading model (ram_guard.h; set by fn_model::load)
static void host_alloc_impl(fn_model_expert_set_alloc_tag *, void ** p, size_t bytes, bool pin, bool * pinned) {
    std::string why;   // every host expert allocation, pinned or not, must leave the reserve free (checked strictly, now)
    if (!ram_check(bytes, ram_available_bytes(), g_ram_reserve_mb, "a host expert set", why)) throw std::runtime_error("fn_model: " + why);
    if (pin) { cudaError_t e = cudaMallocHost(p, bytes); if (e == cudaSuccess) { *pinned = true; g_host_pinned_bytes += bytes; return; } (void) cudaGetLastError(); }
    g_host_pageable_bytes += bytes;
    *p = malloc(bytes);
    if (!*p) throw std::runtime_error("fn_model: host allocation failed");
    *pinned = false;
}

// P100E_FN_OWNER=heat (fn_model.h): a snake deal over the layer's rank order (0, 1, .., R-1, R-1, .., 0, 0, ..), so the
// ranks' shares of the routed rows stay close at every depth of the order. cap (non-adaptive): resident slots per rank,
// filled first by the hottest experts (a rank whose slots are full is skipped), then the rest dealt to the host sets
void fn_model::heat_split(int fil, int R, const std::vector<int> & cap, std::vector<int8_t> & owner, std::vector<int8_t> & res) const {
    owner.assign(NEXP_, 0); res.assign(NEXP_, -1);
    const int32_t * ord = rank_order_.data() + (size_t) fil * NEXP_;
    auto snake = [R](int k) { const int q = k % R; return (k / R) % 2 == 0 ? q : R - 1 - q; };
    int i = 0;
    if (!cap.empty()) {
        std::vector<int> left(R, 0);
        int tot = 0;
        for (int q = 0; q < R; ++q) { left[q] = std::max(0, q < (int) cap.size() ? cap[q] : 0); tot += left[q]; }
        tot = std::min(tot, NEXP_);
        for (int k = 0; i < tot; ++k) {
            const int q = snake(k);
            if (left[q] <= 0) continue;
            const int e = ord[i++];
            owner[e] = (int8_t) q; res[e] = (int8_t) q; --left[q];
        }
    }
    for (int k = 0; i < NEXP_; ++k) owner[ord[i++]] = (int8_t) snake(k);
}

void fn_model::load_experts(rank_state & S, int r, int il) {
    layer_w & L = S.lw[il];
    const int R = (int) rk_.size();
    const int fil = file_layer(il);   // the file's block index (the draft block under a debug layer limit: blk.<file L>)
    const int n_hot = hot_count_[fil], n_cold = NEXP_ - n_hot;
    // resident hot local ids of rank r: [h0, h0 + HOTR) with per-rank counts (opts::rank_slots; equal counts = the
    // original r * HOTR ranges); host hot = ids past every rank's range, h % R == r
    int HOTR = o_.hot_per_rank < 0 ? (n_hot + R - 1) / R : o_.hot_per_rank, h0 = r * HOTR, hall = R * HOTR;
    if (!slots_.empty()) {
        h0 = 0; hall = 0;
        for (int q = 0; q < R; ++q) { const int c = slots_[q] < 0 ? HOTR : slots_[q]; if (q < r) h0 += c; hall += c; }
        HOTR = slots_[r] < 0 ? HOTR : slots_[r];
    }
    const gguf_tensor * map = g_.find(bn(fil, "ffn_exp_map"));
    std::vector<int32_t> ident;   // unsplit file: hot local id == expert id, no cold group
    if (!map) {
        if (n_hot != NEXP_) throw std::runtime_error("fn_model: missing ffn_exp_map " + std::to_string(il));
        ident.resize((size_t) 2 * NEXP_, -1);
        for (int e = 0; e < NEXP_; ++e) ident[e] = e;
    } else if (map->type != GGML_TYPE_I32 || map->ne[0] != NEXP_ || map->ne[1] != 2) throw std::runtime_error("fn_model: bad ffn_exp_map " + std::to_string(il));
    const int32_t * mp = map ? (const int32_t *) map->data : ident.data();   // row 0: hot local id, row 1: cold local id (-1 = the other group)
    L.hot_map.assign(NEXP_, -1); L.cold_map.assign(NEXP_, -1);
    // resident set: the hot local ids of this rank; host set: the rest of this rank's hot ids + its cold ids
    std::vector<int> res_hot, host_hot, host_cold;
    bool cold_all = n_hot == NEXP_;
    for (int e = 0; e < NEXP_ && cold_all; ++e) cold_all = mp[NEXP_ + e] >= 0;
    // P100E_FN_OWNER=heat: owner / resident rank of every expert from the rank order
    std::vector<int8_t> hown, hres;
    bool all_hot = n_hot == NEXP_;
    for (int e = 0; e < NEXP_ && all_hot; ++e) all_hot = mp[e] >= 0;
    const bool heat = heat_layer(fil) && R > 1;
    int n_own = 0;   // adaptive: experts this rank owns
    if (adapt_layer(cold_all)) {
        // every expert exists in both types: this rank owns experts e % R == r (P100E_FN_OWNER=heat: the heat deal); the
        // best-ranked of them start resident (hot local id == e for an all-hot file), the low-bit copies of all its
        // experts stay pinned in RAM
        if (heat) heat_split(fil, R, {}, hown, hres);
        auto mine = [&](int e) { return heat ? hown[e] == r : e % R == r; };
        const int slots = !slots_.empty() && slots_[r] >= 0 ? slots_[r] : o_.hot_per_rank > 0 ? o_.hot_per_rank : 72;
        for (int i = 0; i < NEXP_ && (int) res_hot.size() < slots; ++i) {
            const int e = rank_order_[(size_t) fil * NEXP_ + i];
            if (mine(e)) res_hot.push_back(mp[e]);
        }
        for (int e = 0; e < NEXP_; ++e) if (mine(e)) { host_cold.push_back(mp[NEXP_ + e]); ++n_own; }
        // P100E_FN_ADAPT_Q4: the hot (Q4) copy of every own expert instead, resident ones too (a swapped-out expert
        // is then staged at 4 bits, and promotions copy from it)
        if (adapt_q4_) { host_hot.clear(); for (int e = 0; e < NEXP_; ++e) if (mine(e)) host_hot.push_back(mp[e]); host_cold.clear(); }
        // promotions (promo_start) read the hot tensors at expert id e: each must hold all NEXP_ experts
        for (const char * tn : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            if (const gguf_tensor * t = g_.find(bn(fil, tn)); t && t->ne[2] < NEXP_) throw std::runtime_error("fn_model: " + bn(fil, tn) + " holds fewer experts than the model");
        L.adaptive = true;
        L.adapt_q4 = adapt_q4_;
        if (L.adapt_q4) L.inflight.assign(NEXP_, 0);   // a promotion in flight (not a candidate again until it lands)
        L.cnt.assign(NEXP_, 0.0f);
    } else if (heat && all_hot) {
        // P100E_FN_OWNER=heat, non-adaptive: the hottest experts fill every rank's resident slots (snake deal), the rest
        // are dealt to the host sets; ascending hot local ids as below (no cold group: every expert has its hot copy)
        std::vector<int> cap(R);
        for (int q = 0; q < R; ++q) cap[q] = slots_.empty() ? HOTR : (slots_[q] < 0 ? (o_.hot_per_rank < 0 ? (n_hot + R - 1) / R : o_.hot_per_rank) : slots_[q]);
        heat_split(fil, R, cap, hown, hres);
        for (int e = 0; e < NEXP_; ++e) {
            if (hres[e] == r) res_hot.push_back(mp[e]);
            else if (hres[e] < 0 && hown[e] == r) host_hot.push_back(mp[e]);
        }
        std::sort(res_hot.begin(), res_hot.end()); std::sort(host_hot.begin(), host_hot.end());
        for (int c = 0; c < n_cold; ++c) if ((c % R) == r) host_cold.push_back(c);   // (n_cold = 0 here)
    } else {
        if (heat && il == 0 && r == 0) printf("fn_model: P100E_FN_OWNER=heat: layers whose experts lack a hot copy keep the id-parity split\n");
        for (int h = 0; h < n_hot; ++h) {
            if (h >= h0 && h < h0 + HOTR) res_hot.push_back(h);
            else if (h >= hall && (h % R) == r) host_hot.push_back(h);
        }
        for (int c = 0; c < n_cold; ++c) if ((c % R) == r) host_cold.push_back(c);
    }
    auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    auto dims = [&](expert_set & es, const char * tname, const std::vector<int> & ids) -> const gguf_tensor * {
        const gguf_tensor * t = g_.find(bn(fil, tname));
        if (!t) throw std::runtime_error("fn_model: missing " + bn(fil, tname));
        // the ids (hot / cold local ids from ffn_exp_map) become byte offsets into t: each must name one of its experts
        for (int id : ids) if (id < 0 || id >= t->ne[2]) throw std::runtime_error("fn_model: expert id " + std::to_string(id) + " outside " + bn(fil, tname));
        es.type = t->type; es.n_in = t->ne[0]; es.n_out = t->ne[1]; es.n = (int) ids.size();
        es.row_bytes = (size_t) tensor_nbytes(t->type, t->ne) / ((size_t) t->ne[1] * t->ne[2]);
        es.bytes = es.row_bytes * (size_t) es.n_out;
        es.raw = needs_raw(t->type, es.n_in);
        return t;
    };
    // resident set: device [n][bytes] per projection, packed in place
    // ask the OS to page in the selected expert rows in bulk before they are copied: a cold file cache otherwise faults
    // them in 4 KB at a time (a SATA disk fell to ~38 MB/s after a large copy evicted the cache)
    auto prefetch_ids = [&](const gguf_tensor * t, const std::vector<int> & ids, size_t bytes) {
#ifdef _WIN32
        // off by default: the expert bytes are read with ReadFile (gguf_file::read_at); paging them through the mapping as
        // well doubled the disk traffic and starved those reads
        static const bool pf_on = getenv("P100E_FN_LOAD_PREFETCH") && atoi(getenv("P100E_FN_LOAD_PREFETCH")) != 0;
        if (!pf_on || ids.empty()) return;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        for (size_t k = 0; k < ids.size(); ++k) {   // consecutive ids coalesce into one range
            if (!ranges.empty() && (char *) ranges.back().VirtualAddress + ranges.back().NumberOfBytes == (char *) t->data + (size_t) ids[k] * bytes) ranges.back().NumberOfBytes += bytes;
            else ranges.push_back({(void *) (t->data + (size_t) ids[k] * bytes), bytes});
        }
        PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);   // best effort
#else
        (void) t; (void) ids; (void) bytes;
#endif
    };
    auto load_device = [&](expert_set & es, const char * tname, const std::vector<int> & ids) {
        const gguf_tensor * t = dims(es, tname, ids);
        prefetch_ids(t, ids, es.bytes);
        es.stride = es.bytes;
        if (es.n == 0) return;
        CK(cudaMalloc(&es.base, es.bytes * es.n));
        es.pk.resize(es.n);
        for (int j = 0; j < es.n; ++j) {
            char * dst = es.base + (size_t) j * es.bytes;
            const uint8_t * src = t->data + (size_t) ids[j] * es.bytes;
            if (es.bytes <= HBOUNCE_) { g_.read_at(S.hbounce, src, es.bytes); src = (const uint8_t *) S.hbounce; }
            CK(cudaMemcpyAsync(dst, src, es.bytes, cudaMemcpyHostToDevice, S.s));
            if (src == (const uint8_t *) S.hbounce) CK(cudaStreamSynchronize(S.s));
            if (es.raw) { fast::packed_weight & pk = es.pk[j]; pk.type = es.type; pk.n_in = es.n_in; pk.n_out = es.n_out; pk.data = dst; pk.bytes = es.bytes; pk.layout = fast::LAYOUT_RAW; es.layout = fast::LAYOUT_RAW; continue; }
            es.pk[j] = fast::pack_weight(t->type, dst, es.n_in, es.n_out, S.s);
            if (!es.pk[j].data) throw std::runtime_error(std::string("fn_model: no GEMV path for expert type ") + get_type_info(t->type).name);
            es.layout = es.pk[j].layout;
        }
    };
    // host set: ONE record per expert = gate | up | down (each 256-aligned) in one pinned buffer, so a staged expert is a
    // single PCIe copy (three ~0.5 MB copies ran at ~6 GB/s on the P100s, DMA setup bound); packed via the staging buffer
    auto load_host = [&](expert_set & g, expert_set & u, expert_set & d, const char * tg, const char * tu, const char * td, const std::vector<int> & ids) {
        const gguf_tensor * t3[3] = {dims(g, tg, ids), dims(u, tu, ids), dims(d, td, ids)};
        expert_set * es3[3] = {&g, &u, &d};
        const size_t stride = al(g.bytes) + al(u.bytes) + al(d.bytes);
        if (ids.empty()) return;
        for (int k = 0; k < 3; ++k) prefetch_ids(t3[k], ids, es3[k]->bytes);
        if (stride > S.qstage_bytes / 2) throw std::runtime_error("fn_model: expert record larger than half the staging arena (P100E_FN_STAGE_MB)");
        static const bool ldbg = getenv("P100E_FN_LOAD_DEBUG") != nullptr;
        if (ldbg) { printf("  load_host %s: %zu experts x %zu B, pinned alloc...\n", tg, ids.size(), stride); fflush(stdout); }
        host_alloc_impl(nullptr, (void **) &g.base, stride * ids.size(), o_.pin_host, &g.pinned);
        if (ldbg) { printf("  load_host %s: alloc done (pinned %d)\n", tg, (int) g.pinned); fflush(stdout); }
        g.owner = true; g.stride = stride;
        u.base = g.base + al(g.bytes); u.stride = stride; u.pinned = g.pinned; u.owner = false;
        d.base = u.base + al(u.bytes); d.stride = stride; d.pinned = g.pinned; d.owner = false;
        for (int k = 0; k < 3; ++k) {
            expert_set & es = *es3[k]; const gguf_tensor * t = t3[k];
            for (int j = 0; j < es.n; ++j) {
                char * dst = es.base + (size_t) j * stride;
                const uint8_t * src = t->data + (size_t) ids[j] * es.bytes;
                if (es.raw) { g_.read_at(dst, src, es.bytes); es.layout = fast::LAYOUT_RAW; continue; }
                // pack on the device, keep the packed bytes on the host (the fast layout is a byte permutation of the row set)
                using clk = std::chrono::steady_clock;
                static double t_read = 0, t_h2d = 0, t_pack = 0, t_sync = 0;
                auto t0 = clk::now();
                if (es.bytes <= HBOUNCE_) { g_.read_at(S.hbounce, src, es.bytes); src = (const uint8_t *) S.hbounce; }
                auto t1 = clk::now();
                CK(cudaMemcpyAsync(S.qstage, src, es.bytes, cudaMemcpyHostToDevice, S.s));
                CK(cudaStreamSynchronize(S.s));
                auto t2 = clk::now();
                fast::packed_weight pk = fast::pack_weight(t->type, S.qstage, es.n_in, es.n_out, S.s);
                if (!pk.data) throw std::runtime_error(std::string("fn_model: no GEMV path for host expert type ") + get_type_info(t->type).name);
                es.layout = pk.layout;
                auto t3 = clk::now();
                CK(cudaMemcpyAsync(dst, S.qstage, es.bytes, cudaMemcpyDeviceToHost, S.s));
                CK(cudaStreamSynchronize(S.s));
                auto t4 = clk::now();
                t_read += std::chrono::duration<double, std::milli>(t1 - t0).count(); t_h2d += std::chrono::duration<double, std::milli>(t2 - t1).count();
                t_pack += std::chrono::duration<double, std::milli>(t3 - t2).count(); t_sync += std::chrono::duration<double, std::milli>(t4 - t3).count();
                if (ldbg && (j % 64 == 0 || j == es.n - 1)) {
                    printf("  load_host %s: expert %d/%d  cumulative ms: read %.0f h2d %.0f pack %.0f d2h+sync %.0f\n", k == 0 ? tg : k == 1 ? tu : td, j, es.n, t_read, t_h2d, t_pack, t_sync); fflush(stdout);
                }
            }
        }
    };
    // resident hot experts
    load_device(L.hot_gate, "ffn_gate_exps.weight", res_hot);
    load_device(L.hot_up,   "ffn_up_exps.weight",   res_hot);
    load_device(L.hot_down, "ffn_down_exps.weight", res_hot);
    // host experts: this rank's cold ids (+ hot ids without a resident slot); two record sets (different types)
    if (n_cold > 0 || cold_all)   // an unsplit layer has no cold tensors
        load_host(L.cold_gate, L.cold_up, L.cold_down, "ffn_gate_exps_cold.weight", "ffn_up_exps_cold.weight", "ffn_down_exps_cold.weight", host_cold);
    if (!host_hot.empty()) load_host(L.hhot_gate, L.hhot_up, L.hhot_down, "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", host_hot);
    L.slot_expert.assign(res_hot.size(), -1); L.slot_busy.assign(res_hot.size(), 0);
    for (int e = 0; e < NEXP_; ++e) {
        const int h = mp[e], c = mp[NEXP_ + e];
        if (h >= 0) {
            auto it = std::find(res_hot.begin(), res_hot.end(), h);
            if (it != res_hot.end()) { L.hot_map[e] = (int) (it - res_hot.begin()); L.slot_expert[L.hot_map[e]] = e; }
            if (L.adapt_q4 || (it == res_hot.end() && !L.adaptive)) {   // Q4 adaptive: every own expert, resident ones too
                auto jt = std::find(host_hot.begin(), host_hot.end(), h);
                if (jt != host_hot.end()) L.hhot_map_set(e, (int) (jt - host_hot.begin()));
            }
        }
        if (c >= 0 && (h < 0 || L.adaptive)) {   // adaptive: the low-bit copy of every own expert, resident ones too
            auto it = std::find(host_cold.begin(), host_cold.end(), c);
            if (it != host_cold.end()) L.cold_map[e] = (int) (it - host_cold.begin());
        }
    }
    if (L.adapt_q4) {
        // promo_land_q4 copies a packed host record into a slot as it is: the slot's packed form must be the same bytes
        const expert_set * hs[3] = {&L.hot_gate, &L.hot_up, &L.hot_down}, * hh[3] = {&L.hhot_gate, &L.hhot_up, &L.hhot_down};
        for (int k = 0; k < 3; ++k) {
            if (hh[k]->n != n_own || hh[k]->type != hs[k]->type || hh[k]->bytes != hs[k]->bytes || hh[k]->raw != hs[k]->raw)
                throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: host Q4 set of layer " + std::to_string(il) + " does not match its resident set");
            for (int j = 0; j < hs[k]->n; ++j)
                if (hs[k]->pk[j].layout != hh[k]->layout || hs[k]->pk[j].data != hs[k]->base + (size_t) j * hs[k]->stride)
                    throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: resident slot layout differs from the host record's (layer " + std::to_string(il) + "): set P100E_FN_ADAPT_Q4=0");
        }
        for (int e = 0; e < NEXP_; ++e) if (L.cold_map[e] >= 0) throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: a cold copy was mapped");
    }
}

// ---- asynchronous promotions ----
static size_t al256(size_t b) { return (b + 255) & ~(size_t) 255; }

void fn_model::promo_start() {
    if (promo_thread_.joinable() || !promo_threads_.empty()) return;
    const layer_w & L0 = rk_[0].lw[lb_];   // this node's first layer (pipe mode: not always layer 0)
    promo_bytes_ = al256(L0.hot_gate.bytes) + al256(L0.hot_up.bytes) + al256(L0.hot_down.bytes);
    if (const char * e = getenv("P100E_FN_PROMO_THREADS")) promo_nthreads_ = std::max(0, std::min(8, atoi(e)));
    if (promo_nthreads_ > 0) {
        // direct reads: each slice lands with its page-aligned span (<= its bytes rounded up to a page, + one page)
        auto span = [](size_t b) { const size_t A = gguf_direct_reader::ALIGN; return ((b + A - 1) & ~(A - 1)) + A; };
        promo_bytes_ = span(L0.hot_gate.bytes) + span(L0.hot_up.bytes) + span(L0.hot_down.bytes);
    }
    const int n = 96;   // ring entries (~270 MB pinned at 2.8 MB per expert)
    ring_.resize(n);
    for (auto & r : ring_) {
        CK(cudaMallocHost(&r.buf, promo_bytes_));
        for (int k = 0; k < (int) rk_.size() && k < 2; ++k) { CK(cudaSetDevice(rk_[k].dev)); CK(cudaEventCreateWithFlags(&r.done[k], cudaEventDisableTiming)); }
    }
    adapt_async_ = getenv("P100E_FN_ADAPT_ASYNC") && atoi(getenv("P100E_FN_ADAPT_ASYNC")) != 0;
    if (adapt_async_)
        for (auto & S : rk_) {
            CK(cudaSetDevice(S.dev));
            int lo = 0, hi = 0;
            CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CK(cudaStreamCreateWithPriority(&S.ps, cudaStreamNonBlocking, lo));
            CK(cudaEventCreateWithFlags(&S.ps_ev, cudaEventDisableTiming));
            for (auto & L : S.lw) L.inflight.assign(NEXP_, 0);
        }
    CK(cudaSetDevice(rk_[0].dev));
    promo_stop_ = false;
    if (promo_nthreads_ > 0) {
        for (int i = 0; i < promo_nthreads_; ++i) promo_threads_.emplace_back([this, i] { promo_worker_direct(i); });
        printf("fn_model: promotions: %d reader threads, unbuffered direct reads (P100E_FN_PROMO_THREADS)\n", promo_nthreads_); fflush(stdout);
    } else promo_thread_ = std::thread([this] { promo_worker(); });
}

// P100E_FN_PROMO_THREADS: one of N readers. Its own unbuffered handle; each slice's page-aligned covering span is read
// straight into the (page-aligned, pinned) ring entry at a page-aligned offset, p.off[k] = where the slice starts in it.
// No PrefetchVirtualMemory: the bytes never pass the page cache (which keeps the PLE table and the rest cached).
// A failed direct read (or no direct handle) falls back to gguf_file::read_at for that slice.
void fn_model::promo_worker_direct(int id) {
    (void) id;
    const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    constexpr uint64_t A = gguf_direct_reader::ALIGN;
    gguf_direct_reader rd(g_.path());
    while (true) {
        promo p;
        {
            std::unique_lock<std::mutex> lk(promo_mu_);
            promo_cv_.wait(lk, [&] { return promo_stop_ || !promo_todo_.empty(); });
            if (promo_stop_) return;
            p = promo_todo_.front(); promo_todo_.pop_front();
        }
        int ri = -1;   // a free ring entry (several readers: claimed with a compare-exchange)
        while (ri < 0) {
            for (int i = 0; i < (int) ring_.size(); ++i) {
                bool f = false;
                if (ring_[i].used.compare_exchange_strong(f, true)) { ri = i; break; }
            }
            if (ri < 0) {
                { std::lock_guard<std::mutex> lk(promo_mu_); if (promo_stop_) return; }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        char * dst = ring_[ri].buf;
        const layer_w & L = rk_[p.rank].lw[p.il];
        const expert_set * sets[3] = {&L.hot_gate, &L.hot_up, &L.hot_down};
        size_t cap = 0;   // page-aligned start of this slice's span in the entry
        int64_t nb = 0;
        for (int k = 0; k < 3; ++k) {
            const gguf_tensor * t = g_.find(bn(file_layer(p.il), names[k]));
            const uint8_t * src = t->data + (size_t) p.e * sets[k]->bytes;
            const size_t n = sets[k]->bytes;
            const uint64_t off = g_.offset_of(src), o0 = off & ~(A - 1), o1 = (off + n + A - 1) & ~(A - 1);
            if (rd.ok() && &g_.path_of(src) == &g_.path() && rd.read(dst + cap, o0, (size_t) (o1 - o0), (size_t) (off + n - o0))) {   // (a split shard's tensor: read_at)
                p.off[k] = cap + (size_t) (off - o0);
                nb += (int64_t) (o1 - o0);
            } else {
                g_.read_at(dst + cap, src, n);
                p.off[k] = cap;
                nb += (int64_t) n;
            }
            cap += (size_t) ((n + A - 1) & ~(A - 1)) + A;
        }
        promo_rd_ns_ += (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        promo_rd_bytes_ += nb; ++promo_n_;
        p.ring = ri;
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_ready_.push_back(p);
    }
}

// worker: reads the three slices of each queued expert from the memory-mapped GGUF (page faults happen here, off the
// forward's critical path) into a free ring entry, then hands the entry to adapt()
void fn_model::promo_worker() {
    const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    while (true) {
        promo p;
        {
            std::unique_lock<std::mutex> lk(promo_mu_);
            promo_cv_.wait(lk, [&] { return promo_stop_ || !promo_todo_.empty(); });
            if (promo_stop_) return;
            p = promo_todo_.front(); promo_todo_.pop_front();
        }
        // a free ring entry: one whose last copy has finished (the main thread records r.done when it issues the copy)
        int ri = -1;
        while (ri < 0) {
            for (int i = 0; i < (int) ring_.size(); ++i) {
                ring_entry & r = ring_[i];
                if (!r.used) { r.used = true; ri = i; break; }
            }
            if (ri < 0) {
                { std::lock_guard<std::mutex> lk(promo_mu_); if (promo_stop_) return; }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        char * dst = ring_[ri].buf;
        const layer_w & L = rk_[p.rank].lw[p.il];
        const expert_set * sets[3] = {&L.hot_gate, &L.hot_up, &L.hot_down};
        size_t off = 0;
#ifdef _WIN32
        {
            WIN32_MEMORY_RANGE_ENTRY ranges[3];
            for (int k = 0; k < 3; ++k) { const gguf_tensor * t = g_.find(bn(file_layer(p.il), names[k])); ranges[k].VirtualAddress = (void *) (t->data + (size_t) p.e * sets[k]->bytes); ranges[k].NumberOfBytes = sets[k]->bytes; }
            PrefetchVirtualMemory(GetCurrentProcess(), 3, ranges, 0);
        }
#endif
        for (int k = 0; k < 3; ++k) {
            const gguf_tensor * t = g_.find(bn(file_layer(p.il), names[k]));
            g_.read_at(dst + off, t->data + (size_t) p.e * sets[k]->bytes, sets[k]->bytes);   // ReadFile: no mapping faults
            p.off[k] = off;
            off += al256(sets[k]->bytes);
        }
        promo_rd_ns_ += (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        promo_rd_bytes_ += (int64_t) (sets[0]->bytes + sets[1]->bytes + sets[2]->bytes); ++promo_n_;
        p.ring = ri;
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_ready_.push_back(p);
    }
}

// main thread: ring entry -> slot (copy stream), pack (compute stream, after the copy), maps updated; the ring entry
// is released when its copy completes (event polled by the next landing / the worker through r.done)
void fn_model::promo_land(const promo & p) {
    static const bool dbg = getenv("P100E_FN_ADAPT_DEBUG") && atoi(getenv("P100E_FN_ADAPT_DEBUG")) != 0;
    if (dbg) fprintf(stderr, "[land] r%d L%d slot %d <- e%d ring %d\n", p.rank, p.il, p.slot, p.e, p.ring);
    rank_state & S = rk_[p.rank];
    CK(cudaSetDevice(S.dev));
    layer_w & L = S.lw[p.il];
    expert_set * sets[3] = {&L.hot_gate, &L.hot_up, &L.hot_down};
    ring_entry & r = ring_[p.ring];
    if (adapt_async_) {
        // after everything already queued on the compute stream (the only work that may still read the old expert),
        // copy + pack on the promotion stream; the old expert leaves the maps now, the new one in promo_finalize
        CK(cudaEventRecord(S.ps_ev, S.s));
        CK(cudaStreamWaitEvent(S.ps, S.ps_ev, 0));
        for (int k = 0; k < 3; ++k) {
            expert_set & es = *sets[k];
            char * dst = es.base + (size_t) p.slot * es.stride;
            CK(cudaMemcpyAsync(dst, r.buf + p.off[k], es.bytes, cudaMemcpyHostToDevice, S.ps));
            if (es.raw) es.pk[p.slot].data = dst;
            else es.pk[p.slot] = fast::pack_weight(es.type, dst, es.n_in, es.n_out, S.ps);
        }
        CK(cudaEventRecord(r.done[p.rank], S.ps));
        r.landed = false;   // released by promo_finalize, not by adapt()'s generic loop
        const int old = L.slot_expert[p.slot];
        if (old >= 0) L.hot_map[old] = -1;
        L.slot_expert[p.slot] = -1;
        lands_.push_back(p);
        lands_.back().w = lag_win_;   // P100E_FN_ADAPT_LAG: the window it was issued in
        return;
    }
    for (int k = 0; k < 3; ++k) {
        expert_set & es = *sets[k];
        char * dst = es.base + (size_t) p.slot * es.stride;
        CK(cudaMemcpyAsync(dst, r.buf + p.off[k], es.bytes, cudaMemcpyHostToDevice, S.cs));
    }
    CK(cudaEventRecord(r.done[p.rank], S.cs));
    r.landed = true; r.landed_rank = p.rank;
    CK(cudaStreamWaitEvent(S.s, r.done[p.rank], 0));
    for (int k = 0; k < 3; ++k) {
        expert_set & es = *sets[k];
        char * dst = es.base + (size_t) p.slot * es.stride;
        if (es.raw) { es.pk[p.slot].data = dst; continue; }
        es.pk[p.slot] = fast::pack_weight(es.type, dst, es.n_in, es.n_out, S.s);
        if (dbg) fprintf(stderr, "[land]   packed %d\n", k);
    }
    const int old = L.slot_expert[p.slot];
    if (old >= 0) L.hot_map[old] = -1;
    L.hot_map[p.e] = p.slot;
    L.slot_expert[p.slot] = p.e;
    L.slot_busy[p.slot] = 0;
    ++L.swaps;
}

void fn_model::lag_sync(cudaEvent_t ev, int64_t & waits) {
    if (cudaEventQuery(ev) == cudaSuccess) return;
    (void) cudaGetLastError();   // cudaErrorNotReady is not an error
    const auto t0 = std::chrono::steady_clock::now();
    CK(cudaEventSynchronize(ev));
    lag_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++waits;
}

// force: every queued promotion lands now (waiting for its copy), whatever its age. P100E_FN_ADAPT_LAG > 0: a promotion
// lands exactly when it is adapt_lag_ windows old (lag_due), waiting for its copy then if needed;
// off: as soon as a forward / adapt step sees its copy complete (timing).
void fn_model::promo_finalize(bool force) {
    if (lands_.empty()) return;
    std::vector<promo> keep;
    const bool lag = adapt_lag_ > 0;
    for (const promo & p : lands_) {
        CK(cudaSetDevice(rk_[p.rank].dev));
        if (lag && !force && !lag_due(p.w)) { keep.push_back(p); continue; }
        if (lag || force) { lag_sync(p.ring < 0 ? p.ev : ring_[p.ring].done[p.rank], lag_waits_); if (lag) ++lag_lands_; }
        if (p.ring < 0) {   // P100E_FN_ADAPT_Q4: a copy from the pinned Q4 host record (promo_land_q4)
            if (cudaEventQuery(p.ev) != cudaSuccess) { (void) cudaGetLastError(); keep.push_back(p); continue; }
            layer_w & L = rk_[p.rank].lw[p.il];
            L.hot_map[p.e] = p.slot;
            L.slot_expert[p.slot] = p.e;
            L.slot_busy[p.slot] = 0;
            L.inflight[p.e] = 0;
            ++L.swaps;
            rk_[p.rank].q4_pool.push_back(p.ev);
            continue;
        }
        ring_entry & r = ring_[p.ring];
        if (cudaEventQuery(r.done[p.rank]) != cudaSuccess) { (void) cudaGetLastError(); keep.push_back(p); continue; }
        layer_w & L = rk_[p.rank].lw[p.il];
        L.hot_map[p.e] = p.slot;
        L.slot_expert[p.slot] = p.e;
        L.slot_busy[p.slot] = 0;
        if (!L.inflight.empty()) L.inflight[p.e] = 0;
        ++L.swaps;
        r.used = false;
    }
    lands_.swap(keep);
    CK(cudaSetDevice(rk_[0].dev));
}

// P100E_FN_ADAPT_Q4: expert e's packed Q4 record (pinned host, gate | up | down) -> resident slot on the low-priority
// promotion stream, after the compute already queued (the last reader of the old expert). The packed bytes are the
// slot's own form (load_experts checked type, size and layout), so nothing is packed and pk[slot] stays valid. The old
// expert leaves the maps now (it is staged from its own Q4 record meanwhile), the new one joins in promo_finalize.
void fn_model::promo_land_q4(int rank, int il, int slot, int e) {
    rank_state & S = rk_[rank];
    layer_w & L = S.lw[il];
    const int hh = L.hhot_map(e);
    if (hh < 0) throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: promotion of an expert without a host record");
    CK(cudaSetDevice(S.dev));
    if (!S.ps) {
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&S.ps, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&S.ps_ev, cudaEventDisableTiming));
    }
    CK(cudaEventRecord(S.ps_ev, S.s));
    CK(cudaStreamWaitEvent(S.ps, S.ps_ev, 0));
    const char * rec = L.hhot_gate.base + (size_t) hh * L.hhot_gate.stride;
    expert_set * sets[3] = {&L.hot_gate, &L.hot_up, &L.hot_down};
    const expert_set * hs[3] = {&L.hhot_gate, &L.hhot_up, &L.hhot_down};
    for (int k = 0; k < 3; ++k) {
        expert_set & es = *sets[k];
        CK(cudaMemcpyAsync(es.base + (size_t) slot * es.stride, rec + (hs[k]->base - L.hhot_gate.base), es.bytes, cudaMemcpyHostToDevice, S.ps));
        q4_promo_bytes_ += (int64_t) es.bytes;
    }
    promo p{rank, il, slot, e, -1};
    p.w = lag_win_;   // P100E_FN_ADAPT_LAG: the window it was issued in
    if (S.q4_pool.empty()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); S.q4_pool.push_back(ev); }
    p.ev = S.q4_pool.back(); S.q4_pool.pop_back();
    CK(cudaEventRecord(p.ev, S.ps));
    const int old = L.slot_expert[slot];
    if (old >= 0) L.hot_map[old] = -1;
    L.slot_expert[slot] = -1;
    lands_.push_back(p);
    ++q4_promos_;
}

// ---- VRAM lending (P100E_FN_LEND, fn_model.h; struct lend_state above the constructor) ----
// slot s -> address: arena 0, arena 1, then the extra regions in order
char * fn_model::lend_slot_addr(const rank_state & S, int s) const {
    const lend_state::rk & q = lend_->r[(size_t) (&S - rk_.data())];
    if (s < q.n0) return S.pf[0] + (size_t) s * q.sb;
    if (s < 2 * q.n0) return S.pf[1] + (size_t) (s - q.n0) * q.sb;
    int b = 2 * q.n0;
    for (const auto & x : q.xr) { if (s < b + x.second) return x.first + (size_t) (s - b) * q.sb; b += x.second; }
    return nullptr;
}

const char * fn_model::lend_ptr(const rank_state & S, int il, int e) const {
    if (!lend_) return nullptr;
    const lend_state::rk & q = lend_->r[(size_t) (&S - rk_.data())];
    if (q.n == 0 || il >= (int) q.slot_of.size()) return nullptr;
    const int s = q.slot_of[il][e];
    if (s < 0) return nullptr;
    return lend_slot_addr(S, s);
}

void fn_model::lend_init() {
    // default on (P100 MTP 3 26.7 vs ~20.4 tok/s off); =0 turns it off. Not by default with
    // the two-machine modes (fn-pipe, fn-rexp: never measured with lending), where =1 still forces it
    const char * env = getenv("P100E_FN_LEND");
    const bool two_node = pipe() || !o_.rexp_listen.empty();
    if (env ? atoi(env) == 0 : two_node) return;
    const bool quiet = !env;   // default on: no "nothing to lend" note when a rank has no arenas
    lend_ = std::make_unique<lend_state>();
    lend_->r.resize(rk_.size());
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        lend_state::rk & q = lend_->r[r];
        if (!S.pf[0] || !S.pf[1]) {
            if (!quiet) printf("fn_model: P100E_FN_LEND: rank %zu has no prefetch arenas (P100E_FN_PREFETCH_T=0 or max_t below it): nothing to lend\n", r);
            continue;
        }
        for (const layer_w & L : S.lw) {
            if (L.cold_gate.n) q.sb = std::max(q.sb, L.cold_gate.stride);
            if (L.hhot_gate.n) q.sb = std::max(q.sb, L.hhot_gate.stride);
        }
        q.sb = al256(q.sb);
        if (q.sb == 0 || q.sb > S.pf_bytes) continue;
        q.n0 = (int) (S.pf_bytes / q.sb); q.n = 2 * q.n0;
        q.slot_of.assign(S.lw.size(), std::vector<int>(NEXP_, -1));
        q.s_il.assign(q.n, -1); q.s_e.assign(q.n, -1); q.s_pend.assign(q.n, 0);
        q.cnt.resize(S.lw.size());
        for (size_t il = 0; il < S.lw.size(); ++il) if (!S.lw[il].adaptive) q.cnt[il].assign(NEXP_, 0.0f);
        CK(cudaSetDevice(S.dev));
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&q.ls, cudaStreamNonBlocking, lo));
        for (cudaEvent_t * e : {&q.ev_s, &q.ev_cs, &q.ev_ls, &q.ev_m}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        int nl = 0;
        for (const layer_w & L : S.lw) nl += (L.cold_gate.n || L.hhot_gate.n) ? 1 : 0;
        printf("fn_model: rank %zu lends %d decode-only expert slots of %.2f MiB (%.1f per layer) in the 2 x %.0f MiB prefetch arenas (P100E_FN_LEND)\n",
               r, q.n, q.sb / 1048576.0, nl ? (double) q.n / nl : 0.0, S.pf_bytes / 1048576.0);
    }
    CK(cudaSetDevice(rk_[0].dev));
    fflush(stdout);
}

// the arenas back to the prefetch: every lent slot leaves the maps; the arena writes that follow on S.cs wait for the
// compute queued so far (the last reader of a lent record) and for the lending copies still in flight
void fn_model::lend_reclaim(rank_state & S) {
    if (!lend_) return;
    lend_state::rk & q = lend_->r[(size_t) (&S - rk_.data())];
    if (q.n == 0 || (!q.filled && q.pend.empty())) return;
    for (int s = 0; s < q.n; ++s) {
        if (q.s_il[s] >= 0) q.slot_of[q.s_il[s]][q.s_e[s]] = -1;
        q.s_il[s] = q.s_e[s] = -1; q.s_pend[s] = 0;
    }
    for (auto & g : q.pend) q.pool.push_back(g.ev);
    q.pend.clear();
    q.vq.clear(); q.vq_at = 0;
    q.fq.clear(); q.fq_at = 0; q.fs = 0;
    CK(cudaEventRecord(q.ev_s, S.s)); CK(cudaStreamWaitEvent(S.cs, q.ev_s, 0));
    CK(cudaEventRecord(q.ev_ls, q.ls)); CK(cudaStreamWaitEvent(S.cs, q.ev_ls, 0));
    q.filled = false;
    ++q.reclaims;
}

// arena 0 of every rank to the native vision encoder between forwards
bool fn_model::can_borrow_arenas() const {
    if (rk_.empty()) return false;
    for (const auto & S : rk_) if (!S.pf[0] || S.pf_bytes == 0) return false;
    return true;
}
std::vector<fn_model::borrow_mem> fn_model::borrow_arenas() {
    std::vector<borrow_mem> v;
    if (!can_borrow_arenas()) return v;
    for (auto & S : rk_) {
        lend_reclaim(S);   // lent expert slots out of both arenas (no-op without lending)
        CK(cudaSetDevice(S.dev)); CK(cudaDeviceSynchronize());   // no queued reader / copy of the arenas is left
        S.pf_layer[0] = S.pf_layer[1] = -1;                       // the borrower overwrites them
        v.push_back({S.dev, S.pf[0], S.pf_bytes});
    }
    CK(cudaSetDevice(rk_[0].dev));
    return v;
}

// the VRAM-lock prompt buffers (layer-major activations, LM_FFN groups and stream slots) are only
// written by prefill_layer_major, so between prompts they hold decode-only lent expert slots like the prefetch arenas;
// prefill_layer_major hands them back first (lend_reclaim_all). P100E_FN_LEND_LOCK=0 turns this off.
void fn_model::lend_add_lock() {
    if (!lend_ || lm_act_.empty()) return;
    if (const char * e = getenv("P100E_FN_LEND_LOCK"); e && atoi(e) == 0) return;
    for (size_t r = 0; r < rk_.size() && r < lend_->r.size(); ++r) {
        lend_state::rk & q = lend_->r[r];
        if (q.n == 0 || q.sb == 0 || !q.xr.empty()) continue;
        auto add = [&](void * p, size_t b) { const int k = p ? (int) (b / q.sb) : 0; if (k > 0) q.xr.push_back({(char *) p, k}); };
        add(lm_act_[r], (size_t) lm_act_rows_ * HCDIM_ * 4);
        if (r < lmf_.size()) {
            lmf_buf & B = lmf_[r];
            const size_t c = (size_t) B.cap;
            add(B.x, c * E_ * 4); add(B.out, c * E_ * 4); add(B.gx, c * E_ * 4); add(B.gd, c * E_ * 4);
            add(B.ga, c * FFE_ * 4); add(B.gb, c * FFE_ * 4);
            for (auto & sl : B.sl) { add(sl.gx, c * E_ * 4); add(sl.gd, c * E_ * 4); add(sl.ga, c * FFE_ * 4); add(sl.gb, c * FFE_ * 4); }
        }
        int extra = 0;
        for (auto & x : q.xr) extra += x.second;
        if (!extra) continue;
        q.n = 2 * q.n0 + extra;
        q.s_il.assign(q.n, -1); q.s_e.assign(q.n, -1); q.s_pend.assign(q.n, 0);
        printf("fn_model: rank %zu lends %d more decode-only expert slots in the VRAM-lock prompt buffers (%d in all, P100E_FN_LEND_LOCK)\n", r, extra, q.n);
    }
    fflush(stdout);
}

// before a layer-major prompt writes its buffers: every rank's lent slots leave the maps and all
// work that could still read or write a lent slot (compute, lending copies) has finished
void fn_model::lend_reclaim_all() {
    if (!lend_) return;
    bool any = false;
    for (auto & q : lend_->r) any = any || !q.xr.empty();
    if (!any) return;
    for (auto & S : rk_) {
        lend_reclaim(S);
        CK(cudaSetDevice(S.dev)); CK(cudaDeviceSynchronize());
    }
    CK(cudaSetDevice(rk_[0].dev));
}

// decode / verify forward: completed copy groups join the maps; after a reclaim (or at the first decode) the slots are
// filled again: per layer the non-resident experts of this rank best first (adaptive layers: routed-row counts, then the
// file's rank order; others: the rank order), handed out round-robin over the layers (one pass = one copy group, so the
// best experts of every layer are usable first). P100E_FN_LEND_PQ: a priority queue over the layers instead (the layer
// whose next candidate is worth most goes next; equal values = the round-robin order). P100E_FN_LEND_MISS: at most
// P100E_FN_LEND_REFILL slots are refilled (default 0), the rest fill from the misses, and every forward rebuilds the
// victim queue.
namespace {
struct lend_policy {
    bool miss = false, pq = false, split = false, pcount = false;   // pcount: P100E_FN_LEND_PCOUNT, prompt rows count
    int refill = -1;   // slots refilled after a reclaim, -1 = all
    int trickle = 0;   // P100E_FN_LEND_TRICKLE, free slots filled per decode / verify forward after the fill
    int swaps = 0;     // P100E_FN_LEND_SWAPS: refresh swaps per rank per adapt step, best gain first over all layers (0 = no cap)
    float hyst = 1.0f; // P100E_FN_LEND_HYST: a refresh swap needs candidate count > lent count x this (1 = any more-routed one)
    lend_policy() {
        auto on = [](const char * k) { const char * e = getenv(k); return e && atoi(e) != 0; };
        miss = on("P100E_FN_LEND_MISS"); pq = on("P100E_FN_LEND_PQ"); split = on("P100E_FN_SPLIT_LAUNCH"); pcount = on("P100E_FN_LEND_PCOUNT");
        if (miss) refill = 0;
        if (const char * e = getenv("P100E_FN_LEND_REFILL"); e && *e) refill = atoi(e);
        if (const char * e = getenv("P100E_FN_LEND_TRICKLE"); e && *e) trickle = std::max(0, atoi(e));
        if (const char * e = getenv("P100E_FN_LEND_SWAPS"); e && *e) swaps = std::max(0, atoi(e));
        if (const char * e = getenv("P100E_FN_LEND_HYST"); e && *e) hyst = std::max(1.0f, (float) atof(e));
    }
};
lend_policy & lpol_mut() { static lend_policy p; return p; }
const lend_policy & lpol() { return lpol_mut(); }
}

// -1 = P100E_FN_AR_FLAG decides, 0 / 1 = the P100E_FN_AB arm's letter F (set_cache_policy)
static int g_ar_ab = -1;
// test hook (p100e-fn-run P100E_FN_AB): letters M = LEND_MISS, S = SPLIT_LAUNCH, P = LEND_PQ, C = LEND_PCOUNT, R<n> = LEND_REFILL n,
// F = P100E_FN_AR_FLAG
// (static: the policy is process-wide, as its environment variables are)
// P100E_FN_AB arm letter L<n>: P100E_FN_ADAPT_LAG=n for that arm (no L: 0); -1 = the env's value
static int g_ab_lag = -1;

void fn_model::lag_window() {
    if (g_ab_lag >= 0) adapt_lag_ = g_ab_lag;
    ++lag_win_;
}

bool fn_model::set_cpu_mode(const std::string & arm) {
    if (!cpu_ || !cpu_->pool) return false;
    // arm = base[+pf<bytes>][+spin<us>][+smt]
    std::string base = arm.substr(0, arm.find('+'));
    int pf = 0, spin = -1; bool smt = false;   // spin -1: keep P100E_FN_CPU_SPIN_US
    for (size_t p = arm.find('+'); p != std::string::npos; p = arm.find('+', p + 1)) {
        const std::string o = arm.substr(p + 1, arm.find('+', p + 1) == std::string::npos ? std::string::npos : arm.find('+', p + 1) - p - 1);
        if (!o.compare(0, 2, "pf")) pf = atoi(o.c_str() + 2);
        else if (!o.compare(0, 4, "spin")) spin = atoi(o.c_str() + 4);
        else if (o == "smt") smt = true;
        else return false;
    }
    int q8 = 0; bool k16 = false, fast = false;
    if (base == "q8") q8 = 1; else if (base == "q8k") q8 = 2; else if (base == "k16") k16 = true; else if (base == "fast") fast = true;
    else if (base != "i16") return false;
    if (smt != cpu_->pool->smt()) {   // a new pool (threads on the SMT siblings too, or not): the old one is idle here
#ifdef _WIN32
        _putenv_s("P100E_FN_CPU_SMT", smt ? "1" : "0");
#else
        setenv("P100E_FN_CPU_SMT", smt ? "1" : "0", 1);
#endif
        cpu_->pool.reset();
        cpu_->pool = std::make_unique<fn_cpu_pool>();
        printf("fn_model: CPU pool rebuilt: %s\n", cpu_->pool->placement());
    }
    cpu_->pool->set_mode(q8, k16, fast, pf, spin);
    return true;
}

void fn_model::set_cache_policy(const std::string & arm) {
    {
        const size_t l = arm.find('L');
        g_ab_lag = l != std::string::npos ? std::max(0, atoi(arm.c_str() + l + 1)) : 0;
    }
    lend_policy & p = lpol_mut();
    p.miss = arm.find('M') != std::string::npos; p.pq = arm.find('P') != std::string::npos; p.split = arm.find('S') != std::string::npos;
    p.pcount = arm.find('C') != std::string::npos;
    g_ar_ab = arm.find('F') != std::string::npos ? 1 : 0;   // F = P100E_FN_AR_FLAG
    p.refill = p.miss ? 0 : -1;
    const size_t r = arm.find('R');
    if (r != std::string::npos) p.refill = atoi(arm.c_str() + r + 1);
}

float fn_model::lend_val(const rank_state & S, int il, int e) const {
    const layer_w & L = S.lw[il];
    if (L.hot_map[e] >= 0) return -1.0f;   // resident now: the lent copy is never read
    const lend_state::rk & q = lend_->r[(size_t) (&S - rk_.data())];
    const std::vector<float> * C = L.adaptive && !L.cnt.empty() ? &L.cnt : il < (int) q.cnt.size() && !q.cnt[il].empty() ? &q.cnt[il] : nullptr;
    const float c = C ? (*C)[e] : 0.0f;
    const size_t st = L.hhot_map(e) >= 0 ? L.hhot_gate.stride : L.cold_gate.stride;   // the PCIe bytes a miss costs
    return c * (float) ((double) st / (double) q.sb);
}

// P100E_FN_LEND_MISS: a lent slot for the miss (il, e) of a decode / verify forward, nullptr = stage it. The
// victim: the first entry of the victim queue still free or landed, not an expert of this layer's forward (its batches
// read it), and worth less than the miss (lend_val). It leaves the maps now and the miss joins them now: the copy goes
// on S.cs behind ev_m (S.s at this FFN's start, after every earlier reader of the victim), and every later reader is on
// S.s behind this batch's st_ready.
char * fn_model::lend_take(rank_state & S, int il, int e, size_t need, const std::map<int, std::vector<std::pair<int, float>>> & by_e) {
    lend_state::rk & q = lend_->r[(size_t) (&S - rk_.data())];
    if (q.n == 0 || !q.filled || need > q.sb || il >= (int) q.slot_of.size()) return nullptr;
    const float nv = lend_val(S, il, e);
    for (int tries = 0; q.vq_at < q.vq.size() && tries < 64; ++tries) {
        const int s = q.vq[q.vq_at].second;
        const int oil = q.s_il[s], oe = q.s_e[s];
        if (q.s_pend[s] || (oil >= 0 && q.slot_of[oil][oe] != s) || (oil == il && by_e.count(oe))) { ++q.vq_at; continue; }
        if (oil >= 0 && lend_val(S, oil, oe) >= nv) break;   // not admitted (a later, more-routed miss may still take it)
        ++q.vq_at;
        if (oil >= 0) q.slot_of[oil][oe] = -1;
        q.s_il[s] = il; q.s_e[s] = e; q.slot_of[il][e] = s;
        ++q.mfills; ++q.copies;
        return lend_slot_addr(S, s);
    }
    ++q.mnoadmit;
    return nullptr;
}

void fn_model::lend_fill() {
    if (!lend_) return;
    bool refresh = false;
    const lend_policy & P = lpol();
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        lend_state::rk & q = lend_->r[r];
        if (q.n == 0) continue;
        CK(cudaSetDevice(S.dev));
        for (size_t i = 0; i < q.pend.size();) {   // groups complete in queue order
            if (adapt_lag_ > 0) {   // P100E_FN_ADAPT_LAG: by window count (group i of a fill: i / LAG_LEND_G windows later)
                if (!lag_due(q.pend[i].w, q.pend[i].extra)) break;
                lag_sync(q.pend[i].ev, lag_lend_waits_); ++lag_lend_lands_;
            } else
            if (cudaEventQuery(q.pend[i].ev) != cudaSuccess) { (void) cudaGetLastError(); break; }
            for (int s : q.pend[i].slots) { q.s_pend[s] = 0; if (q.s_il[s] >= 0) q.slot_of[q.s_il[s]][q.s_e[s]] = s; }
            q.pool.push_back(q.pend[i].ev);
            q.pend.erase(q.pend.begin() + (long) i);
        }
        auto victims = [&] {   // P100E_FN_LEND_MISS: free slots first, then the landed ones by value, lowest first
            if (!P.miss) return;
            q.vq.clear(); q.vq_at = 0;
            for (int s = 0; s < q.n; ++s) {
                if (q.s_pend[s]) continue;
                if (q.s_il[s] < 0) q.vq.push_back({-2.0f, s});
                else if (q.slot_of[q.s_il[s]][q.s_e[s]] == s) q.vq.push_back({lend_val(S, q.s_il[s], q.s_e[s]), s});
            }
            std::sort(q.vq.begin(), q.vq.end());
        };
        if (q.filled) {   // P100E_FN_ADAPT=0 (no adapt steps): re-rank by the decode counts every adapt_every forwards
            if (!o_.adapt && ++q.since >= o_.adapt_every) { q.since = 0; refresh = true; }
            if (P.trickle > 0 && q.fq_at < q.fq.size()) {   // a few more free slots per forward, best candidates first
                lend_state::grp tg;
                while ((int) tg.slots.size() < P.trickle && q.fq_at < q.fq.size()) {
                    while (q.fs < q.n && (q.s_il[q.fs] >= 0 || q.s_pend[q.fs])) ++q.fs;
                    if (q.fs >= q.n) { q.fq_at = q.fq.size(); break; }   // no free slot left
                    const int il = q.fq[q.fq_at].first, e = q.fq[q.fq_at].second;
                    ++q.fq_at;
                    const layer_w & L = S.lw[il];
                    if (L.hot_map[e] >= 0) continue;   // resident since the fill
                    const int hh = L.hhot_map(e), cl = L.cold_map[e];
                    if (hh < 0 && cl < 0) continue;
                    const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
                    if (G.stride > q.sb) continue;
                    bool dup = false;   // already in a slot (landed or queued: a refresh or a miss took it)
                    for (int t = 0; t < q.n && !dup; ++t) dup = q.s_il[t] == il && q.s_e[t] == e;
                    if (dup) continue;
                    const int ts = q.fs;
                    CK(cudaMemcpyAsync(lend_slot_addr(S, ts), G.base + (size_t) (hh >= 0 ? hh : cl) * G.stride, G.stride, cudaMemcpyHostToDevice, q.ls));
                    q.s_il[ts] = il; q.s_e[ts] = e; q.s_pend[ts] = 1; tg.slots.push_back(ts); ++q.copies; ++q.tfills;
                }
                if (!tg.slots.empty()) {
                    if (q.pool.empty()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); q.pool.push_back(ev); }
                    tg.ev = q.pool.back(); q.pool.pop_back();
                    CK(cudaEventRecord(tg.ev, q.ls));
                    tg.w = lag_win_;
                    q.pend.push_back(std::move(tg));
                }
            }
            victims();
            continue;
        }
        S.pf_layer[0] = S.pf_layer[1] = -1;   // the arenas hold no prefetched layer from here on
        CK(cudaEventRecord(q.ev_s, S.s)); CK(cudaStreamWaitEvent(q.ls, q.ev_s, 0));     // the prompt's arena readers
        CK(cudaEventRecord(q.ev_cs, S.cs)); CK(cudaStreamWaitEvent(q.ls, q.ev_cs, 0));  // its prefetch copies
        const int NL = (int) S.lw.size();
        std::vector<std::vector<int>> cand(NL);
        for (int il = 0; il < NL; ++il) {
            const layer_w & L = S.lw[il];
            if (!owns(il) || L.hot_map.empty()) continue;
            const int fil = file_layer(il);
            const bool ro = (int64_t) rank_order_.size() >= (int64_t) (fil + 1) * NEXP_;
            std::vector<int> pos(NEXP_, INT_MAX);
            if (ro) for (int i = 0; i < NEXP_; ++i) pos[rank_order_[(size_t) fil * NEXP_ + i]] = i;
            std::vector<int> & c = cand[il];
            for (int e = 0; e < NEXP_; ++e) {
                if (L.hot_map[e] >= 0) continue;
                const int hh = L.hhot_map(e), cl = L.cold_map[e];
                if (hh < 0 && cl < 0) continue;   // another rank's expert
                if (!ro) pos[e] = hh >= 0 ? hh : NEXP_ + cl;
                if ((hh >= 0 ? L.hhot_gate.stride : L.cold_gate.stride) > q.sb) continue;
                c.push_back(e);
            }
            // counts: the adaptive layer's, else lending's own decode counts (zero before the first decode: rank order)
            const std::vector<float> * C = L.adaptive && !L.cnt.empty() ? &L.cnt : il < (int) q.cnt.size() && !q.cnt[il].empty() ? &q.cnt[il] : nullptr;
            if (P.pq) {   // by value (count x record bytes), then the rank order
                std::vector<float> v(NEXP_, 0.0f);
                for (int e : c) v[e] = lend_val(S, il, e);
                std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : pos[a] < pos[b]; });
            } else
            std::stable_sort(c.begin(), c.end(), [&](int a, int b) {
                if (C && (*C)[a] != (*C)[b]) return (*C)[a] > (*C)[b];
                return pos[a] < pos[b];
            });
        }
        const int lim = P.refill < 0 ? q.n : std::min(q.n, P.refill);   // P100E_FN_LEND_MISS: the rest fill from the misses
        int s = 0, ngrp = 0;
        std::vector<int> used(NL, 0);   // candidates of each layer taken by this fill
        lend_state::grp g;
        auto put = [&](int il, int e) {
            ++used[il];
            const layer_w & L = S.lw[il];
            const int hh = L.hhot_map(e);
            const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
            char * dst = lend_slot_addr(S, s);
            CK(cudaMemcpyAsync(dst, G.base + (size_t) (hh >= 0 ? hh : L.cold_map[e]) * G.stride, G.stride, cudaMemcpyHostToDevice, q.ls));
            q.s_il[s] = il; q.s_e[s] = e; q.s_pend[s] = 1; g.slots.push_back(s); ++s; ++q.copies;
        };
        auto close = [&] {
            if (g.slots.empty()) return;
            if (q.pool.empty()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); q.pool.push_back(ev); }
            g.ev = q.pool.back(); q.pool.pop_back();
            CK(cudaEventRecord(g.ev, q.ls));
            g.w = lag_win_; g.extra = ngrp++ / lag_lend_g_;   // P100E_FN_ADAPT_LAG
            q.pend.push_back(std::move(g));
            g = lend_state::grp();
        };
        if (P.pq) {   // max-heap of (next candidate's value, -its index, -layer): equal values pop in round-robin order
            std::priority_queue<std::tuple<float, int, int>> h;
            for (int il = 0; il < NL; ++il) if (!cand[il].empty()) h.push({lend_val(S, il, cand[il][0]), 0, -il});
            while (s < lim && !h.empty()) {
                const auto [v, ni, nil] = h.top(); h.pop();
                const int il = -nil, idx = -ni;
                put(il, cand[il][idx]);
                if (idx + 1 < (int) cand[il].size()) h.push({lend_val(S, il, cand[il][idx + 1]), -(idx + 1), -il});
                if ((int) g.slots.size() >= NL) close();   // copy groups of about one round each
            }
            close();
        } else {
            for (size_t pass = 0; s < lim; ++pass) {
                for (int il = 0; il < NL && s < lim; ++il) {
                    if (pass >= cand[il].size()) continue;
                    put(il, cand[il][pass]);
                }
                if (g.slots.empty()) break;   // every candidate of every layer is lent
                close();
            }
        }
        q.fq.clear(); q.fq_at = 0; q.fs = s;
        if (P.trickle > 0 && s < q.n) {   // the candidates not taken, round-robin over the layers
            const size_t cap = 2 * (size_t) q.n;
            for (size_t pass = 0; q.fq.size() < cap; ++pass) {
                bool any = false;
                for (int il = 0; il < NL && q.fq.size() < cap; ++il) {
                    const size_t i = (size_t) used[il] + pass;
                    if (i >= cand[il].size()) continue;
                    q.fq.push_back({il, cand[il][i]}); any = true;
                }
                if (!any) break;
            }
        }
        q.filled = true; q.since = 0;
        ++q.fills;
        victims();
    }
    CK(cudaSetDevice(rk_[0].dev));
    if (refresh) lend_refresh();
}

// adapt(): adaptive layers re-rank their ready lent slots by the routed-row counts (before they decay): a lent expert
// that became resident, or one routed less than the best unlent candidate, gives its slot to it (<= adapt_max per layer)
void fn_model::lend_refresh() {
    if (!lend_) return;
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        lend_state::rk & q = lend_->r[r];
        if (q.n == 0 || !q.filled) continue;
        bool waited = false;
        lend_state::grp g;
        struct swp { float gain; int il, s, e; };
        std::vector<swp> picks;   // P100E_FN_LEND_SWAPS: this rank's candidate swaps of every layer
        std::vector<std::vector<int>> mine(S.lw.size());   // assigned slots per layer (ready or not)
        for (int s = 0; s < q.n; ++s) if (q.s_il[s] >= 0) mine[q.s_il[s]].push_back(s);
        for (int il = 0; il < (int) S.lw.size(); ++il) {
            layer_w & L = S.lw[il];
            // routed-row counts: the adaptive layer's own (decayed by adapt()), else lending's decode counts (decayed here)
            std::vector<float> * own = il < (int) q.cnt.size() && !q.cnt[il].empty() ? &q.cnt[il] : nullptr;
            const std::vector<float> * C = L.adaptive && !L.cnt.empty() ? &L.cnt : own;
            struct decay { std::vector<float> * c; ~decay() { if (c) for (float & v : *c) v *= 0.5f; } } dk{C == own ? own : nullptr};
            if (!C || mine[il].empty()) continue;
            const std::vector<float> & cn = *C;
            std::vector<char> lent(NEXP_, 0);
            for (int s : mine[il]) lent[q.s_e[s]] = 1;
            std::vector<std::pair<float, int>> vict, cand;
            for (int s : mine[il]) {
                const int e = q.s_e[s];
                if (q.slot_of[il][e] != s) continue;   // copy not landed yet
                vict.push_back({L.hot_map[e] >= 0 ? -1.0f : cn[e], s});
            }
            for (int e = 0; e < NEXP_; ++e) {
                if (lent[e] || L.hot_map[e] >= 0 || cn[e] < o_.adapt_min) continue;
                const int hh = L.hhot_map(e), cl = L.cold_map[e];
                if (hh < 0 && cl < 0) continue;
                if ((hh >= 0 ? L.hhot_gate.stride : L.cold_gate.stride) > q.sb) continue;
                cand.push_back({cn[e], e});
            }
            std::sort(vict.begin(), vict.end());
            std::sort(cand.begin(), cand.end(), [](auto & a, auto & b) { return a.first > b.first; });
            for (size_t i = 0; i < vict.size() && i < cand.size() && (int) i < o_.adapt_max; ++i) {
                if (cand[i].first <= vict[i].first) break;
                if (vict[i].first >= 0.0f && cand[i].first <= vict[i].first * lpol().hyst) break;   // P100E_FN_LEND_HYST
                picks.push_back({cand[i].first - std::max(0.0f, vict[i].first), il, vict[i].second, cand[i].second});
            }
        }
        if (lpol().swaps > 0 && (int) picks.size() > lpol().swaps) {   // the best gains of all layers (ties: the layer order)
            std::stable_sort(picks.begin(), picks.end(), [](const swp & a, const swp & b) { return a.gain > b.gain; });
            picks.resize((size_t) lpol().swaps);
        }
        for (const swp & x : picks) {
            layer_w & L = S.lw[x.il];
            if (!waited) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(q.ev_s, S.s)); CK(cudaStreamWaitEvent(q.ls, q.ev_s, 0)); waited = true; }
            const int il = x.il, s = x.s, e = x.e, hh = L.hhot_map(e);
            q.slot_of[il][q.s_e[s]] = -1;   // the old expert leaves the maps now (the copy waits for its readers)
            q.s_e[s] = e;
            const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
            char * dst = lend_slot_addr(S, s);
            CK(cudaMemcpyAsync(dst, G.base + (size_t) (hh >= 0 ? hh : L.cold_map[e]) * G.stride, G.stride, cudaMemcpyHostToDevice, q.ls));
            g.slots.push_back(s); q.s_pend[s] = 1; ++q.copies; ++q.swaps;
        }
        if (!g.slots.empty()) {
            if (q.pool.empty()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); q.pool.push_back(ev); }
            g.ev = q.pool.back(); q.pool.pop_back();
            CK(cudaEventRecord(g.ev, q.ls));
            g.w = lag_win_;   // P100E_FN_ADAPT_LAG
            q.pend.push_back(std::move(g));
        }
    }
    CK(cudaSetDevice(rk_[0].dev));
}

// Between forwards: land the promotions whose bytes arrived, then queue new ones: per rank and layer the least-used
// resident experts (not busy) give their slots to the most-used non-resident ones with >= adapt_min routed rows since
// the last decay; counts decay by half each step. `big` (after a prefill chunk) allows more swaps per layer.
void fn_model::adapt(bool big) {
    static const bool dbg = getenv("P100E_FN_ADAPT_DEBUG") && atoi(getenv("P100E_FN_ADAPT_DEBUG")) != 0;
    bool any = false;
    for (auto & S : rk_) for (auto & L : S.lw) any = any || L.adaptive;
    if (!any) return;
    if (!adapt_q4_) promo_start();   // P100E_FN_ADAPT_Q4: promotions copy from pinned host RAM (no reader, no ring)
    promo_finalize();
    const int max_swaps = big ? o_.adapt_max_prefill : o_.adapt_max;
    {   // landed promotions (bytes in pinned ring entries) -> GPU
        std::deque<promo> ready;
        { std::lock_guard<std::mutex> lk(promo_mu_); ready.swap(promo_ready_); }
        if (dbg) fprintf(stderr, "[adapt] enter big=%d ready=%zu\n", (int) big, ready.size());
        for (const promo & p : ready) promo_land(p);
        if (dbg) fprintf(stderr, "[adapt] landed\n");
        // release ring entries whose copies have completed
        for (auto & r : ring_) if (r.used && r.landed && cudaEventQuery(r.done[r.landed_rank]) == cudaSuccess) { r.used = false; r.landed = false; }
        (void) cudaGetLastError();   // cudaEventQuery(cudaErrorNotReady) is not an error
    }
    rexp_adapt();   // remote experts: node 1's set first, from the same (not yet decayed) counts
    lend_refresh(); // P100E_FN_LEND: lent slots follow the same counts (no-op otherwise)
    std::vector<promo> todo;
    struct pick { float gain; int il, slot, e; };
    for (int rr = 0; rr < (int) rk_.size(); ++rr) {
        rank_state & S = rk_[rr];
        std::vector<pick> picks;   // P100E_FN_ADAPT_CAP: this rank's candidate swaps of every layer, best gain first
        for (int il = 0; il < L_; ++il) {
            layer_w & L = S.lw[il];
            if (!L.adaptive || max_swaps <= 0) continue;
            std::vector<std::pair<float, int>> cand, vict;
            // P100E_FN_ADAPT_Q4: a layer whose prefetch arena is armed (layer-major: the next layer's, prefetched during
            // this pass) holds only the records that were non-resident at the prefetch: no victim may leave its slot now
            const bool armed = L.adapt_q4 && (S.pf_layer[0] == il || S.pf_layer[1] == il);
            for (int e = 0; e < NEXP_ && !armed; ++e) {
                if (!L.own(e)) continue;   // not this rank's expert
                const int sl = L.hot_map[e];
                // remote experts: node 1's experts are covered (never promoted here), and a resident one node 1 also
                // holds is the first to give its slot away (both are no-ops without the remote tier)
                const bool rem = rexp_covered(il, e);
                if (sl >= 0) { if (!L.slot_busy[sl]) vict.push_back({rem ? 0.0f : L.cnt[e], sl}); }
                else if (!rem && L.cnt[e] >= o_.adapt_min && (L.inflight.empty() || !L.inflight[e])) cand.push_back({L.cnt[e], e});
            }
            std::sort(cand.begin(), cand.end(), [](auto & a, auto & b) { return a.first > b.first; });
            std::sort(vict.begin(), vict.end());
            int n = 0;
            for (size_t i = 0; i < cand.size() && i < vict.size() && n < max_swaps; ++i) {
                if (cand[i].first <= vict[i].first) break;   // no clear gain
                if (adapt_cap_ > 0) { picks.push_back({cand[i].first - vict[i].first, il, vict[i].second, cand[i].second}); ++n; continue; }
                L.slot_busy[vict[i].second] = 1;
                if (!L.inflight.empty()) L.inflight[cand[i].second] = 1;
                todo.push_back({rr, il, vict[i].second, cand[i].second, -1});
                ++n;
            }
            for (float & c : L.cnt) c *= 0.5f;
        }
        if (adapt_cap_ > 0) {   // the PCIe budget goes to the biggest gains of the step (ties: lower layer)
            std::stable_sort(picks.begin(), picks.end(), [](const pick & a, const pick & b) { return a.gain > b.gain; });
            if ((int) picks.size() > adapt_cap_) picks.resize(adapt_cap_);
            for (const pick & p : picks) {
                layer_w & L = S.lw[p.il];
                L.slot_busy[p.slot] = 1;
                if (!L.inflight.empty()) L.inflight[p.e] = 1;
                todo.push_back({rr, p.il, p.slot, p.e, -1});
            }
        }
    }
    if (adapt_q4_) {   // Q4 host records: queued on each rank's promotion stream now (promo_finalize lands them)
        for (const promo & p : todo) promo_land_q4(p.rank, p.il, p.slot, p.e);
        CK(cudaSetDevice(rk_[0].dev));
        todo.clear();
    }
    if (!todo.empty()) {
        std::lock_guard<std::mutex> lk(promo_mu_);
        for (auto & p : todo) promo_todo_.push_back(p);
    }
    promo_cv_.notify_all();
    if (dbg) fprintf(stderr, "[adapt] queued %zu, exit\n", todo.size());
    since_adapt_ = 0;
}


// host-RAM reserve (ram_guard.h): the host expert records every rank will pin (the same choice as load_experts: an
// adaptive layer keeps the low-bit copy of every expert - the Q4 one with P100E_FN_ADAPT_Q4 -, else the hot experts past
// the resident slots + the cold ones),
// the promotion ring and the CPU pool's input rows, checked against the available RAM before anything is allocated
void fn_model::ram_reserve_check(int R) {
    g_ram_reserve_mb = ram_reserve_mb(o_.ram_reserve_mb);
    if (g_ram_reserve_mb <= 0) return;
    auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    auto rec = [&](int il, const char * g, const char * u, const char * d) -> size_t {
        size_t b = 0;
        for (const char * n : {g, u, d}) {
            const gguf_tensor * t = g_.find(bn(il, n));
            if (!t) return 0;
            b += al((size_t) tensor_nbytes(t->type, t->ne) / (size_t) t->ne[2]);
        }
        return b;
    };
    size_t need = 0, hot_rec = 0;
    bool any_adaptive = false;
    for (int il = 0; il < NL_; ++il) {
        const int n_hot = hot_count_[il], n_cold = NEXP_ - n_hot;
        const int HOTR = o_.hot_per_rank < 0 ? (n_hot + R - 1) / R : o_.hot_per_rank;
        const size_t hr = rec(il, "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight");
        const size_t cr = rec(il, "ffn_gate_exps_cold.weight", "ffn_up_exps_cold.weight", "ffn_down_exps_cold.weight");
        hot_rec = std::max(hot_rec, hr);
        const gguf_tensor * map = g_.find(bn(il, "ffn_exp_map"));
        bool cold_all = n_hot == NEXP_ && map != nullptr;
        for (int e = 0; e < NEXP_ && cold_all; ++e) cold_all = ((const int32_t *) map->data)[NEXP_ + e] >= 0;
        // P100E_FN_ADAPT_Q4: the Q4 record of every expert instead of the low-bit one (and no promotion ring)
        if (adapt_layer(cold_all)) { need += (size_t) NEXP_ * (adapt_q4_ ? hr : cr); any_adaptive = any_adaptive || !adapt_q4_; }
        else need += (size_t) std::max(0, n_hot - R * HOTR) * hr + (size_t) n_cold * cr;
    }
    if (any_adaptive) need += 96 * hot_rec;   // promotion ring (promo_start)
    need += (size_t) o_.max_t * E_ * 4;       // CPU pool input rows (P100E_FN_CPU)
    if (kvs_cells_ > 0) {   // P100E_FN_KV_VRAM_CELLS: every attention layer's K and V cells in pinned host RAM
        const bool tp = o_.tp && R > 1 && H_ % R == 0 && HKV_ % R == 0 && HK_ % R == 0 && HV_ % R == 0 &&
                        ((int64_t) (H_ / R) * HD_) % 256 == 0 && ((int64_t) (HV_ / R) * DV_) % 256 == 0 && (HV_ / R) % 4 == 0;
        const size_t cell = (size_t) (HKV_ / (tp ? R : 1)) * qsa::kv_row_bytes(kv_mode_, HD_);
        for (int il = 0; il < NL_; ++il)
            if ((il + 1) % full_attn_interval_ == 0 || il == mtp_il_) need += (size_t) R * 2 * o_.n_ctx * cell;
    }
    std::string why;
    if (!ram_check(need, ram_available_bytes(), g_ram_reserve_mb, "the host experts of this load", why)) throw std::runtime_error("fn_model: " + why);
}

void fn_model::load(const std::vector<int> & devices) {
    const int R = (int) devices.size();
    if (R < 1 || R > 2) throw std::runtime_error("fn_model: 1 or 2 GPUs");
    ram_reserve_check(R);
    rk_.resize(R);
    const int T = std::max(o_.max_t, 1);
    // Check per-rank compute capability first so heterogeneous TP (e.g. P100 sm_60 + RTX 3070 sm_86) can
    // enable Tensor Core prefill per rank and optional asymmetric GDN head split (P100E_FN_GDN_ASYM, auto on P100+3070).
    std::vector<int> cc_maj(R, 0);
    for (int r = 0; r < R; ++r) {
        int maj = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, devices[r]);
        cc_maj[r] = maj;
    }
    const int asym_env = getenv("P100E_FN_GDN_ASYM") ? atoi(getenv("P100E_FN_GDN_ASYM")) : -1;
    const bool gdn_asym = R == 2 && HK_ == 16 && HV_ == 32 &&
                          (asym_env > 0 || (asym_env < 0 && cc_maj[0] == 6 && cc_maj[1] >= 8));
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        S.dev = devices[r];
        S.has_tc = cc_maj[r] >= 7;
        CK(cudaSetDevice(S.dev));
        {
            const bool tp = o_.tp && R > 1 && H_ % R == 0 && HKV_ % R == 0 && HK_ % R == 0 && HV_ % R == 0 && (H_ / HKV_) % 1 == 0 &&
                            ((int64_t) (H_ / R) * HD_) % 256 == 0 && ((int64_t) (HV_ / R) * DV_) % 256 == 0 && (HV_ / R) % 4 == 0;
            const int d = tp ? R : 1, rr = tp ? r : 0;
            S.Hr = H_ / d; S.HKVr = HKV_ / d;
            if (tp && gdn_asym) {
                S.HKr = r == 0 ? 10 : 6;
                S.HVr = r == 0 ? 20 : 12;
                S.hk0 = r == 0 ? 0 : 10;
                S.hv0 = r == 0 ? 0 : 20;
            } else {
                S.HKr = HK_ / d; S.HVr = HV_ / d;
                S.hk0 = rr * S.HKr; S.hv0 = rr * S.HVr;
            }
            S.CONVr = 2 * S.HKr * DK_ + S.HVr * DV_;
            S.h0 = rr * S.Hr; S.hkv0 = rr * S.HKVr;
            if (o_.verbose) printf("fn_model: rank %d dense split: q heads %d..%d kv %d..%d gdn k %d..%d v %d..%d%s%s\n", r, S.h0, S.h0 + S.Hr - 1, S.hkv0,
                                   S.hkv0 + S.HKVr - 1, S.hk0, S.hk0 + S.HKr - 1, S.hv0, S.hv0 + S.HVr - 1,
                                   tp ? (gdn_asym ? " (asym GDN)" : "") : " (replicated)", S.has_tc ? " [TC]" : "");
        }
        for (int o = 0; o < R; ++o) {
            if (o == r) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, S.dev, devices[o]);
            if (can) { const cudaError_t e = cudaDeviceEnablePeerAccess(devices[o], 0); if (e == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError(); else CK(e); }
        }
        CK(cudaStreamCreateWithFlags(&S.s, cudaStreamNonBlocking));
        CB(cublasCreate(&S.cb)); CB(cublasSetStream(S.cb, S.s)); CB(cublasSetMathMode(S.cb, CUBLAS_PEDANTIC_MATH));
        CK(cudaEventCreateWithFlags(&S.ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&S.ev2, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&S.cs, cudaStreamNonBlocking));
        for (int k = 0; k < 2; ++k) { CK(cudaEventCreateWithFlags(&S.st_ready[k], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&S.st_free[k], cudaEventDisableTiming)); }
        CK(cudaMallocHost(&S.hidx_pin, (size_t) T * NEXPU_ * 4)); CK(cudaMallocHost(&S.hw_pin, (size_t) T * NEXPU_ * 4));
        S.qstage_bytes = ((size_t) o_.stage_mb << 20) & ~(size_t) 511;   // two 256-byte aligned halves
        CK(cudaMalloc(&S.qstage, S.qstage_bytes));
        if (cudaMallocHost((void **) &S.hbounce, HBOUNCE_) != cudaSuccess) { (void) cudaGetLastError(); S.hbounce = (char *) malloc(HBOUNCE_); }
        if (o_.n_seq > 1) {   // ple_batch's gather (batched forwards only): MC_ROWS_MAX rows x PLE_HEADS_ table rows;
                              // no stream sync afterwards, so it must never fall back to the shared hbounce at runtime
            const size_t cap = (size_t) MC_ROWS_MAX * (PLE_HEADS_ > 0 ? PLE_HEADS_ : 1) * 4096;
            S.ple_pin_bytes = std::min<size_t>(cap, 2u << 20);
            if (PLE_LAYER_ >= 0 && cudaMallocHost((void **) &S.ple_pin, S.ple_pin_bytes) != cudaSuccess) { (void) cudaGetLastError(); S.ple_pin = nullptr; S.ple_pin_bytes = 0; }
        }
        S.w_scratch_bytes = (size_t) 64 << 20;
        CK(cudaMalloc(&S.w_scratch, S.w_scratch_bytes));
        const size_t wide = (size_t) T * std::max({2 * H_ * HD_, CONV_C_, HCDIM_, 4 * E_});
        for (float ** p : {&S.a, &S.b, &S.c, &S.d, &S.e, &S.g}) { CK(cudaMalloc(p, wide * 4)); CK(cudaMemset(*p, 0, wide * 4)); }
        CK(cudaMalloc(&S.res, (size_t) T * HCDIM_ * 4)); CK(cudaMalloc(&S.xn, (size_t) T * HCDIM_ * 4));
        CK(cudaMalloc(&S.cur, (size_t) T * E_ * 4)); CK(cudaMalloc(&S.part, (size_t) T * E_ * 4)); CK(cudaMalloc(&S.peer, (size_t) T * E_ * 4));
        CK(cudaMalloc(&S.inject, (size_t) T * HC_ * 4)); CK(cudaMalloc(&S.router_out, (size_t) T * NEXP_ * 4));
        CK(cudaMalloc(&S.logits, (size_t) std::min(T, FN_MAX_LOGITS) * VOCAB_ * 4));
        CK(cudaMalloc(&S.pos, (size_t) T * 4)); CK(cudaMalloc(&S.rpos, (size_t) 3 * T * 4));
        CK(cudaMalloc(&S.gidx, (size_t) T * NEXPU_ * 4)); CK(cudaMalloc(&S.gw, (size_t) T * NEXPU_ * 4));
        const size_t NR = (size_t) T * NEXPU_;   // max gathered rows per layer
        CK(cudaMalloc(&S.gtab, 2 * 3 * NR * sizeof(fast::mv_group)));
        for (int k = 0; k < 2; ++k) CK(cudaMallocHost(&S.tab_pin[k], 3 * NR * sizeof(fast::mv_group)));
        {   // P100E_FN_SPLIT_LAUNCH: the no-copy batch's own tables (decode / verify rows only)
            const int stab_rows = o_.n_seq > 1 ? MC_ROWS_MAX : VERIFY_ROWS_MAX;   // (a batched forward: up to MC_ROWS_MAX rows)
            const size_t SN = (size_t) 3 * stab_rows * NEXPU_ * sizeof(fast::mv_group);
            CK(cudaMalloc(&S.stab, SN)); CK(cudaMallocHost(&S.stab_pin, SN));
            CK(cudaEventCreateWithFlags(&S.stab_free, cudaEventDisableTiming));
        }
        CK(cudaMalloc(&S.q2, fast::matvec_scratch_bytes(FFE_, (int) NR)));
        CK(cudaMalloc(&S.qa, fast::matvec_scratch_bytes(E_, (int) NR)));
        CK(cudaMalloc(&S.rowof, NR * 4)); CK(cudaMallocHost(&S.rowof_pin, NR * 4));
        CK(cudaMalloc(&S.route_ids, NR * 4)); CK(cudaMalloc(&S.route_wts, NR * 4));
        CK(cudaMallocHost(&S.route_ids_pin, NR * 4)); CK(cudaMallocHost(&S.route_wts_pin, NR * 4));
        CK(cudaMalloc(&S.gath, NR * E_ * 4)); CK(cudaMalloc(&S.gout, NR * std::max(E_, FFE_) * 4));
        CK(cudaMalloc(&S.mv_scratch, fast::matvec_scratch_bytes(std::max({HCDIM_, CONV_C_, 2 * H_ * HD_, E_}), 8)));
        CK(cudaMalloc(&S.gdn_fuse_cnt, (size_t) std::max(1, S.HKr) * sizeof(unsigned int)));
        CK(cudaMemset(S.gdn_fuse_cnt, 0, (size_t) std::max(1, S.HKr) * sizeof(unsigned int)));
        // fold-GEMM scratch: the minimum for the widest input plus room for row chunks (the whole-matrix size would be
        // 0.6 GB for the LM head); gemm_q processes the weight in chunks that fit
        S.gemm_bytes = std::max(fast::gemm_scratch_min_bytes(HCDIM_, T), (size_t) 96 << 20);
        CK(cudaMalloc(&S.gemm_scratch, S.gemm_bytes));
        if (PLE_LAYER_ >= 0) {
            CK(cudaMalloc(&S.sq[cur_].ple_hist, (size_t) (PLE_HIST_ + T) * HCDIM_ * 4)); CK(cudaMemset(S.sq[cur_].ple_hist, 0, (size_t) (PLE_HIST_ + T) * HCDIM_ * 4));
            CK(cudaMalloc(&S.ple_emb, (size_t) T * E_ * 4));
        }
        // ---- weights ----
        // the LM head: every rank in one process; pipe mode: rank 0 of the head node only (the only user)
        if (has_head() && (!pipe() || r == 0)) {
            S.output = upload_weight(S, g_.find("output.weight"), "output.weight");
            S.output_hc_down = upload_weight(S, g_.find("output_hc_down.weight"), "output_hc_down.weight");
            S.output_hc_up = upload_weight(S, g_.find("output_hc_up.weight"), "output_hc_up.weight");
            S.output_hc_norm = small(S, "output_hc_norm.weight");
        }
        if (has_head() && r == 0 && has_spec_rollback() && !dh_ids_.empty()) {   // the draft head's token rows (P100E_FN_DRAFT_VOCAB)
            std::vector<std::pair<int64_t, int64_t>> rg;
            for (int32_t id : dh_ids_) { if (!rg.empty() && rg.back().first + rg.back().second == id) ++rg.back().second; else rg.push_back({id, 1}); }
            const dw w = upload_rows(S, g_.find("output.weight"), "draft_head", rg);
            dh_pk_ = w.pk; dh_raw_ = w.raw;
        }
        if (has_head() && r == 0 && gpu_argmax_on()) argmax_alloc();
        S.lw.assign(NL_, layer_w{});
        S.sq[cur_].kc.assign(NL_, nullptr); S.sq[cur_].vc.assign(NL_, nullptr); S.sq[cur_].conv_state.assign(NL_, nullptr); S.sq[cur_].ssm_state.assign(NL_, nullptr);
        S.sq[cur_].kblk.assign(NL_, nullptr); S.sq[cur_].ktail.assign(NL_, nullptr);
        S.sq[cur_].kh.assign(NL_, nullptr); S.sq[cur_].vh.assign(NL_, nullptr); S.sq[cur_].kvs_bslot.assign(NL_, nullptr); S.sq[cur_].kvs_cnt.assign(NL_, nullptr);
        S.sq[cur_].kvs_cnt_h.assign(NL_, nullptr); S.sq[cur_].kvs_ev.assign(NL_, nullptr); S.sq[cur_].kvs.assign(NL_, kvs_layer{});
        S.sq[cur_].conv_snap.assign(NL_, nullptr); S.sq[cur_].ssm_snap.assign(NL_, nullptr);
        if (mtp_il_ >= 0) {
            const size_t T = (size_t) o_.max_t;
            CK(cudaMalloc(&S.sq[cur_].hn, T * HCDIM_ * 4)); CK(cudaMalloc(&S.sq[cur_].mhin, T * HCDIM_ * 4));
            CK(cudaMalloc(&S.sq[cur_].mcarry, (size_t) HCDIM_ * 4)); CK(cudaMemset(S.sq[cur_].mcarry, 0, (size_t) HCDIM_ * 4));
            CK(cudaMalloc(&S.sq[cur_].mself, (size_t) HCDIM_ * 4));
            CK(cudaMalloc(&S.mcat, T * HC_ * 2 * E_ * 4));
            if (o_.verbose && &S == &rk_[0]) printf("fn_model: MTP draft block = layer %d (verify batch <= %d rows%s)\n", mtp_il_, vr_,
                                                                     mtp_tau_ > 0 ? (", draft tau " + std::to_string(mtp_tau_)).c_str() : "");
        }
        if (has_spec_rollback() && PLE_LAYER_ >= 0) CK(cudaMalloc(&S.sq[cur_].ple_snap, (size_t) PLE_HIST_ * HCDIM_ * 4));
        if (qsa_) {
            const int NB = o_.n_ctx / RATIO_ + 1, T = o_.max_t;
            CK(cudaMalloc(&S.sq[cur_].blk_rpos, (size_t) 3 * NB * 4)); CK(cudaMemset(S.sq[cur_].blk_rpos, 0, (size_t) 3 * NB * 4));
            CK(cudaMalloc(&S.qk_raw, (size_t) T * IDX_D_ * 4));
            CK(cudaMalloc(&S.qq, (size_t) T * IDX_H_ * IDX_D_ * 4));
            CK(cudaMalloc(&S.qsa_s, (size_t) QSA_SL_ * IDX_H_ * NB * 4));
            CK(cudaMalloc(&S.qsa_c, (size_t) QSA_SL_ * NB * 4));
            CK(cudaMalloc(&S.sel, (size_t) T * QSA_W_ * 4));
            CK(cudaMalloc(&S.seln, (size_t) T * 4));
            if (o_.verbose && &S == &rk_[0]) printf("fn_model: QSA on: ratio %d, indexer %d x %d, top-k %d (W %d), block keys %d per layer; KV %s\n", RATIO_, IDX_H_, IDX_D_, IDX_TOPK_, QSA_W_, NB, kv_mode_ == 0 ? "f32" : kv_mode_ == 1 ? "f16" : "q8");
        }
        for (int il = 0; il < NL_; ++il) {
            layer_w & L = S.lw[il];
            L.attn = (il + 1) % full_attn_interval_ == 0 || il == mtp_il_;
            if (!owns(il)) continue;   // pipe mode: another node's layer (no weights, caches or state here)
            const int fil = file_layer(il);
            L.hc_attn_norm = small(S, bn(fil, "hc_attn_norm.weight")); L.hc_attn_inject = small(S, bn(fil, "hc_attn_inject.weight"));
            L.hc_ffn_norm = small(S, bn(fil, "hc_ffn_norm.weight")); L.hc_ffn_inject = small(S, bn(fil, "hc_ffn_inject.weight"));
            L.hc_attn_down = upload_weight(S, g_.find(bn(fil, "hc_attn_down.weight")), "hc_attn_down");
            L.hc_attn_up = upload_weight(S, g_.find(bn(fil, "hc_attn_up.weight")), "hc_attn_up");
            L.hc_ffn_down = upload_weight(S, g_.find(bn(fil, "hc_ffn_down.weight")), "hc_ffn_down");
            L.hc_ffn_up = upload_weight(S, g_.find(bn(fil, "hc_ffn_up.weight")), "hc_ffn_up");
            if (L.attn) {
                // tp: this rank's q heads [h0, h0+Hr) (q | gate per head: 2*HD rows each), kv heads [hkv0, hkv0+HKVr), and
                // the matching input columns of attn_output (its partial sums are allreduced)
                L.attn_q = upload_weight(S, g_.find(bn(fil, "attn_q.weight")), "attn_q", -1, (int64_t) S.h0 * 2 * HD_, (int64_t) S.Hr * 2 * HD_);
                L.attn_k = upload_weight(S, g_.find(bn(fil, "attn_k.weight")), "attn_k", -1, (int64_t) S.hkv0 * HD_, (int64_t) S.HKVr * HD_);
                L.attn_v = upload_weight(S, g_.find(bn(fil, "attn_v.weight")), "attn_v", -1, (int64_t) S.hkv0 * HD_, (int64_t) S.HKVr * HD_);
                L.attn_kv = merge_pair(S, L.attn_k, L.attn_v);
                L.attn_output = S.Hr == H_ ? upload_weight(S, g_.find(bn(fil, "attn_output.weight")), "attn_output")
                                           : upload_cols(S, g_.find(bn(fil, "attn_output.weight")), "attn_output", {{(int64_t) S.h0 * HD_, (int64_t) S.Hr * HD_}});
                L.attn_q_norm = small(S, bn(fil, "attn_q_norm.weight")); L.attn_k_norm = small(S, bn(fil, "attn_k_norm.weight"));
                const size_t kvr = (size_t) S.HKVr * HD_, cell_bytes = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_);
                if (kvs_cells_ > 0) {   // KV streaming: a cache of this slot's cells, every cell in pinned mapped host RAM
                    const int NB = o_.n_ctx / RATIO_ + 1, ncells = kvs_cells(cur_);   // slot 0 (and n_seq 1): kvs_cells_
                    S.sq[cur_].kv_cells = ncells;
                    CK(cudaMalloc(&S.sq[cur_].kc[il], (size_t) ncells * cell_bytes)); CK(cudaMalloc(&S.sq[cur_].vc[il], (size_t) ncells * cell_bytes));
                    for (char ** h : {&S.sq[cur_].kh[il], &S.sq[cur_].vh[il]}) {
                        CK(cudaHostAlloc((void **) h, (size_t) o_.n_ctx * cell_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
                        void * d = nullptr;
                        CK(cudaHostGetDevicePointer(&d, *h, 0));
                        if (d != (void *) *h) throw std::runtime_error("fn_model: KV streaming needs unified addressing (mapped host pointer differs)");
                    }
                    CK(cudaMalloc(&S.sq[cur_].kvs_bslot[il], (size_t) NB * 4)); CK(cudaMemset(S.sq[cur_].kvs_bslot[il], 0xff, (size_t) NB * 4));
                    CK(cudaMalloc(&S.sq[cur_].kvs_cnt[il], (size_t) NB * 4)); CK(cudaMemset(S.sq[cur_].kvs_cnt[il], 0, (size_t) NB * 4));
                    CK(cudaHostAlloc((void **) &S.sq[cur_].kvs_cnt_h[il], (size_t) NB * 4, cudaHostAllocDefault));
                    CK(cudaEventCreateWithFlags(&S.sq[cur_].kvs_ev[il], cudaEventDisableTiming));
                    auto & K = S.sq[cur_].kvs[il];
                    K.bslot.assign(NB, -1); K.owner.assign(ncells / RATIO_, -1); K.score.assign(NB, 0.0f);
                    if (!S.kvs_sk) {
                        const size_t T = (size_t) std::max(o_.max_t, 1);
                        CK(cudaMalloc(&S.kvs_sk, T * cell_bytes)); CK(cudaMalloc(&S.kvs_sv, T * cell_bytes));
                        CK(cudaMalloc(&S.kvs_rsel, T * QSA_W_ * 4));
                        if (kvs_gather_) { CK(cudaMalloc(&S.kvs_mk, (size_t) vr_ * QSA_W_ * cell_bytes)); CK(cudaMalloc(&S.kvs_mv, (size_t) vr_ * QSA_W_ * cell_bytes)); }
                        CK(cudaMalloc(&S.kvs_hm, 4 * sizeof(unsigned long long))); CK(cudaMemset(S.kvs_hm, 0, 4 * sizeof(unsigned long long)));
                        if (kvs_win_) { CK(cudaMalloc(&S.kvs_wk, (size_t) o_.n_ctx * cell_bytes)); CK(cudaMalloc(&S.kvs_wv, (size_t) o_.n_ctx * cell_bytes)); }
                    }
                } else {
                CK(cudaMalloc(&S.sq[cur_].kc[il], (size_t) o_.n_ctx * cell_bytes)); CK(cudaMalloc(&S.sq[cur_].vc[il], (size_t) o_.n_ctx * cell_bytes));
                }
                if (kv_mode_ != 0 && !S.kf) {
                    const size_t win = (size_t) ((qsa_ ? QSA_W_ : o_.n_ctx) + o_.max_t) * kvr * 4;
                    CK(cudaMalloc(&S.kf, win)); CK(cudaMalloc(&S.vf, win));
                }
                if (qsa_) {
                    // indexer (replicated on every rank: the cell selection must agree across the head split)
                    L.idx_q = upload_weight(S, g_.find(bn(fil, "indexer.q_proj.weight")), "indexer.q_proj");
                    L.idx_k = upload_weight(S, g_.find(bn(fil, "indexer.k_proj.weight")), "indexer.k_proj");
                    L.idx_q_norm = small(S, bn(fil, "indexer.q_norm.weight")); L.idx_k_norm = small(S, bn(fil, "indexer.k_norm.weight"));
                    const int NB = o_.n_ctx / RATIO_ + 1;
                    CK(cudaMalloc(&S.sq[cur_].kblk[il], (size_t) NB * IDX_D_ * 4));
                    CK(cudaMalloc(&S.sq[cur_].ktail[il], (size_t) qring_ * IDX_D_ * 4));
                    S.sq[cur_].kblk_cap = NB;
                }
            } else {
                // tp: qkv rows [q heads | k heads | v heads] of this rank, z / beta / alpha rows of its v heads, ssm_out columns
                if (S.HKr == HK_) {
                    L.attn_qkv = upload_weight(S, g_.find(bn(fil, "attn_qkv.weight")), "attn_qkv");
                    L.ssm_out = upload_weight(S, g_.find(bn(fil, "ssm_out.weight")), "ssm_out");
                    L.ssm_conv1d = small(S, bn(fil, "ssm_conv1d.weight"));
                    L.attn_gate = upload_weight(S, g_.find(bn(fil, "attn_gate.weight")), "attn_gate");
                    L.ssm_beta = upload_weight(S, g_.find(bn(fil, "ssm_beta.weight")), "ssm_beta");
                    L.ssm_alpha = upload_weight(S, g_.find(bn(fil, "ssm_alpha.weight")), "ssm_alpha");
                    L.ssm_dt = small(S, bn(fil, "ssm_dt.bias")); L.ssm_a = small(S, bn(fil, "ssm_a"));
                    L.gdn_qkvg = merge_pair(S, L.attn_qkv, L.attn_gate);
                    L.gdn_ba   = merge_pair(S, L.ssm_beta, L.ssm_alpha);
                } else {
                    // the delta-net kernels pair v head j with k head j % HK: this rank owns v heads m*HK + hk0 + i
                    // (m < HV/HK, i < HKr), three row segments; local v head m*HKr + i then pairs with local k head i
                    const int M = HV_ / HK_;
                    std::vector<std::pair<int64_t, int64_t>> vrows, vheads, qkv;
                    for (int m = 0; m < M; ++m) {
                        vheads.push_back({(int64_t) m * HK_ + S.hk0, (int64_t) S.HKr});
                        vrows.push_back({((int64_t) m * HK_ + S.hk0) * DV_, (int64_t) S.HKr * DV_});
                    }
                    qkv.push_back({(int64_t) S.hk0 * DK_, (int64_t) S.HKr * DK_});
                    qkv.push_back({(int64_t) HK_ * DK_ + (int64_t) S.hk0 * DK_, (int64_t) S.HKr * DK_});
                    for (auto & vr : vrows) qkv.push_back({(int64_t) 2 * HK_ * DK_ + vr.first, vr.second});
                    L.attn_qkv = upload_rows(S, g_.find(bn(fil, "attn_qkv.weight")), "attn_qkv", qkv);
                    L.ssm_out = upload_cols(S, g_.find(bn(fil, "ssm_out.weight")), "ssm_out", vrows);
                    L.attn_gate = upload_rows(S, g_.find(bn(fil, "attn_gate.weight")), "attn_gate", vrows);
                    L.ssm_beta = upload_rows(S, g_.find(bn(fil, "ssm_beta.weight")), "ssm_beta", vheads);
                    L.ssm_alpha = upload_rows(S, g_.find(bn(fil, "ssm_alpha.weight")), "ssm_alpha", vheads);
                    L.gdn_qkvg = merge_pair(S, L.attn_qkv, L.attn_gate);
                    L.gdn_ba   = merge_pair(S, L.ssm_beta, L.ssm_alpha);
                    auto gather_f32 = [&](const std::string & name, const std::vector<std::pair<int64_t, int64_t>> & segs, int64_t w) {
                        const gguf_tensor * t = g_.find(name);
                        if (!t) throw std::runtime_error("fn_model: missing " + name);
                        std::vector<float> full(t->nelements());
                        { const float * d = small(S, name); CK(cudaMemcpy(full.data(), d, full.size() * 4, cudaMemcpyDeviceToHost)); }
                        std::vector<float> part;
                        for (auto & sg : segs) part.insert(part.end(), full.begin() + sg.first * w, full.begin() + (sg.first + sg.second) * w);
                        return small_f32(S, name + ".tp", part);
                    };
                    L.ssm_dt = gather_f32(bn(fil, "ssm_dt.bias"), vheads, 1);
                    L.ssm_a = gather_f32(bn(fil, "ssm_a"), vheads, 1);
                    L.ssm_conv1d = gather_f32(bn(fil, "ssm_conv1d.weight"), qkv, 4);   // [C][4]: channel segments as the qkv rows
                }
                L.ssm_norm = small(S, bn(fil, "ssm_norm.weight"));
                CK(cudaMalloc(&S.sq[cur_].conv_state[il], (size_t) S.CONVr * 3 * 4)); CK(cudaMemset(S.sq[cur_].conv_state[il], 0, (size_t) S.CONVr * 3 * 4));
                CK(cudaMalloc(&S.sq[cur_].ssm_state[il], (size_t) S.HVr * DK_ * DV_ * 4)); CK(cudaMemset(S.sq[cur_].ssm_state[il], 0, (size_t) S.HVr * DK_ * DV_ * 4));
                if (has_spec_rollback()) {   // rollback snapshots: the state after row t of a verify batch, t = 0..nsnap-1
                    if (o_.n_seq > 1 && snap_shared_cap_ == 0) {
                        if (const char * v = getenv("P100E_FN_SNAP_SHARED")) {
                            if (!strcmp(v, "auto")) snap_shared_cap_ = std::max(vr_ - 1, 1);
                            else { int n = atoi(v); if (n > 0) snap_shared_cap_ = std::max(n, vr_ - 1); }
                        }
                    }
                    const int nsnap = snap_shared_cap_ > 0 ? snap_shared_cap_ : (vr_ - 1);
                    CK(cudaMalloc(&S.sq[cur_].ssm_snap[il], (size_t) nsnap * S.HVr * DK_ * DV_ * 4));
                    CK(cudaMalloc(&S.sq[cur_].conv_snap[il], (size_t) nsnap * S.CONVr * 3 * 4));
                }
            }
            L.router = upload_weight(S, g_.find(bn(fil, "ffn_gate_inp.weight")), "ffn_gate_inp");
            L.shexp_gate = small(S, bn(fil, "ffn_gate_inp_shexp.weight"));
            L.shexp_gate_w = upload_weight(S, g_.find(bn(fil, "ffn_gate_shexp.weight")), "ffn_gate_shexp");
            L.shexp_up_w = upload_weight(S, g_.find(bn(fil, "ffn_up_shexp.weight")), "ffn_up_shexp");
            L.shexp_down_w = upload_weight(S, g_.find(bn(fil, "ffn_down_shexp.weight")), "ffn_down_shexp");
            static const bool load_dbg = getenv("P100E_FN_LOAD_DEBUG") != nullptr;
            if (load_dbg) { size_t f_ = 0, t_ = 0; cudaMemGetInfo(&f_, &t_); printf("fn_model: rank %d layer %d dense done, free %.1f MiB\n", r, il, f_ / 1048576.0); fflush(stdout); }
            load_experts(S, r, il);
            if (load_dbg) { size_t f_ = 0, t_ = 0; cudaMemGetInfo(&f_, &t_); printf("fn_model: rank %d layer %d experts done, free %.1f MiB\n", r, il, f_ / 1048576.0); fflush(stdout); }
            L.pf_hh_off = (size_t) L.cold_gate.n * L.cold_gate.stride;
            L.host_bytes = L.pf_hh_off + (size_t) L.hhot_gate.n * L.hhot_gate.stride;
            // P100E_FN_ADAPT_Q4: a prefetch copies only the non-resident records (resident experts are never read from
            // the arena), + Q4_PF_SPARE for promotions in flight (their victim already left the maps)
            if (L.adapt_q4) L.host_bytes = (size_t) std::min(L.hhot_gate.n, L.hhot_gate.n - L.hot_gate.n + Q4_PF_SPARE) * L.hhot_gate.stride;
            if (il == mtp_il_) {
                L.enorm = small(S, bn(fil, "nextn.enorm.weight")); L.hnorm = small(S, bn(fil, "nextn.hnorm.weight"));
                L.hc_head_norm = small(S, bn(fil, "nextn.hc_head_norm.weight"));
                L.eh_proj = upload_weight(S, g_.find(bn(fil, "nextn.eh_proj.weight")), "nextn.eh_proj");
                L.hc_head_down = upload_weight(S, g_.find(bn(fil, "nextn.hc_head_down.weight")), "nextn.hc_head_down");
                L.hc_head_up = upload_weight(S, g_.find(bn(fil, "nextn.hc_head_up.weight")), "nextn.hc_head_up");
            }
            if (il == PLE_LAYER_) {
                L.ple_key = upload_weight(S, g_.find(bn(fil, "ple_key.weight")), "ple_key");
                L.ple_value = upload_weight(S, g_.find(bn(fil, "ple_value.weight")), "ple_value");
                L.ple_norm_key = small(S, bn(fil, "ple_norm_key.weight")); L.ple_norm_query = small(S, bn(fil, "ple_norm_query.weight"));
                L.ple_norm_conv = small(S, bn(fil, "ple_norm_conv.weight")); L.ple_conv1d = small(S, bn(fil, "ple_conv1d.weight"));
            }
            if (o_.verbose && (il % 8 == 0 || il == L_ - 1 || il == mtp_il_ || getenv("P100E_FN_LOAD_DEBUG"))) {
                size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
                printf("fn_model: rank %d layer %d loaded, free %.0f MiB\n", r, il, fr / 1048576.0); fflush(stdout);
            }
        }
        CK(cudaStreamSynchronize(S.s));
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        if (o_.prefetch_min_t > 0 && T >= o_.prefetch_min_t) {
            for (int il = 0; il < L_; ++il) S.pf_bytes = std::max(S.pf_bytes, S.lw[il].host_bytes);
            // the draft block too (prefetch_layer runs on it in the MTP catch-up; a borrowed draft block,
            // P100E_FN_MTP_FILE, has larger records than this file's layers)
            if (mtp_il_ >= 0 && mtp_il_ < (int) S.lw.size()) S.pf_bytes = std::max(S.pf_bytes, S.lw[mtp_il_].host_bytes);
            if (S.pf_bytes) {
                for (int k = 0; k < 2; ++k) {
                    CK(cudaMalloc(&S.pf[k], S.pf_bytes));
                    CK(cudaEventCreateWithFlags(&S.pf_ready[k], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&S.pf_free[k], cudaEventDisableTiming));
                }
                if (o_.verbose) printf("fn_model: rank %d prefetch arenas 2 x %.0f MiB (chunks >= %d rows)\n", r, S.pf_bytes / 1048576.0, o_.prefetch_min_t);
            }
        }
        if (dpf_k_ > 0) {   // P100E_FN_DECODE_PREFETCH: two small buffers of its own (double-buffered by layer parity), sized for
            // the records one layer may copy ahead (the cap, else T x K); never the prompt prefetch arenas: those stay the
            // prompt's and, with P100E_FN_LEND, hold the lent decode slots, which a decode-time write would destroy
            size_t rec = 0;
            for (auto & L : S.lw) for (auto * g : {&L.cold_gate, &L.hhot_gate}) if (g->n) rec = std::max(rec, al256(g->stride));
            const int nrec = dpf_max_ > 0 ? std::min(dpf_max_, MTP_ROWS * dpf_k_) : MTP_ROWS * dpf_k_;   // (MTP_ROWS: same buffers with longer verifies)
            const size_t want = (size_t) nrec * rec;
            if (rec) {
                for (int k = 0; k < 2; ++k) {
                    CK(cudaMalloc(&S.dpf[k], want));
                    CK(cudaEventCreateWithFlags(&S.dpf_ready[k], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&S.dpf_free[k], cudaEventDisableTiming));
                }
                S.dpf_cap = want; S.dpf_own = true;
            }
            CK(cudaMalloc(&S.dpf_logits, (size_t) vr_ * NEXP_ * 4));
            CK(cudaMalloc(&S.dpf_ids, (size_t) vr_ * 32 * 4)); CK(cudaMalloc(&S.dpf_wts, (size_t) vr_ * 32 * 4));
            CK(cudaMallocHost(&S.dpf_ids_pin, (size_t) vr_ * 32 * 4));
            printf("fn_model: rank %d decode prefetch: top %d per row, own buffers 2 x %.1f MiB (%d records of %.2f MiB; %.1f MiB in all)\n", r, dpf_k_,
                   S.dpf_cap / 1048576.0, rec ? (int) (S.dpf_cap / rec) : 0, rec / 1048576.0, 2.0 * S.dpf_cap / 1048576.0);
        }
        if (r < (int) plan_tot_.size()) {   // the byte plan against what this load really took (arenas included)
            size_t f2 = 0, t2 = 0; cudaMemGetInfo(&f2, &t2);
            const double used = plan_free_[r] - (double) f2;
            printf("fn_model: rank %d byte plan check: planned %.2f GiB (incl. %.2f GiB margin), used %.2f GiB, %.2f GiB free now\n", r,
                   plan_tot_[r] / 1073741824.0, 384.0 / 1024.0, used / 1073741824.0, f2 / 1073741824.0);
        }
        printf("fn_model: rank %d (dev %d) loaded: %.0f MiB free of %.0f; host experts so far: pinned %.0f MiB, pageable %.0f MiB%s\n", r, S.dev,
               fr / 1048576.0, tot / 1048576.0, g_host_pinned_bytes / 1048576.0, g_host_pageable_bytes / 1048576.0,
               g_host_pageable_bytes ? " (PAGEABLE: cudaMallocHost failed or P100E_FN_PIN=0; staging runs at pageable speed)" : "");
    }
    {
        int nad = 0; int64_t nq4 = 0, nc = 0;
        for (auto & S : rk_) for (auto & L : S.lw) if (L.adaptive) { ++nad; nq4 += L.hhot_gate.n; nc += L.cold_gate.n; }
        if (nad) printf("fn_model: adaptive layers %d: host copies %s (P100E_FN_ADAPT_Q4=%s): %lld Q4 records, %lld 2-bit records\n", nad / (int) rk_.size(),
                        adapt_q4_ ? "Q4" : "2-bit", adapt_q4_req_ < 0 ? "auto" : adapt_q4_req_ ? "1" : "0", (long long) nq4, (long long) nc);
    }
    lend_init();   // P100E_FN_LEND: decode-only expert slots in the prefetch arenas
}

// y[T][n_out] = W x[T][n_in]: the fast GEMV for T <= 8, the fold GEMM above
void fn_model::mv(rank_state & S, const dw & w, const float * x, float * y, int T) { gemm_pk(S, w.pk, w.raw, x, y, T); }
bool fn_model::can_preq(const dw & w, int T) {
    return T >= 1 && T <= 8 && !w.raw && w.pk.layout != fast::LAYOUT_Q8N && w.pk.type != GGML_TYPE_F16
           && fast::matvec_uses_a16(w.pk);
}
void fn_model::mv_preq(rank_state & S, const dw & w, const float * x, const void * qbuf, float * y, int T) {
    if (qbuf && can_preq(w, T)) { fast::matvec_prequantized(w.pk, x, qbuf, y, T, S.s); return; }
    mv(S, w, x, y, T);
}

void fn_model::sync_all() { for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); CK(cudaStreamSynchronize(S.s)); } }

void fn_model::grab(const char * name, int il, int r, const float * x, int64_t n) {
    if (!dump_ || r != 0) return;
    rank_state & S = rk_[r];
    std::vector<float> h((size_t) n);
    CK(cudaMemcpyAsync(h.data(), x, n * 4, cudaMemcpyDeviceToHost, S.s));
    CK(cudaStreamSynchronize(S.s));
    dumped_[il >= 0 ? std::string(name) + "-" + std::to_string(il) : std::string(name)] = std::move(h);
}

// hyper-connection mixer: out[T][E] = mix(res), inject[T][HC] (nullptr: none)
void fn_model::hc_mix(rank_state & S, const float * norm_w, const dw & down, const dw & up, const float * inject_w, float * out, float * inject, int T) {
    cudaEvent_t * ev = nullptr;   // P100E_FN_PROF_HC: events around each kernel (rank 0)
    if (prof_hc_ && &S == &rk_[0]) {
        if (hc_used_ >= hc_ev_.size()) { hc_ev_.emplace_back(7); for (auto & e : hc_ev_.back()) CK(cudaEventCreate(&e)); }
        ev = hc_ev_[hc_used_++].data();
    }
    auto mark = [&](int i) { if (ev) CK(cudaEventRecord(ev[i], S.s)); };
    mark(0);
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.res, norm_w, S.xn, E_, HC_, eps_);   // xn [T][HC*E]
    mark(1);
    // P100E_FN_HC_TILE=1 (off by default; other summation order): the Q8_0 down matvec as row tiles x K slices with the
    // activations in shared memory + one fixed-order reduce (fn_hc_kernels.cuh; partials in S.gout, free outside the FFN)
    static const bool hc_tile = getenv("P100E_FN_HC_TILE") && atoi(getenv("P100E_FN_HC_TILE")) != 0;
    if (!(hc_tile && !down.raw && down.pk.layout == fast::LAYOUT_Q8R &&
          fnhc::q8r_tile(down.pk.data, S.xn, S.a, S.gout, T, down.pk.n_in, down.pk.n_out, S.s)))
        mv(S, down, S.xn, S.a, T);                                                                               // lo [T][HCLR]
    mark(2);
    // P100E_FN_HC_Q8N with P100E_FN_HC_Q8N_SILU=1: silu_scale folded into the q8n up GEMV (the same x = silu(x * s) on its
    // staged copy; S.a is read only here); otherwise silu_scale_k, then gemm_pk runs the q8n GEMV
    // (a batched forward above 8 rows: the same fused GEMV in 8-row slabs; S.a is only read, so a refused slab falls back whole)
    auto q8n_fold = [&]() {
        if (T <= 8) return fnhc::q8n_gemv(up.pk.data, S.a, S.b, T, up.pk.n_in, up.pk.n_out, 1.0f / (float) HC_, S.s);
        if (!slab_) return false;
        for (int r0 = 0; r0 < T; r0 += 8)
            if (!fnhc::q8n_gemv(up.pk.data, S.a + (size_t) r0 * up.pk.n_in, S.b + (size_t) r0 * up.pk.n_out, std::min(8, T - r0), up.pk.n_in, up.pk.n_out, 1.0f / (float) HC_, S.s)) return false;
        return true;
    };
    if (up.pk.layout == fast::LAYOUT_Q8N && (T <= 8 || slab_) && fnhc::q8n_silu_fold() && q8n_fold()) {
        mark(3);
    } else {
    fnk::silu_scale_k<<<nb256((int64_t) T * HCLR_), 256, 0, S.s>>>(S.a, 1.0f / (float) HC_, (int64_t) T * HCLR_);
    mark(3);
    mv(S, up, S.a, S.b, T);                                                                                      // gate [T][HC*E]
    }
    mark(4);
    // P100E_FN_HC_TAIL=1: hc_mixed_k + dot_rows_k as one launch, same bits (fnhc::hc_tail)
    static const bool hc_tail = getenv("P100E_FN_HC_TAIL") && atoi(getenv("P100E_FN_HC_TAIL")) != 0;
    if (hc_tail && HCDIM_ == (int64_t) HC_ * E_) {
        fnhc::hc_tail(S.xn, S.b, out, inject_w, inject, T, E_, HC_, S.s);
        mark(5);
    } else {
    fnk::hc_mixed_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.xn, S.b, out, E_, HC_);
    mark(5);
    if (inject_w) fnk::dot_rows_k<<<dim3(HC_, T), 1024, 0, S.s>>>(inject_w, S.xn, inject, HCDIM_);
    }
    mark(6);
}
void fn_model::hc_prof_flush() {
    if (!prof_hc_ || hc_used_ == 0) return;
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaEventSynchronize(hc_ev_[hc_used_ - 1][6]));
    for (size_t i = 0; i < hc_used_; ++i)
        for (int k = 0; k < 6; ++k) { float ms = 0; CK(cudaEventElapsedTime(&ms, hc_ev_[i][k], hc_ev_[i][k + 1])); hc_sum_[k] += ms; }
    hc_n_ += (int64_t) hc_used_;
    hc_used_ = 0;
}

// ---- P100E_FN_QSA_PROF ----
static const char * const QP_NAMES[11] = {"", "fill+store", "idx_k", "idx_q", "score", "combine", "select", "kv_stats", "gather", "attn", "dense_attn"};
void fn_model::qp_mark(const rank_state & S, int T, int phase) {
    if (!qprof_ || &S != &rk_[0] || T > vr_) return;
    const size_t i = qp_ev_.size();
    if (i >= qp_pool_.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); qp_pool_.push_back(e); }
    CK(cudaEventRecord(qp_pool_[i], S.s));
    qp_ev_.push_back({phase, qp_pool_[i]});
}
void fn_model::qp_flush() {
    if (!qprof_ || qp_ev_.empty()) return;
    int prev = 0; CK(cudaGetDevice(&prev));
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaEventSynchronize(qp_ev_.back().second));
    for (size_t i = 0; i < qp_ev_.size(); ++i) {
        if (qp_ev_[i].first == 0) { ++qp_layers_; continue; }
        float ms = 0; CK(cudaEventElapsedTime(&ms, qp_ev_[i - 1].second, qp_ev_[i].second));
        qp_sum_[qp_ev_[i].first] += ms;
    }
    ++qp_fw_;
    qp_ev_.clear();
    CK(cudaSetDevice(prev));
}
void fn_model::qsa_prof_report(const char * tag) {
    if (!qprof_) return;
    qp_flush();
    if (qp_fw_ > 0) {
        double tot = 0;
        printf("fn qsa prof %s: %lld decode / verify forwards, %.1f attention layers each; GPU ms per forward (rank 0):", tag, (long long) qp_fw_, (double) qp_layers_ / qp_fw_);
        for (int k = 1; k < 11; ++k) { printf(" %s %.3f", QP_NAMES[k], qp_sum_[k] / qp_fw_); tot += qp_sum_[k]; }
        printf("; total %.3f; host kvs_begin %.3f ms", tot / qp_fw_, qp_host_ms_ / qp_fw_);
        if (rk_[0].kvs_hm) {   // KV streaming: decode / verify hit rate since the last report
            static unsigned long long last[2] = {0, 0};
            unsigned long long hm[4] = {};
            CK(cudaSetDevice(rk_[0].dev));
            CK(cudaMemcpy(hm, rk_[0].kvs_hm, sizeof(hm), cudaMemcpyDeviceToHost));
            const unsigned long long h = hm[0] - last[0], m = hm[1] - last[1];
            printf("; kv decode reads %llu per forward, %.1f%% from VRAM", (h + m) / (unsigned long long) qp_fw_, h + m ? 100.0 * h / (h + m) : 0.0);
            last[0] = hm[0]; last[1] = hm[1];
        }
        printf("\n");
        fflush(stdout);
    }
    for (double & x : qp_sum_) x = 0;
    qp_host_ms_ = 0; qp_fw_ = 0; qp_layers_ = 0;
}

void fn_model::hc_combine(rank_state & S, const float * block_out, const float * inject, int T) {
    fnk::hc_combine_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.res, block_out, inject, E_, HC_);
}

// PLE (layer PLE_LAYER_, applied to the residual before the attention mixer); tokens[i] at positions seq().n_past + i
// PLE rows -> the OS: every row's page asked for at once, so the disk reads run in parallel instead of one page fault
// at a time. Windows: PrefetchVirtualMemory (P100E_FN_PLE_PREFETCH). Linux: madvise(MADV_WILLNEED) per row
// page, which only queues the reads (P100E_FN_PLE_ASYNC=1; off by default). A SATA SSD (CPU-only
// bench): 64 fresh rows = 16.5 ms through serial faults, 0.75 ms after WILLNEED (0.4 ms to submit).
// Pure scheduling: the bytes read are the same.
static bool ple_async_on() {
    static const bool on = getenv("P100E_FN_PLE_ASYNC") && atoi(getenv("P100E_FN_PLE_ASYNC")) != 0;
    return on;
}
static void ple_willneed(const uint8_t * base, const int64_t * rowid, size_t n, size_t rb) {
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges(n);
    for (size_t k = 0; k < n; ++k) { ranges[k].VirtualAddress = (void *) (base + (size_t) rowid[k] * rb); ranges[k].NumberOfBytes = rb; }
    if (n) PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);   // best effort
#else
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    uintptr_t last = 0;
    for (size_t k = 0; k < n; ++k) {
        const uintptr_t a = (uintptr_t) (base + (size_t) rowid[k] * rb), a0 = a & ~(pg - 1), a1 = (a + rb + pg - 1) & ~(pg - 1);
        if (a0 == last) continue;   // the previous row's page
        madvise((void *) a0, a1 - a0, MADV_WILLNEED);   // best effort
        last = a0;
    }
#endif
}

void fn_model::ple(rank_state & S, int il, const std::vector<int32_t> & tokens) {
    const int T = (int) tokens.size();
    layer_w & L = S.lw[il];
    // n-gram hash rows (host): ctx[0] = token, ctx[s] = s-th predecessor (EOS when missing or past an EOS)
    const gguf_tensor * tab = g_.find("per_layer_token_embd.weight");
    if (!tab) throw std::runtime_error("fn_model: missing per_layer_token_embd.weight");
    const size_t rb = tensor_nbytes(tab->type, tab->ne) / (size_t) tab->ne[1];
    std::vector<uint8_t> rows((size_t) T * PLE_HEADS_ * rb);
    // the table is a memory-mapped 28.8 GB file: each row is its own page fault (~0.1 ms from disk), 48 rows per token.
    // Pass 1 computes every row; the OS is asked to fetch all of them at once (PrefetchVirtualMemory: batched,
    // parallel disk reads); pass 2 copies. Without this a 512-token chunk spent ~2.2 s here on a SATA disk.
    std::vector<int64_t> rowid;
    ple_rowids(tokens, seq().n_past, rowid);
    {
        static const bool pf_on = !getenv("P100E_FN_PLE_PREFETCH") || atoi(getenv("P100E_FN_PLE_PREFETCH")) != 0;
#ifdef _WIN32
        if (pf_on) ple_willneed(tab->data, rowid.data(), rowid.size(), rb);
#else
        if (pf_on && ple_async_on()) ple_willneed(tab->data, rowid.data(), rowid.size(), rb);
#endif
    }
    for (size_t k = 0; k < rowid.size(); ++k) memcpy(rows.data() + k * rb, tab->data + (size_t) rowid[k] * rb, rb);
    CK(cudaMemcpyAsync(S.qstage, rows.data(), rows.size(), cudaMemcpyHostToDevice, S.s));
    dequant_f32(tab->type, S.qstage, S.ple_emb, (int64_t) T * E_, S.s);   // [T][heads*dim] = [T][E]
    grab("ple_embd", -1, (int) (&S - rk_.data()), S.ple_emb, (int64_t) T * E_);
    mv(S, L.ple_key, S.ple_emb, S.a, T);                                       // key [T][HC*E]
    mv(S, L.ple_value, S.ple_emb, S.b, T);                                     // value [T][E]
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.a, L.ple_norm_key, S.a, E_, HC_, eps_);
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.res, L.ple_norm_query, S.xn, E_, HC_, eps_);
    fnk::ple_gate_k<<<dim3(HC_, T), 1024, 0, S.s>>>(S.a, S.xn, S.inject, E_);          // gate [T][HC] (S.inject as scratch)
    grab("ple_gate", il, (int) (&S - rk_.data()), S.inject, (int64_t) T * HC_);
    fnk::ple_gated_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.b, S.inject, S.c, E_, HC_);   // gated [T][HC*E]
    // normalized rows appended to the conv history (rows PLE_HIST_.. of ple_hist), conv, residual update
    float * xall = S.sq[cur_].ple_hist;
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.c, L.ple_norm_conv, xall + (size_t) PLE_HIST_ * HCDIM_, E_, HC_, eps_);
    fnk::ple_conv_k<<<dim3(nb256(HCDIM_), T), 256, 0, S.s>>>(xall, L.ple_conv1d, S.c, S.res, HCDIM_, PLE_HIST_, PLE_KERN_, PLE_NGRAM_, T);
    // history <- last PLE_HIST_ rows of xall (oldest first)
    CK(cudaMemcpyAsync(S.b, xall + (size_t) T * HCDIM_, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    CK(cudaMemcpyAsync(xall, S.b, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
}

void fn_model::layer_attn(rank_state & S, int il, const float * cur, float * out, int T, int part) {
    layer_w & L = S.lw[il];
    if (part == 3) {
        static const bool sig_a16 = getenv("P100E_FN_SIG_A16") && atoi(getenv("P100E_FN_SIG_A16")) != 0;
        const int n_in = S.Hr * HD_;
        if (sig_a16 && T <= 8 && can_preq(L.attn_output, T) && (n_in % 32 == 0)) {
            const int ng = n_in / 32;
            const int gpb = 32; // 256 threads / 8 lanes per group
            fnk::sigmoid_mul_a16_k<<<dim3((ng + gpb - 1) / gpb, T), 256, 0, S.s>>>(S.b, S.d, S.mv_scratch, T, n_in);
            fast::matvec_prequantized(L.attn_output.pk, S.b, S.mv_scratch, out, T, S.s);
            return;
        }
        k::sigmoid_mul(S.b, S.d, (int64_t) T * n_in, S.s);
        mv(S, L.attn_output, S.b, out, T);
        return;
    }
    if (part != 2) {
    const bool pq = T <= 8 && (can_preq(L.attn_q, T) || can_preq(L.attn_k, T) || can_preq(L.attn_v, T));
    if (pq) fast::matvec_quantize(cur, E_, T, S.mv_scratch, S.s);
    mv_preq(S, L.attn_q, cur, pq ? S.mv_scratch : nullptr, S.a, T);             // [T][H][2*HD]
    k::split_q_gate(S.a, S.c, S.d, T, S.Hr, HD_, S.s);                          // q -> c [T][H][HD], gate -> d [T][H*HD]
    k::rmsnorm(S.c, L.attn_q_norm, S.c, (int64_t) T * S.Hr, HD_, eps_, S.s);
    if (T <= 8 && L.attn_kv.d) {
        const fast::mv_out parts[2] = {{S.e, L.attn_k.pk.n_out}, {S.g, L.attn_v.pk.n_out}};
        fast::matvec_prequantized_parts(L.attn_kv.pk, cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
    } else {
        mv_preq(S, L.attn_k, cur, pq ? S.mv_scratch : nullptr, S.e, T);         // [T][HKV][HD]
        mv_preq(S, L.attn_v, cur, pq ? S.mv_scratch : nullptr, S.g, T);
    }
    k::rmsnorm(S.e, L.attn_k_norm, S.e, (int64_t) T * S.HKVr, HD_, eps_, S.s);
    rope_rows(S, S.c, T, S.Hr, HD_);
    rope_rows(S, S.e, T, S.HKVr, HD_);
    if (part == 1) return;
    }
    // docs/FN_MULTICHAT.md piece 4: a batched forward runs this middle part once per sequence (slot cur_) on its rows
    // brow0_.. of the batch's q / k / v / output / position rows (0 otherwise: the same pointers)
    const size_t br = (size_t) brow0_;
    float * const Qc = S.c + br * S.Hr * HD_, * const Ob = S.b + br * S.Hr * HD_;
    float * const Ke = S.e + br * S.HKVr * HD_, * const Vg = S.g + br * S.HKVr * HD_;
    const int32_t * const Ps = S.pos + br;
    qp_mark(S, T, 0);
    static const int cublas_attn_t = getenv("P100E_FN_ATTN_T") ? atoi(getenv("P100E_FN_ATTN_T")) : 5;
    const int N_all = seq().n_past + T;
    const bool pa = ptime_ && time_on_ && &S == &rk_[0];   // P100E_FN_PROMPT_TIME: rank 0's attention split (events)
    if (pa) pt_attn_mark(S, 0);
    static const bool qsa_force = getenv("P100E_FN_QSA_FORCE") && atoi(getenv("P100E_FN_QSA_FORCE")) != 0;   // test: sparse path even when it selects every cell
    const bool sparse = qsa_ && (N_all > QSA_W_ || qsa_force);
    const bool kvs = S.sq[cur_].kh[il] != nullptr;   // KV streaming: kc / vc are a cache, kh / vh hold every cell
    if (kvs) {
        // cache blocks for the batch's cells (+ dense: rows [0, N_all) in place; decode: hot-set refresh), then the batch's
        // rows -> staging -> host rows and their cache rows (the same bytes the plain store writes)
        if (qprof_ && &S == &rk_[0] && T <= vr_) {
            const auto h0 = std::chrono::steady_clock::now();
            kvs_begin(S, il, T, sparse);
            qp_host_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
        } else kvs_begin(S, il, T, sparse);
        if (kv_mode_ != 0) qsa::kv_store(kv_mode_, Ke, Vg, S.kvs_sk, S.kvs_sv, T, 0, S.HKVr, HD_, S.s);
        else k::kv_store(Ke, Vg, (float *) S.kvs_sk, (float *) S.kvs_sv, T, 0, S.HKVr * HD_, S.s);
        qsa::kv_scatter(S.kvs_sk, S.kvs_sv, T, seq().n_past, S.sq[cur_].kvs_bslot[il], RATIO_, kvs_cell_bytes(S.HKVr), S.sq[cur_].kc[il], S.sq[cur_].vc[il], S.sq[cur_].kh[il], S.sq[cur_].vh[il], S.s);
    } else if (kv_mode_ != 0) qsa::kv_store(kv_mode_, Ke, Vg, S.sq[cur_].kc[il], S.sq[cur_].vc[il], T, seq().n_past, S.HKVr, HD_, S.s);
    else k::kv_store(Ke, Vg, (float *) S.sq[cur_].kc[il], (float *) S.sq[cur_].vc[il], T, seq().n_past, S.HKVr * HD_, S.s);
    // the dense paths read f32 rows: the cache itself, or (f16 cache) the window [0, N_all) converted into kf / vf
    const float * kd = (const float *) S.sq[cur_].kc[il], * vd = (const float *) S.sq[cur_].vc[il];
    if (kv_mode_ != 0 && !sparse) { qsa::kv_window_f32(kv_mode_, S.sq[cur_].kc[il], S.sq[cur_].vc[il], S.kf, S.vf, N_all, S.HKVr, HD_, S.s); kd = S.kf; vd = S.vf; }
    qp_mark(S, T, 1);
    if (qsa_) {
        // indexer keys of this chunk: raw (f16-rounded as the reference caches them); complete blocks [b0, b1) get their
        // pooled, normed, roped key; the raw keys of the incomplete tail are carried for the next chunk
        mv(S, L.idx_k, cur, S.qk_raw, T);
        qsa::round_f16(S.qk_raw, (int64_t) T * IDX_D_, S.s);
        const int b0 = seq().n_past / RATIO_, b1 = N_all / RATIO_;
        if (b1 > 0) ensure_kblk(S, cur_, b1);
        if (b1 > b0) {
            float * kb = S.sq[cur_].kblk[il] + (size_t) b0 * IDX_D_;
            qsa::pool_blocks(S.sq[cur_].ktail[il], S.qk_raw, seq().n_past, b0, b1, RATIO_, qring_, IDX_D_, kb, S.s);
            k::rmsnorm(kb, L.idx_k_norm, kb, b1 - b0, IDX_D_, eps_, S.s);
            rope_blocks(S, kb, b0, b1 - b0);
        }
        qsa::save_tail(S.qk_raw, seq().n_past, T, qring_, IDX_D_, S.sq[cur_].ktail[il], S.s);   // the last QSA_RING raw keys (tail + MTP rollback)
        grab("indexer_k", il, (int) (&S - rk_.data()), S.sq[cur_].kblk[il], (int64_t) b1 * IDX_D_);
        qp_mark(S, T, 2);
    }
    if (pa) pt_attn_mark(S, 1);   // projections + rope + KV store + indexer keys
    if (sparse) {
        // sparse: score the full blocks per query (cuBLAS, slabs of QSA_SL rows), select the top cells, attend over them
        mv(S, L.idx_q, cur, S.qq, T);
        k::rmsnorm(S.qq, L.idx_q_norm, S.qq, (int64_t) T * IDX_H_, IDX_D_, eps_, S.s);
        rope_rows(S, S.qq, T, IDX_H_, IDX_D_);
        grab("indexer_q", il, (int) (&S - rk_.data()), S.qq, (int64_t) T * IDX_H_ * IDX_D_);
        qp_mark(S, T, 3);
        const int NB = N_all / RATIO_;   // block keys available (every query's visible blocks are among them)
        const float one = 1.0f, zero = 0.0f;
        CB(cublasSetStream(S.cb, S.s));
        for (int t0 = 0; t0 < T; t0 += QSA_SL_) {
            const int m = std::min(QSA_SL_, T - t0);
            // row-major S[m*H][NB] = Q[m*H][D] . Kb[NB][D]^T  (column-major view: S^T = Kb^T-as-(D x NB) ... Q)
            CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, NB, m * IDX_H_, IDX_D_, &one, S.sq[cur_].kblk[il], IDX_D_, S.qq + (size_t) t0 * IDX_H_ * IDX_D_, IDX_D_, &zero, S.qsa_s, NB));
            qp_mark(S, T, 4);
            qsa::combine(S.qsa_s, S.qsa_c, Ps + t0, m, IDX_H_, NB, RATIO_, S.s);
            qp_mark(S, T, 5);
            qsa::select(S.qsa_c, NB, Ps + t0, m, RATIO_, QSA_W_, S.sel + (size_t) t0 * QSA_W_, S.seln + t0, S.s);
            qp_mark(S, T, 6);
        }
        if (pa) pt_attn_mark(S, 2);   // indexer query + block scores + select
        static const bool sel_sum = getenv("P100E_FN_QSA_SEL_SUM") && atoi(getenv("P100E_FN_QSA_SEL_SUM")) != 0;
        if (sel_sum) {   // test: an order-independent checksum of every (query position, selected cell) pair, printed at exit
            if (!S.sel_sum) { CK(cudaMalloc(&S.sel_sum, 8)); CK(cudaMemset(S.sel_sum, 0, 8)); }
            qsa::sel_checksum(S.sel, S.seln, Ps, T, QSA_W_, S.sel_sum, S.s);
            S.sel_n += T;
        }
        if (!kvs) qsa::attention(Qc, S.sq[cur_].kc[il], S.sq[cur_].vc[il], kv_mode_, S.sel, S.seln, Ob, T, S.Hr, S.HKVr, HD_, QSA_W_, 1.0f / sqrtf((float) HD_), S.s);
        else {
            // decode / verify: each selected cell's row from the cache or in place from host RAM; prompt chunks: a copy of
            // rows [0, N_all) (one layer at a time), the plain kernel over it
            const bool dec = T <= vr_ || !S.kvs_wk;   // (vr_: lookup / longer MTP verifies too)
            const bool gat = dec && S.kvs_mk && T <= vr_;   // misses gathered into VRAM rows first (one wide PCIe pass)
            // P100E_FN_KV_DEDUP=1: a cell missed by several rows of a verify batch crosses PCIe once
            const bool dedup = qsa::dedup_enabled();
            unsigned long long ep = 0, * own = dedup && gat && T * QSA_W_ <= 0xffff ? qsa::kv_dedup_table(o_.n_ctx, ep) : nullptr;
            // P100E_FN_KV_PSTATS=N: a prompt chunk counts the selections of its last N rows only (the
            // counts pick which blocks stay in VRAM for decode; the contended atomics of all 512 rows took ~4.5 ms per
            // layer and chunk on the P100). The attention reads the same bytes either way: same output bits.
            // Prompt chunks only (!dec), so it never overlaps the dedup table (decode / verify only, own needs gat).
            static const int pstats = getenv("P100E_FN_KV_PSTATS") ? atoi(getenv("P100E_FN_KV_PSTATS")) : 0;
            const int t0s = !dec && pstats > 0 && pstats < T ? T - pstats : 0;
            qsa::kv_stats(S.sel + (size_t) t0s * QSA_W_, S.seln + t0s, T - t0s, QSA_W_, RATIO_, S.sq[cur_].kvs_bslot[il], S.sq[cur_].kvs_cnt[il], S.kvs_hm + (dec ? 0 : 2), dec ? S.kvs_rsel : nullptr, gat, S.s, own, ep);
            qp_mark(S, T, 7);
            if (gat) qsa::kv_gather_miss(S.sel, S.seln, S.kvs_rsel, T, QSA_W_, S.sq[cur_].kh[il], S.sq[cur_].vh[il], S.kvs_mk, S.kvs_mv, kvs_cell_bytes(S.HKVr), S.s, own);
            qp_mark(S, T, 8);
            if (dec)
                qsa::attention_stream(Qc, S.sq[cur_].kc[il], S.sq[cur_].vc[il], gat ? S.kvs_mk : S.sq[cur_].kh[il], gat ? S.kvs_mv : S.sq[cur_].vh[il], kv_mode_, S.kvs_rsel, S.seln, Ob, T,
                                      S.Hr, S.HKVr, HD_, QSA_W_, 1.0f / sqrtf((float) HD_), S.s);
            else {
                // P100E_FN_KV_WIN_DELTA=1: inside one layer-major prompt a layer runs all its chunks in a
                // row, so the window already holds rows [0, n_past) of this layer from the previous chunk's copy: copy only
                // the new rows (the same bytes). seq().lm_win (set by prefill_layer_major) keeps it to that case.
                static const bool win_delta = getenv("P100E_FN_KV_WIN_DELTA") && atoi(getenv("P100E_FN_KV_WIN_DELTA")) != 0;
                const size_t cb = kvs_cell_bytes(S.HKVr);
                const size_t from = win_delta && seq().lm_win && S.kvs_win_owner == cur_ && S.sq[cur_].kvs_win_il == il && S.sq[cur_].kvs_win_n == seq().n_past ? (size_t) seq().n_past : 0;
                const size_t n = ((size_t) N_all - from) * cb;
                CK(cudaMemcpyAsync(S.kvs_wk + from * cb, S.sq[cur_].kh[il] + from * cb, n, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(S.kvs_wv + from * cb, S.sq[cur_].vh[il] + from * cb, n, cudaMemcpyHostToDevice, S.s));
                S.sq[cur_].kvs_win_il = seq().lm_win ? il : -1; S.sq[cur_].kvs_win_n = N_all;
                S.kvs_win_owner = cur_;   // the shared window now holds this slot's rows (piece 2: another slot's key never matches)
                S.kvs_win_bytes += 2 * (int64_t) n;
                if (pa) pt_attn_mark(S, 3);   // the prompt window copy
                qsa::attention(Qc, S.kvs_wk, S.kvs_wv, kv_mode_, S.sel, S.seln, Ob, T, S.Hr, S.HKVr, HD_, QSA_W_, 1.0f / sqrtf((float) HD_), S.s);
            }
        }
        qp_mark(S, T, 9);
    } else if (cublas_attn_t > 0 && T >= cublas_attn_t && (vr_ == MTP_ROWS || T > vr_)) {   // (a longer verify batch: the decode kernel, T = 1 bits)
        // prefill: per q head two f32 GEMMs through cuBLAS + a causal softmax (the reference kernel is O(T^2) serial per
        // query and takes seconds at 2048 rows); scores [T][N] in S.gout (free until the FFN). cuBLAS column-major view:
        // Q_h^T is HD x T with ld H*HD, K_g^T is HD x N with ld HKV*HD -> S^T (N x T) = K Q^T; O^T (HD x T) = V^T P^T.
        const int N = seq().n_past + T, G = S.Hr / S.HKVr;
        if ((size_t) T * N > (size_t) o_.max_t * NEXPU_ * std::max(E_, FFE_)) throw std::runtime_error("fn_model: attention scratch too small for this context");
        const float one = 1.0f, zero = 0.0f;
        float * sc = S.gout;
        CB(cublasSetStream(S.cb, S.s));
        for (int h = 0; h < S.Hr; ++h) {
            const int g = h / G;
            const float * q = Qc + (size_t) h * HD_;
            const float * k = kd + (size_t) g * HD_;
            const float * v = vd + (size_t) g * HD_;
            CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, N, T, HD_, &one, k, S.HKVr * HD_, q, S.Hr * HD_, &zero, sc, N));
            fnk::causal_softmax_k<<<T, 256, 0, S.s>>>(sc, N, seq().n_past, 1.0f / sqrtf((float) HD_));
            CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD_, T, N, &one, v, S.HKVr * HD_, sc, N, &zero, Ob + (size_t) h * HD_, S.Hr * HD_));
        }
    } else {
        // decode / MTP verify: the serial reference kernel (default), or P100E_FN_ATTN_FAST=1 its online-softmax
        // warp-per-key twin (not bit-identical; falls back to the reference for a shape it does not take)
        static const bool attn_fast = getenv("P100E_FN_ATTN_FAST") && atoi(getenv("P100E_FN_ATTN_FAST")) != 0;
        if (!attn_fast || !k::attention_fast(Qc, kd, vd, Ob, T, seq().n_past, S.Hr, S.HKVr, HD_, 1.0f / sqrtf((float) HD_), S.s))
            k::attention(Qc, kd, vd, Ob, T, seq().n_past, S.Hr, S.HKVr, HD_, 1.0f / sqrtf((float) HD_), S.s);
        qp_mark(S, T, 10);
    }
    if (part == 2) return;
    if (pa) pt_attn_mark(S, 4);   // attention (sparse, or dense cuBLAS)
    k::sigmoid_mul(S.b, S.d, (int64_t) T * S.Hr * HD_, S.s);
    mv(S, L.attn_output, S.b, out, T);
    if (pa) pt_attn_mark(S, 5);   // gate + output projection
}

// ---- KV streaming (P100E_FN_KV_VRAM_CELLS, fn_model.h) ----
size_t fn_model::kvs_cell_bytes(int HKVr) const { return (size_t) HKVr * qsa::kv_row_bytes(kv_mode_, HD_); }

void fn_model::kvs_flush(rank_state & S, int il, void * list) {
    qsa::kv_fill_list & L = *(qsa::kv_fill_list *) list;
    for (int k = 0; k < L.n; ++k) S.kvs_fill_blocks += L.j[k].copy;
    qsa::kv_fill(L, S.sq[cur_].kh[il], S.sq[cur_].vh[il], S.sq[cur_].kc[il], S.sq[cur_].vc[il], S.sq[cur_].kvs_bslot[il], RATIO_, kvs_cell_bytes(S.HKVr), S.s);
    L.n = 0;
}

// block b -> cache block `slot` (host mirror now, device table + copy in stream order); a list never names a slot twice
void fn_model::kvs_place(rank_state & S, int il, void * list, int b, int slot, bool copy) {
    qsa::kv_fill_list & L = *(qsa::kv_fill_list *) list;
    auto & K = S.sq[cur_].kvs[il];
    bool dup = L.n == qsa::KV_FILL_MAX;
    for (int k = 0; k < L.n && !dup; ++k) dup = L.j[k].slot == slot;
    if (dup) kvs_flush(S, il, list);
    const int old = slot < (int) K.owner.size() ? K.owner[slot] : -1;
    if (old >= 0 && old != b) K.bslot[old] = -1;
    if (b < (int) K.bslot.size() && K.bslot[b] >= 0 && K.bslot[b] != slot) K.owner[K.bslot[b]] = -1;   // b moves: its old cache block is free
    if (b < (int) K.bslot.size()) K.bslot[b] = slot;
    if (slot < (int) K.owner.size()) K.owner[slot] = b;
    L.j[L.n++] = qsa::kv_fill_job{b, slot, old != b ? old : -1, copy ? 1 : 0};
}

void fn_model::kvs_begin(rank_state & S, int il, int T, bool sparse) {
    auto & K = S.sq[cur_].kvs[il];
    const int R = RATIO_, N_all = seq().n_past + T, nb = (N_all + R - 1) / R;
    const int NCB = K.owner.size();   // this slot's cache blocks (the extra slots may hold fewer cells)
    qsa::kv_fill_list L;
    if (!sparse) {   // dense: the plain paths read cache rows [0, N_all): block b in cache block b (after a reset it may not be)
        for (int b = 0; b < nb; ++b) if (K.bslot[b] != b) kvs_place(S, il, &L, b, b, b * R < seq().n_past);
    } else {
        for (int b = seq().n_past / R; b < nb; ++b) {   // the batch's blocks
            if (K.bslot[b] >= 0) continue;
            int slot = b;
            if (b >= NCB) { slot = NCB - kvs_ring_ + K.ring_next; K.ring_next = (K.ring_next + 1) % kvs_ring_; }
            kvs_place(S, il, &L, b, slot, b * R < seq().n_past);
        }
    }
    const bool dec = T <= vr_;   // (as layer_attn: verify batches up to vr_ rows)
    if (sparse && !dec) { K.want = true; K.big = true; }   // a prompt chunk's counts: refresh at the first decode forward, uncapped
    if (dec && sparse && N_all > (int) K.owner.size() * R) {
        if (K.pending && cudaEventQuery(S.sq[cur_].kvs_ev[il]) == cudaSuccess) { K.pending = false; kvs_refresh(S, il, &L); K.since = 0; }
        else if (!K.pending && (K.want || ++K.since >= kvs_every_)) {
            // counts -> pinned host (applied at a later forward, once landed: no sync), then cleared
            const size_t n = (size_t) (seq().n_past / R + 1) * 4;
            CK(cudaMemcpyAsync(S.sq[cur_].kvs_cnt_h[il], S.sq[cur_].kvs_cnt[il], n, cudaMemcpyDeviceToHost, S.s));
            CK(cudaMemsetAsync(S.sq[cur_].kvs_cnt[il], 0, n, S.s));
            CK(cudaEventRecord(S.sq[cur_].kvs_ev[il], S.s));
            K.pending = true; K.want = false;
            K.ncnt = (int) (n / 4);   // blocks copied (read back by kvs_refresh)
        }
    }
    kvs_flush(S, il, &L);
}

// the hot cache blocks [0, NCB - ring) <- the most-selected blocks by decayed counts (ties: lower block); blocks in the
// recent ring are left out (already cached); victims: free cache blocks first, then the lowest scores
void fn_model::kvs_refresh(rank_state & S, int il, void * list) {
    auto & K = S.sq[cur_].kvs[il];
    const int R = RATIO_, NCB = (int) K.owner.size(), HOT = NCB - std::min(kvs_ring_, std::max(0, NCB - 1));   // this slot's cache (extra slots: fewer cells)
    const int ncnt = std::min(K.ncnt, (int) K.score.size());   // blocks whose counts landed
    const int nvis = std::min((seq().n_past + R - 1) / R, (int) K.score.size());
    const uint32_t * c = S.sq[cur_].kvs_cnt_h[il];
    for (int b = 0; b < (int) K.score.size(); ++b) K.score[b] = 0.5f * K.score[b] + (b < ncnt ? (float) c[b] : 0.0f);
    std::vector<int> cand;
    for (int b = 0; b < nvis; ++b) if (K.score[b] > 0 && !(K.bslot[b] >= HOT)) cand.push_back(b);
    auto better = [&](int a, int b) { return K.score[a] != K.score[b] ? K.score[a] > K.score[b] : a < b; };
    if ((int) cand.size() > HOT) { std::nth_element(cand.begin(), cand.begin() + HOT, cand.end(), better); cand.resize(HOT); }
    std::sort(cand.begin(), cand.end(), better);
    std::vector<char> want(K.score.size(), 0);
    for (int b : cand) want[b] = 1;
    std::vector<int> vict, add;
    for (int sl = 0; sl < HOT; ++sl) { const int o = K.owner[sl]; if (o < 0 || !want[o]) vict.push_back(sl); }
    std::sort(vict.begin(), vict.end(), [&](int a, int b) {
        const int oa = K.owner[a], ob = K.owner[b];
        if ((oa < 0) != (ob < 0)) return oa < 0;
        const float sa = oa < 0 ? 0.0f : K.score[oa], sb = ob < 0 ? 0.0f : K.score[ob];
        return sa != sb ? sa < sb : a < b;
    });
    for (int b : cand) if (K.bslot[b] < 0) add.push_back(b);
    const int n = std::min({(int) add.size(), (int) vict.size(), K.big ? INT32_MAX : kvs_cap_});
    for (int i = 0; i < n; ++i) kvs_place(S, il, list, add[i], vict[i], true);
    K.swaps += n; ++K.refreshes; K.big = false;
}

void fn_model::layer_gdn(rank_state & S, int il, const float * cur, float * out, int T) {
    layer_w & L = S.lw[il];
    const bool pq = T <= 8 && (can_preq(L.attn_qkv, T) || can_preq(L.attn_gate, T) || can_preq(L.ssm_beta, T) || can_preq(L.ssm_alpha, T));
    if (pq) fast::matvec_quantize(cur, E_, T, S.mv_scratch, S.s);
    if (T <= 8 && L.gdn_qkvg.d) {
        const fast::mv_out parts[2] = {{S.a, L.attn_qkv.pk.n_out}, {S.b, L.attn_gate.pk.n_out}};
        fast::matvec_prequantized_parts(L.gdn_qkvg.pk, cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
    } else {
        mv_preq(S, L.attn_qkv, cur, pq ? S.mv_scratch : nullptr, S.a, T);           // [T][CONV_C]
        mv_preq(S, L.attn_gate, cur, pq ? S.mv_scratch : nullptr, S.b, T);          // z [T][HV*DV]
    }
    if (T <= 8 && L.gdn_ba.d) {
        const fast::mv_out parts[2] = {{S.d, L.ssm_beta.pk.n_out}, {S.e, L.ssm_alpha.pk.n_out}};
        fast::matvec_prequantized_parts(L.gdn_ba.pk, cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
    } else {
        mv_preq(S, L.ssm_beta, cur, pq ? S.mv_scratch : nullptr, S.d, T);           // [T][HV]
        mv_preq(S, L.ssm_alpha, cur, pq ? S.mv_scratch : nullptr, S.e, T);          // [T][HV]
    }
    static const bool gdn_ref = getenv("P100E_FN_GDN_REF") && atoi(getenv("P100E_FN_GDN_REF")) != 0;
    const bool oq = !gdn_ref && can_preq(L.ssm_out, T);
    gdn_core(S, il, T, 0, oq ? S.mv_scratch : nullptr);
    mv_preq(S, L.ssm_out, S.g, oq ? S.mv_scratch : nullptr, out, T);
}

// rows r0..r0+T-1 of the projections in S.a (qkv) / S.b (z) / S.d (beta) / S.e (alpha) -> S.g rows, with slot cur_'s
// conv / ssm state and snapshots (r0 = 0: layer_gdn; a batched forward: one call per sequence on its own rows)
void fn_model::gdn_core(rank_state & S, int il, int T, int r0, void * qbuf) {
    layer_w & L = S.lw[il];
    const size_t r = (size_t) r0;
    float * const xa = S.a + r * S.CONVr, * const zb = S.b + r * S.HVr * DV_, * const yc = S.c + r * S.CONVr;
    float * const bd = S.d + r * S.HVr, * const ae = S.e + r * S.HVr, * const og = S.g + r * S.HVr * DV_;
    static const bool gdn_ref = getenv("P100E_FN_GDN_REF") && atoi(getenv("P100E_FN_GDN_REF")) != 0;
    static const bool gdn_fuse = !(getenv("P100E_GDN_FUSE") && atoi(getenv("P100E_GDN_FUSE")) == 0);
    if (gdn_ref) {   // reference per-op kernels (src/kernels.cu) + the sigmoid-gated norm
        k::gdn_gates(ae, bd, L.ssm_dt, L.ssm_a, T, S.HVr, S.s);
        k::conv1d_silu(xa, S.sq[cur_].conv_state[il], L.ssm_conv1d, yc, T, S.CONVr, S.s);
        k::gdn_recurrent(yc, ae, bd, S.sq[cur_].ssm_state[il], og, T, S.HKr, S.HVr, DK_, DV_, eps_, S.s);   // [T][HV][DV]
        grab("attn_output", il, (int) (&S - rk_.data()), og, (int64_t) T * S.HVr * DV_);
        fnk::rmsnorm_sig_gated_k<<<(unsigned) (T * S.HVr), nthreads_for(DV_), 0, S.s>>>(og, L.ssm_norm, zb, og, DV_, eps_);
    } else {         // fast fused delta net (src/fast/ssm.cu) with the sigmoid output gate
        fast::GdnWeights w; w.conv_w = L.ssm_conv1d; w.dt_bias = L.ssm_dt; w.ssm_a = L.ssm_a; w.norm_w = L.ssm_norm; w.gate = 1;
        float * cs_base = snap_shared_cap_ > 0 ? S.sq[0].conv_snap[il] : S.sq[cur_].conv_snap[il];
        float * ss_base = snap_shared_cap_ > 0 ? S.sq[0].ssm_snap[il] : S.sq[cur_].ssm_snap[il];
        const bool snap = ss_base && T >= 2 && T <= vr_;   // verify batch: per-row state snapshots for rollback
        const size_t sn0 = snap_shared_cap_ > 0 ? (size_t) seq().snap0 : 0;
        unsigned int * fcnt = (gdn_fuse && T == 1 && !snap && r0 == 0) ? S.gdn_fuse_cnt : nullptr;
        fast::gdn_layer(xa, ae, bd, zb, w, S.sq[cur_].conv_state[il], S.sq[cur_].ssm_state[il], yc, ae, bd, og, T, S.HKr, S.HVr, DK_, eps_, S.s,
                        qbuf, snap ? cs_base + sn0 * (size_t) S.CONVr * 3 : nullptr,
                        snap ? ss_base + sn0 * (size_t) S.HVr * DK_ * DV_ : nullptr, 0, 0, 0, 0, fcnt);
    }
}

// router on rank 0 (the mixed input is replicated): probs = softmax(logits), top-k by prob (ties: lower id), weights
// normalized to sum 1 (norm_w) and scaled by expert_weights_scale when set. ids/wts: [T][NEXPU]
// route_k for the model's expert count (gpu_route() admits 512 and 256)
void fn_model::route_launch(int T, const float * logits, int32_t * ids, float * wts, int K, float scale, cudaStream_t s) const {
    if (NEXP_ == 256) fnk::route_k<256><<<T, 256, 0, s>>>(logits, ids, wts, K, scale);
    else              fnk::route_k<512><<<T, 512, 0, s>>>(logits, ids, wts, K, scale);
}
bool fn_model::gpu_route() const {
    static const bool host_route = getenv("P100E_FN_HOST_ROUTE") && atoi(getenv("P100E_FN_HOST_ROUTE")) != 0;
    return !host_route && (NEXP_ == 512 || NEXP_ == 256) && NEXPU_ <= 32;   // Qwen4-35B-A3B: 256 experts, top 8
}

void fn_model::route(int il, int T, std::vector<int> & ids, std::vector<float> & wts, bool queued) {
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    // queued (P100E_FN_GRAPHS): the router matvec, route_k and the two id / weight copies ran in rank 0's segment graph;
    // the CPU pool / remote expert row copies below then follow them (they only read S.cur: same bits)
    if (!queued) mv(S, S.lw[il].router, S.cur, S.router_out, T);
    if (cpu_ && (cpu_->decode_on || cpu_pf_layer(il))) cpu_stage_x(S, T);   // the FFN input rows for the CPU pool (lands with the sync below)
    if (rexp_ && rexp_->x && T <= o_.rexp_max_t && rexp_->li_of[il] >= 0)   // remote experts: the same rows for node 1
        CK(cudaMemcpyAsync(rexp_->x, S.cur, (size_t) T * E_ * 4, cudaMemcpyDeviceToHost, S.s));
    ids.assign((size_t) T * NEXPU_, -1); wts.assign((size_t) T * NEXPU_, 0.0f);
    if (gpu_route()) {   // GPU softmax + top-K; only T x K ids / weights cross PCIe
        if (!queued) {
        route_launch(T, S.router_out, S.route_ids, S.route_wts, NEXPU_, exp_scale_, S.s);
        CK(cudaMemcpyAsync(S.route_ids_pin, S.route_ids, ids.size() * 4, cudaMemcpyDeviceToHost, S.s));
        CK(cudaMemcpyAsync(S.route_wts_pin, S.route_wts, wts.size() * 4, cudaMemcpyDeviceToHost, S.s));
        }
        dpf_pred_ = dpf_k_ > 0 && T <= vr_ && il + 1 < le_ && !(cpu_ && cpu_->decode_on) && !rexp_ && !dpf_skip_[il + 1] && S.dpf_logits;
        if (dpf_pred_) {   // P100E_FN_DECODE_PREFETCH: the next layer's router on this layer's FFN input (read back with this sync)
            mv(S, S.lw[il + 1].router, S.cur, S.dpf_logits, T);
            route_launch(T, S.dpf_logits, S.dpf_ids, S.dpf_wts, dpf_k_, exp_scale_, S.s);
            CK(cudaMemcpyAsync(S.dpf_ids_pin, S.dpf_ids, (size_t) T * dpf_k_ * 4, cudaMemcpyDeviceToHost, S.s));
        }
        CK(cudaStreamSynchronize(S.s));
        memcpy(ids.data(), S.route_ids_pin, ids.size() * 4);
        memcpy(wts.data(), S.route_wts_pin, wts.size() * 4);
        return;
    }
    if (queued) throw std::runtime_error("fn_model: route: queued without the GPU route");
    std::vector<float> lg((size_t) T * NEXP_);
    CK(cudaMemcpyAsync(lg.data(), S.router_out, lg.size() * 4, cudaMemcpyDeviceToHost, S.s));
    CK(cudaStreamSynchronize(S.s));
    std::vector<float> p(NEXP_);
    std::vector<int> ord(NEXP_);
    for (int t = 0; t < T; ++t) {
        const float * l = lg.data() + (size_t) t * NEXP_;
        float mx = l[0];
        for (int e = 1; e < NEXP_; ++e) mx = std::max(mx, l[e]);
        float sum = 0.0f;
        for (int e = 0; e < NEXP_; ++e) { p[e] = expf(l[e] - mx); sum += p[e]; }
        for (int e = 0; e < NEXP_; ++e) p[e] /= sum;
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return p[x] > p[y]; });
        float ws = 0.0f;
        for (int k = 0; k < NEXPU_; ++k) { ids[(size_t) t * NEXPU_ + k] = ord[k]; ws += p[ord[k]]; }
        for (int k = 0; k < NEXPU_; ++k) {
            float w = p[ord[k]] / ws;
            if (exp_scale_ != 0.0f) w *= exp_scale_;
            wts[(size_t) t * NEXPU_ + k] = w;
        }
    }
}


// + the 3-bit Flash-Next file's expert layouts (iq2xxsr, iq2xsr, iq3xxsr, iq3sr gate / up; iq4nl down)
static bool grouped_layout(int layout) {
    return layout == fast::LAYOUT_Q4KR || layout == fast::LAYOUT_Q4R || layout == fast::LAYOUT_Q10 || layout == fast::LAYOUT_Q20 ||
           layout == fast::LAYOUT_IQ2SR || layout == fast::LAYOUT_IQ2XXSR || layout == fast::LAYOUT_IQ2XSR ||
           layout == fast::LAYOUT_IQ3XXSR || layout == fast::LAYOUT_IQ3SR || layout == fast::LAYOUT_IQ4NL ||
           layout == fast::LAYOUT_Q8R ||   // Qwen4-35B-A3B Q8_0 experts (matvec_q8r_grouped.cu)
           layout == fast::LAYOUT_Q6R2 || layout == fast::LAYOUT_Q6R3 || layout == fast::LAYOUT_Q5KR || layout == fast::LAYOUT_IQ4XS;   // Qwen4 UD-Q6_K (matvec_q6r_grouped.cu, matvec_q5kr_grouped.cu)
}
static bool grouped_nc_layout(int layout) {   // layouts whose grouped kernel takes NC = 4 columns per group
    return layout == fast::LAYOUT_Q4KR || layout == fast::LAYOUT_Q4R || layout == fast::LAYOUT_IQ2SR ||
           layout == fast::LAYOUT_IQ2XXSR || layout == fast::LAYOUT_IQ2XSR || layout == fast::LAYOUT_IQ3XXSR || layout == fast::LAYOUT_IQ3SR ||
           layout == fast::LAYOUT_Q8R || layout == fast::LAYOUT_Q6R2 || layout == fast::LAYOUT_Q6R3 || layout == fast::LAYOUT_Q5KR || layout == fast::LAYOUT_IQ4XS;
}
static void launch_grouped(int layout, const fast::mv_group * tab, int G, const fast::a16_args & a, cudaStream_t s, int nc = 1) {
    if (G <= 0) return;
    switch (layout) {
        case fast::LAYOUT_Q4KR:  fast::launch_q4kr_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q4R:   fast::launch_q4r_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ2SR: fast::launch_iq2sr_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ2XXSR: fast::launch_iq2xxsr_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ2XSR:  fast::launch_iq2xsr_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ3XXSR: fast::launch_iq3r_grouped_nc(false, tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ3SR:   fast::launch_iq3r_grouped_nc(true, tab, G, a, nc, s); break;
        case fast::LAYOUT_Q8R:     fast::launch_q8r_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q6R2:    fast::launch_q6r2_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q6R3:    fast::launch_q6r3_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ4XS:   fast::launch_iq4xs_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q5KR:    fast::launch_q5kr_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_IQ4NL:   fast::launch_iq4nl_grouped(tab, G, a, s); break;
        case fast::LAYOUT_Q10:   fast::launch_q10_grouped(tab, G, a, s); break;
        default:                 fast::launch_q20_grouped(tab, G, a, s); break;
    }
}

// Large chunks use (nearly) every expert of a layer, so routing is not needed to start the copies: the layer's whole
// host set (cold records, then hhot records) goes into arena il & 1 on the copy stream, one copy per set, while the
// previous layer computes. pf_free[k] (recorded after the compute that read arena k) gates the refill.
void fn_model::prefetch_layer(rank_state & S, int il) {
    const int k = il & 1;
    layer_w & L = S.lw[il];
    lend_reclaim(S);   // P100E_FN_LEND: lent slots leave both arenas before the first prefetch write (no-op otherwise)
    if (!S.pf[k] || L.host_bytes == 0) { S.pf_layer[k] = -1; if (cpu_) cpu_->rk[&S - rk_.data()].pf_nskip[k] = 0; return; }
    CK(cudaStreamWaitEvent(S.cs, S.pf_free[k], 0));
    if (cpu_ && !lm_ffn_active_) cpu_pf_plan(S, il);   // P100E_FN_CPU_PREFILL: the pool's experts stay out of the copy
    else if (cpu_) cpu_->rk[&S - rk_.data()].pf_nskip[k] = 0;   // P100E_FN_LM_FFN: every record goes in (no CPU share)
    const int nskip = cpu_ ? cpu_->rk[&S - rk_.data()].pf_nskip[k] : 0;
    const int64_t h2d_before = h2d_exp_;
    const bool timed = cpu_ && cpu_->pf_limit > 0 && cpu_->rk[&S - rk_.data()].pt0[k] && !cpu_->rk[&S - rk_.data()].pt_rec[k];
    if (timed) { CK(cudaEventRecord(cpu_->rk[&S - rk_.data()].pt0[k], S.cs)); cpu_->rk[&S - rk_.data()].pn_rec[k] = false; }
    if (L.adapt_q4) {
        // only the records of the experts that are not resident now, packed in expert order (runs of consecutive host
        // records in one copy); pf_idx[k] says where each one landed. adapt() leaves an armed layer's residency alone.
        std::vector<int> & idx = S.pf_idx[k];
        idx.assign(NEXP_, -1);
        const size_t st = L.hhot_gate.stride, cap = S.pf_bytes / st;
        // P100E_FN_CPU_PREFILL: the pool's experts (cpu_pf_plan) stay out of this copy too (ffn_grouped stages them)
        const std::vector<char> * sk = nskip > 0 ? &cpu_->rk[&S - rk_.data()].pf_skip[k] : nullptr;
        auto want = [&](int e) { return L.hot_map[e] < 0 && L.hhot_map(e) >= 0 && !(sk && (*sk)[e]); };
        size_t n = 0;
        for (int e = 0; e < NEXP_; ++e) if (want(e)) ++n;
        if (n > cap) {   // more promotions in flight than the spare records: let them land first (rare)
            if (adapt_lag_ > 0) promo_finalize(true);   // P100E_FN_ADAPT_LAG: all of them (n depends on the maps only)
            else { CK(cudaStreamSynchronize(S.ps)); promo_finalize(); }
            CK(cudaSetDevice(S.dev));
            n = 0;
            for (int e = 0; e < NEXP_; ++e) if (want(e)) ++n;
            if (n > cap) throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: prefetch arena too small");
        }
        int run0 = -1, runn = 0; size_t at = 0, run_at = 0;
        auto flush = [&] {
            if (runn) CK(cudaMemcpyAsync(S.pf[k] + run_at * st, L.hhot_gate.base + (size_t) run0 * st, (size_t) runn * st, cudaMemcpyHostToDevice, S.cs));
            h2d_exp_ += (int64_t) runn * (int64_t) st;
            runn = 0;
        };
        for (int e = 0; e < NEXP_; ++e) {
            const int hh = L.hhot_map(e);
            if (!want(e)) continue;
            if (!runn || hh != run0 + runn) { flush(); run0 = hh; run_at = at; }
            ++runn; idx[e] = (int) at++;
        }
        flush();
    } else if (nskip == 0) {
        if (L.cold_gate.n) CK(cudaMemcpyAsync(S.pf[k], L.cold_gate.base, (size_t) L.cold_gate.n * L.cold_gate.stride, cudaMemcpyHostToDevice, S.cs));
        if (L.hhot_gate.n) CK(cudaMemcpyAsync(S.pf[k] + L.pf_hh_off, L.hhot_gate.base, (size_t) L.hhot_gate.n * L.hhot_gate.stride, cudaMemcpyHostToDevice, S.cs));
        h2d_exp_ += (int64_t) L.cold_gate.n * L.cold_gate.stride + (int64_t) L.hhot_gate.n * L.hhot_gate.stride;
    } else {   // the records not left out, one copy per run of consecutive records (same arena offsets)
        const auto & sk = cpu_->rk[&S - rk_.data()].pf_skip[k];
        std::vector<char> out_c(L.cold_gate.n, 0), out_h(L.hhot_gate.n, 0);
        for (int e = 0; e < NEXP_; ++e) {
            if (!sk[e]) continue;
            const int hh = L.hhot_map(e), cl = L.cold_map[e];
            if (hh >= 0) out_h[hh] = 1; else if (cl >= 0) out_c[cl] = 1;
        }
        auto runs = [&](const expert_set & G, const std::vector<char> & out, char * dst) {
            for (int i = 0; i < G.n;) {
                if (out[i]) { ++i; continue; }
                int j = i; while (j < G.n && !out[j]) ++j;
                CK(cudaMemcpyAsync(dst + (size_t) i * G.stride, G.base + (size_t) i * G.stride, (size_t) (j - i) * G.stride, cudaMemcpyHostToDevice, S.cs));
                h2d_exp_ += (int64_t) (j - i) * G.stride;
                i = j;
            }
        };
        runs(L.cold_gate, out_c, S.pf[k]);
        runs(L.hhot_gate, out_h, S.pf[k] + L.pf_hh_off);
    }
    if (timed) {   // cpu_pf_plan reads it back once it has landed
        auto & q = cpu_->rk[&S - rk_.data()];
        CK(cudaEventRecord(q.pt1[k], S.cs)); q.pt_rec[k] = true; q.pt_bytes[k] = (double) (h2d_exp_ - h2d_before);
    }
    CK(cudaEventRecord(S.pf_ready[k], S.cs));
    S.pf_layer[k] = il;
}

// P100E_FN_DECODE_PREFETCH (fn_model.h): the predicted experts of layer il (rank 0's dpf_ids_pin, [T][dpf_k_], read by
// route(il - 1)) that are not resident (nor lent, P100E_FN_LEND), best rank first over the rows, copied into the own
// buffer dpf[il & 1] behind the copies of layer il - 1 on the copy stream. dpf_free[k] (recorded after the FFN that read arena k) gates the refill.
void fn_model::dpf_issue(int il, int T) {
    const int32_t * pid = rk_[0].dpf_ids_pin;
    std::vector<int> order; std::vector<char> seen(NEXP_, 0);
    for (int k = 0; k < dpf_k_; ++k)
        for (int t = 0; t < T; ++t) { const int e = pid[(size_t) t * dpf_k_ + k]; if (e >= 0 && e < NEXP_ && !seen[e]) { seen[e] = 1; order.push_back(e); } }
    for (auto & S : rk_) {
        const int k = il & 1;
        if (!S.dpf[k] || S.pf_layer[k] == il) continue;   // no buffer, or a prompt prefetch already holds this layer
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        size_t off = 0;
        bool waited = false;
        int n = 0;
        for (int e : order) {
            if (dpf_max_ > 0 && n >= dpf_max_) break;   // a verify batch: the best few of every row, not all T x K
            if (L.hot_map[e] >= 0 || lend_ptr(S, il, e)) continue;   // resident, or in a lent slot (P100E_FN_LEND): no copy
            const int hh = L.hhot_map(e), cl = L.cold_map[e];
            if (hh < 0 && cl < 0) continue;   // another rank's expert
            const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
            const size_t need = G.stride;
            if (off + need > S.dpf_cap) break;
            if (!waited) { CK(cudaStreamWaitEvent(S.cs, S.dpf_free[k], 0)); waited = true; }
            CK(cudaMemcpyAsync(S.dpf[k] + off, G.base + (size_t) (hh >= 0 ? hh : cl) * G.stride, need, cudaMemcpyHostToDevice, S.cs));
            S.dpf_at[e] = S.dpf[k] + off;
            off += al256(need); ++n;
            h2d_exp_ += (int64_t) need; dpf_bytes_ += (int64_t) need; ++dpf_n_;
        }
        if (waited) { CK(cudaEventRecord(S.dpf_ready[k], S.cs)); S.dpf_layer = il; }
    }
}

// Any T: this rank's (expert, token) pairs as grouped launches. The routed rows are gathered once in expert order and
// a16-quantized once (the bytes matvec would make); experts are processed in batches: a batch is the run of experts
// whose host-staged weights fit one half of the staging arena (resident experts take no arena). Per batch and weight
// layout: ONE grouped launch per projection (gate | up on the gathered rows, silu, a16 of the batch's rows, down), i.e.
// a few launches per batch instead of 7 per expert. The copies of batch i+1 (copy stream) overlap the compute of batch i
// (two arena halves, st_free / st_ready events). Finally out[t] = sum over the token's rows in ascending expert id
// (combine_rows_k): a fixed order per token, so the sum is the same bits whatever the chunking (T-invariant).
bool fn_model::ffn_grouped(rank_state & S, int il, const float * cur, float * out, int T, const std::map<int, std::vector<std::pair<int, float>>> & by_e,
                           const std::vector<char> * cpu_e, int * nr, const std::vector<char> * cpu2, int * nr2) {
    layer_w & L = S.lw[il];
    auto ok = [&](const expert_set & g, const expert_set & u, const expert_set & d) {
        return g.n == 0 || (grouped_layout(g.layout) && g.layout == u.layout && grouped_layout(d.layout));
    };
    if (!ok(L.hot_gate, L.hot_up, L.hot_down) || !ok(L.hhot_gate, L.hhot_up, L.hhot_down) || !ok(L.cold_gate, L.cold_up, L.cold_down)) return false;
    // rows in expert order; rowof[t][k] = the k-th row of token t (k runs in expert order)
    // lp: the expert's lent record (P100E_FN_LEND), nullptr = none; src / own: the layer record (rank) whose host copy
    // runs (P100E_FN_MISS_BALANCE: another rank's for a moved expert, else this rank's); nc: in the no-copy batch
    // (P100E_FN_SPLIT_LAUNCH)
    struct ex { int e, hl, hh, cl, r0, n; const char * lp; layer_w * src; int own; bool nc; };
    const int rr = (int) (&S - rk_.data());
    std::vector<ex> xs;
    std::vector<int> cnt(T, 0);
    for (int i = 0; i < T * NEXPU_; ++i) S.rowof_pin[i] = -1;
    if (c0_layer_) { S.c0_e.assign((size_t) T * NEXPU_, -1); S.c0_nr = 0; }
    S.st_n = S.st_rows = S.st_res = 0;
    // expert e on this rank: its maps (hl / hh / cl) and record owner, false = not computed here. A moved expert
    // (P100E_FN_MISS_BALANCE, mb_plan) runs on its target rank from its owner's host record, never on the owner
    const bool mb = mb_il_ == il;
    auto here = [&](int e, int & hl, int & hh, int & cl, layer_w *& src, int & own) {
        src = &L; own = rr;
        if (mb && mb_to_[e] >= 0) {
            if (mb_to_[e] != rr) { hl = hh = cl = -1; return false; }
            own = mb_from_[e]; src = &rk_[own].lw[il];
            hl = -1; hh = src->hhot_map(e); cl = src->cold_map[e];
            return true;
        }
        hl = L.hot_map[e]; hh = L.hhot_map(e); cl = L.cold_map[e];
        return hl >= 0 || hh >= 0 || cl >= 0;
    };
    auto mine = [&](int e) { int a, b, c, o; layer_w * s; return here(e, a, b, c, s, o); };
    // CPU experts (cpu_e): their rows come after every GPU row, so the GPU batches below see rows 0..NRg-1 only
    auto on_cpu = [&](int e) { return cpu_e && (*cpu_e)[e]; };
    auto on_cpu2 = [&](int e) { return cpu2 && (*cpu2)[e]; };
    int NRg = 0;
    if (cpu_e) for (auto & [e, lst] : by_e) if (on_cpu(e) || on_cpu2(e)) continue; else if (mine(e)) NRg += (int) lst.size();
    int NR = 0, NRc = NRg, NRd = NRg;
    if (cpu2) for (auto & [e, lst] : by_e) if (on_cpu(e) && mine(e)) NRd += (int) lst.size();
    // P100E_FN_SPLIT_LAUNCH (decode / verify, layer not prefetched): the GPU rows of the resident and lent experts come
    // first (pass 0), then the rest (pass 1). rowof keeps k in expert order (kk), so the combine sums in the same order.
    const int stab_rows = o_.n_seq > 1 ? MC_ROWS_MAX : VERIFY_ROWS_MAX;
    const bool split = lpol().split && dec(T) && T <= stab_rows && S.pf_layer[il & 1] != il && S.stab;
    std::vector<int> kk;
    kk.reserve((size_t) T * NEXPU_);
    for (auto & [e, lst] : by_e) {
        if (!mine(e)) continue;
        for (auto & tw : lst) kk.push_back(cnt[tw.first]++);
    }
    for (int pass = 0; pass < (split ? 2 : 1); ++pass) {
        size_t ki = 0;
        for (auto & [e, lst] : by_e) {
            int hl, hh, cl, own; layer_w * src;
            if (!here(e, hl, hh, cl, src, own)) continue;   // another rank's expert
            const bool gpu = !on_cpu(e) && !on_cpu2(e);
            const char * lp = hl < 0 && own == rr && gpu ? lend_ptr(S, il, e) : nullptr;
            const bool nc = split && gpu && (hl >= 0 || lp);
            size_t j = ki;
            ki += lst.size();
            if (split && (pass == 0) != nc) continue;
            if (hl < 0 && hh < 0 && cl >= 0 && !(rexp_ && rexp_->layer_on && on_cpu(e))) cold_rows_ += (int64_t) lst.size();   // a 2-bit copy computes (here or in the CPU pool)
            int & R0 = on_cpu2(e) ? NRd : on_cpu(e) ? NRc : NR;
            xs.push_back({e, hl, hh, cl, R0, (int) lst.size(), lp, src, own, nc});
            for (auto & [t, w] : lst) {
                S.hidx_pin[R0] = t; S.hw_pin[R0] = w;
                const int k = kk[j++];
                if (c0_layer_) S.c0_e[t * NEXPU_ + k] = e;
                S.rowof_pin[t * NEXPU_ + k] = R0; ++R0;
            }
        }
    }
    if (cpu_e) { nr[0] = NRg; nr[1] = NRc; NR = cpu2 ? NRd : NRc; if (nr2) *nr2 = NR; }
    if (c0_layer_) S.c0_nr = NR;
    for (const ex & x : xs) { S.st_rows += x.n; if (x.hl >= 0) S.st_res += x.n; }
    if (NR == 0) return true;   // out is already zero
    for (const ex & x : xs) if (x.src->adaptive) { x.src->cnt[x.e] += (float) x.n; x.src->rows += x.n; if (x.hl >= 0) x.src->hits += x.n; }   // (the owner's counts)
    if (lend_ && (dec(T) || lpol().pcount)) {   // decode / verify rows only (the forwards lending serves); P100E_FN_LEND_PCOUNT: prompt rows count too
        auto & q = lend_->r[(size_t) rr];
        if (dec(T)) for (const ex & x : xs) if (x.hl < 0 && !on_cpu(x.e) && !on_cpu2(x.e)) { q.rows_miss += x.n; if (x.lp) q.rows_lent += x.n; }
        for (const ex & x : xs) {   // non-adaptive layers; a moved expert counts for its owner (lending picks from own experts)
            auto & qo = lend_->r[(size_t) x.own];
            if (il < (int) qo.cnt.size() && !qo.cnt[il].empty()) qo.cnt[il][x.e] += (float) x.n;
        }
    }
    if (o_.verbose) {   // host-expert reuse statistics: distinct host experts touched per layer vs fetches
        auto & st = S.stage_stats[il];
        for (const ex & x : xs) if (x.hl < 0 && !on_cpu(x.e) && !on_cpu2(x.e) && !x.lp) { st.fetches += 1; st.seen.insert(x.e); }
    }
    CK(cudaMemcpyAsync(S.gidx, S.hidx_pin, (size_t) NR * 4, cudaMemcpyHostToDevice, S.s));
    CK(cudaMemcpyAsync(S.gw, S.hw_pin, (size_t) NR * 4, cudaMemcpyHostToDevice, S.s));
    CK(cudaMemcpyAsync(S.rowof, S.rowof_pin, (size_t) T * NEXPU_ * 4, cudaMemcpyHostToDevice, S.s));
    if (cpu_e) {
        xs.erase(std::remove_if(xs.begin(), xs.end(), [&](const ex & x) { return on_cpu(x.e) || on_cpu2(x.e); }), xs.end());
        if (NRg == 0) return true;   // every row of this rank is on the CPU: the caller combines
    }
    const int NRG = cpu_e ? NRg : NR;   // rows the GPU computes
    fnk::gather_rows_k<<<dim3(nb256(E_), NRG), 256, 0, S.s>>>(cur, S.gidx, S.gath, E_);
    fast::matvec_quantize(S.gath, E_, NRG, S.qa, S.s);
    const int ng = E_ / 32, ngd = FFE_ / 32;
    const size_t arena = S.qstage_bytes / 2, TABCAP = (size_t) o_.max_t * NEXPU_ * 3;
    auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    // groups by width: g[w] / u[w] / d[w] = groups of w consecutive columns of one expert (w = 1: singles)
    struct ltab { std::vector<fast::mv_group> g[9], u[9]; int rb = 0; };
    struct dtab { std::vector<fast::mv_group> d[9]; int rb = 0; };
    // P100E_FN_GROUP_REM=1: an expert's rows left after its full groups (n mod 4) run as one group
    // of 3 or 2 columns instead of single columns (every forward: prompt, decode, verify). Same bits: a column's sums do
    // not depend on the group width (tests/fast_moe_gemv_test.cu). P100 microbench per column, G = 10: q4_k gate/up
    // single 2.43 us, NC 2 1.57, NC 3 1.36; q4_0 single 4.05 / 2.54 (gate|up / down), NC 2 2.58 / 1.68, NC 3 2.17 / 1.31.
    static const bool grem = getenv("P100E_FN_GROUP_REM") && atoi(getenv("P100E_FN_GROUP_REM")) != 0;
    // P100E_FN_PROMPT_NC: columns per group in prompt forwards (T > verify rows): 4 (default), 6 or 8;
    // a comma list cycles per layer-major prompt (one load A/Bs several widths). q4r only: P100 microbench (G = 10,
    // 2560 x 640 gate/up, 640 x 2560 down) q4r NC 8 0.90 / 0.89 us per column vs NC 4 1.96 / 1.14; q4kr NC 6 / 8 spill
    // (7.2 / 25 us per column vs 1.31), so q4kr and iq2sr keep 4.
    // P100E_FN_PROMPT_NC_KR=N: the same for q4kr (the Flash-Next file's gate / up), with the wide-group launch bound
    // (P100E_MV_Q4KR_WIDE_MINB, matvec_q4kr.cu); default 4
    const int pnc = !dec(T) ? prompt_nc(false) : 4, pnc_kr = !dec(T) ? prompt_nc(true) : 4;
    auto lay_nc = [&](int lay) { return lay == fast::LAYOUT_Q4R ? pnc : lay == fast::LAYOUT_Q4KR ? pnc_kr : 4; };
    static const int fold_min0 = getenv("P100E_FN_FOLD_MIN") ? atoi(getenv("P100E_FN_FOLD_MIN")) : 16;   // rows from which an expert uses the fold GEMM (0 = never)
    static const int fold_max0 = getenv("P100E_FN_FOLD_MAX") ? atoi(getenv("P100E_FN_FOLD_MAX")) : 48;   // ... and up to which (P100, 2048-row chunks: the grouped quads won above ~48 rows)
    // P100E_FN_FOLD_LIST="min:max,min:max,.." (test): prompt forwards cycle these ranges, one per
    // layer-major prompt (with the P100E_FN_PROMPT_NC lists), so one load compares them
    static const std::vector<std::pair<int, int>> fold_list = [] {
        std::vector<std::pair<int, int>> v;
        if (const char * e = getenv("P100E_FN_FOLD_LIST"))
            for (const char * p = e; *p;) {
                const int a = atoi(p); int b = a;
                while (*p && *p != ':' && *p != ',') ++p;
                if (*p == ':') { ++p; b = atoi(p); while (*p && *p != ',') ++p; }
                if (*p == ',') ++p;
                v.push_back({a, b});
            }
        return v;
    }();
    const bool fl = !dec(T) && !fold_list.empty();
    const int fold_min = fl ? fold_list[(size_t) pnc_i_ % fold_list.size()].first : fold_min0;
    const int fold_max = fl ? fold_list[(size_t) pnc_i_ % fold_list.size()].second : fold_max0;
    int set = 0;
    bool first = true;   // the layer's first batch holds few staged experts: its copies land fast and the GPU starts early
    constexpr int FIRST_BATCH = 12;
    // prefetched layer: every host expert already sits in arena il & 1 (no copies, one batch)
    const bool pf = S.pf_layer[il & 1] == il;
    const char * pfa = pf ? S.pf[il & 1] : nullptr;
    // P100E_FN_CPU_PREFILL: experts left out of the arena; those the pool does not take are staged like a non-prefetched layer's
    const std::vector<char> * pskip = pf && cpu_ && cpu_->rk[&S - rk_.data()].pf_nskip[il & 1] > 0 ? &cpu_->rk[&S - rk_.data()].pf_skip[il & 1] : nullptr;
    if (pf && cpu_ && cpu_->pf_limit > 0) {   // P100E_FN_CPU_PREFILL feedback: when the compute first needs a timed arena
        auto & q = cpu_->rk[&S - rk_.data()];
        if (q.pt_rec[il & 1] && !q.pn_rec[il & 1]) { CK(cudaEventRecord(q.pn[il & 1], S.s)); q.pn_rec[il & 1] = true; }
    }
    if (pf) { CK(cudaStreamWaitEvent(S.s, S.pf_ready[il & 1], 0)); first = false; }
    // P100E_FN_DECODE_PREFETCH: records copied ahead for this layer (dpf_issue); the compute waits for them before the
    // first batch that reads one
    const bool dp = !pf && S.dpf_layer == il;
    bool dp_waited = false;
    // P100E_FN_LEND_MISS: this forward's misses go into lent slots (lend_take); ev_m = S.s before this layer's batches
    const bool mc = lend_ && lpol().miss && dec(T) && !pf;
    bool mc_waited = false;
    if (mc) {
        bool any_miss = false;
        for (const ex & x : xs) any_miss = any_miss || (x.hl < 0 && !x.lp && x.own == rr);
        if (any_miss) CK(cudaEventRecord(lend_->r[(size_t) (&S - rk_.data())].ev_m, S.s));
        else mc_waited = true;   // nothing to cache
    }
    struct fold_job { ex x; fast::packed_weight pg, pu; const void * wd; int ld, rbd; };
    struct batch { std::map<int, ltab> gu; std::map<int, dtab> dn; std::vector<fold_job> fold_jobs; int rb0 = 0, nb = 0; };
    // a batch's tables -> pinned hp -> device dpt (one copy), then its launches on S.s
    auto launch = [&](const batch & b, fast::mv_group * hp, fast::mv_group * dpt, size_t cap) {
        const int rb0 = b.rb0, nb = b.nb;
        size_t pos = 0;
        auto up = [&](const std::vector<fast::mv_group> & v) { memcpy(hp + pos, v.data(), v.size() * sizeof(fast::mv_group)); const fast::mv_group * d = dpt + pos; pos += v.size(); return d; };
        struct dptr { const fast::mv_group *g[9] = {}, *u[9] = {}, *d[9] = {}; };
        std::map<int, dptr> dgu, ddn;
        size_t need = 0;
        for (auto & [lay, t] : b.gu) for (int w = 1; w <= 8; ++w) need += t.g[w].size() + t.u[w].size();
        for (auto & [lay, t] : b.dn) for (int w = 1; w <= 8; ++w) need += t.d[w].size();
        if (need > cap) throw std::runtime_error("fn_model: grouped table overflow");
        for (auto & [lay, t] : b.gu) { dptr & p = dgu[lay]; for (int w = 1; w <= 8; ++w) { p.g[w] = up(t.g[w]); p.u[w] = up(t.u[w]); } }
        for (auto & [lay, t] : b.dn) { dptr & p = ddn[lay]; for (int w = 1; w <= 8; ++w) p.d[w] = up(t.d[w]); }
        CK(cudaMemcpyAsync(dpt, hp, pos * sizeof(fast::mv_group), cudaMemcpyHostToDevice, S.s));
        // gate | up: columns = gathered rows (absolute), outputs = rows of S.a / S.b [NR][FFE]
        fast::a16_args a;
        a.aq = (const half2 *) S.qa; a.ads = (const half2 *) S.qa + (size_t) NRG * ng * 16;
        a.ngroups = ng; a.nrows = (int) FFE_;
        for (auto & [lay, t] : b.gu) {
            a.row_bytes = t.rb;
            const dptr & p = dgu[lay];
            a.dst = S.a; for (int w = 8; w >= 1; --w) launch_grouped(lay, p.g[w], (int) t.g[w].size(), a, S.s, w);
            a.dst = S.b; for (int w = 8; w >= 1; --w) launch_grouped(lay, p.u[w], (int) t.u[w].size(), a, S.s, w);
        }
        static const int moe_cb_env = getenv("P100E_FN_GEMM_T") ? atoi(getenv("P100E_FN_GEMM_T")) : -1;
        const int moe_cb_min = moe_cb_env >= 0 ? moe_cb_env : (S.has_tc ? 16 : 0);
        for (const fold_job & fj : b.fold_jobs) {   // gate | up through the fold GEMM (or cuBLAS Tensor Core on cc >= 7.0)
            const float * xr = S.gath + (size_t) fj.x.r0 * E_;
            if (moe_cb_min > 0 && fj.x.n >= moe_cb_min) {
                fast::gemm_packed_cublas32(fj.pg, xr, S.a + (size_t) fj.x.r0 * FFE_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
                fast::gemm_packed_cublas32(fj.pu, xr, S.b + (size_t) fj.x.r0 * FFE_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
            } else {
                fast::gemm_packed(fj.pg, xr, S.a + (size_t) fj.x.r0 * FFE_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
                fast::gemm_packed(fj.pu, xr, S.b + (size_t) fj.x.r0 * FFE_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
            }
        }
        k::silu_mul(S.a + (size_t) rb0 * FFE_, S.b + (size_t) rb0 * FFE_, (int64_t) nb * FFE_, S.s);
        // down: the batch's nb silu rows as a16 columns (col = r - rb0), outputs = rows of S.gout [NR][E]
        fast::matvec_quantize(S.a + (size_t) rb0 * FFE_, FFE_, nb, S.q2, S.s);
        fast::a16_args d;
        d.aq = (const half2 *) S.q2; d.ads = (const half2 *) S.q2 + (size_t) nb * ngd * 16;
        d.ngroups = ngd; d.nrows = (int) E_; d.dst = S.gout;
        for (auto & [lay, t] : b.dn) {
            d.row_bytes = t.rb;
            const dptr & p = ddn[lay];
            for (int w = 8; w >= 1; --w) launch_grouped(lay, p.d[w], (int) t.d[w].size(), d, S.s, w);
        }
        for (const fold_job & fj : b.fold_jobs) {   // down through the fold GEMM (or cuBLAS Tensor Core on cc >= 7.0)
            fast::packed_weight pd;
            pd.type = fj.x.hl >= 0 ? L.hot_down.type : (fj.x.hh >= 0 ? fj.x.src->hhot_down.type : fj.x.src->cold_down.type);
            pd.n_in = FFE_; pd.n_out = E_; pd.data = (void *) fj.wd; pd.bytes = (size_t) fj.rbd * E_; pd.layout = fj.ld;
            if (moe_cb_min > 0 && fj.x.n >= moe_cb_min)
                fast::gemm_packed_cublas32(pd, S.a + (size_t) fj.x.r0 * FFE_, S.gout + (size_t) fj.x.r0 * E_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
            else
                fast::gemm_packed(pd, S.a + (size_t) fj.x.r0 * FFE_, S.gout + (size_t) fj.x.r0 * E_, fj.x.n, S.gemm_scratch, S.gemm_bytes, S.s, S.cb);
        }
    };
    // P100E_FN_SPLIT_LAUNCH: the no-copy batch, launched (own tables) right after the first staged batch's copies are queued
    batch side;
    bool side_on = false;
    auto launch_side = [&] {
        CK(cudaEventSynchronize(S.stab_free));   // the previous layer's upload of stab_pin is done
        launch(side, (fast::mv_group *) S.stab_pin, (fast::mv_group *) S.stab, (size_t) 3 * stab_rows * NEXPU_);
        CK(cudaEventRecord(S.stab_free, S.s));
        side_on = false;
    };
    for (size_t i = 0; i < xs.size();) {
        const bool ncb = split && xs[i].nc;   // the no-copy batch: no arena, no copies
        // the host may refill set's pinned tables / arena once the compute that used it is done
        if (!ncb) {
            CK(cudaEventSynchronize(S.st_free[set]));
            CK(cudaStreamWaitEvent(S.cs, S.st_free[set], 0));
        }
        char * ar = (char *) S.qstage + (size_t) set * arena;
        size_t ap = 0;
        int nstaged = 0;
        bool any_copy = false, any_dp = false;
        batch bt;
        std::map<int, ltab> & gu = bt.gu; std::map<int, dtab> & dn = bt.dn;
        std::vector<fold_job> & fold_jobs = bt.fold_jobs;
        const int rb0 = bt.rb0 = xs[i].r0;
        size_t j = i;
        for (; j < xs.size(); ++j) {
            const ex & x = xs[j];
            if (split && x.nc != ncb) break;   // the no-copy batch ends at the first expert that needs bytes
            const void * wg; const void * wu; const void * wd;
            int lg, ld, rbg, rbd;
            if (x.hl >= 0) {
                wg = L.hot_gate.pk[x.hl].data; wu = L.hot_up.pk[x.hl].data; wd = L.hot_down.pk[x.hl].data;
                lg = L.hot_gate.layout; ld = L.hot_down.layout;
                rbg = (int) (L.hot_gate.bytes / (size_t) L.hot_gate.n_out); rbd = (int) (L.hot_down.bytes / (size_t) L.hot_down.n_out);
            } else {
                layer_w & XL = *x.src;   // the owner's host record (P100E_FN_MISS_BALANCE: maybe another rank's)
                expert_set & G = x.hh >= 0 ? XL.hhot_gate : XL.cold_gate;
                expert_set & U = x.hh >= 0 ? XL.hhot_up : XL.cold_up;
                expert_set & D = x.hh >= 0 ? XL.hhot_down : XL.cold_down;
                const int idx = x.hh >= 0 ? x.hh : x.cl;
                const size_t need = G.stride;   // the expert's gate | up | down record
                char * dst;
                auto dpi = dp ? S.dpf_at.find(x.e) : S.dpf_at.end();
                const bool in_pf = pf && !(pskip && (*pskip)[x.e]);   // P100E_FN_CPU_PREFILL: records left out are staged
                if (in_pf && L.adapt_q4) {   // only the non-resident records, at pf_idx (prefetch_layer)
                    const int pi = S.pf_idx[il & 1].empty() ? -1 : S.pf_idx[il & 1][x.e];
                    if (pi < 0) throw std::runtime_error("fn_model: P100E_FN_ADAPT_Q4: expert missing from the prefetch arena");
                    dst = (char *) pfa + (size_t) pi * G.stride;
                } else if (in_pf) {
                    dst = (char *) pfa + (x.hh >= 0 ? L.pf_hh_off : 0) + (size_t) idx * G.stride;
                } else if (x.lp) {
                    dst = (char *) x.lp;   // lent slot: the same record bytes, already in VRAM (no copy, no arena space)
                } else if (dpi != S.dpf_at.end()) {
                    dst = (char *) dpi->second; any_dp = true;
                    dpf_used_ += (int64_t) need; ++dpf_hit_;
                } else {
                    if (first && nstaged >= FIRST_BATCH) break;   // next batch
                    char * ls = mc && x.own == rr ? lend_take(S, il, x.e, need, by_e) : nullptr;   // P100E_FN_LEND_MISS (own experts only)
                    if (ls) {
                        if (!mc_waited) { CK(cudaStreamWaitEvent(S.cs, lend_->r[(size_t) (&S - rk_.data())].ev_m, 0)); mc_waited = true; }
                        dst = ls;
                    } else {
                        if (ap + need > arena) {
                            if (ap == 0) throw std::runtime_error("fn_model: staging arena smaller than one expert (P100E_FN_STAGE_MB)");
                            break;   // next batch
                        }
                        dst = ar + ap; ap += need;
                    }
                    ++nstaged; ++S.st_n;
                    if (pskip) ++cpu_->pf_staged;
                    CK(cudaMemcpyAsync(dst, G.base + (size_t) idx * G.stride, need, cudaMemcpyHostToDevice, S.cs));
                    h2d_exp_ += (int64_t) need;
                    any_copy = true;
                }
                wg = dst; wu = dst + (U.base - G.base); wd = dst + (D.base - G.base);
                lg = G.layout; ld = D.layout;
                rbg = (int) (G.bytes / (size_t) G.n_out); rbd = (int) (D.bytes / (size_t) D.n_out);
            }
            if (fold_min > 0 && !bat_ && x.n >= fold_min && x.n <= fold_max) {   // (never in a batched forward: GEMV bits per row)
                // many rows: fold GEMM per projection on the expert's contiguous rows (x = gathered rows, y = S.a / S.b rows);
                // its down projection reads the f32 silu rows of S.a (after the batch's silu_mul), so it is deferred
                fast::packed_weight pg, pu;
                pg.type = x.hl >= 0 ? L.hot_gate.type : (x.hh >= 0 ? x.src->hhot_gate.type : x.src->cold_gate.type);
                pg.n_in = E_; pg.n_out = FFE_; pg.data = (void *) wg; pg.bytes = (size_t) rbg * FFE_; pg.layout = lg;
                pu = pg; pu.data = (void *) wu;
                fold_jobs.push_back({x, pg, pu, wd, ld, rbd});
                continue;
            }
            ltab & tg = gu[lg]; dtab & tdn = dn[ld];
            tg.rb = rbg; tdn.rb = rbd;
            // the expert's rows are contiguous (r0 .. r0+n-1): quads where the layout's kernel takes 4 columns, then singles
            // (P100E_FN_PROMPT_NC: prompt forwards group pnc columns per weight pass, q4r / q4kr; a column's bits do not
            // depend on the group width, tests/fast_moe_gemv_test.cu)
            // rows -> groups: full groups of the layout's width (lay_nc), quads after wider groups, then (P100E_FN_GROUP_REM)
            // one group of 3 or 2, then singles; emit(r, w) gets each group's first row and width
            auto split = [&](int lay, auto && emit) {
                int r = x.r0;
                const int r1 = x.r0 + x.n;
                if (grouped_nc_layout(lay)) {
                    const int wmax = lay_nc(lay);
                    for (; r + wmax <= r1; r += wmax) emit(r, wmax);
                    if (wmax > 4) for (; r + 4 <= r1; r += 4) emit(r, 4);
                    if (grem && r + 3 <= r1) { emit(r, 3); r += 3; }
                    if (grem && r + 2 <= r1) { emit(r, 2); r += 2; }
                }
                for (; r < r1; ++r) emit(r, 1);
            };
            split(lg, [&](int r, int w) { tg.g[w].push_back({wg, r, r}); tg.u[w].push_back({wu, r, r}); });
            split(ld, [&](int r, int w) { tdn.d[w].push_back({wd, r - rb0, r}); });
        }
        bt.nb = xs[j - 1].r0 + xs[j - 1].n - rb0;
        if (ncb) { side = std::move(bt); side_on = true; i = j; continue; }   // launched below, before the staged batch's wait
        if (side_on) launch_side();   // P100E_FN_SPLIT_LAUNCH: resident / lent experts compute while this batch's copies land
        if (any_copy) { CK(cudaEventRecord(S.st_ready[set], S.cs)); CK(cudaStreamWaitEvent(S.s, S.st_ready[set], 0)); }
        if (any_dp && !dp_waited) { CK(cudaStreamWaitEvent(S.s, S.dpf_ready[il & 1], 0)); dp_waited = true; }
        launch(bt, (fast::mv_group *) S.tab_pin[set], (fast::mv_group *) S.gtab + set * TABCAP, TABCAP);
        CK(cudaEventRecord(S.st_free[set], S.s));
        set ^= 1;
        first = false;
        i = j;
    }
    if (side_on) launch_side();   // every expert of the layer needed no copy
    if (pf) { CK(cudaEventRecord(S.pf_free[il & 1], S.s)); S.pf_layer[il & 1] = -1; }
    if (cpu_e || c0_layer_) return true;   // the caller adds the CPU rows, then combines (P100E_FN_COMBINE0: on rank 0)
    fnk::combine_rows_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(out, S.gout, S.rowof, S.gw, E_, NEXPU_);
    return true;
}

// this rank's share of the MoE FFN of T rows: out[T][E] = sum over its selected experts (+ the shared expert on rank 0).
// Prefill-friendly: the rows routed to one expert are gathered once and run through its three weights as one T_e-row call.
void fn_model::dispatch_ffn(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts) {
    const int R = (int) rk_.size();
    std::vector<expert_groups> groups;
    if (cpu_) {
        groups.resize(R);
        for (int r = 0; r < R; ++r) ffn_by_e(rk_[r], il, T, ids, wts, groups[r]);
    }
    for (int r = 0; r < R; ++r) {
        auto & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_ffn(S, r, il, S.cur, S.part, T, ids, wts, groups);
    }
}

void fn_model::layer_ffn(rank_state & S, int r, int il, const float * cur, float * out, int T, const std::vector<int> & ids, const std::vector<float> & wts, const std::vector<expert_groups> & groups) {
    layer_w & L = S.lw[il];
    CK(cudaMemsetAsync(out, 0, (size_t) T * E_ * 4, S.s));
    static const bool grouped_on = !getenv("P100E_FN_GROUPED") || atoi(getenv("P100E_FN_GROUPED")) != 0;
    expert_groups local;
    if (groups.empty()) ffn_by_e(S, il, T, ids, wts, local);
    const auto & by_e = groups.empty() ? local : groups[r];
    if (rexp_) {   // remote experts: rank 0 picks and sends every rank's node-1 experts, the last rank combines
        if (r == 0) rexp_begin(il, T, ids, wts);
        if (rexp_->layer_on) {
            auto & q = rexp_->rk[r];
            int nr[2] = {0, 0};
            if (r == 0 && cpu_) cpu_begin(il, T, ids, wts, groups);   // P100E_FN_CPU beside the tier: the misses node 1 does not hold
            const bool cpu_too = cpu_ && cpu_->layer_on;
            ffn_grouped(S, il, cur, out, T, by_e, &q.is_rem, nr, cpu_too ? &cpu_->rk[r].is_cpu : nullptr, &q.nr2);   // rexp_begin checked the layouts: returns true
            q.cur = cur; q.out = out; q.nrg = nr[0]; q.nr = nr[1];
            if (!cpu_too) q.nr2 = q.nr;
            // the shared expert's matvecs run on the GPU while the host waits for node 1 (into S.c / S.d, which the
            // remote rows' upload and the combine do not touch); only its add waits for the combine (same bits)
            if (r == 0 && rexp_->early_shared) ffn_shared_pre(S, il, cur, T);
            if (r == (int) rk_.size() - 1) rexp_finish(il, T);
            return;
        }
    }
    if (r == 0) {   // this layer's rank-0 combine (P100E_FN_COMBINE0)
        const int R = (int) rk_.size();
        c0_layer_ = combine0_ > 0 && R == 2 && grouped_on && (combine0_ == 2 || dec(T)) && grouped_layer_ok(il);
    }
    S.c0_cur = cur; S.c0_out = out;
    if (cpu_) {   // P100E_FN_CPU: rank 0 picks and submits the CPU experts of every rank, the last rank combines
        if (r == 0) cpu_begin(il, T, ids, wts, groups);
        if (r == 0) mb_plan(il, T, ids, wts);   // P100E_FN_MISS_BALANCE: the GPU misses left after the CPU's pick
        if (cpu_->layer_on) {
            auto & cr = cpu_->rk[r];
            int nr[2] = {0, 0};
            if (time_on_ && ptime_) pt_ffn_mark(r, 0);
            ffn_grouped(S, il, cur, out, T, by_e, &cr.is_cpu, nr);   // cpu_begin checked the layouts: returns true
            if (time_on_ && ptime_) pt_ffn_mark(r, 1);
            if (cpu_->pf_job && cr.fe) CK(cudaEventRecord(cr.fe, S.s));   // prompt share: the GPU's part of this FFN is queued
            cr.cur = cur; cr.out = out; cr.nrg = nr[0]; cr.nr = nr[1];
            if (r == (int) rk_.size() - 1) {
                if (time_on_ && ptime_) { tm_mark("ffn_gpu"); CK(cudaSetDevice(S.dev)); }   // the rest of 'ffn': pool tail + shared expert
                cpu_finish(il, T);
            }
            return;
        }
    } else if (r == 0) mb_plan(il, T, ids, wts);
    if (time_on_ && ptime_) pt_ffn_mark(r, 0);
    const bool grouped = grouped_on && ffn_grouped(S, il, cur, out, T, by_e);
    if (time_on_ && ptime_) pt_ffn_mark(r, 1);
    if (c0_layer_) {   // grouped_layer_ok: ffn_grouped ran; rank 0 combines every rank's rows after the last rank queued
        if (r == (int) rk_.size() - 1) c0_finish(il, T);
        return;
    }
    if (grouped) { ffn_shared(S, r, il, cur, out, T); return; }   // the per-expert path below runs only for layouts without grouped kernels
    // Host-staged experts: two staging sets (3 slots each) so the PCIe copy of the next host expert (copy stream S.cs)
    // overlaps this one's compute on S.s; st_free[k] (recorded after the compute that used set k) gates the refill of set
    // k, st_ready[k] (recorded after its three copies) gates the compute. Gather rows / weights go through pinned
    // per-layer arrays (a pageable cudaMemcpyAsync would stall the host until the stream drained). The previous layer's
    // copies are long done: route() synchronized the stream to read the router output.
    const size_t stride = (S.qstage_bytes / 6) & ~(size_t) 255;   // 256-byte aligned staging slots
    int nst = 0, off = 0;   // host-staged experts so far (set = nst & 1), rows used in hidx_pin / gidx
    for (auto & [e, lst] : by_e) {
        // the expert's weights: resident hot, host hot leftover, or host cold (this rank only)
        fast::packed_weight g, u, d;
        bool rg = false, rd = false;
        const int hl = L.hot_map[e], hh = L.hhot_map(e), cl = L.cold_map[e];
        const int set = nst & 1;
        auto stage = [&](expert_set & es, int j, int slot) -> fast::packed_weight {
            char * dst = (char *) S.qstage + (size_t) (set * 3 + slot) * stride;
            if (es.bytes > stride) throw std::runtime_error("fn_model: expert slice larger than a staging slot");
            if (slot == 0) CK(cudaStreamWaitEvent(S.cs, S.st_free[set], 0));
            CK(cudaMemcpyAsync(dst, es.base + (size_t) j * es.stride, es.bytes, cudaMemcpyHostToDevice, S.cs));
            if (slot == 2) { CK(cudaEventRecord(S.st_ready[set], S.cs)); CK(cudaStreamWaitEvent(S.s, S.st_ready[set], 0)); }
            fast::packed_weight pk; pk.type = es.type; pk.n_in = es.n_in; pk.n_out = es.n_out; pk.data = dst; pk.bytes = es.bytes; pk.layout = es.layout;
            return pk;
        };
        if (hl >= 0) { g = L.hot_gate.pk[hl]; u = L.hot_up.pk[hl]; d = L.hot_down.pk[hl]; rg = L.hot_gate.raw; rd = L.hot_down.raw; }
        else if (hh >= 0) { g = stage(L.hhot_gate, hh, 0); u = stage(L.hhot_up, hh, 1); d = stage(L.hhot_down, hh, 2); rg = L.hhot_gate.raw; rd = L.hhot_down.raw; }
        else if (cl >= 0) { g = stage(L.cold_gate, cl, 0); u = stage(L.cold_up, cl, 1); d = stage(L.cold_down, cl, 2); rg = L.cold_gate.raw; rd = L.cold_down.raw; cold_rows_ += (int64_t) lst.size(); }
        else continue;   // another rank's expert
        const bool staged = hh >= 0 || cl >= 0;
        const int Te = (int) lst.size();
        int32_t * hidx = S.hidx_pin + off; float * hw = S.hw_pin + off;
        int32_t * gidx = S.gidx + off; float * gw = S.gw + off;
        for (int j = 0; j < Te; ++j) { hidx[j] = lst[j].first; hw[j] = lst[j].second; }
        off += Te;
        CK(cudaMemcpyAsync(gidx, hidx, Te * 4, cudaMemcpyHostToDevice, S.s));
        CK(cudaMemcpyAsync(gw, hw, Te * 4, cudaMemcpyHostToDevice, S.s));
        const float * x = cur;
        if (!(Te == T && std::is_sorted(hidx, hidx + Te) && hidx[0] == 0)) {
            fnk::gather_rows_k<<<dim3(nb256(E_), Te), 256, 0, S.s>>>(cur, gidx, S.gath, E_);
            x = S.gath;
        }
        gemm_pk(S, g, rg, x, S.a, Te); gemm_pk(S, u, rg, x, S.b, Te);
        k::silu_mul(S.a, S.b, (int64_t) Te * FFE_, S.s);
        gemm_pk(S, d, rd, S.a, S.gout, Te);
        fnk::scatter_add_rows_k<<<dim3(nb256(E_), Te), 256, 0, S.s>>>(out, S.gout, gidx, gw, E_);
        if (staged) { CK(cudaEventRecord(S.st_free[set], S.s)); ++nst; }
    }
    ffn_shared(S, r, il, cur, out, T);
}

// (token, weight) pairs by expert. P100E_FN_TAIL_SKIP=K (off by default): in a decode /
// verify forward (T <= verify rows) an expert of this rank that is not resident and that every one of its tokens routes
// at slot K or later (slots in descending router weight, 0-based) is dropped: neither copied nor computed (changes output)
void fn_model::ffn_by_e(rank_state & S, int il, int T, const std::vector<int> & ids, const std::vector<float> & wts,
                        std::map<int, std::vector<std::pair<int, float>>> & by_e) {
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < NEXPU_; ++k) by_e[ids[(size_t) t * NEXPU_ + k]].push_back({t, wts[(size_t) t * NEXPU_ + k]});
    static const int tail = getenv("P100E_FN_TAIL_SKIP") ? atoi(getenv("P100E_FN_TAIL_SKIP")) : 0;
    if (tail <= 0 || tail >= NEXPU_ || !dec(T)) return;   // (vr_: longer lookup verifies skip like MTP verifies)
    const layer_w & L = S.lw[il];
    std::map<int, int> first;   // expert -> its earliest slot over the forward's tokens
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < NEXPU_; ++k) { const int e = ids[(size_t) t * NEXPU_ + k]; auto it = first.find(e); if (it == first.end() || k < it->second) first[e] = k; }
    for (auto & [e, k] : first)
        if (k >= tail && L.hot_map[e] < 0 && (L.hhot_map(e) >= 0 || L.cold_map[e] >= 0)) by_e.erase(e);
}

// ffn_shared in two halves (remote tier): the matvecs (S.a / S.b / S.c / S.d) early, the add after the combine
void fn_model::ffn_shared_pre(rank_state & S, int il, const float * cur, int T) {
    layer_w & L = S.lw[il];
    mv(S, L.shexp_gate_w, cur, S.a, T); mv(S, L.shexp_up_w, cur, S.b, T);
    k::silu_mul(S.a, S.b, (int64_t) T * FFS_, S.s);
    mv(S, L.shexp_down_w, S.a, S.c, T);                                   // [T][E]
    fnk::dot_rows_k<<<dim3(1, T), 1024, 0, S.s>>>(L.shexp_gate, cur, S.d, E_);   // gate logit [T]
}
void fn_model::ffn_shared_post(rank_state & S, int il, float * out, int T) {
    grab("ffn_moe_out", il, 0, out, (int64_t) T * E_);
    fnk::add_sig_rows_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(out, S.c, S.d, E_);
}
void fn_model::ffn_shared(rank_state & S, int r, int il, const float * cur, float * out, int T) {
    if (r != 0) return;
    layer_w & L = S.lw[il];
    grab("ffn_moe_out", il, r, out, (int64_t) T * E_);   // rank 0's partial only (the full sum needs the allreduce)
    mv(S, L.shexp_gate_w, cur, S.a, T); mv(S, L.shexp_up_w, cur, S.b, T);
    k::silu_mul(S.a, S.b, (int64_t) T * FFS_, S.s);
    mv(S, L.shexp_down_w, S.a, S.c, T);                                   // [T][E]
    fnk::dot_rows_k<<<dim3(1, T), 1024, 0, S.s>>>(L.shexp_gate, cur, S.d, E_);   // gate logit [T]
    fnk::add_sig_rows_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(out, S.c, S.d, E_);
}

// ---- CPU expert pool --------------------------------------------------------------------------------------------------
void fn_model::cpu_init() {
    const char * e = getenv("P100E_FN_CPU");
    const bool dec = e && atoi(e) != 0;
    // P100E_FN_CPU_PREFILL: 1 = prompt chunks up to 3072 rows, N > 1 = chunks up to N rows, 0 / unset = off
    int pfl = 0;
    if (const char * v = getenv("P100E_FN_CPU_PREFILL")) { pfl = atoi(v); if (pfl == 1) pfl = 3072; pfl = std::max(0, pfl); }
    if (pfl > 0 && (rexp_ || pipe())) {
        printf("fn_model: P100E_FN_CPU_PREFILL ignored with the %s\n", rexp_ ? "remote expert tier (fn-rexp)" : "hybrid pipeline (fn-pipe)");
        pfl = 0;
    }
    if (pfl > 0 && (o_.prefetch_min_t <= 0 || o_.max_t < o_.prefetch_min_t)) {
        printf("fn_model: P100E_FN_CPU_PREFILL ignored: no prefetched prompt chunks (P100E_FN_PREFETCH_T=%d, max_t %d)\n", o_.prefetch_min_t, o_.max_t);
        pfl = 0;
    }
    if (!dec && pfl == 0) return;
    if (!fn_cpu_pool::cpu_ok()) { printf("fn_model: P100E_FN_CPU / P100E_FN_CPU_PREFILL ignored: the CPU lacks AVX2 / FMA / F16C\n"); return; }
    cpu_ = std::make_unique<cpu_moe>();
    cpu_moe & C = *cpu_;
    C.decode_on = dec;
    C.pf_limit = pfl;
    C.feedback = getenv("P100E_FN_CPU_PREFILL_FEEDBACK") && atoi(getenv("P100E_FN_CPU_PREFILL_FEEDBACK")) != 0;
    if (const char * v = getenv("P100E_FN_CPU_PREFILL_SHARE")) if (strcmp(v, "auto")) C.pf_share = std::min(1.0f, std::max(0.0f, (float) atof(v)));
    if (const char * v = getenv("P100E_FN_CPU_MAXROWS")) C.maxrows = std::max(0, atoi(v));
    if (const char * v = getenv("P100E_FN_CPU_PCIE")) {
        C.pcie_auto = !strcmp(v, "auto");
        C.pcie = C.pcie_auto ? 0.25f : std::min(1.0f, std::max(0.0f, (float) atof(v)));
    }
    C.rk.resize(rk_.size());
    if (C.pcie_auto || C.pf_limit > 0) {   // probe each rank's PCIe link independently (e.g. P100 Gen3 x4 vs 3070 Gen4 x16)
        const size_t pb = (size_t) 64 << 20;
        for (size_t r = 0; r < rk_.size(); ++r) {
            void * h = nullptr, * d = nullptr;
            CK(cudaSetDevice(rk_[r].dev));
            if (cudaMallocHost(&h, pb) == cudaSuccess && cudaMalloc(&d, pb) == cudaSuccess) {
                memset(h, 0, pb);
                double best = 1e9;
                // the prompt share: more copies, so an idle link has left its low-power state (the 3070 read 3.6 GB/s with 3)
                for (int i = 0, n = C.pf_limit > 0 ? 12 : 3; i < n; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    CK(cudaMemcpy(d, h, pb, cudaMemcpyHostToDevice));
                    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
                C.rk[r].bp = (double) pb / best;
                if (r == 0) C.bp = C.rk[0].bp;
                printf("fn_model: rank %zu PCIe upload %.1f GB/s\n", r, C.rk[r].bp / 1e9);
            } else (void) cudaGetLastError();
            if (d) cudaFree(d);
            if (h) cudaFreeHost(h);
        }
    }
    C.stats = o_.verbose || (getenv("P100E_FN_CPU_STATS") && atoi(getenv("P100E_FN_CPU_STATS")) != 0);
    C.pool = std::make_unique<fn_cpu_pool>();
    if (const char * v = getenv("P100E_FN_CPU_CAP")) {
        C.cpu_cap = !strcmp(v, "auto") ? C.pool->workers() : std::max(0, atoi(v));
        if (C.cpu_cap > 0) printf("fn_model: CPU expert overflow cap: %d experts/layer (excess -> GPU PCIe)\n", C.cpu_cap);
    }
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaMallocHost(&C.x, (size_t) o_.max_t * E_ * 4));
    for (size_t r = 0; r < rk_.size(); ++r) {
        CK(cudaSetDevice(rk_[r].dev));
        C.devs.push_back(rk_[r].dev);
        for (int k = 0; k < 2; ++k) CK(cudaEventCreateWithFlags(&C.rk[r].ev[k], cudaEventDisableTiming));
        if (C.pf_limit > 0) {
            for (int k = 0; k < 2; ++k) { CK(cudaEventCreate(&C.rk[r].pt0[k])); CK(cudaEventCreate(&C.rk[r].pt1[k])); CK(cudaEventCreate(&C.rk[r].pn[k])); }
            CK(cudaEventCreateWithFlags(&C.rk[r].fe, cudaEventDisableTiming));
        }
        C.rk[r].is_cpu.assign(NEXP_, 0);
    }
    CK(cudaSetDevice(rk_[0].dev));
    if (C.decode_on)
        printf("fn_model: CPU expert pool on (P100E_FN_CPU=1): %s; experts with <= %d routed rows, PCIe share %.2f\n",
               C.pool->placement(), C.maxrows, C.pcie);
    if (C.pf_limit > 0) {
        // routed-row history per layer; the prior (before any prompt) ranks the experts by the file's rank order
        C.fq.assign(NL_, std::vector<float>(NEXP_, 0.0f)); C.fq_t.assign(NL_, 0.0f);   // NL_: the draft block (MTP) is layer L_
        const float prior_t = 512.0f, mean = prior_t * (float) NEXPU_ / (float) NEXP_;
        for (int il = 0; il < NL_; ++il) {
            C.fq_t[il] = prior_t;
            const int fil = file_layer(il);
            const bool ro = !rank_order_.empty() && (size_t) (fil + 1) * NEXP_ <= rank_order_.size();
            for (int i = 0; i < NEXP_; ++i) {
                const int ex = ro ? rank_order_[(size_t) fil * NEXP_ + i] : i;
                C.fq[il][ex] = mean * 2.0f * (1.0f - ((float) i + 0.5f) / (float) NEXP_);   // linear in rank, mean `mean`
            }
        }
        cpu_calibrate();
        if (C.pf_share >= 0.0f)
            printf("fn_model: CPU prompt share on (P100E_FN_CPU_PREFILL): chunks of %d..%d rows, fixed share %.2f of the host experts (rarest first); %s\n",
                   o_.prefetch_min_t, C.pf_limit, C.pf_share, C.pool->placement());
        else
            printf("fn_model: CPU prompt share on (P100E_FN_CPU_PREFILL): chunks of %d..%d rows, auto share (pool %.3f ms per expert + %.3f ms per row, PCIe %.1f GB/s); %s\n",
                   o_.prefetch_min_t, C.pf_limit, C.ce * 1e3, C.cr * 1e3, C.bp / 1e9, C.pool->placement());
    }
}

// P100E_FN_CPU_PREFILL: time the pool on real host records of rank 0 (8 experts x 1 row, 8 experts x 16 rows, best of
// 3 each): seconds per expert (reading its weights) and per routed row (the dot products)
void fn_model::cpu_calibrate() {
    cpu_moe & C = *cpu_;
    C.ce = 2e-4; C.cr = 5e-5;   // fallbacks (no supported host records)
    const layer_w * Lp = nullptr; const expert_set * Gp = nullptr, * Up = nullptr, * Dp = nullptr;
    for (int il = lb_; il < le_ && !Lp; ++il) {
        const layer_w & L = rk_[0].lw[il];
        for (int s = 0; s < 2 && !Lp; ++s) {
            const expert_set & G = s ? L.hhot_gate : L.cold_gate, & U = s ? L.hhot_up : L.cold_up, & D = s ? L.hhot_down : L.cold_down;
            if (G.n >= 8 && fn_cpu_pool::supports(G.layout, D.layout) && G.n_in == E_ && D.n_in == FFE_ && G.n_out == FFE_ && D.n_out == E_) { Lp = &L; Gp = &G; Up = &U; Dp = &D; }
        }
    }
    constexpr int NE = 8, NT = 16;
    if (!Lp || o_.max_t < NT) { printf("fn_model: CPU prompt share: no host record the pool reads (or max_t < %d); using default costs\n", NT); return; }
    for (size_t i = 0; i < (size_t) NT * E_; ++i) C.x[i] = (float) (((i * 2654435761u) >> 8) % 2001) * 1e-3f - 1.0f;
    std::vector<int32_t> tk(NT); std::iota(tk.begin(), tk.end(), 0);
    std::vector<float> y((size_t) NE * NT * E_);
    std::vector<fn_cpu_job> js(NE);
    auto run = [&](int n) {
        for (int j = 0; j < NE; ++j) {
            const uint8_t * rec = (const uint8_t *) Gp->base + (size_t) j * Gp->stride;
            fn_cpu_job & J = js[j];
            J.gate = rec; J.up = rec + (Up->base - Gp->base); J.down = rec + (Dp->base - Gp->base);
            J.rb_gu = Gp->bytes / (size_t) Gp->n_out; J.rb_d = Dp->bytes / (size_t) Dp->n_out;
            J.lay_gu = Gp->layout; J.lay_d = Dp->layout; J.n = n; J.tok = tk.data(); J.y = y.data() + (size_t) j * NT * E_;
        }
        double best = 1e9;
        for (int it = 0; it < 3; ++it) { C.pool->submit(C.x, NT, E_, FFE_, js.data(), NE); C.pool->wait(); best = std::min(best, C.pool->job_seconds()); }
        return best;
    };
    run(1);   // warm-up (pages, worker wake-up)
    const double t1 = run(1), t16 = run(NT);
    C.cr = std::max(1e-7, (t16 - t1) / (double) (NE * (NT - 1)));
    C.ce = std::max(1e-6, t1 / NE - C.cr);
}

bool fn_model::cpu_pf_layer(int il) const {
    for (size_t r = 0; r < rk_.size(); ++r) if (rk_[r].pf_layer[il & 1] == il && cpu_->rk[r].pf_nskip[il & 1] > 0) return true;
    return false;
}

void fn_model::cpu_pf_set(int chunk, int rows, int jobs) {
    if (!cpu_) return;
    cpu_->pf_chunk = chunk; cpu_->pf_rows = rows; cpu_->pf_jobs = std::max(1, jobs);
}

// prefetch_layer (P100E_FN_CPU_PREFILL): which of rank S's host experts of layer il stay out of arena il & 1 (the pool
// computes their routed rows in every chunk the arena serves). Candidates: non-resident host records with pool kernels,
// rarest first by the layer's routed-row history. Auto: take them while the pool's predicted time for all ranks'
// picks (seconds per expert per job + per predicted row, scaled by the measured / predicted ratio) stays under the
// PCIe time of the records still copied (both run beside the GPU; the slower one sets the pace).
void fn_model::cpu_pf_plan(rank_state & S, int il) {
    cpu_moe & C = *cpu_;
    const int r = (int) (&S - rk_.data()), k = il & 1, R = (int) rk_.size();
    auto & cr = C.rk[r];
    for (int q = 0; q < 2; ++q) {   // the measured arena copy speed (landed fills of 64 MiB or more) replaces the probe's
        if (!cr.pt_rec[q] || cudaEventQuery(cr.pt1[q]) != cudaSuccess) continue;
        // the stall needs the compute's first use of that arena; arena k is refilled now, so it is read without one
        const bool used = cr.pn_rec[q] && cudaEventQuery(cr.pn[q]) == cudaSuccess;
        if (!used && q != k) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, cr.pt0[q], cr.pt1[q]) == cudaSuccess && ms > 0.0f && cr.pt_bytes[q] >= 64.0 * 1048576.0) {
            const double b = cr.pt_bytes[q] / (ms * 1e-3);
            cr.bp = cr.bp_n == 0 ? b : 0.7 * cr.bp + 0.3 * b; ++cr.bp_n;
            if (r == 0) { C.bp = cr.bp; C.bp_n = cr.bp_n; }
            float st = 0.0f;
            if (used && cudaEventElapsedTime(&st, cr.pn[q], cr.pt1[q]) == cudaSuccess) {
                ++C.n_fb_fills;
                if (st > 0.05f * ms) { ++C.n_stall; if (C.feedback) C.beta = std::min(4.0, C.beta * 1.08); }   // the GPU waited for this copy
            }
        }
        cr.pt_rec[q] = false; cr.pn_rec[q] = false;
    }
    cr.pf_skip[k].assign(NEXP_, 0); cr.pf_nskip[k] = 0;
    const double rbp = cr.bp > 0.0 ? cr.bp : C.bp;
    if (C.pf_limit <= 0 || C.pf_chunk <= MTP_ROWS || C.pf_chunk > C.pf_limit || rbp <= 0.0 || il >= (int) C.fq.size()) return;
    static const bool grouped_on = !getenv("P100E_FN_GROUPED") || atoi(getenv("P100E_FN_GROUPED")) != 0;
    if (!grouped_on) return;
    const layer_w & L = S.lw[il];
    auto ok = [&](const expert_set & g, const expert_set & u, const expert_set & d) {
        return g.n == 0 || (grouped_layout(g.layout) && g.layout == u.layout && grouped_layout(d.layout));
    };
    for (int q = 0; q < R; ++q) {   // cpu_begin needs grouped layouts on every rank
        const layer_w & Q = rk_[q].lw[il];
        if (!ok(Q.hot_gate, Q.hot_up, Q.hot_down) || !ok(Q.hhot_gate, Q.hhot_up, Q.hhot_down) || !ok(Q.cold_gate, Q.cold_up, Q.cold_down)) return;
    }
    struct cand { float rows; int e; size_t bytes; };
    std::vector<cand> cs;
    const float per_tok = C.fq_t[il] > 0.0f ? 1.0f / C.fq_t[il] : 0.0f;
    for (int e = 0; e < NEXP_; ++e) {
        if (L.hot_map[e] >= 0) continue;   // resident: the GPU's
        const int hh = L.hhot_map(e), cl = L.cold_map[e];
        if (hh < 0 && cl < 0) continue;     // another rank's expert
        const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
        const expert_set & D = hh >= 0 ? L.hhot_down : L.cold_down;
        if (!fn_cpu_pool::supports(G.layout, D.layout) || G.n_in != E_ || D.n_in != FFE_ || G.n_out != FFE_ || D.n_out != E_) continue;
        cs.push_back({C.fq[il][e] * per_tok * (float) C.pf_rows, e, G.stride});
    }
    if (cs.empty()) return;
    std::stable_sort(cs.begin(), cs.end(), [](const cand & a, const cand & b) { return a.rows < b.rows; });
    size_t take = 0;
    if (C.pf_share >= 0.0f) take = (size_t) std::lround(C.pf_share * (double) cs.size());
    else {
        double left = (double) L.host_bytes, cpu = 0.0;   // bytes still copied, pool seconds (this rank's picks)
        for (; take < cs.size(); ++take) {
            const double per_job = (double) cs[take].rows / C.pf_jobs;   // a job reads the expert's weights only if a row is routed there
            const double c = C.ks * (C.ce * C.pf_jobs * (1.0 - std::exp(-per_job)) + C.cr * cs[take].rows);
            const double l2 = left - (double) cs[take].bytes;
            if ((cpu + c) * R > C.beta * l2 / rbp) break;
            cpu += c; left = l2;
        }
    }
    for (size_t i = 0; i < take; ++i) { cr.pf_skip[k][cs[i].e] = 1; C.pf_skip_bytes += (double) cs[i].bytes; }
    cr.pf_nskip[k] = (int) take;
    C.pf_skip_n += (int64_t) take; C.pf_fills += 1;
}

fn_model::cpu_moe::~cpu_moe() {
    pool.reset();
    if (pf_limit > 0 && (stats || pf_fills > 0))
        printf("fn_model: CPU prompt share: %lld arena fills, %.1f experts per fill left to the pool (%.2f GiB not copied); %lld pool jobs, %lld experts, %lld rows (%.1f rows per expert); "
               "%lld skipped experts staged instead; pool %.1f ms (predicted %.1f, ratio %.2f), host waited %.1f ms\n",
               (long long) pf_fills, pf_fills ? (double) pf_skip_n / pf_fills : 0.0, pf_skip_bytes / 1073741824.0, (long long) pf_jobs_n,
               (long long) pf_cpu_exp, (long long) pf_cpu_rows, pf_cpu_exp ? (double) pf_cpu_rows / pf_cpu_exp : 0.0, (long long) pf_staged,
               pf_t_cpu * 1e3, pf_t_pred * 1e3, ks, pf_t_wait);
    if (pf_limit > 0 && (stats || pf_fills > 0))
        printf("fn_model: CPU prompt share: PCIe %.1f GB/s (%lld timed arena copies); budget factor %.2f (GPU idle after %lld of %lld pool jobs, GPU waited for %lld of %lld timed copies)\n",
               bp / 1e9, (long long) bp_n, beta, (long long) n_idle, (long long) n_fb_jobs, (long long) n_stall, (long long) n_fb_fills);
    if (stats && decode_on) printf("fn_model: CPU pool: %lld layers, %lld experts, %lld rows on the CPU (%.2f experts per layer); %lld host experts kept on PCIe; host waited %.1f ms\n",
                      (long long) n_layers, (long long) n_exp, (long long) n_rows, n_layers ? (double) n_exp / n_layers : 0.0, (long long) n_gpu_host, t_wait);
    for (size_t r = 0; r < rk.size(); ++r) {
        cudaSetDevice(devs[r]);
        cudaDeviceSynchronize();
        for (int k = 0; k < 2; ++k) { if (rk[r].y[k]) cudaFreeHost(rk[r].y[k]); if (rk[r].ev[k]) cudaEventDestroy(rk[r].ev[k]); }
        for (int k = 0; k < 2; ++k) { if (rk[r].pt0[k]) cudaEventDestroy(rk[r].pt0[k]); if (rk[r].pt1[k]) cudaEventDestroy(rk[r].pt1[k]); if (rk[r].pn[k]) cudaEventDestroy(rk[r].pn[k]); }
        if (rk[r].fe) cudaEventDestroy(rk[r].fe);
    }
    if (x) cudaFreeHost(x);
}

void fn_model::cpu_stage_x(rank_state & S, int T) {
    CK(cudaMemcpyAsync(cpu_->x, S.cur, (size_t) T * E_ * 4, cudaMemcpyDeviceToHost, S.s));
}

// rank 0's call of layer_ffn: pick every rank's CPU experts of the layer and start the pool. A rank's non-resident
// expert goes to the CPU when its record's layouts have CPU kernels and it has at most maxrows routed rows; a prefetched
// layer (every host expert already in VRAM) keeps the GPU path. Every rank's layouts must have grouped kernels (the CPU
// rows join ffn_grouped's combine), else the layer runs.
void fn_model::cpu_begin(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts, const std::vector<expert_groups> & by) {
    cpu_moe & C = *cpu_;
    C.layer_on = false; C.pf_job = false;
    static const bool grouped_on = !getenv("P100E_FN_GROUPED") || atoi(getenv("P100E_FN_GROUPED")) != 0;
    const int R = (int) rk_.size();
    if (C.pf_limit > 0 && !dec(T) && il < (int) C.fq.size()) {   // prompt share: this layer's routed-row history (decayed, ~8K tokens)
        const float d = std::exp(-(float) T / 8192.0f);
        auto & f = C.fq[il];
        for (float & v : f) v *= d;
        C.fq_t[il] = C.fq_t[il] * d + (float) T;
        for (int i = 0; i < T * NEXPU_; ++i) if (ids[i] >= 0 && ids[i] < NEXP_) f[ids[i]] += 1.0f;
    }
    // prompt share: rank 0's arena holds this layer and some rank left experts out of it (cpu_pf_plan)
    bool pfm = false;
    for (int r = 0; r < R; ++r) pfm = pfm || (rk_[r].pf_layer[il & 1] == il && C.rk[r].pf_nskip[il & 1] > 0);
    if (!grouped_on || (!pfm && (!C.decode_on || C.maxrows <= 0))) return;
    for (int r = 0; r < R; ++r) {
        const layer_w & L = rk_[r].lw[il];
        auto ok = [&](const expert_set & g, const expert_set & u, const expert_set & d) {
            return g.n == 0 || (grouped_layout(g.layout) && g.layout == u.layout && grouped_layout(d.layout));
        };
        if (!ok(L.hot_gate, L.hot_up, L.hot_down) || !ok(L.hhot_gate, L.hhot_up, L.hhot_down) || !ok(L.cold_gate, L.cold_up, L.cold_down)) return;
    }
    struct pick { int r, e; const std::vector<std::pair<int, float>> * lst; };
    std::vector<pick> picks;
    int rows = 0;
    struct cand_e { int rows, r, e; };
    std::vector<cand_e> cand_all;
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        const layer_w & L = S.lw[il];
        auto & cr = C.rk[r];
        std::fill(cr.is_cpu.begin(), cr.is_cpu.end(), (char) 0);
        cr.nrows = 0; cr.nr = cr.nrg = 0;
        const bool pfr = S.pf_layer[il & 1] == il;
        if (pfr ? cr.pf_nskip[il & 1] == 0 : !C.decode_on) continue;
        if (pfr) {   // prompt share: every routed expert left out of the arena (no row cap: it is not in VRAM)
            const auto & sk = cr.pf_skip[il & 1];
            for (auto & [e, lst] : by[r]) {
                if (!sk[e] || L.hot_map[e] >= 0) continue;   // in the arena, or resident since the plan (the GPU's)
                const int hh = L.hhot_map(e), cl = L.cold_map[e];
                if (hh < 0 && cl < 0) continue;
                const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
                const expert_set & D = hh >= 0 ? L.hhot_down : L.cold_down;
                if (!fn_cpu_pool::supports(G.layout, D.layout) || G.n_in != E_ || D.n_in != FFE_ || G.n_out != FFE_ || D.n_out != E_) continue;   // staged (ffn_grouped)
                cr.is_cpu[e] = 1;
            }
            for (auto & [e, lst] : by[r]) if (cr.is_cpu[e]) { picks.push_back({r, e, &lst}); cr.nrows += (int) lst.size(); }
            rows += cr.nrows;
            C.pf_job = true;
            continue;
        }
        std::vector<std::pair<int, int>> cand;   // (rows, expert)
        for (auto & [e, lst] : by[r]) {
            if (L.hot_map[e] >= 0 || lend_ptr(S, il, e)) continue;   // resident or lent (P100E_FN_LEND): the GPU's
            if (rexp_ && rexp_->layer_on && rexp_->rk[r].is_rem[e]) continue;   // node 1 computes it
            const int hh = L.hhot_map(e), cl = L.cold_map[e];
            if (hh < 0 && cl < 0) continue;   // another rank's expert
            const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
            C.exp_bytes = std::max(C.exp_bytes, (double) (G.bytes + (hh >= 0 ? L.hhot_up : L.cold_up).bytes + (hh >= 0 ? L.hhot_down : L.cold_down).bytes));
            const expert_set & D = hh >= 0 ? L.hhot_down : L.cold_down;
            if ((int) lst.size() > C.maxrows || !fn_cpu_pool::supports(G.layout, D.layout) || G.n_in != E_ || D.n_in != FFE_ || G.n_out != FFE_ || D.n_out != E_) { ++C.n_gpu_host; continue; }
            cand.push_back({(int) lst.size(), e});
        }
        // the PCIe share: the most-routed candidates stay on the GPU path (ties: lower id)
        const int keep = (int) std::lround(C.pcie * (double) cand.size());
        if (keep > 0) {
            std::stable_sort(cand.begin(), cand.end(), [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.first > b.first; });
            C.n_gpu_host += keep;
            cand.erase(cand.begin(), cand.begin() + keep);
        }
        for (auto & [n, e] : cand) cand_all.push_back({n, r, e});
    }
    if (!cand_all.empty()) {
        // P100E_FN_CPU_CAP: keep at most cpu_cap cold experts/layer on the CPU pool; overflow (highest row count first)
        // stays on GPU PCIe staging so both paths run in parallel when a batch saturates the CPU workers.
        if (C.cpu_cap > 0 && (int) cand_all.size() > C.cpu_cap) {
            std::stable_sort(cand_all.begin(), cand_all.end(), [](const cand_e & a, const cand_e & b) { return a.rows > b.rows; });
            const int drop = (int) cand_all.size() - C.cpu_cap;
            C.n_gpu_host += drop;
            cand_all.erase(cand_all.begin(), cand_all.begin() + drop);
        }
        for (const cand_e & x : cand_all) C.rk[x.r].is_cpu[x.e] = 1;
        for (int r = 0; r < R; ++r) {
            if (rk_[r].pf_layer[il & 1] == il) continue;
            auto & cr = C.rk[r];
            for (auto & [e, lst] : by[r]) if (cr.is_cpu[e]) { picks.push_back({r, e, &lst}); cr.nrows += (int) lst.size(); }
            rows += cr.nrows;
        }
    }
    if (picks.empty()) return;
    // jobs (rank by rank, ascending expert id: the order ffn_grouped numbers the CPU rows in)
    C.tok.resize(rows);
    C.jobs.clear();
    const int k = C.flip;
    for (int r = 0; r < R; ++r) {
        auto & cr = C.rk[r];
        if (cr.nrows == 0) continue;
        const size_t need = (size_t) cr.nrows * E_ * 4;
        if (cr.ev_rec[k]) { CK(cudaEventSynchronize(cr.ev[k])); cr.ev_rec[k] = false; }   // the H2D that last read y[k]
        if (cr.ycap[k] < need) {
            std::string why;
            if (!ram_check(std::max(need, (size_t) 64 * E_ * 4), ram_available_bytes(), g_ram_reserve_mb, "the CPU pool's output rows", why)) {
                static bool said = false;
                if (!said) { printf("fn_model: CPU pool layer skipped (GPU path): %s\n", why.c_str()); said = true; }
                return;
            }
            if (cr.y[k]) CK(cudaFreeHost(cr.y[k]));
            cr.ycap[k] = std::max(need, (size_t) 64 * E_ * 4);
            CK(cudaMallocHost(&cr.y[k], cr.ycap[k]));
        }
    }
    int toff = 0;
    std::vector<int> yoff(R, 0);
    for (const pick & p : picks) {
        const layer_w & L = rk_[p.r].lw[il];
        const int hh = L.hhot_map(p.e), cl = L.cold_map[p.e];
        const expert_set & G = hh >= 0 ? L.hhot_gate : L.cold_gate;
        const expert_set & U = hh >= 0 ? L.hhot_up : L.cold_up;
        const expert_set & D = hh >= 0 ? L.hhot_down : L.cold_down;
        const uint8_t * rec = (const uint8_t *) G.base + (size_t) (hh >= 0 ? hh : cl) * G.stride;
        fn_cpu_job j;
        j.gate = rec; j.up = rec + (U.base - G.base); j.down = rec + (D.base - G.base);
        j.rb_gu = G.bytes / (size_t) G.n_out; j.rb_d = D.bytes / (size_t) D.n_out;
        j.lay_gu = G.layout; j.lay_d = D.layout;
        j.n = (int) p.lst->size();
        for (int i = 0; i < j.n; ++i) C.tok[toff + i] = (*p.lst)[i].first;
        j.tok = C.tok.data() + toff;
        j.y = C.rk[p.r].y[k] + (size_t) yoff[p.r] * E_;
        toff += j.n; yoff[p.r] += j.n;
        C.jobs.push_back(j);
    }
    C.pool->submit(C.x, T, E_, FFE_, C.jobs.data(), (int) C.jobs.size());
    C.layer_on = true;
    if (C.pf_job) {   // prompt share: the unscaled prediction of this job (cpu_finish compares it with the measured time)
        C.pf_pred0 = 0.0;
        for (const fn_cpu_job & j : C.jobs) C.pf_pred0 += C.ce + C.cr * j.n;
        C.pf_jobs_n += 1; C.pf_cpu_exp += (int64_t) picks.size(); C.pf_cpu_rows += rows;
        return;
    }
    C.n_layers += 1; C.n_exp += (int64_t) picks.size(); C.n_rows += rows; C.last_exp = (int64_t) picks.size();
}

// the last rank's call of layer_ffn: every rank's GPU experts are queued; the host helps the pool, then per rank the
// CPU rows go up in one copy behind the GPU's rows (S.gout) and ffn_grouped's combine + the shared expert run
void fn_model::cpu_finish(int il, int T) {
    cpu_moe & C = *cpu_;
    // rank 0's GPU experts are queued: its shared expert's matvecs (S.a..S.d, which neither the CPU rows' upload nor the
    // combine touch) run on the GPU while the host waits for the pool; only its add waits for the combine (same bits)
    if (!c0_layer_) { CK(cudaSetDevice(rk_[0].dev)); ffn_shared_pre(rk_[0], il, C.rk[0].cur, T); }
    const auto t0 = std::chrono::steady_clock::now();
    C.pool->wait();
    const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (C.pf_job) {   // prompt share: measured / predicted pool time, a decayed mean (the auto share uses it)
        const double t = C.pool->job_seconds();
        C.pf_t_wait += w; C.pf_t_cpu += t; C.pf_t_pred += C.ks * C.pf_pred0;
        if (C.pf_pred0 > 0.0) C.ks = std::min(8.0, std::max(0.25, 0.8 * C.ks + 0.2 * (t / C.pf_pred0)));
        if (C.pf_share < 0.0f && t > 5e-4) {   // auto: did a GPU finish its part before the pool (the pool on the critical path)?
            bool idle = false;
            for (auto & q : C.rk) if (q.fe && cudaEventQuery(q.fe) == cudaSuccess) idle = true;
            ++C.n_fb_jobs;
            if (idle) { ++C.n_idle; if (C.feedback) C.beta = std::max(0.02, C.beta * 0.93); }
        }
    } else C.t_wait += w;
    const int k = C.flip;
    for (int r = 0; r < (int) rk_.size(); ++r) {
        rank_state & S = rk_[r];
        auto & cr = C.rk[r];
        CK(cudaSetDevice(S.dev));
        if (cr.nr > cr.nrg) {
            if (cr.nr - cr.nrg != cr.nrows) throw std::runtime_error("fn_model: CPU row count mismatch");
            CK(cudaMemcpyAsync(S.gout + (size_t) cr.nrg * E_, cr.y[k], (size_t) cr.nrows * E_ * 4, cudaMemcpyHostToDevice, S.s));
            CK(cudaEventRecord(cr.ev[k], S.s)); cr.ev_rec[k] = true;
        }
        if (c0_layer_) continue;   // P100E_FN_COMBINE0: rank 0 combines every rank's rows below
        if (cr.nr > 0) fnk::combine_rows_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(cr.out, S.gout, S.rowof, S.gw, E_, NEXPU_);
        if (r == 0) ffn_shared_post(S, il, cr.out, T);   // (its matvecs went up before the pool wait)
    }
    if (c0_layer_) c0_finish(il, T);
    C.flip ^= 1;
    C.layer_on = false;
    if (!C.pf_job) C.tune();
    C.pf_job = false;
}

double fn_model::cpu_pf_wait_ms() const { return cpu_ ? cpu_->pf_t_wait : 0.0; }

static std::vector<int> fn_nc_list(const char * env) {   // "4,8,6" -> widths (4, 6 or 8; anything else 4)
    std::vector<int> v;
    if (const char * e = getenv(env))
        for (const char * p = e; *p;) {
            const int n = atoi(p);
            v.push_back(n == 6 || n == 8 ? n : 4);
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    if (v.empty()) v.push_back(4);
    return v;
}
int fn_model::prompt_nc(bool kr) const {
    static const std::vector<int> l4 = fn_nc_list("P100E_FN_PROMPT_NC"), lk = fn_nc_list("P100E_FN_PROMPT_NC_KR");
    const std::vector<int> & l = kr ? lk : l4;
    return l[(size_t) pnc_i_ % l.size()];
}

// both ranks: out = part + the other rank's part (same bits on both: fp32 add is commutative)
void fn_model::allreduce(int T, bool add) {
    const int R = (int) rk_.size();
    if (R == 1) return;
    if (add && ar_eager_on(T)) {   // host mode: flag exchange through mapped host memory
        for (int r = 0; r < R; ++r) {
            CK(cudaSetDevice(rk_[r].dev)); ar_pub(rk_[r], r, T);
#ifdef _WIN32
            (void) cudaStreamQuery(rk_[r].s);   // WDDM: submit the publish now (the other rank spins on it)
#endif
        }
        for (int r = 0; r < R; ++r) { CK(cudaSetDevice(rk_[r].dev)); ar_wait(rk_[r], r, T); }
        return;
    }
    const size_t bytes = (size_t) T * E_ * 4;
    for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(S.ev, S.s)); }
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r], & O = rk_[1 - r];
        CK(cudaSetDevice(S.dev));
        CK(cudaStreamWaitEvent(S.s, O.ev, 0));
        CK(cudaMemcpyPeerAsync(S.peer, S.dev, O.part, O.dev, bytes, S.s));
        CK(cudaEventRecord(S.ev2, S.s));
    }
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r], & O = rk_[1 - r];
        CK(cudaSetDevice(S.dev));
        CK(cudaStreamWaitEvent(S.s, O.ev2, 0));   // the peer has read my part before I touch it again
        if (add) k::add(S.part, S.peer, (int64_t) T * E_, S.s);
    }
}

// ---- P100E_FN_AR_FLAG (fn_model.h, fn_ar.cuh): the graph path's exchanges as peer stores + flag ----
void fn_model::ar_init() {
    const char * e = getenv("P100E_FN_AR_FLAG");
    const char * ab = getenv("P100E_FN_AB");   // p100e-fn-run arms: built when an arm has the letter F
    ar_req_ = e && atoi(e) != 0;
    // P100E_FN_AR_HOST: 0 = never, 1 (default) = mapped host slots when the two GPUs have no
    // peer access (and then on by default: unless P100E_FN_AR_FLAG=0), 2 = always host slots (tests)
    const char * he = getenv("P100E_FN_AR_HOST");
    const int hm = he ? std::max(0, std::min(2, atoi(he))) : 1;
    bool nop2p = false;
    if (rk_.size() == 2 && rk_[0].dev != rk_[1].dev) {
        int c01 = 0, c10 = 0;
        if (cudaDeviceCanAccessPeer(&c01, rk_[0].dev, rk_[1].dev) != cudaSuccess) c01 = 0;
        if (cudaDeviceCanAccessPeer(&c10, rk_[1].dev, rk_[0].dev) != cudaSuccess) c10 = 0;
        (void) cudaGetLastError();
        nop2p = !(c01 && c10);
    }
    const bool host = rk_.size() == 2 && E_ % 4 == 0 && (hm == 2 || (hm == 1 && nop2p));
    const bool auto_on = host && !(e && atoi(e) == 0) && !ar_req_;
    if (auto_on) ar_req_ = true;
    const bool want = ar_req_ || (ab && strchr(ab, 'F')) || getenv("P100E_FN_AR_CTL");
    if (!want) return;
    if (rk_.size() != 2 || (!graphs_ && !host) || E_ % 4 != 0) {
        printf("fn_model: P100E_FN_AR_FLAG: needs two ranks and P100E_FN_GRAPHS=1: off\n");
        ar_req_ = false;
        return;
    }
    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    p100e::fnar::exchange_opts o;
    o.devices = {rk_[0].dev, rk_[1].dev};
    const int base_ar_t = o_.n_seq > 1 ? MC_ROWS_MAX : 8;   // seg_on(T): T <= 8 (a batched forward: up to MC_ROWS_MAX rows)
    const int ar_max_t = host ? std::min(512, std::max(o_.max_t, base_ar_t)) : base_ar_t;
    ar_max_t_ = ar_max_t;
    o.slot_floats = (size_t) ar_max_t * E_;
    o.host_mode = hm;
    if (const char * t = getenv("P100E_FN_AR_TIMEOUT_MS")) o.timeout_ms = std::max(50, atoi(t));
    try {
        auto X = std::make_shared<p100e::fnar::exchange>();
        X->init(o);
        ar_host_ = X->host();
        arx_ = std::static_pointer_cast<void>(X);
    } catch (const std::exception & x) {
        cudaSetDevice(cur_dev);   // init may have thrown with the other GPU current
        printf("fn_model: P100E_FN_AR_FLAG: %s: off\n", x.what());
        ar_req_ = false;
        return;
    }
    if (ar_host_)
        printf("fn_model: allreduce: %s: flag exchange through pinned mapped host memory (no peer access between the GPUs)%s, "
               "%s (T <= %d), timeout %d ms; P100E_FN_AR_HOST=0 turns it off\n",
               auto_on ? "on automatically" : (ar_req_ ? "P100E_FN_AR_FLAG=1" : "P100E_FN_AB arms with F"), nop2p ? "" : " (forced)",
               graphs_ ? "in the segment graphs and eager allreduces" : "in the eager allreduces", ar_max_t, o.timeout_ms);
    else
        printf("fn_model: allreduce: P100E_FN_AR_FLAG%s: peer stores + flag spin in the segment graphs (T <= %d), timeout %d ms%s\n",
               ar_req_ ? "=1" : " (P100E_FN_AB arms with F)", ar_max_t, o.timeout_ms, o.devices[0] == o.devices[1] ? ", both ranks on one GPU" : "");
}

// host mode: the eager allreduce (graphs off, or a forward outside the segment graphs) uses
// the flag exchange too: both publishes (each kicked to the GPU), then both waits. Same add, same bits.
bool fn_model::ar_eager_on(int T) {
    if (!arx_ || ar_dead_ || rk_.size() != 2 || T > ar_max_t_) return false;
    if (!(g_ar_ab >= 0 ? g_ar_ab == 1 : ar_req_)) return false;
    if (((p100e::fnar::exchange *) arx_.get())->timeouts()) {
        ar_dead_ = true;
        fprintf(stderr, "fn_model: P100E_FN_AR_FLAG: an allreduce wait timed out (the other GPU never published): off for this run\n");
        throw std::runtime_error("fn_model: P100E_FN_AR_FLAG: allreduce wait timed out");
    }
    return true;
}

// once per layer (run_layer's graph path): does this layer's exchange use the flag path? A counted timeout turns it off
// for good (the path is always correct) and fails this forward.
bool fn_model::ar_flag_on(int il, int T) {
    ar_fl_ = false;
    if (!arx_ || ar_dead_ || !(bat_ ? seg_batch_on(T) : seg_on(T)) || rk_.size() != 2) return false;
    static const char * ctl = getenv("P100E_FN_AR_CTL");   // A/B (server): 0 / 1 from the file, re-read when it changes
    if (ctl && *ctl && il == lb_) {
        static long long seen = -1;
        struct stat st;
        if (stat(ctl, &st) == 0 && (long long) st.st_mtime * 1000003LL + (long long) st.st_size != seen) {
            seen = (long long) st.st_mtime * 1000003LL + (long long) st.st_size;
            int v = 0;
            if (FILE * f = fopen(ctl, "r")) { if (fscanf(f, "%d", &v) != 1) v = 0; fclose(f); }
            if ((v != 0 ? 1 : 0) != g_ar_ab) { printf("fn_model: P100E_FN_AR_CTL: flag exchange %s\n", v ? "on" : "off"); fflush(stdout); }
            g_ar_ab = v != 0 ? 1 : 0;
        }
    }
    if (!(g_ar_ab >= 0 ? g_ar_ab == 1 : ar_req_)) return false;
    auto * X = (p100e::fnar::exchange *) arx_.get();
    if (X->timeouts()) {
        ar_dead_ = true;
        fprintf(stderr, "fn_model: P100E_FN_AR_FLAG: an allreduce wait timed out (the other GPU never published): off for this run\n");
        throw std::runtime_error("fn_model: P100E_FN_AR_FLAG: allreduce wait timed out");
    }
    ar_fl_ = true;
    return true;
}

// P100E_FN_AR_TEST_DROP=N (fault injection, tests only): rank 1 skips its N-th and later publishes (the watchdog fires)
void fn_model::ar_pub(rank_state & S, int r, int T) {
    static const long long drop = getenv("P100E_FN_AR_TEST_DROP") ? atoll(getenv("P100E_FN_AR_TEST_DROP")) : 0;
    static long long n1 = 0;
    if (drop > 0 && r == 1 && ++n1 >= drop) return;
    ((p100e::fnar::exchange *) arx_.get())->publish(r, S.part, (size_t) T * E_, S.s);
}
void fn_model::ar_wait(rank_state & S, int r, int T) { ((p100e::fnar::exchange *) arx_.get())->wait_add(r, S.part, (size_t) T * E_, S.s); }

// ---- miss balancing and the rank-0 combine ----
bool fn_model::grouped_layer_ok(int il) const {
    for (const auto & S : rk_) {
        const layer_w & L = S.lw[il];
        auto ok = [&](const expert_set & g, const expert_set & u, const expert_set & d) {
            return g.n == 0 || (grouped_layout(g.layout) && g.layout == u.layout && grouped_layout(d.layout));
        };
        if (!ok(L.hot_gate, L.hot_up, L.hot_down) || !ok(L.hhot_gate, L.hhot_up, L.hhot_down) || !ok(L.cold_gate, L.cold_up, L.cold_down)) return false;
    }
    return true;
}

// rank 0's layer_ffn, after the CPU pool's pick (cpu_begin): every rank's staged misses (not resident, not lent, not
// copied ahead by the decode prefetch, not on the CPU), ascending expert id, each to the GPU with fewer staged bytes
// so far this layer (ties: its owner). Decode / verify forwards only (a prefetched prompt layer copies whole sets).
void fn_model::mb_plan(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts) {
    mb_il_ = -1;
    const int R = (int) rk_.size();
    static const bool grouped_on = !getenv("P100E_FN_GROUPED") || atoi(getenv("P100E_FN_GROUPED")) != 0;
    if (!mb_on_ || R != 2 || !dec(T) || rexp_ || !grouped_on) return;
    for (const auto & S : rk_) if (S.pf_layer[il & 1] == il) return;
    if (!grouped_layer_ok(il)) return;
    if ((int) mb_to_.size() != NEXP_) { mb_to_.assign(NEXP_, -1); mb_from_.assign(NEXP_, -1); }
    std::fill(mb_to_.begin(), mb_to_.end(), (int8_t) -1);
    struct miss { int e, q; size_t b; };
    std::vector<miss> ms;
    for (int q = 0; q < R; ++q) {
        rank_state & S = rk_[q];
        const layer_w & L = S.lw[il];
        std::map<int, std::vector<std::pair<int, float>>> by;
        ffn_by_e(S, il, T, ids, wts, by);   // (P100E_FN_TAIL_SKIP drops as the owner's layer_ffn will)
        for (auto & [e, lst] : by) {
            if (L.hot_map[e] >= 0) continue;
            const int hh = L.hhot_map(e), cl = L.cold_map[e];
            if (hh < 0 && cl < 0) continue;   // another rank's expert
            if (cpu_ && cpu_->layer_on && cpu_->rk[q].is_cpu[e]) continue;
            if (lend_ptr(S, il, e)) continue;
            if (S.dpf_layer == il && S.dpf_at.count(e)) continue;
            ms.push_back({e, q, hh >= 0 ? L.hhot_gate.stride : L.cold_gate.stride});
        }
    }
    std::sort(ms.begin(), ms.end(), [](const miss & a, const miss & b) { return a.e < b.e; });
    size_t load[2] = {0, 0};
    int n0[2] = {0, 0}, n1[2] = {0, 0}, moved = 0;
    for (const miss & m : ms) {
        ++n0[m.q];
        const int o = 1 - m.q, to = load[o] < load[m.q] ? o : m.q;
        load[to] += m.b; ++n1[to];
        if (to != m.q) { mb_to_[m.e] = (int8_t) to; mb_from_[m.e] = (int8_t) m.q; ++moved; }
    }
    mb_moved_ += moved; ++mb_layers_;
    mb_max0_ += std::max(n0[0], n0[1]); mb_max1_ += std::max(n1[0], n1[1]);
    if (moved > 0) mb_il_ = il;
}

// the last rank's layer_ffn (or cpu_finish): rank 1's expert rows (GPU + CPU) -> rank 0's S.gout behind its own, one
// merged rowof (every token's rows in ascending expert id, as one rank's combine) -> one combine_rows_k on rank 0, then
// the shared expert. Rank 1's FFN output stays zero; c0_bcast hands it rank 0's sum.
void fn_model::c0_alloc() {   // (at load from vram_prealloc, else on first use)
    if (c0_rowof_) return;
    const size_t NRmax = (size_t) o_.max_t * NEXPU_;
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaMalloc(&c0_rowof_, NRmax * 4)); CK(cudaMalloc(&c0_w_, NRmax * 4));
    CK(cudaMallocHost(&c0_rowof_pin_, NRmax * 4)); CK(cudaMallocHost(&c0_w_pin_, NRmax * 4));
    CK(cudaEventCreateWithFlags(&c0_ev_, cudaEventDisableTiming));
    CK(cudaEventRecord(c0_ev_, rk_[0].s));
}

void fn_model::c0_finish(int il, int T) {
    rank_state & A = rk_[0], & B = rk_[1];
    const int K = NEXPU_;
    const size_t NRmax = (size_t) o_.max_t * K;
    if (!c0_rowof_) c0_alloc();
    CK(cudaSetDevice(A.dev));
    CK(cudaEventSynchronize(c0_ev_));   // the last merge's uploads have read the pinned tables
    const int nA = A.c0_nr, nB = B.c0_nr;
    if ((size_t) (nA + nB) > NRmax || (int) A.c0_e.size() < T * K || (int) B.c0_e.size() < T * K) throw std::runtime_error("fn_model: P100E_FN_COMBINE0: row tables out of range");
    for (int t = 0; t < T; ++t) {
        const int * ea = A.c0_e.data() + (size_t) t * K, * eb = B.c0_e.data() + (size_t) t * K;
        const int32_t * ra = A.rowof_pin + (size_t) t * K, * rb = B.rowof_pin + (size_t) t * K;
        int32_t * o = c0_rowof_pin_ + (size_t) t * K;
        int i = 0, j = 0, k = 0;
        while (k < K) {
            const bool ha = i < K && ea[i] >= 0, hb = j < K && eb[j] >= 0;
            if (!ha && !hb) break;
            if (ha && (!hb || ea[i] < eb[j])) o[k++] = ra[i++];
            else o[k++] = nA + rb[j++];
        }
        for (; k < K; ++k) o[k] = -1;
    }
    if (nA) memcpy(c0_w_pin_, A.hw_pin, (size_t) nA * 4);
    if (nB) memcpy(c0_w_pin_ + nA, B.hw_pin, (size_t) nB * 4);
    if (nB > 0) {
        CK(cudaSetDevice(B.dev)); CK(cudaEventRecord(B.ev, B.s));   // rank 1's rows are computed (and its CPU rows uploaded)
        CK(cudaSetDevice(A.dev)); CK(cudaStreamWaitEvent(A.s, B.ev, 0));
        CK(cudaMemcpyPeerAsync(A.gout + (size_t) nA * E_, A.dev, B.gout, B.dev, (size_t) nB * E_ * 4, A.s));
    }
    if (nA + nB > 0) {
        CK(cudaMemcpyAsync(c0_rowof_, c0_rowof_pin_, (size_t) T * K * 4, cudaMemcpyHostToDevice, A.s));
        CK(cudaMemcpyAsync(c0_w_, c0_w_pin_, (size_t) (nA + nB) * 4, cudaMemcpyHostToDevice, A.s));
        CK(cudaEventRecord(c0_ev_, A.s));
        fnk::combine_rows_k<<<dim3(nb256(E_), T), 256, 0, A.s>>>(A.c0_out, A.gout, c0_rowof_, c0_w_, E_, K);
    }
    ffn_shared(A, 0, il, A.c0_cur, A.c0_out, T);
}

// the FFN's exchange after c0_finish: rank 0's part (the whole sum) -> rank 1's part (one copy, no add)
void fn_model::c0_bcast(int T) {
    rank_state & A = rk_[0], & B = rk_[1];
    const size_t bytes = (size_t) T * E_ * 4;
    CK(cudaSetDevice(A.dev)); CK(cudaEventRecord(A.ev, A.s));
    CK(cudaSetDevice(B.dev)); CK(cudaStreamWaitEvent(B.s, A.ev, 0));
    CK(cudaMemcpyPeerAsync(B.part, B.dev, A.part, A.dev, bytes, B.s));
    CK(cudaEventRecord(B.ev2, B.s));
    CK(cudaSetDevice(A.dev)); CK(cudaStreamWaitEvent(A.s, B.ev2, 0));   // rank 1 has read rank 0's part before it changes
}

// token ids index the mapped embedding table (stage_embed): reject ids outside [0, vocab) before any state changes
static void fn_check_tokens(const std::vector<int32_t> & tokens, int vocab) {
    for (int32_t t : tokens) if (t < 0 || t >= vocab) throw std::runtime_error("fn_model: token id " + std::to_string(t) + " out of range");
}

static int32_t host_argmax(const float * l, int n) { int b = 0; for (int i = 1; i < n; ++i) if (l[i] > l[b]) b = i; return b; }
// P100E_FN_DRAFT_VOCAB_CHECK=1 (debug): drafts checked against the full head: [0] drafts, [1] same pick, [2] the full
// head's pick inside the subset (printed by generate_mtp)
static long long g_dh_check[3] = {0, 0, 0};
static bool dh_check_on() { static const bool on = getenv("P100E_FN_DRAFT_VOCAB_CHECK") && atoi(getenv("P100E_FN_DRAFT_VOCAB_CHECK")) != 0; return on; }
// P100E_FN_MTP_STATS=1 (debug): generate_mtp prints one 'mtpdbg' line per verify step (accepted
// count; per draft: its probability under the full draft head, whether the full head picks the same token; at
// the first miss: the rank of the trunk's token in the draft's full-head logits and whether it is in the cut set)
static bool mtp_stats_on() { static const bool on = getenv("P100E_FN_MTP_STATS") && atoi(getenv("P100E_FN_MTP_STATS")) != 0; return on; }
struct mtp_dbg_row { int32_t full_top1 = -1; float p_draft = 0, p_top1 = 0; std::vector<float> l; };
static mtp_dbg_row mtp_dbg_take(std::vector<float> & l, int32_t draft) {
    mtp_dbg_row r;
    if (l.empty()) return r;
    int32_t b = 0; for (int i = 1; i < (int) l.size(); ++i) if (l[i] > l[b]) b = i;
    double z = 0; const float m = l[b];
    for (float v : l) z += std::exp((double) v - m);
    r.full_top1 = b; r.p_top1 = (float) (1.0 / z); r.p_draft = (float) (std::exp((double) l[draft] - m) / z);
    r.l.swap(l);
    return r;
}
static int mtp_dbg_rank(const std::vector<float> & l, int32_t t) {   // 1 = top
    if (l.empty() || t < 0 || t >= (int) l.size()) return -1;
    int r = 1; const float v = l[t];
    for (int i = 0; i < (int) l.size(); ++i) if (l[i] > v || (l[i] == v && i < t)) ++r;
    return r;
}

bool fn_model::gpu_argmax_on() const {
    // default on (same ids, no 1 MB logit copy per pick); =0 turns it off
    static const bool on = (!getenv("P100E_FN_GPU_ARGMAX") || atoi(getenv("P100E_FN_GPU_ARGMAX")) != 0) &&
                           !(getenv("P100E_FN_RUN_HASH") && atoi(getenv("P100E_FN_RUN_HASH")) != 0);
    return on && !dump_;
}

// rank 0's argmax scratch (load() calls it when P100E_FN_GPU_ARGMAX is set: cudaMallocHost can take tens of ms, keep
// it out of the first decode step)
void fn_model::argmax_alloc() {
    if (am_out_) return;
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaMalloc(&am_pm_, (size_t) FN_MAX_LOGITS * fnk::AMAX_NB * 4)); CK(cudaMalloc(&am_pi_, (size_t) FN_MAX_LOGITS * fnk::AMAX_NB * 4));
    CK(cudaMalloc(&am_out_, (size_t) FN_MAX_LOGITS * 4)); CK(cudaMallocHost(&am_h_, (size_t) FN_MAX_LOGITS * 4));
    CK(cudaMalloc(&am_p_, 4)); CK(cudaMallocHost(&am_ph_, 4));
}

void fn_model::argmax_launch(const float * l, int rows, int n) {
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    if (rows < 1 || rows > FN_MAX_LOGITS) throw std::runtime_error("fn_model: argmax rows out of range");
    argmax_alloc();
    const int chunk = (n + fnk::AMAX_NB - 1) / fnk::AMAX_NB;
    fnk::amax_part_k<<<dim3(fnk::AMAX_NB, rows), 256, 0, S.s>>>(l, n, chunk, am_pm_, am_pi_);
    fnk::amax_final_k<<<rows, 32, 0, S.s>>>(am_pm_, am_pi_, fnk::AMAX_NB, am_out_);
    CK(cudaMemcpyAsync(am_h_, am_out_, (size_t) rows * 4, cudaMemcpyDeviceToHost, S.s));
}

std::vector<float> fn_model::forward_n(const std::vector<int32_t> & tokens, int n_logits, std::vector<int32_t> * greedy) {
    const int T = (int) tokens.size();
    if (T < 1 || T > o_.max_t) throw std::runtime_error("fn_model: 1..max_t tokens per forward");
    fn_check_tokens(tokens, VOCAB_);
    if (seq().n_past + T > o_.n_ctx) throw std::runtime_error("fn_model: context full");
    seq().snap0 = 0;   // solo forward always writes shared rollback snapshots from row 0
    seq().df2_row0 = 0;
    const int R = (int) rk_.size();
    dumped_.clear();
    static const bool time_env = getenv("P100E_FN_TIME") && atoi(getenv("P100E_FN_TIME")) != 0;
    time_on_ = time_env;
    if (time_on_) tm_start();
    // positions (cell index + rotary t/h/w) and embedding -> hc_init on every rank. Pipe driver (node 1): the command
    // goes out first (node 0 starts at once), the residual rows of node 0's last layer come back into S.res.
    lag_window();   // P100E_FN_ADAPT_LAG: a window
    if (adapt_async_ || adapt_q4_) promo_finalize();   // landed promotions join the maps before this forward routes
    if (pipe() && !pipe_worker()) pipe_cmd(1, tokens);
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        stage_pos(S, seq().n_past, T);
        if (has_embed()) {
            stage_embed(S, tokens, seq().n_past);
            fnk::hc_init_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.cur, S.res, E_, HC_);
        }
    }
    for (int i = 0; i < T; ++i) for (int s = 0; s < 3; ++s) seq().rp[s][(size_t) seq().n_past + i] = rot(seq().n_past + i, s);   // the rows' rotary positions
    if (has_embed()) grab("model.input_embed", -1, 0, rk_[0].cur, (int64_t) T * E_);
    std::vector<int> ids; std::vector<float> wts;
    const bool prefetch = o_.prefetch_min_t > 0 && T >= o_.prefetch_min_t && rk_[0].pf[0];
    if (prefetch) cpu_pf_set(T, T, 1);   // P100E_FN_CPU_PREFILL: each arena fill serves this chunk
    if (prefetch) for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); prefetch_layer(S, lb_); }
    else if (lend_ && T <= vr_) lend_fill();   // P100E_FN_LEND: decode / verify: landed lent slots join, refill after a reclaim
    if (has_spec_rollback() && T <= vr_ && PLE_LAYER_ >= 0 && owns(PLE_LAYER_))   // a verify batch may be rolled back: keep the PLE history
        for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); CK(cudaMemcpyAsync(S.sq[cur_].ple_snap, S.sq[cur_].ple_hist, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s)); }
    if (pipe() && !has_embed()) pipe_recv_rows(T);   // blocks for node 0's rows (its layers run meanwhile)
    if (time_on_) tm_mark("embed");
    for (int il = lb_; il < le_; ++il) run_layer(il, T, tokens, prefetch, ids, wts);
    std::vector<float> logits;
    if (!has_head()) {   // pipe worker: rank 0's wide residual rows -> node 1 (every rank holds the same bits)
        pipe_send_rows(T);
    } else {
    if (mtp_il_ >= 0)   // h_nextn: the wide residual of every row, the draft block's input at the next position
        for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); CK(cudaMemcpyAsync(S.sq[cur_].hn, S.res, (size_t) T * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s)); }
    // output mixer + LM head on rank 0 (the last n_logits rows)
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    hc_mix(S, S.output_hc_norm, S.output_hc_down, S.output_hc_up, nullptr, S.cur, nullptr, T);
    grab("result_norm", -1, 0, S.cur, (int64_t) T * E_);
    const int n = std::min({std::max(n_logits, 1), T, FN_MAX_LOGITS});
    const float * last = S.cur + (size_t) (T - n) * E_;
    mv(S, S.output, last, S.logits, n);
    if (greedy && gpu_argmax_on()) {   // P100E_FN_GPU_ARGMAX: the n greedy ids only, no logits back
        argmax_launch(S.logits, n, VOCAB_);
        sync_all();
        greedy->assign(am_h_, am_h_ + n);
    } else {
    logits.resize((size_t) n * VOCAB_);
    CK(cudaMemcpyAsync(logits.data(), S.logits, logits.size() * 4, cudaMemcpyDeviceToHost, S.s));
    sync_all();
    if (greedy) { greedy->resize(n); for (int i = 0; i < n; ++i) (*greedy)[i] = host_argmax(logits.data() + (size_t) i * VOCAB_, VOCAB_); }
    }
    }
    if (time_on_) {
        tm_mark("head");
        tm_flush();
        double tot = 0; for (auto & kv : tm_) tot += kv.second;
        printf("fn time T=%d: total %.0f ms:", T, tot);
        for (auto & kv : tm_) printf(" %s %.0f", kv.first.c_str(), kv.second);
        printf("\n"); fflush(stdout);
        time_on_ = false;
    }
    hc_prof_flush();
    qp_flush();
    if (dump_) dumped_["result_output"] = logits;
    for (int i = 0; i < T; ++i) seq().toks.push_back(tokens[i]);
    seq().n_past += T;
    since_adapt_ += T;
    if (o_.adapt && (T >= o_.prefetch_min_t || since_adapt_ >= o_.adapt_every)) adapt(T >= o_.prefetch_min_t);
    return logits;
}

// ---- batched multi-sequence forwards (docs/FN_MULTICHAT.md pieces 4 + 6, fn_model.h forward_batch / mtp_batch) ----
// Exactness: every shared kernel is row-wise (norms, mixers, rope, routing, the MoE's per-column grouped GEMV and per-row
// combine, the allreduce add) or a T <= 8 GEMV, whose rows have the bits of a T = 1 call; above 8 rows gemm_pk runs 8-row
// slabs (slab_), the fold GEMM is never used (bat_). The per-sequence parts get the launches of the sequence's solo run.
void fn_model::batch_alloc() {
    if (!bam_out_) {
        CK(cudaSetDevice(rk_[0].dev));
        const size_t n = MC_ROWS_MAX;
        CK(cudaMalloc(&bam_pm_, n * fnk::AMAX_NB * 4)); CK(cudaMalloc(&bam_pi_, n * fnk::AMAX_NB * 4));
        CK(cudaMalloc(&bam_out_, n * 4)); CK(cudaMallocHost(&bam_h_, n * 4));
        CK(cudaMalloc(&bam_p_, n * 4)); CK(cudaMallocHost(&bam_ph_, n * 4));
    }
    if (!rk_.empty() && !rk_[0].gdn_desc_d) {
        const size_t off_seqs = 16;
        const size_t off_cptr = off_seqs + (size_t) fast::GDN_NSEQ_CAP * 4 * sizeof(int32_t);
        const size_t ptbl = (size_t) NL_ * fast::GDN_NSEQ_CAP * sizeof(float *);
        const size_t off_sptr = off_cptr + ptbl;
        const size_t off_csnp = off_sptr + ptbl;
        const size_t off_ssnp = off_csnp + ptbl;
        const size_t bytes = off_ssnp + ptbl;
        for (auto & S : rk_) {
            CK(cudaSetDevice(S.dev));
            S.gdn_off_seqs = off_seqs; S.gdn_off_cptr = off_cptr; S.gdn_off_sptr = off_sptr;
            S.gdn_off_csnp = off_csnp; S.gdn_off_ssnp = off_ssnp; S.gdn_desc_bytes = bytes;
            CK(cudaMalloc(&S.gdn_desc_d, bytes));
            CK(cudaMallocHost((void **) &S.gdn_desc_h, bytes));
        }
    }
}

void fn_model::stage_gdn_desc() {
    if (bs_.empty() || bs_.size() > (size_t) fast::GDN_NSEQ_CAP || rk_.empty() || !rk_[0].gdn_desc_d) return;
    const int nseq = (int) bs_.size();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        memset(S.gdn_desc_h, 0, S.gdn_desc_bytes);
        *reinterpret_cast<int32_t *>(S.gdn_desc_h) = nseq;
        int32_t * seqs = reinterpret_cast<int32_t *>(S.gdn_desc_h + S.gdn_off_seqs);
        for (int i = 0; i < nseq; ++i) {
            seqs[i * 4 + 0] = bs_[(size_t) i].row0;
            seqs[i * 4 + 1] = bs_[(size_t) i].T;
            seqs[i * 4 + 2] = bs_[(size_t) i].slot;
            seqs[i * 4 + 3] = 0;
        }
        float ** cptr = reinterpret_cast<float **>(S.gdn_desc_h + S.gdn_off_cptr);
        float ** sptr = reinterpret_cast<float **>(S.gdn_desc_h + S.gdn_off_sptr);
        float ** csnp = reinterpret_cast<float **>(S.gdn_desc_h + S.gdn_off_csnp);
        float ** ssnp = reinterpret_cast<float **>(S.gdn_desc_h + S.gdn_off_ssnp);
        for (int il = lb_; il < le_; ++il) {
            if (S.lw[(size_t) il].attn) continue;
            const size_t loff = (size_t) il * fast::GDN_NSEQ_CAP;
            const size_t csz = (size_t) S.CONVr * 3, ssz = (size_t) S.HVr * DK_ * DV_;
            for (int i = 0; i < nseq; ++i) {
                const int sl = bs_[(size_t) i].slot;
                const int qi = bs_[(size_t) i].T;
                const fn_seq_dev & D = S.sq[(size_t) sl];
                cptr[loff + (size_t) i] = D.conv_state[(size_t) il];
                sptr[loff + (size_t) i] = D.ssm_state[(size_t) il];
                if (snap_shared_cap_ > 0) {
                    const bool snap = S.sq[0].ssm_snap[(size_t) il] && qi >= 2 && qi <= vr_;
                    const size_t sn0 = (size_t) sq_[(size_t) sl].snap0;
                    csnp[loff + (size_t) i] = snap ? (S.sq[0].conv_snap[(size_t) il] + sn0 * csz) : nullptr;
                    ssnp[loff + (size_t) i] = snap ? (S.sq[0].ssm_snap[(size_t) il] + sn0 * ssz) : nullptr;
                } else {
                    const bool snap = D.ssm_snap[(size_t) il] && qi >= 2 && qi <= vr_;
                    csnp[loff + (size_t) i] = snap ? D.conv_snap[(size_t) il] : nullptr;
                    ssnp[loff + (size_t) i] = snap ? D.ssm_snap[(size_t) il] : nullptr;
                }
            }
        }
        CK(cudaMemcpyAsync(S.gdn_desc_d, S.gdn_desc_h, S.gdn_desc_bytes, cudaMemcpyHostToDevice, S.s));
    }
}

void fn_model::gdn_core_batch(rank_state & S, int il, int T, void * qbuf) {
    static const bool gdn_ref = getenv("P100E_FN_GDN_REF") && atoi(getenv("P100E_FN_GDN_REF")) != 0;
    if (!gdn_ref && S.gdn_desc_d && !bs_.empty() && bs_.size() <= (size_t) fast::GDN_NSEQ_CAP && bmaxT_ <= 8) {
        layer_w & L = S.lw[il];
        fast::GdnWeights w; w.conv_w = L.ssm_conv1d; w.dt_bias = L.ssm_dt; w.ssm_a = L.ssm_a; w.norm_w = L.ssm_norm; w.gate = 1;
        fast::gdn_multi m;
        m.hdr = reinterpret_cast<const int32_t *>(S.gdn_desc_d);
        m.seqs = reinterpret_cast<const int32_t *>(S.gdn_desc_d + S.gdn_off_seqs);
        m.nseq = (int) bs_.size();
        m.Ttot = T;
        m.maxT = bmaxT_ <= 3 ? 3 : vr_;
        m.nseq_dev = true;
        const size_t loff = (size_t) il * fast::GDN_NSEQ_CAP;
        m.conv_ptr = reinterpret_cast<float **>(S.gdn_desc_d + S.gdn_off_cptr) + loff;
        m.ssm_ptr  = reinterpret_cast<float **>(S.gdn_desc_d + S.gdn_off_sptr) + loff;
        if (has_spec_rollback()) {
            m.conv_snap_ptr = reinterpret_cast<float **>(S.gdn_desc_d + S.gdn_off_csnp) + loff;
            m.ssm_snap_ptr  = reinterpret_cast<float **>(S.gdn_desc_d + S.gdn_off_ssnp) + loff;
        }
        fast::gdn_layer_multi(S.a, S.e, S.d, S.b, w, m, S.c, S.e, S.d, S.g, S.HKr, S.HVr, DK_, eps_, S.s, T <= 8 ? qbuf : nullptr);
        return;
    }
    for (const brow & q : bs_) { cur_ = q.slot; gdn_core(S, il, q.T, q.row0, nullptr); }
}

std::string fn_model::batch_refusal(const std::vector<batch_in> & b) const {
    if (b.empty()) return "no sequences";
    if (pipe()) return "not in pipe mode";
    if (rexp_) return "not with the remote expert tier";
    if (dump_) return "not with the activation dump";
    std::vector<char> seen(sq_.size(), 0);
    int tot = 0, tot_snaps = 0;
    for (const batch_in & x : b) {
        if (x.slot < 0 || x.slot >= (int) sq_.size()) return "slot " + std::to_string(x.slot) + " out of range";
        if (seen[(size_t) x.slot]++) return "slot " + std::to_string(x.slot) + " twice";
        const int T = (int) x.tokens.size();
        if (T < 1 || T > vr_) return "1.." + std::to_string(vr_) + " rows per sequence (verify rows)";
        const fn_seq & q = sq_[(size_t) x.slot];
        if (q.mm) return "staged image rows on slot " + std::to_string(x.slot);
        if (q.n_past + T > o_.n_ctx) return "context full on slot " + std::to_string(x.slot);
        tot += T;
        if (T >= 2) tot_snaps += T - 1;
    }
    if (tot > MC_ROWS_MAX || tot > o_.max_t) return std::to_string(tot) + " rows (at most " + std::to_string(std::min(MC_ROWS_MAX, o_.max_t)) + ")";
    if (snap_shared_cap_ > 0 && tot_snaps > snap_shared_cap_)
        return std::to_string(tot_snaps) + " rollback snapshots exceed shared pool cap " + std::to_string(snap_shared_cap_);
    return "";
}

// run_layer over the batch's T rows: when seg_batch_on(T), captures and replays segment CUDA graphs (piece 5)
// using fast::gdn_layer_multi (device-nseq fixed grid + staged pointer tables) and P2P flag allreduce in-graph;
// attention core (part 2 + rope), PLE, and FFN stay eager.
void fn_model::run_layer_batch(int il, int T, const std::vector<int32_t> & tokens, std::vector<int> & ids, std::vector<float> & wts) {
    const int R = (int) rk_.size();
    if (seg_batch_on(T)) {
        const bool split = rk_[0].Hr != H_, route_g = gpu_route();
        const bool fl = ar_flag_on(il, T);
        const int gdn_ex = bmaxT_ > 3 ? 1 : 0;
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            if (il == PLE_LAYER_) ple_batch(S, il, tokens);
            seg_run_batch(S, il, 0, T, L.attn ? (bany_mm_ ? 1 : 0) : gdn_ex, [&] {
                hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
                if (r == 0) df2_tap_capture(S, il, T);
                if (L.attn) {
                    attn_batch_part1(S, il, T);
                } else {
                    const bool pq = T <= 8 && (can_preq(L.attn_qkv, T) || can_preq(L.attn_gate, T) || can_preq(L.ssm_beta, T) || can_preq(L.ssm_alpha, T));
                    if (pq) fast::matvec_quantize(S.cur, E_, T, S.mv_scratch, S.s);
                    if (T <= 8 && L.gdn_qkvg.d) {
                        const fast::mv_out parts[2] = {{S.a, L.attn_qkv.pk.n_out}, {S.b, L.attn_gate.pk.n_out}};
                        fast::matvec_prequantized_parts(L.gdn_qkvg.pk, S.cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
                    } else {
                        mv_preq(S, L.attn_qkv, S.cur, pq ? S.mv_scratch : nullptr, S.a, T);
                        mv_preq(S, L.attn_gate, S.cur, pq ? S.mv_scratch : nullptr, S.b, T);
                    }
                    if (T <= 8 && L.gdn_ba.d) {
                        const fast::mv_out parts[2] = {{S.d, L.ssm_beta.pk.n_out}, {S.e, L.ssm_alpha.pk.n_out}};
                        fast::matvec_prequantized_parts(L.gdn_ba.pk, S.cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
                    } else {
                        mv_preq(S, L.ssm_beta, S.cur, pq ? S.mv_scratch : nullptr, S.d, T);
                        mv_preq(S, L.ssm_alpha, S.cur, pq ? S.mv_scratch : nullptr, S.e, T);
                    }
                    static const bool gdn_ref = getenv("P100E_FN_GDN_REF") && atoi(getenv("P100E_FN_GDN_REF")) != 0;
                    const bool oq = !gdn_ref && S.gdn_desc_d && !bs_.empty() && bs_.size() <= (size_t) fast::GDN_NSEQ_CAP && bmaxT_ <= 8 && can_preq(L.ssm_out, T);
                    gdn_core_batch(S, il, T, oq ? S.mv_scratch : nullptr);
                    mv_preq(S, L.ssm_out, S.g, oq ? S.mv_scratch : nullptr, S.part, T);
                    if (fl && split) ar_pub(S, r, T);
                }
            });
            if (L.attn) {
                attn_batch_part2(S, il);
                seg_run_batch(S, il, 1, T, 0, [&] {
                    layer_attn(S, il, S.cur, S.part, T, 3);
                    if (fl && split) ar_pub(S, r, T);
                });
            }
#ifdef _WIN32
            if (fl) (void) cudaStreamQuery(S.s);
#endif
        }
        if (split && !fl) allreduce(T, false);
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            seg_run_batch(S, il, 2, T, 0, [&] {
                if (split) { if (fl) ar_wait(S, r, T); else k::add(S.part, S.peer, (int64_t) T * E_, S.s); }
                hc_combine(S, S.part, S.inject, T);
                hc_mix(S, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, S.cur, S.inject, T);
                if (r == 0 && route_g) {
                    mv(S, L.router, S.cur, S.router_out, T);
                    route_launch(T, S.router_out, S.route_ids, S.route_wts, NEXPU_, exp_scale_, S.s);
                    CK(cudaMemcpyAsync(S.route_ids_pin, S.route_ids, (size_t) T * NEXPU_ * 4, cudaMemcpyDeviceToHost, S.s));
                    CK(cudaMemcpyAsync(S.route_wts_pin, S.route_wts, (size_t) T * NEXPU_ * 4, cudaMemcpyDeviceToHost, S.s));
                }
            });
        }
        route(il, T, ids, wts, route_g);
        dispatch_ffn(il, T, ids, wts);
        if (dpf_k_ > 0) {
            for (auto & S : rk_) if (S.dpf_layer == il) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(S.dpf_free[il & 1], S.s)); S.dpf_layer = -1; S.dpf_at.clear(); }
            if (dpf_pred_) { dpf_pred_ = false; dpf_issue(il + 1, T); }
        }
        {
            static const bool os_on = getenv("P100E_FN_OWNER_STATS") && atoi(getenv("P100E_FN_OWNER_STATS")) != 0;
            if (os_on || owner_heat_ || mb_on_ || combine0_) {
                int mx = 0;
                for (auto & S : rk_) { mx = std::max(mx, S.st_n); os_sum_ += S.st_n; os_rows_ += S.st_rows; os_res_ += S.st_res; S.st_n = S.st_rows = S.st_res = 0; }
                os_max_ += mx; ++os_layers_;
            }
        }
        const bool c0 = c0_layer_;
        if (c0) { c0_bcast(T); c0_layer_ = false; }
        else if (fl) {
            for (int r = 0; r < R; ++r) {
                CK(cudaSetDevice(rk_[r].dev)); ar_pub(rk_[r], r, T);
#ifdef _WIN32
                (void) cudaStreamQuery(rk_[r].s);
#endif
            }
        } else allreduce(T, false);
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            seg_run_batch(S, il, 3, T, c0 ? 1 : 0, [&] {
                if (!c0 && R > 1) { if (fl) ar_wait(S, r, T); else k::add(S.part, S.peer, (int64_t) T * E_, S.s); }
                hc_combine(S, S.part, S.inject, T);
            });
        }
        return;
    }
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        if (il == PLE_LAYER_) ple_batch(S, il, tokens);
        hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
        if (r == 0) df2_tap_capture(S, il, T);
        if (L.attn) attn_batch(S, il, T);
        else {
            const bool pq = T <= 8 && (can_preq(L.attn_qkv, T) || can_preq(L.attn_gate, T) || can_preq(L.ssm_beta, T) || can_preq(L.ssm_alpha, T));
            if (pq) fast::matvec_quantize(S.cur, E_, T, S.mv_scratch, S.s);
            if (T <= 8 && L.gdn_qkvg.d) {
                const fast::mv_out parts[2] = {{S.a, L.attn_qkv.pk.n_out}, {S.b, L.attn_gate.pk.n_out}};
                fast::matvec_prequantized_parts(L.gdn_qkvg.pk, S.cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
            } else {
                mv_preq(S, L.attn_qkv, S.cur, pq ? S.mv_scratch : nullptr, S.a, T);  // [T][CONV_C]
                mv_preq(S, L.attn_gate, S.cur, pq ? S.mv_scratch : nullptr, S.b, T); // z [T][HV*DV]
            }
            if (T <= 8 && L.gdn_ba.d) {
                const fast::mv_out parts[2] = {{S.d, L.ssm_beta.pk.n_out}, {S.e, L.ssm_alpha.pk.n_out}};
                fast::matvec_prequantized_parts(L.gdn_ba.pk, S.cur, pq ? S.mv_scratch : nullptr, parts, 2, T, S.s);
            } else {
                mv_preq(S, L.ssm_beta, S.cur, pq ? S.mv_scratch : nullptr, S.d, T);  // [T][HV]
                mv_preq(S, L.ssm_alpha, S.cur, pq ? S.mv_scratch : nullptr, S.e, T); // [T][HV]
            }
            static const bool gdn_ref = getenv("P100E_FN_GDN_REF") && atoi(getenv("P100E_FN_GDN_REF")) != 0;
            const bool oq = !gdn_ref && S.gdn_desc_d && !bs_.empty() && bs_.size() <= (size_t) fast::GDN_NSEQ_CAP && bmaxT_ <= 8 && can_preq(L.ssm_out, T);
            gdn_core_batch(S, il, T, oq ? S.mv_scratch : nullptr);
            mv_preq(S, L.ssm_out, S.g, oq ? S.mv_scratch : nullptr, S.part, T);
        }
    }
    if (rk_[0].Hr != H_) allreduce(T);
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        hc_combine(S, S.part, S.inject, T);
        hc_mix(S, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, S.cur, S.inject, T);
    }
    route(il, T, ids, wts);
    dispatch_ffn(il, T, ids, wts);
    if (dpf_k_ > 0) {
        for (auto & S : rk_) if (S.dpf_layer == il) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(S.dpf_free[il & 1], S.s)); S.dpf_layer = -1; S.dpf_at.clear(); }
        if (dpf_pred_) { dpf_pred_ = false; dpf_issue(il + 1, T); }
    }
    {
        static const bool os_on = getenv("P100E_FN_OWNER_STATS") && atoi(getenv("P100E_FN_OWNER_STATS")) != 0;
        if (os_on || owner_heat_ || mb_on_ || combine0_) {
            int mx = 0;
            for (auto & S : rk_) { mx = std::max(mx, S.st_n); os_sum_ += S.st_n; os_rows_ += S.st_rows; os_res_ += S.st_res; S.st_n = S.st_rows = S.st_res = 0; }
            os_max_ += mx; ++os_layers_;
        }
    }
    if (c0_layer_) { c0_bcast(T); c0_layer_ = false; }
    else allreduce(T);
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        hc_combine(S, S.part, S.inject, T);
    }
}

// attention layer of a batch: projections / norms / output projection over every row, rope + the attention core per
// sequence (layer_attn part 2 on its rows: its KV cells, indexer keys, n_past)
void fn_model::attn_batch_part1(rank_state & S, int il, int T) {
    layer_w & L = S.lw[il];
    const bool pq = T <= 8 && (can_preq(L.attn_q, T) || can_preq(L.attn_k, T) || can_preq(L.attn_v, T));
    if (pq) fast::matvec_quantize(S.cur, E_, T, S.mv_scratch, S.s);
    mv_preq(S, L.attn_q, S.cur, pq ? S.mv_scratch : nullptr, S.a, T);
    k::split_q_gate(S.a, S.c, S.d, T, S.Hr, HD_, S.s);
    k::rmsnorm(S.c, L.attn_q_norm, S.c, (int64_t) T * S.Hr, HD_, eps_, S.s);
    mv_preq(S, L.attn_k, S.cur, pq ? S.mv_scratch : nullptr, S.e, T);
    k::rmsnorm(S.e, L.attn_k_norm, S.e, (int64_t) T * S.HKVr, HD_, eps_, S.s);
    mv_preq(S, L.attn_v, S.cur, pq ? S.mv_scratch : nullptr, S.g, T);
    if (!bany_mm_) {
        k::rope_neox(S.c, S.rpos, T, S.Hr, HD_, NROT_, rope_base_, S.s);
        k::rope_neox(S.e, S.rpos, T, S.HKVr, HD_, NROT_, rope_base_, S.s);
    }
}
void fn_model::attn_batch_part2(rank_state & S, int il) {
    for (const brow & q : bs_) {
        cur_ = q.slot; brow0_ = q.row0;
        if (bany_mm_) {
            rope_rows(S, S.c + (size_t) q.row0 * S.Hr * HD_, q.T, S.Hr, HD_);
            rope_rows(S, S.e + (size_t) q.row0 * S.HKVr * HD_, q.T, S.HKVr, HD_);
        }
        layer_attn(S, il, S.cur + (size_t) q.row0 * E_, nullptr, q.T, 2);
    }
    brow0_ = 0;
}
void fn_model::attn_batch(rank_state & S, int il, int T) {
    attn_batch_part1(S, il, T);
    attn_batch_part2(S, il);
    layer_attn(S, il, S.cur, S.part, T, 3);
}

// ple() of a batch: n-gram rows per sequence (its history), the table rows / matvecs / gates over every row, then the
// conv per sequence over its own history (ple_hist of its slot)
void fn_model::ple_batch(rank_state & S, int il, const std::vector<int32_t> & tokens) {
    const int T = (int) tokens.size();
    layer_w & L = S.lw[il];
    const gguf_tensor * tab = g_.find("per_layer_token_embd.weight");
    if (!tab) throw std::runtime_error("fn_model: missing per_layer_token_embd.weight");
    const size_t rb = tensor_nbytes(tab->type, tab->ne) / (size_t) tab->ne[1];
    std::vector<int64_t> rowid, part;
    for (const brow & q : bs_) {
        cur_ = q.slot;
        ple_rowids(std::vector<int32_t>(tokens.begin() + q.row0, tokens.begin() + q.row0 + q.T), seq().n_past, part);
        rowid.insert(rowid.end(), part.begin(), part.end());
    }
    {
        static const bool pf_on = !getenv("P100E_FN_PLE_PREFETCH") || atoi(getenv("P100E_FN_PLE_PREFETCH")) != 0;
#ifdef _WIN32
        if (pf_on) ple_willneed(tab->data, rowid.data(), rowid.size(), rb);
#else
        if (pf_on && ple_async_on()) ple_willneed(tab->data, rowid.data(), rowid.size(), rb);
#endif
    }
    // the rows go through the rank's pinned bounce when they fit: cudaMemcpyAsync off a pageable std::vector stages them
    // on the host first and returns only when they have landed, so the copy is a host stall. With several slots the
    // gather runs through the rank's pinned ple_pin (load(): n_seq > 1 only) with NO stream sync: one forward thread,
    // and the previous forward's qstage copy has landed by the time its forward ended (forward_batch / mtp_batch end
    // with sync_all), so the host may rewrite ple_pin as soon as the next forward reaches ple_batch. hbounce stays as
    // before (synchronized: shared with h2d / the expert loads).
    std::vector<uint8_t> rows;
    const uint8_t * src = nullptr;
    const bool pin = S.ple_pin && rowid.size() * rb <= S.ple_pin_bytes;
    if (pin) {
        for (size_t k = 0; k < rowid.size(); ++k) memcpy(S.ple_pin + k * rb, tab->data + (size_t) rowid[k] * rb, rb);
        src = (const uint8_t *) S.ple_pin;
    } else if (S.hbounce && rowid.size() * rb <= HBOUNCE_) {
        for (size_t k = 0; k < rowid.size(); ++k) memcpy(S.hbounce + k * rb, tab->data + (size_t) rowid[k] * rb, rb);
        src = (const uint8_t *) S.hbounce;
    } else {
        rows.resize(rowid.size() * rb);
        for (size_t k = 0; k < rowid.size(); ++k) memcpy(rows.data() + k * rb, tab->data + (size_t) rowid[k] * rb, rb);
        src = rows.data();
    }
    CK(cudaMemcpyAsync(S.qstage, src, rowid.size() * rb, cudaMemcpyHostToDevice, S.s));
    if (src == (const uint8_t *) S.hbounce) CK(cudaStreamSynchronize(S.s));
    dequant_f32(tab->type, S.qstage, S.ple_emb, (int64_t) T * E_, S.s);
    mv(S, L.ple_key, S.ple_emb, S.a, T);
    mv(S, L.ple_value, S.ple_emb, S.b, T);
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.a, L.ple_norm_key, S.a, E_, HC_, eps_);
    fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.res, L.ple_norm_query, S.xn, E_, HC_, eps_);
    fnk::ple_gate_k<<<dim3(HC_, T), 1024, 0, S.s>>>(S.a, S.xn, S.inject, E_);
    fnk::ple_gated_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.b, S.inject, S.c, E_, HC_);
    for (const brow & q : bs_) {
        float * xall = S.sq[(size_t) q.slot].ple_hist;
        const size_t o = (size_t) q.row0 * HCDIM_;
        fnk::rmsnorm_rows_k<<<(unsigned) (q.T * HC_), nthreads_for(E_), 0, S.s>>>(S.c + o, L.ple_norm_conv, xall + (size_t) PLE_HIST_ * HCDIM_, E_, HC_, eps_);
        fnk::ple_conv_k<<<dim3(nb256(HCDIM_), q.T), 256, 0, S.s>>>(xall, L.ple_conv1d, S.c + o, S.res + o, HCDIM_, PLE_HIST_, PLE_KERN_, PLE_NGRAM_, q.T);
        CK(cudaMemcpyAsync(S.b, xall + (size_t) q.T * HCDIM_, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        CK(cudaMemcpyAsync(xall, S.b, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
}

namespace {
// restores the batch flags and the caller's slot when a batched forward ends (also on an exception)
struct batch_scope {
    bool & bat; bool & slab; bool & bany_mm; int & brow0; int & bmaxT; int & cur; const int saved;
    ~batch_scope() { bat = false; slab = false; bany_mm = false; brow0 = 0; bmaxT = 0; cur = saved; }
};
}

std::vector<std::vector<float>> fn_model::forward_batch(const std::vector<batch_in> & b, std::vector<std::vector<int32_t>> * greedy) {
    const std::string why = batch_refusal(b);
    if (!why.empty()) throw std::runtime_error("fn_model: forward_batch: " + why);
    for (const batch_in & x : b) fn_check_tokens(x.tokens, VOCAB_);
    const int saved = cur_;
    if (b.size() == 1) {   // one sequence: today's forward_n on its slot (graphs as configured)
        batch_scope sc{bat_, slab_, bany_mm_, brow0_, bmaxT_, cur_, saved};
        cur_ = b[0].slot;
        sq_[(size_t) b[0].slot].snap0 = 0;
        std::vector<std::vector<float>> out(1);
        std::vector<int32_t> g;
        out[0] = forward_n(b[0].tokens, b[0].n_logits, greedy ? &g : nullptr);
        if (greedy) greedy->assign(1, std::move(g));
        return out;
    }
    batch_alloc();
    bs_.clear();
    std::vector<int32_t> tokens;
    int T = 0, mxT = 0, sn = 0;
    bool any_mm = false;
    for (const batch_in & x : b) {
        const int qi = (int) x.tokens.size();
        bs_.push_back({x.slot, T, qi});
        sq_[(size_t) x.slot].df2_row0 = T;
        tokens.insert(tokens.end(), x.tokens.begin(), x.tokens.end());
        T += qi;
        mxT = std::max(mxT, qi);
        sq_[(size_t) x.slot].snap0 = sn;
        if (qi >= 2) sn += qi - 1;
        if (sq_[(size_t) x.slot].mm_seen) any_mm = true;
    }
    batch_scope sc{bat_, slab_, bany_mm_, brow0_, bmaxT_, cur_, saved};
    bat_ = true; slab_ = mc_exact(); bany_mm_ = any_mm; bmaxT_ = mxT;
    stage_gdn_desc();
    dumped_.clear();
    time_on_ = false;
    lag_window();
    if (adapt_async_ || adapt_q4_) promo_finalize();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        for (const brow & q : bs_) { cur_ = q.slot; stage_pos(S, seq().n_past, q.T, q.row0); }
        stage_embed(S, tokens, 0);   // (no staged image rows: batch_refusal)
        fnk::hc_init_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.cur, S.res, E_, HC_);
    }
    for (const brow & q : bs_) {
        cur_ = q.slot;
        for (int i = 0; i < q.T; ++i) for (int s = 0; s < 3; ++s) seq().rp[s][(size_t) seq().n_past + i] = rot(seq().n_past + i, s);
    }
    std::vector<int> ids; std::vector<float> wts;
    if (lend_) lend_fill();
    if (has_spec_rollback() && PLE_LAYER_ >= 0 && owns(PLE_LAYER_))   // every sequence's rows may be rolled back
        for (auto & S : rk_) {
            CK(cudaSetDevice(S.dev));
            for (const brow & q : bs_) CK(cudaMemcpyAsync(S.sq[(size_t) q.slot].ple_snap, S.sq[(size_t) q.slot].ple_hist, (size_t) PLE_HIST_ * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        }
    for (int il = lb_; il < le_; ++il) run_layer_batch(il, T, tokens, ids, wts);
    if (mtp_il_ >= 0)   // each sequence's hn rows (its next draft's h input)
        for (auto & S : rk_) {
            CK(cudaSetDevice(S.dev));
            for (const brow & q : bs_) CK(cudaMemcpyAsync(S.sq[(size_t) q.slot].hn, S.res + (size_t) q.row0 * HCDIM_, (size_t) q.T * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        }
    // output mixer + LM head on rank 0 over every row (slabs of the logits buffer's rows); per sequence its last n rows
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    hc_mix(S, S.output_hc_norm, S.output_hc_down, S.output_hc_up, nullptr, S.cur, nullptr, T);
    const size_t K = b.size();
    std::vector<int> lo(K), hi(K);
    for (size_t i = 0; i < K; ++i) {
        const int n = std::min({std::max(b[i].n_logits, 1), bs_[i].T, FN_MAX_LOGITS});
        hi[i] = bs_[i].row0 + bs_[i].T; lo[i] = hi[i] - n;
    }
    const bool gpu = greedy && gpu_argmax_on();
    std::vector<std::vector<float>> out(K);
    if (!gpu) for (size_t i = 0; i < K; ++i) out[i].resize((size_t) (hi[i] - lo[i]) * VOCAB_);
    const int LR = std::min(o_.max_t, FN_MAX_LOGITS);
    for (int a = 0; a < T; a += LR) {
        const int n = std::min(LR, T - a);
        bool want = false;
        for (size_t i = 0; i < K; ++i) want = want || (lo[i] < a + n && hi[i] > a);
        if (!want) continue;
        mv(S, S.output, S.cur + (size_t) a * E_, S.logits, n);
        if (gpu) {
            const int chunk = (VOCAB_ + fnk::AMAX_NB - 1) / fnk::AMAX_NB;
            fnk::amax_part_k<<<dim3(fnk::AMAX_NB, n), 256, 0, S.s>>>(S.logits, VOCAB_, chunk, bam_pm_ + (size_t) a * fnk::AMAX_NB, bam_pi_ + (size_t) a * fnk::AMAX_NB);
            fnk::amax_final_k<<<n, 32, 0, S.s>>>(bam_pm_ + (size_t) a * fnk::AMAX_NB, bam_pi_ + (size_t) a * fnk::AMAX_NB, fnk::AMAX_NB, bam_out_ + a);
        } else {
            for (size_t i = 0; i < K; ++i) {
                const int r0 = std::max(lo[i], a), r1 = std::min(hi[i], a + n);
                if (r1 > r0) CK(cudaMemcpyAsync(out[i].data() + (size_t) (r0 - lo[i]) * VOCAB_, S.logits + (size_t) (r0 - a) * VOCAB_, (size_t) (r1 - r0) * VOCAB_ * 4, cudaMemcpyDeviceToHost, S.s));
            }
        }
    }
    if (gpu) CK(cudaMemcpyAsync(bam_h_, bam_out_, (size_t) T * 4, cudaMemcpyDeviceToHost, S.s));
    sync_all();
    if (greedy) {
        greedy->assign(K, {});
        for (size_t i = 0; i < K; ++i) {
            auto & g = (*greedy)[i];
            if (gpu) g.assign(bam_h_ + lo[i], bam_h_ + hi[i]);
            else for (int r = 0; r < hi[i] - lo[i]; ++r) g.push_back(host_argmax(out[i].data() + (size_t) r * VOCAB_, VOCAB_));
        }
    }
    hc_prof_flush();
    qp_flush();
    for (const brow & q : bs_) {
        fn_seq & s = sq_[(size_t) q.slot];
        for (int i = 0; i < q.T; ++i) s.toks.push_back(tokens[(size_t) q.row0 + i]);
        s.n_past += q.T;
    }
    since_adapt_ += T;
    if (o_.adapt && since_adapt_ >= o_.adapt_every) adapt(false);
    return out;
}

std::vector<int32_t> fn_model::mtp_batch(const std::vector<mtp_in> & b) {
    const int il = mtp_il_;
    if (il < 0) throw std::runtime_error("fn_model: no MTP block");
    if (b.empty()) return {};
    if (pipe() || rexp_ || dump_) throw std::runtime_error("fn_model: mtp_batch: not in pipe mode, with the remote expert tier or the dump");
    std::vector<char> seen(sq_.size(), 0);
    int T = 0;
    for (const mtp_in & x : b) {
        if (x.slot < 0 || x.slot >= (int) sq_.size() || seen[(size_t) x.slot]++) throw std::runtime_error("fn_model: mtp_batch: bad or repeated slot");
        const int t = (int) x.tokens.size();
        if (t < 1 || x.p0 + t > o_.n_ctx || x.p0 < 0) throw std::runtime_error("fn_model: mtp_batch: rows out of range");
        if (x.hsrc != MTP_H_MAIN && t != 1) throw std::runtime_error("fn_model: mtp_batch: SELF / READY drafts take one row");
        fn_check_tokens(x.tokens, VOCAB_);
        T += t;
    }
    if (T > MC_ROWS_MAX || T > o_.max_t) throw std::runtime_error("fn_model: mtp_batch: " + std::to_string(T) + " rows (at most " + std::to_string(std::min(MC_ROWS_MAX, o_.max_t)) + ")");
    const int saved = cur_;
    if (b.size() == 1) {   // one sequence: today's mtp_run on its slot
        batch_scope sc{bat_, slab_, bany_mm_, brow0_, bmaxT_, cur_, saved};
        cur_ = b[0].slot;
        return {mtp_run(b[0].tokens, b[0].p0, b[0].hsrc)};
    }
    batch_alloc();
    bs_.clear();
    std::vector<int32_t> tokens;
    std::vector<int> past(b.size());
    int mxT = 0;
    bool any_mm = false;
    for (size_t i = 0; i < b.size(); ++i) {
        const int qi = (int) b[i].tokens.size();
        bs_.push_back({b[i].slot, (int) tokens.size(), qi});
        tokens.insert(tokens.end(), b[i].tokens.begin(), b[i].tokens.end());
        past[i] = sq_[(size_t) b[i].slot].n_past;
        mxT = std::max(mxT, qi);
        if (sq_[(size_t) b[i].slot].mm_seen) any_mm = true;
    }
    batch_scope sc{bat_, slab_, bany_mm_, brow0_, bmaxT_, cur_, saved};
    struct past_restore { fn_model & m; const std::vector<mtp_in> & b; const std::vector<int> & p; ~past_restore() { for (size_t i = 0; i < b.size(); ++i) m.sq_[(size_t) b[i].slot].n_past = p[i]; } } pr{*this, b, past};
    for (auto & S : rk_) {   // h rows of each item -> its slot's mhin (mtp_run)
        CK(cudaSetDevice(S.dev));
        for (const mtp_in & x : b) {
            fn_seq_dev & D = S.sq[(size_t) x.slot];
            if (x.hsrc == MTP_H_MAIN) CK(cudaMemcpyAsync(D.mhin, D.hn, x.tokens.size() * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
            else CK(cudaMemcpyAsync(D.mhin, x.hsrc == MTP_H_SELF ? D.mself : D.mcarry, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        }
    }
    for (const mtp_in & x : b) sq_[(size_t) x.slot].n_past = x.p0;   // the block's attention runs at p0.. (mtp_block)
    bat_ = true; slab_ = mc_exact(); bany_mm_ = any_mm; bmaxT_ = mxT;
    time_on_ = false;
    if (adapt_async_ || adapt_q4_) promo_finalize();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        for (size_t i = 0; i < b.size(); ++i) { cur_ = bs_[i].slot; stage_pos(S, b[i].p0, bs_[i].T, bs_[i].row0); }
        stage_embed(S, tokens, 0);
        k::rmsnorm(S.cur, L.enorm, S.a, T, E_, eps_, S.s);
        for (const brow & q : bs_)
            fnk::rmsnorm_rows_k<<<(unsigned) (q.T * HC_), nthreads_for(E_), 0, S.s>>>(S.sq[(size_t) q.slot].mhin, L.hnorm, S.xn + (size_t) q.row0 * HCDIM_, E_, HC_, eps_);
        fnk::mtp_concat_k<<<dim3(nb256(2 * E_), T * HC_), 256, 0, S.s>>>(S.a, S.xn, S.mcat, E_, HC_);
        // eh_proj: the exactness mode keeps each item's solo run (its own row count, so the same kernel per item); serving
        // mode runs all T * HC rows in one call, so the weight is read once per step instead of once per item.
        slab_ = false;
        if (mc_exact()) {
            for (const brow & q : bs_)
                for (int r0 = 0; r0 < q.T * HC_; r0 += o_.max_t) {
                    const int n = std::min(o_.max_t, q.T * HC_ - r0);
                    const size_t row = (size_t) q.row0 * HC_ + r0;
                    mv(S, L.eh_proj, S.mcat + row * 2 * E_, S.res + row * E_, n);
                }
        } else
            for (int r0 = 0; r0 < T * HC_; r0 += o_.max_t) {
                const int n = std::min(o_.max_t, T * HC_ - r0);
                const size_t row = (size_t) r0 * HC_;
                mv(S, L.eh_proj, S.mcat + row * 2 * E_, S.res + row * E_, n);
            }
        slab_ = mc_exact();
    }
    std::vector<int> ids; std::vector<float> wts;
    run_layer_batch(il, T, tokens, ids, wts);
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        for (const brow & q : bs_) CK(cudaMemcpyAsync(S.sq[(size_t) q.slot].mself, S.res + (size_t) (q.row0 + q.T - 1) * HCDIM_, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
    // draft head on each item's last row (gathered into S.xn rows 0..K-1)
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    layer_w & L = S.lw[il];
    hc_mix(S, L.hc_head_norm, L.hc_head_down, L.hc_head_up, nullptr, S.cur, nullptr, T);
    const int K = (int) b.size();
    for (int i = 0; i < K; ++i)
        CK(cudaMemcpyAsync(S.xn + (size_t) i * E_, S.cur + (size_t) (bs_[(size_t) i].row0 + bs_[(size_t) i].T - 1) * E_, (size_t) E_ * 4, cudaMemcpyDeviceToDevice, S.s));
    const bool sub = !dh_ids_.empty();
    const int n = sub ? (int) dh_ids_.size() : VOCAB_;
    const bool want_p = mtp_tau_ > 0.0f, gpu = gpu_argmax_on();
    std::vector<float> hl;
    if (!gpu) hl.resize((size_t) K * n);
    const int LR = std::min(o_.max_t, FN_MAX_LOGITS);
    for (int a = 0; a < K; a += LR) {
        const int m = std::min(LR, K - a);
        if (sub) gemm_pk(S, dh_pk_, dh_raw_, S.xn + (size_t) a * E_, S.logits, m);
        else mv(S, S.output, S.xn + (size_t) a * E_, S.logits, m);
        if (gpu) {
            const int chunk = (n + fnk::AMAX_NB - 1) / fnk::AMAX_NB;
            fnk::amax_part_k<<<dim3(fnk::AMAX_NB, m), 256, 0, S.s>>>(S.logits, n, chunk, bam_pm_ + (size_t) a * fnk::AMAX_NB, bam_pi_ + (size_t) a * fnk::AMAX_NB);
            fnk::amax_final_k<<<m, 32, 0, S.s>>>(bam_pm_ + (size_t) a * fnk::AMAX_NB, bam_pi_ + (size_t) a * fnk::AMAX_NB, fnk::AMAX_NB, bam_out_ + a);
            if (want_p) for (int j = 0; j < m; ++j) fnk::pmax_k<<<1, 1024, 0, S.s>>>(S.logits + (size_t) j * n, n, bam_out_ + a + j, bam_p_ + a + j);
        } else CK(cudaMemcpyAsync(hl.data() + (size_t) a * n, S.logits, (size_t) m * n * 4, cudaMemcpyDeviceToHost, S.s));
    }
    if (gpu) {
        CK(cudaMemcpyAsync(bam_h_, bam_out_, (size_t) K * 4, cudaMemcpyDeviceToHost, S.s));
        if (want_p) CK(cudaMemcpyAsync(bam_ph_, bam_p_, (size_t) K * 4, cudaMemcpyDeviceToHost, S.s));
    }
    sync_all();
    std::vector<int32_t> best((size_t) K);
    for (int i = 0; i < K; ++i) {
        fn_seq & s = sq_[(size_t) b[(size_t) i].slot];
        int32_t j;
        if (gpu) { j = bam_h_[i]; if (want_p) s.draft_p = bam_ph_[i]; }
        else {
            const float * l = hl.data() + (size_t) i * n;
            j = host_argmax(l, n);
            if (want_p) { double z = 0; for (int v = 0; v < n; ++v) z += std::exp((double) l[v] - l[j]); s.draft_p = (float) (1.0 / z); }
        }
        best[(size_t) i] = sub ? dh_ids_[(size_t) j] : j;
    }
    hc_prof_flush();
    qp_flush();
    return best;
}

// ---- P100E_FN_PRED_STATS (fn_model.h) ----
namespace {
struct pred_acc { int64_t tok = 0, real = 0, miss = 0, hit_all[3] = {}, hit_miss[3] = {}, waste[3] = {}, uni_miss = 0, uni_hit[3] = {}, uni_copy[3] = {}; };
struct pred_state { std::map<int, pred_acc> acc[4];   // [v + 2 * (prompt chunk)]
 std::vector<float> lg[2]; int il[2] = {-1, -1}, T[2] = {0, 0}; float * dev = nullptr; };
pred_state g_pred;
}
void fn_model::pred_capture(int v, int il, int T) {
    if (il < lb_ || il >= le_) { g_pred.il[v] = -1; return; }
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    if (!g_pred.dev) CK(cudaMalloc(&g_pred.dev, (size_t) o_.max_t * NEXP_ * 4));
    mv(S, S.lw[il].router, S.cur, g_pred.dev, T);
    g_pred.lg[v].resize((size_t) T * NEXP_);
    CK(cudaMemcpyAsync(g_pred.lg[v].data(), g_pred.dev, g_pred.lg[v].size() * 4, cudaMemcpyDeviceToHost, S.s));
    CK(cudaStreamSynchronize(S.s));
    g_pred.il[v] = il; g_pred.T[v] = T;
}
void fn_model::pred_score(int il, int T, const std::vector<int> & ids) {
    auto resident = [&](int e) { for (auto & S : rk_) if (S.lw[il].hot_map[e] >= 0) return true; return false; };
    const int ks[3] = {NEXPU_, 2 * NEXPU_, 3 * NEXPU_};
    for (int v = 0; v < 2; ++v) {
        if (g_pred.il[v] != il || g_pred.T[v] != T) continue;
        pred_acc & A = g_pred.acc[v + (T > vr_ ? 2 : 0)][il];
        std::vector<int> ord(NEXP_);
        std::set<int> umiss; std::set<int> upred[3];
        for (int t = 0; t < T; ++t) {
            const float * l = g_pred.lg[v].data() + (size_t) t * NEXP_;
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + ks[2], ord.end(), [&](int x, int y) { return l[x] > l[y] || (l[x] == l[y] && x < y); });
            std::set<int> real, miss;
            for (int k = 0; k < NEXPU_; ++k) { const int e = ids[(size_t) t * NEXPU_ + k]; real.insert(e); if (!resident(e)) { miss.insert(e); umiss.insert(e); } }
            A.tok++; A.real += (int64_t) real.size(); A.miss += (int64_t) miss.size();
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < ks[j]; ++k) {
                    const int e = ord[k];
                    if (real.count(e)) A.hit_all[j]++;
                    if (miss.count(e)) A.hit_miss[j]++;
                    if (!resident(e)) { upred[j].insert(e); if (!real.count(e)) A.waste[j]++; }
                }
        }
        A.uni_miss += (int64_t) umiss.size();   // per forward: the union over its rows (what a verify batch would copy)
        for (int j = 0; j < 3; ++j) { A.uni_copy[j] += (int64_t) upred[j].size(); for (int e : umiss) A.uni_hit[j] += upred[j].count(e); }
        g_pred.il[v] = -1;
    }
}
void fn_model::pred_print() {
    const char * nm[2] = {"next-layer router on this layer's FFN input", "own router on own attention input"};
    for (int vv = 0; vv < 4; ++vv) {
        if (g_pred.acc[vv].empty()) continue;
        const int v = vv & 1;
        printf("pred stats v%d (%s), %s: top-k = %d / %d / %d\n", v, nm[v], vv >= 2 ? "PROMPT rows (T > 4)" : "DECODE / verify forwards (T <= 4)", NEXPU_, 2 * NEXPU_, 3 * NEXPU_);
        pred_acc tot;
        for (auto & [il, A] : g_pred.acc[vv]) {
            printf("pred v%d layer %2d: tok %lld miss/tok %.2f | recall all %.1f %.1f %.1f %% | recall miss %.1f %.1f %.1f %% | wasted copies/tok %.2f %.2f %.2f | per-forward union recall %.1f %.1f %.1f %%\n",
                   v, il, (long long) A.tok, (double) A.miss / std::max<int64_t>(A.tok, 1),
                   100.0 * A.hit_all[0] / std::max<int64_t>(A.real, 1), 100.0 * A.hit_all[1] / std::max<int64_t>(A.real, 1), 100.0 * A.hit_all[2] / std::max<int64_t>(A.real, 1),
                   100.0 * A.hit_miss[0] / std::max<int64_t>(A.miss, 1), 100.0 * A.hit_miss[1] / std::max<int64_t>(A.miss, 1), 100.0 * A.hit_miss[2] / std::max<int64_t>(A.miss, 1),
                   (double) A.waste[0] / std::max<int64_t>(A.tok, 1), (double) A.waste[1] / std::max<int64_t>(A.tok, 1), (double) A.waste[2] / std::max<int64_t>(A.tok, 1),
                   100.0 * A.uni_hit[0] / std::max<int64_t>(A.uni_miss, 1), 100.0 * A.uni_hit[1] / std::max<int64_t>(A.uni_miss, 1), 100.0 * A.uni_hit[2] / std::max<int64_t>(A.uni_miss, 1));
            tot.tok += A.tok; tot.real += A.real; tot.miss += A.miss;
            for (int j = 0; j < 3; ++j) { tot.hit_all[j] += A.hit_all[j]; tot.hit_miss[j] += A.hit_miss[j]; tot.waste[j] += A.waste[j]; }
        }
        printf("pred v%d all layers: miss/tok %.2f | recall all %.1f %.1f %.1f %% | recall miss %.1f %.1f %.1f %% | wasted copies/tok %.2f %.2f %.2f\n", v,
               (double) tot.miss / std::max<int64_t>(tot.tok, 1),
               100.0 * tot.hit_all[0] / std::max<int64_t>(tot.real, 1), 100.0 * tot.hit_all[1] / std::max<int64_t>(tot.real, 1), 100.0 * tot.hit_all[2] / std::max<int64_t>(tot.real, 1),
               100.0 * tot.hit_miss[0] / std::max<int64_t>(tot.miss, 1), 100.0 * tot.hit_miss[1] / std::max<int64_t>(tot.miss, 1), 100.0 * tot.hit_miss[2] / std::max<int64_t>(tot.miss, 1),
               (double) tot.waste[0] / std::max<int64_t>(tot.tok, 1), (double) tot.waste[1] / std::max<int64_t>(tot.tok, 1), (double) tot.waste[2] / std::max<int64_t>(tot.tok, 1));
    }
    fflush(stdout);
}

// ---- segment CUDA graphs (P100E_FN_GRAPHS, fn_model.h) ----
bool fn_model::seg_on(int T) const {
    return graphs_ && !graphs_failed_ && !bat_ && T <= vr_ && T <= 8 && !dump_ && !prof_hc_ && !pred_stats_on();
}

bool fn_model::seg_batch_on(int T) const {
    static const bool bg_off = getenv("P100E_FN_BATCH_GRAPHS") && atoi(getenv("P100E_FN_BATCH_GRAPHS")) == 0;
    return !bg_off && graphs_ && !graphs_failed_ && bat_ && T <= MC_ROWS_MAX && !dump_ && !prof_hc_ && !pred_stats_on()
           && !bs_.empty() && bs_.size() <= (size_t) fast::GDN_NSEQ_CAP && bmaxT_ <= 8;
}

void fn_model::seg_run_batch(rank_state & S, int il, int seg, int T, int extra, const std::function<void()> & body) {
    if (!seg_batch_on(T)) { body(); return; }
    const int r = (int) (&S - rk_.data());
    uint64_t key = (uint64_t) il;
    key = key * 4 + (uint64_t) seg;
    key = key * 64 + (uint64_t) T;
    key = key * 8 + (uint64_t) r;
    key = key * 2 + (ar_fl_ ? 1ULL : 0ULL);
    key = key * 2 + (slab_ ? 1ULL : 0ULL);
    key = key * 4 + (uint64_t) (extra & 3);
    key |= (1ULL << 63);
    seg_graph & G = gseg_[key];
    if (G.ge) { CK(cudaGraphLaunch(G.ge, S.s)); ++g_replays_; return; }
    if (G.bad || G.seen++ < 2) { body(); return; }
    vram::note_graph("fn batch segment graph", T);
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    auto ok = [&](cudaError_t e, const char * what) { if (e != cudaSuccess && err.empty()) err = std::string(what) + ": " + cudaGetErrorString(e); return e == cudaSuccess; };
    ok(cudaGetLastError(), "before capture");
    if (ok(cudaStreamBeginCapture(S.s, cudaStreamCaptureModeThreadLocal), "begin capture")) {
        try { body(); } catch (const std::exception & e) { if (err.empty()) err = e.what(); }
        ok(cudaGetLastError(), "capture launch");
        cudaGraph_t g = nullptr;
        ok(cudaStreamEndCapture(S.s, &g), "end capture");
        G.g = g;
    }
    if (err.empty() && G.g) ok(cudaGraphInstantiateWithFlags(&G.ge, G.g, 0), "instantiate");
    if (err.empty() && G.ge) ok(cudaGraphUpload(G.ge, S.s), "upload");
    if (!err.empty() || !G.ge) {
        fprintf(stderr, "fn_model: batch segment graph (layer %d, segment %d, T=%d, rank %d): %s; eager launches from now on\n", il, seg, T, r,
                err.empty() ? "no graph" : err.c_str());
        if (G.ge) cudaGraphExecDestroy(G.ge);
        if (G.g) cudaGraphDestroy(G.g);
        G.ge = nullptr; G.g = nullptr; G.bad = true;
        graphs_failed_ = true;
        cudaGetLastError();
        body();
        return;
    }
    cudaGraphGetNodes(G.g, nullptr, &G.nodes);
    ++g_captures_;
    g_capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CK(cudaGraphLaunch(G.ge, S.s)); ++g_replays_;
}

void fn_model::drop_seg_graphs() {
    for (auto & kv : gseg_) { if (kv.second.ge) cudaGraphExecDestroy(kv.second.ge); if (kv.second.g) cudaGraphDestroy(kv.second.g); }
    gseg_.clear();
}

// body enqueues on S.s only (the caller has set S.dev). Runs 1 and 2 of a key are eager, run 3 is captured (nothing
// runs during capture) and launched, later runs replay. A failed capture turns graphs off for the rest of the run.
void fn_model::seg_run(rank_state & S, int il, int seg, int T, const std::function<void()> & body) {
    if (!seg_on(T)) { body(); return; }
    const int r = (int) (&S - rk_.data());
    // docs/FN_MULTICHAT.md piece 2: segment 0 bakes the slot's conv / ssm state and snapshot pointers, so the slot is part
    // of the key (one graph set per slot; n_seq 1: key * 1 + 0, the same keys)
    const uint64_t mm_k = (seg == 0 && S.lw[(size_t) il].attn && seq().mm_seen) ? 1 : 0;
    const uint64_t key = ((((((uint64_t) il * 8 + seg) * 16 + T) * 8 + r) * 2 + mm_k) * 2 + (ar_fl_ ? 1 : 0)) * (uint64_t) sq_.size() + (uint64_t) cur_;
    seg_graph & G = gseg_[key];
    if (G.ge) { CK(cudaGraphLaunch(G.ge, S.s)); ++g_replays_; return; }
    if (G.bad || G.seen++ < 2) { body(); return; }
    vram::note_graph("fn segment graph", T);   // a shape the warm-up missed (its executable takes VRAM)
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    auto ok = [&](cudaError_t e, const char * what) { if (e != cudaSuccess && err.empty()) err = std::string(what) + ": " + cudaGetErrorString(e); return e == cudaSuccess; };
    ok(cudaGetLastError(), "before capture");
    // thread-local: other threads (promotion readers, CPU pool, lend copies) keep using CUDA on their own streams
    if (ok(cudaStreamBeginCapture(S.s, cudaStreamCaptureModeThreadLocal), "begin capture")) {
        try { body(); } catch (const std::exception & e) { if (err.empty()) err = e.what(); }
        ok(cudaGetLastError(), "capture launch");
        cudaGraph_t g = nullptr;
        ok(cudaStreamEndCapture(S.s, &g), "end capture");
        G.g = g;
    }
    if (err.empty() && G.g) ok(cudaGraphInstantiateWithFlags(&G.ge, G.g, 0), "instantiate");
    if (err.empty() && G.ge) ok(cudaGraphUpload(G.ge, S.s), "upload");
    if (!err.empty() || !G.ge) {
        fprintf(stderr, "fn_model: segment graph (layer %d, segment %d, T=%d, rank %d): %s; eager launches from now on\n", il, seg, T, r,
                err.empty() ? "no graph" : err.c_str());
        if (G.ge) cudaGraphExecDestroy(G.ge);
        if (G.g) cudaGraphDestroy(G.g);
        G.ge = nullptr; G.g = nullptr; G.bad = true;
        graphs_failed_ = true;
        cudaGetLastError();
        body();   // the capture ran nothing: this run eagerly
        return;
    }
    cudaGraphGetNodes(G.g, nullptr, &G.nodes);
    ++g_captures_;
    g_capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CK(cudaGraphLaunch(G.ge, S.s)); ++g_replays_;
}

void fn_model::run_layer(int il, int T, const std::vector<int32_t> & tokens, bool prefetch, std::vector<int> & ids, std::vector<float> & wts) {
    const int R = (int) rk_.size();
    if (seg_on(T)) {
        // P100E_FN_GRAPHS: the same launches per stream in the same order as below, the fixed-shape runs as segment graphs
        // (the P100E_FN_TIME marks sit between segments: 'hc_mix' here includes the delta net / attention)
        const bool split = rk_[0].Hr != H_, route_g = gpu_route();
        // P100E_FN_AR_FLAG: both publishes of an exchange are enqueued before either wait
        const bool fl = ar_flag_on(il, T);
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            if (prefetch && il + 1 < le_) prefetch_layer(S, il + 1);
            if (il == PLE_LAYER_) ple(S, il, tokens);
            seg_run(S, il, 0, T, [&] {
                hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
                if (r == 0) df2_tap_capture(S, il, T);
                if (L.attn) layer_attn(S, il, S.cur, S.part, T, 1); else layer_gdn(S, il, S.cur, S.part, T);
                if (fl && split && !L.attn) ar_pub(S, r, T);
            });
            if (L.attn) {
                layer_attn(S, il, S.cur, S.part, T, 2);
                seg_run(S, il, 1, T, [&] { layer_attn(S, il, S.cur, S.part, T, 3); if (fl && split) ar_pub(S, r, T); });
            }
#ifdef _WIN32
            if (fl) (void) cudaStreamQuery(S.s);   // WDDM: submit the publish now (the other rank spins on it)
#endif
        }
        if (time_on_) tm_mark(rk_[0].lw[il].attn ? "attn" : "gdn");
        if (split && !fl) allreduce(T, false);
        if (time_on_) tm_mark("allreduce");
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            seg_run(S, il, 2, T, [&] {
                if (split) { if (fl) ar_wait(S, r, T); else k::add(S.part, S.peer, (int64_t) T * E_, S.s); }
                hc_combine(S, S.part, S.inject, T);
                hc_mix(S, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, S.cur, S.inject, T);
                if (r == 0 && route_g) {   // route()'s launches up to its sync
                    mv(S, L.router, S.cur, S.router_out, T);
                    route_launch(T, S.router_out, S.route_ids, S.route_wts, NEXPU_, exp_scale_, S.s);
                    CK(cudaMemcpyAsync(S.route_ids_pin, S.route_ids, (size_t) T * NEXPU_ * 4, cudaMemcpyDeviceToHost, S.s));
                    CK(cudaMemcpyAsync(S.route_wts_pin, S.route_wts, (size_t) T * NEXPU_ * 4, cudaMemcpyDeviceToHost, S.s));
                }
            });
        }
        if (time_on_) tm_mark("hc_mix");
        route(il, T, ids, wts, route_g);
        if (time_on_) tm_mark("route");
        dispatch_ffn(il, T, ids, wts);
        if (dpf_k_ > 0) {
            for (auto & S : rk_) if (S.dpf_layer == il) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(S.dpf_free[il & 1], S.s)); S.dpf_layer = -1; S.dpf_at.clear(); }
            if (dpf_pred_) { dpf_pred_ = false; dpf_issue(il + 1, T); }
        }
        if (time_on_) tm_mark("ffn");
        if (fl) {
            for (int r = 0; r < R; ++r) {
                CK(cudaSetDevice(rk_[r].dev)); ar_pub(rk_[r], r, T);
#ifdef _WIN32
                (void) cudaStreamQuery(rk_[r].s);
#endif
            }
        } else allreduce(T, false);
        if (time_on_) tm_mark("allreduce");
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            seg_run(S, il, 3, T, [&] {
                if (R > 1) { if (fl) ar_wait(S, r, T); else k::add(S.part, S.peer, (int64_t) T * E_, S.s); }
                hc_combine(S, S.part, S.inject, T);
            });
        }
        return;
    }
    if (time_on_) {
        // timing (P100E_FN_TIME): every rank's mixer, mark, then every rank's attention, mark. The one-loop order
        // below puts rank 0's attention before the 'hc_mix' mark, so 'hc_mix' does not include it. Same per-stream
        // work in the same order either way (same bits).
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            if (prefetch && il + 1 < le_) prefetch_layer(S, il + 1);
            if (il == PLE_LAYER_) ple(S, il, tokens);
        }
        if (ptime_) tm_mark(il == PLE_LAYER_ ? "ple+pf_issue" : "pf_issue");
        else if (il == PLE_LAYER_) tm_mark("ple");
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
            if (r == 0) df2_tap_capture(S, il, T);
            grab("hc_mixed", il, r, S.cur, (int64_t) T * E_);
        }
        tm_mark("hc_mix");
        for (int r = 0; r < R; ++r) {
            rank_state & S = rk_[r];
            CK(cudaSetDevice(S.dev));
            layer_w & L = S.lw[il];
            if (L.attn) layer_attn(S, il, S.cur, S.part, T); else layer_gdn(S, il, S.cur, S.part, T);
        }
        tm_mark(rk_[0].lw[il].attn ? "attn" : "gdn");
    } else
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        if (prefetch && il + 1 < le_) prefetch_layer(S, il + 1);   // lands while this layer computes
        if (il == PLE_LAYER_) ple(S, il, tokens);
        hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
        if (r == 0) df2_tap_capture(S, il, T);
        grab("hc_mixed", il, r, S.cur, (int64_t) T * E_);
        if (r == 0 && pred_stats_on()) pred_capture(1, il, T);
        if (L.attn) layer_attn(S, il, S.cur, S.part, T); else layer_gdn(S, il, S.cur, S.part, T);
    }
    if (rk_[0].Hr != H_) allreduce(T);   // dense split: the mixer's output is a sum over the ranks' heads
    if (time_on_) tm_mark("allreduce");
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        grab(L.attn ? "attn_output" : "linear_attn_out", il, r, S.part, (int64_t) T * E_);
        hc_combine(S, S.part, S.inject, T);
        hc_mix(S, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, S.cur, S.inject, T);
        grab("hc_mixed_ffn", il, r, S.cur, (int64_t) T * E_);
    }
    if (time_on_) tm_mark("hc_mix");
    route(il, T, ids, wts);
    if (pred_stats_on()) { pred_score(il, T, ids); pred_capture(0, il + 1, T); }
    if (time_on_) tm_mark("route");
    if (time_on_ && ptime_) {   // P100E_FN_PROMPT_TIME: how long the compute waits for this layer's arena copy
        for (auto & S : rk_) if (S.pf_layer[il & 1] == il) { CK(cudaSetDevice(S.dev)); CK(cudaEventSynchronize(S.pf_ready[il & 1])); }
        tm_mark("pf_wait");
    }
    dispatch_ffn(il, T, ids, wts);
    if (dpf_k_ > 0) {   // P100E_FN_DECODE_PREFETCH: arena il & 1 is free once this FFN ran; the next layer's copies go behind this one's
        for (auto & S : rk_) if (S.dpf_layer == il) { CK(cudaSetDevice(S.dev)); CK(cudaEventRecord(S.dpf_free[il & 1], S.s)); S.dpf_layer = -1; S.dpf_at.clear(); }
        if (dpf_pred_) { dpf_pred_ = false; dpf_issue(il + 1, T); }
    }
    if (time_on_) tm_mark("ffn");
    {   // owner balance stats (decode / verify forwards): staged experts per rank, routed / resident rows
        static const bool os_on = getenv("P100E_FN_OWNER_STATS") && atoi(getenv("P100E_FN_OWNER_STATS")) != 0;
        if ((os_on || owner_heat_ || mb_on_ || combine0_) && T <= vr_) {
            int mx = 0;
            for (auto & S : rk_) { mx = std::max(mx, S.st_n); os_sum_ += S.st_n; os_rows_ += S.st_rows; os_res_ += S.st_res; S.st_n = S.st_rows = S.st_res = 0; }
            os_max_ += mx; ++os_layers_;
        }
    }
    if (c0_layer_) { c0_bcast(T); c0_layer_ = false; }   // P100E_FN_COMBINE0: rank 0 holds the FFN sum
    else allreduce(T);
    if (time_on_) tm_mark("allreduce");
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        grab("ffn_out", il, r, S.part, (int64_t) T * E_);
        hc_combine(S, S.part, S.inject, T);
        grab("l_last", il, r, S.res, (int64_t) T * HCDIM_);
    }
}

// ---- layer-major prompt (P100E_FN_LAYER_MAJOR, fn_model.h) ----
// ---- P100E_FN_LM_FFN (fn_model.h): a layer-major layer's routed experts over groups of chunks ----
bool fn_model::lmf_alloc(int cap) {
    if (!lmf_.empty() && lmf_[0].cap >= cap) return true;
    // a prompt longer than opts::prompt_rows (never from engine_fn) regrows the load-time buffers, so the
    // output stays what it was without the lock (the same LM_FFN groups); after the lock that is logged (VRAM GUARD)
    if (lmf_keep_) vram::note_alloc("LM_FFN buffers (a prompt longer than the load-time size)", (size_t) cap * (size_t) (4 * E_ + 2 * FFE_) * 4);
    lmf_free();
    lmf_.assign(rk_.size(), lmf_buf{});
    const size_t scr = std::max(fast::gemm_packed_scratch_bytes(E_, FFE_, cap), fast::gemm_packed_scratch_bytes(FFE_, E_, cap));
    for (size_t r = 0; r < rk_.size(); ++r) {
        CK(cudaSetDevice(rk_[r].dev));
        lmf_buf & B = lmf_[r];
        B.cap = cap; B.scr_b = scr;
        const size_t NR = (size_t) cap * NEXPU_;
        bool ok = cudaMalloc(&B.x, (size_t) cap * E_ * 4) == cudaSuccess && cudaMalloc(&B.out, (size_t) cap * E_ * 4) == cudaSuccess &&
                  cudaMalloc(&B.inj, (size_t) cap * HC_ * 4) == cudaSuccess && cudaMalloc(&B.gx, (size_t) cap * E_ * 4) == cudaSuccess &&
                  cudaMalloc(&B.ga, (size_t) cap * FFE_ * 4) == cudaSuccess && cudaMalloc(&B.gb, (size_t) cap * FFE_ * 4) == cudaSuccess &&
                  cudaMalloc(&B.gd, (size_t) cap * E_ * 4) == cudaSuccess && cudaMalloc(&B.gidx, NR * 4) == cudaSuccess &&
                  cudaMalloc(&B.gw, NR * 4) == cudaSuccess && cudaMalloc(&B.scr, scr) == cudaSuccess &&
                  cudaMallocHost(&B.hidx, NR * 4) == cudaSuccess && cudaMallocHost(&B.hw, NR * 4) == cudaSuccess &&
                  cudaEventCreateWithFlags(&B.cp, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) { (void) cudaGetLastError(); lmf_free(); return false; }
    }
    // P100E_FN_LM_FFN_STREAMS: the compute slots for the largest K of the list; no VRAM for them = off
    int K = 0;
    for (int k : lmf_streams_list()) K = std::max(K, k);
    if (K >= 2) {
        bool ok = true;
        for (size_t r = 0; r < rk_.size() && ok; ++r) {
            CK(cudaSetDevice(rk_[r].dev));
            lmf_buf & B = lmf_[r];
            B.sl.assign(K, lmf_buf::slot{});
            for (auto & q : B.sl) {
                ok = ok && cudaMalloc(&q.gx, (size_t) cap * E_ * 4) == cudaSuccess && cudaMalloc(&q.ga, (size_t) cap * FFE_ * 4) == cudaSuccess &&
                     cudaMalloc(&q.gb, (size_t) cap * FFE_ * 4) == cudaSuccess && cudaMalloc(&q.gd, (size_t) cap * E_ * 4) == cudaSuccess &&
                     cudaMalloc(&q.scr, scr) == cudaSuccess && cudaStreamCreateWithFlags(&q.s, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&q.done, cudaEventDisableTiming) == cudaSuccess && cudaEventCreateWithFlags(&q.fr, cudaEventDisableTiming) == cudaSuccess &&
                     cublasCreate(&q.cb) == CUBLAS_STATUS_SUCCESS && cublasSetMathMode(q.cb, CUBLAS_PEDANTIC_MATH) == CUBLAS_STATUS_SUCCESS;
                if (!ok) break;
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            for (size_t r = 0; r < lmf_.size(); ++r) { CK(cudaSetDevice(rk_[r].dev)); lmf_slots_free(lmf_[r]); }
            static bool said = false;
            if (!said) { printf("fn_model: P100E_FN_LM_FFN_STREAMS: no VRAM for %d compute slots of %d rows: off\n", K, cap); fflush(stdout); said = true; }
        }
    }
    return true;
}

int fn_model::lmf_cap_for(int rows) const {
    if (o_.prefetch_min_t <= 0 || o_.max_t < o_.prefetch_min_t || rexp_ || !o_.rexp_listen.empty() || pipe()) return 0;   // LM_FFN needs the prefetch arenas
    int mx = 0;
    if (const char * e = getenv("P100E_FN_LM_FFN"))
        for (const char * q = e; *q;) { mx = std::max(mx, atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
    const int chunk = std::max(1, o_.max_t), g = mx > 0 ? std::max(1, mx / chunk) : 0;
    return g > 0 ? std::min(std::max(rows, chunk), g * chunk) : 0;
}

// the buffers a layer-major prompt took per prompt, now once at load (opts::prompt_rows)
void fn_model::vram_prealloc() {
    adapt_load_ = o_.adapt;
    if (combine0_ > 0 && rk_.size() == 2) c0_alloc();
    if (o_.prompt_rows <= 0 || layer_major_ != 1 || pipe() || rexp_ || dump_) return;
    const int N = std::max(o_.prompt_rows, o_.max_t);
    const size_t b = (size_t) N * HCDIM_ * 4;
    lm_act_.assign(rk_.size(), nullptr);
    for (size_t r = 0; r < rk_.size(); ++r) {
        CK(cudaSetDevice(rk_[r].dev));
        if (cudaMalloc(&lm_act_[r], b) != cudaSuccess) {
            (void) cudaGetLastError();
            for (size_t q = 0; q < r; ++q) { CK(cudaSetDevice(rk_[q].dev)); cudaFree(lm_act_[q]); }
            lm_act_.clear();
            printf("fn_model: VRAM lock: no VRAM for the layer-major activations (%d rows, %.0f MiB per rank): per-prompt buffers\n", N, b / 1048576.0);
            fflush(stdout);
            return;
        }
    }
    lm_act_rows_ = N;
    const int cap = lmf_cap_for(N);
    if (cap > 0) {
        if (lmf_alloc(cap)) lmf_keep_ = true;
        else { printf("fn_model: VRAM lock: no VRAM for the LM_FFN buffers (%d rows): LM_FFN off\n", cap); fflush(stdout); }
    }
    printf("fn_model: VRAM lock: layer-major prompt buffers at load: activations %d rows (%.0f MiB per rank)%s\n", N, b / 1048576.0,
           lmf_keep_ ? (", LM_FFN groups of " + std::to_string(cap) + " rows" + (lmf_.empty() || lmf_[0].sl.empty() ? "" : " + " + std::to_string(lmf_[0].sl.size()) + " stream slots")).c_str() : "");
    fflush(stdout);
    lend_add_lock();
}

namespace {
struct warm_snap_t {
    struct lay { std::vector<float> cnt; int64_t hits = 0, rows = 0, swaps = 0; };
    std::vector<std::vector<lay>> rk;                    // [rank][layer]
    struct lr { std::vector<std::vector<float>> cnt; int since = 0; int64_t rows_lent = 0, rows_miss = 0; };
    std::vector<lr> lend;
    int pnc = 0, since_adapt = 0;
};
}

void fn_model::warm_snapshot() {
    auto w = std::make_shared<warm_snap_t>();
    for (auto & S : rk_) {
        w->rk.emplace_back();
        for (auto & L : S.lw) w->rk.back().push_back({L.cnt, L.hits, L.rows, L.swaps});
    }
    if (lend_) for (auto & q : lend_->r) w->lend.push_back({q.cnt, q.since, q.rows_lent, q.rows_miss});
    w->pnc = pnc_i_; w->since_adapt = since_adapt_;
    warm_snap_ = w;
}

void fn_model::warm_restore() {
    auto w = std::static_pointer_cast<warm_snap_t>(warm_snap_);
    if (!w) return;
    for (size_t r = 0; r < rk_.size() && r < w->rk.size(); ++r)
        for (size_t il = 0; il < rk_[r].lw.size() && il < w->rk[r].size(); ++il) {
            auto & L = rk_[r].lw[il]; const auto & s = w->rk[r][il];
            L.cnt = s.cnt; L.hits = s.hits; L.rows = s.rows; L.swaps = s.swaps;
        }
    if (lend_) for (size_t r = 0; r < lend_->r.size() && r < w->lend.size(); ++r) {
        auto & q = lend_->r[r]; const auto & s = w->lend[r];
        q.cnt = s.cnt; q.since = s.since; q.rows_lent = s.rows_lent; q.rows_miss = s.rows_miss;
    }
    pnc_i_ = w->pnc; since_adapt_ = w->since_adapt;
    warm_snap_.reset();
}

// one line whenever a rank's free VRAM dropped by more than 1 MiB
// since the last call, naming the step (finds lazy allocations the guard only sees per request)
void fn_model::vram_trace(const char * tag, int il) {
    static const bool on = getenv("P100E_FN_VRAM_TRACE") && atoi(getenv("P100E_FN_VRAM_TRACE")) != 0;
    if (!on) return;
    static std::vector<size_t> last;
    if (last.size() < rk_.size()) last.assign(rk_.size(), 0);
    int prev = 0; cudaGetDevice(&prev);
    for (size_t r = 0; r < rk_.size(); ++r) {
        size_t fr = 0, tot = 0;
        cudaSetDevice(rk_[r].dev);
        cudaDeviceSynchronize();
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
        if (last[r] && fr + ((size_t) 1 << 20) < last[r])
            fprintf(stderr, "VRAM TRACE: rank %zu free %zu MiB, -%zu MiB at %s (layer %d, n_past %d)\n", r, fr >> 20, (last[r] - fr) >> 20, tag, il, seq().n_past);
        last[r] = fr;
    }
    cudaSetDevice(prev);
}

void fn_model::warm_set_past(int n) {
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("fn_model: warm_set_past out of range");
    seq().n_past = n;
    seq().toks.assign((size_t) n, ple_eos_ > 0 ? (int32_t) ple_eos_ : 0);
    for (auto & v : seq().rp) for (int i = 0; i < n && i < (int) v.size(); ++i) v[(size_t) i] = i;
    seq().spans.clear();
    seq().rope_delta = 0;
}

const std::vector<int> & fn_model::lmf_streams_list() {
    static const std::vector<int> v = [] {
        std::vector<int> x;
        if (const char * e = getenv("P100E_FN_LM_FFN_STREAMS"))
            for (const char * q = e; *q;) { x.push_back(std::max(0, std::min(8, atoi(q)))); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
        if (x.empty()) x.push_back(0);
        return x;
    }();
    return v;
}

void fn_model::lmf_slots_free(lmf_buf & B) {
    for (auto & q : B.sl) {
        if (q.s) cudaStreamSynchronize(q.s);
        for (void * p : {(void *) q.gx, (void *) q.ga, (void *) q.gb, (void *) q.gd, q.scr}) if (p) cudaFree(p);
        if (q.cb) cublasDestroy(q.cb);
        if (q.done) cudaEventDestroy(q.done);
        if (q.fr) cudaEventDestroy(q.fr);
        if (q.s) cudaStreamDestroy(q.s);
    }
    B.sl.clear();
}

void fn_model::lmf_free() {
    // these buffers may be lent; a regrow drops the lent regions (the caller reclaimed them first)
    if (lend_) for (auto & q : lend_->r) if (!q.xr.empty()) { q.xr.clear(); q.n = 2 * q.n0; q.s_il.assign(q.n, -1); q.s_e.assign(q.n, -1); q.s_pend.assign(q.n, 0); }
    for (size_t r = 0; r < lmf_.size(); ++r) {
        lmf_buf & B = lmf_[r];
        CK(cudaSetDevice(rk_[r].dev));
        CK(cudaDeviceSynchronize());
        lmf_slots_free(B);
        for (void * p : {(void *) B.x, (void *) B.out, (void *) B.inj, (void *) B.gx, (void *) B.ga, (void *) B.gb, (void *) B.gd, (void *) B.gidx, (void *) B.gw, B.scr}) if (p) cudaFree(p);
        if (B.hidx) cudaFreeHost(B.hidx);
        if (B.hw) cudaFreeHost(B.hw);
        if (B.cp) cudaEventDestroy(B.cp);
    }
    lmf_.clear();
}

// run_layer's prompt path (T > 8: no segment graphs) up to and including route(): the mixer, its allreduce and combine,
// the FFN mixer (S.cur = FFN input rows, S.inject = their combine weights)
void fn_model::lm_mix(int il, int T, const std::vector<int32_t> & tokens, bool prefetch, std::vector<int> & ids, std::vector<float> & wts) {
    const int R = (int) rk_.size();
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        if (prefetch && il + 1 < le_) prefetch_layer(S, il + 1);
        if (il == PLE_LAYER_) ple(S, il, tokens);
    }
    if (time_on_) tm_mark(il == PLE_LAYER_ ? "ple+pf_issue" : "pf_issue");
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        hc_mix(S, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, S.cur, S.inject, T);
        if (r == 0) df2_tap_capture(S, il, T);
    }
    if (time_on_) tm_mark("hc_mix");
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        if (S.lw[il].attn) layer_attn(S, il, S.cur, S.part, T); else layer_gdn(S, il, S.cur, S.part, T);
    }
    if (time_on_) tm_mark(rk_[0].lw[il].attn ? "attn" : "gdn");
    if (rk_[0].Hr != H_) allreduce(T);
    if (time_on_) tm_mark("allreduce");
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        hc_combine(S, S.part, S.inject, T);
        hc_mix(S, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, S.cur, S.inject, T);
    }
    if (time_on_) tm_mark("hc_mix");
    route(il, T, ids, wts);
    if (time_on_) tm_mark("route");
}

// the routed experts of layer il over n rows (lmf_[r].x [n][E], ids / wts [n][K]) -> lmf_[r].out [n][E] per rank, plus
// the shared expert on rank 0 (in `chunk`-row slices: its scratch is sized for max_t); expert weights from the resident
// slots or the layer's prefetch arena (armed: every own non-resident record is in it); the arena is released after
void fn_model::lm_ffn(int il, int n, const std::vector<int> & ids, const std::vector<float> & wts, int chunk) {
    const int R = (int) rk_.size();
    // P100E_FN_LM_FFN_MIN=m: experts with fewer than m rows in the group run through the grouped GEMV kernels (batched
    // over the group; their cost per row does not depend on the row count), the others through cuBLAS (whose fixed cost
    // per call only pays from ~64 rows: tests/fast_moe_gemv_test.cu --bench-gemm). 0 = every expert through cuBLAS.
    // (a comma list cycles per layer-major prompt, with the P100E_FN_LM_FFN list)
    static const std::vector<int> lmf_mins = [] {
        std::vector<int> v;
        if (const char * e = getenv("P100E_FN_LM_FFN_MIN"))
            for (const char * q = e; *q;) { v.push_back(std::max(0, atoi(q))); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
        if (v.empty()) v.push_back(0);
        return v;
    }();
    const int lmf_min = lmf_mins[(size_t) pnc_i_ % lmf_mins.size()];
    static const bool grem = getenv("P100E_FN_GROUP_REM") && atoi(getenv("P100E_FN_GROUP_REM")) != 0;
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        lmf_buf & B = lmf_[r];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        CK(cudaMemsetAsync(B.out, 0, (size_t) n * E_ * 4, S.s));
        const bool pf = S.pf_layer[il & 1] == il;
        if (pf) CK(cudaStreamWaitEvent(S.s, S.pf_ready[il & 1], 0));
        // this rank's experts and their rows, ascending expert id
        std::vector<std::vector<std::pair<int, float>>> by(NEXP_);
        for (int t = 0; t < n; ++t)
            for (int k = 0; k < NEXPU_; ++k) { const int e = ids[(size_t) t * NEXPU_ + k]; if (e >= 0) by[e].push_back({t, wts[(size_t) t * NEXPU_ + k]}); }
        if (B.cp_rec) CK(cudaEventSynchronize(B.cp));   // the previous group's table copy has read hidx / hw
        struct job { int e, hl, hh, cl; size_t off; int cnt; };
        std::vector<job> small, big;
        size_t off = 0;
        for (int pass = 0; pass < 2; ++pass)   // the small experts' rows first (contiguous: batched), then the big ones
            for (int e = 0; e < NEXP_; ++e) {
                if (by[e].empty()) continue;
                const int hl = L.hot_map[e], hh = L.hhot_map(e), cl = L.cold_map[e];
                if (hl < 0 && hh < 0 && cl < 0) continue;   // another rank's expert
                const int m = (int) by[e].size();
                if ((m < lmf_min) != (pass == 0)) continue;
                for (auto & tw : by[e]) { B.hidx[off] = tw.first; B.hw[off] = tw.second; ++off; }
                (pass == 0 ? small : big).push_back({e, hl, hh, cl, off - (size_t) m, m});
                if (L.adaptive) { L.cnt[e] += (float) m; L.rows += (int64_t) m; if (hl >= 0) L.hits += (int64_t) m; }
            }
        if (off) {
            CK(cudaMemcpyAsync(B.gidx, B.hidx, off * 4, cudaMemcpyHostToDevice, S.s));
            CK(cudaMemcpyAsync(B.gw, B.hw, off * 4, cudaMemcpyHostToDevice, S.s));
            CK(cudaEventRecord(B.cp, S.s)); B.cp_rec = true;
        }
        // an expert's gate / up / down weights: its resident slot or its record in the prefetched arena
        auto weights = [&](const job & j, fast::packed_weight & pg, fast::packed_weight & pu, fast::packed_weight & pd) {
            if (j.hl >= 0) { pg = L.hot_gate.pk[j.hl]; pu = L.hot_up.pk[j.hl]; pd = L.hot_down.pk[j.hl]; return; }
            expert_set & G = j.hh >= 0 ? L.hhot_gate : L.cold_gate;
            expert_set & U = j.hh >= 0 ? L.hhot_up : L.cold_up;
            expert_set & D = j.hh >= 0 ? L.hhot_down : L.cold_down;
            const int idx = j.hh >= 0 ? j.hh : j.cl;
            const char * dst;
            if (pf && L.adapt_q4) {
                const int pi = S.pf_idx[il & 1].empty() ? -1 : S.pf_idx[il & 1][j.e];
                if (pi < 0) throw std::runtime_error("fn_model: P100E_FN_LM_FFN: expert missing from the prefetch arena");
                dst = S.pf[il & 1] + (size_t) pi * G.stride;
            } else if (pf) dst = S.pf[il & 1] + (j.hh >= 0 ? L.pf_hh_off : 0) + (size_t) idx * G.stride;
            else throw std::runtime_error("fn_model: P100E_FN_LM_FFN: layer not prefetched");
            pg.type = G.type; pg.n_in = E_; pg.n_out = FFE_; pg.data = (void *) dst; pg.bytes = G.bytes; pg.layout = G.layout;
            pu = pg; pu.type = U.type; pu.data = (void *) (dst + (U.base - G.base)); pu.bytes = U.bytes; pu.layout = U.layout;
            pd.type = D.type; pd.n_in = FFE_; pd.n_out = E_; pd.data = (void *) (dst + (D.base - G.base)); pd.bytes = D.bytes; pd.layout = D.layout;
        };
        // small experts: batches of at most max_t x K rows through the grouped kernels (S.gath / S.qa / S.a / S.b / S.q2 /
        // S.gout / table set 0 are sized for that), each batch's rows scatter-added into B.out
        const size_t NB = (size_t) o_.max_t * NEXPU_, TABCAP = NB * 3;
        const int ng = E_ / 32, ngd = FFE_ / 32;
        typedef std::array<std::vector<fast::mv_group>, 9> wtabs;   // width -> groups (col = out = row in the batch)
        for (size_t i0 = 0; i0 < small.size();) {
            size_t i1 = i0, rows = 0;
            while (i1 < small.size() && rows + (size_t) small[i1].cnt <= NB) rows += (size_t) small[i1++].cnt;
            const size_t s0 = small[i0].off;
            std::map<int, wtabs> gt, ut, dt;
            std::map<int, int> grb, drb;
            for (size_t i = i0; i < i1; ++i) {
                fast::packed_weight pg, pu, pd;
                weights(small[i], pg, pu, pd);
                grb[pg.layout] = (int) (pg.bytes / (size_t) FFE_); drb[pd.layout] = (int) (pd.bytes / (size_t) E_);
                const int b0 = (int) (small[i].off - s0), b1 = b0 + small[i].cnt;
                auto split = [&](int lay, const std::function<void(int, int)> & emit) {
                    int q = b0;
                    if (grouped_nc_layout(lay)) {
                        for (; q + 4 <= b1; q += 4) emit(q, 4);
                        if (grem && q + 3 <= b1) { emit(q, 3); q += 3; }
                        if (grem && q + 2 <= b1) { emit(q, 2); q += 2; }
                    }
                    for (; q < b1; ++q) emit(q, 1);
                };
                split(pg.layout, [&](int q, int w) { gt[pg.layout][w].push_back({pg.data, q, q}); ut[pg.layout][w].push_back({pu.data, q, q}); });
                split(pd.layout, [&](int q, int w) { dt[pd.layout][w].push_back({pd.data, q, q}); });
            }
            const int nb = (int) rows;
            fnk::gather_rows_k<<<dim3(nb256(E_), nb), 256, 0, S.s>>>(B.x, B.gidx + s0, S.gath, E_);
            fast::matvec_quantize(S.gath, E_, nb, S.qa, S.s);
            CK(cudaStreamSynchronize(S.s));   // the previous batch's table upload has read tab_pin[0]
            fast::mv_group * hp = (fast::mv_group *) S.tab_pin[0], * dp = (fast::mv_group *) S.gtab;
            size_t pos = 0;
            struct launch_rec { int lay, w, which; size_t at, cnt; };
            std::vector<launch_rec> lr;
            auto put = [&](std::map<int, wtabs> & t, int which) {
                for (auto & lv : t) for (int w = 8; w >= 1; --w) {
                    const std::vector<fast::mv_group> & v = lv.second[w];
                    if (v.empty()) continue;
                    if (pos + v.size() > TABCAP) throw std::runtime_error("fn_model: P100E_FN_LM_FFN: table overflow");
                    memcpy(hp + pos, v.data(), v.size() * sizeof(fast::mv_group));
                    lr.push_back({lv.first, w, which, pos, v.size()}); pos += v.size();
                }
            };
            put(gt, 0); put(ut, 1); put(dt, 2);
            CK(cudaMemcpyAsync(dp, hp, pos * sizeof(fast::mv_group), cudaMemcpyHostToDevice, S.s));
            fast::a16_args a;
            a.aq = (const half2 *) S.qa; a.ads = (const half2 *) S.qa + (size_t) nb * ng * 16; a.ngroups = ng; a.nrows = (int) FFE_;
            for (const launch_rec & x : lr) if (x.which < 2) { a.row_bytes = grb[x.lay]; a.dst = x.which == 0 ? S.a : S.b; launch_grouped(x.lay, dp + x.at, (int) x.cnt, a, S.s, x.w); }
            k::silu_mul(S.a, S.b, (int64_t) nb * FFE_, S.s);
            fast::matvec_quantize(S.a, FFE_, nb, S.q2, S.s);
            fast::a16_args d;
            d.aq = (const half2 *) S.q2; d.ads = (const half2 *) S.q2 + (size_t) nb * ngd * 16; d.ngroups = ngd; d.nrows = (int) E_; d.dst = S.gout;
            for (const launch_rec & x : lr) if (x.which == 2) { d.row_bytes = drb[x.lay]; launch_grouped(x.lay, dp + x.at, (int) x.cnt, d, S.s, x.w); }
            fnk::scatter_add_rows_k<<<dim3(nb256(E_), nb), 256, 0, S.s>>>(B.out, S.gout, B.gidx + s0, B.gw + s0, E_);
            i0 = i1;
        }
        CB(cublasSetStream(S.cb, S.s));
        // P100E_FN_LM_FFN_STREAMS=K: one expert's gather + gate / up / silu / down GEMMs is ~10 thread
        // blocks of cuBLAS work at these shapes (640 x m x 2560): K experts in flight on K slot streams fill the GPU. The
        // scatter-adds stay on S.s in expert order (each waits for its expert's slot), so the sums keep their order.
        const int Ks = lmf_streams_list()[(size_t) pnc_i_ % lmf_streams_list().size()];
        if (Ks >= 2 && (int) B.sl.size() >= Ks && !big.empty()) {
            // S.s up to here (row tables, the prefetched arena, B.x): every slot starts after it
            cudaEvent_t start; CK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
            CK(cudaEventRecord(start, S.s));
            for (int k = 0; k < Ks; ++k) CK(cudaStreamWaitEvent(B.sl[k].s, start, 0));
            for (size_t ji = 0; ji < big.size(); ++ji) {
                const job & j = big[ji];
                lmf_buf::slot & q = B.sl[ji % (size_t) Ks];
                fast::packed_weight pg, pu, pd;
                weights(j, pg, pu, pd);
                const int m = j.cnt;
                if (q.fr_rec) CK(cudaStreamWaitEvent(q.s, q.fr, 0));   // the slot's previous scatter-add has read q.gd
                fnk::gather_rows_k<<<dim3(nb256(E_), m), 256, 0, q.s>>>(B.x, B.gidx + j.off, q.gx, E_);
                fast::gemm_packed_cublas32(pg, q.gx, q.ga, m, q.scr, B.scr_b, q.s, q.cb);
                fast::gemm_packed_cublas32(pu, q.gx, q.gb, m, q.scr, B.scr_b, q.s, q.cb);
                k::silu_mul(q.ga, q.gb, (int64_t) m * FFE_, q.s);
                fast::gemm_packed_cublas32(pd, q.ga, q.gd, m, q.scr, B.scr_b, q.s, q.cb);
                CK(cudaEventRecord(q.done, q.s));
                CK(cudaStreamWaitEvent(S.s, q.done, 0));
                fnk::scatter_add_rows_k<<<dim3(nb256(E_), m), 256, 0, S.s>>>(B.out, q.gd, B.gidx + j.off, B.gw + j.off, E_);
                CK(cudaEventRecord(q.fr, S.s)); q.fr_rec = true;
            }
            CK(cudaEventDestroy(start));   // (destroying a recorded event is safe: its waits are already enqueued)
            big.clear();
        }
        for (const job & j : big) {
            fast::packed_weight pg, pu, pd;
            weights(j, pg, pu, pd);
            const int m = j.cnt;
            fnk::gather_rows_k<<<dim3(nb256(E_), m), 256, 0, S.s>>>(B.x, B.gidx + j.off, B.gx, E_);
            fast::gemm_packed_cublas32(pg, B.gx, B.ga, m, B.scr, B.scr_b, S.s, S.cb);
            fast::gemm_packed_cublas32(pu, B.gx, B.gb, m, B.scr, B.scr_b, S.s, S.cb);
            k::silu_mul(B.ga, B.gb, (int64_t) m * FFE_, S.s);
            fast::gemm_packed_cublas32(pd, B.ga, B.gd, m, B.scr, B.scr_b, S.s, S.cb);
            fnk::scatter_add_rows_k<<<dim3(nb256(E_), m), 256, 0, S.s>>>(B.out, B.gd, B.gidx + j.off, B.gw + j.off, E_);
        }
        if (pf) { CK(cudaEventRecord(S.pf_free[il & 1], S.s)); S.pf_layer[il & 1] = -1; }
        if (r == 0) for (int c0 = 0; c0 < n; c0 += chunk) ffn_shared(S, 0, il, B.x + (size_t) c0 * E_, B.out + (size_t) c0 * E_, std::min(chunk, n - c0));
    }
}

bool fn_model::layer_major() {
    if (!layer_major_) return false;
    const char * why = pipe() ? "hybrid pipeline (fn-pipe)" : rexp_ ? "remote expert tier (fn-rexp)" : dump_ ? "activation dump (--ref)" : nullptr;
    if (!why) return true;
    static bool said = false;
    if (!said) { printf("fn_model: P100E_FN_LAYER_MAJOR refused with the %s: the prompt runs chunk-major\n", why); fflush(stdout); said = true; }
    return false;
}

std::vector<float> fn_model::prefill_layer_major(const std::vector<int32_t> & prompt, int chunk, bool catchup,
                                                 std::vector<std::vector<float>> * chunk_logits, double * t_catchup) {
    using clk = std::chrono::steady_clock;
    if (!layer_major()) throw std::runtime_error("fn_model: prefill_layer_major: P100E_FN_LAYER_MAJOR is off or refused here");
    const int N = (int) prompt.size();
    if (N < 1) throw std::runtime_error("fn_model: prefill_layer_major: empty prompt");
    if (!has_embed() || !has_head()) throw std::runtime_error("fn_model: prefill_layer_major: one process only");
    fn_check_tokens(prompt, VOCAB_);
    if (seq().n_past + N > o_.n_ctx) throw std::runtime_error("fn_model: context full");
    lend_reclaim_all();   // the prompt buffers back from lending before any write
    chunk = std::max(1, std::min(chunk, o_.max_t));
    const bool mtp = catchup && mtp_il_ >= 0;
    const int R = (int) rk_.size(), p_base = seq().n_past, nc = (N + chunk - 1) / chunk;
    auto piece = [&](int c) {
        return std::vector<int32_t>(prompt.begin() + (size_t) c * chunk, prompt.begin() + std::min(prompt.size(), (size_t) (c + 1) * chunk));
    };
    auto add_catchup = [&](clk::time_point a) { if (t_catchup) *t_catchup += std::chrono::duration<double>(clk::now() - a).count(); };
    if (nc == 1) {   // one chunk: nothing to reorder
        std::vector<float> L = forward_n(prompt, 1);
        if (chunk_logits) chunk_logits->push_back(L);
        const auto a = clk::now();
        if (mtp) mtp_catchup(prompt, p_base);
        if (catchup && df2_) df2_commit(p_base, N);
        add_catchup(a);
        return L;
    }
    // the prompt's wide residual rows per rank: VRAM when they fit with a margin, else pinned host (copied in and out
    // around every (layer, chunk) on the compute stream)
    const size_t all_b = (size_t) N * HCDIM_ * 4;
    constexpr size_t MARGIN = 256u << 20;
    struct acts {
        std::vector<float *> p; bool host = false, owned = true; std::vector<int> dev;
        ~acts() { if (owned) for (size_t r = 0; r < p.size(); ++r) if (p[r]) { if (host) cudaFreeHost(p[r]); else { cudaSetDevice(dev[r]); cudaFree(p[r]); } } }
    } act;
    act.p.assign(R, nullptr);
    for (auto & S : rk_) act.dev.push_back(S.dev);
    act.host = layer_major_ == 2;
    if (!act.host && !lm_act_.empty() && N <= lm_act_rows_) { act.p = lm_act_; act.owned = false; }   // the load-time rows
    else if (!act.host && !lm_act_.empty() && vram::locked())
        fprintf(stderr, "VRAM GUARD: a layer-major prompt of %d rows exceeds the %d rows reserved at load: per-prompt activations\n", N, lm_act_rows_);
    for (int r = 0; r < R && !act.host && act.owned; ++r) {
        CK(cudaSetDevice(rk_[r].dev));
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        if (fr < all_b + MARGIN || cudaMalloc(&act.p[r], all_b) != cudaSuccess) { (void) cudaGetLastError(); act.p[r] = nullptr; act.host = true; }
    }
    if (act.host) {
        for (int r = 0; r < R; ++r) if (act.p[r]) { CK(cudaSetDevice(rk_[r].dev)); CK(cudaFree(act.p[r])); act.p[r] = nullptr; }
        for (int r = 0; r < R; ++r)
            if (cudaMallocHost(&act.p[r], all_b) != cudaSuccess) { (void) cudaGetLastError(); act.p[r] = nullptr; throw std::runtime_error("fn_model: layer-major: no room for the prompt's activations (pinned host)"); }
    }
    static bool said = false;
    if (!said || o_.verbose) {
        printf("fn_model: layer-major prompt: %d rows = %d chunks of <= %d, activations %.0f MiB per rank in %s\n", N, nc, chunk,
               all_b / 1048576.0, act.host ? "pinned host RAM" : "VRAM");
        fflush(stdout); said = true;
    }
    // the scratch S.res of every rank (VRAM mode points S.res into the rank's rows per chunk; restored on every exit)
    struct res_guard { std::vector<rank_state> & rk; std::vector<float *> keep; ~res_guard() { for (size_t r = 0; r < rk.size(); ++r) rk[r].res = keep[r]; } } rg{rk_, {}};
    for (auto & S : rk_) rg.keep.push_back(S.res);
    lag_window();   // P100E_FN_ADAPT_LAG: a window
    if (adapt_async_ || adapt_q4_) promo_finalize();
    dumped_.clear();
    static const bool ptime_env = getenv("P100E_FN_PROMPT_TIME") && atoi(getenv("P100E_FN_PROMPT_TIME")) != 0;
    ptime_ = ptime_env;
    time_on_ = ptime_;
    const auto pt_wall0 = clk::now();
    const int64_t pt_h2d0 = h2d_exp_;
    int64_t pt_kvw0 = 0; for (auto & S : rk_) pt_kvw0 += S.kvs_win_bytes;
    double pt_pool_wait0 = cpu_ ? cpu_pf_wait_ms() : 0.0;
    if (ptime_) {
        tm_.clear(); time_mode_ = 1; for (double & v : pt_ffn_r_) v = 0; for (double & v : pt_attn_) v = 0; pt_alast_ = 0;
        sync_all(); tm_t0_ = clk::now();
    }
    for (int i = 0; i < N; ++i) for (int s = 0; s < 3; ++s) seq().rp[s][(size_t) p_base + i] = rot(p_base + i, s);   // as forward_n per chunk
    seq().toks.insert(seq().toks.end(), prompt.begin(), prompt.end());   // PLE n-grams read the rows before each chunk from here
    const bool prefetch = o_.prefetch_min_t > 0 && N >= o_.prefetch_min_t && rk_[0].pf[0];
    // P100E_FN_LM_FFN=rows: the routed experts once per group of chunks (fn_model.h). Needs the prefetch arenas and the
    // activations in VRAM; its buffers live for this prompt only (the CPU prompt share is off meanwhile: every own
    // non-resident record goes into the arena)
    // (a comma list cycles per layer-major prompt with the P100E_FN_PROMPT_NC lists: one load A/Bs it)
    static const std::vector<int> lmf_list = [] {
        std::vector<int> v;
        if (const char * e = getenv("P100E_FN_LM_FFN"))
            for (const char * q = e; *q;) { v.push_back(std::max(0, atoi(q))); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
        if (v.empty()) v.push_back(0);
        return v;
    }();
    const int lmf_rows = lmf_list[(size_t) pnc_i_ % lmf_list.size()];
    const int lmf_g = lmf_rows > 0 ? std::max(1, lmf_rows / chunk) : 0;
    bool big = lmf_g > 0 && prefetch && !act.host && !rexp_ && !pipe() && lmf_alloc(std::min(N, lmf_g * chunk));
    if (big && !lmf_keep_) for (auto & S : rk_) {   // keep the decode margin: give the buffers back when VRAM got short
        CK(cudaSetDevice(S.dev));
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        if (fr < MARGIN) { lmf_free(); big = false; break; }
    }
    // (buffers taken at load stay; only per-prompt ones are given back)
    struct lmf_guard { fn_model & m; bool on; ~lmf_guard() { if (on) { m.lm_ffn_active_ = false; if (!m.lmf_keep_) m.lmf_free(); } } } lg{*this, big};
    lm_ffn_active_ = big;
    if (prefetch) cpu_pf_set(chunk, N, nc);   // P100E_FN_CPU_PREFILL: each arena fill serves all nc chunks
    if (prefetch) for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); prefetch_layer(S, lb_); }
    std::vector<int> ids; std::vector<float> wts;
    std::vector<char> armed(R);
    // P100E_FN_KV_WIN_DELTA: the prompt window may be filled incrementally only inside this loop (cleared on every exit)
    struct win_guard { bool & on; std::vector<rank_state> & rk; int cur; ~win_guard() { on = false; for (auto & S : rk) S.sq[(size_t) cur].kvs_win_il = -1; } } wg{seq().lm_win, rk_, cur_};
    struct df2_lm_guard { fn_model & m; ~df2_lm_guard() { m.df2_lm_cap_ = false; } } dfg{*this};
    if (df2_ && catchup) {
        df2_lm_cap_ = true;
        df2_lm_win0_ = std::max(0, N - df2_->sliding_window());
        const size_t n_win = (size_t) (N - df2_lm_win0_);
        for (int k = 0; k < df2_->n_taps(); ++k) df2_lm_taps_[k].resize(n_win * (size_t) E_);
    }
    for (auto & S : rk_) S.sq[cur_].kvs_win_il = -1;
    seq().lm_win = true;
    for (int il = lb_; il < le_; ++il) {
        // the arena prefetched for this layer serves every chunk (ffn_grouped disarms it after each use)
        for (int r = 0; r < R; ++r) armed[r] = rk_[r].pf_layer[il & 1] == il;
        bool all_armed = true;
        for (int r = 0; r < R; ++r) all_armed = all_armed && (armed[r] || rk_[r].lw[il].host_bytes == 0);
        if (big && all_armed) {   // P100E_FN_LM_FFN: mixers chunk by chunk, then the group's routed experts at once
            for (int g0 = 0; g0 < nc; g0 += lmf_g) {
                const int g1 = std::min(nc, g0 + lmf_g), R0 = g0 * chunk, R1 = std::min(N, g1 * chunk);
                std::vector<int> gid; std::vector<float> gwt;
                gid.reserve((size_t) (R1 - R0) * NEXPU_); gwt.reserve((size_t) (R1 - R0) * NEXPU_);
                for (int c = g0; c < g1; ++c) {
                    const int c0 = c * chunk, T = std::min(chunk, N - c0);
                    const std::vector<int32_t> ch = piece(c);
                    seq().n_past = p_base + c0;
                    for (int r = 0; r < R; ++r) {
                        rank_state & S = rk_[r];
                        CK(cudaSetDevice(S.dev));
                        S.res = act.p[r] + (size_t) c0 * HCDIM_;
                        stage_pos(S, seq().n_past, T);
                        if (il == lb_) {
                            stage_embed(S, ch, seq().n_past);
                            fnk::hc_init_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.cur, S.res, E_, HC_);
                        }
                    }
                    if (ptime_) tm_mark("stage");
                    df2_lm_row0_ = c0;
                    lm_mix(il, T, ch, prefetch && c == 0, ids, wts);
                    gid.insert(gid.end(), ids.begin(), ids.end()); gwt.insert(gwt.end(), wts.begin(), wts.end());
                    for (int r = 0; r < R; ++r) {
                        rank_state & S = rk_[r];
                        CK(cudaSetDevice(S.dev));
                        CK(cudaMemcpyAsync(lmf_[r].x + (size_t) (c0 - R0) * E_, S.cur, (size_t) T * E_ * 4, cudaMemcpyDeviceToDevice, S.s));
                        CK(cudaMemcpyAsync(lmf_[r].inj + (size_t) (c0 - R0) * HC_, S.inject, (size_t) T * HC_ * 4, cudaMemcpyDeviceToDevice, S.s));
                        S.res = rg.keep[r];
                    }
                }
                for (int r = 0; r < R; ++r) if (armed[r]) rk_[r].pf_layer[il & 1] = il;   // (lm_ffn disarms the arena after each group)
                lm_ffn(il, R1 - R0, gid, gwt, chunk);
                if (ptime_) tm_mark("ffn_big");
                for (int c = g0; c < g1; ++c) {
                    const int c0 = c * chunk, T = std::min(chunk, N - c0);
                    for (int r = 0; r < R; ++r) {
                        rank_state & S = rk_[r];
                        CK(cudaSetDevice(S.dev));
                        CK(cudaMemcpyAsync(S.part, lmf_[r].out + (size_t) (c0 - R0) * E_, (size_t) T * E_ * 4, cudaMemcpyDeviceToDevice, S.s));
                    }
                    allreduce(T);
                    for (int r = 0; r < R; ++r) {
                        rank_state & S = rk_[r];
                        CK(cudaSetDevice(S.dev));
                        S.res = act.p[r] + (size_t) c0 * HCDIM_;
                        hc_combine(S, S.part, lmf_[r].inj + (size_t) (c0 - R0) * HC_, T);
                        S.res = rg.keep[r];
                    }
                }
                if (ptime_) tm_mark("allreduce");
            }
            if (ptime_) tm_mark("act_copy");
            if (o_.adapt && il + 1 < le_) adapt(true);
            vram_trace("layer-major LM_FFN layer", il);
            if (ptime_) tm_mark("adapt");
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            const int c0 = c * chunk, T = std::min(chunk, N - c0);
            const std::vector<int32_t> ch = piece(c);
            seq().n_past = p_base + c0;
            for (int r = 0; r < R; ++r) {
                rank_state & S = rk_[r];
                CK(cudaSetDevice(S.dev));
                float * rows = act.p[r] + (size_t) c0 * HCDIM_;
                if (!act.host) S.res = rows;
                stage_pos(S, seq().n_past, T);
                if (il == lb_) {
                    stage_embed(S, ch, seq().n_past);
                    fnk::hc_init_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(S.cur, S.res, E_, HC_);
                } else if (act.host) CK(cudaMemcpyAsync(S.res, rows, (size_t) T * HCDIM_ * 4, cudaMemcpyHostToDevice, S.s));
                if (armed[r]) S.pf_layer[il & 1] = il;
            }
            if (ptime_) tm_mark("stage");
            df2_lm_row0_ = c0;
            run_layer(il, T, ch, prefetch && c == 0, ids, wts);   // the next layer's prefetch starts with the first chunk
            if (ptime_) pt_ffn_mark(0, 2);
            for (int r = 0; r < R; ++r) {
                rank_state & S = rk_[r];
                CK(cudaSetDevice(S.dev));
                if (act.host) CK(cudaMemcpyAsync(act.p[r] + (size_t) c0 * HCDIM_, S.res, (size_t) T * HCDIM_ * 4, cudaMemcpyDeviceToHost, S.s));
                else S.res = rg.keep[r];
            }
        }
        // adaptive residency: one adapt step per layer pass (chunk-major takes one per chunk), so the promotions of the
        // layers done so far are read and landed while the rest of the prompt runs (one step at the end left the
        // resident set cold for decode: 44 vs 67 tok/s on the 3070 at 8K). Swaps change which copy of an expert later
        // chunks use, as between chunk-major's chunks (P100E_FN_ADAPT=0 for bit-identity).
        if (ptime_) tm_mark("act_copy");
        if (o_.adapt && il + 1 < le_) { lag_window(); adapt(true); }   // P100E_FN_ADAPT_LAG: each layer step is a window
        vram_trace("layer-major layer", il);
        if (ptime_) tm_mark("adapt");
    }
    seq().lm_win = false;
    for (auto & S : rk_) S.sq[cur_].kvs_win_il = -1;
    seq().n_past = p_base + N;
    since_adapt_ += N;
    // output mixer + LM head on rank 0 for the last row of each wanted chunk (forward_n's head with n_logits = 1)
    std::vector<float> last;
    for (int c = 0; c < nc; ++c) {
        if (!chunk_logits && c != nc - 1) continue;
        const int c0 = c * chunk, T = std::min(chunk, N - c0);
        rank_state & S = rk_[0];
        CK(cudaSetDevice(S.dev));
        float * rows = act.p[0] + (size_t) c0 * HCDIM_;
        if (act.host) CK(cudaMemcpyAsync(S.res, rows, (size_t) T * HCDIM_ * 4, cudaMemcpyHostToDevice, S.s));
        else S.res = rows;
        hc_mix(S, S.output_hc_norm, S.output_hc_down, S.output_hc_up, nullptr, S.cur, nullptr, T);
        mv(S, S.output, S.cur + (size_t) (T - 1) * E_, S.logits, 1);
        std::vector<float> l((size_t) VOCAB_);
        CK(cudaMemcpyAsync(l.data(), S.logits, l.size() * 4, cudaMemcpyDeviceToHost, S.s));
        sync_all();
        S.res = rg.keep[0];
        if (c == nc - 1) last = l;
        if (chunk_logits) chunk_logits->push_back(std::move(l));
    }
    hc_prof_flush();
    qp_flush();
    if (o_.adapt) adapt(N >= o_.prefetch_min_t);   // the last layer's step (as chunk-major after its last chunk)
    std::map<std::string, double> pt_keep;   // (the draft block's own P100E_FN_TIME report would clear tm_)
    if (ptime_) { tm_mark("head+adapt"); pt_keep = tm_; }
    const auto pt_cu0 = clk::now();
    if (mtp) {   // the draft block's catch-up per chunk, in order: h_nextn = the chunk's rows after the last trunk layer
        const auto a = clk::now();
        // P100E_FN_MTP_PF=1: the draft block's host experts are prefetched once into an arena and serve
        // every chunk's catch-up (as a trunk layer), instead of being staged per chunk. The same record bytes; it changes
        // only the drafts (the CPU prompt share may pick its experts), never the verified output.
        static const bool mtp_pf = getenv("P100E_FN_MTP_PF") && atoi(getenv("P100E_FN_MTP_PF")) != 0;
        const int mk = mtp_il_ & 1;
        std::vector<char> marm(R, 0);
        if (mtp_pf && prefetch) {
            for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); prefetch_layer(S, mtp_il_); }
            for (int r = 0; r < R; ++r) marm[r] = rk_[r].pf_layer[mk] == mtp_il_;
        }
        for (int c = 0; c < nc; ++c) {
            const int c0 = c * chunk, T = std::min(chunk, N - c0);
            for (int r = 0; r < R; ++r) {
                rank_state & S = rk_[r];
                CK(cudaSetDevice(S.dev));
                CK(cudaMemcpyAsync(S.sq[cur_].hn, act.p[r] + (size_t) c0 * HCDIM_, (size_t) T * HCDIM_ * 4, act.host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, S.s));
                if (marm[r]) S.pf_layer[mk] = mtp_il_;   // (ffn_grouped disarms the arena after each use)
            }
            mtp_catchup(piece(c), p_base + c0);
        }
        add_catchup(a);
    }
    sync_all();   // the activation rows are freed on return
    if (ptime_) {
        tm_ = pt_keep;
        tm_["mtp_catchup"] = std::chrono::duration<double, std::milli>(clk::now() - pt_cu0).count();
        const double wall = std::chrono::duration<double, std::milli>(clk::now() - pt_wall0).count();
        int64_t kvw = 0; for (auto & S : rk_) kvw += S.kvs_win_bytes;
        double tot = 0; for (auto & kv : tm_) tot += kv.second;
        printf("fn prompt time N=%d nc=%d at=%d prompt#%d NC=%d/%d LM_FFN=%d: wall %.0f ms, phases %.0f ms:", N, nc, p_base, pnc_i_, prompt_nc(false), prompt_nc(true), big ? lmf_rows : 0, wall, tot);
        for (auto & kv : tm_) printf(" %s %.0f", kv.first.c_str(), kv.second);
        printf(" | grouped-expert GPU ms per rank:");
        for (int r = 0; r < R && r < 8; ++r) printf(" %.0f", pt_ffn_r_[r]);
        CK(cudaSetDevice(rk_[0].dev)); pt_attn_mark(rk_[0], -1);
        printf(" | rank-0 attention ms: proj+store %.0f, index+select %.0f, window copy %.0f, attention %.0f, out proj %.0f",
               pt_attn_[1], pt_attn_[2], pt_attn_[3], pt_attn_[4], pt_attn_[5]);
        printf(" | host experts copied %.2f GiB, KV window %.2f GiB, pool wait %.0f ms\n", (h2d_exp_ - pt_h2d0) / 1073741824.0,
               (kvw - pt_kvw0) / 1073741824.0, (cpu_ ? cpu_pf_wait_ms() : 0.0) - pt_pool_wait0);
        fflush(stdout);
        time_on_ = false; ptime_ = false;
    }
    vram_trace("layer-major prompt end (head, catch-up)");
    if (df2_ && catchup) {
        const auto a = clk::now();
        df2_lm_cap_ = false;
        df2_lm_push(p_base, N);
        add_catchup(a);
    }
    ++pnc_i_;   // P100E_FN_PROMPT_NC list: the next prompt takes the next width
    return last;
}

void fn_model::rollback(int T, int n_keep) {
    if (n_keep < 1 || n_keep > T || T > seq().n_past) throw std::runtime_error("fn_model: rollback out of range");
    if (n_keep == T) return;
    if (T > vr_ || !has_spec_rollback()) throw std::runtime_error("fn_model: rollback needs MTP/DFlash2 and T <= verify rows (" + std::to_string(vr_) + ")");
    if (pipe() && !pipe_worker()) {   // driver: node 0 rolls back its layers with the next command
        if (seq().pend_rb_T || seq().pend_reset) pipe_cmd(0, {});   // (never two queued: flush the older one)
        seq().pend_rb_T = T; seq().pend_rb_keep = n_keep;
    }
    local_rollback(T, n_keep);
}

void fn_model::local_rollback(int T, int n_keep) {
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        const size_t ssz = (size_t) S.HVr * DK_ * DV_, csz = (size_t) S.CONVr * 3;
        const size_t idx = (size_t) (snap_shared_cap_ > 0 ? seq().snap0 : 0) + (size_t) (n_keep - 1);
        for (int il = 0; il < L_; ++il) {
            float * ss = snap_shared_cap_ > 0 ? S.sq[0].ssm_snap[il] : S.sq[cur_].ssm_snap[il];
            float * cs = snap_shared_cap_ > 0 ? S.sq[0].conv_snap[il] : S.sq[cur_].conv_snap[il];
            if (ss) {   // the state after row n_keep - 1
                CK(cudaMemcpyAsync(S.sq[cur_].ssm_state[il], ss + idx * ssz, ssz * 4, cudaMemcpyDeviceToDevice, S.s));
                CK(cudaMemcpyAsync(S.sq[cur_].conv_state[il], cs + idx * csz, csz * 4, cudaMemcpyDeviceToDevice, S.s));
            }
        }
        if (PLE_LAYER_ >= 0 && S.sq[cur_].ple_snap) {
            // history = the last PLE_HIST rows of (snapshot ++ the forward's first n_keep normalized rows, still in ple_hist)
            const int H = PLE_HIST_, q = n_keep;
            const float * nw = S.sq[cur_].ple_hist + (size_t) H * HCDIM_;
            if (q >= H) CK(cudaMemcpyAsync(S.sq[cur_].ple_hist, nw + (size_t) (q - H) * HCDIM_, (size_t) H * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
            else {
                CK(cudaMemcpyAsync(S.sq[cur_].ple_hist, S.sq[cur_].ple_snap + (size_t) q * HCDIM_, (size_t) (H - q) * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
                CK(cudaMemcpyAsync(S.sq[cur_].ple_hist + (size_t) (H - q) * HCDIM_, nw, (size_t) q * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
            }
        }
    }
    seq().n_past -= T - n_keep;
    seq().toks.resize(seq().n_past);
}

void fn_model::mtp_h_zero() {
    for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); CK(cudaMemsetAsync(S.sq[cur_].mcarry, 0, (size_t) HCDIM_ * 4, S.s)); }
}

// the draft block over T rows (tokens at p0.., h rows in S.sq[cur_].mhin on every rank); returns the last row's greedy token (-1 when
// the head is skipped). Runs the block's attention at positions p0.. with n_past = p0 (its own KV / indexer caches).

int32_t fn_model::mtp_block(const std::vector<int32_t> & tokens, int p0, bool want_logits) {
    const int T = (int) tokens.size(), il = mtp_il_;
    if (il < 0) throw std::runtime_error("fn_model: no MTP block");
    if (T < 1 || T > o_.max_t) throw std::runtime_error("fn_model: mtp_block: 1..max_t rows");
    fn_check_tokens(tokens, VOCAB_);
    if (p0 + T > o_.n_ctx) throw std::runtime_error("fn_model: context full (mtp)");
    const int saved = seq().n_past;
    seq().n_past = p0;
    if (adapt_async_ || adapt_q4_) promo_finalize();
    static const bool time_env = getenv("P100E_FN_TIME") && atoi(getenv("P100E_FN_TIME")) != 0;
    time_on_ = time_env;   // P100E_FN_TIME=1: the draft block's phases too ('fn time mtp T=..')
    if (time_on_) tm_start();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        stage_pos(S, p0, T);
        stage_embed(S, tokens, p0);
        k::rmsnorm(S.cur, L.enorm, S.a, T, E_, eps_, S.s);                                                       // e_norm [T][E]
        fnk::rmsnorm_rows_k<<<(unsigned) (T * HC_), nthreads_for(E_), 0, S.s>>>(S.sq[cur_].mhin, L.hnorm, S.xn, E_, HC_, eps_);   // h_norm [T][HC][E]
        fnk::mtp_concat_k<<<dim3(nb256(2 * E_), T * HC_), 256, 0, S.s>>>(S.a, S.xn, S.mcat, E_, HC_);         // [T*HC][2E]
        for (int r0 = 0; r0 < T * HC_; r0 += o_.max_t) {   // eh_proj in slabs of <= max_t rows (the GEMM scratch is sized for max_t)
            const int n = std::min(o_.max_t, T * HC_ - r0);
            mv(S, L.eh_proj, S.mcat + (size_t) r0 * 2 * E_, S.res + (size_t) r0 * E_, n);                      // res [T][HC][E]
        }
    }
    std::vector<int> ids; std::vector<float> wts;
    if (time_on_) tm_mark("mtp_in");
    run_layer(il, T, tokens, false, ids, wts);
    int32_t best = -1;
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        CK(cudaMemcpyAsync(S.sq[cur_].mself, S.res + (size_t) (T - 1) * HCDIM_, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
    if (want_logits) {
        rank_state & S = rk_[0];
        CK(cudaSetDevice(S.dev));
        layer_w & L = S.lw[il];
        hc_mix(S, L.hc_head_norm, L.hc_head_down, L.hc_head_up, nullptr, S.cur, nullptr, T);
        // P100E_FN_DRAFT_VOCAB: the subset head (row j = token dh_ids_[j]); P100E_FN_GPU_ARGMAX: the pick on the GPU
        const bool sub = !dh_ids_.empty();
        const int n = sub ? (int) dh_ids_.size() : VOCAB_;
        const float * x = S.cur + (size_t) (T - 1) * E_;
        if (sub) gemm_pk(S, dh_pk_, dh_raw_, x, S.logits, 1);
        else mv(S, S.output, x, S.logits, 1);
        int32_t j;
        const bool want_p = mtp_tau_ > 0.0f;   // P100E_FN_MTP_TAU: the draft length needs the pick's probability
        if (gpu_argmax_on()) {
            argmax_launch(S.logits, 1, n);
            if (want_p) {
                fnk::pmax_k<<<1, 1024, 0, S.s>>>(S.logits, n, am_out_, am_p_);
                CK(cudaMemcpyAsync(am_ph_, am_p_, 4, cudaMemcpyDeviceToHost, S.s));
            }
            sync_all();
            j = am_h_[0];
            if (want_p) seq().draft_p = am_ph_[0];
        } else {
            std::vector<float> l((size_t) n);
            CK(cudaMemcpyAsync(l.data(), S.logits, l.size() * 4, cudaMemcpyDeviceToHost, S.s));
            sync_all();
            j = host_argmax(l.data(), n);
            if (want_p) { double z = 0; for (float v : l) z += std::exp((double) v - l[(size_t) j]); seq().draft_p = (float) (1.0 / z); }
        }
        best = sub ? dh_ids_[j] : j;
        if (mtp_stats_on()) {   // P100E_FN_MTP_STATS=1: the full head's logits of this draft row (debug, slower)
            mv(S, S.output, x, S.logits + VOCAB_, 1);
            mtp_dbg_logits_.resize((size_t) VOCAB_);
            CK(cudaMemcpyAsync(mtp_dbg_logits_.data(), S.logits + VOCAB_, (size_t) VOCAB_ * 4, cudaMemcpyDeviceToHost, S.s));
            CK(cudaStreamSynchronize(S.s));
        }
        if (sub && dh_check_on()) {   // P100E_FN_DRAFT_VOCAB_CHECK=1: does the full head pick the same draft? (debug, slower)
            mv(S, S.output, x, S.logits + VOCAB_, 1);
            std::vector<float> l((size_t) VOCAB_);
            CK(cudaMemcpyAsync(l.data(), S.logits + VOCAB_, l.size() * 4, cudaMemcpyDeviceToHost, S.s));
            CK(cudaStreamSynchronize(S.s));
            const int32_t full = host_argmax(l.data(), VOCAB_);
            ++g_dh_check[0];
            if (full == best) ++g_dh_check[1];
            if (std::binary_search(dh_ids_.begin(), dh_ids_.end(), full)) ++g_dh_check[2];
        }
    } else sync_all();
    if (time_on_) {
        tm_mark("mtp_head");
        tm_flush();
        double tot = 0; for (auto & kv : tm_) tot += kv.second;
        printf("fn time mtp T=%d: total %.1f ms:", T, tot);
        for (auto & kv : tm_) printf(" %s %.1f", kv.first.c_str(), kv.second);
        printf("\n"); fflush(stdout);
        time_on_ = false;
    }
    hc_prof_flush();
    qp_flush();
    seq().n_past = saved;
    return best;
}

int32_t fn_model::mtp_run(const std::vector<int32_t> & tokens, int p0, int hsrc) {
    const int T = (int) tokens.size();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        if (hsrc == MTP_H_MAIN) CK(cudaMemcpyAsync(S.sq[cur_].mhin, S.sq[cur_].hn, (size_t) T * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        else CK(cudaMemcpyAsync(S.sq[cur_].mhin, hsrc == MTP_H_SELF ? S.sq[cur_].mself : S.sq[cur_].mcarry, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
    return mtp_block(tokens, p0, true);
}

void fn_model::mtp_catchup(const std::vector<int32_t> & tokens, int p0) {
    const int T = (int) tokens.size();
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        CK(cudaMemcpyAsync(S.sq[cur_].mhin, S.sq[cur_].mcarry, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
        if (T > 1) CK(cudaMemcpyAsync(S.sq[cur_].mhin + HCDIM_, S.sq[cur_].hn, (size_t) (T - 1) * HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
    mtp_block(tokens, p0, false);
    for (auto & S : rk_) {   // the carry for the next chunk / the first draft: h of the chunk's last row
        CK(cudaSetDevice(S.dev));
        CK(cudaMemcpyAsync(S.sq[cur_].mcarry, S.sq[cur_].hn + (size_t) (T - 1) * HCDIM_, (size_t) HCDIM_ * 4, cudaMemcpyDeviceToDevice, S.s));
    }
}

std::vector<int32_t> fn_model::generate_mtp(const std::vector<int32_t> & prompt, int n_gen, int chunk, int k, mtp_stats & st) {
    using clk = std::chrono::steady_clock;
    if (mtp_il_ < 0 && !df2_) throw std::runtime_error("fn_model: generate_mtp needs the MTP block or P100E_FN_DFLASH2");
    if (k < 1 || k > vr_ - 1) throw std::runtime_error("fn_model: mtp k must be 1.." + std::to_string(vr_ - 1) + " (P100E_FN_MTP_ROWS)");
    chunk = std::max(1, std::min(chunk, o_.max_t));
    std::vector<int32_t> out;
    if (seq().n_past == 0) { if (mtp_il_ >= 0) mtp_h_zero(); if (df2_) df2_reset(); }
    std::vector<float> L;
    ple_prefetch(prompt);
    if (!prompt.empty() && layer_major()) {   // P100E_FN_LAYER_MAJOR: every chunk layer by layer, then the catch-ups
        const auto a = clk::now();
        double tc = 0;
        L = prefill_layer_major(prompt, chunk, true, nullptr, &tc);
        st.t_prompt += std::chrono::duration<double>(clk::now() - a).count() - tc;
        st.t_catchup += tc;
    } else
    for (size_t c0 = 0; c0 < prompt.size(); c0 += chunk) {
        const std::vector<int32_t> ch(prompt.begin() + c0, prompt.begin() + std::min(prompt.size(), c0 + chunk));
        const int p0 = seq().n_past;
        auto a = clk::now();
        L = forward_n(ch, 1);
        st.t_prompt += std::chrono::duration<double>(clk::now() - a).count();
        a = clk::now();
        if (df2_) {
            const int win0 = std::max(0, (int) prompt.size() - df2_->sliding_window());
            if ((int) c0 + (int) ch.size() > win0) df2_commit(p0, (int) ch.size());
        } else {
            mtp_catchup(ch, p0);
        }
        st.t_catchup += std::chrono::duration<double>(clk::now() - a).count();
    }
    if (L.empty() || n_gen < 1) return out;
    int32_t last = host_argmax(L.data(), VOCAB_);
    out.push_back(last);
    int N = seq().n_past;   // position of `last` (not yet through the trunk)

    if (df2_) {
        // Clean-room DFlash2 parallel block-diffusion loop (1 pass -> up to 7 drafts)
        static const bool early_ple = ple_async_on() && (!getenv("P100E_FN_PLE_PREFETCH") || atoi(getenv("P100E_FN_PLE_PREFETCH")) != 0);
        const int max_k = std::min(k, (int) fn_dflash2::N_DRAFTS);
        std::vector<int32_t> drafts;
        const bool df2_stats = getenv("P100E_FN_DF2_STATS") && atoi(getenv("P100E_FN_DF2_STATS")) != 0;
        int df2_hist[fn_dflash2::N_DRAFTS + 1] = {};
        struct df2_stats_print {
            bool on; const int * h;
            ~df2_stats_print() {
                if (!on) return;
                printf("fn_dflash2 stats: steps by drafts accepted in a row (0..7):");
                for (int i = 0; i <= fn_dflash2::N_DRAFTS; ++i) printf(" %d", h[i]);
                printf("\n");
            }
        } df2_sp{df2_stats, df2_hist};
        auto make_drafts = [&](int32_t anchor, int pos0) {
            int32_t dt[fn_dflash2::N_DRAFTS];
            float dp[fn_dflash2::N_DRAFTS];
            const auto a = clk::now();
            df2_draft(anchor, pos0, dt, dp);
            st.t_draft += std::chrono::duration<double>(clk::now() - a).count();
            st.n_draft++;
            const float conf = df2_conf_ > 0.0f ? df2_conf_ : mtp_tau_;
            drafts.assign(1, dt[0]);
            double cum = dp[0];
            for (int j = 1; j < max_k; ++j) {
                cum *= dp[j];
                if (conf > 0.0f && cum < conf) { st.n_dropped += (max_k - j); break; }
                drafts.push_back(dt[j]);
            }
            if (early_ple) {
                std::vector<int32_t> b{anchor};
                b.insert(b.end(), drafts.begin(), drafts.end());
                ple_prefetch(b);
            }
        };
        make_drafts(last, N);
        while ((int) out.size() < n_gen) {
            std::vector<int32_t> batch{last};
            batch.insert(batch.end(), drafts.begin(), drafts.end());
            const int T = (int) batch.size();
            const auto a = clk::now();
            std::vector<int32_t> g;
            forward_n(batch, T, &g);
            st.t_verify += std::chrono::duration<double>(clk::now() - a).count();
            int acc = 0;
            while (acc < (int) drafts.size() && g[acc] == drafts[acc]) ++acc;
            if (df2_stats) ++df2_hist[acc];   // P100E_FN_DF2_STATS: how many drafts in a row each step accepted
            if (df2_stats && atoi(getenv("P100E_FN_DF2_STATS")) >= 2 && st.steps < 40) {   // 2: the first steps in full
                printf("fn_dflash2 step %d pos %d anchor %d acc %d | drafts:", st.steps, N, last, acc);
                for (int32_t d : drafts) printf(" %d", d);
                printf(" | verify:");
                for (int32_t v : g) printf(" %d", v);
                printf("\n");
            }
            const int32_t nt = g[acc];
            st.steps++; st.drafted += (int) drafts.size(); st.accepted += acc;
            const int n_keep = acc + 1;
            const int q = std::min(n_keep, n_gen - (int) out.size());
            rollback(T, q);
            for (int i = 0; i < acc && (int) out.size() < n_gen; ++i) out.push_back(drafts[i]);
            if ((int) out.size() < n_gen) out.push_back(nt);
            if ((int) out.size() >= n_gen) break;
            const auto ac = clk::now();
            df2_commit(N, n_keep);
            st.t_catchup += std::chrono::duration<double>(clk::now() - ac).count();
            N += n_keep;
            last = nt;
            make_drafts(last, N);
        }
        return out;
    }
    const bool dbg = mtp_stats_on();
    std::vector<mtp_dbg_row> drow;   // P100E_FN_MTP_STATS: the full-head rows of the current drafts
    auto drun = [&](const std::vector<int32_t> & t, int p0, int src) {
        const auto a = clk::now();
        const int32_t r = mtp_run(t, p0, src);
        st.t_draft += std::chrono::duration<double>(clk::now() - a).count();
        st.n_draft++;
        if (dbg) drow.push_back(mtp_dbg_take(mtp_dbg_logits_, r));
        return r;
    };
    std::vector<int32_t> drafts;
    // P100E_FN_PLE_ASYNC=1: the next verify batch is [last, d0, d1, ..]; each token's PLE rows are asked from the disk
    // as soon as it is known (while the remaining drafts run), so the verify's PLE layer finds them in the page cache
    static const bool early_ple = ple_async_on() && (!getenv("P100E_FN_PLE_PREFETCH") || atoi(getenv("P100E_FN_PLE_PREFETCH")) != 0);
    auto pf_batch = [&](int32_t lt) {
        if (!early_ple) return;
        std::vector<int32_t> b{lt};
        b.insert(b.end(), drafts.begin(), drafts.end());
        ple_prefetch(b);   // rows of positions seq().n_past.. (seq().n_past = the position of lt here)
    };
    // P100E_FN_MTP_TAU: the first draft is always kept; draft j > 0 only while prod p_0..p_j >= tau (p = the draft head's
    // top-1 probability); the draft that falls below is dropped and the chain stops (the 27B's --p100e-mtp-tau rule)
    auto chain = [&](int32_t d0, int N0) {
        if (dbg && !drow.empty()) drow.erase(drow.begin(), drow.end() - 1);   // keep d0's row
        drafts.assign(1, d0);
        double cum = seq().draft_p;
        pf_batch(last);
        for (int j = 1; j < k; ++j) {
            const int32_t d = drun({drafts.back()}, N0 + j, MTP_H_SELF);
            cum *= seq().draft_p;
            if (mtp_tau_ > 0.0f && cum < mtp_tau_) { if (dbg && !drow.empty()) drow.pop_back(); st.n_dropped++; break; }
            drafts.push_back(d);
            pf_batch(last);
        }
    };
    chain(drun({last}, N, MTP_H_READY), N);
    while ((int) out.size() < n_gen) {
        std::vector<int32_t> batch{last};
        batch.insert(batch.end(), drafts.begin(), drafts.end());
        const int T = (int) batch.size();
        auto a = clk::now();
        std::vector<int32_t> g;   // the trunk's greedy token of each of the T rows (P100E_FN_GPU_ARGMAX: picked on the GPU)
        forward_n(batch, T, &g);
        st.t_verify += std::chrono::duration<double>(clk::now() - a).count();
        int acc = 0;
        while (acc < (int) drafts.size() && g[acc] == drafts[acc]) ++acc;
        // test hook (pipe / rollback identity runs on layer-limited models, where drafts rarely match): accept counts
        // cycle through the given list (clamped to the drafts) whatever matched; the output is then NOT greedy
        static const std::vector<int> force_acc = [] { std::vector<int> v; if (const char * e = getenv("P100E_FN_MTP_FORCE_ACC")) for (const char * p = e; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; }();
        if (!force_acc.empty()) acc = std::min((int) drafts.size(), std::max(0, force_acc[(size_t) st.steps % force_acc.size()]));
        const int32_t nt = g[acc];
        if (dbg && drow.size() == drafts.size()) {   // one line per verify step (P100E_FN_MTP_STATS)
            printf("mtpdbg acc=%d k=%d", acc, (int) drafts.size());
            for (int j = 0; j < (int) drafts.size(); ++j) {
                const mtp_dbg_row & r = drow[(size_t) j];
                printf(" | p=%.4f top=%.4f same=%d", r.p_draft, r.p_top1, (int) (r.full_top1 == drafts[(size_t) j]));
                if (j == acc) {   // the first miss: where was the trunk's token?
                    const int rk = mtp_dbg_rank(r.l, g[j]);
                    const int incut = dh_ids_.empty() ? 1 : (int) std::binary_search(dh_ids_.begin(), dh_ids_.end(), g[j]);
                    printf(" miss rank=%d incut=%d fullhit=%d", rk, incut, (int) (r.full_top1 == g[j]));
                }
            }
            printf("\n");
        }
        st.steps++; st.drafted += (int) drafts.size(); st.accepted += acc;
        std::vector<int32_t> acct(drafts.begin(), drafts.begin() + acc);
        acct.push_back(nt);
        const int q = std::min((int) acct.size(), n_gen - (int) out.size());
        rollback(T, q);
        for (int i = 0; i < q; ++i) out.push_back(acct[i]);
        if ((int) out.size() >= n_gen) break;
        // draft block catch-up over the accepted rows (positions N+1..N+acc+1, h = the verify's hn rows), then new drafts
        const int32_t d0 = drun(acct, N + 1, MTP_H_MAIN);
        N += acc + 1;
        last = nt;
        chain(d0, N);
    }
    if (g_dh_check[0])
        printf("draft head check: %lld drafts, %lld same pick as the full head, %lld with the full head's pick inside the subset\n",
               g_dh_check[0], g_dh_check[1], g_dh_check[2]);
    return out;
}

std::vector<float> fn_model::forward1(int32_t token) { return forward_n({token}, 1); }

int32_t fn_model::forward1_argmax(int32_t token) {
    std::vector<int32_t> g;   // P100E_FN_GPU_ARGMAX: picked on the GPU, else on the host from the logits (same rule)
    forward_n({token}, 1, &g);
    return g.empty() ? 0 : g[0];
}

// the shipped draft vocabulary next to the running program, or ""
static std::string default_draft_vocab_path() {
    char buf[4096] = {0};
#ifdef _WIN32
    const unsigned long n = GetModuleFileNameA(nullptr, buf, (unsigned long) sizeof buf - 1);
    if (n == 0 || n >= sizeof buf - 1) return "";
#else
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return "";
    buf[n] = 0;
#endif
    std::string dir(buf);
    const size_t cut = dir.find_last_of("/\\");
    if (cut == std::string::npos) return "";
    dir.resize(cut);
    const char * name = "qwen38_fr65k.txt";
    for (const std::string & p : {dir + "/draft_vocab/" + name, dir + "/../tools/draft_vocab/" + name, dir + "/../../tools/draft_vocab/" + name}) {
        if (FILE * fp = fopen(p.c_str(), "r")) { fclose(fp); return p; }
    }
    return "";
}

// P100E_FN_DRAFT_VOCAB=<file>: '#' lines (optional "# vocab_hash 0x..", "# vocab_tokens N": checked against the GGUF's
// tokenizer.ggml.tokens, FNV-1a 64 over each token's bytes + a 0 byte, as tools/draft_vocab.py), then token ids one per
// line, most frequent first; the first P100E_FN_DRAFT_VOCAB_N (default 65536, rounded down to a multiple of 64) are kept
void fn_model::draft_vocab_init() {
    // default: unset = the shipped list tools/draft_vocab/qwen38_fr65k.txt, looked up next to the program
    // (<exe dir>/draft_vocab/, <exe dir>/../tools/draft_vocab/); not found = full head, no error. "0" = full head. The
    // vocab_hash line keeps another model's vocabulary on the full head.
    const char * f = getenv("P100E_FN_DRAFT_VOCAB");
    if (!has_spec_rollback() || (f && (!*f || strcmp(f, "0") == 0))) return;
    std::string auto_path;
    if (!f) {
        auto_path = default_draft_vocab_path();
        if (auto_path.empty()) return;
        f = auto_path.c_str();
    }
    int n = 65536;
    if (const char * e = getenv("P100E_FN_DRAFT_VOCAB_N")) n = atoi(e);
    FILE * fp = fopen(f, "r");
    if (!fp) throw std::runtime_error(std::string("fn_model: P100E_FN_DRAFT_VOCAB: cannot open ") + f);
    std::vector<int32_t> ids;
    unsigned long long want_hash = 0;
    long long want_n = -1;
    char line[512];
    while (fgets(line, sizeof line, fp)) {
        if (line[0] == '#') { sscanf(line, "# vocab_hash %llx", &want_hash); sscanf(line, "# vocab_tokens %lld", &want_n); continue; }
        char * end = nullptr;
        const long v = strtol(line, &end, 10);
        if (end != line) ids.push_back((int32_t) v);
    }
    fclose(fp);
    if (const gguf_value * tv = g_.get("tokenizer.ggml.tokens"); tv && (want_hash || want_n >= 0)) {
        uint64_t h = 1469598103934665603ull;
        for (const auto & t : tv->arr_str) { for (unsigned char c : t) { h ^= c; h *= 1099511628211ull; } h ^= 0; h *= 1099511628211ull; }
        if ((want_hash && h != want_hash) || (want_n >= 0 && want_n != (long long) tv->arr_str.size())) {
            fprintf(stderr, "fn_model: P100E_FN_DRAFT_VOCAB %s was made for another vocabulary (hash %016llx, GGUF %016llx): full draft head\n",
                    f, want_hash, (unsigned long long) h);
            return;
        }
    }
    n = std::min<int>(n, (int) ids.size());
    n -= n % 64;
    if (n <= 0 || n >= VOCAB_) { printf("fn_model: draft head: full (%d tokens)\n", VOCAB_); return; }
    ids.resize(n);
    std::sort(ids.begin(), ids.end());
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= VOCAB_ || (i && ids[i] == ids[i - 1])) throw std::runtime_error(std::string("fn_model: P100E_FN_DRAFT_VOCAB: bad or repeated id in ") + f);
    dh_ids_ = std::move(ids);
    printf("fn_model: draft head over %d of %d tokens (%s)\n", n, VOCAB_, f);
}

void fn_model::reset() {
    if (pipe() && !pipe_worker()) { seq().pend_reset = true; seq().pend_rb_T = 0; }   // node 0 resets with the next command
    local_reset();
}

void fn_model::local_reset() {
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        for (int il = 0; il < NL_; ++il) {
            if (S.sq[cur_].conv_state[il]) CK(cudaMemsetAsync(S.sq[cur_].conv_state[il], 0, (size_t) S.CONVr * 3 * 4, S.s));
            if (S.sq[cur_].ssm_state[il]) CK(cudaMemsetAsync(S.sq[cur_].ssm_state[il], 0, (size_t) S.HVr * DK_ * DV_ * 4, S.s));
        }
        if (S.sq[cur_].ple_hist) CK(cudaMemsetAsync(S.sq[cur_].ple_hist, 0, (size_t) (PLE_HIST_ + o_.max_t) * HCDIM_ * 4, S.s));
        if (S.sq[cur_].mcarry) CK(cudaMemsetAsync(S.sq[cur_].mcarry, 0, (size_t) HCDIM_ * 4, S.s));
    }
    sync_all();
    if (cur_ > 0 && qsa_) {
        for (auto & S : rk_) { CK(cudaSetDevice(S.dev)); shrink_kblk(S, cur_); }
    }
    seq().n_past = 0; seq().toks.clear();
    seq().rope_delta = 0; seq().mm_seen = false; seq().mm = nullptr;
    seq().spans.clear();
    if (df2_) df2_->reset(cur_);
}

// ---- Clean-room DFlash2 helpers ----

void fn_model::df2_init() {
    for (int & s : df2_tap_slot_) s = -1;
    df2_ = std::make_unique<fn_dflash2>();
    df2_->load(df2_dir_, rk_[0].dev, df2_q4_, std::max(1, o_.n_seq));
    if (df2_->hidden_size() != E_) throw std::runtime_error("fn_model: DFlash2 hidden_size mismatch");
    const auto & taps = df2_->tap_layers();
    for (size_t k = 0; k < taps.size() && k < 8; ++k) {
        if (taps[k] < 0 || taps[k] >= L_ || taps[k] >= 64)
            throw std::runtime_error("fn_model: DFlash2 tap layer out of range");
        df2_tap_slot_[taps[k]] = (int) k;
    }
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    for (size_t k = 0; k < taps.size(); ++k) {
        CK(cudaMalloc(&df2_taps_[k], (size_t) o_.max_t * E_ * sizeof(float)));
    }
    CK(cudaMalloc(&df2_emb_d_, (size_t) fn_dflash2::BLOCK_SIZE * E_ * sizeof(float)));
    // Pre-fill rows 1..7 with embed(mask_token_id) once at load time
    const gguf_tensor * emb = g_.find("token_embd.weight");
    const size_t erow = emb->nbytes / emb->ne[1];
    const int32_t mtok = df2_->mask_token_id();
    CK(cudaMemcpyAsync(S.qstage, emb->data + (size_t) mtok * erow, erow, cudaMemcpyHostToDevice, S.s));
    dequant_f32(emb->type, S.qstage, df2_emb_d_ + E_, E_, S.s);
    for (int i = 2; i < fn_dflash2::BLOCK_SIZE; ++i) {
        CK(cudaMemcpyAsync(df2_emb_d_ + (size_t) i * E_, df2_emb_d_ + E_, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, S.s));
    }
    CK(cudaStreamSynchronize(S.s));
}

void fn_model::df2_tap_capture(rank_state & S, int il, int T) {
    if (!df2_ || il < 0 || il >= 64) return;
    const int slot = df2_tap_slot_[il];
    if (slot < 0) return;
    // RadixArk/Qwen4-35B-A3B-Dflash2 was trained on layer (target+1)'s block-input (S.cur, post hc_mix).
    // P100E_FN_DF2_TAP_MEAN=1 (for older Flash-Next checkpoints): mean over HC streams of S.res instead.
    static const bool tap_mean = getenv("P100E_FN_DF2_TAP_MEAN") && atoi(getenv("P100E_FN_DF2_TAP_MEAN")) != 0;
    const bool mean = tap_mean && HCDIM_ == (int64_t) HC_ * E_;
    if (mean) df2_hc_mean(S.res, df2_taps_[slot], T, E_, HC_, S.s);
    const float * src = mean ? df2_taps_[slot] : S.cur;
    if (!df2_lm_cap_) {
        if (!mean) CK(cudaMemcpyAsync(df2_taps_[slot], S.cur, (size_t) T * E_ * sizeof(float), cudaMemcpyDeviceToDevice, S.s));
    } else {
        const int r0 = std::max(df2_lm_row0_, df2_lm_win0_);
        const int r1 = df2_lm_row0_ + T;
        if (r1 > r0) {
            const int off_src = r0 - df2_lm_row0_;
            const int off_dst = r0 - df2_lm_win0_;
            const int cnt = r1 - r0;
            CK(cudaMemcpyAsync(df2_lm_taps_[slot].data() + (size_t) off_dst * E_,
                               src + (size_t) off_src * E_,
                               (size_t) cnt * E_ * sizeof(float), cudaMemcpyDeviceToHost, S.s));
        }
    }
}

void fn_model::df2_lm_push(int p_base, int N) {
    if (!df2_) return;
    const int n_win = N - df2_lm_win0_;
    if (n_win <= 0) return;
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    CK(cudaStreamSynchronize(S.s));
    const int nt = df2_->n_taps();
    const int slab = std::min(o_.max_t, 64);
    for (int off = 0; off < n_win; off += slab) {
        const int m = std::min(slab, n_win - off);
        for (int k = 0; k < nt; ++k) {
            CK(cudaMemcpyAsync(df2_taps_[k], df2_lm_taps_[k].data() + (size_t) off * E_,
                               (size_t) m * E_ * sizeof(float), cudaMemcpyHostToDevice, S.s));
        }
        df2_->push_context_planes(df2_taps_, p_base + df2_lm_win0_ + off, m, S.s, cur_);
    }
    CK(cudaStreamSynchronize(S.s));
    for (int k = 0; k < nt; ++k) { std::vector<float>().swap(df2_lm_taps_[k]); }
}

void fn_model::df2_reset() {
    if (df2_) df2_->reset(cur_);
}

void fn_model::df2_commit(int pos0, int n) {
    if (!df2_ || n <= 0) return;
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    const float * planes[8] = {};
    const int nt = df2_->n_taps();
    const size_t row_off = (size_t) seq().df2_row0 * (size_t) E_;
    for (int k = 0; k < nt; ++k) planes[k] = df2_taps_[k] + row_off;
    df2_->push_context_planes(planes, pos0, n, S.s, cur_);
}

void fn_model::df2_draft(int32_t anchor_tok, int pos0, int32_t out_tok[7], float out_prob[7]) {
    if (!df2_) throw std::runtime_error("fn_model: df2_draft called without DFlash2");
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    const gguf_tensor * emb = g_.find("token_embd.weight");
    const size_t erow = emb->nbytes / emb->ne[1];
    CK(cudaMemcpyAsync(S.qstage, emb->data + (size_t) anchor_tok * erow, erow, cudaMemcpyHostToDevice, S.s));
    dequant_f32(emb->type, S.qstage, df2_emb_d_, E_, S.s);
    const fast::packed_weight & head_pk = (!dh_ids_.empty() && !dh_raw_) ? dh_pk_ : S.output.pk;
    const int32_t * head_vocab = (!dh_ids_.empty() && !dh_raw_) ? dh_ids_.data() : nullptr;
    df2_->draft(anchor_tok, pos0, df2_emb_d_, head_pk, head_vocab, S.logits, S.mv_scratch, out_tok, out_prob, S.s, cur_);
}

// ---- sequence slots (docs/FN_MULTICHAT.md piece 2: time-sliced, test only) ----
void fn_model::use_slot(int s) {
    if (s < 0 || s >= (int) sq_.size()) throw std::runtime_error("fn_model: use_slot " + std::to_string(s) + ": only " + std::to_string(sq_.size()) + " slots (opts::n_seq)");
    cur_ = s;   // streams are per rank and serial: work queued for the previous slot stays ordered before the next call
}

int fn_model::kblk_init_blocks() const {
    if (!qsa_) return 0;
    const int NB = o_.n_ctx / RATIO_ + 1;
    static const int step_cells = [] {
        if (const char * v = getenv("P100E_FN_MC_KBLK_STEP")) return std::max(0, atoi(v));
        return 16384;   // default: grow extra slots' indexer keys on demand in 16K-cell (22 MiB) steps
    }();
    if (step_cells <= 0 || o_.n_ctx <= step_cells) return NB;
    return std::min(NB, step_cells / RATIO_ + 1);
}

void fn_model::ensure_kblk(rank_state & S, int slot, int need_blocks) {
    if (!qsa_ || slot <= 0 || slot >= (int) S.sq.size()) return;
    fn_seq_dev & D = S.sq[(size_t) slot];
    if (need_blocks <= D.kblk_cap) return;
    const int NB = o_.n_ctx / RATIO_ + 1;
    const int step_b = std::max(1, kblk_init_blocks() - 1);
    const int new_cap = std::min(NB, ((need_blocks + step_b - 1) / step_b) * step_b + 1);
    if (new_cap <= D.kblk_cap) return;
    CK(cudaStreamSynchronize(S.s));
    const size_t copy_bytes = (size_t) D.kblk_cap * IDX_D_ * 4;
    const size_t new_bytes = (size_t) new_cap * IDX_D_ * 4;
    for (int il = 0; il < NL_; ++il) {
        if (!owns(il) || !S.lw[(size_t) il].attn) continue;
        float * nw = nullptr;
        CK(cudaMalloc(&nw, new_bytes));
        if (D.kblk[il] && copy_bytes > 0) CK(cudaMemcpy(nw, D.kblk[il], copy_bytes, cudaMemcpyDeviceToDevice));
        if (D.kblk[il]) cudaFree(D.kblk[il]);
        D.kblk[il] = nw;
    }
    D.kblk_cap = new_cap;
}

void fn_model::shrink_kblk(rank_state & S, int slot) {
    if (!qsa_ || slot <= 0 || slot >= (int) S.sq.size()) return;
    fn_seq_dev & D = S.sq[(size_t) slot];
    const int init_b = kblk_init_blocks();
    if (D.kblk_cap <= init_b) return;
    CK(cudaStreamSynchronize(S.s));
    const size_t bytes = (size_t) init_b * IDX_D_ * 4;
    for (int il = 0; il < NL_; ++il) {
        if (!owns(il) || !S.lw[(size_t) il].attn) continue;
        if (D.kblk[il]) { cudaFree(D.kblk[il]); D.kblk[il] = nullptr; }
        CK(cudaMalloc(&D.kblk[il], bytes));
    }
    D.kblk_cap = init_b;
}

// slots 1..n_seq-1 of every rank: the same buffers and sizes as the primary slot's in load() (plain allocations after the
// byte plan and the VRAM lock, not counted by them; small n_ctx only). The primary slot's allocations are untouched.
void fn_model::seq_alloc_extra() {
    const int n = o_.n_seq;
    if (pipe()) throw std::runtime_error("fn_model: n_seq > 1 is not supported in pipe mode");
    sq_.resize((size_t) n);
    // host state sized at load for the primary slot only (the constructor's rp assign): every extra slot needs the same
    for (int q = 1; q < n; ++q) for (auto & v : sq_[(size_t) q].rp) v.assign((size_t) o_.n_ctx + vr_, 0);
    const size_t T = (size_t) o_.max_t;
    const int NB = qsa_ ? o_.n_ctx / RATIO_ + 1 : 0;
    const int NB_init = kblk_init_blocks();
    // the planned per-slot footprint (the same formulas as the allocations below; the printed breakdown). The sizes are
    // per rank (the head split): rank 0's counts stand for every rank (an uneven split only changes the per-rank total)
    rank_state & S0 = rk_[0];
    int n_att = 0, n_gdn = 0;
    for (int il = 0; il < NL_; ++il) { if (!owns(il)) continue; if (S0.lw[(size_t) il].attn) ++n_att; else ++n_gdn; }
    const double cell_b = (double) S0.HKVr * (double) qsa::kv_row_bytes(kv_mode_, HD_);
    const int exc = kvs_cells(1);   // slots 1..: the extra-slot KV cache cells
    double d_kv = 0, d_kblk = 0, d_ktail = 0, d_ple = 0, d_mtp = 0, d_blk = 0, d_conv = 0, d_ssm = 0, d_snap = 0;
    if (kvs_cells_ > 0) d_kv = 2.0 * exc * cell_b * n_att;
    else d_kv = 2.0 * o_.n_ctx * cell_b * n_att;
    if (qsa_) { d_kblk = (double) NB_init * IDX_D_ * 4 * n_att; d_ktail = (double) qring_ * IDX_D_ * 4 * n_att; d_blk = 3.0 * NB * 4; }
    if (PLE_LAYER_ >= 0) d_ple = (double) (PLE_HIST_ + T) * HCDIM_ * 4 + (has_spec_rollback() ? (double) PLE_HIST_ * HCDIM_ * 4 : 0.0);
    if (mtp_il_ >= 0) d_mtp = 2.0 * T * HCDIM_ * 4 + 2.0 * HCDIM_ * 4;
    for (int il = 0; il < NL_; ++il) {
        if (!owns(il)) continue;
        if (S0.lw[(size_t) il].attn) continue;
        d_conv += (double) S0.CONVr * 3 * 4;
        d_ssm += (double) S0.HVr * DK_ * DV_ * 4;
        if (has_spec_rollback() && snap_shared_cap_ == 0) d_snap += (double) (vr_ - 1) * (S0.HVr * DK_ * DV_ * 4 + S0.CONVr * 3 * 4);
    }
    const double MiB = 1048576.0;
    const std::string kvnote = kvs_cells_ > 0 ? (" (" + std::to_string(exc) + " cells)") : "";
    printf("fn_model: extra slot plan (per rank, ctx %d, max_t %d, %d attention + %d gdn layers): KV cache %.1f MiB%s, indexer keys %.1f MiB, indexer tail %.1f MiB, PLE hist + snap %.1f MiB, MTP hn/mhin %.1f MiB, blk_rpos %.2f MiB, conv state %.2f MiB, ssm state %.2f MiB, rollback snaps %.2f MiB => ~%.1f MiB VRAM per slot\n",
           o_.n_ctx, o_.max_t, n_att, n_gdn, d_kv / MiB, kvnote.c_str(), d_kblk / MiB, d_ktail / MiB,
           d_ple / MiB, d_mtp / MiB, d_blk / MiB, d_conv / MiB, d_ssm / MiB, d_snap / MiB,
           (d_kv + d_kblk + d_ktail + d_ple + d_mtp + d_blk + d_conv + d_ssm + d_snap) / MiB);
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        CK(cudaDeviceSynchronize());
        size_t f0 = 0, t0 = 0; CK(cudaMemGetInfo(&f0, &t0));
        size_t host = 0;
        S.sq.resize((size_t) n);
        for (int q = 1; q < n; ++q) {
            fn_seq_dev & D = S.sq[(size_t) q];
            D.kc.assign(NL_, nullptr); D.vc.assign(NL_, nullptr); D.conv_state.assign(NL_, nullptr); D.ssm_state.assign(NL_, nullptr);
            D.kblk.assign(NL_, nullptr); D.ktail.assign(NL_, nullptr);
            D.kh.assign(NL_, nullptr); D.vh.assign(NL_, nullptr); D.kvs_bslot.assign(NL_, nullptr); D.kvs_cnt.assign(NL_, nullptr);
            D.kvs_cnt_h.assign(NL_, nullptr); D.kvs_ev.assign(NL_, nullptr); D.kvs.assign(NL_, kvs_layer{});
            D.conv_snap.assign(NL_, nullptr); D.ssm_snap.assign(NL_, nullptr);
            if (PLE_LAYER_ >= 0) { CK(cudaMalloc(&D.ple_hist, (PLE_HIST_ + T) * HCDIM_ * 4)); CK(cudaMemset(D.ple_hist, 0, (PLE_HIST_ + T) * HCDIM_ * 4)); }
            D.kv_cells = kvs_cells(q);   // this slot's KV VRAM cache cells (slots 1..: the extra-slot size)
            if (mtp_il_ >= 0) {
                CK(cudaMalloc(&D.hn, T * HCDIM_ * 4)); CK(cudaMalloc(&D.mhin, T * HCDIM_ * 4));
                CK(cudaMalloc(&D.mcarry, (size_t) HCDIM_ * 4)); CK(cudaMemset(D.mcarry, 0, (size_t) HCDIM_ * 4));
                CK(cudaMalloc(&D.mself, (size_t) HCDIM_ * 4));
            }
            if (has_spec_rollback() && PLE_LAYER_ >= 0) CK(cudaMalloc(&D.ple_snap, (size_t) PLE_HIST_ * HCDIM_ * 4));
            if (qsa_) { CK(cudaMalloc(&D.blk_rpos, (size_t) 3 * NB * 4)); CK(cudaMemset(D.blk_rpos, 0, (size_t) 3 * NB * 4)); }
            for (int il = 0; il < NL_; ++il) {
                if (!owns(il)) continue;
                if (S.lw[(size_t) il].attn) {
                    const size_t cell_bytes = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_);
                    if (kvs_cells_ > 0) {
                        const int nc = D.kv_cells;   // whole blocks: the ring below fits (kvs_ring_ is clamped to NCB - 1)
                        CK(cudaMalloc(&D.kc[il], (size_t) nc * cell_bytes)); CK(cudaMalloc(&D.vc[il], (size_t) nc * cell_bytes));
                        for (char ** h : {&D.kh[il], &D.vh[il]}) {
                            CK(cudaHostAlloc((void **) h, (size_t) o_.n_ctx * cell_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
                            void * d = nullptr;
                            CK(cudaHostGetDevicePointer(&d, *h, 0));
                            if (d != (void *) *h) throw std::runtime_error("fn_model: KV streaming needs unified addressing (mapped host pointer differs)");
                            host += (size_t) o_.n_ctx * cell_bytes;
                        }
                        CK(cudaMalloc(&D.kvs_bslot[il], (size_t) NB * 4)); CK(cudaMemset(D.kvs_bslot[il], 0xff, (size_t) NB * 4));
                        CK(cudaMalloc(&D.kvs_cnt[il], (size_t) NB * 4)); CK(cudaMemset(D.kvs_cnt[il], 0, (size_t) NB * 4));
                        CK(cudaHostAlloc((void **) &D.kvs_cnt_h[il], (size_t) NB * 4, cudaHostAllocDefault));
                        CK(cudaEventCreateWithFlags(&D.kvs_ev[il], cudaEventDisableTiming));
                        auto & K = D.kvs[il];
                        K.bslot.assign(NB, -1); K.owner.assign(nc / RATIO_, -1); K.score.assign(NB, 0.0f);
                    } else {
                        CK(cudaMalloc(&D.kc[il], (size_t) o_.n_ctx * cell_bytes)); CK(cudaMalloc(&D.vc[il], (size_t) o_.n_ctx * cell_bytes));
                    }
                    if (qsa_) {
                        CK(cudaMalloc(&D.kblk[il], (size_t) NB_init * IDX_D_ * 4));
                        CK(cudaMalloc(&D.ktail[il], (size_t) qring_ * IDX_D_ * 4));
                        D.kblk_cap = NB_init;
                    }
                } else {
                    CK(cudaMalloc(&D.conv_state[il], (size_t) S.CONVr * 3 * 4)); CK(cudaMemset(D.conv_state[il], 0, (size_t) S.CONVr * 3 * 4));
                    CK(cudaMalloc(&D.ssm_state[il], (size_t) S.HVr * DK_ * DV_ * 4)); CK(cudaMemset(D.ssm_state[il], 0, (size_t) S.HVr * DK_ * DV_ * 4));
                    if (has_spec_rollback() && snap_shared_cap_ == 0) {
                        CK(cudaMalloc(&D.ssm_snap[il], (size_t) (vr_ - 1) * S.HVr * DK_ * DV_ * 4));
                        CK(cudaMalloc(&D.conv_snap[il], (size_t) (vr_ - 1) * S.CONVr * 3 * 4));
                    }
                }
            }
        }
        CK(cudaDeviceSynchronize());
        size_t f1 = 0; CK(cudaMemGetInfo(&f1, &t0));
        printf("fn_model: n_seq %d (test only): rank %d: %d extra slots took %.1f MiB VRAM (%.1f MiB per slot) + %.1f MiB pinned host; %.0f MiB free now\n",
               n, (int) (&S - rk_.data()), n - 1, (f0 - f1) / 1048576.0, (f0 - f1) / 1048576.0 / (n - 1), host / 1048576.0, f1 / 1048576.0);
    }
    batch_alloc();   // forward_batch / mtp_batch: the batch's argmax and draft-probability rows (rank 0, < 1 MiB)
}

void fn_model::seq_dev_free(fn_seq_dev & D) {
    for (auto * v : {&D.conv_state, &D.ssm_state, &D.kblk, &D.ktail, &D.conv_snap, &D.ssm_snap}) for (float * p : *v) if (p) cudaFree(p);
    for (auto * v : {&D.kc, &D.vc}) for (void * p : *v) if (p) cudaFree(p);
    for (auto * v : {&D.kh, &D.vh}) for (char * p : *v) if (p) cudaFreeHost(p);
    for (int32_t * p : D.kvs_bslot) if (p) cudaFree(p);
    for (uint32_t * p : D.kvs_cnt) if (p) cudaFree(p);
    for (uint32_t * p : D.kvs_cnt_h) if (p) cudaFreeHost(p);
    for (cudaEvent_t e : D.kvs_ev) if (e) cudaEventDestroy(e);
    for (float * p : {D.ple_hist, D.hn, D.mhin, D.mcarry, D.mself, D.ple_snap}) if (p) cudaFree(p);
    if (D.blk_rpos) cudaFree(D.blk_rpos);
    D = fn_seq_dev{};
}

void fn_model::ple_rowids(const std::vector<int32_t> & tokens, int p0, std::vector<int64_t> & rowid) const {
    const int T = (int) tokens.size();
    rowid.assign((size_t) T * PLE_HEADS_, 0);
    std::vector<int64_t> ctx(PLE_NGRAM_);
    for (int i = 0; i < T; ++i) {
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < PLE_NGRAM_; ++s) {
            const int p = p0 + i - s;   // absolute position of the predecessor
            int64_t t = -1;
            if (!cut && p >= 0) t = p < p0 ? (p < (int) seq().toks.size() ? seq().toks[p] : -1) : tokens[p - p0];
            cut = cut || t < 0 || t == ple_eos_;
            ctx[s] = cut ? ple_eos_ : t;
        }
        for (int n = 2; n <= PLE_NGRAM_; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[j];
            const int base = (n - 2) * PLE_PER_;
            for (int g = 0; g < PLE_PER_; ++g) {
                const int h = base + g;
                rowid[(size_t) i * PLE_HEADS_ + h] = (int64_t) (mixed % (uint64_t) ple_vocab_[h]) + ple_off_[h];
            }
        }
    }
}

void fn_model::ple_prefetch(const std::vector<int32_t> & tokens) {
    if (PLE_LAYER_ < 0 || tokens.empty() || !owns(PLE_LAYER_)) return;   // pipe driver: the PLE layer is on node 0
    static const bool on = !getenv("P100E_FN_PLE_PREFETCH") || atoi(getenv("P100E_FN_PLE_PREFETCH")) != 0;
    if (!on) return;
    const gguf_tensor * tab = g_.find("per_layer_token_embd.weight");
    if (!tab || !tab->data) return;
    if (ple_th_.joinable()) ple_th_.join();
    std::vector<int64_t> rowid;
    ple_rowids(tokens, seq().n_past, rowid);
    const size_t rb = tensor_nbytes(tab->type, tab->ne) / (size_t) tab->ne[1];
    const uint8_t * base = tab->data;
    ple_th_ = std::thread([rowid = std::move(rowid), base, rb]() {
        constexpr size_t BATCH = 2048;   // rows per call: the first chunk's rows are queued first
#ifndef _WIN32
        if (!ple_async_on()) return;   // Linux: madvise readahead only with P100E_FN_PLE_ASYNC=1
#endif
        for (size_t k0 = 0; k0 < rowid.size(); k0 += BATCH) ple_willneed(base, rowid.data() + k0, std::min(BATCH, rowid.size() - k0), rb);
    });
}

// P100E_FN_PROMPT_TIME: which = 0 records rank r's start event, 1 its end event (no host wait: the other rank's launches
// follow at once); which = 2 (after the layer, every stream synchronized) adds each rank's gap to pt_ffn_r_[r].
// The caller has set rank r's device (0 / 1).
void fn_model::pt_ffn_mark(int r, int which) {
    if (which == 2) {
        if (pt_ev_.empty() || !pt_rec_) return;
        for (size_t q = 0; q < rk_.size() && q < 8; ++q) {
            float ms = 0; CK(cudaSetDevice(rk_[q].dev)); CK(cudaEventElapsedTime(&ms, pt_ev_[2 * q], pt_ev_[2 * q + 1]));
            pt_ffn_r_[q] += ms;
        }
        pt_rec_ = false;
        return;
    }
    if (r >= 8) return;
    if ((int) pt_ev_.size() < 2 * (int) rk_.size()) {
        int prev = 0; CK(cudaGetDevice(&prev));
        pt_ev_.assign(2 * rk_.size(), nullptr);
        for (size_t q = 0; q < rk_.size(); ++q) { CK(cudaSetDevice(rk_[q].dev)); CK(cudaEventCreate(&pt_ev_[2 * q])); CK(cudaEventCreate(&pt_ev_[2 * q + 1])); }
        CK(cudaSetDevice(prev));
    }
    CK(cudaEventRecord(pt_ev_[2 * r + which], rk_[r].s));
    if (which == 1 && r + 1 == (int) rk_.size()) pt_rec_ = true;
}

// P100E_FN_PROMPT_TIME: rank 0's attention split. Point 0 starts a layer's attention; points 1..5 close segments (a point
// the path skips, e.g. 3 without the window, folds its time into the next one). The elapsed times are read at the next
// point 0 or at the end of the prompt (pt < 0): events, no host wait while launching.
void fn_model::pt_attn_mark(rank_state & S, int pt) {
    if (pt_aev_.empty()) { pt_aev_.resize(6); for (auto & e : pt_aev_) CK(cudaEventCreate(&e)); }
    if (pt <= 0) {   // read the previous layer's points
        if (pt_alast_ > 0) {
            CK(cudaEventSynchronize(pt_aev_[pt_alast_]));
            int prev = 0;
            for (int q = 1; q <= pt_alast_; ++q) {
                if (!pt_aset_[q]) continue;
                float ms = 0; CK(cudaEventElapsedTime(&ms, pt_aev_[prev], pt_aev_[q]));
                pt_attn_[q] += ms; prev = q;
            }
        }
        pt_alast_ = 0; for (bool & b : pt_aset_) b = false;
        if (pt < 0) return;
    }
    CK(cudaEventRecord(pt_aev_[pt], S.s));
    pt_aset_[pt] = true; pt_alast_ = std::max(pt_alast_, pt);
}

void fn_model::tm_start() {
    tm_.clear();
    tm_ev_.clear();
    static const int mode = getenv("P100E_FN_TIME") ? atoi(getenv("P100E_FN_TIME")) : 0;
    time_mode_ = mode;
    tm_t0_ = std::chrono::steady_clock::now();
    if (time_mode_ == 2) tm_mark("");   // the start event
}
void fn_model::tm_flush() {
    if (time_mode_ != 2 || tm_ev_.empty()) return;
    CK(cudaSetDevice(rk_[0].dev));
    CK(cudaEventSynchronize(tm_ev_.back().second));
    for (size_t i = 1; i < tm_ev_.size(); ++i) {
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, tm_ev_[i - 1].second, tm_ev_[i].second));
        tm_[tm_ev_[i].first] += ms;
    }
    tm_ev_.clear();
}
void fn_model::tm_mark(const char * phase) {
    if (time_mode_ == 2) {
        const size_t i = tm_ev_.size();
        int prev = 0; CK(cudaGetDevice(&prev));   // callers keep launching on their rank's device
        CK(cudaSetDevice(rk_[0].dev));
        if (i >= tm_pool_.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); tm_pool_.push_back(e); }
        CK(cudaEventRecord(tm_pool_[i], rk_[0].s));
        tm_ev_.push_back({phase, tm_pool_[i]});
        CK(cudaSetDevice(prev));
        return;
    }
    sync_all();
    const auto t = std::chrono::steady_clock::now();
    tm_[phase] += std::chrono::duration<double, std::milli>(t - tm_t0_).count();
    tm_t0_ = t;
}

// ---- multimodal rows ----
// rotary position stream s (0 t, 1 h, 2 w) of a cell: the staged chunk's row, a fed row's record, or (rows not fed yet:
// text continuing after the context) cell - seq().rope_delta
int fn_model::rot(int cell, int s) const {
    if (seq().mm && cell >= seq().mm_p0 && cell < seq().mm_p0 + seq().mm_n) { const mm_row & r = seq().mm[cell - seq().mm_p0]; return s == 0 ? r.t : s == 1 ? r.h : r.w; }
    if (cell < seq().n_past && cell < (int) seq().rp[s].size()) return seq().rp[s][cell];
    return cell - seq().rope_delta;
}

// S.pos = cell index (QSA visibility), S.rpos = rotary streams of rows p0..p0+T-1, S.sq[cur_].blk_rpos = the first cell's rotary
// streams of every block completed by these rows
void fn_model::stage_pos(rank_state & S, int p0, int T, int row0) {
    std::vector<int32_t> pos(T), rp((size_t) 3 * T);
    for (int i = 0; i < T; ++i) { pos[i] = p0 + i; for (int s = 0; s < 3; ++s) rp[(size_t) s * T + i] = rot(p0 + i, s); }
    CK(cudaMemcpyAsync(S.pos + row0, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice, S.s));
    for (int s = 0; s < 3; ++s) CK(cudaMemcpyAsync(S.rpos + (size_t) s * o_.max_t + row0, rp.data() + (size_t) s * T, (size_t) T * 4, cudaMemcpyHostToDevice, S.s));
    if (qsa_) {
        const int NB = o_.n_ctx / RATIO_ + 1, b0 = p0 / RATIO_, b1 = (p0 + T) / RATIO_, n = b1 - b0;
        if (n > 0) {
            std::vector<int32_t> bp((size_t) 3 * n);
            for (int b = b0; b < b1; ++b) for (int s = 0; s < 3; ++s) bp[(size_t) s * n + (b - b0)] = rot(b * RATIO_, s);
            for (int s = 0; s < 3; ++s) CK(cudaMemcpyAsync(S.sq[cur_].blk_rpos + (size_t) s * NB + b0, bp.data() + (size_t) s * n, (size_t) n * 4, cudaMemcpyHostToDevice, S.s));
        }
    }
}

// token rows: embedding table rows dequantized into S.cur; the staged chunk's image rows: the encoder's f32 rows
void fn_model::stage_embed(rank_state & S, const std::vector<int32_t> & tokens, int p0) {
    const int T = (int) tokens.size();
    const gguf_tensor * emb = g_.find("token_embd.weight");
    const size_t erow = emb->nbytes / emb->ne[1];
    for (int i = 0; i < T; ++i)
        CK(cudaMemcpyAsync((char *) S.qstage + i * erow, emb->data + (size_t) tokens[i] * erow, erow, cudaMemcpyHostToDevice, S.s));
    dequant_f32(emb->type, S.qstage, S.cur, (int64_t) T * E_, S.s);
    // (the staged rows may cover several chunks, a layer-major forward_mm: chunk p0 reads its part)
    if (seq().mm && p0 >= seq().mm_p0 && p0 + T <= seq().mm_p0 + seq().mm_n)
        for (int i = 0; i < T; ++i) {
            const mm_row & r = seq().mm[p0 - seq().mm_p0 + i];
            if (r.embd) CK(cudaMemcpyAsync(S.cur + (size_t) i * E_, r.embd, (size_t) E_ * 4, cudaMemcpyHostToDevice, S.s));
        }
}

// rope of T rows x [H][D]: plain NEOX at the t stream until an image has been fed (bit-identical to the text-only
// engine), then interleaved M-RoPE over the three streams (text rows: t = h = w, the same rotation)
void fn_model::rope_rows(rank_state & S, float * x, int T, int H, int D) {
    // (brow0_: a batched forward's sequence ropes its own rows, x already points at them; 0 otherwise)
    if (!seq().mm_seen) { k::rope_neox(x, S.rpos + brow0_, T, H, D, NROT_, rope_base_, S.s); return; }
    fast::mrope_pos m; m.p = S.rpos + brow0_; m.stride = o_.max_t; m.s0 = msec_[0]; m.s1 = msec_[1]; m.s2 = msec_[2]; m.sect = msect_;
    k::rope_mrope(x, m, T, H, D, NROT_, rope_base_, S.s);
}
void fn_model::rope_blocks(rank_state & S, float * kb, int b0, int n) {
    const int NB = o_.n_ctx / RATIO_ + 1;
    if (!seq().mm_seen) { k::rope_neox(kb, S.sq[cur_].blk_rpos + b0, n, 1, IDX_D_, NROT_, rope_base_, S.s); return; }
    fast::mrope_pos m; m.p = S.sq[cur_].blk_rpos + b0; m.stride = NB; m.s0 = msec_[0]; m.s1 = msec_[1]; m.s2 = msec_[2]; m.sect = msect_;
    k::rope_mrope(kb, m, n, 1, IDX_D_, NROT_, rope_base_, S.s);
}

std::vector<float> fn_model::forward_mm(const std::vector<mm_in> & pieces, const std::function<void(int, const std::vector<int32_t> &)> & after_chunk,
                                        int lm_chunk, bool lm_catchup) {
    if (pipe()) throw std::runtime_error("fn pipe: images (forward_mm) are not supported over the pipeline yet");
    std::vector<mm_row> rows;
    std::vector<int> next_text;   // rotary position of the next text token if the call ended after e rows (-1 inside an image)
    std::vector<mm_span> spans;   // this call's images (seq().spans once their rows are fed)
    int rn = seq().n_past - seq().rope_delta;
    next_text.push_back(rn);
    for (const auto & p : pieces) {
        if (p.embd) {
            if (p.nx < 1 || p.ny < 1) throw std::runtime_error("fn_model: forward_mm: empty image");
            if (p.n_embd != E_)
                throw std::runtime_error("fn_model: forward_mm: image rows are " + std::to_string(p.n_embd) + " wide, the model's are " +
                                         std::to_string(E_) + " (an mmproj of another model?)");
            const int n = p.nx * p.ny, rn_after = rn + std::max(p.nx, p.ny);
            const int c0 = seq().n_past + (int) rows.size();
            spans.push_back(mm_span{c0, n, p.nx, rn, (c0 + n) - rn_after});
            for (int i = 0; i < n; ++i) {
                rows.push_back(mm_row{img_tok_, p.embd + (size_t) i * E_, rn, rn + i / p.nx, rn + i % p.nx});
                next_text.push_back(i + 1 < n ? -1 : rn_after);
            }
            rn = rn_after;
        } else {
            for (int i = 0; i < p.n_tok; ++i) { rows.push_back(mm_row{p.tokens[i], nullptr, rn, rn, rn}); ++rn; next_text.push_back(rn); }
        }
    }
    const int N = (int) rows.size();
    if (N < 1) throw std::runtime_error("fn_model: forward_mm: empty prompt");
    if (seq().n_past + N > o_.n_ctx) throw std::runtime_error("fn_model: context full");
    seq().spans.insert(seq().spans.end(), spans.begin(), spans.end());   // (a failed call: the caller resets the model)
    std::vector<float> L;
    std::vector<int32_t> all(N);
    for (int i = 0; i < N; ++i) all[i] = rows[i].tok;
    ple_prefetch(all);
    // the whole call layer-major (engine_fn's text prompts run this way; chunk-major read an image
    // prompt at about half the text speed on the P100s: every chunk streamed every layer's host experts again)
    if (lm_chunk > 0 && N > lm_chunk && layer_major()) {
        const int p_base = seq().n_past;
        seq().mm = rows.data(); seq().mm_p0 = p_base; seq().mm_n = N; seq().mm_seen = true;
        try {
            L = prefill_layer_major(all, lm_chunk, lm_catchup);
        } catch (...) { seq().mm = nullptr; throw; }
        seq().mm = nullptr;
        if (next_text[(size_t) N] >= 0) seq().rope_delta = seq().n_past - next_text[(size_t) N];
        return L;
    }
    for (int c0 = 0; c0 < N; c0 += o_.max_t) {
        const int c = std::min(o_.max_t, N - c0), p0 = seq().n_past;
        std::vector<int32_t> toks(c);
        for (int i = 0; i < c; ++i) toks[i] = rows[(size_t) c0 + i].tok;
        seq().mm = rows.data() + c0; seq().mm_p0 = p0; seq().mm_n = c; seq().mm_seen = true;
        try {
            L = forward_n(toks, 1);
            if (next_text[(size_t) c0 + c] >= 0) seq().rope_delta = seq().n_past - next_text[(size_t) c0 + c];
            if (after_chunk) after_chunk(p0, toks);
        } catch (...) { seq().mm = nullptr; throw; }
        seq().mm = nullptr;
    }
    return L;
}


// =====================================================================================================================
// Hybrid pipeline over two machines (see fn_model.h): byte plan, connect / agree, driver commands,
// worker loop, residual handoff.
// =====================================================================================================================

double fn_model::ram_reserve_bytes() const {
    if (o_.ram_reserve_mb >= 0) return o_.ram_reserve_mb * 1048576.0;
    if (const char * e = getenv("P100E_RAM_RESERVE_MB"); e && *e) return std::max(0.0, atof(e)) * 1048576.0;
#ifdef _WIN32
    return 12288 * 1048576.0;
#else
    return 6144 * 1048576.0;
#endif
}

double fn_model::host_free_bytes() {
    if (const char * e = getenv("P100E_FN_HOST_FREE_MB")) return atof(e) * 1048576.0;   // planning override (tests)
#ifdef _WIN32
    MSX_ m{};
    m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) return (double) m.ullAvailPhys;
    return 0;
#else
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    double kb = 0;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
    fclose(f);
    return kb * 1024.0;
#endif
}

std::vector<double> fn_model::gpu_free_per_rank(const std::vector<int> & devices) {
    std::vector<double> fr(devices.size(), 0.0);
    const char * ov = getenv("P100E_FN_GPU_FREE_MB");   // planning override (tests): MiB per rank, comma separated
    for (size_t r = 0; r < devices.size(); ++r) {
        CK(cudaSetDevice(devices[r]));
        size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        const int share = (int) std::count(devices.begin(), devices.end(), devices[r]);   // ranks on one GPU (tests) split it
        fr[r] = (double) f / share;
    }
    if (ov) {
        std::string s = ov;
        size_t r = 0, p = 0;
        while (r < fr.size() && p <= s.size()) {
            const size_t q = s.find(',', p);
            const std::string v = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
            if (!v.empty()) fr[r] = std::min(fr[r], atof(v.c_str()) * 1048576.0);
            ++r;
            if (q == std::string::npos) break;
            p = q + 1;
        }
    }
    return fr;
}

namespace {
bool fn_small_suffix(const std::string & s) {   // tensors that load() reads through small() (f32 copies)
    static const char * k[] = {"hc_attn_norm.weight", "hc_attn_inject.weight", "hc_ffn_norm.weight", "hc_ffn_inject.weight",
                               "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight",
                               "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ffn_gate_inp_shexp.weight",
                               "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight", "ple_norm_key.weight",
                               "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"};
    for (const char * x : k) if (s == x) return true;
    return false;
}
bool fn_upload_suffix(const std::string & s) {   // tensors that load() packs with upload_weight / _rows / _cols
    static const char * k[] = {"hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "attn_q.weight",
                               "attn_k.weight", "attn_v.weight", "attn_output.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
                               "attn_qkv.weight", "ssm_out.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight",
                               "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                               "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", "ple_key.weight",
                               "ple_value.weight"};
    for (const char * x : k) if (s == x) return true;
    return false;
}
bool fn_tp_suffix(const std::string & s) {   // split by heads across the ranks when the dense split is on
    static const char * k[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_qkv.weight",
                               "ssm_out.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight"};
    for (const char * x : k) if (s == x) return true;
    return false;
}
// device bytes upload_raw makes of a tensor: narrow quantized rows are dequantized to f16
double fn_upload_bytes(const gguf_tensor * t) {
    const bool fl = t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16;
    if (t->type == GGML_TYPE_Q8_0 && t->ne[0] % 256 != 0 && hc_q8n_on() && fnhc::q8n_ok(t->ne[0])) return (double) fnhc::q8n_row_bytes(t->ne[0]) * (double) t->ne[1];
    if (!fl && t->ne[0] % 256 != 0) return (double) t->nelements() * 2;
    return (double) t->nbytes;
}
}

// Per rank r of a node running layers [l0, l1) (+ head + draft block when l1 == L): what load() allocates on its GPU
// (the same formulas), the resident expert slots (adaptive layers: request -1 = auto = what fits that GPU after
// everything else), and the node's pinned host RAM (host expert records of its layers, staging, the promotion ring).
// The PLE table and the token embedding are read from the memory-mapped file (page cache: not counted).
fn_model::node_plan fn_model::plan_node(int l0, int l1, bool embed, const std::vector<double> & gpu_free,
                                        const std::vector<int> & slots_req, double host_free, bool pipe_mode, double reserve) const {
    (void) embed;
    node_plan P;
    const int R = (int) gpu_free.size();
    const bool head = l1 == L_;
    const bool tp = o_.tp && R > 1 && H_ % R == 0 && HKV_ % R == 0 && HK_ % R == 0 && HV_ % R == 0 &&
                    ((int64_t) (H_ / R) * HD_) % 256 == 0 && ((int64_t) (HV_ / R) * DV_) % 256 == 0 && (HV_ / R) % 4 == 0;
    const int d = tp ? R : 1;
    const int HKVr = HKV_ / d, HVr = HV_ / d, CONVr = 2 * (HK_ / d) * DK_ + HVr * DV_;
    const size_t T = (size_t) std::max(o_.max_t, 1), NR = T * NEXPU_;
    const double MiB = 1048576.0;
    auto al = [](double b) { return std::ceil(b / 256.0) * 256.0; };
    std::vector<int> layers;
    for (int il = l0; il < l1; ++il) layers.push_back(il);
    if (head && mtp_il_ >= 0) layers.push_back(mtp_il_);
    // fixed buffers (load(): staging, scratch, activations at max_t rows)
    const double wide = (double) T * std::max({2 * H_ * HD_, CONV_C_, HCDIM_, 4 * E_}) * 4;
    double fixed = (double) ((((size_t) o_.stage_mb) << 20) & ~(size_t) 511) + 64 * MiB + 6 * wide + 2.0 * T * HCDIM_ * 4 +
                   3.0 * T * E_ * 4 + (double) T * HC_ * 4 + (double) T * NEXP_ * 4 + (double) std::min<size_t>(T, FN_MAX_LOGITS) * VOCAB_ * 4 +
                   4.0 * T * 4 + 2.0 * NR * 4 + 2.0 * 3 * NR * sizeof(fast::mv_group) + (double) fast::matvec_scratch_bytes(FFE_, (int) NR) +
                   (double) fast::matvec_scratch_bytes(E_, (int) NR) + 3.0 * NR * 4 + (double) NR * E_ * 4 + (double) NR * std::max(E_, FFE_) * 4 +
                   (double) fast::matvec_scratch_bytes(std::max({HCDIM_, CONV_C_, 2 * H_ * HD_, E_}), 8) +
                   (double) std::max(fast::gemm_scratch_min_bytes(HCDIM_, (int) T), (size_t) 96 << 20);
    if (PLE_LAYER_ >= 0) fixed += (double) (PLE_HIST_ + T) * HCDIM_ * 4 + (double) T * E_ * 4;
    if (mtp_il_ >= 0) fixed += 2.0 * T * HCDIM_ * 4 + 2.0 * HCDIM_ * 4 + (double) T * HC_ * 2 * E_ * 4 + (PLE_LAYER_ >= 0 ? (double) PLE_HIST_ * HCDIM_ * 4 : 0);
    int n_att = 0;
    for (int il : layers) if ((il + 1) % full_attn_interval_ == 0 || il == mtp_il_) ++n_att;
    if (qsa_) {
        const double NB = o_.n_ctx / RATIO_ + 1;
        fixed += 3 * NB * 4 + (double) T * IDX_D_ * 4 + (double) T * IDX_H_ * IDX_D_ * 4 + (double) QSA_SL_ * IDX_H_ * NB * 4 + (double) QSA_SL_ * NB * 4 +
                 (double) T * QSA_W_ * 4 + (double) T * 4;
    }
    if (kv_mode_ != 0 && n_att > 0) fixed += 2.0 * ((qsa_ ? QSA_W_ : o_.n_ctx) + o_.max_t) * HKVr * HD_ * 4;
    const double kvs_cell = (double) HKVr * qsa::kv_row_bytes(kv_mode_, HD_);
    if (kvs_cells_ > 0 && n_att > 0)   // KV streaming: batch staging, resolved rows, counters, the prompt window (all layers share them)
        fixed += 2.0 * T * kvs_cell + (double) T * QSA_W_ * 4 + 32 + (kvs_gather_ ? 2.0 * vr_ * QSA_W_ * kvs_cell : 0.0) + (kvs_win_ ? 2.0 * std::ceil((double) o_.n_ctx * kvs_cell / 2097152.0) * 2097152.0 : 0.0);
    const double margin = 384 * MiB;   // cuBLAS workspace, the CUDA runtime's own allocations, fragmentation
    // cudaMalloc hands out whole 2 MiB pages for allocations of a MiB and more (smaller ones share pages): measured
    // on the 3070, every dense upload of a layer took its size rounded up to 2 MiB, ~12-24 MiB per layer
    // above the file bytes, i.e. ~0.6-1.1 GiB over 49 layers -- the overrun behind the auto-slot OOMs at the prefetch
    // arenas (the arenas themselves are counted below)
    auto pg = [](double b) { return b >= 1048576.0 ? std::ceil(b / 2097152.0) * 2097152.0 : b; };
    // the layer-major prompt buffers vram_prealloc() takes at load (activations, LM_FFN groups + slots)
    double lock_b = 0;
    if (o_.prompt_rows > 0 && layer_major_ == 1 && !pipe_mode && o_.rexp_listen.empty() && !dump_) {
        const double N = (double) std::max(o_.prompt_rows, o_.max_t);
        lock_b += pg(N * HCDIM_ * 4);
        const int cap = lmf_cap_for(o_.prompt_rows);
        if (cap > 0) {
            const double c = cap, scr = pg((double) std::max(fast::gemm_packed_scratch_bytes(E_, FFE_, cap), fast::gemm_packed_scratch_bytes(FFE_, E_, cap)));
            lock_b += 4 * pg(c * E_ * 4) + pg(c * HC_ * 4) + 2 * pg(c * FFE_ * 4) + 2 * pg(c * NEXPU_ * 4) + scr;
            int K = 0;
            for (int k : lmf_streams_list()) K = std::max(K, k);
            if (K >= 2) lock_b += K * (2 * pg(c * E_ * 4) + 2 * pg(c * FFE_ * 4) + scr + 8 * MiB);   // + each slot's cuBLAS handle
        }
    }
    P.rk.assign(R, rank_plan{});
    double host = 0, ring = 0;
    for (int r = 0; r < R; ++r) {
        rank_plan & q = P.rk[r];
        q.buf = fixed + margin + lock_b;
        q.lock_b = lock_b;
        q.free = gpu_free[r];
        // VRAM another program takes on this GPU after the load (the vision encoder) plus, for auto
        // slots, the free VRAM wanted after everything; both stay outside the model
        q.keep_free = (r < (int) o_.reserve_mb.size() ? std::max(0.0, o_.reserve_mb[(size_t) r]) * MiB : 0.0) +
                      (o_.free_target_mb > 0 ? o_.free_target_mb * MiB : 0.0);
        double per_slot = 0;   // bytes of one resident slot in every adaptive layer of this rank
        double host_r = 0, pf_max = 0, fixed_res = 0;
        int max_own = 0, n_adapt = 0;
        const int dflt = o_.hot_per_rank > 0 ? o_.hot_per_rank : 72;
        const int req = r < (int) slots_req.size() ? slots_req[r] : dflt;   // -1 = auto
        for (int il : layers) {
            const int fil = file_layer(il);
            const std::string p = "blk." + std::to_string(fil) + ".";
            const bool attn = (il + 1) % full_attn_interval_ == 0 || il == mtp_il_;
            for (const auto & t : g_.tensors) {
                if (t.name.compare(0, p.size(), p) != 0) continue;
                const std::string s = t.name.substr(p.size());
                if (s.find("_exps") != std::string::npos || s == "ffn_exp_map") continue;
                if (s.compare(0, 6, "nextn.") == 0 && il != mtp_il_) continue;
                if (s.compare(0, 4, "ple_") == 0 && il != PLE_LAYER_) continue;
                if (fn_small_suffix(s)) {
                    q.dense += (double) t.nelements() * 4;
                    if (tp && (s == "ssm_conv1d.weight" || s == "ssm_dt.bias" || s == "ssm_a")) q.dense += (double) t.nelements() * 4 / R;
                } else if (fn_upload_suffix(s)) {
                    if (!qsa_ && s.compare(0, 8, "indexer.") == 0) continue;
                    double b = fn_upload_bytes(&t);
                    if (tp && fn_tp_suffix(s)) b /= R;
                    q.dense += pg(b);
                }
            }
            if (attn) {
                if (kvs_cells_ > 0) {   // KV streaming: the VRAM cache + block table + counts; every cell in pinned host RAM
                    const double NBb = (double) (o_.n_ctx / RATIO_ + 1) * 4;
                    q.kv += 2.0 * pg((double) kvs_cells_ * kvs_cell) + 2.0 * pg(NBb);
                    host_r += 2.0 * o_.n_ctx * kvs_cell + NBb;
                } else
                q.kv += 2.0 * pg((double) o_.n_ctx * HKVr * (double) qsa::kv_row_bytes(kv_mode_, HD_));
                if (qsa_) q.kv += pg((double) (o_.n_ctx / RATIO_ + 1) * IDX_D_ * 4) + (double) qring_ * IDX_D_ * 4;
            } else {
                const double conv = (double) CONVr * 3 * 4, ssm = (double) HVr * DK_ * DV_ * 4;   // + vr_ - 1 snapshots each
                q.state += pg(conv) + pg(ssm) + (has_spec_rollback() ? pg((vr_ - 1) * conv) + pg((vr_ - 1) * ssm) : 0.0);
            }
            fixed_res += 3 * 2097152.0;   // the layer's three resident expert arrays (gate / up / down): page rounding
            // experts of this layer (load_experts' rules)
            const int n_hot = hot_count_[fil], n_cold = NEXP_ - n_hot;
            const gguf_tensor * map = g_.find(p + "ffn_exp_map");
            bool cold_all = n_hot == NEXP_ && map;
            for (int e = 0; e < NEXP_ && cold_all; ++e) cold_all = ((const int32_t *) map->data)[NEXP_ + e] >= 0;
            const bool adaptive = adapt_layer(cold_all);
            auto per_expert = [&](const char * a, const char * b, const char * c, bool align) {
                double s = 0;
                for (const char * n : {a, b, c}) {
                    const gguf_tensor * t = g_.find(p + n);
                    if (!t) return 0.0;
                    const double x = (double) t->nbytes / (double) t->ne[2];
                    s += align ? al(x) : x;
                }
                return s;
            };
            const double hot_dev = per_expert("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", false);
            const double hot_rec = per_expert("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", true);
            const double cold_rec = per_expert("ffn_gate_exps_cold.weight", "ffn_up_exps_cold.weight", "ffn_down_exps_cold.weight", true);
            double lay_host = 0;
            const bool heat = heat_layer(fil) && R > 1 && !pipe_mode;   // P100E_FN_OWNER=heat: load_experts' deal
            bool all_hot = n_hot == NEXP_ && map;
            for (int e = 0; e < NEXP_ && all_hot; ++e) all_hot = ((const int32_t *) map->data)[e] >= 0;
            if (!map && n_hot == NEXP_) all_hot = true;   // unsplit file: identity map
            std::vector<int8_t> hown, hres;
            if (adaptive) {
                int own = 0;
                if (heat) heat_split(fil, R, {}, hown, hres);
                for (int e = 0; e < NEXP_; ++e) if (heat ? hown[e] == r : e % R == r) ++own;
                max_own = std::max(max_own, own);
                lay_host = own * (adapt_q4_ ? hot_rec : cold_rec);   // P100E_FN_ADAPT_Q4: the Q4 record of every own expert
                per_slot += hot_dev;
                ++n_adapt;
                if (ring == 0 && !adapt_q4_) ring = 96.0 * hot_rec;   // promo_start's pinned ring
            } else {
                const int HOTR = o_.hot_per_rank < 0 ? (n_hot + R - 1) / R : o_.hot_per_rank;
                int h0 = r * HOTR, hall = R * HOTR, cnt = HOTR;
                if (!slots_req.empty()) {
                    h0 = 0; hall = 0;
                    for (int qq = 0; qq < R; ++qq) { const int c = slots_req[qq] < 0 ? HOTR : slots_req[qq]; if (qq < r) h0 += c; hall += c; }
                    cnt = slots_req[r] < 0 ? HOTR : slots_req[r];
                }
                int res = 0, hh = 0, cc = 0;
                if (heat && all_hot) {
                    std::vector<int> cap(R);
                    for (int qq = 0; qq < R; ++qq) cap[qq] = slots_req.empty() ? HOTR : (slots_req[qq] < 0 ? HOTR : slots_req[qq]);
                    heat_split(fil, R, cap, hown, hres);
                    for (int e = 0; e < NEXP_; ++e) { if (hres[e] == r) ++res; else if (hres[e] < 0 && hown[e] == r) ++hh; }
                } else
                for (int h = 0; h < n_hot; ++h) { if (h >= h0 && h < h0 + cnt) ++res; else if (h >= hall && h % R == r) ++hh; }
                for (int c = 0; c < n_cold; ++c) if (c % R == r) ++cc;
                fixed_res += res * hot_dev;
                lay_host = hh * hot_rec + cc * cold_rec;
                P.resident += (double) res / NEXP_;
            }
            host_r += lay_host;
            // P100E_FN_ADAPT_Q4: the arena holds only the non-resident records (+ spares); auto slots: counted as none
            const int s_est = adaptive && adapt_q4_ && req >= 0 ? req : 0;
            pf_max = std::max(pf_max, adaptive && adapt_q4_ ? std::min(lay_host, (max_own - std::min(s_est, max_own) + Q4_PF_SPARE) * hot_rec) : lay_host);
        }
        if (o_.prefetch_min_t > 0 && o_.max_t >= o_.prefetch_min_t) q.buf += 2 * pg(pf_max);   // the two prefetch arenas (load())
        if (head && (r == 0 || !pipe_mode)) {
            for (const char * n : {"output.weight", "output_hc_down.weight", "output_hc_up.weight"})
                if (const gguf_tensor * t = g_.find(n)) q.head += pg(fn_upload_bytes(t));
            q.head += (double) HCDIM_ * 4;
            if (r == 0 && has_spec_rollback() && !dh_ids_.empty())   // the draft head's subset rows (P100E_FN_DRAFT_VOCAB)
                if (const gguf_tensor * t = g_.find("output.weight")) q.head += pg(fn_upload_bytes(t) * dh_ids_.size() / (double) t->ne[1]);
            if (r == 0 && df2_enabled_)
                q.head += ((df2_q4_ ? 168.0 : 296.0) + 10.5 * std::max(0, o_.n_seq - 1)) * 1048576.0;
        }
        const double other = q.dense + q.kv + q.state + q.head + q.buf + fixed_res;
        q.max_slots = max_own;
        if (n_adapt == 0) q.slots = req;   // no adaptive layer: the slot count is the non-adaptive range (in fixed_res)
        else if (req < 0) {                // auto: fill this GPU (up to the reserve + free target)
            const double avail = q.free - other - q.keep_free;
            q.slots = avail > 0 ? std::min(max_own, (int) std::floor(avail / per_slot)) : 0;
        } else q.slots = std::min(req, max_own);
        q.slots_b = fixed_res + (n_adapt ? per_slot * q.slots : 0);
        q.per_slot = n_adapt ? per_slot : 0;
        if (n_adapt) P.resident += (double) n_adapt * q.slots / NEXP_;
        q.total = q.dense + q.kv + q.state + q.head + q.buf + q.slots_b;
        host += host_r + (double) T * NEXPU_ * 4 * 2 + (double) HBOUNCE_ + 2.0 * NR * 4 * 2 + NR * 4 + 2.0 * 3 * NR * sizeof(fast::mv_group);
    }
    host += ring + (double) (sizeof(uint64_t) * 8 + T * HCDIM_ * 4);
    P.host = host;
    P.host_free = host_free;
    P.reserve = reserve >= 0 ? reserve : ram_reserve_bytes();
    const double host_margin = P.reserve;   // P100E_RAM_RESERVE_MB: RAM the OS and other programs keep (pinned RAM cannot be paged)
    P.fits = host + host_margin <= host_free;
    for (const rank_plan & q : P.rk) P.fits = P.fits && q.total <= q.free && !(q.max_slots > 0 && q.slots <= 0);
    return P;
}

void fn_model::print_plan(const char * tag, int l0, int l1, const node_plan & p) const {
    auto gib = [](double b) { return b / 1073741824.0; };
    printf("%s: layers [%d, %d)%s%s: host RAM %.2f GiB pinned of %.2f GiB available (reserve %.1f GiB): %s; resident experts %.1f layer-equivalents of %d\n",
           tag, l0, l1, l0 == 0 ? " + embedding" : "", l1 == L_ ? (mtp_il_ >= 0 ? " + head + draft block" : " + head") : "",
           gib(p.host), gib(p.host_free), gib(p.reserve), p.host + p.reserve <= p.host_free ? "fits" : "DOES NOT FIT", p.resident,
           l1 - l0 + (l1 == L_ && mtp_il_ >= 0 ? 1 : 0));
    for (size_t r = 0; r < p.rk.size(); ++r) {
        const rank_plan & q = p.rk[r];
        printf("%s:   rank %zu: dense %.2f + experts %.2f (%d slots per layer) + KV %.2f + state %.2f + head %.2f + buffers %.2f = %.2f GiB, free %.2f GiB: %s\n",
               tag, r, gib(q.dense), gib(q.slots_b), q.slots, gib(q.kv), gib(q.state), gib(q.head), gib(q.buf), gib(q.total), gib(q.free),
               q.total <= q.free && !(q.max_slots > 0 && q.slots <= 0) ? "fits" : "DOES NOT FIT");
        if (q.lock_b > 0 || q.keep_free > 0)
            printf("%s:   rank %zu: of the buffers %.0f MiB are the load-time prompt buffers (VRAM lock); kept free outside the model %.0f MiB; one slot %.1f MiB; planned free after load %.0f MiB\n",
                   tag, r, q.lock_b / 1048576.0, q.keep_free / 1048576.0, q.per_slot / 1048576.0, (q.free - q.total) / 1048576.0);
    }
    fflush(stdout);
}

int fn_model::plan_split(const std::vector<double> & free0, double host0, const std::vector<int> & slots0,
                         const std::vector<double> & free1, double host1, const std::vector<int> & slots1, int k_req, bool print,
                         double res0, double res1) const {
    const int kmin = std::max(1, PLE_LAYER_ + 1);   // the PLE layer (it reads the 28.8 GB table) stays on node 0
    int best = -1;
    double best_s = -1;
    for (int k = kmin; k < L_; ++k) {
        if (k_req > 0 && k != k_req) continue;
        const node_plan a = plan_node(0, k, true, free0, slots0, host0, true, res0), b = plan_node(k, L_, false, free1, slots1, host1, true, res1);
        if (!a.fits || !b.fits) continue;
        // the summed resident share is nearly flat in k (VRAM is VRAM); what differs is where the misses land. Pick the
        // k with the most even hit rate (resident share per layer) on the two nodes, so neither stage is the one
        // stalled on PCIe staging; ties: more layers on node 0
        const double s = std::min(a.resident / k, b.resident / (L_ - k + (mtp_il_ >= 0 ? 1 : 0)));
        if (s >= best_s - 1e-9) { best_s = s; best = k; }
    }
    if (print) {
        const int k = best > 0 ? best : (k_req > 0 ? k_req : (kmin + L_) / 2);
        printf("pipe: byte plan for k = %d%s: node 0 layers [0, %d), node 1 layers [%d, %d) + head%s; ctx %d, max_t %d, KV %s\n", k,
               best > 0 ? "" : " (NO split fits: shown for reference)", k, k, L_, mtp_il_ >= 0 ? " + draft block" : "", o_.n_ctx, o_.max_t,
               kv_mode_ == 0 ? "f32" : kv_mode_ == 1 ? "f16" : "q8");
        print_plan("pipe: node 0", 0, k, plan_node(0, k, true, free0, slots0, host0, true, res0));
        print_plan("pipe: node 1", k, L_, plan_node(k, L_, false, free1, slots1, host1, true, res1));
    }
    return best;
}

// ---- connect, agree, plan ----
namespace {
constexpr uint32_t FNP_MAGIC = 0x464e5031u;   // "1PNF"
struct fnp_cmd { uint32_t magic, op; int32_t T, n_past; uint64_t step; int32_t rb_T, rb_keep, reset, pad; };   // + max_t tokens
struct fnp_hdr { uint32_t magic, status; int32_t T, n_past; uint64_t step; };
static_assert(sizeof(fnp_cmd) == 40 && sizeof(fnp_hdr) == 24, "fn pipe layouts");
const char * const kFnPipeEnv[] = {"P100E_NET", "P100E_FN_QSA", "P100E_FN_QSA_FORCE", "P100E_FN_KV", "P100E_FN_MTP"};
}

void fn_model::pipe_init(const std::vector<int> & devices) {
    auto envi = [](const char * n, int d) { const char * e = getenv(n); return e && *e ? atoi(e) : d; };
    const int connect_s = envi("P100E_NET_CONNECT_S", o_.net_connect_s), io_s = envi("P100E_NET_TIMEOUT_S", o_.net_timeout_s);
    if (o_.net_nodes.size() != 2) throw std::runtime_error("fn pipe: exactly 2 nodes (--net-nodes a,b), got " + std::to_string(o_.net_nodes.size()));
    if (o_.pipe_layers == 0) throw std::runtime_error("fn pipe: --net-nodes needs --pipe-layers k|auto (fn_model has no tensor parallel over the network)");
    const std::string list = o_.net_nodes[0] + "," + o_.net_nodes[1];
    printf("fn pipe: node %d of %s (%s), %zu local GPU(s); waiting up to %d s for the other node\n", o_.net_node, list.c_str(),
           o_.net_node == 0 ? "worker: layers [0, k) + embedding" : "driver: layers [k, L) + head + draft block", devices.size(), connect_s);
    fflush(stdout);
    pnet_ = net_transport_open(o_.net_nodes, o_.net_node, connect_s * 1000, io_s * 1000);
    printf("fn pipe: transport %s\n", pnet_->kind());
    pnet_->agree("the multi-node mode (fn_model pipe, protocol 1)", 0xF0001);
    pnet_->agree("the model file size", g_.file_size);
    pnet_->agree("the model metadata (GGUF keys)", g_.meta_hash());
    pnet_->agree("the model tensor table", g_.tensor_table_hash());
    pnet_->agree("the model tensor data (sample)", g_.tensor_sample_hash());
    pnet_->agree("n_ctx (--ctx)", (uint64_t) o_.n_ctx);
    pnet_->agree("max_t (--max-t / chunk)", (uint64_t) o_.max_t);
    pnet_->agree("the layer count (--layers)", (uint64_t) L_);
    pnet_->agree("the KV cache type", (uint64_t) kv_mode_);
    pnet_->agree("MTP on (the draft block; node 0 keeps rollback snapshots)", (uint64_t) (mtp_il_ >= 0));
    pnet_->agree("the run arguments", o_.net_args_hash);
    pnet_->agree("the pipe layers (--pipe-layers / --pipe-split)", (uint64_t) (int64_t) o_.pipe_layers);
    pnet_->agree("the pipe total (--pipe-split a,b: a + b)", (uint64_t) o_.pipe_total);
    for (const char * n : kFnPipeEnv) {
        const char * e = getenv(n);
        const std::string v = e ? e : "<unset>";
        pnet_->agree(std::string("the switch ") + n + " (" + v + " here)", hash_bytes(kHashSeed, v.data(), v.size()));
    }
    if (o_.pipe_total && o_.pipe_total != L_)
        throw std::runtime_error("--pipe-split: the parts add up to " + std::to_string(o_.pipe_total) + " layers, the model has " + std::to_string(L_));
    // both nodes' resources -> the same plan on both
    const std::vector<double> fr = gpu_free_per_rank(devices);
    constexpr int MAXR = 8;
    if (devices.size() > (size_t) MAXR) throw std::runtime_error("fn pipe: at most 8 local ranks");
    const std::vector<uint64_t> nr = pnet_->allgather((uint64_t) devices.size());
    const std::vector<uint64_t> ns = pnet_->allgather((uint64_t) slots_.size());
    const std::vector<uint64_t> hf = pnet_->allgather((uint64_t) host_free_bytes());
    const std::vector<uint64_t> rs = pnet_->allgather((uint64_t) ram_reserve_bytes());   // each node's own reserve
    std::vector<std::vector<double>> frs(2);
    std::vector<std::vector<int>> rqs(2);
    for (int i = 0; i < MAXR; ++i) {
        const std::vector<uint64_t> a = pnet_->allgather(i < (int) fr.size() ? (uint64_t) fr[i] : 0);
        const std::vector<uint64_t> b = pnet_->allgather(i < (int) slots_.size() ? (uint64_t) (int64_t) slots_[i] : 0);
        for (int j = 0; j < 2; ++j) {
            if (i < (int) nr[j]) frs[j].push_back((double) a[j]);
            if (i < (int) ns[j]) rqs[j].push_back((int) (int64_t) b[j]);
        }
    }
    const int k = plan_split(frs[0], (double) hf[0], rqs[0], frs[1], (double) hf[1], rqs[1], o_.pipe_layers > 0 ? o_.pipe_layers : -1, true,
                                (double) rs[0], (double) rs[1]);
    {   // RAM is refused by name (needed vs available vs reserve) before anything is pinned
        const int self0 = pnet_->self();
        const int kk = k > 0 ? k : (o_.pipe_layers > 0 ? o_.pipe_layers : -1);
        if (kk > 0) {
            const node_plan p = self0 == 0 ? plan_node(0, kk, true, frs[0], rqs[0], (double) hf[0], true, (double) rs[0])
                                           : plan_node(kk, L_, false, frs[1], rqs[1], (double) hf[1], true, (double) rs[1]);
            if (p.host + p.reserve > p.host_free)
                fprintf(stderr, "fn pipe: this node lacks RAM for k = %d: %lld MiB pinned needed, %lld MiB available, reserve %lld MiB\n", kk,
                        (long long) (p.host / 1048576), (long long) (p.host_free / 1048576), (long long) (p.reserve / 1048576));
        }
    }
    if (k < 1) throw std::runtime_error(o_.pipe_layers > 0 ? "fn pipe: --pipe-layers " + std::to_string(o_.pipe_layers) + " does not fit both nodes (see the plan above)"
                                                           : std::string("fn pipe: no layer split fits both nodes (see the plan above): a shorter --ctx, fewer slots or more RAM"));
    pipe_k_ = k;
    const int self = pnet_->self();
    lb_ = self == 0 ? 0 : k;
    le_ = self == 0 ? k : L_;
    if (!slots_.empty()) {   // this node's resolved slots (auto -> what its plan gives)
        const node_plan p = self == 0 ? plan_node(0, k, true, frs[0], rqs[0], (double) hf[0], true, (double) rs[0]) : plan_node(k, L_, false, frs[1], rqs[1], (double) hf[1], true, (double) rs[1]);
        for (size_t r = 0; r < slots_.size(); ++r) slots_[r] = p.rk[r].slots;
    }
    printf("fn pipe: k = %d: this node (%d) runs layers [%d, %d)%s\n", k, self, lb_, le_, has_head() ? " + head + draft block" : " + embedding");
    pipe_cap_ = (size_t) o_.max_t * HCDIM_ * 4;
    CK(cudaMallocHost((void **) &pipe_h_, pipe_cap_));
}

// driver: one command; the pending rollback / reset ride on it
void fn_model::pipe_cmd(int op, const std::vector<int32_t> & tokens) {
    if ((int) tokens.size() > o_.max_t) throw std::runtime_error("fn pipe: command too long");
    fnp_cmd c{FNP_MAGIC, (uint32_t) op, (int32_t) tokens.size(), seq().n_past, pipe_step_, seq().pend_rb_T, seq().pend_rb_keep, seq().pend_reset ? 1 : 0, 0};
    std::vector<int32_t> tk((size_t) o_.max_t, 0);
    std::copy(tokens.begin(), tokens.end(), tk.begin());
    fnp_hdr ack{};
    std::vector<std::vector<net_link::seg>> rcv(2);
    rcv[0] = {{&ack, sizeof ack}};
    pnet_->exchange(net_link::T_PIPE, {{&c, sizeof c}, {tk.data(), tk.size() * 4}}, rcv);
    if (ack.magic != FNP_MAGIC || ack.step != pipe_step_)
        throw std::runtime_error("fn pipe: lockstep lost at command " + std::to_string(pipe_step_) + " (node 0 is at " + std::to_string(ack.step) + ")");
    if (ack.status != 0) throw std::runtime_error("fn pipe: node 0 reported an error (see its log)");
    ++pipe_step_;
    seq().pend_rb_T = seq().pend_rb_keep = 0;
    seq().pend_reset = false;
}

// driver: node 0's rows of the command just sent -> S.res of every local rank (H2D on each rank's stream; the staging
// is rewritten only by the next forward, after this one's final sync)
void fn_model::pipe_recv_rows(int T) {
    const uint64_t st = pipe_step_ - 1;
    fnp_hdr mine{FNP_MAGIC, 0, T, seq().n_past, st}, h{};
    std::vector<std::vector<net_link::seg>> rcv(2);
    rcv[0] = {{&h, sizeof h}, {pipe_h_, (size_t) T * HCDIM_ * 4}};
    pnet_->exchange(net_link::T_PIPE, {{&mine, sizeof mine}}, rcv);
    if (h.magic != FNP_MAGIC || h.T != T || h.n_past != seq().n_past || h.step != st)
        throw std::runtime_error("fn pipe: lockstep lost at the rows of command " + std::to_string(st) + ": " + std::to_string(T) +
                                 " rows at n_past " + std::to_string(seq().n_past) + " here, node 0 sent " + std::to_string(h.T) + " at " + std::to_string(h.n_past));
    for (auto & S : rk_) {
        CK(cudaSetDevice(S.dev));
        CK(cudaMemcpyAsync(S.res, pipe_h_, (size_t) T * HCDIM_ * 4, cudaMemcpyHostToDevice, S.s));
    }
}

// worker: rank 0's wide residual rows after this node's last layer -> node 1
void fn_model::pipe_send_rows(int T) {
    rank_state & S = rk_[0];
    CK(cudaSetDevice(S.dev));
    CK(cudaMemcpyAsync(pipe_h_, S.res, (size_t) T * HCDIM_ * 4, cudaMemcpyDeviceToHost, S.s));
    sync_all();
    const uint64_t st = pipe_step_ - 1;
    fnp_hdr h{FNP_MAGIC, 0, T, seq().n_past, st}, peer{};
    std::vector<std::vector<net_link::seg>> rcv(2);
    rcv[1] = {{&peer, sizeof peer}};
    pnet_->exchange(net_link::T_PIPE, {{&h, sizeof h}, {pipe_h_, (size_t) T * HCDIM_ * 4}}, rcv);
    if (peer.magic != FNP_MAGIC || peer.T != T || peer.n_past != seq().n_past || peer.step != st)
        throw std::runtime_error("fn pipe: lockstep lost at the rows of command " + std::to_string(st));
}

void fn_model::pipe_serve() {
    if (!pipe_worker()) throw std::runtime_error("fn pipe: pipe_serve() runs on node 0 only");
    printf("fn pipe: node 0 serving layers [%d, %d)\n", lb_, le_);
    fflush(stdout);
    std::vector<int32_t> tk((size_t) o_.max_t, 0);
    for (;;) {
        fnp_hdr ack{FNP_MAGIC, 0, 0, seq().n_past, pipe_step_};
        fnp_cmd c{};
        std::vector<std::vector<net_link::seg>> rcv(2);
        rcv[1] = {{&c, sizeof c}, {tk.data(), tk.size() * 4}};
        pnet_->exchange(net_link::T_PIPE, {{&ack, sizeof ack}}, rcv, INT_MAX);   // idle: wait for the driver as long as it lives
        if (c.magic != FNP_MAGIC || c.step != pipe_step_)
            throw std::runtime_error("fn pipe: lockstep lost: command " + std::to_string(c.step) + ", expected " + std::to_string(pipe_step_));
        ++pipe_step_;
        if (c.reset) local_reset();
        if (c.rb_T) {
            // the driver's rollback() limits: n_keep < T <= MTP_ROWS (the snapshots hold MTP_ROWS - 1 rows) and the MTP build
            if (c.rb_keep < 1 || c.rb_keep >= c.rb_T || c.rb_T > seq().n_past || c.rb_T > vr_ || mtp_il_ < 0)
                throw std::runtime_error("fn pipe: bad rollback from the driver");
            local_rollback(c.rb_T, c.rb_keep);
        }
        if (c.op == 2) { printf("fn pipe: the driver quit after %llu commands\n", (unsigned long long) pipe_step_); fflush(stdout); return; }
        if (c.n_past != seq().n_past)
            throw std::runtime_error("fn pipe: lockstep lost: the driver is at n_past " + std::to_string(c.n_past) + ", node 0 at " + std::to_string(seq().n_past));
        if (c.op == 1) {
            if (c.T < 1 || c.T > o_.max_t) throw std::runtime_error("fn pipe: bad row count");
            forward_n(std::vector<int32_t>(tk.begin(), tk.begin() + c.T), 1);
        }
    }
}

void fn_model::pipe_quit() {
    if (!pipe() || pipe_worker() || quit_sent_) return;
    quit_sent_ = true;
    pipe_cmd(2, {});
}
// =====================================================================================================================
// Remote expert tier (src/fn_rexp.h): node 1 (p100e-fn-expert-server) holds Q4 experts this node has
// not resident. Per layer of a forward of <= rexp_max_t rows, rank 0's layer_ffn picks every rank's non-resident
// experts that node 1 holds, sends their rows in one message and runs the GPU experts meanwhile; the last rank's call
// receives the outputs, uploads them behind each rank's GPU rows (the CPU pool's mechanism in ffn_grouped) and runs the
// combine. Exact mode: each pair's expert output comes back, so the combine is the local path's (same expert order,
// same fma chain); sum mode: one weighted sum per row (added as one row of weight 1).
// =====================================================================================================================

fn_model::rexp_moe::~rexp_moe() {
    try { if (k.ok()) { rexp_hdr h; h.op = REXP_QUIT; k.send_msg(h, nullptr, 0, 5000); } } catch (...) {}
    printf("fn_model: remote experts: %lld requests, %lld pairs (%.1f%% of the non-resident routed rows of those layers), %.1f MB sent, %.1f MB received; "
           "host waited %.1f ms for replies after queueing its own experts (max %.2f ms per layer)\n",
           (long long) n_req, (long long) n_pairs, n_rows_routed ? 100.0 * n_pairs / n_rows_routed : 0.0, bytes_out / 1e6, bytes_in / 1e6, t_wait, t_wait_max);
    for (auto & [T, v] : by_T)
        printf("fn_model: remote experts: forwards of %d rows: %lld requests, %.1f pairs per request\n", T, (long long) v.first, v.first ? (double) v.second / v.first : 0.0);
    if (n_req)
        printf("fn_model: remote experts: per request ms: send %.3f, wait for the reply header %.3f, reply payload %.3f (%.1f KB out, %.1f KB in per request%s)\n",
               t_send / n_req, t_hdr / n_req, t_body / n_req, bytes_out / 1024.0 / n_req, bytes_in / 1024.0 / n_req, half ? ", f16 replies" : "");
    hit all;
    for (auto & [T, h] : hits_T) {
        const double n = (double) std::max<int64_t>(1, h.local + h.remote + h.miss);
        printf("fn_model: remote experts: hit rate, forwards of %d rows%s (%lld layer passes): resident here %.1f%% + node 1 %.1f%% = combined %.1f%%, host path %.1f%%\n",
               T, T == 1 ? " (decode / MTP drafts)" : T <= 4 ? " (MTP verify)" : "", (long long) h.fwd, 100.0 * h.local / n, 100.0 * h.remote / n,
               100.0 * (h.local + h.remote) / n, 100.0 * h.miss / n);
        all.local += h.local; all.remote += h.remote; all.miss += h.miss;
    }
    {
        const double n = (double) std::max<int64_t>(1, all.local + all.remote + all.miss);
        printf("fn_model: remote experts: hit rate, all forwards of <= max rows: resident here %.1f%% + node 1 %.1f%% = combined %.1f%%; node 1 swaps %lld sent, %lld landed; %lld layer passes skipped (< %d pairs)\n",
               100.0 * all.local / n, 100.0 * all.remote / n, 100.0 * (all.local + all.remote) / n, (long long) swaps_sent, (long long) swaps_landed, (long long) n_skipped, min_pairs);
    }
    for (size_t r = 0; r < rk.size(); ++r) {
        cudaSetDevice(devs[r]);
        cudaDeviceSynchronize();
        for (int j = 0; j < 2; ++j) if (rk[r].ev[j]) cudaEventDestroy(rk[r].ev[j]);
    }
    for (int j = 0; j < 2; ++j) if (y[j]) cudaFreeHost(y[j]);
    if (x) cudaFreeHost(x);
    if (ones) cudaFreeHost(ones);
}

bool fn_model::rexp_held(int il, int e) const { return rexp_ && il < (int) rexp_->held.size() && !rexp_->held[il].empty() && rexp_->held[il][e]; }
bool fn_model::rexp_covered(int il, int e) const {
    return rexp_held(il, e) || (rexp_ && il < (int) rexp_->pending.size() && !rexp_->pending[il].empty() && rexp_->pending[il][e]);
}

// adapt(), before this node's own swaps (the counts are not decayed yet): per served layer the most-routed experts
// that neither node holds replace node 1's least-routed ones (an expert resident here counts as unused there). One
// SWAP message for the whole step; node 1 loads in the background and reports landings in later replies.
void fn_model::rexp_adapt() {
    if (!rexp_ || !rexp_->adapt || !rexp_->x) return;
    rexp_moe & X = *rexp_;
    std::vector<int32_t> msg;
    int total = 0;
    std::vector<float> cnt(NEXP_);
    std::vector<char> res(NEXP_);
    for (int il = 0; il < NL_ && total < X.adapt_cap; ++il) {
        if (X.li_of[il] < 0) continue;
        bool adaptive = true;
        std::fill(cnt.begin(), cnt.end(), 0.0f); std::fill(res.begin(), res.end(), (char) 0);
        for (auto & S : rk_) {
            const layer_w & L = S.lw[il];
            adaptive = adaptive && L.adaptive;
            if (!L.adaptive) break;
            for (int e = 0; e < NEXP_; ++e) {
                if (L.own(e)) cnt[e] = L.cnt[e];   // the owner rank's count
                if (L.hot_map[e] >= 0) res[e] = 1;
            }
        }
        if (!adaptive) continue;
        std::vector<std::pair<float, int>> cand, vict;
        for (int e = 0; e < NEXP_; ++e) {
            if (X.pending[il][e]) continue;
            if (X.held[il][e]) { if (X.swap_ok[il][e]) vict.push_back({res[e] ? -1.0f : cnt[e], e}); }
            else if (!res[e] && cnt[e] >= o_.adapt_min) cand.push_back({cnt[e], e});
        }
        std::sort(cand.begin(), cand.end(), [](auto & a, auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::sort(vict.begin(), vict.end());
        int n = 0;
        for (size_t i = 0; i < cand.size() && i < vict.size() && n < X.adapt_max && total < X.adapt_cap; ++i) {
            if (cand[i].first <= vict[i].first) break;
            X.held[il][vict[i].second] = 0;   // not sent from now on
            X.swap_ok[il][vict[i].second] = 0;
            X.pending[il][cand[i].second] = 1;
            X.swap_ok[il][cand[i].second] = 1;
            msg.push_back(X.li_of[il]); msg.push_back(vict[i].second); msg.push_back(cand[i].second);
            ++n; ++total;
        }
    }
    if (msg.empty()) return;
    rexp_hdr h; h.op = REXP_SWAP; h.a = (int) msg.size() / 3;
    X.k.send_msg(h, msg.data(), msg.size() * 4, X.timeout_ms);
    X.swaps_sent += h.a;
}

// load_experts()'s resident choice for every rank (adaptive file: rank_order's best of each rank's own experts; else
// the hot local ids [h0, h0 + HOTR) of each rank), without touching a GPU
std::vector<char> fn_model::rexp_resident0(int il, int R) const {
    std::vector<char> res(NEXP_, 0);
    const int fil = file_layer(il);
    const int n_hot = hot_count_[fil];
    const gguf_tensor * map = g_.find(bn(fil, "ffn_exp_map"));
    std::vector<int32_t> ident;
    if (!map) { ident.assign((size_t) 2 * NEXP_, -1); for (int e = 0; e < NEXP_; ++e) ident[e] = e; }
    const int32_t * mp = map ? (const int32_t *) map->data : ident.data();
    bool cold_all = n_hot == NEXP_;
    for (int e = 0; e < NEXP_ && cold_all; ++e) cold_all = mp[NEXP_ + e] >= 0;
    for (int r = 0; r < R; ++r) {
        int HOTR = o_.hot_per_rank < 0 ? (n_hot + R - 1) / R : o_.hot_per_rank, h0 = r * HOTR;
        if (!slots_.empty()) {
            h0 = 0;
            for (int q = 0; q < R; ++q) { const int c = slots_[q] < 0 ? HOTR : slots_[q]; if (q < r) h0 += c; }
            HOTR = slots_[r] < 0 ? HOTR : slots_[r];
        }
        if (adapt_layer(cold_all)) {
            const int slots = !slots_.empty() && slots_[r] >= 0 ? slots_[r] : o_.hot_per_rank > 0 ? o_.hot_per_rank : 72;
            int n = 0;
            for (int i = 0; i < NEXP_ && n < slots; ++i) { const int e = rank_order_[(size_t) fil * NEXP_ + i]; if (e % R == r) { res[e] = 1; ++n; } }
        } else {
            for (int e = 0; e < NEXP_; ++e) { const int h = mp[e]; if (h >= h0 && h < h0 + HOTR) res[e] = 1; }
        }
    }
    return res;
}

void fn_model::rexp_connect(int R) {
    if (o_.rexp_listen.empty()) return;
    if (pipe()) throw std::runtime_error("fn_model: the remote expert tier and the hybrid pipeline are exclusive");
    rexp_ = std::make_unique<rexp_moe>();
    rexp_moe & X = *rexp_;
    if (const char * e = getenv("P100E_FN_REXP_MAX_T")) o_.rexp_max_t = atoi(e);
    if (const char * e = getenv("P100E_FN_REXP_SUM")) o_.rexp_sum = atoi(e) != 0;
    o_.rexp_max_t = std::max(1, std::min(o_.rexp_max_t, o_.max_t));
    X.sum = o_.rexp_sum;
    X.half = X.sum && getenv("P100E_FN_REXP_HALF") && atoi(getenv("P100E_FN_REXP_HALF")) != 0;
    X.adapt = o_.adapt && !(getenv("P100E_FN_REXP_ADAPT") && atoi(getenv("P100E_FN_REXP_ADAPT")) == 0);
    if (const char * e = getenv("P100E_FN_REXP_ADAPT_MAX")) X.adapt_max = std::max(0, atoi(e));
    if (const char * e = getenv("P100E_FN_REXP_ADAPT_CAP")) X.adapt_cap = std::max(0, atoi(e));
    X.timeout_ms = std::max(1, o_.rexp_timeout_s) * 1000;
    X.early_shared = !(getenv("P100E_FN_REXP_EARLY_SHARED") && atoi(getenv("P100E_FN_REXP_EARLY_SHARED")) == 0);
    if (const char * e = getenv("P100E_FN_REXP_MIN_PAIRS")) X.min_pairs = std::max(0, atoi(e));
    std::string host; int port = 0;
    rexp_parse_addr(o_.rexp_listen, host, port);
    printf("fn_model: remote experts: waiting up to %d s for p100e-fn-expert-server on port %d\n", o_.rexp_connect_s, port);
    fflush(stdout);
    X.k = rexp_sock::accept_one(host, port, o_.rexp_connect_s * 1000);
    rexp_hdr h = X.k.recv_hdr(REXP_HELLO, 60000);
    rexp_hello he;
    if (h.bytes != sizeof he) throw std::runtime_error("rexp: bad HELLO size");
    X.k.recv_all(&he, sizeof he, 60000);
    if (he.proto != REXP_PROTO) throw std::runtime_error("rexp: protocol " + std::to_string(he.proto) + " (want " + std::to_string(REXP_PROTO) + ")");
    const gguf_tensor * t0 = g_.find("blk.0.ffn_gate_exps.weight");
    const uint64_t th = g_.tensor_table_hash();
    if (he.file_bytes != g_.file_size || he.table_hash != th || he.E != E_ || he.FFE != FFE_ || he.NEXP != NEXP_ || !t0)
        throw std::runtime_error("rexp: node 1 has a different model file (size " + std::to_string(he.file_bytes) + " vs " + std::to_string(g_.file_size) +
                                 ", tensor table hash " + (he.table_hash != th ? "differs" : "equal") + ")");
    for (int q = 0; q < he.n_gpu && q < REXP_MAX_GPU; ++q) X.gpu_names.push_back(he.gpu_name[q]);
    // served layers: every trunk layer of this node + the draft block
    X.li_of.assign(NL_, -1);
    std::vector<int32_t> fl;
    for (int il = 0; il < NL_; ++il) { if (il >= L_ && il != mtp_il_) continue; X.li_of[il] = (int) fl.size(); X.il_of.push_back(il); fl.push_back(file_layer(il)); }
    X.pending.assign(NL_, std::vector<char>(NEXP_, 0));
    rexp_serve sv;
    sv.n_layers = (int) fl.size(); sv.max_x = o_.rexp_max_t; sv.max_pairs = o_.rexp_max_t * NEXPU_;
    sv.fold_min = getenv("P100E_FN_FOLD_MIN") ? atoi(getenv("P100E_FN_FOLD_MIN")) : 16;   // ffn_grouped's values
    sv.fold_max = getenv("P100E_FN_FOLD_MAX") ? atoi(getenv("P100E_FN_FOLD_MAX")) : 48;
    sv.sum_mode = X.sum ? 1 : 0;
    sv.reply_f16 = X.half ? 1 : 0;
    std::vector<char> pl(sizeof sv + fl.size() * 4);
    memcpy(pl.data(), &sv, sizeof sv); memcpy(pl.data() + sizeof sv, fl.data(), fl.size() * 4);
    rexp_hdr s; s.op = REXP_SERVE;
    X.k.send_msg(s, pl.data(), pl.size(), 60000);
    h = X.k.recv_hdr(REXP_CAPS, 120000);
    std::vector<int32_t> cf((size_t) h.a * 2);
    if (h.bytes != cf.size() * 4) throw std::runtime_error("rexp: bad CAPS size");
    X.k.recv_all(cf.data(), cf.size() * 4, 60000);
    X.caps.assign(cf.begin(), cf.begin() + h.a);
    std::vector<int> fixed(cf.begin() + h.a, cf.end());
    int cap = 0, cap_fixed = 0;
    for (int q = 0; q < h.a; ++q) { cap += X.caps[q]; if (fixed[q]) cap_fixed += X.caps[q]; }
    // node 1's set per layer: the best experts (expert_split.rank_order, else id order) this node does not make resident
    std::vector<int32_t> set;
    X.held.assign(NL_, {}); X.want.assign(NL_, {}); X.swap_ok.assign(NL_, {});
    for (int il = 0; il < NL_; ++il) {
        if (X.li_of[il] < 0) continue;
        const std::vector<char> res = rexp_resident0(il, R);
        const int fil = file_layer(il);
        std::vector<int> & w = X.want[il];
        for (int i = 0; i < NEXP_ && (int) w.size() < cap; ++i) {
            const int e = rank_order_.empty() ? i : rank_order_[(size_t) fil * NEXP_ + i];
            if (!res[e]) w.push_back(e);
        }
        X.held[il].assign(NEXP_, 0); X.swap_ok[il].assign(NEXP_, 0);
        for (int e : w) X.held[il][e] = 1;
        // the fixed GPUs take the best-ranked part of the list (they are never swapped), the swappable ones the rest
        size_t pos_f = 0, pos_s = std::min<size_t>(w.size(), (size_t) cap_fixed);
        for (int q = 0; q < h.a; ++q) {
            size_t & pos = fixed[q] ? pos_f : pos_s;
            const size_t lim = fixed[q] ? std::min<size_t>(w.size(), (size_t) cap_fixed) : w.size();
            const size_t n = std::min<size_t>((size_t) X.caps[q], lim - std::min(lim, pos));
            set.push_back((int32_t) n);
            for (size_t i = 0; i < n; ++i) { const int e = w[pos + i]; set.push_back(e); if (!fixed[q]) X.swap_ok[il][e] = 1; }
            pos += n;
        }
    }
    rexp_hdr st; st.op = REXP_SET;
    X.k.send_msg(st, set.data(), set.size() * 4, 60000);
    std::string caps_s;
    for (size_t q = 0; q < X.caps.size(); ++q) caps_s += (q ? " + " : "") + std::to_string(X.caps[q]) + " (" + (q < X.gpu_names.size() ? X.gpu_names[q] : "?") + (fixed[q] ? ", fixed" : ", swaps") + ")";
    printf("fn_model: remote experts: node %s holds %d experts per layer = %s over %d layers; forwards of <= %d rows; %s mode; node 1 loads while this node loads\n",
           X.k.peer().c_str(), cap, caps_s.c_str(), sv.n_layers, o_.rexp_max_t, X.sum ? "sum" : "exact");
    fflush(stdout);
}

void fn_model::rexp_ready() {
    if (!rexp_) return;
    rexp_moe & X = *rexp_;
    const auto t0 = std::chrono::steady_clock::now();
    const rexp_hdr h = X.k.recv_hdr(REXP_READY, o_.rexp_connect_s * 1000);
    if (h.a != 0) throw std::runtime_error("rexp: node 1 failed to load its experts");
    const double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int R = (int) rk_.size();
    X.devs.clear();
    for (auto & S : rk_) X.devs.push_back(S.dev);
    X.rk.resize(R);
    for (int r = 0; r < R; ++r) {
        CK(cudaSetDevice(rk_[r].dev));
        for (int j = 0; j < 2; ++j) CK(cudaEventCreateWithFlags(&X.rk[r].ev[j], cudaEventDisableTiming));
        X.rk[r].is_rem.assign(NEXP_, 0);
    }
    CK(cudaSetDevice(rk_[0].dev));
    const size_t NP = (size_t) o_.rexp_max_t * NEXPU_;
    CK(cudaMallocHost(&X.x, (size_t) o_.rexp_max_t * E_ * 4));
    CK(cudaMallocHost(&X.ones, NP * 4));
    for (size_t i = 0; i < NP; ++i) X.ones[i] = 1.0f;
    for (int j = 0; j < 2; ++j) { X.ycap[j] = NP * E_ * 4; CK(cudaMallocHost(&X.y[j], X.ycap[j])); }
    // coverage at load: resident here vs node 1 (per layer, of NEXP)
    int64_t res = 0, both = 0, rem = 0;
    for (int il = 0; il < NL_; ++il) {
        if (X.li_of[il] < 0) continue;
        for (int e = 0; e < NEXP_; ++e) {
            bool here = false;
            for (auto & S : rk_) here = here || S.lw[il].hot_map[e] >= 0;
            res += here; rem += X.held[il][e]; both += here && X.held[il][e];
        }
    }
    const int nl = (int) std::count_if(X.li_of.begin(), X.li_of.end(), [](int v) { return v >= 0; });
    printf("fn_model: remote experts ready (waited %.1f s for node 1 after this load): per layer %.1f resident here + %.1f on node 1 (%.1f on both) of %d\n",
           w, (double) res / nl, (double) rem / nl, (double) both / nl, NEXP_);
    if (both) printf("fn_model: remote experts: WARNING: this node's resident set differs from the prediction (%lld experts on both nodes)\n", (long long) both);
    fflush(stdout);
}

// rank 0's call of layer_ffn: every rank's non-resident experts that node 1 holds, rows sent in one message
void fn_model::rexp_begin(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts) {
    rexp_moe & X = *rexp_;
    X.layer_on = false;
    if (T > o_.rexp_max_t || X.li_of[il] < 0 || !X.x) return;
    static const bool grouped_on = !getenv("P100E_FN_GROUPED") || atoi(getenv("P100E_FN_GROUPED")) != 0;
    if (!grouped_on) return;
    const int R = (int) rk_.size();
    for (int r = 0; r < R; ++r) {
        const layer_w & L = rk_[r].lw[il];
        auto ok = [&](const expert_set & g, const expert_set & u, const expert_set & d) {
            return g.n == 0 || (grouped_layout(g.layout) && g.layout == u.layout && grouped_layout(d.layout));
        };
        if (!ok(L.hot_gate, L.hot_up, L.hot_down) || !ok(L.hhot_gate, L.hhot_up, L.hhot_down) || !ok(L.cold_gate, L.cold_up, L.cold_down)) return;
    }
    const std::vector<char> & held = X.held[il];
    std::vector<int32_t> jobs, xrow; std::vector<float> w;
    X.tok_x.assign(T, -1); X.pair_tok.clear();
    X.nx = 0;
    int64_t routed = 0;
    auto & hs = X.hits_T[T];
    hs.fwd += 1;
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        const layer_w & L = S.lw[il];
        auto & q = X.rk[r];
        std::fill(q.is_rem.begin(), q.is_rem.end(), (char) 0);
        q.nrows = 0; q.nr = q.nrg = q.nr2 = 0; q.off = (int) X.pair_tok.size();
        std::map<int, std::vector<std::pair<int, float>>> by_e;
        ffn_by_e(S, il, T, ids, wts, by_e);
        for (auto & [e, lst] : by_e) {
            if (L.hot_map[e] >= 0) { hs.local += (int64_t) lst.size(); continue; }
            if (L.hhot_map(e) < 0 && L.cold_map[e] < 0) continue;   // another rank's expert
            routed += (int64_t) lst.size();
            if (!held[e]) { hs.miss += (int64_t) lst.size(); continue; }
            hs.remote += (int64_t) lst.size();
            q.is_rem[e] = 1;
            jobs.push_back(e); jobs.push_back((int32_t) lst.size());
            for (auto & [t, wt] : lst) {
                if (X.tok_x[t] < 0) X.tok_x[t] = X.nx++;
                xrow.push_back(X.tok_x[t]); w.push_back(wt); X.pair_tok.push_back(t);
            }
            q.nrows += (int) lst.size();
        }
    }
    X.n_rows_routed += routed;
    X.npairs = (int) X.pair_tok.size();
    if (X.npairs == 0) return;
    if (X.npairs < X.min_pairs) {   // P100E_FN_REXP_MIN_PAIRS: too few pairs to pay a round trip: the host path instead
        for (auto & q : X.rk) { std::fill(q.is_rem.begin(), q.is_rem.end(), (char) 0); q.nrows = 0; }
        hs.remote -= X.npairs; hs.miss += X.npairs;
        X.n_skipped += 1;
        return;
    }
    std::vector<int> xs(X.nx);   // x row i = token xs[i] (first-use order)
    for (int t = 0; t < T; ++t) if (X.tok_x[t] >= 0) xs[X.tok_x[t]] = t;
    const size_t bx = (size_t) X.nx * E_ * 4, bj = jobs.size() * 4, bp = xrow.size() * 4;
    X.sendbuf.resize(bx + bj + 2 * bp);
    for (int i = 0; i < X.nx; ++i) memcpy(X.sendbuf.data() + (size_t) i * E_ * 4, X.x + (size_t) xs[i] * E_, (size_t) E_ * 4);
    memcpy(X.sendbuf.data() + bx, jobs.data(), bj);
    memcpy(X.sendbuf.data() + bx + bj, xrow.data(), bp);
    memcpy(X.sendbuf.data() + bx + bj + bp, w.data(), bp);
    rexp_hdr h; h.op = REXP_FFN; h.seq = ++X.seq; h.a = X.li_of[il]; h.b = X.nx; h.c = (int) jobs.size() / 2; h.d = X.npairs;
    const auto ts0 = std::chrono::steady_clock::now();
    X.k.send_msg(h, X.sendbuf.data(), X.sendbuf.size(), X.timeout_ms);
    X.t_send += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    X.layer_on = true;
    X.n_req += 1; X.n_pairs += X.npairs; X.bytes_out += (int64_t) (X.sendbuf.size() + sizeof h);
    auto & bt = X.by_T[T]; bt.first += 1; bt.second += X.npairs;
}

// the last rank's call of layer_ffn: every rank's GPU experts are queued; receive node 1's rows, upload them behind
// each rank's GPU rows (S.gout), then ffn_grouped's combine + the shared expert
void fn_model::rexp_finish(int il, int T) {
    rexp_moe & X = *rexp_;
    const int R = (int) rk_.size();
    const int k = X.flip;
    cpu_moe * C = cpu_ && cpu_->layer_on ? cpu_.get() : nullptr;   // the CPU pool's rows of this layer sit behind node 1's
    if (C) {
        const auto tc = std::chrono::steady_clock::now();
        C->pool->wait();
        C->t_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    for (int r = 0; r < R; ++r) if (X.rk[r].ev_rec[k]) { CK(cudaSetDevice(rk_[r].dev)); CK(cudaEventSynchronize(X.rk[r].ev[k])); X.rk[r].ev_rec[k] = false; }
    const auto t0 = std::chrono::steady_clock::now();
    const rexp_hdr h = X.k.recv_hdr(REXP_FFN_R, X.timeout_ms);
    const auto th = std::chrono::steady_clock::now();
    const size_t nrow = X.sum ? (size_t) X.nx : (size_t) X.npairs, eb = X.half ? 2 : 4;
    if (h.seq != X.seq || (size_t) h.d != nrow || h.c < 0 || h.bytes != nrow * E_ * eb + (size_t) h.c * 8) throw std::runtime_error("rexp: reply does not match the request (seq / rows)");
    if (X.half) {
        X.hbuf.resize(nrow * E_);
        X.k.recv_all(X.hbuf.data(), nrow * E_ * 2, X.timeout_ms);
        for (size_t i = 0; i < nrow * (size_t) E_; ++i) X.y[k][i] = __half2float(X.hbuf[i]);
    } else X.k.recv_all(X.y[k], nrow * E_ * 4, X.timeout_ms);
    if (h.c > 0) {   // swaps node 1 has landed: those experts may be sent from the next layer on
        std::vector<int32_t> ld((size_t) h.c * 2);
        X.k.recv_all(ld.data(), ld.size() * 4, X.timeout_ms);
        for (int i = 0; i < h.c; ++i) {
            const int li = ld[2 * i], e = ld[2 * i + 1];
            if (li < 0 || li >= (int) X.il_of.size() || e < 0 || e >= NEXP_) throw std::runtime_error("rexp: bad landed swap");
            const int l = X.il_of[li];
            X.held[l][e] = 1; X.pending[l][e] = 0;
            ++X.swaps_landed;
        }
    }
    const auto tb = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(tb - t0).count();
    X.t_wait += ms; X.t_wait_max = std::max(X.t_wait_max, ms);
    X.t_hdr += std::chrono::duration<double, std::milli>(th - t0).count();
    X.t_body += std::chrono::duration<double, std::milli>(tb - th).count();
    X.bytes_in += (int64_t) (h.bytes + sizeof h);
    const float * src = X.y[k];
    // sum mode: the first remote pair of each token (rank order) carries the token's sum, the others 0, weights 1. The
    // rows are zeroed on the device and only the sum rows go up, straight from y[k] (the receive into y[k] two layers on
    // waits for ev[k]): nx row copies instead of npairs, and no host wait for the uploads
    std::vector<char> first;
    if (X.sum) {
        first.assign(X.npairs, 0);
        std::vector<char> done(T, 0);
        for (int i = 0; i < X.npairs; ++i) { const int t = X.pair_tok[i]; if (!done[t]) { first[i] = 1; done[t] = 1; } }
    }
    for (int r = 0; r < R; ++r) {
        rank_state & S = rk_[r];
        auto & q = X.rk[r];
        CK(cudaSetDevice(S.dev));
        if (q.nr > q.nrg) {
            if (q.nr - q.nrg != q.nrows) throw std::runtime_error("fn_model: remote row count mismatch");
            float * g = S.gout + (size_t) q.nrg * E_;
            if (X.sum) {
                CK(cudaMemsetAsync(g, 0, (size_t) q.nrows * E_ * 4, S.s));
                for (int i = 0; i < q.nrows; ++i) if (first[(size_t) q.off + i]) {
                    const int t = X.pair_tok[(size_t) q.off + i];
                    CK(cudaMemcpyAsync(g + (size_t) i * E_, src + (size_t) X.tok_x[t] * E_, (size_t) E_ * 4, cudaMemcpyHostToDevice, S.s));
                }
                CK(cudaMemcpyAsync(S.gw + q.nrg, X.ones, (size_t) q.nrows * 4, cudaMemcpyHostToDevice, S.s));
            } else CK(cudaMemcpyAsync(g, src + (size_t) q.off * E_, (size_t) q.nrows * E_ * 4, cudaMemcpyHostToDevice, S.s));
            CK(cudaEventRecord(q.ev[k], S.s)); q.ev_rec[k] = true;
        }
        if (C && q.nr2 > q.nr) {
            auto & cr = C->rk[r];
            if (q.nr2 - q.nr != cr.nrows) throw std::runtime_error("fn_model: CPU row count mismatch");
            CK(cudaMemcpyAsync(S.gout + (size_t) q.nr * E_, cr.y[C->flip], (size_t) cr.nrows * E_ * 4, cudaMemcpyHostToDevice, S.s));
            CK(cudaEventRecord(cr.ev[C->flip], S.s)); cr.ev_rec[C->flip] = true;
        }
        if (q.nr2 > 0) fnk::combine_rows_k<<<dim3(nb256(E_), T), 256, 0, S.s>>>(q.out, S.gout, S.rowof, S.gw, E_, NEXPU_);
        if (r == 0 && X.early_shared) ffn_shared_post(S, il, q.out, T);
        else ffn_shared(S, r, il, q.cur, q.out, T);
    }
    X.flip ^= 1;
    X.layer_on = false;
    if (C) { C->flip ^= 1; C->layer_on = false; C->tune(); }
}

std::vector<std::pair<float *, size_t>> fn_model::state_bufs(rank_state & S) {
    std::vector<std::pair<float *, size_t>> v;
    auto add = [&](float * p, size_t bytes) { if (p) v.push_back({p, bytes}); };
    for (int il = 0; il < NL_; ++il) {
        add(S.sq[cur_].conv_state[il], (size_t) S.CONVr * 3 * 4);
        add(S.sq[cur_].ssm_state[il], (size_t) S.HVr * DK_ * DV_ * 4);
        if (il < (int) S.sq[cur_].ktail.size()) add(S.sq[cur_].ktail[il], (size_t) qring_ * IDX_D_ * 4);
    }
    add(S.sq[cur_].ple_hist, (size_t) PLE_HIST_ * HCDIM_ * 4);
    add(S.sq[cur_].mcarry, (size_t) HCDIM_ * 4);
    return v;
}

void fn_model::state_save(state_ck & c) {
    if (pipe()) throw std::runtime_error("fn_model: no state checkpoints in the pipeline");
    sync_all();
    c.rk.resize(rk_.size()); c.bytes = 0;
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        const auto v = state_bufs(S);
        size_t n = 0;
        for (auto & [p, b] : v) n += b;
        c.rk[r].alloc(n);   // blocks of the pinned pool (src/fn_host_arena.h)
        CK(cudaSetDevice(S.dev));
        size_t off = 0;
        for (auto & [p, b] : v) { CK(c.rk[r].from_device(off, p, b)); off += b; }
        c.bytes += c.rk[r].stored();
    }
    c.n_past = seq().n_past; c.rope_delta = seq().rope_delta; c.mm_seen = seq().mm_seen;
    c.spans.clear();
    for (const auto & s : seq().spans) if (s.c0 < seq().n_past) c.spans.push_back(s);   // the image spans before n_past
}

void fn_model::state_restore(const state_ck & c) {
    if (c.n_past > (int) seq().toks.size() || c.rk.size() != rk_.size()) throw std::runtime_error("fn_model: bad state checkpoint");
    sync_all();
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        size_t off = 0;
        for (auto & [p, b] : state_bufs(S)) { CK(c.rk[r].to_device(p, off, b)); off += b; }
    }
    seq().n_past = c.n_past; seq().rope_delta = c.rope_delta; seq().mm_seen = c.mm_seen;
    seq().toks.resize(seq().n_past);
    seq().spans = c.spans;     // the rotary records of the rows before n_past follow the checkpoint's images
    rp_rebuild(seq().n_past);
}

void fn_model::rp_rebuild(int n) {
    size_t k = 0;
    int delta = 0;   // the text's rotary delta after the spans passed so far
    for (int c = 0; c < n && c < (int) seq().rp[0].size(); ++c) {
        while (k < seq().spans.size() && c >= seq().spans[k].c0 + seq().spans[k].n) delta = seq().spans[k++].delta_after;
        if (k < seq().spans.size() && c >= seq().spans[k].c0) {
            const mm_span & s = seq().spans[k];
            const int i = c - s.c0;
            seq().rp[0][c] = s.t0; seq().rp[1][c] = s.t0 + i / s.nx; seq().rp[2][c] = s.t0 + i % s.nx;
        } else {
            for (int q = 0; q < 3; ++q) seq().rp[q][c] = c - delta;
        }
    }
}

// per rank, per attention layer: K cells, V cells, block keys (the order rows_restore reads back)
void fn_model::rows_save(int r0, int r1, rows_ck & c) {
    if (pipe()) throw std::runtime_error("fn_model: no row checkpoints in the pipeline");
    if (r0 < 0 || r1 < r0 || r1 > o_.n_ctx) throw std::runtime_error("fn_model: bad row range");
    {   // test hook: P100E_FN_TEST_THROW_ROWS_SAVE=N: the Nth call (1-based) throws, once (recovery test)
        static const int at = getenv("P100E_FN_TEST_THROW_ROWS_SAVE") ? atoi(getenv("P100E_FN_TEST_THROW_ROWS_SAVE")) : 0;
        static int calls = 0;
        if (at > 0 && ++calls == at) throw std::runtime_error("fn_model: test exception in rows_save (P100E_FN_TEST_THROW_ROWS_SAVE)");
    }
    sync_all();
    c.r0 = r0; c.r1 = r1; c.bytes = 0;
    c.rk.assign(rk_.size(), {});
    const int n = r1 - r0, b0 = qsa_ ? r0 / RATIO_ : 0, nb = qsa_ ? r1 / RATIO_ - b0 : 0;
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        const size_t cb = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_), kb = (size_t) IDX_D_ * 4;
        size_t tot = 0;
        for (int il = 0; il < NL_; ++il) if (S.sq[cur_].kc[il]) tot += 2 * n * cb + (il < (int) S.sq[cur_].kblk.size() && S.sq[cur_].kblk[il] ? nb * kb : 0);
        auto & h = c.rk[r];
        h.alloc(tot);   // blocks of the pinned pool (src/fn_host_arena.h)
        size_t p = 0;
        for (int il = 0; il < NL_; ++il) {
            if (!S.sq[cur_].kc[il]) continue;
            // KV streaming (kh / vh set): kc / vc only cache kvs_cells_ cells in block slots, so
            // absolute rows are read from the pinned host copy, which holds every cell (sync_all above: the scatters landed)
            if (il < (int) S.sq[cur_].kh.size() && S.sq[cur_].kh[il]) {
                if (n) { h.from_host(p, S.sq[cur_].kh[il] + (size_t) r0 * cb, n * cb); p += n * cb; }
                if (n) { h.from_host(p, S.sq[cur_].vh[il] + (size_t) r0 * cb, n * cb); p += n * cb; }
            } else {
            if (n) { CK(h.from_device(p, (char *) S.sq[cur_].kc[il] + (size_t) r0 * cb, n * cb)); p += n * cb; }
            if (n) { CK(h.from_device(p, (char *) S.sq[cur_].vc[il] + (size_t) r0 * cb, n * cb)); p += n * cb; }
            }
            if (il < (int) S.sq[cur_].kblk.size() && S.sq[cur_].kblk[il] && nb > 0) { CK(h.from_device(p, (char *) S.sq[cur_].kblk[il] + b0 * kb, nb * kb)); p += nb * kb; }
        }
        c.bytes += h.stored();
    }
}

void fn_model::rows_restore(const rows_ck & c, int r1) {
    if (c.rk.size() != rk_.size()) throw std::runtime_error("fn_model: bad row checkpoint");
    const int e = std::min(r1, c.r1);
    if (e <= c.r0) return;
    sync_all();
    const int n = c.r1 - c.r0, m = e - c.r0;
    const int b0 = qsa_ ? c.r0 / RATIO_ : 0, nb = qsa_ ? c.r1 / RATIO_ - b0 : 0, mb = qsa_ ? e / RATIO_ - b0 : 0;
    for (size_t r = 0; r < rk_.size(); ++r) {
        rank_state & S = rk_[r];
        CK(cudaSetDevice(S.dev));
        const size_t cb = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_), kb = (size_t) IDX_D_ * 4;
        size_t p = 0;
        for (int il = 0; il < NL_; ++il) {
            if (!S.sq[cur_].kc[il]) continue;
            if (il < (int) S.sq[cur_].kh.size() && S.sq[cur_].kh[il]) {
                // KV streaming: rows back into the pinned host copy (every cell), then every block of
                // [c.r0, e) the VRAM cache holds is copied again from it (same slot, same table) so no stale cell is read
                c.rk[r].to_host(S.sq[cur_].kh[il] + (size_t) c.r0 * cb, p, m * cb); p += n * cb;
                c.rk[r].to_host(S.sq[cur_].vh[il] + (size_t) c.r0 * cb, p, m * cb); p += n * cb;
                auto & K = S.sq[cur_].kvs[il];
                qsa::kv_fill_list L;
                const int bend = std::min((e + RATIO_ - 1) / RATIO_, (int) K.bslot.size());
                for (int b = c.r0 / RATIO_; b < bend; ++b) if (K.bslot[b] >= 0) kvs_place(S, il, &L, b, K.bslot[b], true);
                kvs_flush(S, il, &L);
            } else {
            CK(c.rk[r].to_device((char *) S.sq[cur_].kc[il] + (size_t) c.r0 * cb, p, m * cb)); p += n * cb;
            CK(c.rk[r].to_device((char *) S.sq[cur_].vc[il] + (size_t) c.r0 * cb, p, m * cb)); p += n * cb;
            }
            if (il < (int) S.sq[cur_].kblk.size() && S.sq[cur_].kblk[il] && nb > 0) {
                if (mb > 0) {
                    ensure_kblk(S, cur_, b0 + mb);
                    CK(c.rk[r].to_device((char *) S.sq[cur_].kblk[il] + b0 * kb, p, mb * kb));
                }
                p += nb * kb;
            }
        }
        CK(cudaDeviceSynchronize());   // a pageable upload may still be in flight when cudaMemcpy returns
    }
}

double fn_model::row_bytes() const {
    double b = 0;
    for (const auto & S : rk_) {
        const size_t cb = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_);
        for (int il = 0; il < NL_; ++il) if (il < (int) S.sq[cur_].kc.size() && S.sq[cur_].kc[il])
            b += 2.0 * cb + (qsa_ && il < (int) S.sq[cur_].kblk.size() && S.sq[cur_].kblk[il] ? (double) IDX_D_ * 4 / RATIO_ : 0);
    }
    return b;
}

// the host vector sizes (bytes, one per rank) that rows_save / state_save allocate
std::vector<size_t> fn_model::rows_sizes(int r0, int r1) const {
    std::vector<size_t> v;
    const int n = std::max(0, r1 - r0), b0 = qsa_ ? r0 / RATIO_ : 0, nb = qsa_ ? std::max(0, r1 / RATIO_ - b0) : 0;
    for (const auto & S : rk_) {
        const size_t cb = (size_t) S.HKVr * qsa::kv_row_bytes(kv_mode_, HD_), kb = (size_t) IDX_D_ * 4;
        size_t tot = 0;
        for (int il = 0; il < NL_; ++il) if (S.sq[cur_].kc[il]) tot += 2 * n * cb + (il < (int) S.sq[cur_].kblk.size() && S.sq[cur_].kblk[il] ? nb * kb : 0);
        v.push_back(tot);
    }
    return v;
}

std::vector<size_t> fn_model::state_sizes() {
    std::vector<size_t> v;
    for (auto & S : rk_) { size_t n = 0; for (auto & [p, b] : state_bufs(S)) n += b; v.push_back(n); }
    return v;
}

void fn_model::history_set(const std::vector<int32_t> & toks) {
    if ((int) toks.size() > o_.n_ctx) throw std::runtime_error("fn_model: history longer than the context");
    seq().toks = toks;
    for (auto & v : seq().rp) for (size_t i = 0; i < toks.size() && i < v.size(); ++i) v[i] = (int32_t) i;   // text rows: cell = position
    seq().spans.clear();   // (state_restore puts a checkpoint's image spans back)
}

// the expert order for the next load: resident first, then node 1's, then by this run's routing, then the plain order
void fn_model::profile_save() const {
    if (profile_path_.empty() || rank_order_.empty() || pipe()) return;
    std::vector<int32_t> ord = rank_order_;
    std::vector<float> score(NEXP_);
    for (int il = 0; il < NL_; ++il) {
        const size_t l0 = (size_t) file_layer(il) * NEXP_;
        if (l0 + NEXP_ > ord.size()) continue;
        bool adaptive = true;
        std::fill(score.begin(), score.end(), 0.0f);
        for (auto & S : rk_) {
            const layer_w & L = S.lw[il];
            adaptive = adaptive && L.adaptive;
            if (!L.adaptive) break;
            for (int e = 0; e < NEXP_; ++e) {
                if (L.own(e)) score[e] += L.cnt[e];
                if (L.hot_map[e] >= 0) score[e] += 2e9f;
            }
        }
        if (!adaptive) continue;
        if (rexp_) for (int e = 0; e < NEXP_; ++e) if (rexp_held(il, e)) score[e] += 1e9f;
        std::stable_sort(ord.begin() + l0, ord.begin() + l0 + NEXP_, [&](int32_t a, int32_t b) { return score[a] > score[b]; });
    }
    const std::string tmp = profile_path_ + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const int32_t h[3] = {0x31525046, (int32_t) ord.size(), NEXP_};
        f.write((const char *) h, sizeof h);
        f.write((const char *) ord.data(), (std::streamsize) ord.size() * 4);
        if (!f) throw std::runtime_error("cannot write " + tmp);
    }
    std::filesystem::rename(tmp, profile_path_);
}

} // namespace p100e
