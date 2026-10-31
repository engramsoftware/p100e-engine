// Inkling 2 Mini MTP draft head (DSpark), see ink_mtp.h and
#include "ink_mtp.h"
#include "kernels.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

namespace p100e {

#define MK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("ink_mtp cuda: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace mtpk {

constexpr int HD = 128;

__device__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_max(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// out[t][e] = sum_j a[j] * taps[j][t][e]; taps j at stride tstride floats
__global__ void mix_k(const float * taps, int64_t tstride, float a0, float a1, float a2, float a3, float * out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a0 * taps[i] + a1 * taps[tstride + i] + a2 * taps[2 * tstride + i] + a3 * taps[3 * tstride + i];
}

// per-head RMSNorm with a [128] gamma, in place: x [rows][128], one block of 128 per row
__global__ void headnorm_k(float * x, const float * w, float eps) {
    __shared__ float sh[32];
    float * r = x + (int64_t) blockIdx.x * HD;
    const float v = r[threadIdx.x];
    const float ss = block_sum(v * v, sh);
    r[threadIdx.x] = v * rsqrtf(ss / HD + eps) * w[threadIdx.x];
}

// bidirectional block attention: query row b of head h over context keys [lo, lo+nc) (kc/vc rows, stride 1024) then
// the B block keys (kb/vb). q [B][H][128], out [B][H][128]. GQA: kv head = h / (H / KVH).
__global__ void attn_k(const float * q, const float * kc, const float * vc, const float * kb, const float * vb, float * out,
                       int lo, int nc, int B, int H, int KVH, float scale) {
    extern __shared__ float sm[];
    float * qs = sm;              // [128]
    float * sc = sm + HD;         // [nc + B]
    __shared__ float sh[32];
    const int h = blockIdx.x, b = blockIdx.y, g = h / (H / KVH), nk = nc + B;
    const int KD = KVH * HD;
    qs[threadIdx.x] = q[((int64_t) b * H + h) * HD + threadIdx.x];
    __syncthreads();
    float mx = -INFINITY;
    for (int k = threadIdx.x; k < nk; k += blockDim.x) {
        const float * kr = k < nc ? kc + (int64_t) (lo + k) * KD + g * HD : kb + (int64_t) (k - nc) * KD + g * HD;
        float s = 0.0f;
        for (int d = 0; d < HD; d++) s += qs[d] * kr[d];
        s *= scale;
        sc[k] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, sh);
    float sum = 0.0f;
    for (int k = threadIdx.x; k < nk; k += blockDim.x) { const float e = expf(sc[k] - mx); sc[k] = e; sum += e; }
    sum = block_sum(sum, sh);
    __syncthreads();
    const int d = threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < nk; k++) {
        const float * vr = k < nc ? vc + (int64_t) (lo + k) * KD + g * HD : vb + (int64_t) (k - nc) * KD + g * HD;
        acc += sc[k] * vr[d];
    }
    out[((int64_t) b * H + h) * HD + d] = acc / sum;
}

// inkling2-mtp2: attn_k with the scores computed warp-per-key (lane = 4 dims, one float4 load: coalesced 512 B rows)
// instead of thread-per-key (each lane walking its own key row: 32 rows per load instruction). The draft's cost grew
// with context through this (k = 3: 6.6 ms at pos 20, 24.5 ms at 9k). Different f32 summation order than attn_k, so
// the draft logits move in the last bits; the target's output does not depend on the drafts (INK_MTP_ATTN_OLD=1: attn_k).
__global__ void attn2_k(const float * q, const float * kc, const float * vc, const float * kb, const float * vb, float * out,
                        int lo, int nc, int B, int H, int KVH, float scale) {
    extern __shared__ float sm[];
    float * sc = sm + HD;         // [nc + B] (same layout as attn_k)
    __shared__ float sh[32];
    const int h = blockIdx.x, b = blockIdx.y, g = h / (H / KVH), nk = nc + B;
    const int KD = KVH * HD;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const float4 qv = ((const float4 *) (q + ((int64_t) b * H + h) * HD))[lane];
    float mx = -INFINITY;
    for (int k0 = wp; k0 < nk; k0 += 2 * nw) {
        float s[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int k = k0 + j * nw;
            s[j] = -INFINITY;
            if (k < nk) {
                const float * kr = k < nc ? kc + (int64_t) (lo + k) * KD + g * HD : kb + (int64_t) (k - nc) * KD + g * HD;
                const float4 kv = __ldg(((const float4 *) kr) + lane);
                float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                s[j] = d * scale;
                if (lane == 0) sc[k] = s[j];
            }
        }
        mx = fmaxf(mx, fmaxf(s[0], s[1]));
    }
    mx = block_max(mx, sh);
    float sum = 0.0f;
    for (int k = threadIdx.x; k < nk; k += blockDim.x) { const float e = expf(sc[k] - mx); sc[k] = e; sum += e; }
    sum = block_sum(sum, sh);
    __syncthreads();
    // values: warp w takes keys w, w + nw, ..; lane = 4 dims (float4, coalesced rows); the nw partial rows summed after
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = wp; k < nk; k += nw) {
        const float * vr = k < nc ? vc + (int64_t) (lo + k) * KD + g * HD : vb + (int64_t) (k - nc) * KD + g * HD;
        const float4 v = __ldg(((const float4 *) vr) + lane);
        const float p = sc[k];
        acc.x += p * v.x; acc.y += p * v.y; acc.z += p * v.z; acc.w += p * v.w;
    }
    __shared__ float4 part[4][32];
    if (wp < 4) part[wp][lane] = acc;
    __syncthreads();
    if (wp == 0) {
        float4 r = part[0][lane];
        for (int w = 1; w < min(nw, 4); w++) { r.x += part[w][lane].x; r.y += part[w][lane].y; r.z += part[w][lane].z; r.w += part[w][lane].w; }
        float4 o = make_float4(r.x / sum, r.y / sum, r.z / sum, r.w / sum);
        ((float4 *) (out + ((int64_t) b * H + h) * HD))[lane] = o;
    }
}

// split-K block attention (inkling2-mtp2 v2): block (h, b, s) takes keys [s CH, (s + 1) CH) of the nk = nc + B keys:
// scores warp-per-key into shared memory, local max m, sum l = sum exp(score - m), acc[128] = sum exp(.) v, written to
// part[((b H + h) S + s)][132] (16-byte rows); attn_comb_k merges the S partials (flash-decoding). Speed only (drafts).
constexpr int ACH = 512;
__global__ void attn_part_k(const float * q, const float * kc, const float * vc, const float * kb, const float * vb, float * part,
                            int lo, int nc, int B, int H, int KVH, float scale, int S) {
    __shared__ float sc[ACH];
    __shared__ float sh[32];
    __shared__ float4 pacc[4][32];
    const int h = blockIdx.x, b = blockIdx.y, s = blockIdx.z, g = h / (H / KVH), nk = nc + B;
    const int KD = KVH * HD;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int k0 = s * ACH, k1 = min(nk, k0 + ACH);
    const float4 qv = ((const float4 *) (q + ((int64_t) b * H + h) * HD))[lane];
    float mx = -INFINITY;
    for (int k = k0 + wp; k < k1; k += nw) {
        const float * kr = k < nc ? kc + (int64_t) (lo + k) * KD + g * HD : kb + (int64_t) (k - nc) * KD + g * HD;
        const float4 kv = __ldg(((const float4 *) kr) + lane);
        float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        d *= scale;
        if (lane == 0) sc[k - k0] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, sh);
    float sum = 0.0f;
    for (int k = k0 + (int) threadIdx.x; k < k1; k += blockDim.x) { const float e = expf(sc[k - k0] - mx); sc[k - k0] = e; sum += e; }
    sum = block_sum(sum, sh);
    __syncthreads();
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = k0 + wp; k < k1; k += nw) {
        const float * vr = k < nc ? vc + (int64_t) (lo + k) * KD + g * HD : vb + (int64_t) (k - nc) * KD + g * HD;
        const float4 v = __ldg(((const float4 *) vr) + lane);
        const float p = sc[k - k0];
        acc.x += p * v.x; acc.y += p * v.y; acc.z += p * v.z; acc.w += p * v.w;
    }
    pacc[wp][lane] = acc;
    __syncthreads();
    if (wp == 0) {
        float4 r = pacc[0][lane];
        for (int w = 1; w < nw; w++) { r.x += pacc[w][lane].x; r.y += pacc[w][lane].y; r.z += pacc[w][lane].z; r.w += pacc[w][lane].w; }
        float * pp = part + (((int64_t) b * H + h) * S + s) * 132;
        ((float4 *) pp)[lane] = r;
        if (lane == 0) { pp[128] = mx; pp[129] = sum; }
    }
}
__global__ void attn_comb_k(const float * part, float * out, int H, int S) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const float * pp = part + ((int64_t) b * H + h) * S * 132;
    float M = -INFINITY;
    for (int s = 0; s < S; s++) M = fmaxf(M, pp[s * 132 + 128]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < S; s++) { const float w = expf(pp[s * 132 + 128] - M); num += w * pp[s * 132 + d]; den += w * pp[s * 132 + 129]; }
    out[((int64_t) b * H + h) * HD + d] = num / den;
}

// reduced draft vocabulary: rows ids[i] of a row-major weight (rb bytes per row, 16-byte multiples) into dst row i
__global__ void gather_rows_k(const char * src, const int32_t * ids, char * dst, int n, size_t rb) {
    const int i = blockIdx.y;
    if (i >= n) return;
    const uint4 * s = (const uint4 *) (src + (size_t) ids[i] * rb);
    uint4 * d = (uint4 * ) (dst + (size_t) i * rb);
    for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < rb / 16; j += (size_t) gridDim.x * blockDim.x) d[j] = s[j];
}
// tok[0] (an index into the reduced vocabulary) -> its token id
__global__ void map_id_k(int32_t * tok, const int32_t * ids) { if (threadIdx.x == 0) *tok = ids[*tok]; }
// draft confidence: p_top of the softcapped distribution of logits x[n] (pre-softcap; softcap is monotone so the argmax
// is the same), given its max mxv: p = 1 / sum_j exp(cap tanh(x_j / cap) - cap tanh(mx / cap)); one block, into *p
__global__ void ptop_k(const float * x, int n, const int32_t * ix, float cap, float * p) {
    __shared__ float sh[32];
    const float m = x[*ix], cm = cap > 0 ? cap * tanhf(m / cap) : m;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = x[i]; s += expf((cap > 0 ? cap * tanhf(v / cap) : v) - cm); }
    s = block_sum(s, sh);
    if (threadIdx.x == 0) *p = 1.0f / s;
}

// BF16 [n_out][n_in] weight on T <= 8 rows (the draft block): warp = one output row, lane reads 8 weights (16 B) per
// load, 4 loads in flight; the x rows are staged TC at a time in shared memory (dynamic, TC * n_in floats). Drafts only.
template <int TC>
__global__ void __launch_bounds__(256) bf16T_k(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                              int n_in, int n_out, int T) {
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint4 * wr = (const uint4 *) (W + (size_t) min(row, n_out - 1) * n_in);
    const int nc = n_in / 8;
    for (int t0 = 0; t0 < T; t0 += TC) {
        const int nt = min(TC, T - t0);
        __syncthreads();
        for (int j = 0; j < nt; j++)
            for (int i = threadIdx.x; i < n_in / 4; i += blockDim.x)
                ((float4 *) (xs + (size_t) j * n_in))[i] = __ldg((const float4 *) (x + (size_t) (t0 + j) * n_in) + i);
        __syncthreads();
        float acc[TC];
#pragma unroll
        for (int j = 0; j < TC; j++) acc[j] = 0.0f;
#pragma unroll 4
        for (int c = lane; c < nc; c += 32) {
            const uint4 q = __ldg(wr + c);
            float w[8];
            w[0] = __uint_as_float(q.x << 16); w[1] = __uint_as_float(q.x & 0xffff0000u);
            w[2] = __uint_as_float(q.y << 16); w[3] = __uint_as_float(q.y & 0xffff0000u);
            w[4] = __uint_as_float(q.z << 16); w[5] = __uint_as_float(q.z & 0xffff0000u);
            w[6] = __uint_as_float(q.w << 16); w[7] = __uint_as_float(q.w & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < TC; j++) {
                const float4 a = ((const float4 *) (xs + (size_t) j * n_in))[2 * c], b = ((const float4 *) (xs + (size_t) j * n_in))[2 * c + 1];
                acc[j] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
            }
        }
#pragma unroll
        for (int j = 0; j < TC; j++) {
            float v = acc[j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && j < nt && row < n_out) y[(size_t) (t0 + j) * n_out + row] = v;
        }
    }
}

// raw [3R] (+ bias already added): gate, cand, out. state = sig(gate)*state + (1-sig(gate))*tanh(cand); lat = tanh(out)
__global__ void markov_gate_k(const float * raw, float * state, float * lat, int R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= R) return;
    const float g = 1.0f / (1.0f + expf(-raw[c]));
    state[c] = g * state[c] + (1.0f - g) * tanhf(raw[R + c]);
    lat[c] = tanhf(raw[2 * R + c]);
}

__global__ void softcap_k(float * x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}


// rows [T][KD]: copy row t to dst row pos0 + t when pos0 + t < lim (context rows past the limit are not kept)
__global__ void put_rows_k(const float * src, float * dst, int pos0, int lim, int KD) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= KD || pos0 + t >= lim) return;
    dst[(int64_t) (pos0 + t) * KD + c] = src[(int64_t) t * KD + c];
}

// argmax over n values (largest value, lowest index on ties; NaN never wins). Pass 1: one (val, idx) per block.
__global__ void argmax1_k(const float * x, int n, float * pv, int32_t * pi) {
    __shared__ float sv[256]; __shared__ int si[256];
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o]; const int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pv[blockIdx.x] = sv[0]; pi[blockIdx.x] = si[0]; }
}
// pass 2 (one block of nb threads, nb power of two <= 256): writes the winner to *out
__global__ void argmax2_k(const float * pv, const int32_t * pi, int nb, int32_t * out) {
    __shared__ float sv[256]; __shared__ int si[256];
    sv[threadIdx.x] = threadIdx.x < nb ? pv[threadIdx.x] : -INFINITY;
    si[threadIdx.x] = threadIdx.x < nb ? pi[threadIdx.x] : 0x7fffffff;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o]; const int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0] == 0x7fffffff ? 0 : si[0];
}

// Markov input for one step: rin = [state | markov_w1[*prev] | hidden row | f_rnn row] (BF16 w1 row widened)
__global__ void rnn_in_k(const float * state, const uint16_t * w1, const int32_t * prev, const float * hrow, const float * frow,
                         float * rin, int R, int E) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) rin[i] = state[i];
    else if (i < 2 * R) rin[i] = __uint_as_float((uint32_t) w1[(int64_t) *prev * R + (i - R)] << 16);
    else if (i < 2 * R + E) rin[i] = hrow[i - 2 * R];
    else if (i < 2 * R + 2 * E) rin[i] = frow[i - 2 * R - E];
}

// z[t][e] = hid[t + 1][e] + b[e] (the mask rows plus the hidden_out bias, for the folded head)
__global__ void zrows_k(const float * hid, const float * b, float * z, int n, int E) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * E) z[i] = hid[E + i] + b[i % E];
}

// y [8][V] (columns t0..t0+7 of F^T) -> F [V][R] BF16 (round to nearest even)
__global__ void fold_put_k(const float * y, uint16_t * F, int V, int R, int t0, int nt) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) V * nt) return;
    const int t = (int) (i / V), v = (int) (i % V);
    const uint32_t u = __float_as_uint(y[i]);
    const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    F[(int64_t) v * R + t0 + t] = (uint16_t) r;
}

} // namespace mtpk

namespace {

float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

struct st_entry { std::string dtype; std::vector<int64_t> shape; size_t a = 0, b = 0; };

// minimal parser of the safetensors JSON header (flat {"name": {"dtype":..,"shape":[..],"data_offsets":[a,b]}})
std::map<std::string, st_entry> parse_st_header(const std::string & j) {
    std::map<std::string, st_entry> out;
    size_t i = 0;
    auto skip = [&]() { while (i < j.size() && (j[i] == ' ' || j[i] == '\n' || j[i] == '\r' || j[i] == '\t' || j[i] == ',' || j[i] == ':')) i++; };
    auto str = [&]() { skip(); if (j[i] != '"') throw std::runtime_error("ink_mtp: bad safetensors header"); size_t e = j.find('"', i + 1); std::string s = j.substr(i + 1, e - i - 1); i = e + 1; return s; };
    auto nums = [&]() { skip(); std::vector<int64_t> v; i++; while (true) { skip(); if (j[i] == ']') { i++; break; } size_t e; v.push_back(std::stoll(j.substr(i), &e)); i += e; } return v; };
    skip(); i++;   // {
    while (true) {
        skip();
        if (j[i] == '}') break;
        std::string name = str();
        skip(); i++;   // {
        st_entry en;
        while (true) {
            skip();
            if (j[i] == '}') { i++; break; }
            std::string key = str(); skip();
            if (key == "dtype") en.dtype = str();
            else if (key == "shape") en.shape = nums();
            else if (key == "data_offsets") { auto v = nums(); en.a = (size_t) v[0]; en.b = (size_t) v[1]; }
            else { while (j[i] != ',' && j[i] != '}') i++; }   // __metadata__ values: strings only
        }
        if (name != "__metadata__") out[name] = en;
    }
    return out;
}

} // namespace

namespace {
struct dev_guard {   // set the device for a scope, restore the caller's afterwards
    int old = 0;
    explicit dev_guard(int d) { cudaGetDevice(&old); MK(cudaSetDevice(d)); }
    ~dev_guard() { cudaSetDevice(old); }
};
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

// INK_MTP_ATTN = 0: attn_k (the original), 1: attn2_k, 2 (default): split-K attn_part_k + attn_comb_k (fixed smem)
static int mtp_attn_v() {
    static const int v = getenv("INK_MTP_ATTN") ? atoi(getenv("INK_MTP_ATTN")) : 2;
    return v;
}

ink_mtp::ink_mtp(const std::string & path, ink_model & m, int n_ctx, int dev) : m_(m), dev_(dev), n_ctx_(n_ctx) {
    const auto & hp = m.hp_;
    if (!m.has_head() || hp.n_pass != 3 || hp.n_layer != 24) throw std::runtime_error("ink_mtp: needs the whole Inkling 2 loop model");
    E_ = hp.n_embd; n_vocab_ = hp.n_vocab; n_vocab_unpadded_ = hp.n_vocab_unpadded; max_t_ = m.max_t_;
    // context rows kept: split-K attention (default, attn_v == 2) uses fixed smem so it covers the full n_ctx;
    // the legacy single-block kernels (attn_v < 2) keep (128 + context + 8) scores in 48 KB of shared memory
    ctx_lim_ = mtp_attn_v() == 2 ? n_ctx : std::min(n_ctx, 48 * 1024 / 4 - 128 - 8 - 8);
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("ink_mtp: cannot open " + path);
        f.seekg(0, std::ios::end); const size_t sz = (size_t) f.tellg(); f.seekg(0);
        st_map_.resize(sz);
        f.read(st_map_.data(), sz);
    }
    dev_guard dg(dev_);
    MK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
    cudaStream_t s = s_;
    uint64_t hn; memcpy(&hn, st_map_.data(), 8);
    auto T = parse_st_header(std::string(st_map_.data() + 8, hn));
    const char * base = st_map_.data() + 8 + hn;
    auto get = [&](const std::string & n, std::vector<int64_t> shape) -> const st_entry & {
        auto it = T.find(n);
        if (it == T.end()) throw std::runtime_error("ink_mtp: missing " + n);
        if (it->second.dtype != "BF16" || it->second.shape != shape) throw std::runtime_error("ink_mtp: dtype/shape of " + n);
        return it->second;
    };
    auto f32 = [&](const std::string & n, int64_t len) {
        const st_entry & e = get(n, {len});
        std::vector<float> h(len);
        for (int64_t i = 0; i < len; i++) { uint16_t b; memcpy(&b, base + e.a + 2 * i, 2); h[i] = bf2f(b); }
        float * d; MK(cudaMalloc(&d, len * 4)); allocs_.push_back(d);
        MK(cudaMemcpy(d, h.data(), len * 4, cudaMemcpyHostToDevice));
        return d;
    };
    // INK_MTP_Q8=0: the draft layers stay BF16. Default: quantized to Q8_0 at load (ggml's quantize_row_q8_0) and run on
    // the Q8_0 kernels: half the bytes. Only the drafts change (the target's output never depends on them).
    static const bool q8 = !(getenv("INK_MTP_Q8") && !atoi(getenv("INK_MTP_Q8")));
    // INK_MTP_Q8_MASK (debug bisect): bit 0 q/k/v/o, bit 1 k_ctx/v_ctx, bit 2 gate/up/down (default all)
    static const int q8m = getenv("INK_MTP_Q8_MASK") ? atoi(getenv("INK_MTP_Q8_MASK")) : 7;
    // INK_MTP_Q4=1 (test, default off): the draft layers as Q4_0 instead (ggml's quantize_row_q4_0_ref) on the q4r
    // kernels (a16 activation, 1..8 columns per launch). INK_MTP_Q4_EMU=1: the Q4_0 values back as BF16 on the BF16 path.
    // INK_MTP_Q8_MASK picks the matrix groups for Q4 too.
    static const bool q4 = getenv("INK_MTP_Q4") && atoi(getenv("INK_MTP_Q4"));
    // INK_MTP_Q2=1 (test, default off): the draft layers as Q2_K (84-byte blocks of 256: 16 sub-blocks of 16 with a
    // 4-bit scale and 4-bit min each, f16 d / dmin) on the existing q2kr kernels (up to 4 columns per launch).
    // Simple quantizer: per sub-block min/max affine (min clamped to <= 0), no iterative search like ggml's
    // make_qkx2_quants, so its error is a little worse than llama.cpp's Q2_K. INK_MTP_Q2_EMU=1: the values as BF16.
    static const bool q2 = getenv("INK_MTP_Q2") && atoi(getenv("INK_MTP_Q2"));
    auto mat = [&](const std::string & n, int64_t n_out, int64_t n_in, int lq = 0) {
        const st_entry & e = get(n, {n_out, n_in});
        if ((lq & q8m) && q2 && n_in % 512 == 0) {
            const int64_t nb = n_in / 256;
            std::vector<uint8_t> qb((size_t) n_out * nb * 84, 0);
            std::vector<uint16_t> hb;
            const bool emu = getenv("INK_MTP_Q2_EMU") && atoi(getenv("INK_MTP_Q2_EMU"));
            if (emu) hb.resize((size_t) n_out * n_in);
            for (int64_t r = 0; r < n_out; r++)
                for (int64_t bk = 0; bk < nb; bk++) {
                    float v[256], sc[16], mn[16], smax = 0.0f, mmax = 0.0f;
                    for (int j = 0; j < 256; j++) {
                        uint16_t bb; memcpy(&bb, base + e.a + 2 * (r * n_in + bk * 256 + j), 2);
                        v[j] = bf2f(bb);
                    }
                    for (int s16 = 0; s16 < 16; s16++) {
                        float lo = 0.0f, hi = -1e30f;
                        for (int l = 0; l < 16; l++) { lo = std::min(lo, v[s16 * 16 + l]); hi = std::max(hi, v[s16 * 16 + l]); }
                        sc[s16] = std::max(0.0f, (hi - lo) / 3.0f); mn[s16] = -lo;
                        smax = std::max(smax, sc[s16]); mmax = std::max(mmax, mn[s16]);
                    }
                    uint8_t * o = qb.data() + ((size_t) r * nb + bk) * 84;   // scales[16], qs[64], d, dmin
                    const __half hd = __float2half(smax / 15.0f), hm = __float2half(mmax / 15.0f);
                    memcpy(o + 80, &hd, 2); memcpy(o + 82, &hm, 2);
                    const float d = __half2float(hd), dm = __half2float(hm);
                    for (int s16 = 0; s16 < 16; s16++) {
                        const int is = d > 0 ? std::min(15, (int) lrintf(sc[s16] / d)) : 0;
                        const int im = dm > 0 ? std::min(15, (int) lrintf(mn[s16] / dm)) : 0;
                        o[s16] = (uint8_t) (is | (im << 4));
                        const float dl = d * is, ml = dm * im;
                        for (int l = 0; l < 16; l++) {
                            const int el = s16 * 16 + l;   // dequantize_row_q2_K order: 128-halves, shift pairs, 16-runs
                            const int q = dl > 0 ? std::max(0, std::min(3, (int) lrintf((v[el] + ml) / dl))) : 0;
                            const int n128 = el / 128, rr = el % 128, jj = rr / 32, half = (rr % 32) / 16;
                            o[16 + n128 * 32 + half * 16 + l] |= (uint8_t) (q << (2 * jj));
                            if (emu) {
                                const float w = dl * q - ml; uint32_t u; memcpy(&u, &w, 4);
                                hb[(size_t) r * n_in + bk * 256 + el] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                            }
                        }
                    }
                }
            if (emu) {
                void * dp; MK(cudaMalloc(&dp, hb.size() * 2)); allocs_.push_back(dp);
                MK(cudaMemcpyAsync(dp, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice, s));
                fast::packed_weight w = fast::pack_weight(30, dp, n_in, n_out, s);
                MK(cudaStreamSynchronize(s));
                return w;
            }
            void * dp; MK(cudaMalloc(&dp, qb.size())); allocs_.push_back(dp);
            MK(cudaMemcpyAsync(dp, qb.data(), qb.size(), cudaMemcpyHostToDevice, s));   // same stream as the in-place repack
            fast::packed_weight w = fast::pack_weight(10 /*GGML_TYPE_Q2_K*/, dp, n_in, n_out, s);
            MK(cudaStreamSynchronize(s));
            if (!w.data || !w.bytes || w.layout != fast::LAYOUT_Q2KR) throw std::runtime_error("ink_mtp: no Q2_K q2kr matvec for " + n);
            return w;
        }
        if ((lq & q8m) && q4 && n_in % 256 == 0) {
            const int64_t nb = n_in / 32;
            std::vector<char> qb((size_t) n_out * nb * 18);
            for (int64_t r = 0; r < n_out; r++)
                for (int64_t bk = 0; bk < nb; bk++) {
                    float v[32], amax = 0.0f, mx = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        uint16_t bb; memcpy(&bb, base + e.a + 2 * (r * n_in + bk * 32 + j), 2);
                        v[j] = bf2f(bb);
                        if (fabsf(v[j]) > amax) { amax = fabsf(v[j]); mx = v[j]; }
                    }
                    const float dq = mx / -8.0f, id = dq ? 1.0f / dq : 0.0f;
                    char * o = qb.data() + ((size_t) r * nb + bk) * 18;
                    const __half hd = __float2half(dq); memcpy(o, &hd, 2);
                    for (int j = 0; j < 16; j++) {
                        const int x0 = std::min(15, (int) (int8_t) (v[j] * id + 8.5f));
                        const int x1 = std::min(15, (int) (int8_t) (v[j + 16] * id + 8.5f));
                        o[2 + j] = (char) (uint8_t) (x0 | (x1 << 4));
                    }
                }
            if (getenv("INK_MTP_Q4_EMU") && atoi(getenv("INK_MTP_Q4_EMU"))) {   // debug: Q4_0 values as BF16 on the BF16 path
                std::vector<uint16_t> hb((size_t) n_out * n_in);
                for (int64_t r = 0; r < n_out; r++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        const char * o = qb.data() + ((size_t) r * nb + bk) * 18;
                        __half hd; memcpy(&hd, o, 2); const float d = __half2float(hd);
                        for (int j = 0; j < 32; j++) {
                            const uint8_t c = (uint8_t) o[2 + (j & 15)];
                            const float v = d * (float) ((j < 16 ? (c & 15) : (c >> 4)) - 8); uint32_t u; memcpy(&u, &v, 4);
                            hb[(size_t) r * n_in + bk * 32 + j] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                        }
                    }
                void * d; MK(cudaMalloc(&d, hb.size() * 2)); allocs_.push_back(d);
                MK(cudaMemcpyAsync(d, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice, s));
                fast::packed_weight w = fast::pack_weight(30, d, n_in, n_out, s);
                MK(cudaStreamSynchronize(s));
                return w;
            }
            void * d; MK(cudaMalloc(&d, qb.size())); allocs_.push_back(d);
            MK(cudaMemcpyAsync(d, qb.data(), qb.size(), cudaMemcpyHostToDevice, s));   // same stream as the in-place repack
            fast::packed_weight w = fast::pack_weight(2 /*GGML_TYPE_Q4_0*/, d, n_in, n_out, s);
            MK(cudaStreamSynchronize(s));   // qb is freed on return
            if (!w.data || !w.bytes || w.layout != fast::LAYOUT_Q4R) throw std::runtime_error("ink_mtp: no Q4_0 q4r matvec for " + n);
            return w;
        }
        if ((lq & q8m) && q8 && n_in % 256 == 0) {
            const int64_t nb = n_in / 32;
            std::vector<char> qb((size_t) n_out * nb * 34);
            for (int64_t r = 0; r < n_out; r++)
                for (int64_t bk = 0; bk < nb; bk++) {
                    float v[32], amax = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        uint16_t bb; memcpy(&bb, base + e.a + 2 * (r * n_in + bk * 32 + j), 2);
                        v[j] = bf2f(bb); amax = std::max(amax, fabsf(v[j]));
                    }
                    const float dq = amax / 127.0f, id = dq ? 1.0f / dq : 0.0f;
                    char * o = qb.data() + ((size_t) r * nb + bk) * 34;
                    const __half hd = __float2half(dq); memcpy(o, &hd, 2);
                    for (int j = 0; j < 32; j++) o[2 + j] = (char) (int8_t) roundf(v[j] * id);
                }
            if (getenv("INK_MTP_Q8_EMU")) {   // debug: the Q8_0 values back as BF16 on the BF16 path (numerics vs kernel)
                std::vector<uint16_t> hb((size_t) n_out * n_in);
                for (int64_t r = 0; r < n_out; r++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        const char * o = qb.data() + ((size_t) r * nb + bk) * 34;
                        __half hd; memcpy(&hd, o, 2); const float d = __half2float(hd);
                        for (int j = 0; j < 32; j++) {
                            const float v = d * (float) (int8_t) o[2 + j]; uint32_t u; memcpy(&u, &v, 4);
                            hb[(size_t) r * n_in + bk * 32 + j] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                        }
                    }
                void * d; MK(cudaMalloc(&d, hb.size() * 2)); allocs_.push_back(d);
                MK(cudaMemcpy(d, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
                return fast::pack_weight(30, d, n_in, n_out, s);
            }
            // the copy goes on s itself: a pageable cudaMemcpy can return before the device write lands, and s is a
            // non-blocking stream, so the in-place Q8R repack on s could read a half-copied weight (it did: 0 acceptance)
            void * d; MK(cudaMalloc(&d, qb.size())); allocs_.push_back(d);
            MK(cudaMemcpyAsync(d, qb.data(), qb.size(), cudaMemcpyHostToDevice, s));
            fast::packed_weight w = fast::pack_weight(8 /*GGML_TYPE_Q8_0*/, d, n_in, n_out, s);
            MK(cudaStreamSynchronize(s));   // qb is freed on return
            if (!w.data || !w.bytes) throw std::runtime_error("ink_mtp: no Q8_0 matvec for " + n);
            return w;
        }
        void * d; MK(cudaMalloc(&d, e.b - e.a)); allocs_.push_back(d);
        MK(cudaMemcpy(d, base + e.a, e.b - e.a, cudaMemcpyHostToDevice));
        fast::packed_weight w = fast::pack_weight(30 /*GGML_TYPE_BF16*/, d, n_in, n_out, s);
        if (!w.data || !w.bytes) throw std::runtime_error("ink_mtp: no BF16 matvec for " + n);
        return w;
    };
    const int64_t E = E_, QD = 3072, KD = 1024, FF = 9216;
    void * scr_tmp_ = nullptr;
    if (getenv("INK_MTP_Q8_CHECK")) { MK(cudaMalloc(&scr_tmp_, fast::matvec_scratch_bytes(E, 8))); allocs_.push_back(scr_tmp_); }
    L_.resize(3);
    for (int i = 0; i < 3; i++) {
        const std::string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.";
        auto & l = L_[i];
        l.local = i == 0 || i == 2;   // mtp_config.local_layer_ids
        l.in_norm = f32(p + "input_layernorm.weight", E);
        l.post_norm = f32(p + "post_attention_layernorm.weight", E);
        l.ctx_norm = f32(p + "dflare_norm.weight", E);
        l.q_norm = f32(a + "q_norm.weight", 128);
        l.k_norm = f32(a + "k_norm.weight", 128);
        l.kc_norm = f32(a + "k_norm_ctx.weight", 128);
        l.wq = mat(a + "q_proj.weight", QD, E, 1);
        l.wk = mat(a + "k_proj.weight", KD, E, 1);
        l.wv = mat(a + "v_proj.weight", KD, E, 1);
        l.wo = mat(a + "o_proj.weight", E, QD, 1);
        l.wkc = mat(a + "k_proj_ctx.weight", KD, E, 2);
        l.wvc = mat(a + "v_proj_ctx.weight", KD, E, 2);
        l.gate = mat(p + "mlp.gate_proj.weight", FF, E, 4);
        l.up = mat(p + "mlp.up_proj.weight", FF, E, 4);
        l.down = mat(p + "mlp.down_proj.weight", E, FF, 4);
        MK(cudaMalloc(&l.kc, (size_t) ctx_lim_ * KD * 4)); allocs_.push_back(l.kc);
        MK(cudaMalloc(&l.vc, (size_t) ctx_lim_ * KD * 4)); allocs_.push_back(l.vc);
    }
    MK(cudaDeviceSynchronize());   // every legacy-stream weight copy has landed before s uses the weights
    if (getenv("INK_MTP_Q8_CHECK")) {   // debug: layer 0 q_proj as Q8_0 vs BF16 on 8 random rows (max |diff| / max |ref|)
        fast::packed_weight a8 = mat("layers.0.self_attn.q_proj.weight", QD, E, 1), ab = mat("layers.0.self_attn.q_proj.weight", QD, E, 0);
        std::vector<float> hx((size_t) 8 * E);
        for (size_t i = 0; i < hx.size(); i++) hx[i] = (float) ((i * 2654435761u % 1000) / 500.0 - 1.0);
        float * dx, * y8, * yb; MK(cudaMalloc(&dx, hx.size() * 4)); MK(cudaMalloc(&y8, (size_t) 8 * QD * 4)); MK(cudaMalloc(&yb, (size_t) 8 * QD * 4));
        MK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        for (int T : {1, 4, 8}) {
            MK(cudaMemset(y8, 0, (size_t) 8 * QD * 4)); MK(cudaMemset(yb, 0, (size_t) 8 * QD * 4));
            fast::matvec(a8, dx, y8, T, scr_tmp_, s); fast::matvec(ab, dx, yb, T, scr_tmp_, s);
            std::vector<float> h8((size_t) T * QD), hb((size_t) T * QD);
            MK(cudaMemcpyAsync(h8.data(), y8, h8.size() * 4, cudaMemcpyDeviceToHost, s));
            MK(cudaMemcpyAsync(hb.data(), yb, hb.size() * 4, cudaMemcpyDeviceToHost, s));
            MK(cudaStreamSynchronize(s));
            double md = 0, mr = 0;
            for (size_t i = 0; i < h8.size(); i++) { md = std::max(md, (double) fabsf(h8[i] - hb[i])); mr = std::max(mr, (double) fabsf(hb[i])); }
            fprintf(stderr, "ink_mtp: Q8 check T %d layout %d: max|diff| %.4g max|ref| %.4g  y8[0..2] %g %g %g yb %g %g %g\n", T, a8.layout, md, mr,
                    h8[0], h8[1], h8[2], hb[0], hb[1], hb[2]);
        }
    }
    mask_ = f32("mask_embed", E);
    norm_ = f32("norm.weight", E);
    const std::string mh = "markov_head.";
    mk_norm_ = f32(mh + "dflare_norm.weight", E);
    rnn_ = mat(mh + "rnn_proj.weight", 3 * rank_, 2 * rank_ + 2 * E);
    rnn_b_ = f32(mh + "rnn_proj.bias", 3 * rank_);
    ho_ = mat(mh + "hidden_out.weight", E, rank_);
    ho_b_ = f32(mh + "hidden_out.bias", E);
    std::vector<float> hoT((size_t) rank_ * E);   // hidden_out^T [rank][E] f32, for the fold
    {
        const st_entry & e = get(mh + "hidden_out.weight", {E, rank_});
        for (int64_t r = 0; r < E; r++)
            for (int c = 0; c < rank_; c++) { uint16_t b; memcpy(&b, base + e.a + 2 * (r * rank_ + c), 2); hoT[(size_t) c * E + r] = bf2f(b); }
    }
    {
        const st_entry & e = get(mh + "markov_w1.weight", {n_vocab_, rank_});
        MK(cudaMalloc(&w1_, (size_t) n_vocab_ * rank_ * 2)); allocs_.push_back(w1_);
        MK(cudaMemcpy(w1_, base + e.a, (size_t) n_vocab_ * rank_ * 2, cudaMemcpyHostToDevice));
        // fuse_weight [4][4]: row i = draft layer i, row 3 = Markov head; softmax over the 4 taps (f64)
        const st_entry & fw = get("fuse_weight", {4, 4});
        for (int r = 0; r < 4; r++) {
            double v[4], mx = -1e30, z = 0;
            for (int c = 0; c < 4; c++) { uint16_t b; memcpy(&b, base + fw.a + 2 * (r * 4 + c), 2); v[c] = bf2f(b); mx = std::max(mx, v[c]); }
            for (int c = 0; c < 4; c++) { v[c] = exp(v[c] - mx); z += v[c]; }
            for (int c = 0; c < 4; c++) alpha_[r][c] = (float) (v[c] / z);
        }
    }
    st_map_.clear(); st_map_.shrink_to_fit();
    auto buf = [&](float *& p, size_t n) { MK(cudaMalloc(&p, n * 4)); allocs_.push_back(p); };
    // the target's token-embedding norm and LM head on this device
    buf(tok_norm_, E);
    MK(cudaMemcpyPeer(tok_norm_, dev_, m.tok_norm_, 0, E * 4));
    head_ = m.head_;
    if (dev_ != 0) {
        void * d; MK(cudaMalloc(&d, head_.bytes)); allocs_.push_back(d);
        MK(cudaMemcpyPeer(d, dev_, m.head_.data, 0, head_.bytes));
        head_.data = d;
        MK(cudaDeviceSynchronize());   // the gathers / fold below run on the non-blocking stream s
    }
    {
        size_t scr = 0;
        for (int64_t n : {E, QD, FF, 2 * (int64_t) rank_ + 2 * E, (int64_t) rank_}) scr = std::max(scr, fast::matvec_scratch_bytes(n, 8));
        MK(cudaMalloc(&scr_, scr)); allocs_.push_back(scr_);
    }
    const int B = 8, mt = std::max(B, max_t_);
    buf(stage_, (size_t) 4 * max_t_ * E); buf(frnn_, (size_t) ctx_lim_ * E);
    buf(x_, (size_t) B * E); buf(res_, (size_t) B * E); buf(xn_, (size_t) mt * E); buf(mixc_, (size_t) mt * E);
    buf(q_, (size_t) B * QD); buf(k_, (size_t) mt * KD); buf(v_, (size_t) mt * KD); buf(att_, (size_t) B * QD);
    buf(o_, (size_t) B * E); buf(g_, (size_t) B * FF); buf(u_, (size_t) B * FF); buf(hid_, (size_t) B * E);
    buf(rin_, 2 * rank_ + 2 * E); buf(raw_, 3 * rank_); buf(state_, rank_); buf(lat_, rank_); buf(z_, (size_t) B * E);
    buf(lg_, n_vocab_); buf(base_, (size_t) 7 * n_vocab_); buf(amv_, 256); buf(ptop_, 8);
    buf(apart_, (size_t) 8 * 24 * ((ctx_lim_ + 8 + mtpk::ACH - 1) / mtpk::ACH) * 132);
    MK(cudaMalloc(&pos_, (size_t) mt * 4)); allocs_.push_back(pos_);
    MK(cudaMalloc(&tok_, 8 * 4)); allocs_.push_back(tok_);
    MK(cudaMalloc(&ami_, 256 * 4)); allocs_.push_back(ami_);
    MK(cudaMemsetAsync(stage_, 0, (size_t) 4 * max_t_ * E * 4, s));
    // fold: F = W_head . hidden_out, [vocab][rank] BF16 (columns of F^T from head matvecs over hidden_out^T rows)
    {
        float * xin = nullptr, * yout = nullptr; uint16_t * F = nullptr;
        buf(xin, (size_t) 8 * E);
        MK(cudaMalloc(&yout, (size_t) 8 * n_vocab_ * 4));
        MK(cudaMalloc(&F, (size_t) n_vocab_ * rank_ * 2)); allocs_.push_back(F);
        for (int t0 = 0; t0 < rank_; t0 += 8) {
            MK(cudaMemcpyAsync(xin, hoT.data() + (size_t) t0 * E, (size_t) 8 * E * 4, cudaMemcpyHostToDevice, s));
            mv(head_, xin, yout, 8);
            const int64_t n = (int64_t) 8 * n_vocab_;
            mtpk::fold_put_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(yout, F, n_vocab_, rank_, t0, 8);
            MK(cudaStreamSynchronize(s));   // xin is refilled from the host next
        }
        cudaFree(yout);
        // INK_MTP_VOCAB=N (default 32768, 0 = full): drafts pick their argmax over the first N ids of
        // src/ink_draft_vocab.inc only (specials, then ids by frequency in a text sample; the vocabulary's id order is
        // not a frequency order: " a" is 149878).
        // The head base and the fold run over those N rows only. Drafts only; verify keeps the full head.
        nsub_ = 32768;
        if (const char * ev = getenv("INK_MTP_VOCAB")) nsub_ = atoi(ev);
        if (nsub_ > 0 && nsub_ < n_vocab_unpadded_ && head_.layout == fast::LAYOUT_Q8R) {
            static const int32_t dv[] = {
#include "ink_draft_vocab.inc"
            };
            const int nsp = std::max(0, n_vocab_unpadded_ - 199990);
            std::vector<int32_t> ids;
            for (int32_t v : dv) if ((int) ids.size() < nsub_ && v >= 0 && v < n_vocab_unpadded_) ids.push_back(v);
            nsub_ = (int) ids.size();
            MK(cudaMalloc(&ids_, ids.size() * 4)); allocs_.push_back(ids_);
            MK(cudaMemcpyAsync(ids_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, s));
            const size_t rbh = (size_t) head_.bytes / head_.n_out, rbf = (size_t) rank_ * 2;
            void * hs = nullptr, * fs = nullptr;
            MK(cudaMalloc(&hs, rbh * nsub_)); allocs_.push_back(hs);
            MK(cudaMalloc(&fs, rbf * nsub_)); allocs_.push_back(fs);
            mtpk::gather_rows_k<<<dim3(4, (unsigned) nsub_), 128, 0, s>>>((const char *) head_.data, ids_, (char *) hs, nsub_, rbh);
            mtpk::gather_rows_k<<<dim3(1, (unsigned) nsub_), 32, 0, s>>>((const char *) F, ids_, (char *) fs, nsub_, rbf);
            MK(cudaStreamSynchronize(s));
            head_sub_ = head_; head_sub_.data = hs; head_sub_.n_out = nsub_; head_sub_.bytes = rbh * nsub_;
            fold_sub_ = fast::pack_weight(30, fs, rank_, nsub_, s);
            if (!fold_sub_.data) throw std::runtime_error("ink_mtp: no BF16 matvec for the reduced folded head");
            fprintf(stderr, "ink_mtp: draft vocabulary %d ids (%d specials)\n", nsub_, nsp);
        } else nsub_ = 0;
        fold_ = fast::pack_weight(30, F, rank_, n_vocab_, s);
        if (!fold_.data) throw std::runtime_error("ink_mtp: no BF16 matvec for the folded head");
    }
    // taps: inputs of execution visits 5, 23, 41 (cache slots 5, 29, 47) and the final-norm output (slot -1), copied
    // to this device on the target's stream
    m.tap = [this](int slot, const float * cur, int T) {
        const int j = slot == 5 ? 0 : slot == 29 ? 1 : slot == 47 ? 2 : slot == -1 ? 3 : -1;
        if (j < 0) return;
        MK(cudaMemcpyAsync(stage_ + (size_t) j * max_t_ * E_, cur, (size_t) T * E_ * 4, cudaMemcpyDefault, m_.s_));
    };
    MK(cudaStreamSynchronize(s));
    size_t fr = 0, tot = 0; MK(cudaMemGetInfo(&fr, &tot));
    fprintf(stderr, "ink_mtp: draft layers %s (gate/up layout %s)\n",
            q2 ? (getenv("INK_MTP_Q2_EMU") && atoi(getenv("INK_MTP_Q2_EMU")) ? "Q2_K emulated on BF16" : "Q2_K") :
            q4 ? (getenv("INK_MTP_Q4_EMU") && atoi(getenv("INK_MTP_Q4_EMU")) ? "Q4_0 emulated on BF16" : "Q4_0")
               : q8 ? (getenv("INK_MTP_Q8_EMU") ? "Q8_0 emulated on BF16" : "Q8_0") : "BF16",
            fast::kernel_name(L_[0].gate));
    fprintf(stderr, "ink_mtp: loaded %s on GPU %d (3 layers, rank %d, context rows < %d), %.0f MiB free after; fuse alpha rows "
            "%.3f %.3f %.3f %.3f | ... | %.3f %.3f %.3f %.3f\n", path.c_str(), dev_, rank_, ctx_lim_, fr / 1048576.0,
            alpha_[0][0], alpha_[0][1], alpha_[0][2], alpha_[0][3], alpha_[3][0], alpha_[3][1], alpha_[3][2], alpha_[3][3]);
}

ink_mtp::~ink_mtp() {
    m_.tap = nullptr;
    dev_guard dg(dev_);
    for (void * p : allocs_) cudaFree(p);
    if (s_) cudaStreamDestroy(s_);
}

void ink_mtp::mv(const fast::packed_weight & w, const float * x, float * y, int T) {
    // INK_MTP_BF16K=1: bf16T_k for BF16 weights at T > 1 (measured slower than float_gemv: 7.7 vs 5.6 ms per draft)
    static const bool bk = getenv("INK_MTP_BF16K") && atoi(getenv("INK_MTP_BF16K"));
    if (bk && w.type == 30 && T > 1 && w.n_in % 8 == 0 && ((uintptr_t) x) % 16 == 0 && w.layout == fast::LAYOUT_RAW) {
        const int ni = (int) w.n_in, no = (int) w.n_out;
        const unsigned g = (unsigned) ((no + 7) / 8);
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int n = std::min(8, T - t0);
            const float * xx = x + (int64_t) t0 * ni; float * yy = y + (int64_t) t0 * no;
            const uint16_t * W = (const uint16_t *) w.data;
            if ((size_t) 4 * ni * 4 <= 48 * 1024) mtpk::bf16T_k<4><<<g, 256, (size_t) 4 * ni * 4, s_>>>(W, xx, yy, ni, no, n);
            else if ((size_t) 2 * ni * 4 <= 48 * 1024) mtpk::bf16T_k<2><<<g, 256, (size_t) 2 * ni * 4, s_>>>(W, xx, yy, ni, no, n);
            else mtpk::bf16T_k<1><<<g, 256, (size_t) ni * 4, s_>>>(W, xx, yy, ni, no, n);
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n = std::min(8, T - t0);
        fast::matvec(w, x + (int64_t) t0 * w.n_in, y + (int64_t) t0 * w.n_out, n, scr_, s_);
    }
}

void ink_mtp::embed(int token, float * dst) {
    const gguf_tensor * te = m_.tok_embd_;
    const size_t rb = (size_t) E_ / 32 * 34;
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("ink_mtp: token out of range");
    const uint8_t * b = te->data + rb * token;
    std::vector<float> e(E_);
    for (int i = 0; i < E_ / 32; i++) {
        __half_raw hr; memcpy(&hr.x, b + 34 * i, 2);
        const float d = __half2float(__half(hr));
        for (int j = 0; j < 32; j++) e[i * 32 + j] = d * (float) (int8_t) b[34 * i + 2 + j];
    }
    MK(cudaMemcpyAsync(xn_, e.data(), E_ * 4, cudaMemcpyHostToDevice, s_));
    MK(cudaStreamSynchronize(s_));
    k::rmsnorm(xn_, tok_norm_, dst, 1, E_, m_.hp_.eps, s_);
}

size_t ink_mtp::ctx_rows_floats(int ld) const { return (2 * L_.size() * 1024 + (size_t) E_) * (size_t) ld; }

void ink_mtp::ctx_rows_copy(int a, int b, float * host, int row0, int ld, bool to_host) {
    if (a < row0 || b > row0 + ld || a > b) throw std::runtime_error("ink_mtp: ctx_rows_copy: bad rows");
    b = std::min(b, ctx_lim_);
    if (a >= b) return;
    dev_guard dg(dev_);
    const cudaMemcpyKind kd = cudaMemcpyDefault;
    const size_t n = (size_t) (b - a), off = (size_t) (a - row0);
    auto cp = [&](float * h, float * d, size_t w) {
        if (to_host) MK(cudaMemcpyAsync(h + off * w, d + (size_t) a * w, n * w * 4, kd, s_));
        else         MK(cudaMemcpyAsync(d + (size_t) a * w, h + off * w, n * w * 4, kd, s_));
    };
    for (size_t l = 0; l < L_.size(); l++) {
        cp(host + (2 * l) * (size_t) ld * 1024, L_[l].kc, 1024);
        cp(host + (2 * l + 1) * (size_t) ld * 1024, L_[l].vc, 1024);
    }
    cp(host + 2 * L_.size() * (size_t) ld * 1024, frnn_, (size_t) E_);
    MK(cudaStreamSynchronize(s_));
}

void ink_mtp::commit(int pos0, int T, int row0) {
    const auto t0 = std::chrono::steady_clock::now();
    dev_guard dg(dev_);
    cudaStream_t s = s_;
    const float eps = m_.hp_.eps;
    if (pos0 != committed_ || pos0 + T > n_ctx_ || T < 1 || row0 < 0 || row0 + T > max_t_)
        throw std::runtime_error("ink_mtp: commit out of order / too long");
    committed_ = pos0 + T;
    if (pos0 >= ctx_lim_ && !keep_features) return;   // past the kept context rows: nothing to store
    std::vector<int32_t> pos(T);
    std::iota(pos.begin(), pos.end(), pos0);
    MK(cudaMemcpyAsync(pos_, pos.data(), T * 4, cudaMemcpyHostToDevice, s));
    const int64_t n = (int64_t) T * E_, ts = (int64_t) max_t_ * E_;
    const float * st = stage_ + (int64_t) row0 * E_;
    auto mixrow = [&](int r, const float * gamma, float * out) {
        mtpk::mix_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(st, ts, alpha_[r][0], alpha_[r][1], alpha_[r][2], alpha_[r][3], mixc_, n);
        k::rmsnorm(mixc_, gamma, out, T, E_, eps, s);
    };
    if (pos0 < ctx_lim_) {
        const dim3 pg((1024 + 255) / 256, (unsigned) T), pe((unsigned) ((E_ + 255) / 256), (unsigned) T);
        for (int i = 0; i < 3; i++) {
            auto & l = L_[i];
            mixrow(i, l.ctx_norm, xn_);
            mv(l.wkc, xn_, k_, T);
            mv(l.wvc, xn_, v_, T);
            mtpk::headnorm_k<<<T * 8, 128, 0, s>>>(k_, l.kc_norm, eps);
            k::rope_neox(k_, pos_, T, 8, 128, 128, 1e6f, s);
            mtpk::put_rows_k<<<pg, 256, 0, s>>>(k_, l.kc, pos0, ctx_lim_, 1024);
            mtpk::put_rows_k<<<pg, 256, 0, s>>>(v_, l.vc, pos0, ctx_lim_, 1024);
        }
        mixrow(3, mk_norm_, xn_);
        mtpk::put_rows_k<<<pe, 256, 0, s>>>(xn_, frnn_, pos0, ctx_lim_, E_);
    }
    if (keep_features) {
        feat_h_.resize((size_t) (pos0 + T) * 4 * E_);
        std::vector<float> h((size_t) 4 * ts);
        MK(cudaMemcpyAsync(h.data(), stage_, h.size() * 4, cudaMemcpyDeviceToHost, s));
        MK(cudaStreamSynchronize(s));
        for (int t = 0; t < T; t++)
            for (int j = 0; j < 4; j++)
                memcpy(&feat_h_[((size_t) (pos0 + t) * 4 + j) * E_], &h[(size_t) j * ts + (size_t) (row0 + t) * E_], E_ * 4);
    }
    MK(cudaStreamSynchronize(s));   // the stage is overwritten by the next target forward
    ms_commit += ms_since(t0);
}

ink_mtp_draft ink_mtp::draft(int anchor, int pos, int n, bool keep_logits) {
    const auto t0 = std::chrono::steady_clock::now();
    dev_guard dg(dev_);
    cudaStream_t s = s_;
    const float eps = m_.hp_.eps;
    static const bool tight_b = getenv("INK_MTP_B_TIGHT") && atoi(getenv("INK_MTP_B_TIGHT"));
    const int B = tight_b ? (n + 1) : 8, H = 24, KVH = 8;
    if (!can_draft(pos, n)) throw std::runtime_error("ink_mtp: bad draft position");
    // block: row 0 = the target's normalized embedding of the anchor, rows 1..7 = mask_embed
    embed(anchor, x_);
    for (int r = 1; r < B; r++) MK(cudaMemcpyAsync(x_ + (size_t) r * E_, mask_, E_ * 4, cudaMemcpyDeviceToDevice, s));
    MK(cudaMemcpyAsync(res_, x_, (size_t) B * E_ * 4, cudaMemcpyDeviceToDevice, s));
    std::vector<int32_t> bp(B);
    std::iota(bp.begin(), bp.end(), pos);
    MK(cudaMemcpyAsync(pos_, bp.data(), B * 4, cudaMemcpyHostToDevice, s));
    MK(cudaMemcpyAsync(tok_, &anchor, 4, cudaMemcpyHostToDevice, s));
    for (auto & l : L_) {
        k::rmsnorm(res_, l.in_norm, xn_, B, E_, eps, s);
        mv(l.wq, xn_, q_, B);
        mv(l.wk, xn_, k_, B);
        mv(l.wv, xn_, v_, B);
        mtpk::headnorm_k<<<B * H, 128, 0, s>>>(q_, l.q_norm, eps);
        mtpk::headnorm_k<<<B * KVH, 128, 0, s>>>(k_, l.k_norm, eps);
        k::rope_neox(q_, pos_, B, H, 128, 128, 1e6f, s);
        k::rope_neox(k_, pos_, B, KVH, 128, 128, 1e6f, s);
        const int lo = l.local ? std::max(0, pos - 1024) : 0, nc = pos - lo;
        const int attn_v = mtp_attn_v();
        const size_t smem = (size_t) (128 + nc + B) * 4;
        if (attn_v < 2 && smem > 48 * 1024) throw std::runtime_error("ink_mtp: block attention context too long");
        if (attn_v == 0) mtpk::attn_k<<<dim3(H, B), 128, smem, s>>>(q_, l.kc, l.vc, k_, v_, att_, lo, nc, B, H, KVH, 1.0f / sqrtf(128.0f));
        else if (attn_v == 1) mtpk::attn2_k<<<dim3(H, B), 128, smem, s>>>(q_, l.kc, l.vc, k_, v_, att_, lo, nc, B, H, KVH, 1.0f / sqrtf(128.0f));
        else {
            const int S = (nc + B + mtpk::ACH - 1) / mtpk::ACH;
            mtpk::attn_part_k<<<dim3(H, B, S), 128, 0, s>>>(q_, l.kc, l.vc, k_, v_, apart_, lo, nc, B, H, KVH, 1.0f / sqrtf(128.0f), S);
            mtpk::attn_comb_k<<<dim3(H, B), 128, 0, s>>>(apart_, att_, H, S);
        }
        mv(l.wo, att_, o_, B);
        k::add(res_, o_, (int64_t) B * E_, s);
        k::rmsnorm(res_, l.post_norm, xn_, B, E_, eps, s);
        mv(l.gate, xn_, g_, B);
        mv(l.up, xn_, u_, B);
        k::silu_mul(g_, u_, (int64_t) B * 9216, s);
        mv(l.down, g_, o_, B);
        k::add(res_, o_, (int64_t) B * E_, s);
    }
    k::rmsnorm(res_, norm_, hid_, B, E_, eps, s);
    const bool fold = !keep_logits;
    if (fold) {   // base_i = W_head (h_{i+1} + b_ho), all n mask rows in one head matvec
        mtpk::zrows_k<<<(unsigned) ((n * E_ + 255) / 256), 256, 0, s>>>(hid_, ho_b_, z_, n, E_);
        mv(nsub_ ? head_sub_ : head_, z_, base_, n);
    }
    // Markov head: rin = [state | markov_w1[prev] | hidden row | f_rnn(pos - 1)]; prev = tok_[i] (tok_[0] = anchor)
    MK(cudaMemsetAsync(state_, 0, rank_ * 4, s));
    ink_mtp_draft d;
    d.pos = pos; d.anchor = anchor;
    const int nin = 2 * rank_ + 2 * E_, NB = 128;
    std::vector<float> lg;
    for (int i = 0; i < n; i++) {
        const float * hrow = hid_ + (size_t) (i + 1) * E_;
        mtpk::rnn_in_k<<<(unsigned) ((nin + 255) / 256), 256, 0, s>>>(state_, w1_, tok_ + i, hrow, frnn_ + (size_t) (pos - 1) * E_,
                                                                       rin_, rank_, E_);
        mv(rnn_, rin_, raw_, 1);
        k::add(raw_, rnn_b_, 3 * rank_, s);
        mtpk::markov_gate_k<<<(rank_ + 127) / 128, 128, 0, s>>>(raw_, state_, lat_, rank_);
        if (fold) {
            // logits before the (monotone) softcap = base_i + F lat
            if (nsub_) {
                mv(fold_sub_, lat_, lg_, 1);
                k::add(lg_, base_ + (size_t) i * nsub_, nsub_, s);
            } else {
                mv(fold_, lat_, lg_, 1);
                k::add(lg_, base_ + (size_t) i * n_vocab_, n_vocab_unpadded_, s);
            }
        } else {
            // softcap(head . (hidden + hidden_out . lat + b))
            mv(ho_, lat_, z_, 1);
            k::add(z_, ho_b_, E_, s);
            k::add(z_, hrow, E_, s);
            mv(head_, z_, lg_, 1);
            mtpk::softcap_k<<<(n_vocab_ + 255) / 256, 256, 0, s>>>(lg_, n_vocab_, m_.hp_.softcap);
        }
        const int nl = fold && nsub_ ? nsub_ : n_vocab_unpadded_;
        mtpk::argmax1_k<<<NB, 256, 0, s>>>(lg_, nl, amv_, ami_);
        mtpk::argmax2_k<<<1, NB, 0, s>>>(amv_, ami_, NB, tok_ + i + 1);
        if (fold) mtpk::ptop_k<<<1, 256, 0, s>>>(lg_, nl, tok_ + i + 1, m_.hp_.softcap, ptop_ + i);   // before the id map
        if (fold && nsub_) mtpk::map_id_k<<<1, 32, 0, s>>>(tok_ + i + 1, ids_);
        if (keep_logits) {
            lg.resize(n_vocab_unpadded_);
            MK(cudaMemcpyAsync(lg.data(), lg_, lg.size() * 4, cudaMemcpyDeviceToHost, s));
            MK(cudaStreamSynchronize(s));
            std::vector<int> idx(lg.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            const double mx = lg[idx[0]];
            double z = 0; for (float v : lg) z += exp((double) v - mx);
            const double lz = mx + log(z);
            std::vector<std::pair<int, float>> t5;
            for (int k = 0; k < 5; k++) t5.push_back({idx[k], (float) (lg[idx[k]] - lz)});
            d.top5.push_back(t5);
            d.logits.push_back(lg);
        }
    }
    std::vector<int32_t> tk(n + 1);
    MK(cudaMemcpyAsync(tk.data(), tok_, (n + 1) * 4, cudaMemcpyDeviceToHost, s));
    MK(cudaStreamSynchronize(s));
    MK(cudaGetLastError());
    d.tokens.assign(tk.begin() + 1, tk.end());
    if (fold) {
        d.ptop.resize(n);
        MK(cudaMemcpy(d.ptop.data(), ptop_, n * 4, cudaMemcpyDeviceToHost));
    }
    ms_draft += ms_since(t0); n_drafts++;
    return d;
}

int ink_mtp::run_cli(ink_model & m, const std::string & st, const std::vector<int32_t> & toks, int from,
                     const std::string & out_path, int out_max, int n_ctx) {
    ink_mtp mt(st, m, n_ctx);
    mt.keep_features = true;
    const int N = (int) toks.size();
    m.forward(toks, 0);
    mt.commit(0, N);
    FILE * fo = nullptr;
    if (!out_path.empty()) {
        fo = fopen(out_path.c_str(), "wb");
        if (!fo) throw std::runtime_error("ink_mtp: cannot write " + out_path);
        const int32_t hdr[3] = {N, mt.E_, mt.n_vocab_unpadded_};
        fwrite("IMTP", 1, 4, fo); fwrite(hdr, 4, 3, fo); fwrite(toks.data(), 4, N, fo);
        fwrite(mt.feat_h_.data(), 4, mt.feat_h_.size(), fo);
    }
    std::vector<std::pair<int, int>> anchors;   // (anchor token, position)
    if (from < 0) {
        const auto & lg = m.logits();
        anchors.push_back({(int) (std::max_element(lg.begin(), lg.end()) - lg.begin()), N});
    } else {
        for (int p = std::max(1, from); p < N; p++) anchors.push_back({toks[p], p});
    }
    long hit[8] = {}, tot[8] = {}, pre[8] = {};
    int nout = 0;
    for (auto [a, p] : anchors) {
        const bool keep = fo && nout < out_max;
        ink_mtp_draft d = mt.draft(a, p, 7, keep);
        printf("mtp pos %d anchor %d draft", p, a);
        for (size_t i = 0; i < d.tokens.size(); i++) printf("%s%d", i ? "," : " ", d.tokens[i]);
        if (p + 1 < N) { printf(" gold"); for (int i = 1; i <= 7 && p + i < N; i++) printf("%s%d", i > 1 ? "," : " ", toks[p + i]); }
        printf("\n");
        for (size_t i = 0; i < d.top5.size(); i++) {
            printf("  step %zu top5", i + 1);
            for (auto [id, lp] : d.top5[i]) printf(" %d:%.5f", id, lp);
            printf("\n");
        }
        bool run = true;
        for (int k = 1; k <= 7 && p + k < N; k++) {
            const bool ok = d.tokens[k - 1] == toks[p + k];
            tot[k]++; hit[k] += ok; run = run && ok; pre[k] += run;
        }
        if (keep) {
            const int32_t rh[3] = {p, a, (int32_t) d.tokens.size()};
            fwrite(rh, 4, 3, fo);
            for (int t : d.tokens) { int32_t v = t; fwrite(&v, 4, 1, fo); }
            for (auto & l : d.logits) fwrite(l.data(), 4, l.size(), fo);
            nout++;
        }
    }
    if (fo) fclose(fo);
    if (from >= 0)
        for (int k = 1; k <= 7; k++)
            if (tot[k]) printf("mtp_accept depth %d match %ld/%ld = %.3f prefix %ld/%ld = %.3f\n", k, hit[k], tot[k],
                               (double) hit[k] / tot[k], pre[k], tot[k], (double) pre[k] / tot[k]);
    fflush(stdout);
    return 0;
}

} // namespace p100e
