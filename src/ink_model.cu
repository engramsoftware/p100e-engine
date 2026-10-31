// Inkling 2 Mini (see ink_model.h). Op-for-op port of llama.cpp b12600 src/models/inkling2.cpp build_layer,
// f32 activations, the p100e fast::matvec kernels for every weight (Q8_0 q8r, Q5_K q5kr, Q5_1 generic, F32 float GEMV).
#include "ink_model.h"
#include "kernels.cuh"
#include "ink_attn.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace p100e {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

static std::string bn(int il, const char * s) { return "blk." + std::to_string(il) + "." + s; }

namespace inkk {

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// block of nw warps; red = shared [32]
static __device__ float block_sum(float v, float * red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; i++) r += red[i];
    return r;
}

static __device__ __forceinline__ float log_tau(int pos, float floor_, float alpha) {
    // 1 + alpha*log(max(1, (pos + 1)/floor))   (b12600 inkling2.cpp build_inputs)
    return 1.0f + alpha * logf(fmaxf((float) (pos + 1) * (1.0f / floor_), 1.0f));
}

// clip(): rows of W values (W <= 128, one warp per row); x *= scale[h][:], then *= clamp(c/(||x||+1e-6), 0, 1); then
// optionally *= tau(pos[token]). Row r = token r / H, head r % H.
__global__ void clip_k(float * x, int nrows, int W, int H, const float * scale, float c, const int32_t * pos,
                       float floor_, float alpha) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= nrows) return;
    float * xr = x + (int64_t) r * W;
    const float * sc = scale ? scale + (int64_t) (r % H) * W : nullptr;
    float v[4]; float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int i = lane + 32 * k;
        v[k] = 0.0f;
        if (i < W) { v[k] = sc ? xr[i] * sc[i] : xr[i]; ss += v[k] * v[k]; }
    }
    ss = warp_sum(ss);
    const float n = sqrtf(ss) + 1e-6f;
    float f = fminf(fmaxf(c / n, 0.0f), 1.0f);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int i = lane + 32 * k;
        if (i < W) {
            float y = v[k] * f;
            if (pos) y *= log_tau(pos[r / H], floor_, alpha);
            xr[i] = y;
        }
    }
}

// mix(): per token t (one block), states s = blocks[0..nb) then cur; rms-normed (eps 1e-6, no gamma); for each query q:
// w = softmax_s(norm_s . query_q / sqrt(n)); out[q][t] = sum_s w[q][s] norm_s.  out [nq][T][n].
struct mix_args { const float * st[24]; int ns; };
__global__ void mix_k(mix_args a, const float * query, int nq, float * out, int T, int n) {
    __shared__ float red[32];
    __shared__ float rinv[24];
    __shared__ float sc[4][24];
    const int t = blockIdx.x;
    for (int s = 0; s < a.ns; s++) {
        const float * x = a.st[s] + (int64_t) t * n;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss, red);
        const float ri = rsqrtf(ss / n + 1e-6f);
        for (int q = 0; q < nq; q++) {
            const float * qv = query + (int64_t) q * n;
            float d = 0.0f;
            for (int i = threadIdx.x; i < n; i += blockDim.x) d += x[i] * ri * qv[i];
            d = block_sum(d, red);
            if (threadIdx.x == 0) sc[q][s] = d;
        }
        if (threadIdx.x == 0) rinv[s] = ri;
    }
    __syncthreads();
    if (threadIdx.x < nq) {
        const int q = threadIdx.x;
        const float scale = rsqrtf((float) n);
        float m = -INFINITY;
        for (int s = 0; s < a.ns; s++) m = fmaxf(m, sc[q][s] * scale);
        float sum = 0.0f;
        for (int s = 0; s < a.ns; s++) { const float e = expf(sc[q][s] * scale - m); sc[q][s] = e; sum += e; }
        for (int s = 0; s < a.ns; s++) sc[q][s] /= sum;
    }
    __syncthreads();
    for (int q = 0; q < nq; q++)
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < a.ns; s++) acc += sc[q][s] * (a.st[s][(int64_t) t * n + i] * rinv[s]);
            out[((int64_t) q * T + t) * n + i] = acc;
        }
}

// mix_k split over the GPU (one 256-thread block per token would run 24 x (1 + nq) serial block
// reductions: latency-bound, ~40 us). mixa_k: block (s, t) does state s's rms and the nq dots with mix_k's exact
// per-thread partials and block_sum, into sc [T][4][24] / ri [T][24]; mixb_k: block (i-tile, t) redoes the softmax
// (thread q, mix_k's code) and writes its 256 outputs with mix_k's per-element sum. Same bits as mix_k.
// block (s, q, t), 256 threads, n = 256 * NPT: thread i's NPT values loaded up front, then mix_k's sequential chains;
// every q block recomputes state s's ri (same bits), the q = 0 block stores it
template <int NPT>
__global__ void __launch_bounds__(256) mixa_k(mix_args a, const float * query, float * scg, float * rig, int n) {
    __shared__ float red[32];
    const int s = blockIdx.x, q = blockIdx.y, t = blockIdx.z;
    const float * x = a.st[s] + (int64_t) t * n + threadIdx.x;
    const float * qv = query + (int64_t) q * n + threadIdx.x;
    float xv[NPT], qq[NPT];
#pragma unroll
    for (int k = 0; k < NPT; k++) { xv[k] = x[256 * k]; qq[k] = __ldg(qv + 256 * k); }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; k++) ss += xv[k] * xv[k];
    ss = block_sum(ss, red);
    const float ri = rsqrtf(ss / n + 1e-6f);
    float d = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; k++) d += xv[k] * ri * qq[k];
    d = block_sum(d, red);
    if (threadIdx.x == 0) {
        scg[((int64_t) t * 4 + q) * 24 + s] = d;
        if (q == 0) rig[(int64_t) t * 24 + s] = ri;
    }
}
__global__ void mixb_k(mix_args a, const float * scg, const float * rig, int nq, float * out, int T, int n) {
    __shared__ float rinv[24];
    __shared__ float sc[4][24];
    const int t = blockIdx.y;
    if (threadIdx.x < a.ns) rinv[threadIdx.x] = rig[(int64_t) t * 24 + threadIdx.x];
    if (threadIdx.x < 4 * 24) { const int q = threadIdx.x / 24, s = threadIdx.x % 24; if (q < nq && s < a.ns) sc[q][s] = scg[((int64_t) t * 4 + q) * 24 + s]; }
    __syncthreads();
    if (threadIdx.x < nq) {
        const int q = threadIdx.x;
        const float scale = rsqrtf((float) n);
        float m = -INFINITY;
        for (int s = 0; s < a.ns; s++) m = fmaxf(m, sc[q][s] * scale);
        float sum = 0.0f;
        for (int s = 0; s < a.ns; s++) { const float e = expf(sc[q][s] * scale - m); sc[q][s] = e; sum += e; }
        for (int s = 0; s < a.ns; s++) sc[q][s] /= sum;
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int q = 0; q < nq; q++) {
        float acc = 0.0f;
        for (int s = 0; s < a.ns; s++) acc += sc[q][s] * (a.st[s][(int64_t) t * n + i] * rinv[s]);
        out[((int64_t) q * T + t) * n + i] = acc;
    }
}

// convolve(): causal depthwise conv, kernel 4, with residual. x [T][C]; st [C][3] (oldest first, updated); w [C][4]
// (w[c][3] multiplies the current token); dyn [T][H*4] or null: + sum_lag dyn[t][h*4+lag]*x[t-lag], lag 0 = current.
// y[t][c] = (x + conv + dyn) * scale.
__global__ void conv_k(const float * x, float * st, const float * w, const float * dyn, int H, float * y, int T, int C,
                       float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float p0 = st[c * 3 + 0], p1 = st[c * 3 + 1], p2 = st[c * 3 + 2];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const int h = dyn ? c / (C / H) : 0;
    for (int t = 0; t < T; t++) {
        const float xt = x[(int64_t) t * C + c];
        float o = p0 * w0 + p1 * w1 + p2 * w2 + xt * w3;
        if (dyn) {
            const float * d = dyn + (int64_t) t * H * 4 + h * 4;
            o += d[0] * xt + d[1] * p2 + d[2] * p1 + d[3] * p0;
        }
        y[(int64_t) t * C + c] = (xt + o) * scale;
        p0 = p1; p1 = p2; p2 = xt;
    }
    st[c * 3 + 0] = p0; st[c * 3 + 1] = p1; st[c * 3 + 2] = p2;
}

// attention with the relative bias and sink (b12600: kq_b = R.rel_bias[:, min(d, extent)] - sink is added to the KQ mask,
// so logit = q.k/sqrt(D) + kq_b, unscaled; soft_max_ext then adds one zero sink logit). Grid (H, T), 128 threads, D = 128, R width 16.
// q [T][H][128]; R [T][H][16]; sink [T][H]; caches [n_ctx][Hkv][128]; query t at position p0 + t, keys 0..p0+t
// (window: p - j < swa when swa > 0). scores in dynamic smem [p0 + T]. probs (optional) [H][T][npad] for the dump.
__global__ void attn_k(const float * q, const float * R, const float * sink, const float * kc, const float * vc,
                       const float * rel_bias, int extent, int swa, float * out, int T, int p0, int H, int Hkv,
                       float scale, float * probs, int npad, const int32_t * pos) {
    extern __shared__ float s[];
    __shared__ float qs[128], rs[16], red[32];
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / Hkv), p = pos[t];   // device positions (graph-safe)
    (void) p0;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    qs[threadIdx.x] = q[((int64_t) t * H + h) * 128 + threadIdx.x];
    if (threadIdx.x < 16) rs[threadIdx.x] = R[((int64_t) t * H + h) * 16 + threadIdx.x];
    const float sk = sink[t * H + h];
    __syncthreads();
    const int j0 = swa > 0 ? max(0, p - swa + 1) : 0;
    for (int j = j0 + wid; j <= p; j += 4) {
        const float * kr = kc + ((int64_t) j * Hkv + kvh) * 128;
        float d = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) d += qs[lane + 32 * k] * kr[lane + 32 * k];
        float b = 0.0f;
        const int dist = p - j;
        if (dist < extent && lane < 16) b = rs[lane] * rel_bias[(int64_t) dist * 16 + lane];
        d = warp_sum(d);
        b = warp_sum(b);
        if (lane == 0) s[j] = scale * d + (b - sk);   // kq_b joins the mask: not scaled (llama-graph.cpp:4508)
    }
    __syncthreads();
    float m = 0.0f;   // the zero sink logit
    for (int j = j0 + threadIdx.x; j <= p; j += blockDim.x) m = fmaxf(m, s[j]);
    m = warp_max(m);
    __syncthreads();
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sum = 0.0f;
    __syncthreads();
    for (int j = j0 + threadIdx.x; j <= p; j += blockDim.x) { const float e = expf(s[j] - m); s[j] = e; sum += e; }
    sum = block_sum(sum, red) + expf(-m);
    __syncthreads();
    const float inv = 1.0f / sum;
    float acc = 0.0f;
    for (int j = j0; j <= p; j++) acc += s[j] * vc[((int64_t) j * Hkv + kvh) * 128 + threadIdx.x];
    out[((int64_t) t * H + h) * 128 + threadIdx.x] = acc * inv;
    if (probs)
        for (int j = threadIdx.x; j < npad; j += blockDim.x)
            probs[((int64_t) h * T + t) * npad + j] = (j >= j0 && j <= p) ? s[j] * inv : 0.0f;
}

// attn_k with its two key loops batched (latency-bound: one dependent global load per key). QK: each warp
// loads the K rows (and rel_bias words) of 4 of its keys before the dot products and shuffles; PV: 8 V values in
// flight per thread before the sequential acc chain. Per key and per output the same arithmetic in the same order.
__global__ void attn2_k(const float * q, const float * R, const float * sink, const float * kc, const float * vc,
                        const float * rel_bias, int extent, int swa, float * out, int T, int H, int Hkv,
                        float scale, const int32_t * pos) {
    extern __shared__ float s[];
    __shared__ float qs[128], rs[16], red[32];
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / Hkv), p = pos[t];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    qs[threadIdx.x] = q[((int64_t) t * H + h) * 128 + threadIdx.x];
    if (threadIdx.x < 16) rs[threadIdx.x] = R[((int64_t) t * H + h) * 16 + threadIdx.x];
    const float sk = sink[t * H + h];
    __syncthreads();
    const int j0 = swa > 0 ? max(0, p - swa + 1) : 0;
    constexpr int U = 8;   // keys per warp step: loads first, then the 2U xor trees interleaved (no control flow between)
    float qv[4];
#pragma unroll
    for (int k = 0; k < 4; k++) qv[k] = qs[lane + 32 * k];
    for (int j = j0 + wid; j <= p; j += 4 * U) {
        float kv[U][4], rb[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int jj = min(j + 4 * u, p);   // past p: a valid row, result discarded
            const float * kr = kc + ((int64_t) jj * Hkv + kvh) * 128;
#pragma unroll
            for (int k = 0; k < 4; k++) kv[u][k] = kr[lane + 32 * k];
            rb[u] = (p - jj < extent && lane < 16) ? rel_bias[(int64_t) (p - jj) * 16 + lane] : 0.0f;
        }
        float d[U], b[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int jj = min(j + 4 * u, p);
            d[u] = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; k++) d[u] += qv[k] * kv[u][k];
            b[u] = 0.0f;
            if (p - jj < extent && lane < 16) b[u] = rs[lane] * rb[u];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int u = 0; u < U; u++) { d[u] += __shfl_xor_sync(0xffffffff, d[u], o); b[u] += __shfl_xor_sync(0xffffffff, b[u], o); }
        if (lane == 0)
#pragma unroll
            for (int u = 0; u < U; u++) if (j + 4 * u <= p) s[j + 4 * u] = scale * d[u] + (b[u] - sk);
    }
    __syncthreads();
    float m = 0.0f;
    for (int j = j0 + threadIdx.x; j <= p; j += blockDim.x) m = fmaxf(m, s[j]);
    m = warp_max(m);
    __syncthreads();
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float sum = 0.0f;
    __syncthreads();
    for (int j = j0 + threadIdx.x; j <= p; j += blockDim.x) { const float e = expf(s[j] - m); s[j] = e; sum += e; }
    sum = block_sum(sum, red) + expf(-m);
    __syncthreads();
    const float inv = 1.0f / sum;
    float acc = 0.0f;
    const int vs = Hkv * 128;
    const float * vb = vc + ((int64_t) j0 * Hkv + kvh) * 128 + threadIdx.x;
    int j = j0;
    for (; j + 8 <= p + 1; j += 8, vb += 8 * vs) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = vb[u * vs];
#pragma unroll
        for (int u = 0; u < 8; u++) acc += s[j + u] * v[u];
    }
    for (; j <= p; j++, vb += vs) acc += s[j] * *vb;
    out[((int64_t) t * H + h) * 128 + threadIdx.x] = acc * inv;
}

// sigmoid router (b12600 build_moe_ffn, SIGMOID gating, exp_probs_b for selection only, norm eps 1e-20, scale w):
// one thread per token (NE <= 128). probs [T][NE] written; sel [T][K]; wsel [T][K].
__global__ void router_k(const float * logits, const float * bias, float * probs, int32_t * sel, float * wsel, int T,
                         int NE, int K, float wscale) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    float b[128]; float pr[128];
    for (int e = 0; e < NE; e++) {
        pr[e] = 1.0f / (1.0f + expf(-logits[t * NE + e]));
        probs[t * NE + e] = pr[e];
        b[e] = pr[e] + (bias ? bias[e] : 0.0f);
    }
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        int best = -1; float bv = -INFINITY;
        for (int e = 0; e < NE; e++) if (b[e] > bv) { bv = b[e]; best = e; }
        b[best] = -INFINITY;
        sel[t * K + k] = best; wsel[t * K + k] = pr[best]; sum += pr[best];
    }
    for (int k = 0; k < K; k++) wsel[t * K + k] = wsel[t * K + k] / (sum + 1e-20f) * wscale;
}

// router_k with one warp per token: lane owns experts lane + 32i. Same results bit for bit: the argmax picks
// the largest biased score, ties to the lowest index (what router_k's strict > scan does), and lane 0 sums the K picked
// probabilities in pick order.
__global__ void router_w_k(const float * logits, const float * bias, float * probs, int32_t * sel, float * wsel, int T,
                           int NE, int K, float wscale) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    float pr[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int e = lane + 32 * i;
        pr[i] = 0.0f; b[i] = -INFINITY;
        if (e < NE) {
            pr[i] = 1.0f / (1.0f + expf(-logits[t * NE + e]));
            probs[t * NE + e] = pr[i];
            b[i] = pr[i] + (bias ? bias[e] : 0.0f);
        }
    }
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        float bv = b[0]; int be = lane; float bp = pr[0];
#pragma unroll
        for (int i = 1; i < 4; i++) if (b[i] > bv) { bv = b[i]; be = lane + 32 * i; bp = pr[i]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int oe = __shfl_xor_sync(0xffffffff, be, o);
            const float op = __shfl_xor_sync(0xffffffff, bp, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bp = op; }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) if (be == lane + 32 * i) b[i] = -INFINITY;
        if (lane == 0) { sel[t * K + k] = be; wsel[t * K + k] = bp; }
        sum += bp;
    }
    if (lane == 0)
        for (int k = 0; k < K; k++) wsel[t * K + k] = wsel[t * K + k] / (sum + 1e-20f) * wscale;
}

// SITU: gu [R][2F] (gate then up) -> a [R][F] = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)
__global__ void situ_k(const float * gu, float * a, int64_t R, int F, float beta, float lb) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * F) return;
    const int64_t r = i / F; const int f = (int) (i % F);
    const float g = gu[r * 2 * F + f], u = gu[r * 2 * F + F + f];
    a[i] = beta * tanhf(g / beta) / (1.0f + expf(-g)) * (lb * tanhf(u / lb));
}

// out[t][:] = sum_k w[t][k] * dn[t][k][:]
__global__ void combine_k(const float * dn, const float * w, float * out, int T, int K, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * n) return;
    const int t = (int) (i / n), c = (int) (i % n);
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += w[t * K + k] * dn[((int64_t) t * K + k) * n + c];
    out[i] = acc;
}

// 2-GPU combine: as combine_k (same summation order, so bit-identical), pair rows of experts >= split come from dr
__global__ void combine2_k(const float * dn, const float * dr, const int32_t * sel, int split, const float * w, float * out,
                           int T, int K, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * n) return;
    const int t = (int) (i / n), c = (int) (i % n);
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        const int64_t o = ((int64_t) t * K + k) * n + c;
        acc += w[t * K + k] * (sel[t * K + k] >= split ? dr[o] : dn[o]);
    }
    out[i] = acc;
}

// control() input: cat[t] = [rms(x[t]); rms(m[t])] (eps 1e-6, no gamma), one block per token
__global__ void ctl_cat_k(const float * x, const float * m, float * cat, int n) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    for (int j = 0; j < 2; j++) {
        const float * a = (j ? m : x) + (int64_t) t * n;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += a[i] * a[i];
        ss = block_sum(ss, red);
        const float ri = rsqrtf(ss / n + 1e-6f);
        for (int i = threadIdx.x; i < n; i += blockDim.x) cat[((int64_t) t * 2 + j) * n + i] = a[i] * ri;
        __syncthreads();
    }
}

// ctl_cat_k with the two halves on two blocks (grid (T, 2)); each block is ctl_cat_k's code for its j
// (256 threads, n = 256 * NPT, values loaded up front)
template <int NPT>
__global__ void __launch_bounds__(256) ctl_cat2_k(const float * x, const float * m, float * cat, int n) {
    __shared__ float red[32];
    const int t = blockIdx.x, j = blockIdx.y;
    const float * a = (j ? m : x) + (int64_t) t * n + threadIdx.x;
    float v[NPT];
#pragma unroll
    for (int k = 0; k < NPT; k++) v[k] = a[256 * k];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; k++) ss += v[k] * v[k];
    ss = block_sum(ss, red);
    const float ri = rsqrtf(ss / n + 1e-6f);
    float * o = cat + ((int64_t) t * 2 + j) * n + threadIdx.x;
#pragma unroll
    for (int k = 0; k < NPT; k++) o[256 * k] = v[k] * ri;
}

// control() output: y = x - tanh(f)*x + tanh(g)*m
__global__ void ctl_out_k(const float * x, const float * m, const float * g, const float * f, float * y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = x[i];
    y[i] = (xv - tanhf(f[i]) * xv) + tanhf(g[i]) * m[i];
}

__global__ void softcap_k(float * x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// prefill 2-GPU combine (T > GMAX): out[t][c] = sum over k with lo <= sel < hi of w * dn (+ add[t][c]). GPU 1 sums its
// pairs into one [T][n] partial (instead of sending back all T*K pair rows), GPU 0 adds its own pairs' sum to it.
__global__ void pcomb_k(const float * dn, const int32_t * sel, const float * w, int lo, int hi, const float * add, float * out,
                        int T, int K, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * n) return;
    const int t = (int) (i / n), c = (int) (i % n);
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        const int e = sel[t * K + k];
        if (e >= lo && e < hi) acc += w[t * K + k] * dn[((int64_t) t * K + k) * n + c];
    }
    out[i] = add ? acc + add[i] : acc;
}

__global__ void i2f_k(const int32_t * a, float * b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = (float) a[i];
}

// ---- device-side expert dispatch (no host sync per visit) ----
// group_k: one warp. sel [T][K] -> unique experts in first-seen order: grp[0] = n_u, then for u < n_u:
// grp[1 + u*(1+GMAX)] = expert, grp[2 + u*(1+GMAX) + i] = pair index t*K+k (i < count), -1 terminated. A token picks
// K distinct experts, so an expert has at most T pairs (GMAX = 8 = max decode batch here).
constexpr int GMAX = 8;
// 2-GPU split: only experts in [lo, hi) are grouped (the rest belong to the other device).
__global__ void group_k(const int32_t * sel, int npair, int32_t * grp, int lo, int hi) {
    if (threadIdx.x != 0) return;
    int nu = 0;
    for (int p = 0; p < npair; p++) {
        const int e = sel[p];
        if (e < lo || e >= hi) continue;
        int u = 0;
        while (u < nu && grp[1 + u * (1 + GMAX)] != e) u++;
        int32_t * g = grp + 1 + u * (1 + GMAX);
        if (u == nu) { g[0] = e; for (int i = 1; i <= GMAX; i++) g[i] = -1; nu++; }
        int i = 1; while (g[i] >= 0) i++;
        g[i] = p;
    }
    grp[0] = nu;
}

// group_k's exact output (same groups, same order, same -1 fill, nothing past group nu written) built in
// shared memory by thread 0 (group_k chased dependent global loads: ~6.3 us), then copied out by the warp.
// npair <= 64 (T <= GMAX tokens x K <= 8).
__global__ void group2_k(const int32_t * sel, int npair, int32_t * grp, int lo, int hi) {
    __shared__ int32_t ss[64], gs[1 + 64 * (1 + GMAX)];
    __shared__ int nus;
    for (int p = threadIdx.x; p < npair; p += 32) ss[p] = sel[p];
    __syncwarp();
    if (threadIdx.x == 0) {
        int nu = 0;
        for (int p = 0; p < npair; p++) {
            const int e = ss[p];
            if (e < lo || e >= hi) continue;
            int u = 0;
            while (u < nu && gs[1 + u * (1 + GMAX)] != e) u++;
            int32_t * g = gs + 1 + u * (1 + GMAX);
            if (u == nu) { g[0] = e; for (int i = 1; i <= GMAX; i++) g[i] = -1; nu++; }
            int i = 1; while (g[i] >= 0) i++;
            g[i] = p;
        }
        gs[0] = nu; nus = nu;
    }
    __syncwarp();
    const int n = 1 + nus * (1 + GMAX);
    for (int i = threadIdx.x; i < n; i += 32) grp[i] = gs[i];
}

static __device__ __forceinline__ float2 h2f2(uint32_t v) {
    const __half2 h = *reinterpret_cast<const __half2 *>(&v);
    return __half22float2(h);
}

// Grouped Q5_K matvec over raw GGUF blocks (176 B per 256 values). Grid (n_out/8, npair_max), 256 threads, warp = one
// output row of the expert grp[blockIdx.y]; lane = (j = lane>>3 64-value chunk, q = lane&7 4-byte column): 1 LDG.32 of
// qs, 1 of qh, 3 of scales, 1 of d|dmin per super-block, 8 weights dequantized once into registers and reused for every
// token routed to this expert (<= GMAX). x [T][n_in] f32 (read through L1/L2), y [pair][n_out].
__global__ void __launch_bounds__(256) gmv_q5k_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                   const float * x, float * y, int K) {
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const int nb = n_in / 256;
    const char * wr = W + ebytes * g[0] + (size_t) row * nb * 176;
    int pr[GMAX]; int np = 0;
#pragma unroll
    for (int i = 0; i < GMAX; i++) { pr[i] = g[1 + i]; if (pr[i] >= 0) np = i + 1; }
    float acc[GMAX];
#pragma unroll
    for (int i = 0; i < GMAX; i++) acc[i] = 0.0f;
    const int j = lane >> 3, q = lane & 7;
    // get_scale_min_k4 for is = 2j, 2j+1 from the 12 scale bytes (3 words), shifts only (no local array)
    const int sh = 16 * (j & 1);   // byte (2j)&3 = 0 or 2 within its word
    // software pipeline: the 6 words of super-block b+1 are in flight while b is decoded
    const char * bl = wr;
    uint32_t w0 = __ldg((const uint32_t *) bl), s0 = __ldg((const uint32_t *) (bl + 4)), s1 = __ldg((const uint32_t *) (bl + 8)),
             s2 = __ldg((const uint32_t *) (bl + 12)), qh = __ldg((const uint32_t *) (bl + 16 + 4 * q)),
             qs = __ldg((const uint32_t *) (bl + 48 + 32 * j + 4 * q));
    for (int b = 0; b < nb; b++) {
        const float2 dm = h2f2(w0);
        const uint32_t S0 = s0, S1 = s1, S2 = s2, QH = qh, QS = qs;
        if (b + 1 < nb) {
            bl += 176;
            w0 = __ldg((const uint32_t *) bl); s0 = __ldg((const uint32_t *) (bl + 4)); s1 = __ldg((const uint32_t *) (bl + 8));
            s2 = __ldg((const uint32_t *) (bl + 12)); qh = __ldg((const uint32_t *) (bl + 16 + 4 * q));
            qs = __ldg((const uint32_t *) (bl + 48 + 32 * j + 4 * q));
        }
        int sc1, m1, sc2, m2;
        if (j < 2) {   // is < 4: scales[is] & 63, mins scales[is+4] & 63
            sc1 = (S0 >> sh) & 63; sc2 = (S0 >> (sh + 8)) & 63;
            m1 = (S1 >> sh) & 63;  m2 = (S1 >> (sh + 8)) & 63;
        } else {       // is = 4, 6: (scales[is+4] & 15) | (scales[is-4] >> 6) << 4, (scales[is+4] >> 4) | (scales[is] >> 6) << 4
            const uint32_t a1 = (S2 >> sh) & 0xFF, a2 = (S2 >> (sh + 8)) & 0xFF;
            sc1 = (a1 & 0xF) | (((S0 >> (sh + 6)) & 3) << 4); sc2 = (a2 & 0xF) | (((S0 >> (sh + 14)) & 3) << 4);
            m1 = (a1 >> 4) | (((S1 >> (sh + 6)) & 3) << 4);  m2 = (a2 >> 4) | (((S1 >> (sh + 14)) & 3) << 4);
        }
        const uint32_t qh = QH, qs = QS;
        const float d1 = dm.x * sc1, mm1 = dm.y * m1, d2 = dm.x * sc2, mm2 = dm.y * m2;
        float wl[4], wh[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint32_t qb = (qs >> (8 * c)) & 0xFF, hb = (qh >> (8 * c)) & 0xFF;
            wl[c] = d1 * (float) ((qb & 0xF) | (((hb >> (2 * j)) & 1) << 4)) - mm1;
            wh[c] = d2 * (float) ((qb >> 4) | (((hb >> (2 * j + 1)) & 1) << 4)) - mm2;
        }
        const int xo = b * 256 + 64 * j + 4 * q;
#pragma unroll
        for (int i = 0; i < GMAX; i++) {
            if (i >= np) break;
            const float * xr = x + (int64_t) (pr[i] / K) * n_in + xo;
            const float4 a = __ldg((const float4 *) xr), c = __ldg((const float4 *) (xr + 32));
            acc[i] += wl[0] * a.x + wl[1] * a.y + wl[2] * a.z + wl[3] * a.w + wh[0] * c.x + wh[1] * c.y + wh[2] * c.z + wh[3] * c.w;
        }
    }
#pragma unroll
    for (int i = 0; i < GMAX; i++) {
        if (i >= np) break;
        const float v = warp_sum(acc[i]);
        if (lane == 0) y[(int64_t) pr[i] * n_out + row] = v;
    }
}

// the same Q5_K grouped matvec on a row-repacked layout ("q5kp"). Per row of NB super-blocks the bytes
// are regrouped as [NB x 16 B header (d|dmin, 12 scale bytes)] [NB x 32 B qh] [NB x 128 B qs] (same 176 B per block, same
// row size, so the expert slices keep their offsets). The warp loads the whole row with NB + 2 + 3 coalesced LDG.32 per
// lane up front (no 176 B stride, no broadcast loads) and hands the header / qh words around with shuffles. Lane mapping,
// dequantization and accumulation order are exactly gmv_q5k_k's, so the output is bit-identical (INK_GU_CHECK=1).
template <int NB>
__global__ void __launch_bounds__(256) gmv_q5kp_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                    const float * x, float * y, int K) {
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    // the first pair's x row (the only one at T = 1) is staged in shared memory once per block
    __shared__ __align__(16) float xs[NB * 256];
    {
        const float * x0 = x + (int64_t) (g[1] / K) * n_in;
        for (int i = threadIdx.x; i < NB * 256; i += blockDim.x) xs[i] = x0[i];
        __syncthreads();
    }
    if (row >= n_out) return;
    const uint32_t * wr = (const uint32_t *) (W + ebytes * g[0] + (size_t) row * NB * 176);
    constexpr int NH = (NB * 4 + 31) / 32, NQ = (NB * 8 + 31) / 32;
    uint32_t hw[NH], hq[NQ], qsr[NB];
#pragma unroll
    for (int i = 0; i < NH; i++) { const int o = i * 32 + lane; hw[i] = o < NB * 4 ? __ldg(wr + o) : 0u; }
#pragma unroll
    for (int i = 0; i < NQ; i++) { const int o = i * 32 + lane; hq[i] = o < NB * 8 ? __ldg(wr + NB * 4 + o) : 0u; }
#pragma unroll
    for (int b = 0; b < NB; b++) qsr[b] = __ldg(wr + NB * 12 + b * 32 + lane);
    int pr[GMAX]; int np = 0;
#pragma unroll
    for (int i = 0; i < GMAX; i++) { pr[i] = g[1 + i]; if (pr[i] >= 0) np = i + 1; }
    float acc[GMAX];
#pragma unroll
    for (int i = 0; i < GMAX; i++) acc[i] = 0.0f;
    const int j = lane >> 3, q = lane & 7;
    const int sh = 16 * (j & 1);
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const uint32_t w0 = __shfl_sync(0xffffffff, hw[(4 * b) / 32], (4 * b) % 32);
        const uint32_t S0 = __shfl_sync(0xffffffff, hw[(4 * b + 1) / 32], (4 * b + 1) % 32);
        const uint32_t S1 = __shfl_sync(0xffffffff, hw[(4 * b + 2) / 32], (4 * b + 2) % 32);
        const uint32_t S2 = __shfl_sync(0xffffffff, hw[(4 * b + 3) / 32], (4 * b + 3) % 32);
        const uint32_t QH = __shfl_sync(0xffffffff, hq[(8 * b) / 32], (8 * b) % 32 + q);   // 8b..8b+7 never cross a word of 32
        const uint32_t QS = qsr[b];
        const float2 dm = h2f2(w0);
        int sc1, m1, sc2, m2;
        if (j < 2) {
            sc1 = (S0 >> sh) & 63; sc2 = (S0 >> (sh + 8)) & 63;
            m1 = (S1 >> sh) & 63;  m2 = (S1 >> (sh + 8)) & 63;
        } else {
            const uint32_t a1 = (S2 >> sh) & 0xFF, a2 = (S2 >> (sh + 8)) & 0xFF;
            sc1 = (a1 & 0xF) | (((S0 >> (sh + 6)) & 3) << 4); sc2 = (a2 & 0xF) | (((S0 >> (sh + 14)) & 3) << 4);
            m1 = (a1 >> 4) | (((S1 >> (sh + 6)) & 3) << 4);  m2 = (a2 >> 4) | (((S1 >> (sh + 14)) & 3) << 4);
        }
        const uint32_t qh = QH, qs = QS;
        const float d1 = dm.x * sc1, mm1 = dm.y * m1, d2 = dm.x * sc2, mm2 = dm.y * m2;
        float wl[4], wh[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const uint32_t qb = (qs >> (8 * c)) & 0xFF, hb = (qh >> (8 * c)) & 0xFF;
            wl[c] = d1 * (float) ((qb & 0xF) | (((hb >> (2 * j)) & 1) << 4)) - mm1;
            wh[c] = d2 * (float) ((qb >> 4) | (((hb >> (2 * j + 1)) & 1) << 4)) - mm2;
        }
        const int xo = b * 256 + 64 * j + 4 * q;
#pragma unroll
        for (int i = 0; i < GMAX; i++) {
            if (i >= np) break;
            const float * xr = i == 0 ? xs + xo : x + (int64_t) (pr[i] / K) * n_in + xo;   // pair 0 from smem
            const float4 a = i == 0 ? *(const float4 *) xr : __ldg((const float4 *) xr), c = i == 0 ? *(const float4 *) (xr + 32) : __ldg((const float4 *) (xr + 32));
            acc[i] += wl[0] * a.x + wl[1] * a.y + wl[2] * a.z + wl[3] * a.w + wh[0] * c.x + wh[1] * c.y + wh[2] * c.z + wh[3] * c.w;
        }
    }
#pragma unroll
    for (int i = 0; i < GMAX; i++) {
        if (i >= np) break;
        const float v = warp_sum(acc[i]);
        if (lane == 0) y[(int64_t) pr[i] * n_out + row] = v;
    }
}

// ---- T = 1 expert matvecs (each expert group has exactly one pair) ----
// Issue-bound before (gmv_q5kp_k: ~5100 SASS ops with 8-pair unrolled addressing, divergent per-block scale decode,
// I2F per weight; gmv_q51_k: a dependent load per block in a rolled loop). Same lane mapping and the same f32 op
// sequence per weight and per lane (wl = fma(d, v, -m) / fma(d, v, m); E = w0*x0, fma(w_k, x_k, E) ..., acc + E), so
// the same bits.
// byte c of v (0..255) as an exact float: cvt.rn.f32.u8 of v >> 8c, which ptxas folds into one I2F.F32.U8 with a byte
// select. (P100 issue slots are the limit here: prmt into 0x4B0000vv + one subtraction is two slots, slower.)
static __device__ __forceinline__ float cvb(uint32_t v, int c) {
    float f;
    switch (c) {
        case 0: asm("cvt.rn.f32.u8 %0, %1;" : "=f"(f) : "r"(v)); break;
        case 1: asm("{\n\t.reg .b32 t;\n\tshr.b32 t, %1, 8;\n\tcvt.rn.f32.u8 %0, t;\n\t}" : "=f"(f) : "r"(v)); break;
        case 2: asm("{\n\t.reg .b32 t;\n\tshr.b32 t, %1, 16;\n\tcvt.rn.f32.u8 %0, t;\n\t}" : "=f"(f) : "r"(v)); break;
        default: asm("{\n\t.reg .b32 t;\n\tshr.b32 t, %1, 24;\n\tcvt.rn.f32.u8 %0, t;\n\t}" : "=f"(f) : "r"(v)); break;
    }
    return f;
}
static __device__ __forceinline__ uint32_t ldnc32(const void * p) {
    uint32_t v; asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
static __device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t m, uint32_t b) {   // (a & m) | b
    uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "r"(m), "r"(b)); return r;
}
// one 8-weight dot in the unfused kernels' contracted order (their SASS): E = w[1]*x[1]; E = fma(w[0], x[0], E);
// E = fma(w[k], x[k], E) for k = 2..7; return acc + E
static __device__ __forceinline__ float dot8(const float (&w)[8], const float4 a, const float4 c, float acc) {
    float e = __fmul_rn(w[1], a.y);
    e = __fmaf_rn(w[0], a.x, e); e = __fmaf_rn(w[2], a.z, e); e = __fmaf_rn(w[3], a.w, e);
    e = __fmaf_rn(w[4], c.x, e); e = __fmaf_rn(w[5], c.y, e); e = __fmaf_rn(w[6], c.z, e); e = __fmaf_rn(w[7], c.w, e);
    return __fadd_rn(acc, e);
}

// gate_up, q5kp layout, NB super-blocks per row. Lane (j = lane >> 3, q = lane & 7) as gmv_q5kp_k. Lane l owns the
// scale combos l and l + 32 (combo = 4b + j): it decodes d*sc1, dmin*m1, d*sc2, dmin*m2 of super-block b for sub-pair j
// once per row (gmv_q5kp_k's code, header words loaded directly); the main loop takes them with 4 shuffles.
template <int NB>
__global__ void __launch_bounds__(256) gmv_q5k1_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                    const float * x, float * y, int K) {
    static_assert(4 * NB <= 64, "two scale combos per lane");
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int e = g[0], p0 = g[1];
    const int lane = threadIdx.x & 31, row = min((int) (blockIdx.x * 8 + (threadIdx.x >> 5)), n_out - 1);
    const uint32_t * wr = (const uint32_t *) (W + ebytes * e + (size_t) row * NB * 176);
    constexpr int NQ = (NB * 8 + 31) / 32;
    uint32_t qsr[NB], hq[NQ], hd[2][4];
#pragma unroll
    for (int b = 0; b < NB; b++) qsr[b] = ldnc32(wr + NB * 12 + b * 32 + lane);
#pragma unroll
    for (int i = 0; i < NQ; i++) { const int o = i * 32 + lane; hq[i] = o < NB * 8 ? ldnc32(wr + NB * 4 + o) : 0u; }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int cb = (lane + 32 * r) >> 2;
#pragma unroll
        for (int k = 0; k < 4; k++) hd[r][k] = cb < NB ? ldnc32(wr + 4 * cb + k) : 0u;
    }
    __shared__ __align__(16) float xs[NB * 256];
    {   // T = 1: every pair is token 0's, so the x row is x itself (gmv_q5kp_k: x + (pair / K) * n_in)
        const float4 * x0 = (const float4 *) x;
        for (int i = threadIdx.x; i < NB * 64; i += blockDim.x) ((float4 *) xs)[i] = __ldg(x0 + i);
    }
    // scale combos: gmv_q5kp_k's integers for super-block cb, sub-pair cj, decoded branch-free with bfe/bfi:
    // cj < 2: sc = S0[sh..+6), m = S1[sh..+6); cj >= 2: sc = S2[sh..+4) | S0[sh+6..+2) << 4, m = S2[sh+4..+4) | S1[sh+6..+2) << 4
    // (and the same 8 bits higher for sc2 / m2)
    float sd[2][4];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int cj = (lane + 32 * r) & 3, sh = 16 * (cj & 1);
        const uint32_t S0 = hd[r][1], S1 = hd[r][2], S2 = hd[r][3];
        const float2 dm = h2f2(hd[r][0]);
        const bool lo = cj < 2;
        const uint32_t As = lo ? S0 : S2, Am = lo ? S1 : S2;
        const int wd = lo ? 6 : 4, ps = sh, pm = lo ? sh : sh + 4;
        const uint32_t hs = lo ? 0u : S0, hm = lo ? 0u : S1;   // the 2 high bits (zero for cj < 2)
        uint32_t v[4];
#pragma unroll
        for (int k = 0; k < 2; k++) {   // k = 0: sc1 / m1, k = 1: sc2 / m2 (8 bits up)
            // a = the 6 (cj < 2) or 4 low bits, bh = the 2 high bits (0 for cj < 2): no overlap, so a + (bh << 4)
            uint32_t a, bh;
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(As), "r"(ps + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hs), "r"(sh + 6 + 8 * k));
            v[2 * k] = a + (bh << 4);
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(Am), "r"(pm + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hm), "r"(sh + 6 + 8 * k));
            v[2 * k + 1] = a + (bh << 4);
        }
        const int sc1 = (int) v[0], m1 = (int) v[1], sc2 = (int) v[2], m2 = (int) v[3];
        sd[r][0] = dm.x * sc1; sd[r][1] = dm.y * m1; sd[r][2] = dm.x * sc2; sd[r][3] = dm.y * m2;
    }
    __syncthreads();
    const int j = lane >> 3, q = lane & 7;
    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int src = (4 * b + j) & 31, r = (4 * b) >> 5;   // combo 4b + j lives in lane src, slot r (b uniform)
        const float d1 = __shfl_sync(0xffffffff, sd[r][0], src), mm1 = __shfl_sync(0xffffffff, sd[r][1], src);
        const float d2 = __shfl_sync(0xffffffff, sd[r][2], src), mm2 = __shfl_sync(0xffffffff, sd[r][3], src);
        const uint32_t QH = __shfl_sync(0xffffffff, hq[(8 * b) / 32], (8 * b) % 32 + q);
        const uint32_t QS = qsr[b];
        // 5-bit values per byte: low nibble | qh bit 2j << 4 (wl), high nibble | qh bit 2j+1 << 4 (wh)
        const uint32_t hl = (QH >> (2 * j)) << 4, hh = (QH >> (2 * j + 1)) << 4;
        const uint32_t VL = lop3_or_and(hl, 0x10101010u, QS & 0x0F0F0F0Fu);
        const uint32_t VH = lop3_or_and(hh, 0x10101010u, (QS >> 4) & 0x0F0F0F0Fu);
        float w[8];
#pragma unroll
        for (int c = 0; c < 4; c++) { w[c] = __fmaf_rn(d1, cvb(VL, c), -mm1); w[4 + c] = __fmaf_rn(d2, cvb(VH, c), -mm2); }
        const int xo = b * 256 + 64 * j + 4 * q;
        acc = dot8(w, *(const float4 *) (xs + xo), *(const float4 *) (xs + xo + 32), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0 && blockIdx.x * 8 + (threadIdx.x >> 5) < (unsigned) n_out) y[(int64_t) p0 * n_out + row] = acc;
}

// down, raw Q5_1 rows of NBK blocks (24 B: d|m, qh, qs[16]). Lane (bi = lane >> 2, q = lane & 3) takes blocks
// bi, bi + 8, ... as gmv_q51_k; all its block words are loaded up front.
template <int NBK>
__global__ void __launch_bounds__(256) gmv_q511_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                    const float * x, float * y) {
    constexpr int CPL = (NBK + 7) / 8;
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int e = g[0], p0 = g[1];
    const int lane = threadIdx.x & 31, row = min((int) (blockIdx.x * 8 + (threadIdx.x >> 5)), n_out - 1);
    const char * wr = W + ebytes * e + (size_t) row * NBK * 24;
    const int bi = lane >> 2, q = lane & 3;
    uint32_t dmw[CPL], qhw[CPL], qsw[CPL];
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        const int b = bi + 8 * k;
        if (k < CPL - 1 || b < NBK) {
            const char * bl = wr + b * 24;
            dmw[k] = ldnc32(bl); qhw[k] = ldnc32(bl + 4); qsw[k] = ldnc32(bl + 8 + 4 * q);
        }
    }
    const float * xr = x + (int64_t) p0 * n_in + 4 * q;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        const int b = bi + 8 * k;
        if (k < CPL - 1 || b < NBK) {
            const float2 dm = h2f2(dmw[k]);
            // qh bits 4q..4q+3 (low weights) and 4q+16.. (high) spread to bit 4 of bytes 0..3
            const uint32_t sl = (qhw[k] >> (4 * q)) & 0xF, sg = (qhw[k] >> (4 * q + 16)) & 0xF;
            const uint32_t VL = lop3_or_and((sl * 0x204081u) << 4, 0x10101010u, qsw[k] & 0x0F0F0F0Fu);
            const uint32_t VH = lop3_or_and((sg * 0x204081u) << 4, 0x10101010u, (qsw[k] >> 4) & 0x0F0F0F0Fu);
            float w[8];
#pragma unroll
            for (int c = 0; c < 4; c++) { w[c] = __fmaf_rn(dm.x, cvb(VL, c), dm.y); w[4 + c] = __fmaf_rn(dm.x, cvb(VH, c), dm.y); }
            acc = dot8(w, __ldg((const float4 *) (xr + b * 32)), __ldg((const float4 *) (xr + b * 32 + 16)), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0 && blockIdx.x * 8 + (threadIdx.x >> 5) < (unsigned) n_out) y[(int64_t) p0 * n_out + row] = acc;
}

// Grouped Q5_1 matvec over raw GGUF blocks (24 B per 32 values: d, m, qh, qs[16]). Grid (n_out/8, npair_max), warp = one
// row; lane = (block lane>>2 of 8 per step, q = lane&3 4-byte column of qs): 4 LDG.32 per block (d|m, qh, qs); x row of
// pair p is x[p][n_in] (each pair has its own input: the SITU output).
// PERM = the qh word of every block is in the dn2 bit order (q51_perm_qh: original bit 4q+c at 8c+2q, bit
// 16+4q+c at 8c+2q+1); the same bits are picked, so the same integers and the same results.
template <bool PERM>
__global__ void __launch_bounds__(256) gmv_q51_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                   const float * x, float * y) {
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const char * wr = W + ebytes * g[0] + (size_t) row * nb * 24;
    int pr[GMAX]; int np = 0;
#pragma unroll
    for (int i = 0; i < GMAX; i++) { pr[i] = g[1 + i]; if (pr[i] >= 0) np = i + 1; }
    float acc[GMAX];
#pragma unroll
    for (int i = 0; i < GMAX; i++) acc[i] = 0.0f;
    const int q = lane & 3;
    for (int b = lane >> 2; b < nb; b += 8) {
        const char * bl = wr + b * 24;
        const float2 dm = h2f2(__ldg((const uint32_t *) bl));
        const uint32_t qh = __ldg((const uint32_t *) (bl + 4));
        const uint32_t qs = __ldg((const uint32_t *) (bl + 8 + 4 * q));
        float wl[4], wh[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int jj = 4 * q + c;
            const uint32_t qb = (qs >> (8 * c)) & 0xFF;
            if constexpr (PERM) {
                wl[c] = dm.x * (float) ((qb & 0xF) | (((qh >> (8 * c + 2 * q)) & 1) << 4)) + dm.y;
                wh[c] = dm.x * (float) ((qb >> 4) | (((qh >> (8 * c + 2 * q + 1)) & 1) << 4)) + dm.y;
            } else {
                wl[c] = dm.x * (float) ((qb & 0xF) | (((qh >> jj) << 4) & 0x10)) + dm.y;
                wh[c] = dm.x * (float) ((qb >> 4) | ((qh >> (jj + 12)) & 0x10)) + dm.y;
            }
        }
        const int xo = b * 32 + 4 * q;
#pragma unroll
        for (int i = 0; i < GMAX; i++) {
            if (i >= np) break;
            const float * xr = x + (int64_t) pr[i] * n_in + xo;
            const float4 a = __ldg((const float4 *) xr), c = __ldg((const float4 *) (xr + 16));
            acc[i] += wl[0] * a.x + wl[1] * a.y + wl[2] * a.z + wl[3] * a.w + wh[0] * c.x + wh[1] * c.y + wh[2] * c.z + wh[3] * c.w;
        }
    }
#pragma unroll
    for (int i = 0; i < GMAX; i++) {
        if (i >= np) break;
        const float v = warp_sum(acc[i]);
        if (lane == 0) y[(int64_t) pr[i] * n_out + row] = v;
    }
}

// ---- T = 1 expert kernels, two rows per warp ----
// The one-row kernels are issue-bound (gmv_q5k1_k 618 SASS ops per row-warp for 72 weights per lane, gmv_q511_k 438 for 36).
// Per weight the f32 op sequence is fixed by bit identity (I2F, fma(d, q, -m), the dot8 chain), so the cuts are in the
// per-block overhead: two rows per warp share the x reads and the setup; scale combos come from shared memory (one
// LDS.128 instead of four SHFL); the qh bit for a lane is moved into place with one funnel rotate (shf.l.wrap) instead
// of a shift pair; the down kernel's qh words are bit-permuted at load (q51_perm_qh) so it needs the same single rotate
// instead of a 4-bit spread multiply.
static __device__ __forceinline__ uint32_t rotl32(uint32_t v, uint32_t s) {
    uint32_t r; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(v), "r"(s)); return r;
}
// the 5-bit values of 4 + 4 weights from qs (low nibbles / high nibbles) and the rotated qh word(s) (bit 4 of each byte)
static __device__ __forceinline__ void q5_vals(uint32_t qs, uint32_t rl, uint32_t rh, uint32_t & vl, uint32_t & vh) {
    asm("{\n\t.reg .b32 t;\n\t"
        "and.b32 t, %2, 0x0F0F0F0F;\n\t"
        "lop3.b32 %0, %3, 0x10101010, t, 0xea;\n\t"
        "shr.b32 t, %2, 4;\n\t"
        "and.b32 t, t, 0x0F0F0F0F;\n\t"
        "lop3.b32 %1, %4, 0x10101010, t, 0xea;\n\t"
        "}" : "=r"(vl), "=r"(vh) : "r"(qs), "r"(rl), "r"(rh));
}
// acc + dot8 of the 8 weights w[c] = fma(d1, vl byte c, n1), w[4 + c] = fma(d2, vh byte c, n2) with x (a, c): exactly
// gmv_q5k1_k / gmv_q511_k's per-block sequence (cvb, __fmaf_rn, dot8: e = w1*a.y, fma w0 a.x, fma w2.., acc + e)
static __device__ __forceinline__ float q5_dot8(uint32_t vl, uint32_t vh, float d1, float n1, float d2, float n2,
                                                const float4 a, const float4 c, float acc) {
    float r;
    asm("{\n\t.reg .b32 t;\n\t.reg .f32 f, w0, w1, w2, w3, w4, w5, w6, w7, e;\n\t"
        "cvt.rn.f32.u8 f, %1;\n\tfma.rn.f32 w0, %3, f, %4;\n\t"
        "shr.b32 t, %1, 8;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w1, %3, f, %4;\n\t"
        "shr.b32 t, %1, 16;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w2, %3, f, %4;\n\t"
        "shr.b32 t, %1, 24;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w3, %3, f, %4;\n\t"
        "cvt.rn.f32.u8 f, %2;\n\tfma.rn.f32 w4, %5, f, %6;\n\t"
        "shr.b32 t, %2, 8;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w5, %5, f, %6;\n\t"
        "shr.b32 t, %2, 16;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w6, %5, f, %6;\n\t"
        "shr.b32 t, %2, 24;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 w7, %5, f, %6;\n\t"
        "mul.rn.f32 e, w1, %8;\n\t"
        "fma.rn.f32 e, w0, %7, e;\n\tfma.rn.f32 e, w2, %9, e;\n\tfma.rn.f32 e, w3, %10, e;\n\t"
        "fma.rn.f32 e, w4, %11, e;\n\tfma.rn.f32 e, w5, %12, e;\n\tfma.rn.f32 e, w6, %13, e;\n\tfma.rn.f32 e, w7, %14, e;\n\t"
        "add.rn.f32 %0, %15, e;\n\t"
        "}"
        : "=f"(r)
        : "r"(vl), "r"(vh), "f"(d1), "f"(n1), "f"(d2), "f"(n2), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w),
          "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w), "f"(acc));
    return r;
}
static __device__ __forceinline__ float situ_f(float g, float u, float beta, float lb) {   // situ_k's expression
    return beta * tanhf(g / beta) / (1.0f + expf(-g)) * (lb * tanhf(u / lb));
}

// gate_up (q5kp layout), T = 1: warp = gate row f and up row F + f of one expert (grid (F / 8, pairs)), lane mapping as
// gmv_q5k1_k; each row's bits are gmv_q5k1_k's. SITU of the pair is fused: lane 0 also writes act[p0][f] (situ_k's
// expression on the same two sums), so the situ_k launch goes away. Scale combos: 72 per warp (36 per row), lane l
// decodes combos l, l + 32, l + 64 (gmv_q5k1_k's bfe code; combo % 4 = lane % 4 for all three) into shared memory as
// {d*sc1, -(dmin*m1), d*sc2, -(dmin*m2)}; the main loop reads combo 4b + j of row i with one LDS.128.
// XG: x read through L1 (__ldg) instead of staged in shared memory (no block barrier, warps independent); MINB: min
// blocks per SM for the register budget
template <int NB, bool SITU, bool XG, int MINB>
__global__ void __launch_bounds__(256, MINB) gmv_q5k2_k(const char * W, size_t ebytes, int F, const int32_t * grp,
                                                    const float * x, float * y, float * act, float beta, float lb) {
    static_assert(8 * NB <= 96, "three scale combos per lane");
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int e = g[0], p0 = g[1];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int f = min((int) (blockIdx.x * 8 + wp), F - 1);
    const char * we = W + ebytes * e;
    const uint32_t * wr0 = (const uint32_t *) (we + (size_t) f * NB * 176);
    const uint32_t * wr1 = (const uint32_t *) (we + (size_t) (F + f) * NB * 176);
    constexpr int NQ = (NB * 8 + 31) / 32;
    uint32_t qs0[NB], qs1[NB], hq0[NQ], hq1[NQ], hd[3][4];
#pragma unroll
    for (int b = 0; b < NB; b++) { qs0[b] = ldnc32(wr0 + NB * 12 + b * 32 + lane); qs1[b] = ldnc32(wr1 + NB * 12 + b * 32 + lane); }
#pragma unroll
    for (int i = 0; i < NQ; i++) {
        const int o = i * 32 + lane;
        hq0[i] = o < NB * 8 ? ldnc32(wr0 + NB * 4 + o) : 0u;
        hq1[i] = o < NB * 8 ? ldnc32(wr1 + NB * 4 + o) : 0u;
    }
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int c = lane + 32 * r, row = c >= 4 * NB, cb = (c - 4 * NB * row) >> 2;
        const uint32_t * wr = row ? wr1 : wr0;
#pragma unroll
        for (int k = 0; k < 4; k++) hd[r][k] = c < 8 * NB ? ldnc32(wr + 4 * cb + k) : 0u;
    }
    __shared__ __align__(16) float xs[XG ? 4 : NB * 256];
    __shared__ float4 sd[8][8 * NB];
    if constexpr (!XG) {
        const float4 * x0 = (const float4 *) x;
        for (int i = threadIdx.x; i < NB * 64; i += blockDim.x) ((float4 *) xs)[i] = __ldg(x0 + i);
    }
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int c = lane + 32 * r;
        const int cj = c & 3, sh = 16 * (cj & 1);
        const uint32_t S0 = hd[r][1], S1 = hd[r][2], S2 = hd[r][3];
        const float2 dm = h2f2(hd[r][0]);
        const bool lo = cj < 2;
        const uint32_t As = lo ? S0 : S2, Am = lo ? S1 : S2;
        const int wd = lo ? 6 : 4, ps = sh, pm = lo ? sh : sh + 4;
        const uint32_t hs = lo ? 0u : S0, hm = lo ? 0u : S1;
        uint32_t v[4];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            uint32_t a, bh;
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(As), "r"(ps + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hs), "r"(sh + 6 + 8 * k));
            v[2 * k] = a + (bh << 4);
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(Am), "r"(pm + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hm), "r"(sh + 6 + 8 * k));
            v[2 * k + 1] = a + (bh << 4);
        }
        const int sc1 = (int) v[0], m1 = (int) v[1], sc2 = (int) v[2], m2 = (int) v[3];
        if (c < 8 * NB) sd[wp][c] = make_float4(dm.x * sc1, -(dm.y * m1), dm.x * sc2, -(dm.y * m2));
    }
    if constexpr (XG) __syncwarp(); else __syncthreads();
    const int j = lane >> 3, q = lane & 7;
    const uint32_t sl = (4u - 2u * j) & 31u, shh = (3u - 2u * j) & 31u;
    const float4 * sw = sd[wp];
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int xo = b * 256 + 64 * j + 4 * q;
        const float4 xa = XG ? __ldg((const float4 *) (x + xo)) : *(const float4 *) (xs + xo);
        const float4 xc = XG ? __ldg((const float4 *) (x + xo + 32)) : *(const float4 *) (xs + xo + 32);
        {
            const uint32_t QH = __shfl_sync(0xffffffff, hq0[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * b + j];
            uint32_t vl, vh; q5_vals(qs0[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            acc0 = q5_dot8(vl, vh, s.x, s.y, s.z, s.w, xa, xc, acc0);
        }
        {
            const uint32_t QH = __shfl_sync(0xffffffff, hq1[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * NB + 4 * b + j];
            uint32_t vl, vh; q5_vals(qs1[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            acc1 = q5_dot8(vl, vh, s.x, s.y, s.z, s.w, xa, xc, acc1);
        }
    }
    acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
    if (lane == 0 && blockIdx.x * 8 + wp < (unsigned) F) {
        y[(int64_t) p0 * 2 * F + f] = acc0; y[(int64_t) p0 * 2 * F + F + f] = acc1;
        if constexpr (SITU) act[(int64_t) p0 * F + f] = situ_f(acc0, acc1, beta, lb);
    }
}

// down, Q5_1 rows of NBK blocks with the qh words in q51_perm_qh order, T = 1: warp = rows 2w, 2w + 1 (grid (n_out / 16,
// pairs)); lane (bi = lane >> 2, q = lane & 3) takes blocks bi, bi + 8, ... as gmv_q511_k, each row's bits are
// gmv_q511_k's; the x float4s are loaded once for both rows. The lane's qh bits sit at 8c + 2q (low) / 8c + 2q + 1
// (high): one rotate each puts them at bit 4 of byte c.
template <int NBK, int RW>
__global__ void __launch_bounds__(256) gmv_q512_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                    const float * x, float * y) {
    constexpr int CPL = (NBK + 7) / 8;
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int e = g[0], p0 = g[1];
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RW;
    const char * we = W + ebytes * e;
    const int bi = lane >> 2, q = lane & 3;
    uint32_t dm[RW][CPL], qh[RW][CPL], qs[RW][CPL];
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const char * wr = we + (size_t) min(r0 + i, n_out - 1) * NBK * 24 + bi * 24;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            if (k < CPL - 1 || bi + 8 * k < NBK) {
                dm[i][k] = ldnc32(wr + 192 * k); qh[i][k] = ldnc32(wr + 192 * k + 4); qs[i][k] = ldnc32(wr + 192 * k + 8 + 4 * q);
            }
        }
    }
    const float * xr = x + (int64_t) p0 * n_in + bi * 32 + 4 * q;
    const uint32_t sl = (4u - 2u * q) & 31u, shh = (3u - 2u * q) & 31u;
    float acc[RW];
#pragma unroll
    for (int i = 0; i < RW; i++) acc[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        if (k < CPL - 1 || bi + 8 * k < NBK) {
            const float4 xa = __ldg((const float4 *) (xr + 256 * k)), xc = __ldg((const float4 *) (xr + 256 * k + 16));
#pragma unroll
            for (int i = 0; i < RW; i++) {
                uint32_t vl, vh;
                const float2 d = h2f2(dm[i][k]);
                q5_vals(qs[i][k], rotl32(qh[i][k], sl), rotl32(qh[i][k], shh), vl, vh);
                acc[i] = q5_dot8(vl, vh, d.x, d.y, d.x, d.y, xa, xc, acc[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && r0 + i < n_out) y[(int64_t) p0 * n_out + r0 + i] = v;
    }
}

// ---- T = 1 Q8_0 matvec on the fast:: q8r layout (row = [qs plane 32*NB][d plane NB halves]) ----
// q8x_k: memory-bound (34 B of weight per 32 outputs-MACs, x from smem). Warp = one row; lane takes the 16-value chunks
// c = lane, lane + 32, ... exactly as fast::q8r_gemv / q8_wr, and per chunk the same chain s = fma(q, x, s) from +0 and
// acc = fma(d, s, acc), then the xor tree: the same bits. All CPL chunk loads (ld.global.nc.v4) of the row are issued
// before x is staged, so a warp has its whole row in flight. int8 -> f32 by prmt into 0x4B0000xx (byte ^ 0x80) and one
// exact subtraction of 2^23 + 128 (no I2F).
static __device__ __forceinline__ uint4 ldnc4(const void * p) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint32_t ldnc_u16(const void * p) {
    uint32_t v;
    asm("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ float h16f(uint32_t h) {
    float f;
    asm("{\n\t.reg .b16 t;\n\tcvt.u16.u32 t, %1;\n\tcvt.f32.f16 %0, t;\n\t}" : "=f"(f) : "r"(h));
    return f;
}
// s = chain over the 16 bytes of q (word 0 byte 0 first) times x[0..15] (4 float4), starting from +0
static __device__ __forceinline__ float q8x_chunk(const uint4 q, const float4 a, const float4 b, const float4 c, const float4 d) {
    float s;
    asm("{\n\t.reg .b32 w, t;\n\t.reg .f32 f;\n\t"
#define QB(SEL, X, ACC) "prmt.b32 t, w, 0x4B000000, " SEL ";\n\tsub.rn.f32 f, t, 0f4B000080;\n\tfma.rn.f32 %0, f, " X ", " ACC ";\n\t"
#define QW(W, X0, X1, X2, X3, A0) "xor.b32 w, " W ", 0x80808080;\n\t" QB("0x7540", X0, A0) QB("0x7541", X1, "%0") QB("0x7542", X2, "%0") QB("0x7543", X3, "%0")
        QW("%1", "%5", "%6", "%7", "%8", "0f00000000")
        QW("%2", "%9", "%10", "%11", "%12", "%0")
        QW("%3", "%13", "%14", "%15", "%16", "%0")
        QW("%4", "%17", "%18", "%19", "%20", "%0")
#undef QW
#undef QB
        "}"
        : "=&f"(s)
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "f"(b.x), "f"(b.y), "f"(b.z), "f"(b.w),
          "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w), "f"(d.x), "f"(d.y), "f"(d.z), "f"(d.w));
    return s;
}
// NW warps per block, RW consecutive rows per warp (all RW rows' loads in flight together)
// the same chain with int8 -> f32 as one I2F.F32.S8 with a byte select per weight (one issue slot instead of two)
static __device__ __forceinline__ float q8x_chunk_i2f(const uint4 q, const float4 a, const float4 b, const float4 c, const float4 d) {
    float s;
    asm("{\n\t.reg .b32 t;\n\t.reg .f32 f;\n\t"
#define QB(SH, X, ACC) "shr.b32 t, %%W, " SH ";\n\tcvt.rn.f32.s8 f, t;\n\tfma.rn.f32 %0, f, " X ", " ACC ";\n\t"
#define QW(W, X0, X1, X2, X3, A0) \
        "cvt.rn.f32.s8 f, " W ";\n\tfma.rn.f32 %0, f, " X0 ", " A0 ";\n\t" \
        "shr.b32 t, " W ", 8;\n\tcvt.rn.f32.s8 f, t;\n\tfma.rn.f32 %0, f, " X1 ", %0;\n\t" \
        "shr.b32 t, " W ", 16;\n\tcvt.rn.f32.s8 f, t;\n\tfma.rn.f32 %0, f, " X2 ", %0;\n\t" \
        "shr.b32 t, " W ", 24;\n\tcvt.rn.f32.s8 f, t;\n\tfma.rn.f32 %0, f, " X3 ", %0;\n\t"
        QW("%1", "%5", "%6", "%7", "%8", "0f00000000")
        QW("%2", "%9", "%10", "%11", "%12", "%0")
        QW("%3", "%13", "%14", "%15", "%16", "%0")
        QW("%4", "%17", "%18", "%19", "%20", "%0")
#undef QW
        "}"
        : "=&f"(s)
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "f"(b.x), "f"(b.y), "f"(b.z), "f"(b.w),
          "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w), "f"(d.x), "f"(d.y), "f"(d.z), "f"(d.w));
    return s;
}

// ---- prefill (T > GMAX): batched expert GEMMs, each expert's weights read once per batch ----
// The T <= GMAX grouped matvecs above re-read an expert's weights every GMAX tokens: a 512-token prefill batch read
// every routed expert up to 64 times. Here the batch's pairs are grouped by expert once (pf_route_k) and each expert's
// rows run as a small f32 GEMM (pfg_k). Products and sums are f32 like the matvecs; only the summation order differs.
// pf_route_k (one block): the tile table of the pairs of experts [lo, hi): tab[0] = tiles, tab[1 + 3i ..] = (expert,
// first list row, rows <= PBM) of tile i, then at tab + 1 + 3 * maxt the pair ids grouped by expert. The order of the
// pairs inside an expert is whatever the atomics give: a pair's outputs do not depend on its row in the tile.
constexpr int PBM = 32, PBN = 128, PBK = 32, PTH = 128;
__global__ void __launch_bounds__(256) pf_route_k(const int32_t * sel, int npair, int lo, int hi, int32_t * tab, int maxt) {
    __shared__ int cnt[256], off[256], cur[256];
    const int ne = hi - lo;   // <= 256
    for (int i = threadIdx.x; i < ne; i += blockDim.x) { cnt[i] = 0; cur[i] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < npair; p += blockDim.x) {
        const int e = sel[p];
        if (e >= lo && e < hi) atomicAdd(&cnt[e - lo], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int u = 0; u < ne; u++) {
            off[u] = o;
            for (int s = 0; s < cnt[u] && nt < maxt; s += PBM, nt++) {
                tab[1 + 3 * nt] = lo + u; tab[2 + 3 * nt] = o + s; tab[3 + 3 * nt] = min(PBM, cnt[u] - s);
            }
            o += cnt[u];
        }
        tab[0] = nt;
    }
    __syncthreads();
    int32_t * list = tab + 1 + 3 * maxt;
    for (int p = threadIdx.x; p < npair; p += blockDim.x) {
        const int e = sel[p];
        if (e >= lo && e < hi) list[off[e - lo] + atomicAdd(&cur[e - lo], 1)] = p;
    }
}

static __device__ __forceinline__ uint2 ldnc2(const void * p) {
    uint2 v; asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}

// pfg_k: one block = one tile (<= PBM pairs of one expert) x PBN weight rows, PTH = 128 threads.
// KIND 0: gate_up Q5_K raw GGUF blocks, 1: gate_up q5kp rows, 2: down Q5_1 raw, 3: down Q5_1 with q51_perm_qh qh words.
// Per k-step of PBK = 32 inputs (one Q5_K sub-block / one Q5_1 block) thread t dequantizes weight row t's 32 values
// into Ws[k][t] and stages 8 x values into Xs[k][m]; then each thread runs a 4 (pairs) x 8 (rows) f32 FMA tile over the
// 32 k (3 LDS.128 per 32 FFMA). The next step's raw words are loaded into registers before the FMA loop.
// gate_up (KIND 0/1): local rows 0..63 = gate rows f0 + i, 64..127 = up rows F + f0 + i (f0 = 64 * blockIdx.x), so a
// thread holds the gate and up sums of the same 4 f and applies SITU in the epilogue (act [pair][F], situ_k's
// expression); y = gate_up rows [pair][2F] too when not null (dumps). nrow = F. x row of a pair = x[pair / K].
// down (KIND 2/3): rows 128 * blockIdx.x + i of nrow = n_out, x row = x[pair] (the SITU output), y [pair][n_out].
template <int KIND>
__global__ void __launch_bounds__(PTH, 3) pfg_k(const char * __restrict__ W, size_t ebytes, int n_in, int nrow,
        const int32_t * __restrict__ tab, int maxt, int K, const float * __restrict__ x, float * __restrict__ y,
        float * __restrict__ act, float beta, float lb) {
    constexpr bool GU = KIND < 2;
    const int ti = blockIdx.y;
    if (ti >= tab[0]) return;
    const int e = tab[1 + 3 * ti], nr = tab[3 + 3 * ti];
    const int32_t * list = tab + 1 + 3 * maxt + tab[2 + 3 * ti];
    __shared__ __align__(16) float Ws[PBK][PBN];
    __shared__ __align__(16) float Xs[PBK][PBM];
    const int t = threadIdx.x;
    const int lr = GU ? (t < 64 ? 64 * (int) blockIdx.x + t : nrow + 64 * (int) blockIdx.x + t - 64) : PBN * (int) blockIdx.x + t;
    const int NB = n_in / 256, NS = n_in / PBK;
    const size_t rowb = GU ? (size_t) NB * 176 : (size_t) (n_in / 32) * 24;
    const char * wr = W + ebytes * e + rowb * lr;
    const int xm = t & 31, xk = 8 * (t >> 5);   // x staging: pair row xm, k slice xk..xk+7
    const float * xr = nullptr;
    if (xm < nr) { const int p = list[xm]; xr = x + (int64_t) (GU ? p / K : p) * n_in + xk; }
    uint4 h4 = {}, qh0 = {}, qh1 = {}, qs0 = {}, qs1 = {};   // Q5_K: header (d|dmin, 12 scale bytes), qh 32 B, qs 32 B of chunk j
    uint2 b0 = {}, b1 = {}, b2 = {};                          // Q5_1: the 24 B block
    float4 xa = {}, xb = {};
    auto load = [&](int s) {
        if constexpr (GU) {
            const int b = s >> 3, j = (s & 7) >> 1;
            const char * hp, * qhp, * qsp;
            if constexpr (KIND == 0) { const char * bl = wr + 176 * b; hp = bl; qhp = bl + 16; qsp = bl + 48 + 32 * j; }
            else { hp = wr + 16 * b; qhp = wr + 16 * NB + 32 * b; qsp = wr + 48 * NB + 128 * b + 32 * j; }
            h4 = ldnc4(hp); qh0 = ldnc4(qhp); qh1 = ldnc4(qhp + 16); qs0 = ldnc4(qsp); qs1 = ldnc4(qsp + 16);
        } else {
            const char * bl = wr + 24 * s;
            b0 = ldnc2(bl); b1 = ldnc2(bl + 8); b2 = ldnc2(bl + 16);
        }
        if (xr) { xa = __ldg((const float4 *) (xr + PBK * s)); xb = __ldg((const float4 *) (xr + PBK * s + 4)); }
    };
    auto stage = [&](int s) {
        if constexpr (GU) {
            const int is = s & 7, hi = is & 1;
            const uint32_t S0 = h4.y, S1 = h4.z, S2 = h4.w;
            int sc, mn;
            if (is < 4) { sc = (S0 >> (8 * is)) & 63; mn = (S1 >> (8 * is)) & 63; }
            else {
                const int i = 8 * (is - 4);
                sc = ((S2 >> i) & 0xF) | (((S0 >> (i + 6)) & 3) << 4);
                mn = ((S2 >> (i + 4)) & 0xF) | (((S1 >> (i + 6)) & 3) << 4);
            }
            const float2 dm = h2f2(h4.x);
            const float d = dm.x * sc, nm = -(dm.y * mn);
            const uint32_t qsw[8] = {qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w};
            const uint32_t qhw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
            for (int w = 0; w < 8; w++) {
                const uint32_t v = lop3_or_and((qhw[w] >> is) << 4, 0x10101010u, (qsw[w] >> (4 * hi)) & 0x0F0F0F0Fu);
#pragma unroll
                for (int c = 0; c < 4; c++) Ws[4 * w + c][t] = __fmaf_rn(d, cvb(v, c), nm);
            }
        } else {
            const float2 dm = h2f2(b0.x);
            const uint32_t qh = b0.y, qsw[4] = {b1.x, b1.y, b2.x, b2.y};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t hl, hh;
                if constexpr (KIND == 3) { hl = (qh >> (2 * q)) << 4; hh = (qh >> (2 * q + 1)) << 4; }
                else { hl = (((qh >> (4 * q)) & 0xF) * 0x204081u) << 4; hh = (((qh >> (4 * q + 16)) & 0xF) * 0x204081u) << 4; }
                const uint32_t vl = lop3_or_and(hl, 0x10101010u, qsw[q] & 0x0F0F0F0Fu);
                const uint32_t vh = lop3_or_and(hh, 0x10101010u, (qsw[q] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    Ws[4 * q + c][t] = __fmaf_rn(dm.x, cvb(vl, c), dm.y);
                    Ws[16 + 4 * q + c][t] = __fmaf_rn(dm.x, cvb(vh, c), dm.y);
                }
            }
        }
        Xs[xk + 0][xm] = xa.x; Xs[xk + 1][xm] = xa.y; Xs[xk + 2][xm] = xa.z; Xs[xk + 3][xm] = xa.w;
        Xs[xk + 4][xm] = xb.x; Xs[xk + 5][xm] = xb.y; Xs[xk + 6][xm] = xb.z; Xs[xk + 7][xm] = xb.w;
    };
    const int tm = t & 7, tn = t >> 3;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    load(0);
    for (int s = 0; s < NS; s++) {
        stage(s);
        __syncthreads();
        if (s + 1 < NS) load(s + 1);
#pragma unroll
        for (int k = 0; k < PBK; k++) {
            const float4 a = *(const float4 *) &Xs[k][4 * tm];
            const float4 w0 = *(const float4 *) &Ws[k][4 * tn], w1 = *(const float4 *) &Ws[k][64 + 4 * tn];
            const float av[4] = {a.x, a.y, a.z, a.w}, wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = __fmaf_rn(av[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = 4 * tm + i;
        if (m >= nr) continue;
        const int64_t p = list[m];
        if constexpr (GU) {
            const int f = 64 * (int) blockIdx.x + 4 * tn;
            if (y) {
                *(float4 *) (y + p * 2 * nrow + f) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                *(float4 *) (y + p * 2 * nrow + nrow + f) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            }
            *(float4 *) (act + p * nrow + f) = make_float4(situ_f(acc[i][0], acc[i][4], beta, lb), situ_f(acc[i][1], acc[i][5], beta, lb),
                                                         situ_f(acc[i][2], acc[i][6], beta, lb), situ_f(acc[i][3], acc[i][7], beta, lb));
        } else {
            const int n = PBN * (int) blockIdx.x + 4 * tn;
            *(float4 *) (y + p * nrow + n) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            *(float4 *) (y + p * nrow + n + 64) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
        }
    }
}

// ---- prefill (T >= pf_min_t_): dense projections as one f32 GEMM per weight (mv() otherwise runs fast::matvec in
// chunks of 8 tokens and reads the weight T / 8 times) ----
// y[T][n_out] = x[T][n_in] * W^T. Block = DBM tokens x DBN weight rows, 256 threads; per k-step of 32 inputs thread t
// dequantizes half (16 values) of weight row t & 127 into Ws[k][row] and stages 8 x values; then a 4 (tokens) x 8 (rows)
// f32 FMA tile per thread (3 LDS.128 per 32 FFMA). Q8: q8r rows ([qs plane 32 * NB][d plane NB halves], fast::
// pack_weight LAYOUT_Q8R), value = d * q; else F32 rows. Rows past n_out are clamped on load and not stored.
// n_in % 32 == 0 (Q8: % 256), n_out % 4 == 0.
constexpr int DBM = 64, DBN = 128, DTH = 256;
template <bool Q8>
__global__ void __launch_bounds__(DTH, 2) dgemm_k(const char * __restrict__ W, int n_in, int n_out, const float * __restrict__ x,
                                                  float * __restrict__ y, int T, int nsz) {
    // split-K (gridDim.z > 1, small n_out): slice z sums k-steps [z * nsz, (z + 1) * nsz) into y + z * T * n_out
    // (dsum_k adds the slices in order); nsz = all steps otherwise
    __shared__ __align__(16) float Ws[PBK][DBN];
    __shared__ __align__(16) float Xs[PBK][DBM];
    const int t = threadIdx.x, t0 = DBM * (int) blockIdx.y, n0 = DBN * (int) blockIdx.x;
    const int lrow = t & 127, hh = t >> 7;   // weight row (local) and which 16 values of the 32
    const int row = min(n0 + lrow, n_out - 1);
    const int NB = n_in / 32, S0 = (int) blockIdx.z * nsz, NS = S0 + nsz;
    y += (size_t) blockIdx.z * T * n_out;
    const char * wr = W + (size_t) row * (Q8 ? (size_t) NB * 34 : (size_t) n_in * 4);
    const int xm = t & 63, xk = 8 * (t >> 6);
    const float * xr = t0 + xm < T ? x + (int64_t) (t0 + xm) * n_in + xk : nullptr;
    uint4 q = {}; uint32_t dh = 0;   // Q8: 16 int8, the block's d (f16 bits)
    float4 f0 = {}, f1 = {}, f2 = {}, f3 = {};   // F32: 16 values
    float4 xa = {}, xb = {};
    auto load = [&](int s) {
        if constexpr (Q8) {
            q = ldnc4(wr + 32 * s + 16 * hh);
            dh = ldnc_u16(wr + 32 * NB + 2 * s);
        } else {
            const float * fp = (const float *) wr + 32 * s + 16 * hh;
            f0 = __ldg((const float4 *) fp); f1 = __ldg((const float4 *) fp + 1); f2 = __ldg((const float4 *) fp + 2);
            f3 = __ldg((const float4 *) fp + 3);
        }
        if (xr) { xa = __ldg((const float4 *) (xr + PBK * s)); xb = __ldg((const float4 *) (xr + PBK * s + 4)); }
    };
    auto stage = [&]() {
        float * wc = &Ws[16 * hh][lrow];
        if constexpr (Q8) {
            const float d = h16f(dh);
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int w = 0; w < 4; w++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    float v;
                    const uint32_t b = qw[w] >> (8 * c);   // cvt.s8 takes the low byte (one I2F.S8 with byte select)
                    asm("cvt.rn.f32.s8 %0, %1;" : "=f"(v) : "r"(b));
                    wc[(4 * w + c) * DBN] = d * v;
                }
        } else {
            const float fv[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
#pragma unroll
            for (int i = 0; i < 16; i++) wc[i * DBN] = fv[i];
        }
        Xs[xk + 0][xm] = xa.x; Xs[xk + 1][xm] = xa.y; Xs[xk + 2][xm] = xa.z; Xs[xk + 3][xm] = xa.w;
        Xs[xk + 4][xm] = xb.x; Xs[xk + 5][xm] = xb.y; Xs[xk + 6][xm] = xb.z; Xs[xk + 7][xm] = xb.w;
    };
    const int tm = t & 15, tn = t >> 4;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    load(S0);
    for (int s = S0; s < NS; s++) {
        stage();
        __syncthreads();
        if (s + 1 < NS) load(s + 1);
#pragma unroll
        for (int k = 0; k < PBK; k++) {
            const float4 a = *(const float4 *) &Xs[k][4 * tm];
            const float4 w0 = *(const float4 *) &Ws[k][4 * tn], w1 = *(const float4 *) &Ws[k][64 + 4 * tn];
            const float av[4] = {a.x, a.y, a.z, a.w}, wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = __fmaf_rn(av[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = t0 + 4 * tm + i;
        if (m >= T) continue;
        float * yr = y + (int64_t) m * n_out + n0 + 4 * tn;
        if (n0 + 4 * tn < n_out) *(float4 *) yr = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        if (n0 + 64 + 4 * tn < n_out) *(float4 *) (yr + 64) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}
// y[i] = sum over z = 0..S-1 (in order) of part[z][i], i < n
__global__ void dsum_k(const float * part, float * y, int64_t n, int S) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = part[i];
    for (int z = 1; z < S; z++) a += part[z * n + i];
    y[i] = a;
}

// up to 6 weights (same n_in) in one launch: blocks [b0[s], b0[s + 1]) are weight s's rows (a row's bits do not
// depend on which launch computes it), fewer fixed launch / last-wave costs per visit
struct q8seg { const char * W[6]; const float * x[6]; float * y[6]; int n_out[6]; int b0[7]; int ns; };
template <int NB, int NW, int RW, bool I2F, bool MULTI>
__global__ void __launch_bounds__(32 * NW) q8x_k(const q8seg sg) {
    const char * __restrict__ W = sg.W[0]; const float * __restrict__ x = sg.x[0]; float * __restrict__ y = sg.y[0];
    int n_out = sg.n_out[0], bl = blockIdx.x;
    if constexpr (MULTI) {
        int s = 0;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k < sg.ns && (int) blockIdx.x >= sg.b0[k]) s = k;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k == s) { W = sg.W[k]; x = sg.x[k]; y = sg.y[k]; n_out = sg.n_out[k]; bl = blockIdx.x - sg.b0[k]; }
    }
    constexpr int NCH = 2 * NB, CPL = (NCH + 31) / 32;
    constexpr size_t RB = 34 * NB;
    __shared__ float4 xs[4 * NCH];   // plane j: xs[j * NCH + c] = x[16c + 4j .. 16c + 4j + 3] (conflict-free per chunk)
    const int lane = threadIdx.x & 31;
    const int row0 = (bl * NW + (threadIdx.x >> 5)) * RW;
    uint4 q[RW][CPL]; uint32_t dh[RW][CPL];
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const char * r = W + (size_t) min(row0 + i, n_out - 1) * RB;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            const int c = lane + 32 * k;
            if (k < CPL - 1 || c < NCH) { q[i][k] = ldnc4(r + 16 * c); dh[i][k] = ldnc_u16(r + 32 * NB + 2 * (c >> 1)); }
        }
    }
    {
        const float4 * xg = (const float4 *) x;
        for (int i = threadIdx.x; i < 4 * NCH; i += 32 * NW) xs[(i & 3) * NCH + (i >> 2)] = __ldg(xg + i);
    }
    __syncthreads();
    float acc[RW];
#pragma unroll
    for (int i = 0; i < RW; i++) acc[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        const int c = lane + 32 * k;
        if (k < CPL - 1 || c < NCH) {
            const float4 a = xs[c], b = xs[NCH + c], e = xs[2 * NCH + c], f = xs[3 * NCH + c];
#pragma unroll
            for (int i = 0; i < RW; i++) acc[i] = fmaf(h16f(dh[i][k]), I2F ? q8x_chunk_i2f(q[i][k], a, b, e, f) : q8x_chunk(q[i][k], a, b, e, f), acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const float v = warp_sum(acc[i]);
        if (lane == 0 && row0 + i < n_out) y[row0 + i] = v;
    }
}

// ---- T = 1 fusions of the small per-visit launches (graph node count) ----
// Every fused kernel repeats the unfused kernels' arithmetic on the same values in the same order (source copied from them,
// cited per part), so the outputs are the same bits; INK_OP_CHECK=1 runs the unfused launches on copies and compares.

// control() first half: ctl_cat2_k's two rms-normed halves (same per-thread loads, block_sum, products) staged in shared
// memory, then down (F32 [R][2n]) as fast::float_gemv<float, 1>: warp = row, lane k = 4 lane + 128 i, fmaf chain over
// x, y, z, w, xor-tree warp sum. Grid (R / 8), 256 threads, n = 256 * NPT. Every block redoes the two (cheap) sums.
// up to 3 controls with the same n and R in one launch: blockIdx.y = which one
struct ctl_args { const float * x[3], * m[3], * Wd[3], * Wg[3], * Wf[3]; float * hd[3], * y[3]; };
template <int NPT>
__global__ void __launch_bounds__(256) ctl_down_k(const ctl_args ca, int n, int R) {
    const int cy = blockIdx.y;
    const float * __restrict__ x = ca.x[cy], * __restrict__ m = ca.m[cy], * __restrict__ W = ca.Wd[cy];
    float * __restrict__ hd = ca.hd[cy];
    __shared__ float red[32];
    __shared__ __align__(16) float cat[2 * 256 * NPT];
    for (int j = 0; j < 2; j++) {   // ctl_cat2_k block (t, j)
        const float * a = (j ? m : x) + threadIdx.x;
        float v[NPT];
#pragma unroll
        for (int k = 0; k < NPT; k++) v[k] = a[256 * k];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < NPT; k++) ss += v[k] * v[k];
        ss = block_sum(ss, red);
        const float ri = rsqrtf(ss / n + 1e-6f);
        float * o = cat + j * n + threadIdx.x;
#pragma unroll
        for (int k = 0; k < NPT; k++) o[256 * k] = v[k] * ri;
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= R) return;
    const float * r = W + (size_t) row * 2 * n;
    float s = 0.0f;
#pragma unroll 12
    for (int k = 4 * lane; k < 2 * 256 * NPT; k += 128) {   // float_gemv<float, 1, true> (n = 256 NPT)
        const float4 wv = *((const float4 *) (r + k));
        const float4 xv = *((const float4 *) (cat + k));
        s = fmaf(wv.x, xv.x, s); s = fmaf(wv.y, xv.y, s); s = fmaf(wv.z, xv.z, s); s = fmaf(wv.w, xv.w, s);
    }
    s = warp_sum(s);
    if (lane == 0) hd[row] = s;
}

// control() second half: gain and forget (F32 [n][R], float_gemv<float, 1> each) for the same row in one warp, then
// ctl_out_k's expression. Grid (n / 8), 256 threads.
__global__ void __launch_bounds__(256) ctl_gf_k(const ctl_args ca, int n, int R) {
    const int cy = blockIdx.y;
    const float * __restrict__ hd = ca.hd[cy], * __restrict__ Wg = ca.Wg[cy], * __restrict__ Wf = ca.Wf[cy];
    const float * __restrict__ x = ca.x[cy], * __restrict__ m = ca.m[cy];
    float * __restrict__ y = ca.y[cy];
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float * rg = Wg + (size_t) row * R, * rf = Wf + (size_t) row * R;
    float sg = 0.0f, sf = 0.0f;
    for (int k = 4 * lane; k < R; k += 128) {
        const float4 xv = *((const float4 *) (hd + k));
        const float4 wg = *((const float4 *) (rg + k)), wf = *((const float4 *) (rf + k));
        sg = fmaf(wg.x, xv.x, sg); sg = fmaf(wg.y, xv.y, sg); sg = fmaf(wg.z, xv.z, sg); sg = fmaf(wg.w, xv.w, sg);
        sf = fmaf(wf.x, xv.x, sf); sf = fmaf(wf.y, xv.y, sf); sf = fmaf(wf.z, xv.z, sf); sf = fmaf(wf.w, xv.w, sf);
    }
    sg = warp_sum(sg); sf = warp_sum(sf);
    if (lane == 0) {
        const float xv = x[row];
        y[row] = (xv - tanhf(sf) * xv) + tanhf(sg) * m[row];   // ctl_out_k
    }
}

// After the Q/K/V/R projections, T = 1, one launch for six: blocks [0, nkv) = conv_k on K head h (128 channels, thread =
// channel) then clip_k of that row (no scale, no tau); [nkv, 2 nkv) = conv_k on V head h then k::rmsnorm_k of the row
// (128 threads, no weight); then (H + 3) / 4 blocks of clip_k on q (4 rows per block, warp = row) and as many on r.
struct post_args {
    const float * kb, * vb; float * st; const float * kw, * vw, * kdyn, * vdyn; float kvscale; float * k, * v;
    float * q, * r; const float * qs, * rs; const int32_t * pos; float qc, rc, floor_, alpha, eps; int nkv, H, nrel;
    const float * sw, * sx; float * sy; int sn, nsink;   // sink rows (F32 [nsink][sn]) on sx -> sy, or nsink = 0
};
static __device__ __forceinline__ float conv1(const float * x, float * st, const float * w, const float * dyn, int H, int C,
                                              float scale, int c) {   // conv_k's body for T = 1, channel c
    float p0 = st[c * 3 + 0], p1 = st[c * 3 + 1], p2 = st[c * 3 + 2];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const int h = dyn ? c / (C / H) : 0;
    const float xt = x[c];
    float o = p0 * w0 + p1 * w1 + p2 * w2 + xt * w3;
    if (dyn) {
        const float * d = dyn + h * 4;
        o += d[0] * xt + d[1] * p2 + d[2] * p1 + d[3] * p0;
    }
    const float y = (xt + o) * scale;
    p0 = p1; p1 = p2; p2 = xt;
    st[c * 3 + 0] = p0; st[c * 3 + 1] = p1; st[c * 3 + 2] = p2;
    return y;
}
// clip_k's row (one warp, W <= 128 values at xr, scale sc or null, tau from pos or not), in place
static __device__ __forceinline__ void clip_row(float * xr, int W, const float * sc, float c, const int32_t * pos, float floor_,
                                                float alpha, int lane) {
    float v[4]; float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int i = lane + 32 * k;
        v[k] = 0.0f;
        if (i < W) { v[k] = sc ? xr[i] * sc[i] : xr[i]; ss += v[k] * v[k]; }
    }
    ss = warp_sum(ss);
    const float n = sqrtf(ss) + 1e-6f;
    float f = fminf(fmaxf(c / n, 0.0f), 1.0f);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int i = lane + 32 * k;
        if (i < W) {
            float y = v[k] * f;
            if (pos) y *= log_tau(pos[0], floor_, alpha);
            xr[i] = y;
        }
    }
}
// k::block_sum (kernels.cu) for a 128-thread block: warp sums, then warp 0 sums the warp partials padded with zeros
static __device__ __forceinline__ float kblock_sum(float v, float * sh) {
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
__global__ void __launch_bounds__(128) post_k(post_args a) {
    __shared__ float ys[128];
    __shared__ float sh[32];
    const int b = blockIdx.x, lane = threadIdx.x & 31;
    const int KD = a.nkv * 128;
    if (b < a.nkv) {   // K head b: conv_k then clip_k (scale null, pos null)
        const int c = b * 128 + threadIdx.x;
        ys[threadIdx.x] = conv1(a.kb, a.st, a.kw, a.kdyn, a.nkv, KD, a.kvscale, c);
        __syncthreads();
        if (threadIdx.x < 32) {
            clip_row(ys, 128, nullptr, a.qc, nullptr, a.floor_, a.alpha, lane);
#pragma unroll
            for (int k = 0; k < 4; k++) a.k[b * 128 + lane + 32 * k] = ys[lane + 32 * k];
        }
        return;
    }
    if (b < 2 * a.nkv) {   // V head: conv_k then rmsnorm_k (ncols 128, w null)
        const int c = (b - a.nkv) * 128 + threadIdx.x;
        const float y = conv1(a.vb, a.st + KD * 3, a.vw, a.vdyn, a.nkv, KD, a.kvscale, c);
        float ss = 0.0f;
        ss += y * y;
        ss = kblock_sum(ss, sh);
        const float s = rsqrtf(ss / 128 + a.eps);
        a.v[c] = y * s * 1.0f;
        return;
    }
    const int nb = (a.H + 3) / 4, rb = b - 2 * a.nkv;
    if (rb >= 2 * nb) {   // sink projection rows, fast::float_gemv<float, 1, true>: warp = row
        const int srow = (rb - 2 * nb) * 4 + (threadIdx.x >> 5);
        if (srow >= a.nsink) return;
        const float * wr = a.sw + (size_t) srow * a.sn;
        float s = 0.0f;
#pragma unroll 6
        for (int k = 4 * lane; k < a.sn; k += 128) {
            const float4 wv = *((const float4 *) (wr + k));
            const float4 xv = *((const float4 *) (a.sx + k));
            s = fmaf(wv.x, xv.x, s); s = fmaf(wv.y, xv.y, s); s = fmaf(wv.z, xv.z, s); s = fmaf(wv.w, xv.w, s);
        }
        s = warp_sum(s);
        if (lane == 0) a.sy[srow] = s;
        return;
    }
    const int row = (rb % nb) * 4 + (threadIdx.x >> 5);
    if (row >= a.H) return;
    if (rb < nb) clip_row(a.q + (int64_t) row * 128, 128, a.qs + (int64_t) row * 128, a.qc, a.pos, a.floor_, a.alpha, lane);
    else clip_row(a.r + (int64_t) row * a.nrel, a.nrel, a.rs + (int64_t) row * a.nrel, a.rc, a.pos, a.floor_, a.alpha, lane);
}

// post-attention conv (conv_k, in place on o) + residual, T = 1, thread = channel: block layers (blk != null) save cur
// into the block and take ffn_in = o (two memcpys before); otherwise ffn_in = cur + o (memcpy + k::add_k: x += y)
__global__ void attn_res_k(float * o, float * st, const float * w, float scale, const float * cur, float * ffn_in, float * blk,
                           int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float y = conv1(o, st, w, nullptr, 1, C, scale, c);
    o[c] = y;
    const float cv = cur[c];
    if (blk) { blk[c] = cv; ffn_in[c] = y; }
    else { float f = cv; f += y; ffn_in[c] = f; }
}

// MoE tail, T = 1, thread = channel: combine2_k (dr != null) or combine_k, ffn_post_conv (conv_k in place on moe),
// cur = ffn_in + moe (memcpy + k::add_k)
__global__ void moe_tail_k(const float * dn, const float * dr, const int32_t * sel, int split, const float * w, float * moe,
                           float * st, const float * cw, float scale, const float * ffn_in, float * cur, int K, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    if (dr) {
        for (int k = 0; k < K; k++) {
            const int64_t o = (int64_t) k * C + c;
            acc += w[k] * (sel[k] >= split ? dr[o] : dn[o]);
        }
    } else {
        for (int k = 0; k < K; k++) acc += w[k] * dn[(int64_t) k * C + c];
    }
    moe[c] = acc;
    const float y = conv1(moe, st, cw, nullptr, 1, C, scale, c);
    moe[c] = y;
    float f = ffn_in[c]; f += y; cur[c] = f;
}

// k::rmsnorm_k (kernels.cu) for up to 3 rows with their own x / w / y in one launch (1024 threads, the block size
// k::rmsnorm uses for ncols >= 1024; k::block_sum's tree)
struct rms3_args { const float * x[3]; const float * w[3]; float * y[3]; };
__global__ void __launch_bounds__(1024) rms3_k(const rms3_args a, int ncols, float eps) {
    __shared__ float sh[32];
    const float * xr = a.x[blockIdx.x]; const float * w = a.w[blockIdx.x]; float * yr = a.y[blockIdx.x];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) ss += xr[i] * xr[i];
    {   // k::block_sum
        ss = warp_sum(ss);
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        __syncthreads();
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        const int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        if (wid == 0) v = warp_sum(v);
        if (threadIdx.x == 0) sh[0] = v;
        __syncthreads();
        ss = sh[0];
    }
    const float sc = rsqrtf(ss / ncols + eps);
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) yr[i] = xr[i] * sc * (w ? w[i] : 1.0f);
}

// ffn_norm + router + routing, T = 1, one launch for three (k::rmsnorm, fast::float_gemv<float, 1> on the [NE][n] F32
// router, router_w_k). Grid (NE / NWB), 32 NWB threads, n = 256 * NPT <= 3072. Every block redoes rmsnorm_k's sum with
// its 1024-thread tree (thread t of 32 NWB plays threads t + 32 NWB s: each one's strided partial, the 32 warp sums,
// warp 0's sum of those), so every block has the same scale; block 0 stores h. Warp = router row. The last block to
// finish (atomic ticket, reset by it) runs router_w_k's code on the logits (read through L2).
template <int NPT, int NWB>
__global__ void __launch_bounds__(32 * NWB) rtr_k(const float * x, const float * nw, float * h, const float * W, float * logits,
                                                  const float * bias, float * probs, int32_t * sel, float * wsel, int NE, int K,
                                                  float wscale, float eps, unsigned * ticket, int32_t * grp0, int32_t * grp1,
                                                  int split) {
    constexpr int n = 256 * NPT, NT = 32 * NWB, S = 1024 / NT;
    __shared__ __align__(16) float hs[n];
    __shared__ float sh[32];
    __shared__ bool last;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int row = blockIdx.x * NWB + wp;
    static_assert(n % 128 == 0, "whole float4 steps");
    float4 wv[n / 128];   // the router row's loads go out first and overlap the norm
    {
        const float * r = W + (size_t) min(row, NE - 1) * n + 4 * lane;
#pragma unroll
        for (int i = 0; i < n / 128; i++) wv[i] = __ldg((const float4 *) (r + 128 * i));
    }
    {
        for (int i = threadIdx.x; i < n; i += NT) hs[i] = x[i];   // x staged once, the sums read shared memory
        __syncthreads();
#pragma unroll
        for (int s = 0; s < S; s++) {   // virtual thread threadIdx.x + NT s = lane of virtual warp wp + NWB s
            const int vt = threadIdx.x + NT * s;
            float ss = 0.0f;
            for (int i = vt; i < n; i += 1024) ss += hs[i] * hs[i];
            ss = warp_sum(ss);
            if (lane == 0) sh[wp + NWB * s] = ss;
        }
        __syncthreads();
        if (wp == 0) {
            float v = sh[lane];
            v = warp_sum(v);
            if (lane == 0) sh[0] = v;
        }
        __syncthreads();
        const float sc = rsqrtf(sh[0] / n + eps);
        for (int i = threadIdx.x; i < n; i += NT) {
            const float y = hs[i] * sc * nw[i];
            hs[i] = y;
            if (blockIdx.x == 0) h[i] = y;
        }
        __syncthreads();
    }
    if (row < NE) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < n / 128; i++) {   // float_gemv<float, 1, true>: k = 4 lane + 128 i
            const float4 xv = *((const float4 *) (hs + 4 * lane + 128 * i));
            s = fmaf(wv[i].x, xv.x, s); s = fmaf(wv[i].y, xv.y, s); s = fmaf(wv[i].z, xv.z, s); s = fmaf(wv[i].w, xv.w, s);
        }
        s = warp_sum(s);
        if (lane == 0) logits[row] = s;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last || wp != 0) return;
    __threadfence();
    {   // router_w_k, t = 0
        float pr[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int e = lane + 32 * i;
            pr[i] = 0.0f; b[i] = -INFINITY;
            if (e < NE) {
                pr[i] = 1.0f / (1.0f + expf(-__ldcg(logits + e)));
                probs[e] = pr[i];
                b[i] = pr[i] + (bias ? bias[e] : 0.0f);
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float bv = b[0]; int be = lane; float bp = pr[0];
#pragma unroll
            for (int i = 1; i < 4; i++) if (b[i] > bv) { bv = b[i]; be = lane + 32 * i; bp = pr[i]; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, bv, o);
                const int oe = __shfl_xor_sync(0xffffffff, be, o);
                const float op = __shfl_xor_sync(0xffffffff, bp, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bp = op; }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) if (be == lane + 32 * i) b[i] = -INFINITY;
            if (lane == 0) { sel[k] = be; wsel[k] = bp; }
            if (grp0 && lane == 0) sh[k] = __int_as_float(be);   // K <= 32
            sum += bp;
        }
        if (lane == 0)
            for (int k = 0; k < K; k++) wsel[k] = wsel[k] / (sum + 1e-20f) * wscale;
    }
    if (grp0) {   // group2_k's groups of these K pairs, [0, split) into grp0 and [split, NE) into grp1 (if given)
        __shared__ int32_t gs[1 + 32 * (1 + GMAX)];
        __shared__ int nus;
        __syncwarp();
        for (int part = 0; part < (grp1 ? 2 : 1); part++) {
            const int lo = part ? split : 0, hi = part ? NE : split;
            int32_t * grp = part ? grp1 : grp0;
            if (lane == 0) {   // group2_k thread 0
                int nu = 0;
                for (int p = 0; p < K; p++) {
                    const int e = __float_as_int(sh[p]);
                    if (e < lo || e >= hi) continue;
                    int u = 0;
                    while (u < nu && gs[1 + u * (1 + GMAX)] != e) u++;
                    int32_t * g = gs + 1 + u * (1 + GMAX);
                    if (u == nu) { g[0] = e; for (int i = 1; i <= GMAX; i++) g[i] = -1; nu++; }
                    int i = 1; while (g[i] >= 0) i++;
                    g[i] = p;
                }
                gs[0] = nu; nus = nu;
            }
            __syncwarp();
            const int ng = 1 + nus * (1 + GMAX);
            for (int i = lane; i < ng; i += 32) grp[i] = gs[i];
            __syncwarp();
        }
    }
    if (lane == 0) *ticket = 0u;
}

// ---- inkling2-mtp2: the T = 2..8 verify path (MTP verify batches) ----
// The T = 1 fused kernels with T rows. Each row is computed with exactly the f32 operation sequence of the T = 1 kernel
// it extends (cited per kernel; those equal the unfused T > 1 launches bit for bit, INK_OP_CHECK=1 compares the new
// kernels against the unfused launches), so a verify row has the bits of a T = 1 step at that position. What changes:
// weights are read once per launch for all T rows (dense: q8xT_k, rtrT_k, ctl_*T_k) or once per expert for all its routed
// rows (gmv_q5kT_k, gmv_q51T_k), and the ~45 launches of an unfused visit become the T = 1 visit's ~20.

// dec16 + chain16 = q8x_chunk_i2f split in two: the 16 int8 -> f32 conversions once (shared by the T columns), then
// per column the same chain s = fma(f, x, s) from +0 (byte order word 0 byte 0 first)
static __device__ __forceinline__ void dec16(const uint4 q, float (&f)[16]) {
    asm("{\n\t.reg .b32 t;\n\t"
#define QW(W, F0, F1, F2, F3) "cvt.rn.f32.s8 " F0 ", " W ";\n\t" "shr.b32 t, " W ", 8;\n\tcvt.rn.f32.s8 " F1 ", t;\n\t" \
        "shr.b32 t, " W ", 16;\n\tcvt.rn.f32.s8 " F2 ", t;\n\t" "shr.b32 t, " W ", 24;\n\tcvt.rn.f32.s8 " F3 ", t;\n\t"
        QW("%16", "%0", "%1", "%2", "%3") QW("%17", "%4", "%5", "%6", "%7") QW("%18", "%8", "%9", "%10", "%11")
        QW("%19", "%12", "%13", "%14", "%15")
#undef QW
        "}"
        : "=&f"(f[0]), "=&f"(f[1]), "=&f"(f[2]), "=&f"(f[3]), "=&f"(f[4]), "=&f"(f[5]), "=&f"(f[6]), "=&f"(f[7]), "=&f"(f[8]),
          "=&f"(f[9]), "=&f"(f[10]), "=&f"(f[11]), "=&f"(f[12]), "=&f"(f[13]), "=&f"(f[14]), "=&f"(f[15])
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
}
static __device__ __forceinline__ float chain16(const float (&f)[16], const float4 a, const float4 b, const float4 c, const float4 d) {
    float s;
    asm("{\n\t"
        "fma.rn.f32 %0, %1, %17, 0f00000000;\n\tfma.rn.f32 %0, %2, %18, %0;\n\tfma.rn.f32 %0, %3, %19, %0;\n\tfma.rn.f32 %0, %4, %20, %0;\n\t"
        "fma.rn.f32 %0, %5, %21, %0;\n\tfma.rn.f32 %0, %6, %22, %0;\n\tfma.rn.f32 %0, %7, %23, %0;\n\tfma.rn.f32 %0, %8, %24, %0;\n\t"
        "fma.rn.f32 %0, %9, %25, %0;\n\tfma.rn.f32 %0, %10, %26, %0;\n\tfma.rn.f32 %0, %11, %27, %0;\n\tfma.rn.f32 %0, %12, %28, %0;\n\t"
        "fma.rn.f32 %0, %13, %29, %0;\n\tfma.rn.f32 %0, %14, %30, %0;\n\tfma.rn.f32 %0, %15, %31, %0;\n\tfma.rn.f32 %0, %16, %32, %0;\n\t"
        "}"
        : "=&f"(s)
        : "f"(f[0]), "f"(f[1]), "f"(f[2]), "f"(f[3]), "f"(f[4]), "f"(f[5]), "f"(f[6]), "f"(f[7]), "f"(f[8]), "f"(f[9]),
          "f"(f[10]), "f"(f[11]), "f"(f[12]), "f"(f[13]), "f"(f[14]), "f"(f[15]),
          "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "f"(b.x), "f"(b.y), "f"(b.z), "f"(b.w),
          "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w), "f"(d.x), "f"(d.y), "f"(d.z), "f"(d.w));
    return s;
}

// q8x_k (I2F decode) with T = 2..8 columns: memory-bound. A block takes RW x 8 rows and a chunk of <= TC columns
// (ncc = ceil(T / TC) chunks; the chunk index runs fastest over blockIdx.x, so a row tile's other chunks re-read it from
// L2 while it is hot). Warp = RW rows, all their chunk loads in flight first (as q8x_k); the TC x columns staged in
// q8x_k's plane layout; per chunk the 16 weights are converted once, then per column q8x_k's chain, fma(d, s, acc) and
// its xor tree. TC and RW are small so code size, registers and shared memory stay near q8x_k's (occupancy).
template <int NB, int TC, int RW, bool MULTI>
__global__ void __launch_bounds__(256, 2) q8xT_k(const q8seg sg, int T, int ncc) {
    const char * __restrict__ W = sg.W[0]; const float * __restrict__ x = sg.x[0]; float * __restrict__ y = sg.y[0];
    int n_out = sg.n_out[0], bl = blockIdx.x;
    if constexpr (MULTI) {
        int s = 0;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k < sg.ns && (int) blockIdx.x >= sg.b0[k]) s = k;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k == s) { W = sg.W[k]; x = sg.x[k]; y = sg.y[k]; n_out = sg.n_out[k]; bl = blockIdx.x - sg.b0[k]; }
    }
    constexpr int NCH = 2 * NB, CPL = (NCH + 31) / 32, n_in = 32 * NB;
    constexpr size_t RB = 34 * NB;
    __shared__ float4 xs[TC][4 * NCH];
    const int lane = threadIdx.x & 31;
    const int cc = bl % ncc;
    bl /= ncc;
    const int row0 = (bl * 8 + (threadIdx.x >> 5)) * RW;
    uint4 q[RW][CPL]; uint32_t dh[RW][CPL];
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const char * r = W + (size_t) min(row0 + i, n_out - 1) * RB;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            const int c = lane + 32 * k;
            if (k < CPL - 1 || c < NCH) { q[i][k] = ldnc4(r + 16 * c); dh[i][k] = ldnc_u16(r + 32 * NB + 2 * (c >> 1)); }
        }
    }
    {
        const int t0 = cc * TC, nt = min(TC, T - t0);
        for (int j = 0; j < TC; j++) {
            const float4 * xg = (const float4 *) (x + (size_t) min(t0 + j, T - 1) * n_in);
            for (int i = threadIdx.x; i < 4 * NCH; i += 256) xs[j][(i & 3) * NCH + (i >> 2)] = __ldg(xg + i);
        }
        __syncthreads();
        float acc[RW][TC];
#pragma unroll
        for (int i = 0; i < RW; i++)
#pragma unroll
            for (int j = 0; j < TC; j++) acc[i][j] = 0.0f;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            const int c = lane + 32 * k;
            if (k < CPL - 1 || c < NCH) {
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    float f[16]; dec16(q[i][k], f);
                    const float d = h16f(dh[i][k]);
#pragma unroll
                    for (int j = 0; j < TC; j++)
                        acc[i][j] = fmaf(d, chain16(f, xs[j][c], xs[j][NCH + c], xs[j][2 * NCH + c], xs[j][3 * NCH + c]), acc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RW; i++)
#pragma unroll
            for (int j = 0; j < TC; j++) {
                const float v = warp_sum(acc[i][j]);
                if (j < nt && lane == 0 && row0 + i < n_out) y[(size_t) (t0 + j) * n_out + row0 + i] = v;
            }
    }
}

// rms3_k on T rows: block (j, t)
__global__ void __launch_bounds__(1024) rms3T_k(const rms3_args a, int ncols, float eps) {
    __shared__ float sh[32];
    const int64_t ro = (int64_t) blockIdx.y * ncols;
    const float * xr = a.x[blockIdx.x] + ro; const float * w = a.w[blockIdx.x]; float * yr = a.y[blockIdx.x] + ro;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) ss += xr[i] * xr[i];
    {
        ss = warp_sum(ss);
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        __syncthreads();
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        const int nw = (blockDim.x + 31) >> 5;
        float v = threadIdx.x < nw ? sh[threadIdx.x] : 0.0f;
        if (wid == 0) v = warp_sum(v);
        if (threadIdx.x == 0) sh[0] = v;
        __syncthreads();
        ss = sh[0];
    }
    const float sc = rsqrtf(ss / ncols + eps);
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) yr[i] = xr[i] * sc * (w ? w[i] : 1.0f);
}

// conv_k's per-channel loop over T rows (same expression, state in registers), optionally storing each input row into
// win (the MTP rollback window, [T][C]); returns nothing, writes y[t][c]
static __device__ __forceinline__ void convT(const float * x, float * st, const float * w, const float * dyn, int H, float * y,
                                             int T, int C, float scale, int c, float * win, int ys = -1) {
    float p0 = st[c * 3 + 0], p1 = st[c * 3 + 1], p2 = st[c * 3 + 2];
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const int h = dyn ? c / (C / H) : 0;
    for (int t = 0; t < T; t++) {
        const float xt = x[(int64_t) t * C + c];
        if (win) win[(int64_t) t * C + c] = xt;
        float o = p0 * w0 + p1 * w1 + p2 * w2 + xt * w3;
        if (dyn) {
            const float * d = dyn + (int64_t) t * H * 4 + h * 4;
            o += d[0] * xt + d[1] * p2 + d[2] * p1 + d[3] * p0;
        }
        y[(int64_t) t * (ys < 0 ? C : ys) + (ys < 0 ? c : (c % 128))] = (xt + o) * scale;
        p0 = p1; p1 = p2; p2 = xt;
    }
    st[c * 3 + 0] = p0; st[c * 3 + 1] = p1; st[c * 3 + 2] = p2;
}

// post_k with T rows: K head blocks (conv over T rows into shared memory, then clip_k per row), V head blocks (conv,
// then rmsnorm_k per row), clip_k on the T * H q and r rows, the sink rows on each of the T x rows. wk / wv: the
// rollback window rows of the K / V conv inputs (or null).
__global__ void __launch_bounds__(128) postT_k(post_args a, int T, float * wk, float * wv) {
    __shared__ float ys[8][128];
    __shared__ float sh[32];
    const int b = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int KD = a.nkv * 128;
    if (b < a.nkv) {
        const int c = b * 128 + threadIdx.x;
        convT(a.kb, a.st, a.kw, a.kdyn, a.nkv, &ys[0][0], T, KD, a.kvscale, c, wk, 128);
        __syncthreads();
        for (int t = wp; t < T; t += 4) {
            clip_row(ys[t], 128, nullptr, a.qc, nullptr, a.floor_, a.alpha, lane);
#pragma unroll
            for (int k = 0; k < 4; k++) a.k[(int64_t) t * KD + b * 128 + lane + 32 * k] = ys[t][lane + 32 * k];
        }
        return;
    }
    if (b < 2 * a.nkv) {
        const int c = (b - a.nkv) * 128 + threadIdx.x;
        convT(a.vb, a.st + KD * 3, a.vw, a.vdyn, a.nkv, &ys[0][0], T, KD, a.kvscale, c, wv, 128);
        for (int t = 0; t < T; t++) {
            const float y = ys[t][threadIdx.x];
            float ss = 0.0f;
            ss += y * y;
            ss = kblock_sum(ss, sh);
            const float s = rsqrtf(ss / 128 + a.eps);
            a.v[(int64_t) t * KD + c] = y * s * 1.0f;
        }
        return;
    }
    const int nb = (T * a.H + 3) / 4, rb = b - 2 * a.nkv;
    if (rb >= 2 * nb) {   // sink rows (float_gemv<float, 1, true> per x row)
        const int srow = (rb - 2 * nb) * 4 + wp;
        if (srow >= a.nsink) return;
        const float * wr = a.sw + (size_t) srow * a.sn;
        for (int t = 0; t < T; t++) {
            const float * sx = a.sx + (size_t) t * a.sn;
            float s = 0.0f;
#pragma unroll 6
            for (int k = 4 * lane; k < a.sn; k += 128) {
                const float4 wv4 = *((const float4 *) (wr + k));
                const float4 xv = *((const float4 *) (sx + k));
                s = fmaf(wv4.x, xv.x, s); s = fmaf(wv4.y, xv.y, s); s = fmaf(wv4.z, xv.z, s); s = fmaf(wv4.w, xv.w, s);
            }
            s = warp_sum(s);
            if (lane == 0) a.sy[(size_t) t * a.nsink + srow] = s;
        }
        return;
    }
    const int row = (rb % nb) * 4 + wp;   // row r of the T * H rows: token r / H, head r % H (clip_k)
    if (row >= T * a.H) return;
    const int hh = row % a.H, tt = row / a.H;
    const int32_t * pp = a.pos ? a.pos + tt : nullptr;
    if (rb < nb) clip_row(a.q + (int64_t) row * 128, 128, a.qs + (int64_t) hh * 128, a.qc, pp, a.floor_, a.alpha, lane);
    else clip_row(a.r + (int64_t) row * a.nrel, a.nrel, a.rs + (int64_t) hh * a.nrel, a.rc, pp, a.floor_, a.alpha, lane);
}

// attn_res_k with T rows (conv_k's loop in place on o, then the residual per row)
__global__ void attn_resT_k(float * o, float * st, const float * w, float scale, const float * cur, float * ffn_in, float * blk,
                            int C, int T, float * win) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    convT(o, st, w, nullptr, 1, o, T, C, scale, c, win);
    for (int t = 0; t < T; t++) {
        const int64_t i = (int64_t) t * C + c;
        const float y = o[i], cv = cur[i];
        if (blk) { blk[i] = cv; ffn_in[i] = y; }
        else { float f = cv; f += y; ffn_in[i] = f; }
    }
}

// moe_tail_k with T rows: combine2_k / combine_k per row, conv_k's loop on the combined rows, cur = ffn_in + y
__global__ void moe_tailT_k(const float * dn, const float * dr, const int32_t * sel, int split, const float * w, float * moe,
                            float * st, const float * cw, float scale, const float * ffn_in, float * cur, int K, int C, int T,
                            float * win) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int t = 0; t < T; t++) {
        float acc = 0.0f;
        if (dr) {
            for (int k = 0; k < K; k++) {
                const int64_t o = ((int64_t) t * K + k) * C + c;
                acc += w[t * K + k] * (sel[t * K + k] >= split ? dr[o] : dn[o]);
            }
        } else {
            for (int k = 0; k < K; k++) acc += w[t * K + k] * dn[((int64_t) t * K + k) * C + c];
        }
        moe[(int64_t) t * C + c] = acc;
    }
    convT(moe, st, cw, nullptr, 1, moe, T, C, scale, c, win);
    for (int t = 0; t < T; t++) {
        const int64_t i = (int64_t) t * C + c;
        float f = ffn_in[i]; f += moe[i]; cur[i] = f;
    }
}

// rtr_k with T rows: the router row's loads go out first and stay in registers; per row t the block redoes rtr_k's
// norm (same 1024-thread tree), block 0 stores h[t], warp = router row computes logits[t][row]. The last block runs
// router_w_k's code for every row (warp w takes rows w, w + NWB, ..) and then group2_k's grouping of all T * K pairs.
template <int NPT, int NWB>
__global__ void __launch_bounds__(32 * NWB) rtrT_k(const float * x, const float * nw, float * h, const float * W, float * logits,
                                                   const float * bias, float * probs, int32_t * sel, float * wsel, int NE, int K,
                                                   float wscale, float eps, unsigned * ticket, int32_t * grp0, int32_t * grp1,
                                                   int split, int T) {
    constexpr int n = 256 * NPT, NT = 32 * NWB, S = 1024 / NT;
    __shared__ __align__(16) float hs[2][n];   // two rows per pass (rtr_k's per-row arithmetic, half the block syncs)
    __shared__ float sh[2][32];
    __shared__ int32_t ids[64];
    __shared__ bool last;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int row = blockIdx.x * NWB + wp;
    float4 wv[n / 128];
    {
        const float * r = W + (size_t) min(row, NE - 1) * n + 4 * lane;
#pragma unroll
        for (int i = 0; i < n / 128; i++) wv[i] = __ldg((const float4 *) (r + 128 * i));
    }
    for (int t0 = 0; t0 < T; t0 += 2) {
        const int nr = min(2, T - t0);
        __syncthreads();
        for (int r = 0; r < nr; r++) {
            const float * xt = x + (int64_t) (t0 + r) * n;
            for (int i = threadIdx.x; i < n; i += NT) hs[r][i] = xt[i];
        }
        __syncthreads();
        for (int r = 0; r < nr; r++) {
#pragma unroll
            for (int s = 0; s < S; s++) {
                const int vt = threadIdx.x + NT * s;
                float ss = 0.0f;
                for (int i = vt; i < n; i += 1024) ss += hs[r][i] * hs[r][i];
                ss = warp_sum(ss);
                if (lane == 0) sh[r][wp + NWB * s] = ss;
            }
        }
        __syncthreads();
        for (int r = wp; r < nr; r += NWB) {
            float v = sh[r][lane];
            v = warp_sum(v);
            if (lane == 0) sh[r][0] = v;
        }
        __syncthreads();
        for (int r = 0; r < nr; r++) {
            const float sc = rsqrtf(sh[r][0] / n + eps);
            for (int i = threadIdx.x; i < n; i += NT) {
                const float y = hs[r][i] * sc * nw[i];
                hs[r][i] = y;
                if (blockIdx.x == 0) h[(int64_t) (t0 + r) * n + i] = y;
            }
        }
        __syncthreads();
        if (row < NE)
            for (int r = 0; r < nr; r++) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < n / 128; i++) {
                    const float4 xv = *((const float4 *) (hs[r] + 4 * lane + 128 * i));
                    s = fmaf(wv[i].x, xv.x, s); s = fmaf(wv[i].y, xv.y, s); s = fmaf(wv[i].z, xv.z, s); s = fmaf(wv[i].w, xv.w, s);
                }
                s = warp_sum(s);
                if (lane == 0) logits[(int64_t) (t0 + r) * NE + row] = s;
            }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = wp; t < T; t += NWB) {   // router_w_k, row t
        const float * lg = logits + (int64_t) t * NE;
        float pr[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int e = lane + 32 * i;
            pr[i] = 0.0f; b[i] = -INFINITY;
            if (e < NE) {
                pr[i] = 1.0f / (1.0f + expf(-__ldcg(lg + e)));
                probs[(int64_t) t * NE + e] = pr[i];
                b[i] = pr[i] + (bias ? bias[e] : 0.0f);
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            float bv = b[0]; int be = lane; float bp = pr[0];
#pragma unroll
            for (int i = 1; i < 4; i++) if (b[i] > bv) { bv = b[i]; be = lane + 32 * i; bp = pr[i]; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, bv, o);
                const int oe = __shfl_xor_sync(0xffffffff, be, o);
                const float op = __shfl_xor_sync(0xffffffff, bp, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bp = op; }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) if (be == lane + 32 * i) b[i] = -INFINITY;
            if (lane == 0) { sel[t * K + k] = be; wsel[t * K + k] = bp; ids[t * K + k] = be; }
            sum += bp;
        }
        if (lane == 0)
            for (int k = 0; k < K; k++) wsel[t * K + k] = wsel[t * K + k] / (sum + 1e-20f) * wscale;
    }
    __syncthreads();
    if (grp0 && wp == 0) {   // group2_k over the T * K pairs, [0, split) into grp0 and [split, NE) into grp1 (if given)
        __shared__ int32_t gs[1 + 64 * (1 + GMAX)];
        __shared__ int nus;
        const int npair = T * K;
        for (int part = 0; part < (grp1 ? 2 : 1); part++) {
            const int lo = part ? split : 0, hi = part ? NE : split;
            int32_t * grp = part ? grp1 : grp0;
            if (lane == 0) {
                int nu = 0;
                for (int p = 0; p < npair; p++) {
                    const int e = ids[p];
                    if (e < lo || e >= hi) continue;
                    int u = 0;
                    while (u < nu && gs[1 + u * (1 + GMAX)] != e) u++;
                    int32_t * g = gs + 1 + u * (1 + GMAX);
                    if (u == nu) { g[0] = e; for (int i = 1; i <= GMAX; i++) g[i] = -1; nu++; }
                    int i = 1; while (g[i] >= 0) i++;
                    g[i] = p;
                }
                gs[0] = nu; nus = nu;
            }
            __syncwarp();
            const int ng = 1 + nus * (1 + GMAX);
            for (int i = lane; i < ng; i += 32) grp[i] = gs[i];
            __syncwarp();
        }
    }
    if (threadIdx.x == 0) *ticket = 0u;
}

// control_n with T rows. ctl_downT_k: per pass of 2 rows, ctl_down_k's cat staging (block_sum per half) for each row,
// then warp = down row computes both rows' dots (ctl_down_k's float_gemv order). ctl_gfT_k: ctl_gf_k per row.
template <int NPT>
__global__ void __launch_bounds__(256) ctl_downT_k(const ctl_args ca, int n, int R, int T) {
    const int cy = blockIdx.y;
    const float * __restrict__ W = ca.Wd[cy];
    __shared__ float red[32];
    __shared__ __align__(16) float cat[2][2 * 256 * NPT];
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int t0 = 0; t0 < T; t0 += 2) {
        const int nt = min(2, T - t0);
        __syncthreads();
        for (int r = 0; r < nt; r++)
            for (int j = 0; j < 2; j++) {
                const float * a = (j ? ca.m[cy] : ca.x[cy]) + (int64_t) (t0 + r) * n + threadIdx.x;
                float v[NPT];
#pragma unroll
                for (int k = 0; k < NPT; k++) v[k] = a[256 * k];
                float ss = 0.0f;
#pragma unroll
                for (int k = 0; k < NPT; k++) ss += v[k] * v[k];
                ss = block_sum(ss, red);
                const float ri = rsqrtf(ss / n + 1e-6f);
                float * o = cat[r] + j * n + threadIdx.x;
#pragma unroll
                for (int k = 0; k < NPT; k++) o[256 * k] = v[k] * ri;
            }
        __syncthreads();
        if (row < R) {
            const float * wr = W + (size_t) row * 2 * n;
            for (int r = 0; r < nt; r++) {
                float s = 0.0f;
#pragma unroll 12
                for (int k = 4 * lane; k < 2 * 256 * NPT; k += 128) {
                    const float4 wv = *((const float4 *) (wr + k));
                    const float4 xv = *((const float4 *) (cat[r] + k));
                    s = fmaf(wv.x, xv.x, s); s = fmaf(wv.y, xv.y, s); s = fmaf(wv.z, xv.z, s); s = fmaf(wv.w, xv.w, s);
                }
                s = warp_sum(s);
                if (lane == 0) ca.hd[cy][(int64_t) (t0 + r) * R + row] = s;
            }
        }
    }
}
__global__ void __launch_bounds__(256) ctl_gfT_k(const ctl_args ca, int n, int R, int T) {
    const int cy = blockIdx.y;
    const float * __restrict__ Wg = ca.Wg[cy], * __restrict__ Wf = ca.Wf[cy];
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float * rg = Wg + (size_t) row * R, * rf = Wf + (size_t) row * R;
    for (int t = 0; t < T; t++) {
        const float * hd = ca.hd[cy] + (int64_t) t * R;
        float sg = 0.0f, sf = 0.0f;
        for (int k = 4 * lane; k < R; k += 128) {
            const float4 xv = *((const float4 *) (hd + k));
            const float4 wg = *((const float4 *) (rg + k)), wf = *((const float4 *) (rf + k));
            sg = fmaf(wg.x, xv.x, sg); sg = fmaf(wg.y, xv.y, sg); sg = fmaf(wg.z, xv.z, sg); sg = fmaf(wg.w, xv.w, sg);
            sf = fmaf(wf.x, xv.x, sf); sf = fmaf(wf.y, xv.y, sf); sf = fmaf(wf.z, xv.z, sf); sf = fmaf(wf.w, xv.w, sf);
        }
        sg = warp_sum(sg); sf = warp_sum(sf);
        if (lane == 0) {
            const int64_t i = (int64_t) t * n + row;
            const float xv = ca.x[cy][i];
            ca.y[cy][i] = (xv - tanhf(sf) * xv) + tanhf(sg) * ca.m[cy][i];
        }
    }
}

// q5_dot8 split in two: the 8 weights of a lane's block (once per row, shared by the pairs), then per pair the dot8
// chain e = w1*a.y, fma w0 a.x, w2 a.z, .., w7 c.w, acc + e (the same PTX ops in the same order)
static __device__ __forceinline__ void q5_w8(uint32_t vl, uint32_t vh, float d1, float n1, float d2, float n2, float (&w)[8]) {
    asm("{\n\t.reg .b32 t;\n\t.reg .f32 f;\n\t"
        "cvt.rn.f32.u8 f, %8;\n\tfma.rn.f32 %0, %10, f, %11;\n\t"
        "shr.b32 t, %8, 8;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %1, %10, f, %11;\n\t"
        "shr.b32 t, %8, 16;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %2, %10, f, %11;\n\t"
        "shr.b32 t, %8, 24;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %3, %10, f, %11;\n\t"
        "cvt.rn.f32.u8 f, %9;\n\tfma.rn.f32 %4, %12, f, %13;\n\t"
        "shr.b32 t, %9, 8;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %5, %12, f, %13;\n\t"
        "shr.b32 t, %9, 16;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %6, %12, f, %13;\n\t"
        "shr.b32 t, %9, 24;\n\tcvt.rn.f32.u8 f, t;\n\tfma.rn.f32 %7, %12, f, %13;\n\t"
        "}"
        : "=&f"(w[0]), "=&f"(w[1]), "=&f"(w[2]), "=&f"(w[3]), "=&f"(w[4]), "=&f"(w[5]), "=&f"(w[6]), "=&f"(w[7])
        : "r"(vl), "r"(vh), "f"(d1), "f"(n1), "f"(d2), "f"(n2));
}
static __device__ __forceinline__ float dot8w(const float (&w)[8], const float4 a, const float4 c, float acc) {
    float r;
    asm("{\n\t.reg .f32 e;\n\t"
        "mul.rn.f32 e, %2, %10;\n\t"
        "fma.rn.f32 e, %1, %9, e;\n\tfma.rn.f32 e, %3, %11, e;\n\tfma.rn.f32 e, %4, %12, e;\n\t"
        "fma.rn.f32 e, %5, %13, e;\n\tfma.rn.f32 e, %6, %14, e;\n\tfma.rn.f32 e, %7, %15, e;\n\tfma.rn.f32 e, %8, %16, e;\n\t"
        "add.rn.f32 %0, %17, e;\n\t"
        "}"
        : "=f"(r)
        : "f"(w[0]), "f"(w[1]), "f"(w[2]), "f"(w[3]), "f"(w[4]), "f"(w[5]), "f"(w[6]), "f"(w[7]),
          "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w), "f"(acc));
    return r;
}

// gate_up (q5kp), the expert's routed pairs (<= GMAX) in one block row: gmv_q5k2_k<SITU, XG> (warp = gate row f and up
// row F + f, its loads, scale combos in shared memory, x through L1) with the 2 x 8 weights of a block converted once and
// the dot8 chain run per pair; SITU fused per pair. Memory-bound: the expert's 2 rows per warp are read once for all
// its pairs (the T > 1 kernel gmv_q5kp_k does the same, but issue-bound: rolled 8-pair addressing, per-weight
// re-decode inside the pair loop).
// v2: a block takes a chunk of <= PB of the expert's pairs (nck = ceil(T / PB) chunks, chunk index fastest over
// blockIdx.x: the other chunks of a row tile re-read it from L2); PB small keeps code size and registers near
// gmv_q5k2_k's (the 8-pair unroll was 7122 SASS ops, instruction-cache bound like gmv_q5kp_k's 5106).
template <int NB, int PB, int MINB>
__global__ void __launch_bounds__(256, MINB) gmv_q5kT_k(const char * W, size_t ebytes, int F, const int32_t * grp,
                                                       const float * x, float * y, float * act, float beta, float lb, int K,
                                                       int nck, int sel = 0) {
    static_assert(8 * NB <= 96, "three scale combos per lane");
    const int nu = grp[0];
    for (int u = blockIdx.y; u < nu; u += gridDim.y) {
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int i0 = (blockIdx.x % nck) * PB, ft = blockIdx.x / nck;
    if (i0 >= GMAX || g[1 + i0] < 0) continue;
    if ((sel == 1 && g[2] >= 0) || (sel == 2 && g[2] < 0)) continue;   // hybrid: single-pair / multi-pair groups only
    if (u != (int) blockIdx.y) __syncwarp();   // sd reuse by the next group (this warp's slice only)
    const int e = g[0];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int f = min((int) (ft * 8 + wp), F - 1);
    const char * we = W + ebytes * e;
    const uint32_t * wr0 = (const uint32_t *) (we + (size_t) f * NB * 176);
    const uint32_t * wr1 = (const uint32_t *) (we + (size_t) (F + f) * NB * 176);
    constexpr int NQ = (NB * 8 + 31) / 32, n_in = NB * 256;
    uint32_t qs0[NB], qs1[NB], hq0[NQ], hq1[NQ], hd[3][4];
#pragma unroll
    for (int b = 0; b < NB; b++) { qs0[b] = ldnc32(wr0 + NB * 12 + b * 32 + lane); qs1[b] = ldnc32(wr1 + NB * 12 + b * 32 + lane); }
#pragma unroll
    for (int i = 0; i < NQ; i++) {
        const int o = i * 32 + lane;
        hq0[i] = o < NB * 8 ? ldnc32(wr0 + NB * 4 + o) : 0u;
        hq1[i] = o < NB * 8 ? ldnc32(wr1 + NB * 4 + o) : 0u;
    }
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int c = lane + 32 * r, row = c >= 4 * NB, cb = (c - 4 * NB * row) >> 2;
        const uint32_t * wr = row ? wr1 : wr0;
#pragma unroll
        for (int k = 0; k < 4; k++) hd[r][k] = c < 8 * NB ? ldnc32(wr + 4 * cb + k) : 0u;
    }
    int pr[PB], xrow[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) { pr[i] = i0 + i < GMAX ? g[1 + i0 + i] : -1; xrow[i] = (pr[i] >= 0 ? pr[i] : g[1 + i0]) / K; }
    __shared__ float4 sd[8][8 * NB];
#pragma unroll
    for (int r = 0; r < 3; r++) {   // gmv_q5k2_k's scale-combo decode
        const int c = lane + 32 * r;
        const int cj = c & 3, sh = 16 * (cj & 1);
        const uint32_t S0 = hd[r][1], S1 = hd[r][2], S2 = hd[r][3];
        const float2 dm = h2f2(hd[r][0]);
        const bool lo = cj < 2;
        const uint32_t As = lo ? S0 : S2, Am = lo ? S1 : S2;
        const int wd = lo ? 6 : 4, ps = sh, pm = lo ? sh : sh + 4;
        const uint32_t hs = lo ? 0u : S0, hm = lo ? 0u : S1;
        uint32_t v[4];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            uint32_t a, bh;
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(As), "r"(ps + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hs), "r"(sh + 6 + 8 * k));
            v[2 * k] = a + (bh << 4);
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(Am), "r"(pm + 8 * k), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hm), "r"(sh + 6 + 8 * k));
            v[2 * k + 1] = a + (bh << 4);
        }
        const int sc1 = (int) v[0], m1 = (int) v[1], sc2 = (int) v[2], m2 = (int) v[3];
        if (c < 8 * NB) sd[wp][c] = make_float4(dm.x * sc1, -(dm.y * m1), dm.x * sc2, -(dm.y * m2));
    }
    __syncwarp();
    const int j = lane >> 3, q = lane & 7;
    const uint32_t sl = (4u - 2u * j) & 31u, shh = (3u - 2u * j) & 31u;
    const float4 * sw = sd[wp];
    float acc0[PB], acc1[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int xo = b * 256 + 64 * j + 4 * q;
        float w0[8], w1[8];
        {
            const uint32_t QH = __shfl_sync(0xffffffff, hq0[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * b + j];
            uint32_t vl, vh; q5_vals(qs0[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            q5_w8(vl, vh, s.x, s.y, s.z, s.w, w0);
        }
        {
            const uint32_t QH = __shfl_sync(0xffffffff, hq1[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * NB + 4 * b + j];
            uint32_t vl, vh; q5_vals(qs1[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            q5_w8(vl, vh, s.x, s.y, s.z, s.w, w1);
        }
#pragma unroll
        for (int i = 0; i < PB; i++) {
            const float * xr = x + (int64_t) xrow[i] * n_in + xo;
            const float4 xa = __ldg((const float4 *) xr), xc = __ldg((const float4 *) (xr + 32));
            acc0[i] = dot8w(w0, xa, xc, acc0[i]);
            acc1[i] = dot8w(w1, xa, xc, acc1[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < PB; i++) {
        const float a0 = warp_sum(acc0[i]), a1 = warp_sum(acc1[i]);
        if (pr[i] >= 0) {
            if (lane == 0 && ft * 8 + wp < F) {
                y[(int64_t) pr[i] * 2 * F + f] = a0; y[(int64_t) pr[i] * 2 * F + F + f] = a1;
                act[(int64_t) pr[i] * F + f] = situ_f(a0, a1, beta, lb);
            }
        }
    }
    }
}

// down (Q5_1, q51_perm_qh order), the expert's routed pairs in one block row: gmv_q512_k (warp = RW rows, all their
// block words loaded first) with each block's 8 weights per row converted once and the dot8 chain run per pair (each
// pair has its own x row: its SITU output). Memory-bound like gmv_q5kT_k.
template <int NBK, int RW, int PB>
__global__ void __launch_bounds__(256) gmv_q51T_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                  const float * x, float * y, int nck, int sel = 0) {
    constexpr int CPL = (NBK + 7) / 8;
    const int nu = grp[0];
    for (int u = blockIdx.y; u < nu; u += gridDim.y) {
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int i0 = (blockIdx.x % nck) * PB, rt = blockIdx.x / nck;
    if (i0 >= GMAX || g[1 + i0] < 0) continue;
    if ((sel == 1 && g[2] >= 0) || (sel == 2 && g[2] < 0)) continue;
    const int e = g[0];
    const int lane = threadIdx.x & 31, r0 = (rt * 8 + (threadIdx.x >> 5)) * RW;
    const char * we = W + ebytes * e;
    const int bi = lane >> 2, q = lane & 3;
    uint32_t dm[RW][CPL], qh[RW][CPL], qs[RW][CPL];
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const char * wr = we + (size_t) min(r0 + i, n_out - 1) * NBK * 24 + bi * 24;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            if (k < CPL - 1 || bi + 8 * k < NBK) {
                dm[i][k] = ldnc32(wr + 192 * k); qh[i][k] = ldnc32(wr + 192 * k + 4); qs[i][k] = ldnc32(wr + 192 * k + 8 + 4 * q);
            }
        }
    }
    int pr[PB], prc[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) { pr[i] = i0 + i < GMAX ? g[1 + i0 + i] : -1; prc[i] = pr[i] >= 0 ? pr[i] : g[1 + i0]; }
    const uint32_t sl = (4u - 2u * q) & 31u, shh = (3u - 2u * q) & 31u;
    float acc[RW][PB];
#pragma unroll
    for (int i = 0; i < RW; i++)
#pragma unroll
        for (int p = 0; p < PB; p++) acc[i][p] = 0.0f;
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        if (k < CPL - 1 || bi + 8 * k < NBK) {
            float w[RW][8];
#pragma unroll
            for (int i = 0; i < RW; i++) {
                uint32_t vl, vh;
                const float2 d = h2f2(dm[i][k]);
                q5_vals(qs[i][k], rotl32(qh[i][k], sl), rotl32(qh[i][k], shh), vl, vh);
                q5_w8(vl, vh, d.x, d.y, d.x, d.y, w[i]);
            }
#pragma unroll
            for (int p = 0; p < PB; p++) {
                const float * xr = x + (int64_t) prc[p] * n_in + bi * 32 + 4 * q + 256 * k;
                const float4 xa = __ldg((const float4 *) xr), xc = __ldg((const float4 *) (xr + 16));
#pragma unroll
                for (int i = 0; i < RW; i++) acc[i][p] = dot8w(w[i], xa, xc, acc[i][p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PB; p++) {
#pragma unroll
        for (int i = 0; i < RW; i++) {
            const float v = warp_sum(acc[i][p]);
            if (pr[p] >= 0 && lane == 0 && r0 + i < n_out) y[(int64_t) pr[p] * n_out + r0 + i] = v;
        }
    }
    }
}

// ---- v3: software-pipelined weight streaming for the verify kernels ----
// The T = 1 kernels and the v2 T kernels are latency-bound per block: a block loads its rows, waits, computes, exits
// (gmv_q5k2_k streams at ~275 GB/s of the P100's ~550). Here a warp walks NR row tiles and the loads of tile j + 1 are
// in flight while tile j is computed (ping-pong register sets, loop unrolled by 2 only to keep the code small). Per row
// the arithmetic is the v2 kernels' (= the T = 1 kernels'), so the same bits.

// gate_up (q5kp): the loads of one warp row pair (gate row f, up row F + f), as gmv_q5k2_k
template <int NB>
struct q5kr { uint32_t qs0[NB], qs1[NB], hq0[(NB * 8 + 31) / 32], hq1[(NB * 8 + 31) / 32], hd[3][4]; };
template <int NB>
static __device__ __forceinline__ void q5k_load(q5kr<NB> & r, const char * we, int F, int f, int lane) {
    constexpr int NQ = (NB * 8 + 31) / 32;
    const uint32_t * wr0 = (const uint32_t *) (we + (size_t) f * NB * 176);
    const uint32_t * wr1 = (const uint32_t *) (we + (size_t) (F + f) * NB * 176);
#pragma unroll
    for (int b = 0; b < NB; b++) { r.qs0[b] = ldnc32(wr0 + NB * 12 + b * 32 + lane); r.qs1[b] = ldnc32(wr1 + NB * 12 + b * 32 + lane); }
#pragma unroll
    for (int i = 0; i < NQ; i++) {
        const int o = i * 32 + lane;
        r.hq0[i] = o < NB * 8 ? ldnc32(wr0 + NB * 4 + o) : 0u;
        r.hq1[i] = o < NB * 8 ? ldnc32(wr1 + NB * 4 + o) : 0u;
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int c = lane + 32 * k, row = c >= 4 * NB, cb = (c - 4 * NB * row) >> 2;
        const uint32_t * wr = row ? wr1 : wr0;
#pragma unroll
        for (int q = 0; q < 4; q++) r.hd[k][q] = c < 8 * NB ? ldnc32(wr + 4 * cb + q) : 0u;
    }
}
// the v2 kernel's body for one row pair: scale combos into sd (this warp's slice), then per pair the dot8 chains,
// warp sums, y / act (SITU) of the pairs
template <int NB, int PB>
static __device__ __forceinline__ void q5k_row(const q5kr<NB> & r, float4 * sw, int lane, const float * x, const int (&pr)[PB],
                                               int K, int F, int f, bool fok, float * y, float * act, float beta, float lb) {
    constexpr int n_in = NB * 256;
    __syncwarp();   // the previous row's reads of sw are done
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int c = lane + 32 * k;
        const int cj = c & 3, sh = 16 * (cj & 1);
        const uint32_t S0 = r.hd[k][1], S1 = r.hd[k][2], S2 = r.hd[k][3];
        const float2 dm = h2f2(r.hd[k][0]);
        const bool lo = cj < 2;
        const uint32_t As = lo ? S0 : S2, Am = lo ? S1 : S2;
        const int wd = lo ? 6 : 4, ps = sh, pm = lo ? sh : sh + 4;
        const uint32_t hs = lo ? 0u : S0, hm = lo ? 0u : S1;
        uint32_t v[4];
#pragma unroll
        for (int q = 0; q < 2; q++) {
            uint32_t a, bh;
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(As), "r"(ps + 8 * q), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hs), "r"(sh + 6 + 8 * q));
            v[2 * q] = a + (bh << 4);
            asm("bfe.u32 %0, %1, %2, %3;" : "=r"(a) : "r"(Am), "r"(pm + 8 * q), "r"(wd));
            asm("bfe.u32 %0, %1, %2, 2;" : "=r"(bh) : "r"(hm), "r"(sh + 6 + 8 * q));
            v[2 * q + 1] = a + (bh << 4);
        }
        const int sc1 = (int) v[0], m1 = (int) v[1], sc2 = (int) v[2], m2 = (int) v[3];
        if (c < 8 * NB) sw[c] = make_float4(dm.x * sc1, -(dm.y * m1), dm.x * sc2, -(dm.y * m2));
    }
    __syncwarp();
    const int j = lane >> 3, q = lane & 7;
    const uint32_t sl = (4u - 2u * j) & 31u, shh = (3u - 2u * j) & 31u;
    float acc0[PB], acc1[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        const int xo = b * 256 + 64 * j + 4 * q;
        float w0[8], w1[8];
        {
            const uint32_t QH = __shfl_sync(0xffffffff, r.hq0[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * b + j];
            uint32_t vl, vh; q5_vals(r.qs0[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            q5_w8(vl, vh, s.x, s.y, s.z, s.w, w0);
        }
        {
            const uint32_t QH = __shfl_sync(0xffffffff, r.hq1[(8 * b) / 32], (8 * b) % 32 + q);
            const float4 s = sw[4 * NB + 4 * b + j];
            uint32_t vl, vh; q5_vals(r.qs1[b], rotl32(QH, sl), rotl32(QH, shh), vl, vh);
            q5_w8(vl, vh, s.x, s.y, s.z, s.w, w1);
        }
#pragma unroll
        for (int i = 0; i < PB; i++) {
            if (pr[i] >= 0) {
                const float * xr = x + (int64_t) (pr[i] / K) * n_in + xo;
                const float4 xa = __ldg((const float4 *) xr), xc = __ldg((const float4 *) (xr + 32));
                acc0[i] = dot8w(w0, xa, xc, acc0[i]);
                acc1[i] = dot8w(w1, xa, xc, acc1[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < PB; i++) {
        if (pr[i] >= 0) {
            const float a0 = warp_sum(acc0[i]), a1 = warp_sum(acc1[i]);
            if (lane == 0 && fok) {
                y[(int64_t) pr[i] * 2 * F + f] = a0; y[(int64_t) pr[i] * 2 * F + F + f] = a1;
                act[(int64_t) pr[i] * F + f] = situ_f(a0, a1, beta, lb);
            }
        }
    }
}
// grid ((F / 8 / NR) * nck, pairs): block = 8 warps x NR row tiles (rows (tile * NR + j) * 8 + warp) of one expert,
// <= PB of its pairs (chunk index fastest over blockIdx.x)
template <int NB, int PB, int NR>
__global__ void __launch_bounds__(256, 2) gmv_q5kP_k(const char * W, size_t ebytes, int F, const int32_t * grp,
                                                     const float * x, float * y, float * act, float beta, float lb, int K,
                                                     int nck) {
    static_assert(NR % 2 == 0, "ping-pong pairs of row tiles");
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int i0 = (blockIdx.x % nck) * PB, ft = blockIdx.x / nck;
    if (i0 >= GMAX || g[1 + i0] < 0) return;
    const char * we = W + ebytes * g[0];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int pr[PB], xrow[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) { pr[i] = i0 + i < GMAX ? g[1 + i0 + i] : -1; xrow[i] = (pr[i] >= 0 ? pr[i] : g[1 + i0]) / K; }
    __shared__ float4 sd[8][8 * NB];
    auto frow = [&](int jj) { return (ft * NR + jj) * 8 + wp; };
    q5kr<NB> ra, rb;
    q5k_load(ra, we, F, min(frow(0), F - 1), lane);
#pragma unroll 1
    for (int jj = 0; jj < NR; jj += 2) {
        const int fa = frow(jj), fb = frow(jj + 1);
        q5k_load(rb, we, F, min(fb, F - 1), lane);
        q5k_row<NB, PB>(ra, sd[wp], lane, x, pr, K, F, min(fa, F - 1), fa < F, y, act, beta, lb);
        if (jj + 2 < NR) q5k_load(ra, we, F, min(frow(jj + 2), F - 1), lane);
        q5k_row<NB, PB>(rb, sd[wp], lane, x, pr, K, F, min(fb, F - 1), fb < F, y, act, beta, lb);
    }
}

// down (Q5_1, q51_perm_qh): the RW rows' block words of one warp, as gmv_q512_k
template <int NBK, int RW>
struct q51r { uint32_t dm[RW][(NBK + 7) / 8], qh[RW][(NBK + 7) / 8], qs[RW][(NBK + 7) / 8]; };
template <int NBK, int RW>
static __device__ __forceinline__ void q51_load(q51r<NBK, RW> & r, const char * we, int n_out, int r0, int lane) {
    constexpr int CPL = (NBK + 7) / 8;
    const int bi = lane >> 2, q = lane & 3;
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const char * wr = we + (size_t) min(r0 + i, n_out - 1) * NBK * 24 + bi * 24;
#pragma unroll
        for (int k = 0; k < CPL; k++)
            if (k < CPL - 1 || bi + 8 * k < NBK) {
                r.dm[i][k] = ldnc32(wr + 192 * k); r.qh[i][k] = ldnc32(wr + 192 * k + 4); r.qs[i][k] = ldnc32(wr + 192 * k + 8 + 4 * q);
            }
    }
}
template <int NBK, int RW, int PB>
static __device__ __forceinline__ void q51_row(const q51r<NBK, RW> & r, int lane, const float * x, const int (&pr)[PB], int n_in,
                                               int n_out, int r0, float * y) {
    constexpr int CPL = (NBK + 7) / 8;
    const int bi = lane >> 2, q = lane & 3;
    const uint32_t sl = (4u - 2u * q) & 31u, shh = (3u - 2u * q) & 31u;
    float acc[RW][PB];
#pragma unroll
    for (int i = 0; i < RW; i++)
#pragma unroll
        for (int p = 0; p < PB; p++) acc[i][p] = 0.0f;
#pragma unroll
    for (int k = 0; k < CPL; k++) {
        if (k < CPL - 1 || bi + 8 * k < NBK) {
            float w[RW][8];
#pragma unroll
            for (int i = 0; i < RW; i++) {
                uint32_t vl, vh;
                const float2 d = h2f2(r.dm[i][k]);
                q5_vals(r.qs[i][k], rotl32(r.qh[i][k], sl), rotl32(r.qh[i][k], shh), vl, vh);
                q5_w8(vl, vh, d.x, d.y, d.x, d.y, w[i]);
            }
#pragma unroll
            for (int p = 0; p < PB; p++) {
                if (pr[p] >= 0) {
                    const float * xr = x + (int64_t) pr[p] * n_in + bi * 32 + 4 * q + 256 * k;
                    const float4 xa = __ldg((const float4 *) xr), xc = __ldg((const float4 *) (xr + 16));
#pragma unroll
                    for (int i = 0; i < RW; i++) acc[i][p] = dot8w(w[i], xa, xc, acc[i][p]);
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PB; p++) {
        if (pr[p] >= 0) {
#pragma unroll
            for (int i = 0; i < RW; i++) {
                const float v = warp_sum(acc[i][p]);
                if (lane == 0 && r0 + i < n_out) y[(int64_t) pr[p] * n_out + r0 + i] = v;
            }
        }
    }
}
// grid ((n_out / (8 RW NR)) * nck, pairs): warp = RW rows of each of NR row tiles
template <int NBK, int RW, int PB, int NR>
__global__ void __launch_bounds__(256, 2) gmv_q51P_k(const char * W, size_t ebytes, int n_in, int n_out, const int32_t * grp,
                                                     const float * x, float * y, int nck) {
    static_assert(NR % 2 == 0, "ping-pong pairs of row tiles");
    const int u = blockIdx.y;
    if (u >= grp[0]) return;
    const int32_t * g = grp + 1 + u * (1 + GMAX);
    const int i0 = (blockIdx.x % nck) * PB, rt = blockIdx.x / nck;
    if (i0 >= GMAX || g[1 + i0] < 0) return;
    const char * we = W + ebytes * g[0];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int pr[PB];
#pragma unroll
    for (int i = 0; i < PB; i++) pr[i] = i0 + i < GMAX ? g[1 + i0 + i] : -1;
    auto r0f = [&](int jj) { return ((rt * NR + jj) * 8 + wp) * RW; };
    q51r<NBK, RW> ra, rb;
    q51_load(ra, we, n_out, r0f(0), lane);
#pragma unroll 1
    for (int jj = 0; jj < NR; jj += 2) {
        q51_load(rb, we, n_out, r0f(jj + 1), lane);
        q51_row<NBK, RW, PB>(ra, lane, x, pr, n_in, n_out, r0f(jj), y);
        if (jj + 2 < NR) q51_load(ra, we, n_out, r0f(jj + 2), lane);
        q51_row<NBK, RW, PB>(rb, lane, x, pr, n_in, n_out, r0f(jj + 1), y);
    }
}

// dense: q8xT_k with NR row tiles per warp (ping-pong loads) and the block's <= TC x columns staged once for all of them
template <int NB, int TC, int NR, bool MULTI>
__global__ void __launch_bounds__(256, 2) q8xP_k(const q8seg sg, int T, int ncc) {
    static_assert(NR % 2 == 0, "ping-pong pairs of row tiles");
    const char * __restrict__ W = sg.W[0]; const float * __restrict__ x = sg.x[0]; float * __restrict__ y = sg.y[0];
    int n_out = sg.n_out[0], bl = blockIdx.x;
    if constexpr (MULTI) {
        int s = 0;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k < sg.ns && (int) blockIdx.x >= sg.b0[k]) s = k;
#pragma unroll
        for (int k = 1; k < 6; k++) if (k == s) { W = sg.W[k]; x = sg.x[k]; y = sg.y[k]; n_out = sg.n_out[k]; bl = blockIdx.x - sg.b0[k]; }
    }
    constexpr int NCH = 2 * NB, CPL = (NCH + 31) / 32, n_in = 32 * NB;
    constexpr size_t RB = 34 * NB;
    __shared__ float4 xs[TC][4 * NCH];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int cc = bl % ncc;
    bl /= ncc;
    auto rowf = [&](int jj) { return (bl * NR + jj) * 8 + wp; };
    uint4 qa[CPL], qb[CPL]; uint32_t da[CPL], db[CPL];
    auto ld = [&](uint4 (&q)[CPL], uint32_t (&dh)[CPL], int row) {
        const char * r = W + (size_t) min(row, n_out - 1) * RB;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            const int c = lane + 32 * k;
            if (k < CPL - 1 || c < NCH) { q[k] = ldnc4(r + 16 * c); dh[k] = ldnc_u16(r + 32 * NB + 2 * (c >> 1)); }
        }
    };
    ld(qa, da, rowf(0));
    const int t0 = cc * TC, nt = min(TC, T - t0);
    for (int j = 0; j < nt; j++) {
        const float4 * xg = (const float4 *) (x + (size_t) (t0 + j) * n_in);
        for (int i = threadIdx.x; i < 4 * NCH; i += 256) xs[j][(i & 3) * NCH + (i >> 2)] = __ldg(xg + i);
    }
    __syncthreads();
    auto rowc = [&](const uint4 (&q)[CPL], const uint32_t (&dh)[CPL], int row) {
        float acc[TC];
#pragma unroll
        for (int j = 0; j < TC; j++) acc[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < CPL; k++) {
            const int c = lane + 32 * k;
            if (k < CPL - 1 || c < NCH) {
                float f[16]; dec16(q[k], f);
                const float d = h16f(dh[k]);
#pragma unroll
                for (int j = 0; j < TC; j++)
                    if (j < nt) acc[j] = fmaf(d, chain16(f, xs[j][c], xs[j][NCH + c], xs[j][2 * NCH + c], xs[j][3 * NCH + c]), acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < TC; j++)
            if (j < nt) {
                const float v = warp_sum(acc[j]);
                if (lane == 0 && row < n_out) y[(size_t) (t0 + j) * n_out + row] = v;
            }
    };
#pragma unroll 1
    for (int jj = 0; jj < NR; jj += 2) {
        ld(qb, db, rowf(jj + 1));
        rowc(qa, da, rowf(jj));
        if (jj + 2 < NR) ld(qa, da, rowf(jj + 2));
        rowc(qb, db, rowf(jj + 1));
    }
}

// KV write at the device positions (graph-safe: no host pos0): kc[pos[t]] = k[t]
__global__ void kv_put_k(const float * k, const float * v, float * kc, float * vc, const int32_t * pos, int KD) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KD) return;
    const int64_t o = (int64_t) pos[t] * KD + i;
    kc[o] = k[(int64_t) t * KD + i]; vc[o] = v[(int64_t) t * KD + i];
}

} // namespace inkk

// ---------------------------------------------------------------------------------------------------------------------

struct q8_0_blk { uint16_t d; int8_t qs[32]; };   // GGUF Q8_0 block (34 bytes)
static_assert(sizeof(q8_0_blk) == 34, "q8_0 block");
static float h2f(uint16_t h) { __half_raw r; r.x = h; return __half2float(__half(r)); }

float * ink_model::upload_f32(const std::string & name, int64_t expect) {
    const gguf_tensor * t = g_.find(name);
    if (!t) throw std::runtime_error("ink: missing tensor " + name);
    if (t->type != 0) throw std::runtime_error("ink: tensor " + name + " is not F32");
    if (expect >= 0 && t->nelements() != expect)
        throw std::runtime_error("ink: tensor " + name + " has " + std::to_string(t->nelements()) + " elements, want " + std::to_string(expect));
    float * d = nullptr;
    CK(cudaMalloc(&d, t->nbytes)); allocs_.push_back(d);
    CK(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
    return d;
}

fast::packed_weight ink_model::upload_mat(const std::string & name, int64_t n_in, int64_t n_out) {
    const gguf_tensor * t = g_.find(name);
    if (!t) throw std::runtime_error("ink: missing tensor " + name);
    if (t->ne[0] != n_in || t->nelements() != n_in * n_out) throw std::runtime_error("ink: shape of " + name);
    void * d = nullptr;
    CK(cudaMalloc(&d, t->nbytes)); allocs_.push_back(d);
    CK(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
    fast::packed_weight w = fast::pack_weight(t->type, d, n_in, n_out, s_);
    if (!w.data || !w.bytes) throw std::runtime_error("ink: no matvec for " + name);
    return w;
}

// op checks (INK_OP_CHECK=1, eager, syncs): run the unfused kernel into scratch and compare bit for bit
void ink_model::op_cmp(int id, const float * a, const float * b, size_t n, cudaStream_t ss) {
    std::vector<float> ha(n), hb(n);
    CK(cudaMemcpyAsync(ha.data(), a, n * 4, cudaMemcpyDeviceToHost, ss));
    CK(cudaMemcpyAsync(hb.data(), b, n * 4, cudaMemcpyDeviceToHost, ss));
    CK(cudaStreamSynchronize(ss));
    op_checks_[id]++;
    if (memcmp(ha.data(), hb.data(), n * 4)) op_mismatch_[id]++;
}

// compare only the rows of the pairs whose expert is in [lo, hi) (the rows this device owns)
void ink_model::op_cmp_rows(int id, const float * a, const float * b, int rowlen, const int32_t * sel, int npair, int lo,
                            int hi, cudaStream_t ss) {
    const size_t n = (size_t) npair * rowlen;
    std::vector<float> ha(n), hb(n); std::vector<int32_t> hs(npair);
    CK(cudaMemcpyAsync(ha.data(), a, n * 4, cudaMemcpyDeviceToHost, ss));
    CK(cudaMemcpyAsync(hb.data(), b, n * 4, cudaMemcpyDeviceToHost, ss));
    CK(cudaMemcpyAsync(hs.data(), sel, npair * 4, cudaMemcpyDeviceToHost, ss));
    CK(cudaStreamSynchronize(ss));
    op_checks_[id]++;
    for (int p = 0; p < npair; p++)
        if (hs[p] >= lo && hs[p] < hi && memcmp(&ha[(size_t) p * rowlen], &hb[(size_t) p * rowlen], (size_t) rowlen * 4)) {
            op_mismatch_[id]++; break;
        }
}

// INK_OP_CHECK scratch for the fusion checks (device 0): floats [off, off + n) of a 4M-float arena
float * ink_model::ock(size_t off, size_t n) {
    if (!ock_) { CK(cudaMalloc(&ock_, (size_t) 4 << 22)); }
    if (off + n > ((size_t) 1 << 22)) throw std::runtime_error("ink: op check scratch");
    return ock_ + off;
}

float * ink_model::chk_buf(size_t n) {
    if (n > chk_n_) {
        if (chk_) cudaFree(chk_);
        CK(cudaMalloc(&chk_, n * 4)); chk_n_ = n;
    }
    return chk_;
}

// q8x_k for T = 1 Q8_0 (q8r) weights with one n_in (2304 / 3072), up to 6 in one launch (each with its own x and y);
// false = not handled (fast::matvec). Geometry: 8 warps, one row each (4 / 16 warps or 2 rows per warp measured the
// same); int8 decode by I2F (INK_Q8X_GEO=1: prmt + sub, the step 1 decode).
bool ink_model::mv_q8x_multi(const fast::packed_weight * const * ws, const float * const * xs, float * const * ys, int n) {
    if (!q8x_ || n < 1 || n > 6) return false;
    const int64_t ni = ws[0]->n_in;
    if (ni != 2304 && ni != 3072) return false;
    inkk::q8seg sg{};
    int nb = 0;
    for (int i = 0; i < n; i++) {
        const fast::packed_weight & w = *ws[i];
        if (w.layout != fast::LAYOUT_Q8R || w.n_in != ni || ((uintptr_t) xs[i]) % 16) return false;
        sg.W[i] = (const char *) w.data; sg.x[i] = xs[i]; sg.y[i] = ys[i]; sg.n_out[i] = (int) w.n_out;
        sg.b0[i] = nb; nb += (int) ((w.n_out + 7) / 8);
    }
    sg.b0[n] = nb; sg.ns = n;
    const bool prmt = q8x_geo_ == 1;
    auto L = [&](auto nbc, auto i2f, auto multi) {
        inkk::q8x_k<decltype(nbc)::value, 8, 1, decltype(i2f)::value, decltype(multi)::value><<<nb, 256, 0, s_>>>(sg);
    };
    using B0 = std::false_type; using B1 = std::true_type;
    auto L2 = [&](auto nbc) {
        if (n > 1) { if (prmt) L(nbc, B0(), B1()); else L(nbc, B1(), B1()); }
        else { if (prmt) L(nbc, B0(), B0()); else L(nbc, B1(), B0()); }
    };
    if (ni == 2304) L2(std::integral_constant<int, 72>()); else L2(std::integral_constant<int, 96>());
    if (op_check_)
        for (int i = 0; i < n; i++) {
            float * c = chk_buf((size_t) ws[i]->n_out);
            fast::matvec(*ws[i], xs[i], c, 1, mv_scratch_, s_);
            op_cmp(0, ys[i], c, (size_t) ws[i]->n_out, s_);
        }
    return true;
}

// q8xT_k: the T = 2..8 columns of up to 6 Q8_0 (q8r) weights with one n_in (2304: 4 columns staged per pass, 3072: 3),
// x / y [T][n]; false = not handled. INK_OP_CHECK: each weight vs fast::matvec on the T columns (the unfused T > 1 path).
bool ink_model::mv_q8xT(const fast::packed_weight * const * ws, const float * const * xs, float * const * ys, int n, int T) {
    if (!q8x_ || n < 1 || n > 6 || T < 2 || T > inkk::GMAX) return false;
    const int64_t ni = ws[0]->n_in;
    if (ni != 2304 && ni != 3072) return false;
    inkk::q8seg sg{};
    int nb = 0;
    const int tc = vt_tc_ == 4 ? (ni == 2304 ? 4 : 3) : vt_tc_, ncc = (T + tc - 1) / tc;
    const int rpb = vt_nr_ > 0 ? 8 * vt_nr_ : 8 * vt_rw_;
    for (int i = 0; i < n; i++) {
        const fast::packed_weight & w = *ws[i];
        if (w.layout != fast::LAYOUT_Q8R || w.n_in != ni || ((uintptr_t) xs[i]) % 16) return false;
        sg.W[i] = (const char *) w.data; sg.x[i] = xs[i]; sg.y[i] = ys[i]; sg.n_out[i] = (int) w.n_out;
        sg.b0[i] = nb; nb += (int) ((w.n_out + rpb - 1) / rpb) * ncc;
    }
    sg.b0[n] = nb; sg.ns = n;
    auto L = [&](auto nbc, auto tcc, auto rw) {
        constexpr int NB = decltype(nbc)::value, TC = decltype(tcc)::value, RW = decltype(rw)::value;
        if (n > 1) inkk::q8xT_k<NB, TC, RW, true><<<nb, 256, 0, s_>>>(sg, T, ncc);
        else inkk::q8xT_k<NB, TC, RW, false><<<nb, 256, 0, s_>>>(sg, T, ncc);
    };
    using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>;
    using I3 = std::integral_constant<int, 3>; using I4 = std::integral_constant<int, 4>;
    auto L2 = [&](auto nbc) {
        if (vt_rw_ == 1) { if (tc == 1) L(nbc, I1(), I1()); else if (tc == 2) L(nbc, I2(), I1()); else if (tc == 3) L(nbc, I3(), I1()); else L(nbc, I4(), I1()); }
        else { if (tc == 1) L(nbc, I1(), I2()); else if (tc == 2) L(nbc, I2(), I2()); else if (tc == 3) L(nbc, I3(), I2()); else L(nbc, I4(), I2()); }
    };
    auto P = [&](auto nbc, auto tcc, auto nr) {
        constexpr int NB = decltype(nbc)::value, TC = decltype(tcc)::value, NR = decltype(nr)::value;
        if (n > 1) inkk::q8xP_k<NB, TC, NR, true><<<nb, 256, 0, s_>>>(sg, T, ncc);
        else inkk::q8xP_k<NB, TC, NR, false><<<nb, 256, 0, s_>>>(sg, T, ncc);
    };
    using I8 = std::integral_constant<int, 8>;
    auto P2 = [&](auto nbc, auto tc4) {
        if (vt_nr_ == 8) { if (tc == 1) P(nbc, I1(), I8()); else if (tc == 2) P(nbc, I2(), I8()); else P(nbc, tc4, I8()); }
        else { if (tc == 1) P(nbc, I1(), I4()); else if (tc == 2) P(nbc, I2(), I4()); else P(nbc, tc4, I4()); }
    };
    if (vt_nr_ > 0) { if (ni == 2304) P2(std::integral_constant<int, 72>(), I4()); else P2(std::integral_constant<int, 96>(), I3()); }
    else if (ni == 2304) L2(std::integral_constant<int, 72>()); else L2(std::integral_constant<int, 96>());
    if (op_check_)
        for (int i = 0; i < n; i++) {
            float * c = chk_buf((size_t) T * ws[i]->n_out);
            fast::matvec(*ws[i], xs[i], c, T, mv_scratch_, s_);
            op_cmp(16, ys[i], c, (size_t) T * ws[i]->n_out, s_);
        }
    return true;
}

bool ink_model::mv_q8x(const fast::packed_weight & w, const float * x, float * y) {
    const fast::packed_weight * wp = &w;
    return mv_q8x_multi(&wp, &x, &y, 1);
}

// prefill: q8r / F32 weights as one dgemm_k launch (T >= pf_min_t_ only); false = not handled
bool ink_model::mv_gemm(const fast::packed_weight & w, const float * x, float * y, int T) {
    const bool q8 = w.type == 8 && w.layout == fast::LAYOUT_Q8R && w.n_in % 256 == 0;
    const bool f32 = w.type == 0 && w.layout == fast::LAYOUT_RAW && w.n_in % 32 == 0;
    if ((!q8 && !f32) || w.n_out % 4 != 0 || ((uintptr_t) w.data) % 16 != 0) return false;
    const int gx = (int) ((w.n_out + inkk::DBN - 1) / inkk::DBN), gy = (T + inkk::DBM - 1) / inkk::DBM;
    const int NS = (int) (w.n_in / inkk::PBK);
    // small outputs (router, sink, conv taps, controller down: one row tile, few blocks): split K into S slices of
    // >= 8 steps (S divides NS, S <= 16) while the grid is under 2 waves of 56 SMs x 2 blocks, then dsum_k
    int S = 1;
    if (dg_part_ && gx * gy < 112)
        for (int c = 16; c >= 2; c--)
            if (NS % c == 0 && NS / c >= 8 && (size_t) c * T * w.n_out <= dg_part_n_) { S = c; break; }
    float * yo = S > 1 ? dg_part_ : y;
    const dim3 g((unsigned) gx, (unsigned) gy, (unsigned) S);
    if (q8) inkk::dgemm_k<true><<<g, inkk::DTH, 0, s_>>>((const char *) w.data, (int) w.n_in, (int) w.n_out, x, yo, T, NS / S);
    else inkk::dgemm_k<false><<<g, inkk::DTH, 0, s_>>>((const char *) w.data, (int) w.n_in, (int) w.n_out, x, yo, T, NS / S);
    if (S > 1) {
        const int64_t n = (int64_t) T * w.n_out;
        inkk::dsum_k<<<(unsigned) ((n + 255) / 256), 256, 0, s_>>>(dg_part_, y, n, S);
    }
    return true;
}

void ink_model::mv(const fast::packed_weight & w, const float * x, float * y, int T) {
    if (T == 1 && mv_q8x(w, x, y)) return;
    if (T > 1 && vt_cur_) { const fast::packed_weight * wp = &w; if (mv_q8xT(&wp, &x, &y, 1, T)) return; }
    if (pf_ && pfd_ && T >= pf_min_t_ && mv_gemm(w, x, y, T)) return;
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n = std::min(8, T - t0);
        fast::matvec(w, x + (int64_t) t0 * w.n_in, y + (int64_t) t0 * w.n_out, n, mv_scratch_, s_);
    }
}

void ink_model::dmp(const char * name, int il, int idx, const float * d, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    if (!dump) return;
    std::string nm = name;
    if (il >= 0) nm += "-" + std::to_string(il);
    nm += "#" + std::to_string(idx);
    const int64_t ne[4] = {n0, n1, n2, n3};
    CK(cudaStreamSynchronize(s_));
    dump(nm, d, ne);
}

// q5kp repack of Q5_K rows (gmv_q5kp_k): per row of nb blocks, [nb x 16 B header][nb x 32 B qh][nb x 128 B qs]
static void q5kp_repack(const char * src, char * dst, size_t nrows, int nb) {
    const size_t rb = (size_t) nb * 176;
    for (size_t r = 0; r < nrows; r++) {
        const char * s = src + r * rb; char * d = dst + r * rb;
        for (int b = 0; b < nb; b++) {
            memcpy(d + 16 * b, s + 176 * b, 16);
            memcpy(d + 16 * nb + 32 * b, s + 176 * b + 16, 32);
            memcpy(d + 48 * nb + 128 * b, s + 176 * b + 48, 128);
        }
    }
}

// Q5_1 blocks (24 B: d, m, qh, qs[16]) with the qh word bit-permuted for gmv_q512_k: original bit 4q + c
// (low nibble of qs byte 4q + c) -> bit 8c + 2q, original bit 16 + 4q + c -> bit 8c + 2q + 1 (q, c = 0..3)
static void q51_perm_qh(char * blocks, size_t nblk) {
    for (size_t i = 0; i < nblk; i++) {
        uint32_t qh; memcpy(&qh, blocks + 24 * i + 4, 4);
        uint32_t r = 0;
        for (int q = 0; q < 4; q++)
            for (int c = 0; c < 4; c++) {
                r |= ((qh >> (4 * q + c)) & 1u) << (8 * c + 2 * q);
                r |= ((qh >> (16 + 4 * q + c)) & 1u) << (8 * c + 2 * q + 1);
            }
        memcpy(blocks + 24 * i + 4, &r, 4);
    }
}

void ink_model::load_layer(int il, ink_layer & l) {
    const auto & h = hp_;
    const int64_t E = h.n_embd, QD = (int64_t) h.n_head * h.head_dim, KD = (int64_t) h.n_head_kv * h.head_dim;
    l.swa = h.is_swa[il];
    const int extent = l.swa ? h.n_swa : h.rel_extent;
    l.wq = upload_mat(bn(il, "attn_q.weight"), E, QD);
    l.wk = upload_mat(bn(il, "attn_k.weight"), E, KD);
    l.wv = upload_mat(bn(il, "attn_v.weight"), E, KD);
    l.wo = upload_mat(bn(il, "attn_output.weight"), QD, E);
    l.wgate = upload_mat(bn(il, "attn_gate.weight"), E, QD);
    l.wrel = upload_mat(bn(il, "attn_rel.weight"), E, (int64_t) h.n_rel * h.n_head);
    l.sink = upload_mat(bn(il, "attn_sink_proj.weight"), E, h.n_head);
    l.router = upload_mat(bn(il, "ffn_gate_inp.weight"), E, h.n_expert);
    l.q_clip = upload_f32(bn(il, "attn_q_clip.weight"), QD);
    l.rel_clip = upload_f32(bn(il, "attn_rel_clip.weight"), (int64_t) h.n_rel * h.n_head);
    l.rel_bias = upload_f32(bn(il, "attn_rel_bias.weight"), (int64_t) h.n_rel * extent);
    l.k_conv = upload_f32(bn(il, "attn_k_conv.weight"), KD * h.n_conv);
    l.v_conv = upload_f32(bn(il, "attn_v_conv.weight"), KD * h.n_conv);
    l.post_conv = upload_f32(bn(il, "attn_post_conv.weight"), E * h.n_conv);
    l.ffn_post_conv = upload_f32(bn(il, "ffn_post_conv.weight"), E * h.n_conv);
    if (l.swa) l.attn_norm = upload_f32(bn(il, "attn_norm.weight"), E);
    else {
        l.q_norm = upload_f32(bn(il, "attn_q_inp_norm.weight"), E);
        l.k_norm = upload_f32(bn(il, "attn_k_inp_norm.weight"), E);
        l.v_norm = upload_f32(bn(il, "attn_v_inp_norm.weight"), E);
        l.kconv_proj = upload_mat(bn(il, "attn_k_conv_proj.weight"), E, (int64_t) h.n_conv * h.n_head_kv);
        l.vconv_proj = upload_mat(bn(il, "attn_v_conv_proj.weight"), E, (int64_t) h.n_conv * h.n_head_kv);
    }
    if (il > 0) { l.n_attn_q = l.swa ? 1 : 3; l.attn_res_q = upload_f32(bn(il, "attn_res_query.weight"), E * l.n_attn_q); }
    l.ffn_res_q = upload_f32(bn(il, "ffn_res_query.weight"), E);
    l.ffn_norm = upload_f32(bn(il, "ffn_norm.weight"), E);
    if (g_.find(bn(il, "exp_probs_b.bias"))) l.exp_b = upload_f32(bn(il, "exp_probs_b.bias"), h.n_expert);
    // experts: one device copy per tensor, each expert slice packed in place
    auto experts = [&](const char * nm, int64_t n_in, int64_t n_out, void *& raw, void *& raw1, std::vector<fast::packed_weight> & pk) {
        const gguf_tensor * t = g_.find(bn(il, nm));
        if (!t || t->ne[0] != n_in || t->ne[1] != n_out || t->ne[2] != h.n_expert) throw std::runtime_error(std::string("ink: experts ") + nm);
        const size_t per = t->nbytes / h.n_expert;
        const char * src = (const char *) t->data;
        std::vector<char> rp;
        if (grouped_ && gu_perm_ && &raw == &l.gate_up_raw) {   // gate_up only
            if (gu_check_) {   // keep the raw layout too for the unfused-kernel comparison
                CK(cudaMalloc(&l.gate_up_old, t->nbytes)); allocs_.push_back(l.gate_up_old);
                CK(cudaMemcpy(l.gate_up_old, t->data, t->nbytes, cudaMemcpyHostToDevice));
            }
            rp.resize(t->nbytes);
            q5kp_repack((const char *) t->data, rp.data(), (size_t) n_out * h.n_expert, (int) (n_in / 256));
            src = rp.data();
            l.gu_perm = true;
        }
        // device placement of a whole tensor image (both layouts go through here)
        auto put = [&](const char * sp, void *& r0, void *& r1) {
            if (ngpu_ > 1) {
                // experts [0, split) on GPU 0, [split, n_expert) on GPU 1. raw1 is biased by -split experts so
                // both devices index W + ebytes * e with the global expert id (only ids >= split are ever read through it).
                const size_t b0 = per * split_, b1 = t->nbytes - b0;
                CK(cudaMalloc(&r0, b0)); allocs_.push_back(r0);
                CK(cudaMemcpy(r0, sp, b0, cudaMemcpyHostToDevice));
                void * d1 = nullptr;
                CK(cudaSetDevice(1)); CK(cudaMalloc(&d1, b1)); CK(cudaMemcpy(d1, sp + b0, b1, cudaMemcpyHostToDevice)); CK(cudaSetDevice(0));
                allocs_.push_back(d1);
                r1 = (char *) d1 - b0;
            } else {
                CK(cudaMalloc(&r0, t->nbytes)); allocs_.push_back(r0);
                CK(cudaMemcpy(r0, sp, t->nbytes, cudaMemcpyHostToDevice));
            }
        };
        // down qh words permuted for gmv_q512_k (device-resident experts); INK_OP_CHECK keeps the raw image too
        if (grouped_ && dn2_ && !expert_host_ && h.n_ff_exp == 36 * 32 && &raw == &l.down_raw) {
            if (op_check_) put((const char *) t->data, l.down_old, l.down_old1);
            rp.assign((const char *) t->data, (const char *) t->data + t->nbytes);
            q51_perm_qh(rp.data(), t->nbytes / 24);
            src = rp.data();
            l.dn_perm = true;
        }
        if (ngpu_ > 1) { put(src, raw, raw1); return; }
        if (expert_host_) {
            // mapped pinned host memory: the kernels read it over PCIe (UVA), the repack below runs in place on it
            CK(cudaHostAlloc(&raw, t->nbytes, cudaHostAllocMapped | cudaHostAllocPortable)); host_allocs_.push_back(raw);
            memcpy(raw, t->data, t->nbytes);
            void * dp = nullptr; CK(cudaHostGetDevicePointer(&dp, raw, 0)); raw = dp;
        } else {
            CK(cudaMalloc(&raw, t->nbytes)); allocs_.push_back(raw);
            CK(cudaMemcpy(raw, src, t->nbytes, cudaMemcpyHostToDevice));
        }
        if (grouped_) return;   // grouped kernels read the raw GGUF blocks: no repack
        pk.resize(h.n_expert);
        for (int e = 0; e < h.n_expert; e++) {
            pk[e] = fast::pack_weight(t->type, (char *) raw + per * e, n_in, n_out, s_);
            if (!pk[e].data || !pk[e].bytes) throw std::runtime_error(std::string("ink: no matvec for ") + nm);
        }
    };
    l.gu_eb = g_.find(bn(il, "ffn_gate_up_exps.weight"))->nbytes / h.n_expert;
    l.dn_eb = g_.find(bn(il, "ffn_down_exps.weight"))->nbytes / h.n_expert;
    experts("ffn_gate_up_exps.weight", E, 2 * h.n_ff_exp, l.gate_up_raw, l.gate_up_raw1, l.gate_up);
    experts("ffn_down_exps.weight", h.n_ff_exp, E, l.down_raw, l.down_raw1, l.down);
    CK(cudaStreamSynchronize(s_));
    // loop controllers of a core layer
    if (h.n_pass > 1 && il >= h.loop_start && il < h.loop_end) {
        ink_loop_layer & lp = LL_[il - h.loop_start];
        static const char * nm[4] = {"q", "k", "v", "ffn"};
        lp.msg_query = upload_f32(bn(il, "loop_msg_query.weight"), E * 4);
        for (int c = 0; c < 4; c++) {
            const std::string p = std::string("loop_") + nm[c] + "_ctrl_";
            lp.down[c] = upload_mat(bn(il, (p + "down.weight").c_str()), 2 * E, h.gate_rank);
            lp.gain[c] = upload_mat(bn(il, (p + "gain.weight").c_str()), h.gate_rank, E);
            lp.forget[c] = upload_mat(bn(il, (p + "forget.weight").c_str()), h.gate_rank, E);
        }
        l.loop = &lp;
    }
}

ink_model::ink_model(const std::string & path, int layer_limit, int n_ctx, int max_t, int expert_host, int n_gpu)
    : g_(path), ngpu_(n_gpu), n_ctx_(n_ctx), max_t_(max_t) {
    std::string a = g_.get_str("general.architecture", "");
    if (a != "inkling2" && a != "inkling2_loop") throw std::runtime_error("ink: architecture " + a);
    auto I = [&](const char * k, int64_t d) { return g_.get_int(a + "." + k, d); };
    auto F = [&](const char * k, double d) { return (float) g_.get_float(a + "." + k, d); };
    ink_hparams & h = hp_;
    h.n_layer = (int) I("block_count", 0);
    h.n_embd = (int) I("embedding_length", 2304);
    h.n_expert = (int) I("expert_count", 128);
    h.n_expert_used = (int) I("expert_used_count", 8);
    h.n_ff_exp = (int) I("expert_feed_forward_length", 1152);
    h.head_dim = (int) I("attention.key_length", 128);
    h.n_rel = (int) I("attention.relative_length", 16);
    h.rel_extent = (int) I("attention.relative_extent", 1024);
    h.n_swa = (int) I("attention.sliding_window", 1024);
    h.n_conv = (int) I("shortconv.l_cache", 4);
    h.block_size = (int) I("attn_res.block_size", 6);
    h.eps = F("attention.layer_norm_rms_epsilon", 1e-6);
    h.qk_clip = F("attention.qk_clip", 22.627417);
    h.rel_clip = F("attention.relative_clip", 8.0);
    h.log_floor = F("attention.log_scale_floor", 8192.0);
    h.log_alpha = F("attention.log_scale_alpha", 0.1);
    h.situ_beta = F("activation.situ_beta", 4.0);
    h.situ_lin = F("activation.situ_linear_beta", 25.0);
    h.w_scale = F("expert_weights_scale", 1.0);
    const gguf_value * hc = g_.get(a + ".attention.head_count");
    const gguf_value * hk = g_.get(a + ".attention.head_count_kv");
    h.n_head = hc && !hc->arr_num.empty() ? (int) hc->arr_num[0] : (int) I("attention.head_count", 24);
    h.n_head_kv = hk && !hk->arr_num.empty() ? (int) hk->arr_num[0] : (int) I("attention.head_count_kv", 8);
    const gguf_value * pat = g_.get(a + ".attention.sliding_window_pattern");
    if (!pat || (int) pat->arr_num.size() != h.n_layer) throw std::runtime_error("ink: sliding_window_pattern");
    for (double v : pat->arr_num) h.is_swa.push_back(v != 0.0);
    h.n_vocab_unpadded = (int) I("vocab_size_unpadded", 0);
    h.softcap = F("final_logit_softcapping", 0.0);
    if (a == "inkling2_loop") {
        h.loop_start = (int) I("loop.start", 0); h.loop_end = (int) I("loop.end", 0);
        h.n_pass = (int) I("loop.count", 1); h.gate_rank = (int) I("loop.gate_rank", 0);
        if (g_.get(a + ".loop.varying") && g_.get_int(a + ".loop.varying", 0))
            throw std::runtime_error("ink: varying loops are not supported");
        if (h.n_pass < 2 || h.gate_rank <= 0 || h.loop_start <= 0 || h.loop_start >= h.loop_end || h.loop_end > h.n_layer ||
            h.loop_start % h.block_size || h.loop_end % h.block_size)
            throw std::runtime_error("ink: invalid loop layout");
    }
    if (h.head_dim != 128 || h.n_rel != 16 || h.n_conv != 4 || h.n_expert > 128 || h.n_ff_exp * 2 != h.n_embd)
        throw std::runtime_error("ink: unsupported dimensions (the kernels assume D 128, rel 16, conv 4, NE <= 128)");
    tok_embd_ = g_.find("token_embd.weight");
    if (!tok_embd_ || tok_embd_->type != 8 /*Q8_0*/) throw std::runtime_error("ink: token_embd must be Q8_0");
    h.n_vocab = (int) tok_embd_->ne[1];
    if (h.n_vocab_unpadded <= 0 || h.n_vocab_unpadded > h.n_vocab) h.n_vocab_unpadded = h.n_vocab;

    const bool full = layer_limit <= 0 || layer_limit >= h.n_layer;
    if (!full && h.n_pass > 1 && layer_limit > h.loop_start)
        throw std::runtime_error("ink: layer_limit must be <= loop.start (or the whole model)");
    if (!full) h.n_pass = 1;   // prelude only: no loop
    const int nl = full ? h.n_layer : layer_limit;
    if (ngpu_ > 1) {
        int nd = 0; CK(cudaGetDeviceCount(&nd));
        if (ngpu_ != 2 || nd < 2) throw std::runtime_error("ink: --gpus 2 needs two visible devices (only 1 or 2 supported)");
        CK(cudaSetDevice(0));
        expert_host_ = false;
        split_ = h.n_expert / 2;
        fprintf(stderr, "ink: 2-GPU split, experts [0,%d) on GPU 0, [%d,%d) on GPU 1\n", split_, split_, h.n_expert);
    } else if (expert_host < 0) {
        size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot));
        size_t need = 0;
        for (int il = 0; il < nl; il++)
            for (const char * nm : {"ffn_gate_up_exps.weight", "ffn_down_exps.weight"})
                if (const gguf_tensor * t = g_.find(bn(il, nm))) need += t->nbytes;
        expert_host_ = need + ((size_t) 3 << 30) > fr;
    } else expert_host_ = expert_host != 0;
    fprintf(stderr, "ink: experts in %s memory\n", expert_host_ ? "mapped host" : "device");
    {
        const gguf_tensor * gu = g_.find(bn(0, "ffn_gate_up_exps.weight")), * dn = g_.find(bn(0, "ffn_down_exps.weight"));
        const char * ev = getenv("INK_MOE_OLD");
        grouped_ = !(ev && atoi(ev)) && gu && dn && gu->type == 13 /*Q5_K*/ && dn->type == 7 /*Q5_1*/ &&
                   h.n_embd % 256 == 0 && h.n_ff_exp % 32 == 0;
        const char * rc = getenv("INK_ROUTER_CHECK");
        router_check_ = rc && atoi(rc);
        // step 3: gate_up in the q5kp layout (device-resident experts, n_embd 2304 = 9 blocks); INK_GU_OLD=1 = raw layout,
        // INK_GU_CHECK=1 = also run gmv_q5k_k on a raw copy and compare every gate_up output bit for bit (debug, syncs)
        const char * go = getenv("INK_GU_OLD"), * gc = getenv("INK_GU_CHECK");
        gu_perm_ = grouped_ && !expert_host_ && !(go && atoi(go)) && h.n_embd == 9 * 256;
        gu_check_ = gu_perm_ && gc && atoi(gc);
        if (grouped_) fprintf(stderr, "ink: gate_up layout %s%s\n", gu_perm_ ? "q5kp (repacked)" : "raw q5_k", gu_check_ ? ", checked against raw" : "");
        auto env_off = [](const char * n) { const char * e = getenv(n); return e && !atoi(e); };
        q8x_ = !env_off("INK_Q8X");
        if (const char * e = getenv("INK_Q8X_GEO")) q8x_geo_ = atoi(e);
        ex1_ = !env_off("INK_EX1"); q8f_ = !env_off("INK_Q8F"); grp2_ = !env_off("INK_GRP2");
        gu2_ = ex1_ && !env_off("INK_GU2"); dn2_ = ex1_ && !env_off("INK_DN2"); gu2_situ_ = !env_off("INK_GU2_SITU");
        if (const char * e = getenv("INK_GU2_XG")) gu2_xg_ = atoi(e) != 0;
        if (const char * e = getenv("INK_GU2_MINB")) gu2_minb_ = atoi(e);
        if (const char * e = getenv("INK_DN2_RW")) dn2_rw_ = atoi(e);
        ctlf_ = !env_off("INK_CTLF"); postf_ = !env_off("INK_POSTF"); resf_ = !env_off("INK_RESF"); tailf_ = !env_off("INK_TAILF");
        rms3f_ = !env_off("INK_RMS3"); rtrf_ = !env_off("INK_RTRF");
        if (const char * e = getenv("INK_RTR_NWB")) rtr_nwb_ = atoi(e);
        rgrpf_ = !env_off("INK_RGRP"); postsink_ = !env_off("INK_POSTSINK");
        // prefill (T > GMAX) batched expert GEMMs (INK_PF_OLD=1: the GMAX-token grouped matvec chunks)
        { const char * e = getenv("INK_PF_OLD"); pf_ = grouped_ && !(e && atoi(e)) && h.n_ff_exp % 64 == 0 && h.n_embd % 256 == 0 &&
                                h.n_embd % inkk::PBN == 0 && h.n_ff_exp % 32 == 0 && h.n_expert <= 256; }
        // INK_PF_MIN: smallest batch for the batched paths (default 24, the measured crossover; never below GMAX + 1)
        if (const char * e = getenv("INK_PF_MIN")) pf_min_t_ = atoi(e);
        pfd_ = !env_off("INK_PF_DENSE");   // INK_PF_DENSE=0: dense projections stay on the 8-token matvec chunks
        pf_min_t_ = std::max(pf_min_t_, inkk::GMAX + 1);
        fprintf(stderr, "ink: prefill experts %s, dense %s (T >= %d)\n", pf_ ? "batched GEMM" : "grouped matvec chunks of 8",
                pf_ && pfd_ ? "GEMM" : "matvec chunks of 8", pf_min_t_);
        fprintf(stderr, "ink: T = 1 kernels gu2 %d dn2 %d, fusions ctl %d post %d res %d tail %d rms3 %d rtr %d\n", (int) gu2_,
                (int) dn2_, (int) ctlf_, (int) postf_, (int) resf_, (int) tailf_, (int) rms3f_, (int) rtrf_);
        mix2_ = !env_off("INK_MIX2"); attn2_ = !env_off("INK_ATTN2"); ctl2_ = !env_off("INK_CTL2");
        { const char * e = getenv("INK_OP_CHECK"); op_check_ = e && atoi(e); }
        fprintf(stderr, "ink: decode kernels q8x %d mix2 %d attn2 %d ctl2 %d%s\n", (int) q8x_, (int) mix2_, (int) attn2_,
                (int) ctl2_, op_check_ ? ", op check on" : "");
        const char * pv = getenv("INK_PROF");
        prof_on_ = pv && atoi(pv);
        if (prof_on_) { CK(cudaEventCreate(&pev_[0])); CK(cudaEventCreate(&pev_[1])); }
        const char * gv = getenv("INK_GRAPH");
        graph_on_ = !(gv && !atoi(gv));
        vt_ = !env_off("INK_VT"); vt_graph_ = !env_off("INK_VT_GRAPH");
        if (const char * e = getenv("INK_VT_RW")) vt_rw_ = atoi(e);
        if (const char * e = getenv("INK_VT_TC")) vt_tc_ = atoi(e);
        if (const char * e = getenv("INK_VT_PB")) vt_pb_ = atoi(e);
        if (const char * e = getenv("INK_VT_DPB")) vt_dpb_ = atoi(e);
        if (const char * e = getenv("INK_VT_DRW")) vt_drw_ = atoi(e);
        if (const char * e = getenv("INK_VT_NR")) vt_nr_ = atoi(e);
        if (const char * e = getenv("INK_VT_GY")) vt_gy_ = atoi(e);
        if (const char * e = getenv("INK_VT_HYB")) vt_hyb_ = atoi(e) != 0;
        if (const char * e = getenv("INK_VT_GMINB")) vt_gminb_ = atoi(e);
        fprintf(stderr, "ink: T = 2..8 verify path %s (graph %d)\n", vt_ ? "on" : "off", (int) vt_graph_);
        if (const char * e = getenv("INK_SEL_LOG")) {   // routing log for the expert-overlap measurement (no graph)
            sel_f_ = fopen(e, "wb");
            if (!sel_f_) throw std::runtime_error("ink: cannot open INK_SEL_LOG");
            graph_on_ = false;
        }
        // long context: the short-mode graph's attention reserves [lc_thr_] scores in smem; past it, long mode
        if (const char * e = getenv("INK_LC_THR")) lc_thr_ = atoi(e);
        lc_thr_ = std::max(1, std::min({lc_thr_, h.n_swa, 12 * 1024}));
        if (const char * e = getenv("INK_LC_G")) g_glob_ = std::max(1, atoi(e));
        if (ngpu_ > 1 && !grouped_) throw std::runtime_error("ink: the 2-GPU split needs the grouped expert path");
        fprintf(stderr, "ink: expert dispatch %s\n", grouped_ ? "device-side grouped (q5_k/q5_1 raw)" : "host per-expert matvec");
    }

    if (ngpu_ <= 1) split_ = h.n_expert;
    CK(cudaStreamCreate(&s_));
    if (ngpu_ > 1) {
        int ok01 = 0, ok10 = 0; CK(cudaDeviceCanAccessPeer(&ok01, 0, 1)); CK(cudaDeviceCanAccessPeer(&ok10, 1, 0));
        if (ok01 && ok10) { cudaDeviceEnablePeerAccess(1, 0); CK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0); CK(cudaSetDevice(0)); }
        cudaGetLastError();
        fprintf(stderr, "ink: peer access %s\n", ok01 && ok10 ? "on" : "off (staged copies)");
        CK(cudaEventCreateWithFlags(&ev0_, cudaEventDisableTiming));
        CK(cudaSetDevice(1));
        CK(cudaStreamCreate(&s1_)); CK(cudaEventCreateWithFlags(&ev1_, cudaEventDisableTiming));
        CK(cudaSetDevice(0));
    }
    tok_norm_ = upload_f32("token_embd_norm.weight", h.n_embd);
    if (h.n_pass > 1) LL_.resize(h.loop_end - h.loop_start);
    L_.resize(nl);
    for (int il = 0; il < nl; il++) { load_layer(il, L_[il]); fprintf(stderr, "ink: layer %d loaded (%s)\n", il, L_[il].swa ? "swa" : "global"); }

    const int64_t E = h.n_embd, QD = (int64_t) h.n_head * h.head_dim, KD = (int64_t) h.n_head_kv * h.head_dim, T = max_t;
    const int K = h.n_expert_used;
    auto A = [&](float *& p, int64_t n) { CK(cudaMalloc(&p, n * 4)); allocs_.push_back(p); CK(cudaMemset(p, 0, n * 4)); };
    A(x_, T * E); A(cur_, T * E); A(inp_[0], T * E); A(inp_[1], T * E); A(inp_[2], T * E); A(mixed_, 3 * T * E);
    A(q_, T * QD); A(k_, T * KD); A(v_, T * KD); A(r_, T * h.n_rel * h.n_head); A(sk_, T * h.n_head);
    A(kdyn_, T * 4 * h.n_head_kv); A(vdyn_, T * 4 * h.n_head_kv); A(att_, T * QD); A(gate_, T * QD); A(o_, T * E);
    A(ffn_in_, T * E); A(h_, T * E); A(logit_, T * h.n_expert); A(probs_, T * h.n_expert); A(wsel_, T * K);
    A(gu_, T * K * 2 * h.n_ff_exp); A(act_, T * K * h.n_ff_exp); A(dn_, T * K * E); A(moe_, T * E);
    A(tmp_, T * E); A(mixsc_, T * 4 * 24); A(mixri_, T * 24); A(kraw_, T * KD); A(vraw_, T * KD);
    if (h.n_pass > 1) {
        for (auto & c : ctl_in_) A(c, T * E);
        A(msg_, 4 * T * E); A(cat_, T * 2 * E); A(hd_, T * h.gate_rank); A(cg_, T * E); A(cf_, T * E); A(hd3_, 3 * std::min<int64_t>(T, inkk::GMAX) * h.gate_rank);
        A(prelude_, T * E); A(bank_out_, T * E); A(ffn_ctl_, T * E);
    }
    // cache slots (llama's numbering: physical layers, then core passes 1..n_pass-1)
    S_.resize(full ? h.n_slot() : nl);
    const int64_t nch = 2 * KD + 2 * E;
    // KV: SWA visits keep a ring of n_swa + 8 rows (an 8-token verify batch never overwrites a key still in a window),
    // global visits n_ctx rows
    // (INK_LC_RING=0: SWA visits get n_ctx rows too, a debug reference for the ring; results must be bit-identical)
    const char * rg = getenv("INK_LC_RING");
    const int ring = rg && !atoi(rg) ? n_ctx_ : std::min(n_ctx_, h.n_swa + 8);
    int n_ring = 0;
    for (int s = 0; s < (int) S_.size(); s++) {
        const int ip = s < h.n_layer ? s : h.loop_start + (s - h.n_layer) % (h.loop_end - h.loop_start);
        ink_slot & sl = S_[s];
        sl.rows = h.is_swa[ip] ? ring : n_ctx_;
        n_ring += h.is_swa[ip];
        A(sl.kc, (int64_t) sl.rows * KD); A(sl.vc, (int64_t) sl.rows * KD); A(sl.conv_state, nch * 3);
        kv_bytes_ += (size_t) 2 * sl.rows * KD * 4;
    }
    g_swa_ = (std::min(n_ctx_, h.n_swa) + inka::CH - 1) / inka::CH;
    g_glob_ = std::min(g_glob_, (n_ctx_ + inka::CH - 1) / inka::CH);
    A(part_, (int64_t) LC_TSPLIT * h.n_head * std::max(g_swa_, g_glob_) * 130);
    CK(cudaMalloc(&cnt_, (size_t) LC_TSPLIT * h.n_head_kv * 4)); allocs_.push_back(cnt_);
    CK(cudaMemset(cnt_, 0, (size_t) LC_TSPLIT * h.n_head_kv * 4));
    fprintf(stderr, "ink: KV %.1f MiB (%d SWA visits x %d ring rows, %d global visits x %d rows, f32), long mode from %d\n",
            kv_bytes_ / 1048576.0, n_ring, ring, (int) S_.size() - n_ring, n_ctx_, lc_thr_);
    // head
    if (full) {
        out_norm_ = upload_f32("output_norm.weight", E);
        out_res_q_ = upload_f32("output_res_query.weight", E);
        head_ = upload_mat(g_.find("output.weight") ? "output.weight" : "token_embd.weight", E, h.n_vocab);
        A(hl_, std::min<int64_t>(T, LOGITS_ROWS) * h.n_vocab); A(head_x_, E);   // all_logits: up to LOGITS_ROWS rows
    }
    CK(cudaMalloc(&pos_, T * 4)); allocs_.push_back(pos_);
    CK(cudaMalloc(&sel_, T * K * 4)); allocs_.push_back(sel_);
    CK(cudaMalloc(&ticket_, 4)); allocs_.push_back(ticket_); CK(cudaMemset(ticket_, 0, 4));
    const int64_t TV = std::min<int64_t>(T, inkk::GMAX);   // exchange buffer rows (T = 1 decode, T <= 8 verify)
    A(xb_, TV * E + TV * K + 1 + TV * K * (1 + inkk::GMAX));
    if (T > 1) A(conv_win_, (int64_t) S_.size() * 8 * nch);
    CK(cudaMalloc(&grp_, (1 + T * K * (1 + inkk::GMAX)) * 4)); allocs_.push_back(grp_);
    pf_maxt_ = (int) (T * K / inkk::PBM) + h.n_expert + 1;
    const size_t pftn = 1 + 3 * (size_t) pf_maxt_ + (size_t) T * K;
    if (pf_) { CK(cudaMalloc(&pft_, pftn * 4)); allocs_.push_back(pft_); }
    if (pf_ && pfd_) { dg_part_n_ = (size_t) 16 * T * inkk::DBN; A(dg_part_, (int64_t) dg_part_n_); }   // dgemm_k split-K slices
    if (gu_check_ || op_check_) {
        CK(cudaMalloc(&gu_chk_[0], (size_t) T * K * 2 * h.n_ff_exp * 4)); allocs_.push_back(gu_chk_[0]);
        if (ngpu_ > 1) { CK(cudaSetDevice(1)); CK(cudaMalloc(&gu_chk_[1], (size_t) T * K * 2 * h.n_ff_exp * 4)); allocs_.push_back(gu_chk_[1]); CK(cudaSetDevice(0)); }
    }
    if (ngpu_ > 1) {
        A(dnr_, T * K * E);   // GPU 1's down rows, copied back
        CK(cudaSetDevice(1));
        A(h1_, T * E); A(gu1_, T * K * 2 * h.n_ff_exp); A(act1_, T * K * h.n_ff_exp); A(dn1_, T * K * E);
        CK(cudaMalloc(&sel1_, T * K * 4)); allocs_.push_back(sel1_);
        CK(cudaMalloc(&grp1_, (1 + T * K * (1 + inkk::GMAX)) * 4)); allocs_.push_back(grp1_);
        A(xb1_, TV * E + TV * K + 1 + TV * K * (1 + inkk::GMAX));
        if (pf_) { CK(cudaMalloc(&pft1_, pftn * 4)); allocs_.push_back(pft1_); A(wsel1_, T * K); }
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(0));
    }
    const int nblk = (nl + h.block_size - 1) / h.block_size + 1;
    blocks_.resize(nblk);
    for (auto & b : blocks_) A(b, T * E);
    bank_.resize(nblk);
    if (h.n_pass > 1) for (auto & b : bank_) A(b, T * E);
    const size_t scr = std::max({fast::matvec_scratch_bytes(QD, 8), fast::matvec_scratch_bytes(E, 8), fast::matvec_scratch_bytes(2 * E, 8)});
    CK(cudaMalloc(&mv_scratch_, scr)); allocs_.push_back(mv_scratch_);
    CK(cudaStreamSynchronize(s_));
    for (int d = 0; d < ngpu_; d++) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(d)); CK(cudaMemGetInfo(&fr, &tot));
        fprintf(stderr, "ink: GPU %d after load: %.0f MiB used, %.0f MiB free (n_ctx %d, max_t %d)\n", d, (tot - fr) / 1048576.0,
                fr / 1048576.0, n_ctx_, max_t_);
    }
    CK(cudaSetDevice(0));
}

ink_model::~ink_model() {
    if (s_) cudaStreamSynchronize(s_);
    if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    if (graph_long_) cudaGraphExecDestroy(graph_long_);
    for (auto & gm : graphT_) for (auto & ga : gm) for (auto & g : ga) if (g) cudaGraphExecDestroy(g);
    for (void * p : allocs_) cudaFree(p);
    for (void * p : host_allocs_) cudaFreeHost(p);
    if (s_) cudaStreamDestroy(s_);
    if (s1_) { cudaStreamSynchronize(s1_); cudaStreamDestroy(s1_); }
    if (ev0_) cudaEventDestroy(ev0_);
    if (ev1_) cudaEventDestroy(ev1_);
    if (sel_f_) fclose(sel_f_);
}

void ink_model::dmp_norm(int il, int idx, const float * x, int T) {
    if (!dump) return;
    k::rmsnorm(x, nullptr, tmp_, T, hp_.n_embd, hp_.eps, s_);
    dmp("norm", il, idx, tmp_, hp_.n_embd, T);
}

// INK_PROF=1 (eager, syncs): host time between marks, accumulated per section (coarse kernel-time attribution)
void ink_model::pmark(int id) {
    if (!prof_on_) return;
    CK(cudaStreamSynchronize(s_));
    if (s1_) CK(cudaStreamSynchronize(s1_));
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (prof_last_ >= 0) prof_[prof_last_] += t - prof_t_;
    prof_last_ = id; prof_t_ = t;
}

void ink_model::prof_print() const {
    static const char * nm[11] = {"attn-in (mix/ctl/norm)", "q/k/v/r proj + conv + clip", "sink + attention + o/gate", "ffn mix/ctl/norm + router",
                                 "experts (+exchange)", "combine/conv/residual", "loop msg mix", "head", "GPU0 gate_up (q5k)", "GPU0 situ + down (q51)", "GPU0 wait + combine"};
    double tot = 0; for (double v : prof_) tot += v;
    if (prof_gun_) fprintf(stderr, "ink: prof gate_up kernel (GPU 0, event-timed) %ld launches, %.1f us each\n", prof_gun_, 1e3 * prof_gu_ / prof_gun_);
    for (int i = 0; i < 11; i++) fprintf(stderr, "ink: prof %-28s %9.3f ms  %5.1f%%\n", nm[i], 1e3 * prof_[i], tot > 0 ? 100 * prof_[i] / tot : 0);
}

// mix(): states in any order (the result does not depend on it); out [nq][T][E]
void ink_model::mix(const std::vector<const float *> & states, const float * query, int nq, float * out, int T) {
    inkk::mix_args a{};
    if (states.size() > 24 || nq > 4) throw std::runtime_error("ink: mix supports 24 states and 4 queries");
    for (const float * p : states) a.st[a.ns++] = p;
    const int n = hp_.n_embd;
    if (!mix2_ || n != 9 * 256) { inkk::mix_k<<<T, 256, 0, s_>>>(a, query, nq, out, T, n); return; }
    inkk::mixa_k<9><<<dim3((unsigned) a.ns, (unsigned) nq, (unsigned) T), 256, 0, s_>>>(a, query, mixsc_, mixri_, n);
    inkk::mixb_k<<<dim3((unsigned) ((n + 255) / 256), (unsigned) T), 256, 0, s_>>>(a, mixsc_, mixri_, nq, out, T, n);
    if (op_check_) {
        const size_t no = (size_t) nq * T * n;
        float * c = chk_buf(no);
        inkk::mix_k<<<T, 256, 0, s_>>>(a, query, nq, c, T, n);
        op_cmp(1, out, c, no, s_);
    }
}

// control(): h = down.[rms(x); rms(m)], out = x - tanh(forget.h)*x + tanh(gain.h)*m   (b12600 inkling2.cpp control())
void ink_model::control(const float * x, const float * m, int ctrl, const ink_loop_layer & lp, float * out, int T) {
    const int64_t E = hp_.n_embd;
    if ((T == 1 || (vt_cur_ && !op_old_)) && control_n(&x, &m, ctrl, lp, &out, 1, T)) return;
    if (ctl2_ && E == 9 * 256) {
        inkk::ctl_cat2_k<9><<<dim3((unsigned) T, 2), 256, 0, s_>>>(x, m, cat_, (int) E);
        if (op_check_) {
            float * c = chk_buf((size_t) T * 2 * E);
            inkk::ctl_cat_k<<<T, 256, 0, s_>>>(x, m, c, (int) E);
            op_cmp(3, cat_, c, (size_t) T * 2 * E, s_);
        }
    } else inkk::ctl_cat_k<<<T, 256, 0, s_>>>(x, m, cat_, (int) E);
    mv(lp.down[ctrl], cat_, hd_, T);
    mv(lp.gain[ctrl], hd_, cg_, T);
    mv(lp.forget[ctrl], hd_, cf_, T);
    inkk::ctl_out_k<<<(unsigned) ((T * E + 255) / 256), 256, 0, s_>>>(x, m, cg_, cf_, out, T * E);
}

// nc (<= 3) controls ctrl0 .. ctrl0 + nc - 1 at T = 1 in two launches (ctl_down_k, ctl_gf_k, grid.y = nc) instead
// of 5 nc (ctl_cat2_k + down + gain + forget + ctl_out_k each); false = not handled (the caller runs control())
bool ink_model::control_n(const float * const * x, const float * const * m, int ctrl0, const ink_loop_layer & lp,
                          float * const * out, int nc, int T) {
    const int64_t E = hp_.n_embd;
    const int R = hp_.gate_rank;
    auto f32 = [](const fast::packed_weight & w) { return w.type == 0 && w.layout == fast::LAYOUT_RAW && ((uintptr_t) w.data) % 16 == 0; };
    if (!ctlf_ || dump || op_old_ || E != 9 * 256 || R % 4 != 0 || R > 3 * 1024 || nc < 1 || nc > 3) return false;
    inkk::ctl_args ca{};
    for (int i = 0; i < nc; i++) {
        const fast::packed_weight & wd = lp.down[ctrl0 + i], & wg = lp.gain[ctrl0 + i], & wf = lp.forget[ctrl0 + i];
        if (!f32(wd) || !f32(wg) || !f32(wf)) return false;
        ca.x[i] = x[i]; ca.m[i] = m[i]; ca.Wd[i] = (const float *) wd.data; ca.Wg[i] = (const float *) wg.data;
        ca.Wf[i] = (const float *) wf.data; ca.hd[i] = hd3_ + (size_t) i * T * R; ca.y[i] = out[i];
    }
    if (T == 1) {
        inkk::ctl_down_k<9><<<dim3((unsigned) ((R + 7) / 8), (unsigned) nc), 256, 0, s_>>>(ca, (int) E, R);
        inkk::ctl_gf_k<<<dim3((unsigned) ((E + 7) / 8), (unsigned) nc), 256, 0, s_>>>(ca, (int) E, R);
    } else {
        inkk::ctl_downT_k<9><<<dim3((unsigned) ((R + 7) / 8), (unsigned) nc), 256, 0, s_>>>(ca, (int) E, R, T);
        inkk::ctl_gfT_k<<<dim3((unsigned) ((E + 7) / 8), (unsigned) nc), 256, 0, s_>>>(ca, (int) E, R, T);
    }
    if (op_check_)
        for (int i = 0; i < nc; i++) {
            float * c = ock(0, (size_t) T * E);
            op_old_ = true; control(x[i], m[i], ctrl0 + i, lp, c, T); op_old_ = false;
            op_cmp(T == 1 ? 8 : 25, out[i], c, (size_t) T * E, s_);
        }
    return true;
}

// expert grouping: group2_k (INK_GRP2=0: group_k); INK_OP_CHECK compares the two over the written groups
void ink_model::group(cudaStream_t ss, const int32_t * sel, int npair, int32_t * grp, int lo, int hi) {
    if (!grp2_ || npair > 64) { inkk::group_k<<<1, 32, 0, ss>>>(sel, npair, grp, lo, hi); return; }
    inkk::group2_k<<<1, 32, 0, ss>>>(sel, npair, grp, lo, hi);
    if (op_check_) {
        const size_t n = 1 + (size_t) npair * (1 + inkk::GMAX);
        int dev = 0; CK(cudaGetDevice(&dev));
        int32_t * c = nullptr; CK(cudaMalloc(&c, n * 4));
        CK(cudaMemcpyAsync(c, grp, n * 4, cudaMemcpyDeviceToDevice, ss));   // the unwritten tail stays equal
        inkk::group_k<<<1, 32, 0, ss>>>(sel, npair, c, lo, hi);
        op_cmp(6, (const float *) grp, (const float *) c, n, ss);
        CK(cudaStreamSynchronize(ss)); cudaFree(c);
    }
}

// one layer visit (b12600 build_layer(il = slot, ip, cur, blocks, messages, loop)) on cur_
void ink_model::visit(int slot, int ip, int T, int pos0, const float * msgs) {
    const auto & h = hp_;
    const int64_t E = h.n_embd, QD = (int64_t) h.n_head * h.head_dim, KD = (int64_t) h.n_head_kv * h.head_dim;
    const int K = h.n_expert_used, H = h.n_head;
    const float conv_s = 1.0f / sqrtf((float) h.n_conv + 1), conv_sd = 1.0f / sqrtf(2.0f * h.n_conv + 1);
    ink_layer & l = L_[ip];
    ink_slot & sl = S_[slot];
    // inkling2-mtp2: vt = this T = 2..8 batch takes the fused verify kernels (forward() decides); fz = a fused path runs
    const bool vt = vt_cur_ && T > 1, fz = T == 1 || vt;
    const int64_t nchw = 2 * KD + 2 * E;
    float * const win = vt && conv_win_ ? conv_win_ + (int64_t) slot * 8 * nchw : nullptr;
    if (tap) tap(slot, cur_, T);
    const int il = slot;   // dump names follow llama's cache slot
    const ink_loop_layer * lp = msgs ? l.loop : nullptr;
    if (msgs && !lp) throw std::runtime_error("ink: messages on a layer without loop controllers");
    auto msg = [&](int c) { return msgs + (int64_t) c * T * E; };
    auto states = [&](const float * cur) {
        std::vector<const float *> v(blocks_.begin(), blocks_.begin() + n_blocks_);
        v.push_back(cur); return v;
    };

    pmark(0);
    // attention inputs: SWA layers mix one, global layers one each for Q, K and V; messages make all three differ
    const float * in[3] = {cur_, cur_, cur_};
    if (l.attn_res_q) {
        mix(states(cur_), l.attn_res_q, l.n_attn_q, mixed_, T);
        for (int j = 0; j < 3; j++) in[j] = mixed_ + (l.swa ? 0 : j) * (int64_t) T * E;
    }
    if (lp) {
        const float * ms[3] = {msg(0), msg(1), msg(2)};
        if (!(fz && control_n(in, ms, 0, *lp, ctl_in_, 3, T)))
            for (int j = 0; j < 3; j++) control(in[j], msg(j), j, *lp, ctl_in_[j], T);
        for (int j = 0; j < 3; j++) in[j] = ctl_in_[j];
    }
    pmark(1);
    const bool three = !l.swa || lp;
    if (rms3f_ && fz && !dump && three && E >= 1024) {   // the three input norms in one launch
        inkk::rms3_args ra{};
        for (int j = 0; j < 3; j++) {
            ra.x[j] = in[j]; ra.y[j] = inp_[j];
            ra.w[j] = l.swa ? l.attn_norm : (j == 0 ? l.q_norm : j == 1 ? l.k_norm : l.v_norm);
        }
        if (T == 1) inkk::rms3_k<<<3, 1024, 0, s_>>>(ra, (int) E, h.eps);
        else inkk::rms3T_k<<<dim3(3, (unsigned) T), 1024, 0, s_>>>(ra, (int) E, h.eps);
        if (op_check_)
            for (int j = 0; j < 3; j++) {
                float * c = ock(0, T * E);
                k::rmsnorm(ra.x[j], ra.w[j], c, T, (int) E, h.eps, s_);
                op_cmp(T == 1 ? 12 : 17, inp_[j], c, T * E, s_);
            }
    } else
    if (l.swa) {
        for (int j = 0; j < (three ? 3 : 1); j++) {
            k::rmsnorm(in[j], l.attn_norm, inp_[j], T, (int) E, h.eps, s_);
            dmp_norm(il, j, in[j], T);
        }
    } else {
        k::rmsnorm(in[0], l.q_norm, inp_[0], T, (int) E, h.eps, s_);
        k::rmsnorm(in[1], l.k_norm, inp_[1], T, (int) E, h.eps, s_);
        k::rmsnorm(in[2], l.v_norm, inp_[2], T, (int) E, h.eps, s_);
        for (int j = 0; j < 3; j++) dmp_norm(il, j, in[j], T);
    }
    const float * xq = inp_[0], * xk = three ? inp_[1] : inp_[0], * xv = three ? inp_[2] : inp_[0];
    float * st = sl.conv_state;
    // Q, K (conv), V (conv), R, sink
    // T = 1: the five Q8_0 projections of the normed inputs in one launch (K and V into their own buffers)
    bool fused = false;
    if (fz && q8f_) {
        const fast::packed_weight * ws[5] = {&l.wq, &l.wk, &l.wv, &l.wrel, &l.wgate};
        const float * xs[5] = {xq, xk, xv, xq, xq};
        float * ys[5] = {q_, kraw_, vraw_, r_, gate_};
        fused = T == 1 ? mv_q8x_multi(ws, xs, ys, 5) : mv_q8xT(ws, xs, ys, 5, T);
    }
    float * kb = fused ? kraw_ : o_, * vb = fused ? vraw_ : o_;
    bool sink_done = false;
    // T = 1 (with the fused projections, K and V in their own buffers): conv K + clip K, conv V + rms V, clip Q,
    // clip R in one launch (post_k) instead of six
    if (fused && postf_ && !dump && h.head_dim == 128 && h.n_rel <= 128) {
        if (!l.swa) { mv(l.kconv_proj, xk, kdyn_, T); mv(l.vconv_proj, xv, vdyn_, T); }
        inkk::post_args a{};
        a.kb = kraw_; a.vb = vraw_; a.st = st; a.kw = l.k_conv; a.vw = l.v_conv; a.kdyn = l.swa ? nullptr : kdyn_;
        a.vdyn = l.swa ? nullptr : vdyn_; a.kvscale = l.swa ? conv_s : conv_sd; a.k = k_; a.v = v_; a.q = q_; a.r = r_;
        a.qs = l.q_clip; a.rs = l.rel_clip; a.pos = l.swa ? nullptr : pos_; a.qc = h.qk_clip; a.rc = h.rel_clip;
        a.floor_ = h.log_floor; a.alpha = h.log_alpha; a.eps = h.eps; a.nkv = h.n_head_kv; a.H = H; a.nrel = h.n_rel;
        const size_t nq = (size_t) T * QD, nr = (size_t) T * H * h.n_rel, ns = (size_t) 2 * KD * 3;
        float * qc = nullptr, * rc = nullptr, * stc = nullptr, * kc = nullptr, * vc = nullptr;
        if (op_check_) {   // inputs of the unfused launches: q / r before the in-place clips, the conv state before the update
            qc = ock(0, nq); rc = ock(nq, nr); stc = ock(nq + nr, ns); kc = ock(nq + nr + ns, T * KD); vc = ock(nq + nr + ns + T * KD, T * KD);
            CK(cudaMemcpyAsync(qc, q_, nq * 4, cudaMemcpyDeviceToDevice, s_)); CK(cudaMemcpyAsync(rc, r_, nr * 4, cudaMemcpyDeviceToDevice, s_));
            CK(cudaMemcpyAsync(stc, st, ns * 4, cudaMemcpyDeviceToDevice, s_));
        }
        // the sink projection (F32 [H][E] on xq) rides along as more blocks (INK_POSTSINK=0: its own matvec launch)
        if (postsink_ && l.sink.type == 0 && l.sink.layout == fast::LAYOUT_RAW && ((uintptr_t) l.sink.data) % 16 == 0 &&
            ((uintptr_t) xq) % 16 == 0 && E % 4 == 0) {
            a.sw = (const float *) l.sink.data; a.sx = xq; a.sy = sk_; a.sn = (int) E; a.nsink = (int) l.sink.n_out;
            sink_done = true;
        }
        if (T == 1) inkk::post_k<<<(unsigned) (2 * h.n_head_kv + 2 * ((H + 3) / 4) + (a.nsink + 3) / 4), 128, 0, s_>>>(a);
        else inkk::postT_k<<<(unsigned) (2 * h.n_head_kv + 2 * ((T * H + 3) / 4) + (a.nsink + 3) / 4), 128, 0, s_>>>(a, T,
            win, win ? win + 8 * KD : nullptr);
        if (op_check_ && sink_done) {
            float * c = ock(nq + nr + ns + 2 * T * KD, (size_t) T * l.sink.n_out);
            mv(l.sink, xq, c, T);
            op_cmp(T == 1 ? 15 : 18, sk_, c, (size_t) T * l.sink.n_out, s_);
        }
        if (op_check_) {
            inkk::conv_k<<<(unsigned) ((KD + 127) / 128), 128, 0, s_>>>(kraw_, stc, l.k_conv, a.kdyn, h.n_head_kv, kc, T, (int) KD, a.kvscale);
            inkk::conv_k<<<(unsigned) ((KD + 127) / 128), 128, 0, s_>>>(vraw_, stc + KD * 3, l.v_conv, a.vdyn, h.n_head_kv, vc, T, (int) KD, a.kvscale);
            int rows = T * H;
            inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(qc, rows, 128, H, l.q_clip, h.qk_clip, a.pos, h.log_floor, h.log_alpha);
            rows = T * h.n_head_kv;
            inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(kc, rows, 128, h.n_head_kv, nullptr, h.qk_clip, nullptr, h.log_floor, h.log_alpha);
            k::rmsnorm(vc, nullptr, vc, (int64_t) T * h.n_head_kv, 128, h.eps, s_);
            rows = T * H;
            inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(rc, rows, h.n_rel, H, l.rel_clip, h.rel_clip, a.pos, h.log_floor, h.log_alpha);
            const int id = T == 1 ? 9 : 18;
            op_cmp(id, q_, qc, nq, s_); op_cmp(id, r_, rc, nr, s_); op_cmp(id, st, stc, ns, s_);
            op_cmp(id, k_, kc, T * KD, s_); op_cmp(id, v_, vc, T * KD, s_);
        }
    } else {
    if (!fused) { mv(l.wq, xq, q_, T); mv(l.wk, xk, o_, T); }
    if (!l.swa) mv(l.kconv_proj, xk, kdyn_, T);
    if (conv_tap) conv_tap(slot, 0, kb, (int) KD, T);
    inkk::conv_k<<<(unsigned) ((KD + 127) / 128), 128, 0, s_>>>(kb, st, l.k_conv, l.swa ? nullptr : kdyn_, h.n_head_kv,
                                                                k_, T, (int) KD, l.swa ? conv_s : conv_sd);
    if (!fused) mv(l.wv, xv, o_, T);
    if (!l.swa) mv(l.vconv_proj, xv, vdyn_, T);
    if (conv_tap) conv_tap(slot, 1, vb, (int) KD, T);
    inkk::conv_k<<<(unsigned) ((KD + 127) / 128), 128, 0, s_>>>(vb, st + KD * 3, l.v_conv, l.swa ? nullptr : vdyn_, h.n_head_kv,
                                                                v_, T, (int) KD, l.swa ? conv_s : conv_sd);
    if (!fused) mv(l.wrel, xq, r_, T);
    {
        const int32_t * tp = l.swa ? nullptr : pos_;
        int rows = T * H;
        inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(q_, rows, 128, H, l.q_clip, h.qk_clip, tp, h.log_floor, h.log_alpha);
        rows = T * h.n_head_kv;
        inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(k_, rows, 128, h.n_head_kv, nullptr, h.qk_clip, nullptr, h.log_floor, h.log_alpha);
        k::rmsnorm(v_, nullptr, v_, (int64_t) T * h.n_head_kv, 128, h.eps, s_);
        rows = T * H;
        inkk::clip_k<<<(rows + 3) / 4, 128, 0, s_>>>(r_, rows, h.n_rel, H, l.rel_clip, h.rel_clip, tp, h.log_floor, h.log_alpha);
    }
    }
    dmp("Qcur", il, 0, q_, 128, H, T); dmp("Kcur", il, 0, k_, 128, h.n_head_kv, T);
    dmp("Vcur", il, 0, v_, 128, h.n_head_kv, T); dmp("Rcur", il, 0, r_, h.n_rel, H, T);
    pmark(2);
    if (!sink_done) mv(l.sink, xq, sk_, T);
    // KV rows at the device positions pos_ (no host pos0 in the launch: a captured decode step replays at any position)
    // write-first unless a SWA batch could overwrite ring rows its own queries still read (T > rows - window + 1 once the
    // ring wraps); then the prefill kernel reads the batch's keys from k_ / v_ and the ring is written afterwards
    const bool early = !l.swa || pos0 + T <= sl.rows || T <= sl.rows - h.n_swa + 1;
    const dim3 kvg((unsigned) ((KD + 255) / 256), (unsigned) std::min(T, sl.rows));
    if (early) {
        if (sl.rows >= n_ctx_)
            inkk::kv_put_k<<<dim3((unsigned) ((KD + 255) / 256), (unsigned) T), 256, 0, s_>>>(k_, v_, sl.kc, sl.vc, pos_, (int) KD);
        else inka::kv_ring_put_k<<<kvg, 256, 0, s_>>>(k_, v_, sl.kc, sl.vc, pos_, (int) KD, sl.rows, T - (int) kvg.y);
    }
    const int ext = l.swa ? h.n_swa : h.rel_extent, swa = l.swa ? h.n_swa : 0;
    const float ascale = 1.0f / sqrtf((float) h.head_dim);
    if (lmode_) {
        if (h.n_head != 3 * h.n_head_kv) throw std::runtime_error("ink: long-context attention assumes 3 query heads per KV head");
        const bool is_ring = sl.rows < n_ctx_;
        if (T <= LC_TSPLIT && early) {
            const int G = l.swa ? g_swa_ : g_glob_;
            if (is_ring)
                inka::attn_split_k<3, true><<<dim3((unsigned) h.n_head_kv, (unsigned) G, (unsigned) T), 128, 0, s_>>>(
                    q_, r_, sk_, sl.kc, sl.vc, sl.rows, l.rel_bias, ext, swa, ascale, pos_, H, h.n_head_kv, part_, cnt_, att_);
            else
                inka::attn_split_k<3, false><<<dim3((unsigned) h.n_head_kv, (unsigned) G, (unsigned) T), 128, 0, s_>>>(
                    q_, r_, sk_, sl.kc, sl.vc, sl.rows, l.rel_bias, ext, swa, ascale, pos_, H, h.n_head_kv, part_, cnt_, att_);
        } else {
            if (capturing_) throw std::runtime_error("ink: long-mode prefill is not graph-capturable");
            if (is_ring)
                inka::attn_pf_k<true><<<dim3((unsigned) H, (unsigned) ((T + inka::BQ - 1) / inka::BQ)), 128, 0, s_>>>(
                    q_, r_, sk_, sl.kc, sl.vc, sl.rows, k_, v_, early ? -1 : pos0, l.rel_bias, ext, swa, ascale, pos0, T, H,
                    h.n_head_kv, att_);
            else
                inka::attn_pf_k<false><<<dim3((unsigned) H, (unsigned) ((T + inka::BQ - 1) / inka::BQ)), 128, 0, s_>>>(
                    q_, r_, sk_, sl.kc, sl.vc, sl.rows, k_, v_, early ? -1 : pos0, l.rel_bias, ext, swa, ascale, pos0, T, H,
                    h.n_head_kv, att_);
        }
        if (!early) inka::kv_ring_put_k<<<kvg, 256, 0, s_>>>(k_, v_, sl.kc, sl.vc, pos_, (int) KD, sl.rows, T - (int) kvg.y);
        if (op_check_) {   // vs attn_k on short enough contexts (its scores live in smem at absolute positions)
            if (early && (size_t) (pos0 + T) * 4 <= 48 * 1024 && pos0 + T <= sl.rows) {
                float * c = chk_buf((size_t) T * QD);
                inkk::attn_k<<<dim3(H, T), 128, (size_t) (pos0 + T) * 4, s_>>>(q_, r_, sk_, sl.kc, sl.vc, l.rel_bias, ext, swa,
                                                                               c, T, pos0, H, h.n_head_kv, ascale, nullptr, 0, pos_);
                const size_t n = (size_t) T * QD;
                std::vector<float> ha(n), hb(n);
                CK(cudaMemcpyAsync(ha.data(), att_, n * 4, cudaMemcpyDeviceToHost, s_));
                CK(cudaMemcpyAsync(hb.data(), c, n * 4, cudaMemcpyDeviceToHost, s_));
                CK(cudaStreamSynchronize(s_));
                double mx = 0, md = 0;
                for (size_t i = 0; i < n; i++) { mx = std::max(mx, (double) fabsf(hb[i])); md = std::max(md, (double) fabsf(ha[i] - hb[i])); }
                lc_checks_++; lc_maxerr_ = std::max(lc_maxerr_, md / std::max(mx, 1e-30));
            }
        }
    } else {
        const int npad = dump ? ((pos0 + T + 255) / 256) * 256 : 0;
        float * probs = nullptr;
        if (dump) { CK(cudaMalloc(&probs, (size_t) H * T * npad * 4)); }
        // scores in shared memory: [pos0 + T] eagerly, [lc_thr_] when captured (the short-mode graph covers every
        // position below lc_thr_; long mode has its own graph)
        const size_t sm = (size_t) (capturing_ ? lc_thr_ : pos0 + T) * 4;
        if (sm > 48 * 1024) throw std::runtime_error("ink: attention keeps scores in shared memory (ctx <= 12K)");
        if (attn2_ && !probs) {
            inkk::attn2_k<<<dim3(H, T), 128, sm, s_>>>(q_, r_, sk_, sl.kc, sl.vc, l.rel_bias, l.swa ? h.n_swa : h.rel_extent,
                                                       l.swa ? h.n_swa : 0, att_, T, H, h.n_head_kv,
                                                       1.0f / sqrtf((float) h.head_dim), pos_);
            if (op_check_) {
                float * c = chk_buf((size_t) T * QD);
                inkk::attn_k<<<dim3(H, T), 128, sm, s_>>>(q_, r_, sk_, sl.kc, sl.vc, l.rel_bias, l.swa ? h.n_swa : h.rel_extent,
                                                          l.swa ? h.n_swa : 0, c, T, pos0, H, h.n_head_kv,
                                                          1.0f / sqrtf((float) h.head_dim), nullptr, 0, pos_);
                op_cmp(2, att_, c, (size_t) T * QD, s_);
            }
        } else
        inkk::attn_k<<<dim3(H, T), 128, sm, s_>>>(q_, r_, sk_, sl.kc, sl.vc, l.rel_bias, l.swa ? h.n_swa : h.rel_extent,
                                                  l.swa ? h.n_swa : 0, att_, T, pos0, H, h.n_head_kv,
                                                  1.0f / sqrtf((float) h.head_dim), probs, npad, pos_);
        if (probs) { dmp("kq_soft_max", il, 0, probs, npad, T, H); CK(cudaFree(probs)); }
    }
    dmp("kqv_out", il, 0, att_, QD, T);
    if (!fused) mv(l.wgate, xq, gate_, T);
    k::sigmoid_mul(att_, gate_, (int64_t) T * QD, s_);
    mv(l.wo, att_, o_, T);
    if (resf_ && fz && !dump) {   // post_conv + residual in one launch (attn_res_k) instead of three
        float * blk = nullptr;
        if (ip % h.block_size == 0) {
            if (n_blocks_ >= (int) blocks_.size()) throw std::runtime_error("ink: too many blocks");
            blk = blocks_[n_blocks_++];
        }
        float * oc = nullptr, * stc = nullptr, * fc = nullptr;
        const int64_t TE = T * E;
        if (op_check_) {
            oc = ock(0, TE); stc = ock(TE, E * 3); fc = ock(TE + 3 * E, TE);
            CK(cudaMemcpyAsync(oc, o_, TE * 4, cudaMemcpyDeviceToDevice, s_));
            CK(cudaMemcpyAsync(stc, st + 2 * KD * 3, E * 3 * 4, cudaMemcpyDeviceToDevice, s_));
        }
        if (T == 1) inkk::attn_res_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(o_, st + 2 * KD * 3, l.post_conv, conv_s, cur_, ffn_in_, blk, (int) E);
        else inkk::attn_resT_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(o_, st + 2 * KD * 3, l.post_conv, conv_s, cur_, ffn_in_,
                                                                              blk, (int) E, T, win ? win + 16 * KD : nullptr);
        if (op_check_) {
            const int id = T == 1 ? 10 : 19;
            inkk::conv_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(oc, stc, l.post_conv, nullptr, 1, oc, T, (int) E, conv_s);
            if (blk) CK(cudaMemcpyAsync(fc, oc, TE * 4, cudaMemcpyDeviceToDevice, s_));
            else { CK(cudaMemcpyAsync(fc, cur_, TE * 4, cudaMemcpyDeviceToDevice, s_)); k::add(fc, oc, TE, s_); }
            op_cmp(id, o_, oc, TE, s_); op_cmp(id, st + 2 * KD * 3, stc, E * 3, s_); op_cmp(id, ffn_in_, fc, TE, s_);
            if (blk) op_cmp(id, blk, cur_, TE, s_);
        }
    } else {
    if (conv_tap) conv_tap(slot, 2, o_, (int) E, T);
    inkk::conv_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(o_, st + 2 * KD * 3, l.post_conv, nullptr, 1, o_, T, (int) E, conv_s);
    dmp("attn_out", il, 0, o_, E, T);
    // block residuals
    if (ip % h.block_size == 0) {
        if (n_blocks_ >= (int) blocks_.size()) throw std::runtime_error("ink: too many blocks");
        CK(cudaMemcpyAsync(blocks_[n_blocks_++], cur_, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s_));
        CK(cudaMemcpyAsync(ffn_in_, o_, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s_));
    } else {
        CK(cudaMemcpyAsync(ffn_in_, cur_, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s_));
        k::add(ffn_in_, o_, (int64_t) T * E, s_);
    }
    }
    dmp("ffn_inp", il, 0, ffn_in_, E, T);
    pmark(3);
    // MoE
    mix(states(ffn_in_), l.ffn_res_q, 1, mixed_, T);
    const float * fx = mixed_;
    if (lp) { control(mixed_, msg(3), 3, *lp, ffn_ctl_, T); fx = ffn_ctl_; }
    const bool rtr = rtrf_ && fz && !dump && grouped_ && !router_check_ && E == 9 * 256 && l.router.type == 0 &&
                     l.router.layout == fast::LAYOUT_RAW && ((uintptr_t) l.router.data) % 16 == 0 && h.n_expert <= 128 &&
                     h.n_expert % 8 == 0;
    // (INK_RGRP=0 off): rtr_k also builds the expert groups (no group2_k launches), and with 2 GPUs it writes h,
    // the ids and GPU 1's groups into one exchange buffer xb_ = [E h][K ids][GPU 1 groups]: one peer copy instead of two
    const bool rgrp = rtr && rgrpf_ && K <= 32;
    float * hp = h_; int32_t * selp = sel_;
    if (rgrp && ngpu_ > 1) { hp = xb_; selp = (int32_t *) (xb_ + T * E); }
    if (rtr) {   // ffn_norm + router matvec + router_w_k in one launch (rtr_k)
        auto L = [&](auto nwb) {
            constexpr int NWB = decltype(nwb)::value;
            if (T == 1)
            inkk::rtr_k<9, NWB><<<(unsigned) (h.n_expert / NWB), 32 * NWB, 0, s_>>>(fx, l.ffn_norm, hp, (const float *) l.router.data,
                logit_, l.exp_b, probs_, selp, wsel_, h.n_expert, K, h.w_scale, h.eps, ticket_, rgrp ? grp_ : nullptr,
                rgrp && ngpu_ > 1 ? (int32_t *) (xb_ + E + K) : nullptr, split_);
            else
            inkk::rtrT_k<9, NWB><<<(unsigned) (h.n_expert / NWB), 32 * NWB, 0, s_>>>(fx, l.ffn_norm, hp, (const float *) l.router.data,
                logit_, l.exp_b, probs_, selp, wsel_, h.n_expert, K, h.w_scale, h.eps, ticket_, rgrp ? grp_ : nullptr,
                rgrp && ngpu_ > 1 ? (int32_t *) (xb_ + T * E + T * K) : nullptr, split_, T);
        };
        if (rtr_nwb_ == 8) L(std::integral_constant<int, 8>()); else if (rtr_nwb_ == 4) L(std::integral_constant<int, 4>());
        else if (rtr_nwb_ == 1) L(std::integral_constant<int, 1>()); else L(std::integral_constant<int, 2>());
        if (op_check_) {
            const int NE = h.n_expert;
            const int64_t TE = T * E, TN = T * NE, TK = T * K;
            float * hc = ock(0, TE), * lc = ock(TE, TN), * pc = ock(TE + TN, TN), * sc = ock(TE + 2 * TN, TK), * wc = ock(TE + 2 * TN + TK, TK);
            k::rmsnorm(fx, l.ffn_norm, hc, T, (int) E, h.eps, s_);
            mv(l.router, hc, lc, T);
            inkk::router_w_k<<<(T + 3) / 4, 128, 0, s_>>>(lc, l.exp_b, pc, (int32_t *) sc, wc, T, NE, K, h.w_scale);
            const int id = T == 1 ? 13 : 20;
            op_cmp(id, hp, hc, TE, s_); op_cmp(id, logit_, lc, TN, s_); op_cmp(id, probs_, pc, TN, s_);
            op_cmp(id, (const float *) selp, sc, TK, s_); op_cmp(id, wsel_, wc, TK, s_);
            if (rgrp)   // the groups vs group2_k on the same ids (copy first: the unwritten tail stays equal)
                for (int part = 0; part < (ngpu_ > 1 ? 2 : 1); part++) {
                    const size_t ng = 1 + (size_t) TK * (1 + inkk::GMAX);
                    int32_t * g = part ? (int32_t *) (xb_ + TE + TK) : grp_;
                    int32_t * c = (int32_t *) ock(TE + 2 * TN + 2 * TK, ng);
                    CK(cudaMemcpyAsync(c, g, ng * 4, cudaMemcpyDeviceToDevice, s_));
                    inkk::group2_k<<<1, 32, 0, s_>>>(selp, (int) TK, c, part ? split_ : 0, part ? h.n_expert : split_);
                    op_cmp(T == 1 ? 14 : 20, (const float *) g, (const float *) c, ng, s_);
                }
        }
    } else {
    k::rmsnorm(fx, l.ffn_norm, h_, T, (int) E, h.eps, s_);
    dmp_norm(il, three ? 3 : 1, fx, T);
    mv(l.router, h_, logit_, T);
    dmp("ffn_moe_logits", il, 0, logit_, h.n_expert, T);
    if (grouped_) inkk::router_w_k<<<(T + 3) / 4, 128, 0, s_>>>(logit_, l.exp_b, probs_, sel_, wsel_, T, h.n_expert, K, h.w_scale);
    else inkk::router_k<<<(T + 31) / 32, 32, 0, s_>>>(logit_, l.exp_b, probs_, sel_, wsel_, T, h.n_expert, K, h.w_scale);
    }
    if (grouped_ && router_check_) {   // INK_ROUTER_CHECK=1: router_w_k must equal router_k bit for bit (debug, syncs)
        const size_t ns = (size_t) T * K, np = (size_t) T * h.n_expert;
        int32_t * s2 = nullptr; float * w2 = nullptr, * p2 = nullptr;
        CK(cudaMalloc(&s2, ns * 4)); CK(cudaMalloc(&w2, ns * 4)); CK(cudaMalloc(&p2, np * 4));
        inkk::router_k<<<(T + 31) / 32, 32, 0, s_>>>(logit_, l.exp_b, p2, s2, w2, T, h.n_expert, K, h.w_scale);
        std::vector<char> a(ns * 8 + np * 4), b(a.size());
        CK(cudaMemcpyAsync(a.data(), sel_, ns * 4, cudaMemcpyDeviceToHost, s_)); CK(cudaMemcpyAsync(a.data() + ns * 4, wsel_, ns * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaMemcpyAsync(a.data() + ns * 8, probs_, np * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaMemcpyAsync(b.data(), s2, ns * 4, cudaMemcpyDeviceToHost, s_)); CK(cudaMemcpyAsync(b.data() + ns * 4, w2, ns * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaMemcpyAsync(b.data() + ns * 8, p2, np * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaStreamSynchronize(s_));
        router_checks_++;
        if (memcmp(a.data(), b.data(), a.size())) { router_mismatch_++; fprintf(stderr, "ink: router mismatch slot %d T %d\n", slot, T); }
        cudaFree(s2); cudaFree(w2); cudaFree(p2);
    }
    dmp("ffn_moe_probs", il, 0, probs_, h.n_expert, T);
    std::vector<int32_t> sel;
    if (!grouped_) {
        sel.resize((size_t) T * K);
        CK(cudaMemcpyAsync(sel.data(), sel_, sel.size() * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaStreamSynchronize(s_));
    }
    if (dump) {
        const int nsel = T * K;
        float * f = nullptr; CK(cudaMalloc(&f, (size_t) nsel * 4));
        inkk::i2f_k<<<(unsigned) ((nsel + 255) / 256), 256, 0, s_>>>(sel_, f, nsel);
        dmp("ffn_moe_topk", il, 0, f, K, T); CK(cudaFree(f));
        dmp("ffn_moe_weights_scaled", il, 0, wsel_, 1, K, T);
    }
    pmark(4);
    if (sel_f_ && !capturing_) {   // INK_SEL_LOG (debug, syncs): slot, pos0, T, then the T x K expert ids
        std::vector<int32_t> hs((size_t) 3 + (size_t) T * K);
        hs[0] = slot; hs[1] = pos0; hs[2] = T;
        CK(cudaMemcpyAsync(hs.data() + 3, selp, (size_t) T * K * 4, cudaMemcpyDeviceToHost, s_));
        CK(cudaStreamSynchronize(s_));
        fwrite(hs.data(), 4, hs.size(), sel_f_);
    }
    const int F = h.n_ff_exp;
    // grouped experts [lo, hi) on stream ss: gate_up, SITU, down into dn (pair rows); chunks of GMAX tokens
    auto run_experts = [&](cudaStream_t ss, int32_t * grp, const int32_t * sl, const float * hx, float * gu, float * act,
                           float * dn, const void * Wgu, const void * Wdn, int lo, int hi) {
        bool fused_situ = false;   // gmv_q5k2_k wrote act (T = 1)
        if (ss == s_ && ngpu_ > 1) pmark(8);   // INK_PROF: GPU 1's whole half (+exchange) lands in section 4
        if (pf_ && T >= pf_min_t_ && (ss == s_ ? pft_ : pft1_)) {
            // prefill: pairs grouped by expert once, then gate_up (+ SITU) and down as per-expert GEMM tiles. T <= GMAX
            // (decode, MTP verify) never comes here: the grouped matvecs below run unchanged.
            int32_t * tab = ss == s_ ? pft_ : pft1_;
            const int np = T * K;
            inkk::pf_route_k<<<1, 256, 0, ss>>>(sl, np, lo, hi, tab, pf_maxt_);
            const unsigned nty = (unsigned) std::min(pf_maxt_, (np + inkk::PBM - 1) / inkk::PBM + (hi - lo));
            float * gy = dump ? gu : nullptr;   // gate_up rows only for the ffn_moe_gate_up dump
            const char * wg = (const char *) Wgu, * wd = (const char *) Wdn;
            const dim3 gg((unsigned) (F / 64), nty), dg((unsigned) (E / inkk::PBN), nty);
            if (l.gu_perm) inkk::pfg_k<1><<<gg, inkk::PTH, 0, ss>>>(wg, l.gu_eb, (int) E, F, tab, pf_maxt_, K, hx, gy, act, h.situ_beta, h.situ_lin);
            else inkk::pfg_k<0><<<gg, inkk::PTH, 0, ss>>>(wg, l.gu_eb, (int) E, F, tab, pf_maxt_, K, hx, gy, act, h.situ_beta, h.situ_lin);
            if (ss == s_ && ngpu_ > 1) pmark(9);
            if (l.dn_perm) inkk::pfg_k<3><<<dg, inkk::PTH, 0, ss>>>(wd, l.dn_eb, F, (int) E, tab, pf_maxt_, 1, act, dn, nullptr, 0.0f, 0.0f);
            else inkk::pfg_k<2><<<dg, inkk::PTH, 0, ss>>>(wd, l.dn_eb, F, (int) E, tab, pf_maxt_, 1, act, dn, nullptr, 0.0f, 0.0f);
            return;
        }
        for (int t0 = 0; t0 < T; t0 += inkk::GMAX) {
            const int n = std::min(inkk::GMAX, T - t0);
            if (!rgrp) group(ss, sl + (int64_t) t0 * K, n * K, grp, lo, hi);
            const dim3 gd((unsigned) (2 * F / 8), (unsigned) (n * K));
            float * yo = gu + (int64_t) t0 * K * 2 * F;
            const bool pe = prof_on_ && ss == s_;
            if (pe) CK(cudaEventRecord(pev_[0], ss));
            float * gchk = (float *) gu_chk_[ss == s_ ? 0 : 1];
            const size_t gun = (size_t) n * K * 2 * F;
            if (l.gu_perm && n == 1 && gu2_ && F % 8 == 0) {
                // the fused SITU only when the whole batch is this one chunk (T = 1): a prefill whose last GMAX chunk
                // has one token also lands here, and fused_situ would skip situ_k for the earlier chunks' pairs
                const bool situ1 = gu2_situ_ && T == 1;
                {
                    auto L = [&](auto situ, auto xg, auto minb) {
                        inkk::gmv_q5k2_k<9, decltype(situ)::value, decltype(xg)::value, decltype(minb)::value>
                            <<<dim3((unsigned) (F / 8), (unsigned) (n * K)), 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp,
                            hx + (int64_t) t0 * E, yo, act + (int64_t) t0 * K * F, h.situ_beta, h.situ_lin);
                    };
                    using B0 = std::false_type; using B1 = std::true_type;
                    using M1 = std::integral_constant<int, 1>; using M4 = std::integral_constant<int, 4>;
                    auto L2 = [&](auto situ) {
                        if (gu2_xg_) { if (gu2_minb_ == 4) L(situ, B1(), M4()); else L(situ, B1(), M1()); }
                        else { if (gu2_minb_ == 4) L(situ, B0(), M4()); else L(situ, B0(), M1()); }
                    };
                    if (situ1) L2(B1()); else L2(B0());
                }
                fused_situ = situ1;
                if (op_check_) {   // gate_up rows vs gmv_q5k1_k (copy trick: both write the owned pair rows only), act vs situ_k
                    CK(cudaMemcpyAsync(gchk, yo, gun * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q5k1_k<9><<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, gchk, K);
                    op_cmp(4, yo, gchk, gun, ss);
                    float * ac = chk_buf((size_t) n * K * F);
                    inkk::situ_k<<<(unsigned) (((int64_t) n * K * F + 255) / 256), 256, 0, ss>>>(gchk, ac, (int64_t) n * K, F, h.situ_beta, h.situ_lin);
                    if (situ1) op_cmp_rows(7, act + (int64_t) t0 * K * F, ac, F, sl + (int64_t) t0 * K, n * K, lo, hi, ss);
                }
            }
            else if (vt && l.gu_perm && F % 8 == 0 && T == n) {
                // inkling2-mtp2: T = 2..8, every expert's pairs in one block row, SITU fused (the whole batch is this chunk)
                const int nck = (T + vt_pb_ - 1) / vt_pb_;
                const dim3 gq((unsigned) (F / 8 * nck), (unsigned) (vt_gy_ > 0 ? std::min(n * K, vt_gy_) : n * K));
                const dim3 gp((unsigned) ((F / 8 + vt_nr_ - 1) / std::max(vt_nr_, 1) * nck), (unsigned) (n * K));
                auto P = [&](auto pb, auto nr) {
                    inkk::gmv_q5kP_k<9, decltype(pb)::value, decltype(nr)::value><<<gp, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp,
                        hx, yo, act, h.situ_beta, h.situ_lin, K, nck);
                };
                using J1 = std::integral_constant<int, 1>; using J2 = std::integral_constant<int, 2>; using J4 = std::integral_constant<int, 4>;
                using J8 = std::integral_constant<int, 8>;
                if (vt_hyb_ && T > 1) {   // INK_VT_HYB: single-pair experts at PB 1 (T = 1 cost), the others at PB 2
                    const unsigned gy = (unsigned) (vt_gy_ > 0 ? std::min(n * K, vt_gy_) : n * K);
                    const int nc2 = (T + 1) / 2;
                    inkk::gmv_q5kT_k<9, 1, 4><<<dim3((unsigned) (F / 8), gy), 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, 1, 1);
                    inkk::gmv_q5kT_k<9, 2, 3><<<dim3((unsigned) (F / 8 * nc2), gy), 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, nc2, 2);
                }
                else if (vt_nr_ == 8) { if (vt_pb_ == 1) P(J1(), J8()); else if (vt_pb_ == 4) P(J4(), J8()); else P(J2(), J8()); }
                else if (vt_nr_ > 0) { if (vt_pb_ == 1) P(J1(), J4()); else if (vt_pb_ == 4) P(J4(), J4()); else P(J2(), J4()); }
                else if (vt_pb_ == 1) inkk::gmv_q5kT_k<9, 1, 4><<<gq, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, nck);
                else if (vt_pb_ == 4) inkk::gmv_q5kT_k<9, 4, 2><<<gq, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, nck);
                else if (vt_gminb_ == 4) inkk::gmv_q5kT_k<9, 2, 4><<<gq, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, nck);
                else inkk::gmv_q5kT_k<9, 2, 3><<<gq, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, F, grp, hx, yo, act, h.situ_beta, h.situ_lin, K, nck);
                fused_situ = true;
                if (op_check_) {   // gate_up rows vs gmv_q5kp_k (the unfused T > 1 kernel, copy trick), act rows vs situ_k
                    CK(cudaMemcpyAsync(gchk, yo, gun * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q5kp_k<9><<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx, gchk, K);
                    op_cmp_rows(21, yo, gchk, 2 * F, sl, n * K, lo, hi, ss);
                    float * ac = chk_buf((size_t) n * K * F);
                    inkk::situ_k<<<(unsigned) (((int64_t) n * K * F + 255) / 256), 256, 0, ss>>>(gchk, ac, (int64_t) n * K, F, h.situ_beta, h.situ_lin);
                    op_cmp_rows(22, act, ac, F, sl, n * K, lo, hi, ss);
                }
            }
            else if (l.gu_perm && n == 1 && ex1_) {
                inkk::gmv_q5k1_k<9><<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, yo, K);
                if (op_check_) {   // the unfused kernel over a copy: unowned pair rows stay equal, owned rows must match
                    CK(cudaMemcpyAsync(gchk, yo, gun * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q5kp_k<9><<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, gchk, K);
                    op_cmp(4, yo, gchk, gun, ss);
                }
            }
            else if (l.gu_perm) inkk::gmv_q5kp_k<9><<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, yo, K);
            else inkk::gmv_q5k_k<<<gd, 256, 0, ss>>>((const char *) Wgu, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, yo, K);
            if (pe) {   // INK_PROF: device time of the GPU 0 gate_up kernel alone
                CK(cudaEventRecord(pev_[1], ss)); CK(cudaEventSynchronize(pev_[1]));
                float ms = 0; CK(cudaEventElapsedTime(&ms, pev_[0], pev_[1])); prof_gu_ += ms; prof_gun_++;
            }
            if (gu_check_) {   // same grp, raw layout, into dn (free until the down pass): rows of the owned pairs must match
                const char * Wo = (const char *) l.gate_up_old;
                float * yc = (float *) gu_chk_[ss == s_ ? 0 : 1];
                inkk::gmv_q5k_k<<<gd, 256, 0, ss>>>(Wo, l.gu_eb, (int) E, 2 * F, grp, hx + (int64_t) t0 * E, yc, K);
                std::vector<int32_t> hs((size_t) n * K);
                std::vector<float> a((size_t) n * K * 2 * F), c(a.size());
                CK(cudaMemcpyAsync(hs.data(), sl + (int64_t) t0 * K, hs.size() * 4, cudaMemcpyDeviceToHost, ss));
                CK(cudaMemcpyAsync(a.data(), yo, a.size() * 4, cudaMemcpyDeviceToHost, ss));
                CK(cudaMemcpyAsync(c.data(), yc, c.size() * 4, cudaMemcpyDeviceToHost, ss));
                CK(cudaStreamSynchronize(ss));
                for (int p = 0; p < n * K; p++) {
                    if (hs[p] < lo || hs[p] >= hi) continue;
                    gu_checks_++;
                    if (memcmp(&a[(size_t) p * 2 * F], &c[(size_t) p * 2 * F], (size_t) 2 * F * 4)) gu_mismatch_++;
                }
            }
        }
        if (ss == s_ && ngpu_ > 1) pmark(9);
        if (!fused_situ)
            inkk::situ_k<<<(unsigned) (((int64_t) T * K * F + 255) / 256), 256, 0, ss>>>(gu, act, (int64_t) T * K, F, h.situ_beta, h.situ_lin);
        for (int t0 = 0; t0 < T; t0 += inkk::GMAX) {
            const int n = std::min(inkk::GMAX, T - t0);
            if (T > inkk::GMAX) group(ss, sl + (int64_t) t0 * K, n * K, grp, lo, hi);
            const dim3 dg((unsigned) (E / 8), (unsigned) (n * K));
            float * dy = dn + (int64_t) t0 * K * E;
            if (n == 1 && l.dn_perm) {
                auto L = [&](auto rw) {
                    constexpr int RW = decltype(rw)::value;
                    inkk::gmv_q512_k<36, RW><<<dim3((unsigned) ((E + 8 * RW - 1) / (8 * RW)), (unsigned) (n * K)), 256, 0, ss>>>(
                        (const char *) Wdn, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, dy);
                };
                if (dn2_rw_ == 1) L(std::integral_constant<int, 1>()); else if (dn2_rw_ == 4) L(std::integral_constant<int, 4>());
                else L(std::integral_constant<int, 2>());
                if (op_check_) {   // vs gmv_q51_k on the raw image (copy trick as below)
                    float * gchk = (float *) gu_chk_[ss == s_ ? 0 : 1];
                    const size_t dnn = (size_t) n * K * E;
                    const void * Wo = ss == s_ ? l.down_old : l.down_old1;
                    CK(cudaMemcpyAsync(gchk, dy, dnn * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q51_k<false><<<dg, 256, 0, ss>>>((const char *) Wo, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, gchk);
                    op_cmp(5, dy, gchk, dnn, ss);
                }
            } else if (vt && l.dn_perm && F == 36 * 32 && T == n) {
                const int nck = (T + vt_dpb_ - 1) / vt_dpb_;
                auto L = [&](auto rw, auto pb) {
                    constexpr int RW = decltype(rw)::value, PB = decltype(pb)::value;
                    inkk::gmv_q51T_k<36, RW, PB><<<dim3((unsigned) ((E + 8 * RW - 1) / (8 * RW) * nck),
                                                        (unsigned) (vt_gy_ > 0 ? std::min(n * K, vt_gy_) : n * K)), 256, 0, ss>>>(
                        (const char *) Wdn, l.dn_eb, F, (int) E, grp, act, dy, nck);
                };
                using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>; using I4 = std::integral_constant<int, 4>;
                using I8 = std::integral_constant<int, 8>;
                auto P = [&](auto pb, auto nr) {
                    constexpr int PB = decltype(pb)::value, NR = decltype(nr)::value;
                    const unsigned tiles = (unsigned) ((E + 16 - 1) / 16);
                    inkk::gmv_q51P_k<36, 2, PB, NR><<<dim3((tiles + NR - 1) / NR * nck, (unsigned) (n * K)), 256, 0, ss>>>(
                        (const char *) Wdn, l.dn_eb, F, (int) E, grp, act, dy, nck);
                };
                if (vt_hyb_ && T > 1) {
                    const unsigned gy = (unsigned) (vt_gy_ > 0 ? std::min(n * K, vt_gy_) : n * K), tiles = (unsigned) ((E + 15) / 16);
                    const int nc2 = (T + 1) / 2;
                    inkk::gmv_q51T_k<36, 2, 1><<<dim3(tiles, gy), 256, 0, ss>>>((const char *) Wdn, l.dn_eb, F, (int) E, grp, act, dy, 1, 1);
                    inkk::gmv_q51T_k<36, 2, 2><<<dim3(tiles * nc2, gy), 256, 0, ss>>>((const char *) Wdn, l.dn_eb, F, (int) E, grp, act, dy, nc2, 2);
                }
                else if (vt_nr_ == 8) { if (vt_dpb_ == 1) P(I1(), I8()); else if (vt_dpb_ == 4) P(I4(), I8()); else P(I2(), I8()); }
                else if (vt_nr_ > 0) { if (vt_dpb_ == 1) P(I1(), I4()); else if (vt_dpb_ == 4) P(I4(), I4()); else P(I2(), I4()); }
                else if (vt_drw_ == 1) { if (vt_dpb_ == 1) L(I1(), I1()); else if (vt_dpb_ == 4) L(I1(), I4()); else L(I1(), I2()); }
                else { if (vt_dpb_ == 1) L(I2(), I1()); else if (vt_dpb_ == 4) L(I2(), I4()); else L(I2(), I2()); }
                if (op_check_) {   // vs gmv_q51_k<true> (the unfused T > 1 kernel on the same layout), copy trick
                    float * gchk = (float *) gu_chk_[ss == s_ ? 0 : 1];
                    const size_t dnn = (size_t) n * K * E;
                    CK(cudaMemcpyAsync(gchk, dy, dnn * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q51_k<true><<<dg, 256, 0, ss>>>((const char *) Wdn, l.dn_eb, F, (int) E, grp, act, gchk);
                    op_cmp_rows(23, dy, gchk, (int) E, sl, n * K, lo, hi, ss);
                }
            } else if (n == 1 && ex1_ && !l.dn_perm && F == 36 * 32) {
                inkk::gmv_q511_k<36><<<dg, 256, 0, ss>>>((const char *) Wdn, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, dy);
                if (op_check_) {
                    float * gchk = (float *) gu_chk_[ss == s_ ? 0 : 1];
                    const size_t dnn = (size_t) n * K * E;
                    CK(cudaMemcpyAsync(gchk, dy, dnn * 4, cudaMemcpyDeviceToDevice, ss));
                    inkk::gmv_q51_k<false><<<dg, 256, 0, ss>>>((const char *) Wdn, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, gchk);
                    op_cmp(5, dy, gchk, dnn, ss);
                }
            } else if (l.dn_perm)
            inkk::gmv_q51_k<true><<<dg, 256, 0, ss>>>(
                (const char *) Wdn, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, dy);
            else
            inkk::gmv_q51_k<false><<<dg, 256, 0, ss>>>(
                (const char *) Wdn, l.dn_eb, F, (int) E, grp, act + (int64_t) t0 * K * F, dy);
        }
    };
    // T = 1, combine + ffn_post_conv + residual in one launch (moe_tail_k) instead of four
    const bool tail = tailf_ && fz && !dump;
    bool tail_done = false;
    float * const sft = st + (2 * KD + E) * 3;
    auto moe_tail = [&](const float * dr) {
        float * mc = nullptr, * stc = nullptr, * cc = nullptr;
        const int64_t TE = T * E;
        if (op_check_) {
            mc = ock(0, TE); stc = ock(TE, E * 3); cc = ock(TE + 3 * E, TE);
            CK(cudaMemcpyAsync(stc, sft, E * 3 * 4, cudaMemcpyDeviceToDevice, s_));
        }
        if (T == 1)
        inkk::moe_tail_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(dn_, dr, selp, split_, wsel_, moe_, sft, l.ffn_post_conv, conv_s,
                                                                        ffn_in_, cur_, K, (int) E);
        else
        inkk::moe_tailT_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(dn_, dr, selp, split_, wsel_, moe_, sft, l.ffn_post_conv, conv_s,
                                                                         ffn_in_, cur_, K, (int) E, T, win ? win + 16 * KD + 8 * E : nullptr);
        if (op_check_) {
            const int id = T == 1 ? 11 : 24;
            if (dr) inkk::combine2_k<<<(unsigned) ((TE + 255) / 256), 256, 0, s_>>>(dn_, dr, selp, split_, wsel_, mc, T, K, (int) E);
            else inkk::combine_k<<<(unsigned) ((TE + 255) / 256), 256, 0, s_>>>(dn_, wsel_, mc, T, K, (int) E);
            inkk::conv_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(mc, stc, l.ffn_post_conv, nullptr, 1, mc, T, (int) E, conv_s);
            CK(cudaMemcpyAsync(cc, ffn_in_, TE * 4, cudaMemcpyDeviceToDevice, s_));
            k::add(cc, mc, TE, s_);
            op_cmp(id, moe_, mc, TE, s_); op_cmp(id, sft, stc, E * 3, s_); op_cmp(id, cur_, cc, TE, s_);
        }
        return true;
    };
    if (ngpu_ > 1) {
        // one exchange per MoE layer: GPU 1 gets the normed input + the expert ids, runs its experts while GPU 0 runs its
        // half, and its down rows come back. Per-pair results equal the 1-GPU path bit for bit (same kernels, same inputs).
        // ffn_moe_gate_up/situ/down dumps are not produced in this mode.
        const size_t ne = (size_t) T * E * 4, ns = (size_t) T * K * 4;
        const bool pfx = pf_ && T >= pf_min_t_ && pft_ && pft1_ && wsel1_ && !rgrp && !tail;
        CK(cudaEventRecord(ev0_, s_));
        CK(cudaSetDevice(1));
        CK(cudaStreamWaitEvent(s1_, ev0_, 0));
        if (rgrp) {
            const int64_t TE = T * E, TK = T * K;
            CK(cudaMemcpyAsync(xb1_, xb_, (size_t) (TE + TK + 1 + TK * (1 + inkk::GMAX)) * 4, cudaMemcpyDefault, s1_));
            run_experts(s1_, (int32_t *) (xb1_ + TE + TK), (const int32_t *) (xb1_ + TE), xb1_, gu1_, act1_, dn1_, l.gate_up_raw1,
                        l.down_raw1, split_, h.n_expert);
        } else {
        CK(cudaMemcpyAsync(h1_, h_, ne, cudaMemcpyDefault, s1_));   // UVA peer copies (capturable; MemcpyPeerAsync is not)
        CK(cudaMemcpyAsync(sel1_, sel_, ns, cudaMemcpyDefault, s1_));
        if (pfx) CK(cudaMemcpyAsync(wsel1_, wsel_, ns, cudaMemcpyDefault, s1_));
        // (GPU 1 reading sel_ by peer access, and its down kernel storing straight into dnr_, both measured
        // slower than these two copies: 45.1/45.7 and 45.3/45.7 vs 45.3/45.8 tok/s)
        run_experts(s1_, grp1_, sel1_, h1_, gu1_, act1_, dn1_, l.gate_up_raw1, l.down_raw1, split_, h.n_expert);
        }
        if (pfx) {   // prefill: GPU 1's weighted sum [T][E] comes back (into dnr_), not its T*K pair rows
            inkk::pcomb_k<<<(unsigned) (((int64_t) T * E + 255) / 256), 256, 0, s1_>>>(dn1_, sel1_, wsel1_, split_, h.n_expert, nullptr,
                                                                                        gu1_, T, K, (int) E);
            CK(cudaMemcpyAsync(dnr_, gu1_, (size_t) T * E * 4, cudaMemcpyDefault, s1_));
        } else
        CK(cudaMemcpyAsync(dnr_, dn1_, (size_t) T * K * E * 4, cudaMemcpyDefault, s1_));
        CK(cudaEventRecord(ev1_, s1_));
        CK(cudaSetDevice(0));
        run_experts(s_, grp_, selp, hp, gu_, act_, dn_, l.gate_up_raw, l.down_raw, 0, split_);
        pmark(10);
        CK(cudaStreamWaitEvent(s_, ev1_, 0));
        if (tail) tail_done = moe_tail(dnr_);
        else if (pfx)
            inkk::pcomb_k<<<(unsigned) (((int64_t) T * E + 255) / 256), 256, 0, s_>>>(dn_, sel_, wsel_, 0, split_, dnr_, moe_, T, K, (int) E);
        else
        inkk::combine2_k<<<(unsigned) (((int64_t) T * E + 255) / 256), 256, 0, s_>>>(dn_, dnr_, selp, split_, wsel_, moe_, T, K, (int) E);
    } else if (grouped_) {
        run_experts(s_, grp_, sel_, h_, gu_, act_, dn_, l.gate_up_raw, l.down_raw, 0, h.n_expert);
        dmp("ffn_moe_gate_up", il, 0, gu_, 2 * F, K, T);
        dmp("ffn_moe_situ", il, 0, act_, F, K, T);
        dmp("ffn_moe_down", il, 0, dn_, E, K, T);
        if (tail) tail_done = moe_tail(nullptr);
        else
        inkk::combine_k<<<(unsigned) (((int64_t) T * E + 255) / 256), 256, 0, s_>>>(dn_, wsel_, moe_, T, K, (int) E);
    } else {   // host per-expert loop (INK_MOE_OLD=1)
    if (grouped_) {
        // experts grouped on the device; prefill runs in chunks of GMAX tokens (an expert has <= GMAX pairs per chunk)
        for (int t0 = 0; t0 < T; t0 += inkk::GMAX) {
            const int n = std::min(inkk::GMAX, T - t0);
            inkk::group_k<<<1, 32, 0, s_>>>(sel_ + (int64_t) t0 * K, n * K, grp_, 0, h.n_expert);
            inkk::gmv_q5k_k<<<dim3((unsigned) (2 * F / 8), (unsigned) (n * K)), 256, 0, s_>>>(
                (const char *) l.gate_up_raw, l.gu_eb, (int) E, 2 * F, grp_, h_ + (int64_t) t0 * E,
                gu_ + (int64_t) t0 * K * 2 * F, K);
        }
    } else
    for (int t = 0; t < T; t++)
        for (int kk = 0; kk < K; kk++) {
            const int e = sel[(size_t) t * K + kk];
            mv(l.gate_up[e], h_ + (int64_t) t * E, gu_ + ((int64_t) t * K + kk) * 2 * F, 1);
        }
    dmp("ffn_moe_gate_up", il, 0, gu_, 2 * F, K, T);
    inkk::situ_k<<<(unsigned) (((int64_t) T * K * F + 255) / 256), 256, 0, s_>>>(gu_, act_, (int64_t) T * K, F, h.situ_beta, h.situ_lin);
    dmp("ffn_moe_situ", il, 0, act_, F, K, T);
    if (grouped_) {
        for (int t0 = 0; t0 < T; t0 += inkk::GMAX) {
            const int n = std::min(inkk::GMAX, T - t0);
            if (T > inkk::GMAX) inkk::group_k<<<1, 32, 0, s_>>>(sel_ + (int64_t) t0 * K, n * K, grp_, 0, h.n_expert);
            inkk::gmv_q51_k<false><<<dim3((unsigned) (E / 8), (unsigned) (n * K)), 256, 0, s_>>>(
                (const char *) l.down_raw, l.dn_eb, F, (int) E, grp_, act_ + (int64_t) t0 * K * F,
                dn_ + (int64_t) t0 * K * E);
        }
    } else
    for (int t = 0; t < T; t++)
        for (int kk = 0; kk < K; kk++) {
            const int e = sel[(size_t) t * K + kk];
            mv(l.down[e], act_ + ((int64_t) t * K + kk) * F, dn_ + ((int64_t) t * K + kk) * E, 1);
        }
    dmp("ffn_moe_down", il, 0, dn_, E, K, T);
    inkk::combine_k<<<(unsigned) (((int64_t) T * E + 255) / 256), 256, 0, s_>>>(dn_, wsel_, moe_, T, K, (int) E);
    }
    pmark(5);
    if (tail_done) return;
    dmp("ffn_moe_out", il, 0, moe_, E, T);
    if (conv_tap) conv_tap(slot, 3, moe_, (int) E, T);
    inkk::conv_k<<<(unsigned) ((E + 127) / 128), 128, 0, s_>>>(moe_, st + (2 * KD + E) * 3, l.ffn_post_conv, nullptr, 1, moe_, T, (int) E, conv_s);
    dmp("ffn_out", il, 0, moe_, E, T);
    CK(cudaMemcpyAsync(cur_, ffn_in_, (size_t) T * E * 4, cudaMemcpyDeviceToDevice, s_));
    k::add(cur_, moe_, (int64_t) T * E, s_);
    dmp("l_out", il, 0, cur_, E, T);
}

// all-position logits of a final-norm output (the tap at slot -1): rows t < T of n_vocab_unpadded softcapped logits
void ink_model::head_rows(const float * hdev, int T, std::vector<float> & out) {
    const int64_t E = hp_.n_embd, V = hp_.n_vocab_unpadded;
    out.resize((size_t) T * V);
    for (int t = 0; t < T; t++) {
        mv(head_, hdev + t * E, hl_, 1);
        if (hp_.softcap != 0.0f) inkk::softcap_k<<<(hp_.n_vocab + 255) / 256, 256, 0, s_>>>(hl_, hp_.n_vocab, hp_.softcap);
        CK(cudaMemcpyAsync(out.data() + (size_t) t * V, hl_, V * 4, cudaMemcpyDeviceToHost, s_));
    }
    CK(cudaStreamSynchronize(s_));
}

// p100e-ink-server state API (ink_model.h): conv states of every slot + the SWA rings, in slot order
void ink_model::reset_state() {
    CK(cudaSetDevice(0));   // the slots and s_ live on GPU 0
    const size_t nch = (size_t) 2 * hp_.n_head_kv * hp_.head_dim + 2 * hp_.n_embd;
    for (auto & sl : S_) CK(cudaMemsetAsync(sl.conv_state, 0, nch * 3 * 4, s_));
    CK(cudaStreamSynchronize(s_));
}

size_t ink_model::state_floats() const {
    const size_t KD = (size_t) hp_.n_head_kv * hp_.head_dim, nch = 2 * KD + 2 * (size_t) hp_.n_embd;
    size_t n = 0;
    for (const auto & sl : S_) n += nch * 3 + (sl.rows < n_ctx_ ? 2 * (size_t) sl.rows * KD : 0);
    return n;
}

void ink_model::save_state_to(float * p) const {
    CK(cudaSetDevice(0));   // the slots and s_ live on GPU 0
    const size_t KD = (size_t) hp_.n_head_kv * hp_.head_dim, nch = 2 * KD + 2 * (size_t) hp_.n_embd;
    for (const auto & sl : S_) {
        CK(cudaMemcpyAsync(p, sl.conv_state, nch * 3 * 4, cudaMemcpyDefault, s_)); p += nch * 3;
        if (sl.rows < n_ctx_) {
            CK(cudaMemcpyAsync(p, sl.kc, (size_t) sl.rows * KD * 4, cudaMemcpyDefault, s_)); p += (size_t) sl.rows * KD;
            CK(cudaMemcpyAsync(p, sl.vc, (size_t) sl.rows * KD * 4, cudaMemcpyDefault, s_)); p += (size_t) sl.rows * KD;
        }
    }
    CK(cudaStreamSynchronize(s_));
}

void ink_model::load_state_from(const float * p) {
    CK(cudaSetDevice(0));   // the slots and s_ live on GPU 0
    const size_t KD = (size_t) hp_.n_head_kv * hp_.head_dim, nch = 2 * KD + 2 * (size_t) hp_.n_embd;
    for (auto & sl : S_) {
        CK(cudaMemcpyAsync(sl.conv_state, p, nch * 3 * 4, cudaMemcpyDefault, s_)); p += nch * 3;
        if (sl.rows < n_ctx_) {
            CK(cudaMemcpyAsync(sl.kc, p, (size_t) sl.rows * KD * 4, cudaMemcpyDefault, s_)); p += (size_t) sl.rows * KD;
            CK(cudaMemcpyAsync(sl.vc, p, (size_t) sl.rows * KD * 4, cudaMemcpyDefault, s_)); p += (size_t) sl.rows * KD;
        }
    }
    CK(cudaStreamSynchronize(s_));
}

void ink_model::save_state(std::vector<float> & out) const {
    out.resize(state_floats());
    save_state_to(out.data());
}

void ink_model::load_state(const std::vector<float> & in) {
    if (in.size() != state_floats()) throw std::runtime_error("ink: load_state: snapshot size does not match this model");
    load_state_from(in.data());
}

size_t ink_model::global_rows_floats(int ld) const {
    const size_t KD = (size_t) hp_.n_head_kv * hp_.head_dim;
    size_t ng = 0;
    for (const auto & sl : S_) ng += sl.rows >= n_ctx_;
    return ng * 2 * (size_t) ld * KD;
}

void ink_model::global_rows_copy(int a, int b, float * host, int row0, int ld, bool to_host) {
    if (a < 0 || b > n_ctx_ || a > b || a < row0 || b > row0 + ld) throw std::runtime_error("ink: global_rows_copy: bad rows");
    if (a == b) return;
    CK(cudaSetDevice(0));
    const size_t KD = (size_t) hp_.n_head_kv * hp_.head_dim, nb = (size_t) (b - a) * KD * 4;
    size_t g = 0;
    for (auto & sl : S_) {
        if (sl.rows < n_ctx_) continue;
        float * hk = host + (2 * g) * (size_t) ld * KD + (size_t) (a - row0) * KD;
        float * hv = host + (2 * g + 1) * (size_t) ld * KD + (size_t) (a - row0) * KD;
        float * dk = sl.kc + (size_t) a * KD, * dv = sl.vc + (size_t) a * KD;
        if (to_host) { CK(cudaMemcpyAsync(hk, dk, nb, cudaMemcpyDefault, s_)); CK(cudaMemcpyAsync(hv, dv, nb, cudaMemcpyDefault, s_)); }
        else         { CK(cudaMemcpyAsync(dk, hk, nb, cudaMemcpyDefault, s_)); CK(cudaMemcpyAsync(dv, hv, nb, cudaMemcpyDefault, s_)); }
        g++;
    }
    CK(cudaStreamSynchronize(s_));
}

void ink_model::logits_row(int t, float * dst) const {
    if (!head_.data || t < 0 || t >= last_rows_) throw std::runtime_error("ink: logits_row: no such row in the last forward");
    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(dst, hl_ + (int64_t) t * hp_.n_vocab, (size_t) hp_.n_vocab_unpadded * 4, cudaMemcpyDeviceToHost, s_));
    CK(cudaStreamSynchronize(s_));
}

std::vector<float> ink_model::forward(const std::vector<int32_t> & tokens, int pos0, const float * embd, bool copy_out) {
    const auto & h = hp_;
    const int T = (int) tokens.size();
    if (T < 1 || T > max_t_ || pos0 + T > n_ctx_) throw std::runtime_error("ink: batch does not fit max_t / n_ctx");
    const int64_t E = h.n_embd;

    // embedding: Q8_0 rows dequantized on the host, then RMSNorm with tok_norm (raw embedding rows: as given, no norm)
    if (embd) {
        CK(cudaMemcpyAsync(cur_, embd, (size_t) T * E * 4, cudaMemcpyHostToDevice, s_));
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; t++) pos[t] = pos0 + t;
        CK(cudaMemcpyAsync(pos_, pos.data(), T * 4, cudaMemcpyHostToDevice, s_));
    } else {
        std::vector<float> e((size_t) T * E);
        const size_t rb = (size_t) E / 32 * sizeof(q8_0_blk);
        for (int t = 0; t < T; t++) {
            if (tokens[t] < 0 || tokens[t] >= h.n_vocab) throw std::runtime_error("ink: token id out of range");
            const q8_0_blk * b = (const q8_0_blk *) (tok_embd_->data + rb * tokens[t]);
            for (int64_t i = 0; i < E / 32; i++) {
                uint16_t dh; memcpy(&dh, &b[i].d, 2);
                const float d = h2f(dh);
                for (int j = 0; j < 32; j++) e[(size_t) t * E + i * 32 + j] = d * b[i].qs[j];
            }
        }
        CK(cudaMemcpyAsync(x_, e.data(), e.size() * 4, cudaMemcpyHostToDevice, s_));
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; t++) pos[t] = pos0 + t;
        CK(cudaMemcpyAsync(pos_, pos.data(), T * 4, cudaMemcpyHostToDevice, s_));
        dmp("embd", -1, 0, x_, E, T);
        k::rmsnorm(x_, tok_norm_, cur_, T, (int) E, h.eps, s_);
        dmp_norm(-1, 0, x_, T);   // llama's "norm" is the rms_norm before the gamma multiply
    }

    // a T = 1 decode step (all 48 visits + the head, no host syncs) is captured once into a CUDA graph
    // and replayed; positions come from pos_ on the device. INK_GRAPH=0 runs it eagerly.
    // inkling2-mtp2: a T = 2..8 batch runs the fused verify kernels (vt_cur_) and, like T = 1, its own captured graph per
    // (mode, T). Its launches do not depend on pos0 when no SWA ring batch can overwrite a key its queries still read.
    vt_cur_ = vt_ && T >= 2 && T <= inkk::GMAX && grouped_ && !dump && !router_check_ && !gu_check_;
    bool pos_free = true;
    if (T > 1) for (const auto & sl : S_) if (sl.rows < n_ctx_ && T > sl.rows - h.n_swa + 1) pos_free = false;
    const bool use_graph = (T == 1 || (vt_cur_ && vt_graph_ && pos_free)) && graph_on_ && grouped_ && !dump && !router_check_ &&
                           !prof_on_ && !gu_check_ && !op_check_;
    lmode_ = pos0 + T > lc_thr_;   // long mode: ring-aware split-K / tiled attention, its own graph
    // (the T > 1 graphs also differ by whether the head runs for every row: all_logits, the MTP verify)
    const int gal = all_logits && T <= std::min(max_t_, LOGITS_ROWS) ? 1 : 0;
    cudaGraphExec_t & gx = T == 1 ? (lmode_ ? graph_long_ : graph_exec_) : graphT_[lmode_ ? 1 : 0][std::min(T, 8)][gal];
    pmark(0);
    if (use_graph && gx) {
        CK(cudaGraphLaunch(gx, s_));
    } else {
        if (use_graph) { capturing_ = true; CK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal)); }
        body(T, pos0);
        if (use_graph) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamEndCapture(s_, &g));
            capturing_ = false;
            CK(cudaGraphInstantiate(&gx, g, 0));
            size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
            CK(cudaGraphDestroy(g));
            if (T == 1) fprintf(stderr, "ink: %s decode step captured (%zu graph nodes)\n", lmode_ ? "long-mode" : "short-mode", nn);
            else fprintf(stderr, "ink: %s verify step T %d captured (%zu graph nodes)\n", lmode_ ? "long-mode" : "short-mode", T, nn);
            CK(cudaGraphLaunch(gx, s_));
        }
    }
    pmark(-1);
    CK(cudaGetLastError());
    std::vector<float> out;
    if (copy_out) {
        out.resize((size_t) T * E);
        CK(cudaMemcpyAsync(out.data(), cur_, out.size() * 4, cudaMemcpyDeviceToHost, s_));
    }
    if (head_.data) {
        last_rows_ = all_logits && T <= std::min(max_t_, LOGITS_ROWS) ? T : 1;
        logits_.resize(h.n_vocab_unpadded);
        CK(cudaMemcpyAsync(logits_.data(), hl_ + (int64_t) (last_rows_ - 1) * h.n_vocab, logits_.size() * 4, cudaMemcpyDeviceToHost, s_));
    }
    CK(cudaStreamSynchronize(s_));
    CK(cudaGetLastError());
    return out;
}

// layers + head on the device for T tokens at pos0.. (embedding already in cur_); no host copies or syncs unless dumping
void ink_model::body(int T, int pos0) {
    const auto & h = hp_;
    const int64_t E = h.n_embd;
    n_blocks_ = 0;
    const size_t bytes = (size_t) T * E * 4;
    if (h.n_pass <= 1) {
        for (int il = 0; il < (int) L_.size(); il++) visit(il, il, T, pos0, nullptr);
    } else {
        // b12600 inkling2-loop.cpp: prelude, n_pass passes of the core (each later pass restarts from the prelude output
        // and blocks, with messages from the previous pass's bank), coda, head
        const int start = h.loop_start, end = h.loop_end, nc = end - start;
        for (int il = 0; il < start; il++) visit(il, il, T, pos0, nullptr);
        CK(cudaMemcpyAsync(prelude_, cur_, bytes, cudaMemcpyDeviceToDevice, s_));
        const int prelude_blocks = n_blocks_;
        for (int pass = 0; pass < h.n_pass; pass++) {
            if (pass > 0) {
                // bank = blocks after the prelude blocks and the first core block; bank_out = the previous pass's output
                n_bank_ = 0;
                for (int b = prelude_blocks + 1; b < n_blocks_; b++)
                    CK(cudaMemcpyAsync(bank_[n_bank_++], blocks_[b], bytes, cudaMemcpyDeviceToDevice, s_));
                CK(cudaMemcpyAsync(bank_out_, cur_, bytes, cudaMemcpyDeviceToDevice, s_));
                CK(cudaMemcpyAsync(cur_, prelude_, bytes, cudaMemcpyDeviceToDevice, s_));
                n_blocks_ = prelude_blocks;
            }
            for (int ip = start; ip < end; ip++) {
                const int slot = pass == 0 ? ip : h.n_layer + (pass - 1) * nc + (ip - start);
                if (pass == 0) { visit(slot, ip, T, pos0, nullptr); continue; }
                std::vector<const float *> bk(bank_.begin(), bank_.begin() + n_bank_);
                bk.push_back(bank_out_);
                pmark(6);
                mix(bk, LL_[ip - start].msg_query, 4, msg_, T);
                if (dump) dmp("loop_msg", slot, 0, msg_, E, T, 4);
                visit(slot, ip, T, pos0, msg_);
            }
        }
        for (int il = end; il < h.n_layer; il++) visit(il, il, T, pos0, nullptr);
    }
    pmark(7);
    // head: mix(output_res_query), output_norm, lm_head (last token), softcap, drop the vocabulary padding
    if (head_.data) {
        std::vector<const float *> st(blocks_.begin(), blocks_.begin() + n_blocks_);
        st.push_back(cur_);
        mix(st, out_res_q_, 1, mixed_, T);
        k::rmsnorm(mixed_, out_norm_, h_, T, (int) E, h.eps, s_);
        if (tap) tap(-1, h_, T);
        dmp("result_norm", -1, 0, h_ + (int64_t) (T - 1) * E, E, 1);
        // all_logits (MTP verify, src/ink_spec.h): every row's logits, row t at hl_ + t * n_vocab (T = 1: the same launch)
        const int nl = all_logits && T <= std::min(max_t_, LOGITS_ROWS) ? T : 1;
        mv(head_, h_ + (int64_t) (T - nl) * E, hl_, nl);
        if (h.softcap != 0.0f) inkk::softcap_k<<<(unsigned) (((int64_t) nl * h.n_vocab + 255) / 256), 256, 0, s_>>>(hl_, (int) (nl * h.n_vocab), h.softcap);
        dmp("result_output", -1, 0, hl_, h.n_vocab_unpadded, 1);
    }
}

} // namespace p100e
