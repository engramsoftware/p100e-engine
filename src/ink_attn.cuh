// Inkling 2 long-context attention: split-K decode for small T and a tiled online-softmax
// prefill, both on the SWA ring / full-length KV (src/ink_model.cu). Math as attn_k: logit(j) = scale*q.k_j + b(p - j)
// - sink, b(d) = R.rel_bias[d] for d < extent else 0, plus one zero sink logit; SWA keys p - j < swa. Key j lives in
// cache row j % rows (the SWA ring has rows >= swa + 8; a global slot has rows = n_ctx, so j % rows = j). The prefill
// kernel can read the batch's own keys from the k / v buffers (pb >= 0: key j >= pb is batch row j - pb), so a long
// prefill chunk does not have to be written into a ring that is shorter than window + chunk before it is read.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace p100e {
namespace inka {

constexpr int CH = 128;   // keys per chunk of the split kernel (= its block size)
constexpr int BQ = 32;    // queries per block of the prefill kernel (4 threads per query)
constexpr int BK = 32;    // keys per tile of the prefill kernel

static __device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// grid (Hkv, G, T), 128 threads. Block (kvh, y, t): the GQ query heads of KV head kvh for token t at pos[t], over the
// key chunks c = y, y + G, ... (CH keys each, counted from the window start). Each block with a chunk writes
// part[((t*H + h)*G + y)*130] = o[128] (unnormalized), m, l; the last block of (t, kvh) to finish (ticket cnt[t*Hkv +
// kvh], zero before the launch and reset by that block) merges them with the zero sink logit into out [T][H][128].
template <int GQ, bool RING = true>
__global__ void __launch_bounds__(128) attn_split_k(const float * __restrict__ q, const float * __restrict__ R,
        const float * __restrict__ sink, const float * __restrict__ kc, const float * __restrict__ vc, int rows,
        const float * __restrict__ rel_bias, int extent, int swa, float scale, const int32_t * __restrict__ pos, int H,
        int Hkv, float * __restrict__ part, int * __restrict__ cnt, float * __restrict__ out) {
    __shared__ float s[GQ][CH];
    __shared__ float red[GQ][4];
    const int kvh = blockIdx.x, y = blockIdx.y, G = gridDim.y, t = blockIdx.z, p = pos[t];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, KD = Hkv * 128;
    const int jlo = swa > 0 ? max(0, p - swa + 1) : 0;
    const int nch = (p - jlo + CH) / CH;
    float4 qv[GQ], rv[GQ]; float sk[GQ], m[GQ], l[GQ], acc[GQ];
#pragma unroll
    for (int g = 0; g < GQ; g++) {
        const int h = kvh * GQ + g;
        qv[g] = reinterpret_cast<const float4 *>(q + ((int64_t) t * H + h) * 128)[lane];
        rv[g] = lane < 4 ? reinterpret_cast<const float4 *>(R + ((int64_t) t * H + h) * 16)[lane] : make_float4(0, 0, 0, 0);
        sk[g] = sink[t * H + h];
        m[g] = -INFINITY; l[g] = 0.0f; acc[g] = 0.0f;
    }
    const float * kb = kc + kvh * 128;
    const float * vb = vc + kvh * 128 + threadIdx.x;
    for (int c = y; c < nch; c += G) {
        const int cb = jlo + c * CH, nk = min(CH, p + 1 - cb);
        const int cbr = RING ? (cb % rows) : 0;   // one mod per 128-key chunk (CH < rows, so cbr + off < 2 * rows)
        // QK: warp wid takes keys cb + wid + 4i; 8 keys' loads in flight before the dots and the xor trees
        for (int i0 = 0; i0 < CH / 4; i0 += 8) {
            float4 kv[8], rb[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int koff = min(wid + 4 * (i0 + u), nk - 1);
                const int jj = cb + koff, dist = p - jj;
                int jrow = RING ? (cbr + koff) : jj;
                if constexpr (RING) { if (jrow >= rows) jrow -= rows; }
                kv[u] = reinterpret_cast<const float4 *>(kb + (int64_t) jrow * KD)[lane];
                rb[u] = (lane < 4 && dist < extent) ? __ldg(reinterpret_cast<const float4 *>(rel_bias + (int64_t) dist * 16) + lane)
                                                    : make_float4(0, 0, 0, 0);
            }
            float d[8][GQ];
#pragma unroll
            for (int u = 0; u < 8; u++)
#pragma unroll
                for (int g = 0; g < GQ; g++) d[u][g] = scale * dot4(qv[g], kv[u]) + dot4(rv[g], rb[u]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int u = 0; u < 8; u++)
#pragma unroll
                    for (int g = 0; g < GQ; g++) d[u][g] += __shfl_xor_sync(0xffffffff, d[u][g], o);
            if (lane == 0)
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    const int k = wid + 4 * (i0 + u);
                    if (k < nk)
#pragma unroll
                        for (int g = 0; g < GQ; g++) s[g][k] = d[u][g] - sk[g];
                }
        }
        __syncthreads();
        // online softmax over the chunk: thread k owns key k
        const int k = threadIdx.x;
        float cm[GQ];
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            float v = k < nk ? s[g][k] : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
            cm[g] = v;
        }
        if (lane == 0)
#pragma unroll
            for (int g = 0; g < GQ; g++) red[g][wid] = cm[g];
        __syncthreads();
        float es[GQ], corr[GQ];
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            const float mn = fmaxf(m[g], fmaxf(fmaxf(red[g][0], red[g][1]), fmaxf(red[g][2], red[g][3])));
            corr[g] = expf(m[g] - mn);   // m = -inf first: 0
            m[g] = mn;
            es[g] = k < nk ? expf(s[g][k] - mn) : 0.0f;
        }
        __syncthreads();   // everyone has read red and s
        float ws[GQ];
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            s[g][k] = es[g];
            float v = es[g];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            ws[g] = v;
        }
        if (lane == 0)
#pragma unroll
            for (int g = 0; g < GQ; g++) red[g][wid] = ws[g];
        __syncthreads();
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            l[g] = l[g] * corr[g] + ((red[g][0] + red[g][1]) + (red[g][2] + red[g][3]));
            acc[g] *= corr[g];
        }
        // PV: thread = output dim; 8 V loads in flight
        int kk = 0;
        for (; kk + 8 <= nk; kk += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                int jrow = RING ? (cbr + kk + u) : (cb + kk + u);
                if constexpr (RING) { if (jrow >= rows) jrow -= rows; }
                v[u] = vb[(int64_t) jrow * KD];
            }
#pragma unroll
            for (int u = 0; u < 8; u++)
#pragma unroll
                for (int g = 0; g < GQ; g++) acc[g] += s[g][kk + u] * v[u];
        }
        for (; kk < nk; kk++) {
            int jrow = RING ? (cbr + kk) : (cb + kk);
            if constexpr (RING) { if (jrow >= rows) jrow -= rows; }
            const float v = vb[(int64_t) jrow * KD];
#pragma unroll
            for (int g = 0; g < GQ; g++) acc[g] += s[g][kk] * v;
        }
        __syncthreads();   // s and red are rewritten by the next chunk
    }
    if (G == 1) {   // one block per KV head: merge in place
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            const float M = fmaxf(0.0f, m[g]);   // the zero sink logit
            out[((int64_t) t * H + kvh * GQ + g) * 128 + threadIdx.x] = acc[g] * expf(m[g] - M) / (l[g] * expf(m[g] - M) + expf(-M));
        }
        return;
    }
    if (y < nch) {   // blocks without a chunk write nothing; the merge reads only the first min(G, nch) partials
#pragma unroll
        for (int g = 0; g < GQ; g++) {
            float * pp = part + (((int64_t) t * H + kvh * GQ + g) * G + y) * 130;
            pp[threadIdx.x] = acc[g];
            if (threadIdx.x == 0) { pp[128] = m[g]; pp[129] = l[g]; }
        }
    }
    // the last block of (t, kvh) to finish merges the partials (ticket in cnt, reset for the next launch / replay)
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int tk = atomicAdd(cnt + t * Hkv + kvh, 1);
        last = tk == G - 1;
        if (last) cnt[t * Hkv + kvh] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int np = min(G, nch);
#pragma unroll
    for (int g = 0; g < GQ; g++) {
        const float * pp = part + ((int64_t) t * H + kvh * GQ + g) * G * 130;
        float M = 0.0f;   // the zero sink logit
        for (int yy = 0; yy < np; yy++) M = fmaxf(M, __ldcg(pp + yy * 130 + 128));
        float den = expf(-M), o = 0.0f;
        for (int yy = 0; yy < np; yy++) {
            const float w = expf(__ldcg(pp + yy * 130 + 128) - M);
            den += w * __ldcg(pp + yy * 130 + 129);
            o += w * __ldcg(pp + yy * 130 + threadIdx.x);
        }
        out[((int64_t) t * H + kvh * GQ + g) * 128 + threadIdx.x] = o / den;
    }
}

// tiled prefill: grid (H, ceil(T / BQ)), 128 threads; query i = tid / 4 of the tile, quarter r = tid % 4 owns the float4
// columns r, r + 4, ..., r + 28 of q / o (32 values) and R channels 4r..4r+3. Positions pos0 + t (contiguous batch).
// Keys tile by BK through shared memory; online softmax per query starting from the zero sink logit (m = 0, l = 1).
// pb >= 0: keys j >= pb come from the batch buffers kn / vn [T][Hkv*128] (row j - pb), else from the cache.
template <bool RING = true>
__global__ void __launch_bounds__(128) attn_pf_k(const float * __restrict__ q, const float * __restrict__ R,
        const float * __restrict__ sink, const float * __restrict__ kc, const float * __restrict__ vc, int rows,
        const float * __restrict__ kn, const float * __restrict__ vn, int pb, const float * __restrict__ rel_bias,
        int extent, int swa, float scale, int pos0, int T, int H, int Hkv, float * __restrict__ out) {
    __shared__ float4 Ks[BK][32], Vs[BK][32];
    const int h = blockIdx.x, kvh = h / (H / Hkv), KD = Hkv * 128;
    const int i = threadIdx.x >> 2, r = threadIdx.x & 3;
    const int t0 = blockIdx.y * BQ, tl = min(t0 + BQ, T) - 1;
    const int t = min(t0 + i, T - 1), p = pos0 + t;
    float4 qv[8], o[8];
    const float4 * qr = reinterpret_cast<const float4 *>(q + ((int64_t) t * H + h) * 128);
#pragma unroll
    for (int c = 0; c < 8; c++) { qv[c] = qr[r + 4 * c]; o[c] = make_float4(0, 0, 0, 0); }
    const float4 rv = reinterpret_cast<const float4 *>(R + ((int64_t) t * H + h) * 16)[r];
    const float sk = sink[t * H + h];
    float m = 0.0f, l = 1.0f;   // the zero sink logit
    const int pmin = pos0 + t0, pmax = pos0 + tl;
    const int jlo = swa > 0 ? max(0, pmin - swa + 1) : 0;
    for (int jt = jlo; jt <= pmax; jt += BK) {
        const int jtr = RING ? (jt % rows) : 0;
        // load the K and V tiles: BK rows x 32 float4, 8 + 8 per thread (rows past pmax are clamped, masked below)
#pragma unroll
        for (int u = 0; u < BK * 32 / 128; u++) {
            const int e = threadIdx.x + 128 * u, kr = e >> 5, cc = e & 31;
            const int off = min(kr, pmax - jt), j = jt + off;
            const float * ks, * vs;
            if (pb >= 0 && j >= pb) { ks = kn + (int64_t) (j - pb) * KD; vs = vn + (int64_t) (j - pb) * KD; }
            else {
                int jrow = RING ? (jtr + off) : j;
                if constexpr (RING) { if (jrow >= rows) jrow -= rows; }
                ks = kc + (int64_t) jrow * KD; vs = vc + (int64_t) jrow * KD;
            }
            Ks[kr][cc] = reinterpret_cast<const float4 *>(ks + kvh * 128)[cc];
            Vs[kr][cc] = reinterpret_cast<const float4 *>(vs + kvh * 128)[cc];
        }
        __syncthreads();
        float sc[BK];
        float cm = -INFINITY;
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            const int j = jt + kk, dist = p - j;
            float d = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; c++) d += dot4(qv[c], Ks[kk][r + 4 * c]);
            d *= scale;
            if (dist >= 0 && dist < extent) d += dot4(rv, __ldg(reinterpret_cast<const float4 *>(rel_bias + (int64_t) dist * 16) + r));
            d += __shfl_xor_sync(0xffffffff, d, 1);
            d += __shfl_xor_sync(0xffffffff, d, 2);
            const bool ok = dist >= 0 && (swa <= 0 || dist < swa);
            sc[kk] = ok ? d - sk : -INFINITY;
            cm = fmaxf(cm, sc[kk]);
        }
        const float mn = fmaxf(m, cm), corr = expf(m - mn);
        m = mn;
        float ls = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; c++) { o[c].x *= corr; o[c].y *= corr; o[c].z *= corr; o[c].w *= corr; }
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            const float e = expf(sc[kk] - mn);
            ls += e;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float4 v = Vs[kk][r + 4 * c];
                o[c].x += e * v.x; o[c].y += e * v.y; o[c].z += e * v.z; o[c].w += e * v.w;
            }
        }
        l = l * corr + ls;
        __syncthreads();
    }
    if (t0 + i < T) {
        const float inv = 1.0f / l;
        float4 * orow = reinterpret_cast<float4 *>(out + ((int64_t) t * H + h) * 128);
#pragma unroll
        for (int c = 0; c < 8; c++) orow[r + 4 * c] = make_float4(o[c].x * inv, o[c].y * inv, o[c].z * inv, o[c].w * inv);
    }
}

// KV write into the cache / ring at the device positions: row pos[t] % rows, tokens t >= tlo only (a batch longer than
// the ring keeps its last rows; graph-safe, no host position)
__global__ void kv_ring_put_k(const float * k, const float * v, float * kc, float * vc, const int32_t * pos, int KD, int rows,
                              int tlo) {
    const int t = blockIdx.y + tlo, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KD) return;
    const int64_t o = (int64_t) (pos[t] % rows) * KD + i;
    kc[o] = k[(int64_t) t * KD + i]; vc[o] = v[(int64_t) t * KD + i];
}

} // namespace inka
} // namespace p100e
