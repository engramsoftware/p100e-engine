// Kernels and small helpers shared by tp_train.cu and tp_deep.cu. Include after CK / CB are defined.
#pragma once

namespace {

__device__ __forceinline__ float sig(float v) { return 1.0f / (1.0f + expf(-v)); }

#define FOR_N(n) const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return

__global__ void add_k(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ y, int64_t n) { FOR_N(n); y[i] = a[i] + b[i]; }
__global__ void glu_k(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ a, int64_t n) { FOR_N(n); a[i] = g[i] * sig(g[i]) * u[i]; }
// ref_tail.ffn_rev, in place to keep the [T][FF] buffers down: g -> ab * u * dsilu(g), u -> ab * silu(g)
__global__ void glu_rev_k(const float * __restrict__ ab, float * __restrict__ g, float * __restrict__ u, int64_t n) {
    FOR_N(n);
    const float gv = g[i], uv = u[i], s = sig(gv);
    g[i] = ab[i] * uv * (s + gv * s * (1.0f - s));
    u[i] = ab[i] * gv * s;
}
__global__ void gate_k(const float * __restrict__ b, const float * __restrict__ g, float * __restrict__ y, int64_t n) { FOR_N(n); y[i] = b[i] * sig(g[i]); }
// ref_tail.attn_rev: bb = bgb * s, gateb = b * bgb * s * (1 - s)
__global__ void gate_rev_k(const float * __restrict__ bgb, const float * __restrict__ b, const float * __restrict__ g,
                           float * __restrict__ bb, float * __restrict__ gb, int64_t n) {
    FOR_N(n);
    const float s = sig(g[i]);
    bb[i] = bgb[i] * s;
    gb[i] = b[i] * bgb[i] * s * (1.0f - s);
}
// [T][H][2 D] -> q | gate (forward: k::split_q_gate); this is its reverse
__global__ void merge_k(const float * __restrict__ q, const float * __restrict__ g, float * __restrict__ qg, int64_t n, int D) {
    FOR_N(n);
    qg[2 * (i / D) * D + i % D] = q[i];
    qg[2 * (i / D) * D + i % D + D] = g[i];
}
// ref_tail.norm_rev, one thread per row
__global__ void rms_rev_k(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ yb,
                          float * __restrict__ xb, int n, float eps) {
    const float * xr = x + (int64_t) blockIdx.x * n, * yr = yb + (int64_t) blockIdx.x * n;
    float * o = xb + (int64_t) blockIdx.x * n;
    float ss = 0.0f, d = 0.0f;
    for (int i = 0; i < n; ++i) { ss += xr[i] * xr[i]; d += yr[i] * xr[i] * w[i]; }
    const float m = ss / n + eps, r = rsqrtf(m), r3 = r / m;
    for (int i = 0; i < n; ++i) o[i] = yr[i] * w[i] * r - xr[i] / n * r3 * d;
}
// causal softmax of the score row t over cells 0..t, in place; the cells after t = 0
__global__ void softmax_k(float * p, int T) {
    float * r = p + (int64_t) blockIdx.x * T;
    const int t = blockIdx.x;
    float m = r[0];
    for (int j = 1; j <= t; ++j) m = fmaxf(m, r[j]);
    float z = 0.0f;
    for (int j = 0; j <= t; ++j) { r[j] = expf(r[j] - m); z += r[j]; }
    z = 1.0f / z;
    for (int j = 0; j <= t; ++j) r[j] *= z;
    for (int j = t + 1; j < T; ++j) r[j] = 0.0f;
}
// sb[t][j] = p[t][j] (cc[t][j] - sum_m p[t][m] cc[t][m]), in place on cc
__global__ void score_rev_k(const float * __restrict__ p, float * __restrict__ cc, int T) {
    const float * pr = p + (int64_t) blockIdx.x * T;
    float * c = cc + (int64_t) blockIdx.x * T;
    const int t = blockIdx.x;
    float e = 0.0f;
    for (int j = 0; j <= t; ++j) e += pr[j] * c[j];
    for (int j = 0; j < T; ++j) c[j] = j <= t ? pr[j] * (c[j] - e) : 0.0f;
}
__global__ void row_max_k(const float * __restrict__ l, float * __restrict__ out, int n) {
    const float * r = l + (int64_t) blockIdx.x * n;
    float m = r[0];
    for (int i = 1; i < n; ++i) m = fmaxf(m, r[i]);
    out[blockIdx.x] = m;
}
// row sum of exp(l - m) without the label's cell (lab: its index on this rank, or -1); m = this row's maximum over every
// rank. f64: 248,320 terms, most of them far below an f32 ulp of a sum near 1, are 3e-4 of the sum on real rows, and the
// sum without the label is 1 - p exactly where the model is right, where p - 1 in f32 keeps no digits
__global__ void row_sum_k(const float * __restrict__ l, const float * __restrict__ m, const int * __restrict__ lab, double * __restrict__ out, int n) {
    const float * r = l + (int64_t) blockIdx.x * n;
    const float mm = m[blockIdx.x];
    const int skip = lab[blockIdx.x];
    double z = 0.0;
    for (int i = 0; i < n; ++i) if (i != skip) z += (double) expf(r[i] - mm);
    out[blockIdx.x] = z;
}
// logit row -> its cotangent p / N (the -1 / N of the label is added by the host)
__global__ void row_cot_k(float * l, const float * __restrict__ m, int n, float scale) {
    float * r = l + (int64_t) blockIdx.x * n;
    const float mm = m[2 * blockIdx.x], z = m[2 * blockIdx.x + 1];
    for (int i = 0; i < n; ++i) r[i] = expf(r[i] - mm) / z * scale;
}
__global__ void widen_k(const half * __restrict__ a, float * __restrict__ y, const int64_t n) { FOR_N(n); y[i] = __half2float(a[i]); }
__global__ void adamw_k(float * __restrict__ p, float * __restrict__ g, float * __restrict__ m, float * __restrict__ v, int64_t n,
                        float lr, float wd, float b1p, float b2p, float scale) {
    FOR_N(n);
    const float d = g[i] * scale;
    m[i] = 0.9f * m[i] + 0.1f * d;
    v[i] = 0.999f * v[i] + 0.001f * d * d;
    p[i] = p[i] * (1.0f - lr * wd) - lr * (m[i] / b1p) / (sqrtf(v[i] / b2p) + 1e-8f);
    g[i] = 0.0f;
}

// ---- Gemma 4 (g4_train.cu), additions only: the kernels above keep their signatures for the Qwen gates
// gelu_pytorch_tanh and its derivative (section 8)
__device__ __forceinline__ float gelu_t(float v) {
    const float u = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(u));
}
__device__ __forceinline__ float dgelu_t(float v) {
    const float u = 0.7978845608f * (v + 0.044715f * v * v * v), th = tanhf(u);
    return 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * 0.7978845608f * (1.0f + 3.0f * 0.044715f * v * v);
}
// a = gelu(g) * m, m read as rows of w values with stride ld (MLP: w = ld = FF; per-layer input: a [T][P] slice of [T][L P])
__global__ void geglu_k(const float * __restrict__ g, const float * __restrict__ m, float * __restrict__ a, int64_t n, int w, int64_t ld) {
    FOR_N(n);
    a[i] = gelu_t(g[i]) * m[(i / w) * ld + i % w];
}
// geglu_k reversed, in place: g -> ab * m * gelu'(g), m -> ab * gelu(g) (m only when mb: the per-layer input needs none)
__global__ void geglu_rev_k(const float * __restrict__ ab, float * __restrict__ g, float * __restrict__ m, int64_t n, int w, int64_t ld, bool mb) {
    FOR_N(n);
    const float gv = g[i], mv = m[(i / w) * ld + i % w];
    g[i] = ab[i] * mv * dgelu_t(gv);
    if (mb) m[(i / w) * ld + i % w] = ab[i] * gelu_t(gv);
}
__global__ void scale_k(float * x, float s, int64_t n) { FOR_N(n); x[i] *= s; }
// final logit softcap: l = cap tanh(l / cap)
__global__ void softcap_k(float * l, float cap, int64_t n) { FOR_N(n); l[i] = cap * tanhf(l[i] / cap); }
// causal softmax with an optional window (win > 0: row t sees cells t - win + 1 .. t), in place, the other cells = 0.
// One warp per row, 8 rows per 256-thread block
__global__ void softmax_w_k(float * p, int T, int win) {
    const int t = blockIdx.x * 8 + threadIdx.x / 32, ln = threadIdx.x % 32;
    if (t >= T) return;
    float * r = p + (int64_t) t * T;
    const int lo = win > 0 ? max(0, t - win + 1) : 0;
    float m = -INFINITY;
    for (int j = lo + ln; j <= t; j += 32) m = fmaxf(m, r[j]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float z = 0.0f;
    for (int j = lo + ln; j <= t; j += 32) { const float e = expf(r[j] - m); r[j] = e; z += e; }
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    z = 1.0f / z;
    for (int j = ln; j < T; j += 32) r[j] = j >= lo && j <= t ? r[j] * z : 0.0f;
}
// Gemma 4 RoPE (NeoX rotate_half layout) on x [T][H][hd]: pair (d, d + hd / 2) rotates by pos * theta^(-2 d / hd) for
// d < n_rot, the rest pass through. Sliding layers: n_rot = hd / 2; full ("proportional"): n_rot = 64 of hd 512, the exponent
// still over the whole hd. pos < 0 rotates back (the reverse)
__global__ void rope_g4_k(float * x, const int32_t * __restrict__ pos, int T, int H, int hd, int n_rot, float theta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * H * n_rot) return;
    const int d = (int) (i % n_rot);
    const int64_t row = i / n_rot;
    const int t = (int) (row / H);
    const float inv = 1.0f / powf(theta, (float) (2 * d) / (float) hd);
    const float a = (float) pos[t] * inv, c = cosf(a), s = sinf(a);
    float * r = x + row * hd;
    const float x0 = r[d], x1 = r[d + hd / 2];
    r[d] = x0 * c - x1 * s;
    r[d + hd / 2] = x1 * c + x0 * s;
}

// ---- Gemma 4 backward (S5), additions only
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// RMSNorm reversed (y = x r w, r = (mean x^2 + eps)^-1/2): xb = r (yb w - x r^2 mean(yb w x)), or xb += that when add.
// w nullptr: the weightless norm (v_norm). One warp per row, 8 rows per 256-thread block
__global__ void rms_rev_w_k(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ yb,
                            float * __restrict__ xb, int64_t rows, int n, float eps, bool add) {
    const int64_t row = (int64_t) blockIdx.x * 8 + threadIdx.x / 32;
    const int ln = threadIdx.x % 32;
    if (row >= rows) return;
    const float * xr = x + row * n, * yr = yb + row * n;
    float * o = xb + row * n;
    float ss = 0.0f, d = 0.0f;
    for (int i = ln; i < n; i += 32) { const float wv = w ? w[i] : 1.0f; ss += xr[i] * xr[i]; d += yr[i] * xr[i] * wv; }
    ss = warp_sum(ss); d = warp_sum(d);
    const float m = ss / n + eps, r = rsqrtf(m), r3 = r / m;
    for (int i = ln; i < n; i += 32) {
        const float wv = w ? w[i] : 1.0f, v = yr[i] * wv * r - xr[i] / n * r3 * d;
        o[i] = add ? o[i] + v : v;
    }
}
// softmax_w_k reversed, in place on cc: sb[t][j] = p[t][j] (cc[t][j] - sum_m p[t][m] cc[t][m]); the cells outside the
// row's window (p = 0) give 0. One warp per row
__global__ void score_rev_w_k(const float * __restrict__ p, float * __restrict__ cc, int T, int win) {
    const int t = blockIdx.x * 8 + threadIdx.x / 32, ln = threadIdx.x % 32;
    if (t >= T) return;
    const float * pr = p + (int64_t) t * T;
    float * c = cc + (int64_t) t * T;
    const int lo = win > 0 ? max(0, t - win + 1) : 0;
    float e = 0.0f;
    for (int j = lo + ln; j <= t; j += 32) e += pr[j] * c[j];
    e = warp_sum(e);
    for (int j = ln; j < T; j += 32) c[j] = j >= lo && j <= t ? pr[j] * (c[j] - e) : 0.0f;
}
// softmax_w_k / score_rev_w_k on a [rows][ld] block whose query row i sits at absolute position q0 + i (ld = the key
// count, q0 + rows <= ld): the row sees keys lo .. q0 + i. With q0 = 0, rows = ld = T the arithmetic is softmax_w_k's
__global__ void softmax_wq_k(float * p, int rows, int ld, int q0, int win) {
    const int i = blockIdx.x * 8 + threadIdx.x / 32, ln = threadIdx.x % 32;
    if (i >= rows) return;
    const int t = q0 + i;
    float * r = p + (int64_t) i * ld;
    const int lo = win > 0 ? max(0, t - win + 1) : 0;
    float m = -INFINITY;
    for (int j = lo + ln; j <= t; j += 32) m = fmaxf(m, r[j]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float z = 0.0f;
    for (int j = lo + ln; j <= t; j += 32) { const float e = expf(r[j] - m); r[j] = e; z += e; }
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    z = 1.0f / z;
    for (int j = ln; j < ld; j += 32) r[j] = j >= lo && j <= t ? r[j] * z : 0.0f;
}
__global__ void score_rev_wq_k(const float * __restrict__ p, float * __restrict__ cc, int rows, int ld, int q0, int win) {
    const int i = blockIdx.x * 8 + threadIdx.x / 32, ln = threadIdx.x % 32;
    if (i >= rows) return;
    const int t = q0 + i;
    const float * pr = p + (int64_t) i * ld;
    float * c = cc + (int64_t) i * ld;
    const int lo = win > 0 ? max(0, t - win + 1) : 0;
    float e = 0.0f;
    for (int j = lo + ln; j <= t; j += 32) e += pr[j] * c[j];
    e = warp_sum(e);
    for (int j = ln; j < ld; j += 32) c[j] = j >= lo && j <= t ? pr[j] * (c[j] - e) : 0.0f;
}
// row maximum and the f64 row sum of exp(l - m) without the label's cell: row_max_k / row_sum_k with a block per row
__global__ void row_max_b_k(const float * __restrict__ l, float * __restrict__ out, int n) {
    __shared__ float sm[8];
    const float * r = l + (int64_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x % 32 == 0) sm[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) blockDim.x / 32; ++i) m = fmaxf(m, sm[i]);
        out[blockIdx.x] = m;
    }
}
__global__ void row_sum_b_k(const float * __restrict__ l, const float * __restrict__ m, const int * __restrict__ lab,
                            double * __restrict__ out, float * __restrict__ lv, int n) {
    __shared__ double sm[8];
    const float * r = l + (int64_t) blockIdx.x * n;
    const float mm = m[blockIdx.x];
    const int skip = lab[blockIdx.x];
    double z = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (i != skip) z += (double) expf(r[i] - mm);
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (threadIdx.x % 32 == 0) sm[threadIdx.x / 32] = z;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) blockDim.x / 32; ++i) z += sm[i];
        out[blockIdx.x] = z;
        lv[blockIdx.x] = r[skip];     // the label's (softcapped) logit
    }
}
// softcapped logit row c -> the cotangent of the raw logit: (softmax(c) - onehot) * scale * (1 - (c / cap)^2). m2[2 i] =
// the row max, m2[2 i + 1] = the full exp sum; the label cell takes cy[i] (= (p - 1) scale, from the f64 sums on the host)
__global__ void row_cot_sc_k(float * l, const float * __restrict__ m2, const int * __restrict__ lab, const float * __restrict__ cy,
                             int n, float scale, float cap) {
    float * r = l + (int64_t) blockIdx.x * n;
    const float mm = m2[2 * blockIdx.x], iz = 1.0f / m2[2 * blockIdx.x + 1];
    const int lb = lab[blockIdx.x];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float c = r[i], q = c / cap, d = i == lb ? cy[blockIdx.x] : expf(c - mm) * iz * scale;
        r[i] = d * (1.0f - q * q);
    }
}
// y[rows[i]] = hh[i] (the labelled rows' cotangents into the [T][E] buffer)
__global__ void scatter_rows_k(const float * __restrict__ hh, const int * __restrict__ rows, float * __restrict__ y, int E) {
    const float * r = hh + (int64_t) blockIdx.x * E;
    float * o = y + (int64_t) rows[blockIdx.x] * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) o[i] = r[i];
}

unsigned nb256(int64_t n) { return (unsigned) ((n + 255) / 256); }
std::string bn(int il, const char * s) { return "blk." + std::to_string(il) + "." + s; }

void write_file(const std::string & p, const void * d, size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char *) d, (std::streamsize) n);
    if (!f) throw std::runtime_error("write failed: " + p);
}

// cudaMemcpy runs on the default stream, which the engine's non-blocking streams do not order against: a kernel on S.s
// could read a buffer before the copy landed. Everything the tail reads goes through its stream
void h2d(cudaStream_t s, void * dst, const void * src, size_t n) {
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
}

} // namespace
