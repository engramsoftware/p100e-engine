// Glimmer 1.5 Q8_0, TP2, one sequence. Q8 cache per rank, interleaved RoPE.
#include "fast/matvec.cuh"
#include "fast/unpack.cuh"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cublas_v2.h>
#include <fstream>
#include <iostream>
#include <llama.h>
using namespace p100e;
using namespace std;
using W = fast::packed_weight;
constexpr int E = 6656, F = 9984, A = 2048, V = 101024, B = 256, CTX = 262144;
#include "draft.h"
#include <memory>
#include <sstream>
#define CK(x)                                                                                                     \
    do {                                                                                                          \
        auto rc = (x);                                                                                            \
        if (rc != cudaSuccess)                                                                                    \
            throw runtime_error(string(#x) + ": " + cudaGetErrorString(rc));                                      \
    } while (0)
#define BL(x)                                                                                                     \
    do {                                                                                                          \
        auto rc = (x);                                                                                            \
        if (rc != CUBLAS_STATUS_SUCCESS)                                                                          \
            throw runtime_error(string(#x) + ": " + to_string(rc));                                               \
    } while (0)
template <class T> T *alloc(size_t n) {
    T *p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
__device__ float sum32(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(~0u, x, i);
    return x;
}
__global__ void norm(float *x, float *y, const float *w, const float *other = nullptr, float *next = nullptr,
                     const float *weight = nullptr) {
    int t = threadIdx.x;
    x += blockIdx.x * E;
    y += blockIdx.x * E;
    if (other)
        other += blockIdx.x * E;
    float s = 0;
    // Keep each partial sum in registers. Peer memory traverses PCIe only once.
    float values[E / 256];
#pragma unroll
    for (int i = t; i < E; i += 256) {
        float a = x[i] + (other ? other[i] : 0.f);
        values[i / 256] = a;
        s += a * a;
    }
    __shared__ float sums[8];
    s = sum32(s);
    if (!(t % 32))
        sums[t / 32] = s;
    __syncthreads();
    float r = rsqrtf(sum32(t % 32 < 8 ? sums[t % 32] : 0.f) / E + (other ? 1e-8f : 1e-5f));
#pragma unroll
    for (int i = t; i < E; i += 256) {
        float z = values[i / 256] * r * (w ? w[i] : 1.f);
        y[i] = other ? y[i] + z : z;
    }
    // Keep the post-residual store and the exact original normalization tree.
    if (next) {
        __syncthreads();
        float acc = 0;
#pragma unroll
        for (int i = t; i < E; i += 256) {
            float a = y[i] + 0.f;
            values[i / 256] = a;
            acc += a * a;
        }
        acc = sum32(acc);
        if (!(t % 32))
            sums[t / 32] = acc;
        __syncthreads();
        float inv = rsqrtf(sum32(t % 32 < 8 ? sums[t % 32] : 0.f) / E + 1e-5f);
#pragma unroll
        for (int i = t; i < E; i += 256)
            next[blockIdx.x * E + i] = values[i / 256] * inv * weight[i];
    }
}
struct alignas(8) Row {
    char4 q[32];
    half d[4];
};
struct KV {
    Row k, v;
};
__device__ void quant(Row &r, float a, int j) {
    float m = fabsf(a);
    for (int i = 16; i; i /= 2)
        m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
    if (j % 32 == 0)
        r.d[j / 32] = __float2half(m / 127.f);
    ((signed char *)r.q)[j] = m ? __float2int_rn(a * (127.f / m)) : 0;
}
// One block per query/key head. Extra B ring entries protect in-flight prefill.
__global__ void prep(float *q, float *k, float *v, KV *cache, int pos, int cap, const float *qw, const float *kw,
                     const float *position) {
    if (position)
        pos = int(*position);
    int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    float *a = h < 16 ? q + t * A + 128 * h : k + t * 128;
    float x = a[j];
    __shared__ float ss[4];
    float s = sum32(x * x);
    if (j % 32 == 0)
        ss[j / 32] = s;
    __syncthreads();
    x *= rsqrtf((ss[0] + ss[1] + ss[2] + ss[3]) / 128 + 1e-5f) * (h < 16 ? qw : kw)[j];
    if (cap != CTX) {
        float sn, cs;
        sincosf((pos + t) * powf(500000.f, -float(j / 2) / 64), &sn, &cs);
        x = x * cs + __shfl_xor_sync(~0u, x, 1) * ((j & 1) ? sn : -sn);
    }
    if (h < 16)
        a[j] = x;
    else {
        KV &r = cache[(pos + t) % cap];
        quant(r.k, x, j);
        quant(r.v, v[t * 128 + j], j);
    }
}
__device__ float4 read4(const Row &r, int lane) {
    char4 c = r.q[lane];
    float d = __half2float(r.d[lane / 8]);
    return make_float4(c.x * d, c.y * d, c.z * d, c.w * d);
}
// Split the sequence across warps, then merge normalized partials via log-sum-exp.
struct Part {
    float4 o[32];
    float m, s;
};
// Reuse every dequantized K/V across H query heads within a warp.
template <int H>
__global__ void attend(const float4 *q, const KV *cache, Part *parts, int pos, int cap, int splits,
                       const float *position) {
    if (position) {
        pos = int(*position);
        splits = min(1024, ((cap == CTX ? pos + 1 : min(pos + 1, 2048)) + 15) / 16);
        if (blockIdx.z >= splits)
            return;
    }
    int lane = threadIdx.x % 32, h = (blockIdx.x * 4 + threadIdx.x / 32) * H, t = blockIdx.y;
    int end = pos + t + 1, start = cap == CTX ? 0 : max(0, end - 2048);
    float4 a[H], o[H] = {};
    float m[H], s[H] = {};
#pragma unroll
    for (int j = 0; j < H; j++) {
        a[j] = q[(16 * t + h + j) * 32 + lane];
        m[j] = -INFINITY;
    }
    for (int i = start + blockIdx.z; i < end; i += splits) {
        const KV &r = cache[cap == CTX ? i : i % cap];
        float4 k = read4(r.k, lane), v = read4(r.v, lane);
#pragma unroll
        for (int j = 0; j < H; j++) {
            float dot = sum32(a[j].x * k.x + a[j].y * k.y + a[j].z * k.z + a[j].w * k.w) * 0.08838834765f;
            float mx = fmaxf(m[j], dot), b = __expf(m[j] - mx), c = __expf(dot - mx);
            o[j].x = o[j].x * b + c * v.x;
            o[j].y = o[j].y * b + c * v.y;
            o[j].z = o[j].z * b + c * v.z;
            o[j].w = o[j].w * b + c * v.w;
            s[j] = s[j] * b + c;
            m[j] = mx;
        }
    }
#pragma unroll
    for (int j = 0; j < H; j++) {
        Part &p = parts[(t * 16 + h + j) * splits + blockIdx.z];
        p.o[lane] = o[j];
        if (!lane) {
            p.m = m[j];
            p.s = s[j];
        }
    }
}
__global__ void merge_parts(const Part *p, float *out, const float *gate, int splits, const float *position,
                            int cap) {
    if (position)
        splits = min(1024, ((cap == CTX ? int(*position) + 1 : min(int(*position) + 1, 2048)) + 15) / 16);
    int j = threadIdx.x, h = blockIdx.x, idx = h * 128 + j;
    p += h * splits;
    float m = -INFINITY;
    for (int i = 0; i < splits; ++i)
        m = fmaxf(m, p[i].m);
    float s = 0, a = 0;
    for (int i = 0; i < splits; ++i) {
        float f = __expf(p[i].m - m);
        s += f * p[i].s;
        a += f * ((const float *)p[i].o)[j];
    }
    out[idx] = a / s / (1.f + __expf(-gate[idx]));
}
__global__ void silu(float *g, float *u, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        g[i] = g[i] * u[i] / (1 + __expf(-g[i]));
}
template <class X, class Y> __global__ void castbuf(X *x, Y *y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        y[i] = Y(x[i]);
}

struct Layer {
    W q, k, v, gate, o, up, fg, down, joined;
    float *pre, *post, *fn, *fp, *qn, *kn;
    KV *cache;
    int cap;
};
// 9984 input columns leave a half warp of 16-element stripes at the end.
// Stage the activation once per SM, keep the Q8R dot order and mask the tail.
__global__ void __launch_bounds__(512) down9984(const char *w, const float4 *x, float *out) {
    constexpr int N = F / 16;
    __shared__ float4 sx[4][N];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = threadIdx.x; i < N * 4; i += 512)
        sx[i % 4][i / 4] = x[i];
    __syncthreads();
    for (int row = blockIdx.x * 32 + warp * 2; row < E; row += gridDim.x * 32) {
        float sums[2] = {};
#pragma unroll 2
        for (int t = lane; t < N; t += 32) {
            float4 xx[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                xx[i] = sx[i][t];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const char *r = w + (row + j) * (F / 32 * 34);
                uint4 p = __ldg((const uint4 *)(r + 16 * t));
                float d = __half2float(((const half *)(r + F))[t / 2]);
                unsigned v[4] = {p.x, p.y, p.z, p.w};
                float s = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    s = fmaf(float(int8_t(v[i])), xx[i].x, s);
                    s = fmaf(float(int8_t(v[i] >> 8)), xx[i].y, s);
                    s = fmaf(float(int8_t(v[i] >> 16)), xx[i].z, s);
                    s = fmaf(float(int8_t(v[i] >> 24)), xx[i].w, s);
                }
                sums[j] = fmaf(d, s, sums[j]);
            }
        }
        float a = sum32(sums[0]), b = sum32(sums[1]);
        if (!lane) {
            out[row] = a;
            out[row + 1] = b;
        }
    }
}
// One warp computes a matched gate/up pair from shared activations.
// Preserve Q8R lane order and multiply before dividing as in silu().
template<int Threads, int Unroll>
__global__ void __launch_bounds__(Threads) gateUp(const char *gate, const char *up, const float4 *x, float *out) {
    constexpr int N = E / 16;
    __shared__ float4 sx[4][N];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = threadIdx.x; i < N * 4; i += Threads)
        sx[i % 4][i / 4] = x[i];
    __syncthreads();
    for (int row = blockIdx.x * (Threads / 32) + warp; row < F; row += gridDim.x * (Threads / 32)) {
        float sums[2] = {};
#pragma unroll Unroll
        for (int t = lane; t < N; t += 32) {
            float4 xx[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                xx[i] = sx[i][t];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const char *r = (j ? up : gate) + row * (E / 32 * 34);
                uint4 p = __ldg((const uint4 *)(r + 16 * t));
                float d = __half2float(((const half *)(r + E))[t / 2]);
                unsigned v[4] = {p.x, p.y, p.z, p.w};
                float s = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    s = fmaf(float(int8_t(v[i])), xx[i].x, s);
                    s = fmaf(float(int8_t(v[i] >> 8)), xx[i].y, s);
                    s = fmaf(float(int8_t(v[i] >> 16)), xx[i].z, s);
                    s = fmaf(float(int8_t(v[i] >> 24)), xx[i].w, s);
                }
                sums[j] = fmaf(d, s, sums[j]);
            }
        }
        float a = sum32(sums[0]), b = sum32(sums[1]);
        if (!lane)
            out[row] = a * b / (1 + __expf(-a));
    }
}
// A total order on finite logits implements the original left-to-right argmax.
// Nonfinite values win locally so the host can reject the entire response.
struct Winner {
    float value;
    int token;
};
constexpr int Groups = 128;
__device__ Winner bestOf(Winner a, Winner b) {
    if (!isfinite(a.value))
        return a;
    if (!isfinite(b.value))
        return b;
    return a.value > b.value || (a.value == b.value && a.token < b.token) ? a : b;
}
__global__ void reduce_logits(const float *logits, Winner *groups, int base) {
    int lane = threadIdx.x;
    int i = blockIdx.x * 256 + lane;
    Winner a = {logits[i], i + base};
    for (i += gridDim.x * 256; i < V; i += gridDim.x * 256)
        a = bestOf(a, {logits[i], i + base});
    __shared__ Winner block[256];
    block[lane] = a;
    for (int stride = 128; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride)
            block[lane] = bestOf(block[lane], block[lane + stride]);
    }
    if (!lane)
        groups[blockIdx.x] = block[0];
}
// Push the partial over PCIe with many independent warps before the
// existing event. Alternate inboxes so the peer can read the previous one.
__global__ void pushPartial(const float4 *src, float4 *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E / 4)
        dst[i] = src[i];
}
struct Rank {
    float *inbox[2];
    bool push = getenv("GLIMMER_PUSH") && atoi(getenv("GLIMMER_PUSH"));
    Winner *groups;
    int id;
    cudaStream_t s;
    cudaEvent_t done;
    cublasHandle_t blas;
    Layer layers[52];
    W head;
    float *final, *x, *z, *q, *gate, *k, *v, *g, *u, *y, *logits;
    half *matrix, *hx, *hy;
    Part *parts;
    float *y2;
    bool verify = false;
    const float *position = nullptr;
    int grid = 0;
    void set() { CK(cudaSetDevice(id)); }
    void stats() {
        set();
        CK(cudaStreamSynchronize(s));
        size_t free, total;
        CK(cudaMemGetInfo(&free, &total));
        fprintf(stderr, "GPU%d free=%zu MiB total=%zu MiB\n", id, free >> 20, total >> 20);
    }
    void init(int d) {
        id = d;
        set();
        CK(cudaDeviceEnablePeerAccess(1 - d, 0));
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        BL(cublasCreate(&blas));
        BL(cublasSetStream(blas, s));
        x = alloc<float>(B * E + 1);
        y2 = alloc<float>(B * E);
        for (auto &buf : inbox) buf = alloc<float>(E);
        z = alloc<float>(B * E);
        y = alloc<float>(B * E);
        q = alloc<float>(B * A);
        gate = alloc<float>(B * A);
        k = alloc<float>(B * 128);
        v = alloc<float>(B * 128);
        g = alloc<float>(B * F);
        u = alloc<float>(B * F);
        logits = alloc<float>(4 * V);
        groups = alloc<Winner>(Groups);
        matrix = alloc<half>(E * F);
        hx = alloc<half>(B * F);
        hy = alloc<half>(B * F);
        parts = alloc<Part>(16 * (1024 + B * 8));
    }
    void mm(const W &w, float *in, float *out, int n) {
        if (n == 1 && w.n_in == F && w.n_out == E) {
            down9984<<<56, 512, 0, s>>>((const char *)w.data, (const float4 *)in, out);
            return;
        }
        if (n == 1 || verify) {
            fast::matvec(w, in, out, n, matrix, s);
            return;
        }
        int m = w.n_out, k = w.n_in;
        fast::packed_to_f16(w, 0, m, matrix, s);
        castbuf<<<(k * n + 255) / 256, 256, 0, s>>>(in, hx, k * n);
        const half one = __float2half(1), zero = __float2half(0);
        BL(cublasHgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, matrix, k, hx, k, &zero, hy, m));
        castbuf<<<(m * n + 255) / 256, 256, 0, s>>>(hy, out, m * n);
    }
    void attn(const Layer &l, int pos, int n, bool ready) {
        if (!ready)
            norm<<<n, 256, 0, s>>>(x, z, l.pre);
        bool joined = n == 1;
        if (joined)
            mm(l.joined, z, q, 1);
        else {
            mm(l.q, z, q, n);
            mm(l.k, z, k, n);
            mm(l.v, z, v, n);
            mm(l.gate, z, gate, n);
        }
        prep<<<dim3(17, n), 128, 0, s>>>(q, joined ? q + A : k, joined ? q + A + 128 : v, l.cache, pos, l.cap,
                                         l.qn, l.kn, position);
        if (verify) {
            for (int t = 0; t < n; t++)
                attention(l, pos + t, 1, t);
        } else
            attention(l, pos, n, 0);
        mm(l.o, q, y, n);
    }
    void attention(const Layer &l, int pos, int n, int row) {
        auto query = q + row * A;
        int len = l.cap == CTX ? pos + n : min(pos + n, 2048);
        int splits = min(max(1, (len + 15) / 16), max(1, 1024 / n));
        if (position)
            splits = l.cap == CTX ? grid : min(128, grid);
        if (len >= 1024 && (n >= 8 || len >= 8192))
            attend<4>
                <<<dim3(1, n, splits), 128, 0, s>>>((float4 *)query, l.cache, parts, pos, l.cap, splits, position);
        else
            attend<1>
                <<<dim3(4, n, splits), 128, 0, s>>>((float4 *)query, l.cache, parts, pos, l.cap, splits, position);
        merge_parts<<<n * 16, 128, 0, s>>>(parts, query, (n == 1 && !verify) ? q + A + 256 : gate + row * A,
                                           splits, position, l.cap);
    }
    bool fuseGate = !getenv("GLIMMER_GU") || atoi(getenv("GLIMMER_GU")) != 0;
    void ffn(const Layer &l, int n, bool ready, float *dest) {
        if (!ready)
            norm<<<n, 256, 0, s>>>(x, z, l.fn);
        if (n == 1 && !verify && fuseGate) {
            gateUp<256,2><<<112, 256, 0, s>>>((const char *)l.fg.data, (const char *)l.up.data,
                                                  (const float4 *)z, g);
        } else {
            mm(l.fg, z, g, n);
            mm(l.up, z, u, n);
            silu<<<(n * F + 255) / 256, 256, 0, s>>>(g, u, n * F);
        }
        mm(l.down, g, dest, n);
    }
};
const gguf_tensor &tensor(const gguf_file &file, string name, int k, int m, int type) {
    auto p = file.find(name + ".weight");
    if (!p || p->ne[0] != k || p->ne[1] != m || p->type != type || p->nelements() != int64_t(k) * m)
        throw runtime_error(
            name + " shape/type mismatch " +
            (p ? to_string(p->type) + " " + to_string(p->ne[0]) + "x" + to_string(p->ne[1]) : "missing"));
    return *p;
}
struct Model {
    Rank r[2];
    Winner *winners;
    // Level 0 uses two barriers. 1 alternates partial buffers, 2 fuses norms,
    // 3 replays graphs and reduces logits on device, 4 verifies CPU drafts.
    int level = 0;
    Draft *draft = nullptr;
    int choices[4];
    cudaGraphExec_t graphs[5] = {};
    ~Model() {
        for (auto exec : graphs)
            if (exec)
                cudaGraphExecDestroy(exec);
    }
    const gguf_tensor &emb;
    float *input, *scores;
    explicit Model(const gguf_file &file) : emb(tensor(file, "token_embd", E, 2 * V, 8)) {
        if (file.get_str("general.architecture", "") != "muse-glimmer" ||
            file.get_int("muse-glimmer.block_count", 0) != 52 ||
            file.get_int("muse-glimmer.attention.sliding_window", 0) != 2048)
            throw runtime_error("expected Muse Glimmer 1.5 30B");
        CK(cudaHostAlloc(&winners, 2 * Groups * sizeof(Winner), cudaHostAllocPortable));
        CK(cudaHostAlloc(&input, (B * E + 1) * sizeof(float), cudaHostAllocPortable));
        CK(cudaHostAlloc(&scores, 8 * V * sizeof(float), cudaHostAllocPortable));
        for (int d = 0; d < 2; d++)
            r[d].init(d);
        for (int i = 0; i <= 52; i++) {
            for (auto &a : r) {
                a.set();
                int d = a.id;
                string prefix = i == 52 ? "" : "blk." + to_string(i) + ".";
                auto scale = [&](string key, int n = E) {
                    auto &t = tensor(file, prefix + key, n, 1, 0);
                    float *p = alloc<float>(n);
                    CK(cudaMemcpyAsync(p, t.data, n * sizeof(float), cudaMemcpyHostToDevice, a.s));
                    return p;
                };
                auto weight = [&](string key, int k, int m, bool col = false, uint8_t *storage = nullptr) {
                    auto &t = tensor(file, prefix + key, col ? 2 * k : k, col ? m : 2 * m, 8);
                    size_t pitch = k / 32 * 34;
                    auto p = storage ? storage : alloc<uint8_t>(pitch * m);
                    const auto *src = t.data + d * pitch * (col ? 1 : m);
                    if (col) {
                        vector<uint8_t> buf(pitch * m);
                        for (int j = 0; j < m; j++)
                            memcpy(buf.data() + pitch * j, src + 2 * pitch * j, pitch);
                        CK(cudaMemcpyAsync(p, buf.data(), buf.size(), cudaMemcpyHostToDevice, a.s));
                        CK(cudaStreamSynchronize(a.s));
                    } else
                        CK(cudaMemcpyAsync(p, src, pitch * m, cudaMemcpyHostToDevice, a.s));
                    W w = fast::pack_weight(8, p, k, m, a.s);
                    if (w.layout != fast::LAYOUT_Q8R)
                        throw runtime_error("Q8R pack " + key);
                    return w;
                };
                if (i == 52) {
                    a.head = weight("output", E, V);
                    a.final = scale("output_norm");
                    a.stats();
                    continue;
                }
                Layer &l = a.layers[i];
                l.cap = i % 4 == 3 ? CTX : 2048 + B;
                l.cache = alloc<KV>(l.cap);
                l.pre = scale("attn_norm");
                l.post = scale("post_attention_norm");
                l.fn = scale("ffn_norm");
                l.fp = scale("post_ffw_norm");
                l.qn = scale("attn_q_norm", 128);
                l.kn = scale("attn_k_norm", 128);
                // One row-contiguous Q8R allocation, also viewable as four prompt matrices.
                constexpr size_t rowbytes = E / 32 * 34;
                uint8_t *qkv = alloc<uint8_t>((2 * A + 256) * rowbytes);
                l.q = weight("attn_q", E, A, false, qkv);
                l.k = weight("attn_k", E, 128, false, qkv + A * rowbytes);
                l.v = weight("attn_v", E, 128, false, qkv + (A + 128) * rowbytes);
                l.gate = weight("attn_gate", E, A, false, qkv + (A + 256) * rowbytes);
                l.joined = l.q;
                l.joined.n_out = 2 * A + 256;
                l.joined.bytes = l.joined.n_out * rowbytes;
                l.o = weight("attn_output", A, E, true);
                l.up = weight("ffn_up", E, F);
                l.fg = weight("ffn_gate", E, F);
                l.down = weight("ffn_down", F, E, true);
            }
            if (i % 10 == 0)
                fprintf(stderr, "loaded block %d\n", i);
        }
    }
    int run(const int *ids, int n, int pos, bool last, bool verify = false, bool decode = false) {
        if (n < 1 || n > B || pos < 0 || pos > CTX - n)
            throw runtime_error("context overflow");
        for (int t = 0; t < n; t++) {
            if (ids[t] < 0 || ids[t] >= 2 * V)
                throw runtime_error("token out of range");
            auto p = emb.data + size_t(ids[t]) * E / 32 * 34;
            for (int j = 0; j < E; j += 32, p += 34) {
                half h;
                memcpy(&h, p, 2);
                float d = __half2float(h);
                for (int o = 0; o < 32; o++)
                    input[t * E + j + o] = d * int8_t(p[2 + o]);
            }
        }
        bool replay = decode && level >= 3 && !draft && n == 1 && last;
        int bucket = pos < 256 ? 0 : pos < 2048 ? 1 : pos < 8191 ? 2 : pos < 16384 ? 3 : 4;
        int grids[] = {16, 128, 512, 1024, 1024};
        input[n * E] = float(pos);
        for (auto &a : r) {
            a.set();
            a.verify = verify;
            a.position = replay ? a.x + E : nullptr;
            a.grid = grids[bucket];
        }
        if (replay) {
            auto &exec = graphs[bucket];
            r[0].set();
            if (!exec) {
                double t = now();
                CK(cudaStreamBeginCapture(r[0].s, cudaStreamCaptureModeThreadLocal));
                CK(cudaEventRecord(r[0].done, r[0].s));
                r[1].set();
                CK(cudaStreamWaitEvent(r[1].s, r[0].done, 0));
                launch(n, pos, last, verify);
                r[1].set();
                CK(cudaEventRecord(r[1].done, r[1].s));
                r[0].set();
                CK(cudaStreamWaitEvent(r[0].s, r[1].done, 0));
                cudaGraph_t graph;
                CK(cudaStreamEndCapture(r[0].s, &graph));
                CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CK(cudaGraphDestroy(graph));
                cerr << "graph_bucket=" << bucket << " capture_s=" << now() - t << endl;
            }
            CK(cudaGraphLaunch(exec, r[0].s));
            CK(cudaStreamSynchronize(r[0].s));
        } else {
            launch(n, pos, last, verify);
            for (auto &a : r) {
                a.set();
                CK(cudaStreamSynchronize(a.s));
            }
        }
        if (!last)
            return -1;
        if (replay) {
            Winner best = winners[0];
            for (int j = 0; j < 2 * Groups; j++) {
                auto v = winners[j];
                if (!isfinite(v.value))
                    throw runtime_error("nonfinite logits");
                if (v.value > best.value || (v.value == best.value && v.token < best.token))
                    best = v;
            }
            return best.token;
        }
        for (int t = 0; t < (verify ? n : 1); t++) {
            auto row = scores + 2 * V * t;
            int best = 0;
            for (int j = 0; j < 2 * V; j++) {
                if (!isfinite(row[j]))
                    throw runtime_error("nonfinite logits");
                if (row[j] > row[best])
                    best = j;
            }
            choices[t] = best;
        }
        return choices[0];
    }
    void launch(int n, int pos, bool last, bool verify) {
        for (auto &a : r) {
            a.set();
            CK(cudaMemcpyAsync(a.x, input, (n * E + 1) * sizeof(float), cudaMemcpyHostToDevice, a.s));
            norm<<<n, 256, 0, a.s>>>(a.x, a.x, nullptr);
        }
        // Each peer finishes reading y before it advertises y2 and vice versa.
        // Thus one rendezvous per partial is enough with alternating buffers.
        bool fused = level >= 2 && n == 1;
        for (int i = 0; i < 52; i++)
            for (int ff = 0; ff < 2; ff++) {
                bool alt = ff && level >= 1;
                for (auto &a : r) {
                    a.set();
                    auto &l = a.layers[i];
                    if (!ff && !a.id && draft && draft->taps[i] >= 0) {
                        CK(cudaMemcpy2DAsync(draft->features.data() + draft->taps[i] * E, 5 * E * 4, a.x, E * 4,
                                             E * 4, n, cudaMemcpyDeviceToHost, a.s));
                    }
                    if (ff)
                        a.ffn(l, n, fused, alt ? a.y2 : a.y);
                    else
                        a.attn(l, pos, n, fused && i != 0);
                    if (fused && a.push)
                        pushPartial<<<26, 64, 0, a.s>>>((const float4 *)(alt ? a.y2 : a.y),
                                                       (float4 *)r[1 - a.id].inbox[ff]);
                    CK(cudaEventRecord(a.done, a.s));
                }
                for (auto &a : r) {
                    a.set();
                    auto &l = a.layers[i];
                    auto &peer = r[1 - a.id];
                    CK(cudaStreamWaitEvent(a.s, peer.done, 0));
                    auto next = !ff ? l.fn : (i == 51 ? a.final : a.layers[i + 1].pre);
                    norm<<<n, 256, 0, a.s>>>(alt ? a.y2 : a.y, a.x, ff ? l.fp : l.post, fused && a.push ? a.inbox[ff] : (alt ? peer.y2 : peer.y),
                                             fused ? a.z : nullptr, next);
                }
                if (level == 0) {
                    for (auto &a : r) {
                        a.set();
                        CK(cudaEventRecord(a.done, a.s));
                    }
                    for (auto &a : r) {
                        a.set();
                        CK(cudaStreamWaitEvent(a.s, r[1 - a.id].done, 0));
                    }
                }
            }
        if (last)
            for (auto &a : r) {
                a.set();
                int rows = verify ? n : 1;
                if (!fused)
                    norm<<<rows, 256, 0, a.s>>>(a.x + (n - rows) * E, a.z, a.final);
                a.mm(a.head, a.z, a.logits, rows);
                if (a.position) {
                    reduce_logits<<<Groups, 256, 0, a.s>>>(a.logits, a.groups, a.id * V);
                    CK(cudaMemcpyAsync(winners + Groups * a.id, a.groups, Groups * sizeof(Winner),
                                       cudaMemcpyDeviceToHost, a.s));
                } else
                    CK(cudaMemcpy2DAsync(scores + a.id * V, 2 * V * 4, a.logits, V * 4, V * 4, rows,
                                         cudaMemcpyDeviceToHost, a.s));
            }
    }
};

#ifndef P100E_GLIMMER_ENGINE
int main(int argc, char **argv) try {
    if (argc < 4)
        throw runtime_error("p100e-glimmer FILE {inspect|ref|run|depth|tokens|worker|template} PROMPT "
                            "[generate=32] [repeat=1] [pad=0] [batch=256]");
    gguf_file file(argv[1]);
    string mode = argv[2], prompt = argv[3];
    if (mode == "template") {
        cout << file.get_str("tokenizer.chat_template", "");
        return 0;
    }
    if (prompt == "-")
        prompt.assign(istreambuf_iterator<char>(cin), istreambuf_iterator<char>());
    if (mode == "inspect") {
        for (auto &[key, val] : file.kv)
            if (key.find("muse-glimmer") == 0 || key == "general.architecture")
                cout << key << " " << val.s << " " << val.u << " " << val.i << " " << val.f << "\n";
        for (auto &t : file.tensors)
            if (t.name.substr(0, 6) == "blk.0." || t.name.substr(0, 4) != "blk.")
                cout << t.name << " " << t.type << " " << t.ne[0] << " " << t.ne[1] << "\n";
        cout << file.get_str("tokenizer.chat_template", "") << endl;
        return 0;
    }
    int count = argc > 4 ? stoi(argv[4]) : 32, reps = argc > 5 ? stoi(argv[5]) : 1,
        pad = argc > 6 ? stoi(argv[6]) : 0, batch = argc > 7 ? stoi(argv[7]) : B;
    if (batch < 1 || batch > B || count < 1 || reps < 1 || pad < 0 || pad > CTX)
        throw runtime_error("invalid arguments");
    if (!ggml_backend_reg_count())
        throw runtime_error("No CPU backend registered for tokenizer and draft");
    auto mp = llama_model_default_params();
    mp.vocab_only = mode != "ref";
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t cpu_only[] = {nullptr};
    mp.devices = cpu_only;
    auto lm = llama_model_load_from_file(argv[1], mp);
    if (!lm)
        throw runtime_error("model load");
    auto voc = llama_model_get_vocab(lm);
    if (llama_vocab_n_tokens(voc) != 2 * V)
        throw runtime_error("unexpected vocabulary");
    bool worker = mode == "worker";
    unique_ptr<Model> model;
    unique_ptr<Draft> drafter;
    int level = getenv("GLIMMER_LEVEL") ? stoi(getenv("GLIMMER_LEVEL")) : 3;
    if (worker) {
        model.reset(new Model(file));
        cout << "READY" << endl;
    }
    do {
        if (worker) {
            size_t bytes;
            if (!(cin >> mode >> level >> count >> reps >> pad >> batch >> bytes))
                break;
            if (cin.get() != '\n' || bytes > 16777216 || count < 1 || reps < 1 || batch < 1 || batch > B ||
                pad < 0 || pad > CTX)
                throw runtime_error("invalid worker request");
            prompt.resize(bytes);
            if (!cin.read(prompt.data(), bytes))
                throw runtime_error("short worker request");
        }
        if (level < 0 || level > 4)
            throw runtime_error("bad optimization level");
        vector<int> ids(prompt.size() + 32);
        int n = llama_tokenize(voc, prompt.data(), prompt.size(), ids.data(), ids.size(), true, true);
        if (n > 0 && ids.front() != 200000) {
            ids.insert(ids.begin(), 200000);
            ++n;
        }
        if (n < 1)
            throw runtime_error("tokenize");
        ids.resize(n);
        if (pad > n)
            ids.insert(ids.begin() + 1, pad - n, ids.back());
        n = ids.size();
        if (count > CTX - n + 1)
            throw runtime_error("request too long");
        cout << "prompt=" << n << " first=" << ids.front() << " last=" << ids.back() << endl;
        if (worker && mode != "run" && mode != "depth")
            throw runtime_error("worker mode");
        if (mode == "tokens") {
            llama_model_free(lm);
            return 0;
        }
        if (mode == "ref") {
            auto cp = llama_context_default_params();
            cp.n_ctx = max(512, n + count);
            cp.n_batch = cp.n_ctx;
            cp.n_threads = cp.n_threads_batch = 12;
            cp.offload_kqv = false;
            auto ctx = llama_init_from_model(lm, cp);
            if (!ctx || llama_decode(ctx, llama_batch_get_one(ids.data(), n)))
                throw runtime_error("reference");
            float *p = llama_get_logits_ith(ctx, -1);
            cout << "reference=" << (max_element(p, p + 2 * V) - p) << endl;
            ofstream("ref.bin", ios::binary).write((char *)p, V * 2 * 4);
            llama_free(ctx);
            llama_model_free(lm);
            return 0;
        }
        if (mode != "run" && mode != "depth")
            throw runtime_error("invalid mode");
        // Synthetic depth is for timing only. The prefix contains zero keys/values.
        int base = mode == "depth" ? CTX - n - count + 1 : 0;
        double start = now();
        if (!model) {
            model.reset(new Model(file));
            cerr << "load_s=" << now() - start << endl;
        }
        auto &m = *model;
        m.level = level;
        if (level == 4 && !drafter) {
            auto path = getenv("GLIMMER_DRAFT");
            if (!path || base)
                throw runtime_error("set GLIMMER_DRAFT, real prompts only");
            drafter.reset(new Draft(argv[1], path));
        }
        if (base && level == 4)
            throw runtime_error("draft requires real prefix");
        m.draft = level == 4 ? drafter.get() : nullptr;
        if (base)
            for (auto &a : m.r) {
                a.set();
                for (auto &l : a.layers)
                    CK(cudaMemsetAsync(l.cache, 0, sizeof(KV) * l.cap, a.s));
                a.stats();
            }
        for (int trial = 0; trial < reps; trial++) {
            start = now();
            int id = -1;
            if (m.draft)
                llama_memory_clear(llama_get_memory(m.draft->ctx), true);
            for (int j = 0; j < n; j += batch) {
                int rows = min(batch, n - j);
                id = m.run(ids.data() + j, rows, base + j, j + batch >= n);
                if (m.draft)
                    m.draft->inject(j, rows);
            }
            double t = now();
            vector<int> out{id};
            vector<float> first(m.scores, m.scores + 2 * V);
            int rounds = 0, accepted = 0, proposed = 0;
            double draft_time = 0, verify_time = 0;
            while (int(out.size()) < count && (base || !llama_vocab_is_eog(voc, out.back()))) {
                int pos = base + n + int(out.size()) - 1;
                if (!m.draft) {
                    id = m.run(&id, 1, pos, true, false, true);
                    out.push_back(id);
                    continue;
                }
                int rows = min(4, count - int(out.size())), block[4] = {out.back()};
                double begin = now();
                if (rows > 1)
                    m.draft->propose(pos, block, rows);
                double after = now();
                m.run(block, rows, pos, true, rows > 1);
                int consumed = 0;
                for (int i = 0; i < rows; i++) {
                    int next = m.choices[i];
                    out.push_back(next);
                    consumed++;
                    if (i + 1 == rows || llama_vocab_is_eog(voc, next) || next != block[i + 1])
                        break;
                    accepted++;
                }
                // Speculative rows beyond consumed are never visible to the next causal query.
                // They overwrite at most three of the 256 spare ring slots.
                double verified = now();
                if (int(out.size()) < count && !llama_vocab_is_eog(voc, out.back()))
                    m.draft->inject(pos, consumed);
                draft_time += after - begin + now() - verified;
                verify_time += verified - after;
                proposed += rows - 1;
                rounds++;
            }
            double elapsed = now() - t;
            for (float &f : first)
                f = 20.f * tanhf(f * 0.19611613513818404f / 20.f);
            if (!worker)
                ofstream("gpu.bin", ios::binary).write((char *)first.data(), V * 2 * 4);
            if (m.draft)
                cerr << "rounds=" << rounds << " proposed=" << proposed << " accepted=" << accepted
                     << " draft_s=" << draft_time << " verify_s=" << verify_time << endl;
            if (worker || getenv("GLIMMER_TRACE")) {
                cout << "ids";
                for (int tok : out)
                    cout << " " << tok;
                cout << endl;
            }
            cout << "synthetic_prefix=" << base << " trial=" << trial << " batch=" << batch << " first=" << out[0]
                 << " pp_s=" << t - start << " pp_tps=" << n / (t - start) << " steps=" << out.size() - 1
                 << " decode_s=" << elapsed << " tg_tps=" << (out.size() - 1) / elapsed << endl;
            string rendered;
            if (!base)
                for (int tok : out) {
                    char piece[8192];
                    int l = llama_token_to_piece(voc, tok, piece, sizeof(piece), 0, true);
                    if (l > 0)
                        rendered.append(piece, l);
                }
            if (worker)
                cout << "bytes " << rendered.size() << endl;
            cout << rendered << endl;
            for (auto &r : m.r)
                r.stats();
        }
        if (worker)
            cout << "DONE" << endl;
    } while (worker);
    llama_model_free(lm);
    return 0;
} catch (exception &e) {
    cerr << e.what() << endl;
    return 1;
}
#endif
