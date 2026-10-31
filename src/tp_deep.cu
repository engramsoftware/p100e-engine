// LoRA through the whole model, see tp_deep.h. tools/train/ref_tail.py and ref_gdn.py are the formula sheets.
// Bound: the products are cuBLAS on f32 row tiles (issue-bound, 2.5 TMAC/s per P100 measured, tests/train_tmv_bench.cu).
// The delta-net scan and its adjoint run one thread per value head: plain CUDA until a measurement says they matter.
#include "tp_deep.h"
#include "kernels.cuh"
#include "fast/fused.cuh"
#include "fast/gemm.cuh"
#include "fast/unpack.cuh"
#include "../third_party/ggml/convert.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace p100e {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS error ") + std::to_string((int) e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

#include "tp_train_k.cuh"

namespace {

__device__ __forceinline__ float silu_d(float v) { return v * sig(v); }
__device__ __forceinline__ float dsilu_d(float v) { const float s = sig(v); return s + v * s * (1.0f - s); }

// causal depthwise conv, zero history (ref_gdn.conv_fwd): o = sum_k w[k] y[t - (K - 1) + k], so = silu(o)
__global__ void conv_fwd_k(const float * __restrict__ y, const float * __restrict__ w, float * __restrict__ o, float * __restrict__ so, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float x = y[(int64_t) t * C + c], v = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        o[(int64_t) t * C + c] = v;
        so[(int64_t) t * C + c] = silu_d(v);
        s0 = s1; s1 = s2; s2 = x;
    }
}
// ref_gdn.conv_rev on sob * dsilu(o)
__global__ void conv_rev_k(const float * __restrict__ sob, const float * __restrict__ o, const float * __restrict__ w, float * __restrict__ yb, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;       // ob[t + 1], ob[t + 2], ob[t + 3]
    for (int t = T - 1; t >= 0; --t) {
        const float ob = sob[(int64_t) t * C + c] * dsilu_d(o[(int64_t) t * C + c]);
        yb[(int64_t) t * C + c] = ob * w3 + b1 * w2 + b2 * w1 + b3 * w0;
        b3 = b2; b2 = b1; b1 = ob;
    }
}
// x + stride: rows of D, out = l2 normed (rsqrt(sum + 1e-6), the HF form)
__global__ void l2n_k(const float * __restrict__ x, int64_t ld, float * __restrict__ raw, float * __restrict__ y, int H, int D) {
    const int t = blockIdx.x / H, h = blockIdx.x % H;
    const float * r = x + (int64_t) t * ld + h * D;
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += r[i] * r[i];
    const float m = rsqrtf(ss + 1e-6f);
    float * o = y + (int64_t) blockIdx.x * D, * w = raw + (int64_t) blockIdx.x * D;
    for (int i = 0; i < D; ++i) { w[i] = r[i]; o[i] = r[i] * m; }
}
__global__ void l2n_rev_k(const float * __restrict__ x, const float * __restrict__ nb, float * __restrict__ o, int D) {
    const float * r = x + (int64_t) blockIdx.x * D, * b = nb + (int64_t) blockIdx.x * D;
    float * q = o + (int64_t) blockIdx.x * D;
    float ss = 0.0f, d = 0.0f;
    for (int i = 0; i < D; ++i) { ss += r[i] * r[i]; d += b[i] * r[i]; }
    const float m = ss + 1e-6f, i1 = rsqrtf(m), i3 = i1 / m;
    for (int i = 0; i < D; ++i) q[i] = b[i] * i1 - r[i] * i3 * d;
}
__global__ void gates_k(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ dt, const float * __restrict__ ssm_a,
                        float * __restrict__ e, float * __restrict__ beta, int64_t n, int H) {
    FOR_N(n);
    const int h = (int) (i % H);
    const float z = a[i] + dt[h];
    const float sp = z > 20.0f ? z : log1pf(expf(z));
    e[i] = expf(sp * ssm_a[h]);
    beta[i] = sig(b[i]);
}
// ref_gdn.backward tail: ab = eb * e * ssm_a * sigmoid(a + dt), bb = betab * beta (1 - beta)
__global__ void gates_rev_k(const float * __restrict__ eb, const float * __restrict__ betab, const float * __restrict__ e, const float * __restrict__ beta,
                            const float * __restrict__ a, const float * __restrict__ dt, const float * __restrict__ ssm_a,
                            float * __restrict__ ab, float * __restrict__ bb, int64_t n, int H) {
    FOR_N(n);
    const int h = (int) (i % H);
    ab[i] = eb[i] * e[i] * ssm_a[h] * sig(a[i] + dt[h]);
    bb[i] = betab[i] * beta[i] * (1.0f - beta[i]);
}
// the recurrence, tokens [t0, t1), state in place; save: state after each token [t - t0][H][D][D] (nullptr: none).
// S[h][key dim i][value dim j]; key head h % Hk, as the engine. One block per value head, one thread per value dim j:
// the columns of S do not interact, so the 128 x 128 update runs on 128 lanes
__global__ void __launch_bounds__(128) gdn_scan_k(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float * __restrict__ e,
                           const float * __restrict__ beta, float * __restrict__ S0, float * __restrict__ out, float * __restrict__ save,
                           int t0, int t1, int Hk, int Hv, int D) {
    const int h = blockIdx.x, hk = h % Hk, j = threadIdx.x;
    float * S = S0 + (int64_t) h * D * D;
    const float scale = rsqrtf((float) D);
    for (int t = t0; t < t1; ++t) {
        const float * kt = k + ((int64_t) t * Hk + hk) * D, * qt = q + ((int64_t) t * Hk + hk) * D;
        const float vj = v[((int64_t) t * Hv + h) * D + j];
        const float eg = e[(int64_t) t * Hv + h], bt = beta[(int64_t) t * Hv + h];
        float sk = 0.0f;
        for (int i = 0; i < D; ++i) { S[i * D + j] *= eg; sk += kt[i] * S[i * D + j]; }
        const float dl = (vj - sk) * bt;
        float ov = 0.0f;
        for (int i = 0; i < D; ++i) { S[i * D + j] += kt[i] * dl; ov += qt[i] * S[i * D + j]; }
        out[((int64_t) t * Hv + h) * D + j] = ov * scale;
        if (save) {
            float * w = save + ((int64_t) (t - t0) * Hv + h) * D * D;
            for (int i = 0; i < D; ++i) w[i * D + j] = S[i * D + j];
        }
    }
}
// ref_gdn.backward's token loop for tokens [t0, t1) in reverse. Sprev: state before token t0, save: as gdn_scan_k, Sb: the
// adjoint state, carried between chunks. qb, kb [T][Hv][D] per value head (several value heads share a key head: gathered
// after), vb [T][Hv][D], bb, eb [T][Hv]. One block per value head, three passes per token: columns (thread j), rows
// (thread i: qb, kb sum over j, which no column pass can write without a reduction per element), columns.
__global__ void __launch_bounds__(128) gdn_adj_k(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, const float * __restrict__ e,
                          const float * __restrict__ beta, const float * __restrict__ S_start, const float * __restrict__ save, float * __restrict__ Sb0,
                          const float * __restrict__ oub, float * __restrict__ qb, float * __restrict__ kb, float * __restrict__ vb,
                          float * __restrict__ bb, float * __restrict__ eb, int t0, int t1, int Hk, int Hv, int D) {
    __shared__ float so[128], sdl[128], sskb[128], sbs[128], ses[128];
    const int h = blockIdx.x, hk = h % Hk, id = threadIdx.x;
    float * Sb = Sb0 + (int64_t) h * D * D;
    const float scale = rsqrtf((float) D);
    for (int t = t1 - 1; t >= t0; --t) {
        const float * Sp0 = t > t0 ? save + ((int64_t) (t - 1 - t0) * Hv + h) * D * D : S_start + (int64_t) h * D * D;
        const float * kt = k + ((int64_t) t * Hk + hk) * D, * qt = q + ((int64_t) t * Hk + hk) * D;
        const float eg = e[(int64_t) t * Hv + h], bt = beta[(int64_t) t * Hv + h];
        // columns: thread = value dim j
        {
            const int j = id;
            const float o = oub[((int64_t) t * Hv + h) * D + j] * scale;
            float sk = 0.0f;
            for (int i = 0; i < D; ++i) sk += kt[i] * Sp0[i * D + j] * eg;
            const float rv = v[((int64_t) t * Hv + h) * D + j] - sk, dl = rv * bt;
            float db = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float sb = Sb[i * D + j] + qt[i] * o;
                Sb[i * D + j] = sb;
                db += kt[i] * sb;
            }
            vb[((int64_t) t * Hv + h) * D + j] = db * bt;
            so[j] = o; sdl[j] = dl; sskb[j] = -db * bt; sbs[j] = db * rv;
        }
        __syncthreads();
        // rows: thread = key dim i
        {
            const int i = id;
            const float ki = kt[i];
            float qs = 0.0f, ks = 0.0f;
            for (int j = 0; j < D; ++j) {
                const float sp = Sp0[i * D + j] * eg;
                qs += (sp + ki * sdl[j]) * so[j];
                ks += Sb[i * D + j] * sdl[j] + sp * sskb[j];
            }
            qb[((int64_t) t * Hv + h) * D + i] = qs;
            kb[((int64_t) t * Hv + h) * D + i] = ks;
        }
        __syncthreads();
        // columns: the adjoint state one token back
        {
            const int j = id;
            const float skb = sskb[j];
            float es = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float spb = Sb[i * D + j] + kt[i] * skb;
                es += spb * Sp0[i * D + j];
                Sb[i * D + j] = spb * eg;
            }
            ses[j] = es;
        }
        __syncthreads();
        if (id == 0) {
            float bs = 0.0f, es = 0.0f;
            for (int j = 0; j < D; ++j) { bs += sbs[j]; es += ses[j]; }
            bb[(int64_t) t * Hv + h] = bs;
            eb[(int64_t) t * Hv + h] = es;
        }
        __syncthreads();
    }
}
// [T][Hv][D] per value head -> [T][Hk][D] per key head: sum of the value heads h with h % Hk == hk
__global__ void gather_k(const float * __restrict__ x, float * __restrict__ y, int Hk, int Hv, int D) {
    const int t = blockIdx.x / Hk, hk = blockIdx.x % Hk;
    float * o = y + (int64_t) blockIdx.x * D;
    for (int i = 0; i < D; ++i) o[i] = 0.0f;
    for (int h = hk; h < Hv; h += Hk) {
        const float * r = x + ((int64_t) t * Hv + h) * D;
        for (int i = 0; i < D; ++i) o[i] += r[i];
    }
}
// rmsnorm_gated reverse (ref_gdn.backward): oub and zb from nb
__global__ void rms_gated_rev_k(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z, const float * __restrict__ nb,
                                float * __restrict__ oub, float * __restrict__ zb, int D, float eps) {
    const int64_t off = (int64_t) blockIdx.x * D;
    const float * r = x + off, * zr = z + off, * nr = nb + off;
    float * ou = oub + off, * zo = zb + off;
    float ss = 0.0f, d = 0.0f;
    for (int i = 0; i < D; ++i) { ss += r[i] * r[i]; d += nr[i] * w[i] * silu_d(zr[i]) * r[i]; }
    const float m = ss / D + eps, i1 = rsqrtf(m), i3 = i1 / m;
    for (int i = 0; i < D; ++i) {
        ou[i] = nr[i] * w[i] * silu_d(zr[i]) * i1 - r[i] / D * i3 * d;
        zo[i] = nr[i] * r[i] * i1 * w[i] * dsilu_d(zr[i]);
    }
}
// cotangent of [q | k | v] rows of so
__global__ void so_merge_k(const float * __restrict__ qb, const float * __restrict__ kb, const float * __restrict__ vb, float * __restrict__ o, int C, int nq) {
    const int t = blockIdx.x;
    float * r = o + (int64_t) t * C;
    for (int i = 0; i < nq; ++i) { r[i] = qb[(int64_t) t * nq + i]; r[nq + i] = kb[(int64_t) t * nq + i]; }
    const int nv = C - 2 * nq;
    for (int i = 0; i < nv; ++i) r[2 * nq + i] = vb[(int64_t) t * nv + i];
}

std::string bnd(int il, const char * s) { return "blk." + std::to_string(il) + "." + s; }
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

} // namespace

float * tp_deep::alloc(size_t floats) {
    void * p = nullptr;
    CK(cudaMalloc(&p, floats * 4));
    return (float *) p;
}

const dev_weight & tp_deep::wt(int r, const std::string & name) const {
    const auto it = M_.rk_[r].w.find(name);
    if (it == M_.rk_[r].w.end()) throw std::runtime_error("tp_deep: weight not loaded: " + name);
    return it->second;
}

tp_deep::mod * tp_deep::find(int il, const char * s) {
    const std::string n = std::to_string(il) + "." + s;
    for (int i = layer_mods_[il]; i < (int) mods_.size() && mods_[i].il == il; ++i) if (mods_[i].name == n) return &mods_[i];
    throw std::runtime_error("tp_deep: no module " + n);
}

tp_deep::tp_deep(tp_model & m, const opts & o) : M_(m), o_(o), rng_(o.seed) {
    if (M_.net_ || M_.pnet_) throw std::runtime_error("tp_deep: one process only");
    s_ = o_.alpha / o_.r;
    // defaults from the P100 A/B at T = 2048: P2P +12% and SKIP +4% change no bit; FOLD +13% fails the gradient
    // check (f16 inputs), KEEP -14% at T = 512 (the host copies cost more than the recompute)
    auto env = [](const char * n, bool d) { const char * e = getenv(n); return e && *e ? atoi(e) != 0 : d; };
    fold_ = env("P100E_DEEP_FOLD", false); p2p_ = env("P100E_DEEP_P2P", true); skip_ = env("P100E_DEEP_SKIP", true); keep_ = env("P100E_DEEP_KEEP", false);
    once_ = env("P100E_DEEP_ONCE", false); gck_ = env("P100E_DEEP_GCK", false); prof_ = env("P100E_DEEP_PROF", false);
    first_ = o_.first_layer;
    if (o_.no_tail) return;
    printf("tp_deep: fold %d p2p %d skip %d keep %d once %d gck %d first %d\n", fold_, p2p_, skip_, keep_, once_, gck_, first_);
    const int R = (int) M_.rk_.size(), L = M_.L_, T = o_.max_t, E = M_.E_, HD = M_.HD_, D = M_.DK_, r_ = o_.r;
    if (M_.DV_ != D) throw std::runtime_error("tp_deep: DK != DV");
    if (M_.HV_ % M_.HK_) throw std::runtime_error("tp_deep: HV % HK");
    layer_mods_.assign(L + 1, 0);
    for (int il = 0; il < L; ++il) {
        layer_mods_[il] = (int) mods_.size();
        if (il < first_) continue;
        const bool attn = (il + 1) % M_.full_attn_interval_ == 0;
        const std::string pre = "model.language_model.layers." + std::to_string(il) + ".";
        struct d { const char * n, * w; std::string hf; int kind; };   // kind 0 output split, 1 input split; split dim below
        std::vector<d> ds;
        if (attn) {
            ds.push_back({"q", "attn_q.weight", pre + "self_attn.q_proj", 0});
            ds.push_back({"k", "attn_k.weight", pre + "self_attn.k_proj", 0});
            ds.push_back({"v", "attn_v.weight", pre + "self_attn.v_proj", 0});
            ds.push_back({"o", "attn_output.weight", pre + "self_attn.o_proj", 1});
        }
        ds.push_back({"gate", "ffn_gate.weight", pre + "mlp.gate_proj", 0});
        ds.push_back({"up", "ffn_up.weight", pre + "mlp.up_proj", 0});
        ds.push_back({"down", "ffn_down.weight", pre + "mlp.down_proj", 1});
        if (!attn && o_.mixer) {
            ds.push_back({"qkv", "attn_qkv.weight", pre + "linear_attn.in_proj_qkv", 0});
            ds.push_back({"z", "attn_gate.weight", pre + "linear_attn.in_proj_z", 0});
            ds.push_back({"out", "ssm_out.weight", pre + "linear_attn.out_proj", 1});
        }
        int slot = 0;
        for (const d & q : ds) {
            const gguf_tensor * t = M_.g_.find(bnd(il, q.w));
            if (!t) throw std::runtime_error(std::string("tp_deep: missing ") + q.w);
            mod x;
            x.name = std::to_string(il) + "." + q.n; x.hf = q.hf; x.w = bnd(il, q.w); x.il = il; x.slot = slot++;
            x.n_in = t->ne[0]; x.n_out = t->ne[1];
            const size_t na = (size_t) r_ * x.n_in, nb = (size_t) x.n_out * r_;
            x.A.resize(na); x.B.assign(nb, 0.0f); x.dA.assign(na, 0.0f); x.dB.assign(nb, 0.0f);
            x.mA.assign(na, 0.0f); x.vA.assign(na, 0.0f); x.mB.assign(nb, 0.0f); x.vB.assign(nb, 0.0f);
            std::uniform_real_distribution<float> u(-1.0f / sqrtf((float) x.n_in), 1.0f / sqrtf((float) x.n_in));
            for (float & v : x.A) v = u(rng_);
            x.p.resize(R);
            for (int rk = 0; rk < R; ++rk) {
                piece & p = x.p[rk];
                const tp_rank_dims & Dm = M_.split_.rk[rk];
                p.ar = {{0, x.n_in}}; p.br = {{0, x.n_out}};
                const std::string nm(q.n);
                // the delta-net slices of tp_model::init: q | k | one range per v group, v heads of a group
                const int64_t k0 = Dm.kh.b, kn = Dm.kh.n, HK = M_.HK_, HV = M_.HV_, DK = M_.DK_;
                rng vr;
                for (int64_t g = 0; g < HV / HK; ++g) vr.push_back({(g * HK + k0) * DK, (g * HK + k0 + kn) * DK});
                if (nm == "q") p.br = {{Dm.q.b * 2 * HD, Dm.q.e() * 2 * HD}};
                else if (nm == "k" || nm == "v") p.br = {{Dm.kv.b * HD, Dm.kv.e() * HD}};
                else if (nm == "o") p.ar = {{Dm.q.b * HD, Dm.q.e() * HD}};
                else if (nm == "gate" || nm == "up") p.br = {{Dm.ff.b, Dm.ff.e()}};
                else if (nm == "down") p.ar = {{Dm.ff.b, Dm.ff.e()}};
                else if (nm == "qkv") {
                    p.br = {{k0 * DK, (k0 + kn) * DK}, {HK * DK + k0 * DK, HK * DK + (k0 + kn) * DK}};
                    for (auto & v : vr) p.br.push_back({2 * HK * DK + v.first, 2 * HK * DK + v.second});
                } else if (nm == "z") p.br = vr;
                else if (nm == "out") p.ar = vr;
                p.an = 0; p.bn = 0;
                for (auto & v : p.ar) p.an += v.second - v.first;
                for (auto & v : p.br) p.bn += v.second - v.first;
                if (p.bn != wt(rk, x.w).pk.n_out || p.an != wt(rk, x.w).pk.n_in) throw std::runtime_error("tp_deep: slice mismatch on " + x.w);
                CK(cudaSetDevice(M_.rk_[rk].dev));
                const size_t a = (size_t) r_ * p.an, b = (size_t) p.bn * r_;
                p.A = alloc(a); p.B = alloc(b); p.dA = alloc(a); p.dB = alloc(b);
            }
            mods_.push_back(std::move(x));
        }
    }
    layer_mods_[L] = (int) mods_.size();
    rb_.resize(R);
    for (int rk = 0; rk < R; ++rk) {
        rank_state & S = M_.rk_[rk];
        rbuf & B = rb_[rk];
        CK(cudaSetDevice(S.dev));
        const size_t TE = (size_t) T * E, TF = (size_t) T * S.FFl, TQ = (size_t) T * S.Hl * HD, TK = (size_t) T * S.HKVl * HD;
        const size_t TC = (size_t) T * S.Cl, TV = (size_t) T * S.HVl * D, TH = (size_t) T * S.HVl, Tq = (size_t) T * S.HKl * D;
        for (float ** p : {&B.x, &B.cur, &B.y, &B.tb, &B.cb, &B.xb}) *p = alloc(TE);
        for (float ** p : {&B.g, &B.u, &B.a, &B.ab}) *p = alloc(TF);
        for (float ** p : {&B.q0, &B.gate, &B.qr, &B.b, &B.bg, &B.bgb, &B.bb, &B.qb}) *p = alloc(TQ);
        B.qg = alloc(TQ * 2); B.qgb = alloc(TQ * 2);
        for (float ** p : {&B.k0, &B.kr, &B.v, &B.kb, &B.kb2, &B.vb}) *p = alloc(TK);
        B.P = alloc((size_t) S.Hl * T * T); B.cc = alloc((size_t) T * T);
        for (float ** p : {&B.so, &B.o, &B.y0, &B.y0b, &B.ss}) *p = alloc(TC);
        for (float ** p : {&B.hq, &B.hk, &B.hqn, &B.hkn, &B.qbn, &B.kbn, &B.gq, &B.gk}) *p = alloc(Tq);
        for (float ** p : {&B.hv, &B.zz, &B.zb, &B.gout, &B.nn, &B.nb, &B.oub, &B.qbh, &B.kbh, &B.vbh}) *p = alloc(TV);
        for (float ** p : {&B.aa, &B.ba, &B.e, &B.beta, &B.bth, &B.ebh, &B.ab2, &B.bb2}) *p = alloc(TH);
        const size_t St = (size_t) S.HVl * D * D;
        B.St = alloc(St); B.Sb = alloc(St); B.Sck = alloc(St * (T / CHUNK + 2)); B.Sall = alloc(St * CHUNK);
        B.rtmp = alloc((size_t) T * r_);
        for (float *& p : B.tmp) p = alloc((size_t) T * r_);
        int64_t mi = E;
        for (int64_t v : {(int64_t) S.FFl, (int64_t) S.Hl * HD, (int64_t) S.HVl * D}) mi = std::max(mi, v);
        B.w16 = (half *) alloc((size_t) RT_ * mi / 2 + 4);
        B.w32 = alloc((size_t) RT_ * mi);
        B.pos = (int32_t *) alloc((size_t) T * 2);
        B.neg = B.pos + T;
        std::vector<int32_t> ph((size_t) T * 2);
        for (int t = 0; t < T; ++t) { ph[t] = t; ph[(size_t) T + t] = -t; }
        h2d(S.s, B.pos, ph.data(), ph.size() * 4);
        B.hl = alloc((size_t) HEAD_ROWS * S.VL); B.hh = alloc((size_t) HEAD_ROWS * E); B.hg = alloc((size_t) HEAD_ROWS * E);
        B.rv = alloc(HEAD_ROWS * 2);
        B.rd = (double *) alloc(HEAD_ROWS * 2);
        B.li = (int *) alloc(HEAD_ROWS);
        B.peer = R > 1 && p2p_ ? alloc(TE) : nullptr;
        if (once_) { wc_bytes_ = (size_t) 1100 << 20; B.wc = alloc(wc_bytes_ / 4); }
        B.gs = nullptr; B.gs_bytes = 0;
        if (fold_) { B.gs_bytes = fast::gemm_scratch_min_bytes(mi, T) + ((size_t) 512 * mi * 2); B.gs = alloc(B.gs_bytes / 4 + 1); }
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        printf("tp_deep: rank %d free %.0f MiB\n", rk, fr / 1048576.0);
    }
    xin_.resize(L); xmid_.resize(L);
    kept_.resize((size_t) L * R);
    gkept_.resize((size_t) L * R);
    host_.resize((size_t) T * E); host2_.resize((size_t) T * E);
    push_lora();
    zero_grad();
    printf("tp_deep: %zu modules, r %d, alpha %.1f, up to %d rows\n", mods_.size(), o_.r, o_.alpha, T);
}

void tp_deep::push_lora() {
    for (int rk = 0; rk < (int) rb_.size(); ++rk) {
        rank_state & S = M_.rk_[rk];
        CK(cudaSetDevice(S.dev));
        std::vector<float> h;
        for (mod & m : mods_) {
            const piece & p = m.p[rk];
            h.resize((size_t) o_.r * p.an);
            for (int i = 0; i < o_.r; ++i) {
                float * o = h.data() + (size_t) i * p.an;
                for (auto & v : p.ar) { const int64_t n = v.second - v.first; memcpy(o, m.A.data() + (size_t) i * m.n_in + v.first, (size_t) n * 4); o += n; }
            }
            h2d(S.s, p.A, h.data(), h.size() * 4);
            h.resize((size_t) p.bn * o_.r);
            float * o = h.data();
            for (auto & v : p.br) { const size_t n = (size_t) (v.second - v.first) * o_.r; memcpy(o, m.B.data() + (size_t) v.first * o_.r, n * 4); o += n; }
            h2d(S.s, p.B, h.data(), h.size() * 4);
        }
    }
}

void tp_deep::zero_grad() {
    for (int rk = 0; rk < (int) rb_.size(); ++rk) {
        rank_state & S = M_.rk_[rk];
        CK(cudaSetDevice(S.dev));
        for (mod & m : mods_) {
            const piece & p = m.p[rk];
            CK(cudaMemsetAsync(p.dA, 0, (size_t) o_.r * p.an * 4, S.s));
            CK(cudaMemsetAsync(p.dB, 0, (size_t) p.bn * o_.r * 4, S.s));
        }
        CK(cudaStreamSynchronize(S.s));
    }
}

void tp_deep::wc_reset() {
    for (rbuf & B : rb_) { B.wc_used = 0; B.wc_map.clear(); }
}

// the f32 rows of w on rank r, unpacked on first use in this block; nullptr: no room, the caller unpacks tiles as usual
const float * tp_deep::wc_get(int r, const dev_weight & w) {
    rbuf & B = rb_[r];
    for (auto & e : B.wc_map) if (e.first == w.pk.data) return e.second;
    const size_t n = (size_t) w.pk.n_in * w.pk.n_out;
    if ((B.wc_used + n) * 4 > wc_bytes_) return nullptr;
    rank_state & S = M_.rk_[r];
    float * d = B.wc + B.wc_used;
    const int I = (int) w.pk.n_in, O = (int) w.pk.n_out;
    for (int r0 = 0; r0 < O; r0 += RT_) {
        const int nr = std::min(RT_, O - r0);
        const int64_t m = (int64_t) nr * I;
        fast::packed_to_f16(w.pk, r0, nr, B.w16, S.s);
        widen_k<<<nb256(m), 256, 0, S.s>>>(B.w16, d + (size_t) r0 * I, m);
    }
    B.wc_used += n;
    B.wc_map.push_back({w.pk.data, d});
    return d;
}

void tp_deep::prod(int r, const dev_weight & w, const float * x, float * y, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) w.pk.n_in, O = (int) w.pk.n_out;
    if (fold_ && T >= 16 && I % 64 == 0 && O % 4 == 0) {
        fast::gemm_packed(w.pk, x, y, T, B.gs, B.gs_bytes, S.s, S.cb);
        return;
    }
    if (wc_on_) {
        if (const float * d = wc_get(r, w)) {
            for (int r0 = 0; r0 < O; r0 += RT_) {
                const int nr = std::min(RT_, O - r0);
                CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, I, &one, d + (size_t) r0 * I, I, x, I, &zero, y + r0, O));
            }
            return;
        }
    }
    for (int r0 = 0; r0 < O; r0 += RT_) {
        const int nr = std::min(RT_, O - r0);
        const int64_t n = (int64_t) nr * I;
        fast::packed_to_f16(w.pk, r0, nr, B.w16, S.s);
        widen_k<<<nb256(n), 256, 0, S.s>>>(B.w16, B.w32, n);
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, I, &one, B.w32, I, x, I, &zero, y + r0, O));
    }
}

void tp_deep::tprod(int r, const dev_weight & w, const float * yb, float * xb, int T, bool add) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const float one = 1.0f;
    float beta = add ? 1.0f : 0.0f;
    const int I = (int) w.pk.n_in, O = (int) w.pk.n_out;
    if (wc_on_) {
        if (const float * d = wc_get(r, w)) {
            for (int r0 = 0; r0 < O; r0 += RT_) {
                const int nr = std::min(RT_, O - r0);
                CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, nr, &one, d + (size_t) r0 * I, I, yb + r0, O, &beta, xb, I));
                beta = 1.0f;
            }
            return;
        }
    }
    for (int r0 = 0; r0 < O; r0 += RT_) {
        const int nr = std::min(RT_, O - r0);
        const int64_t n = (int64_t) nr * I;
        fast::packed_to_f16(w.pk, r0, nr, B.w16, S.s);
        widen_k<<<nb256(n), 256, 0, S.s>>>(B.w16, B.w32, n);
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, nr, &one, B.w32, I, yb + r0, O, &beta, xb, I));
        beta = 1.0f;
    }
}

void tp_deep::lin(int r, mod & m, const float * x, float * y, int T, bool tmp_only) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const piece & p = m.p[r];
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) p.an, O = (int) p.bn, rr = o_.r;
    if (!tmp_only) prod(r, wt(r, m.w), x, y, T);
    float * tmp = B.tmp[m.slot];
    CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, rr, T, I, &one, p.A, I, x, I, &zero, tmp, rr));
    if (!tmp_only) CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, rr, &s_, p.B, rr, tmp, rr, &one, y, O));
}

void tp_deep::lin_rev(int r, mod & m, const float * x, const float * yb, float * xb, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const piece & p = m.p[r];
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) p.an, O = (int) p.bn, rr = o_.r;
    const float * tmp = B.tmp[m.slot];
    tprod(r, wt(r, m.w), yb, xb, T, false);
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, rr, T, O, &one, p.B, rr, yb, O, &zero, B.rtmp, rr));
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, I, rr, T, &s_, x, I, B.rtmp, rr, &one, p.dA, I));
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, rr, O, T, &s_, tmp, rr, yb, O, &one, p.dB, rr));
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, rr, &s_, p.A, I, B.rtmp, rr, &one, xb, I));
}

void tp_deep::ffn_fwd(int r, int il, int T, bool rec) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    lin(r, *find(il, "gate"), B.cur, B.g, T);
    lin(r, *find(il, "up"), B.cur, B.u, T);
    const int64_t n = (int64_t) T * S.FFl;
    glu_k<<<nb256(n), 256, 0, S.s>>>(B.g, B.u, B.a, n);
    lin(r, *find(il, "down"), B.a, B.y, T, rec && skip_);
}

// B.xb -> partial cotangent of cur in B.y
void tp_deep::ffn_rev(int r, int il, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int64_t n = (int64_t) T * S.FFl, ne = (int64_t) T * M_.E_;
    lin_rev(r, *find(il, "down"), B.a, B.xb, B.ab, T);
    glu_rev_k<<<nb256(n), 256, 0, S.s>>>(B.ab, B.g, B.u, n);
    lin_rev(r, *find(il, "gate"), B.cur, B.g, B.tb, T);
    lin_rev(r, *find(il, "up"), B.cur, B.u, B.cb, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(B.tb, B.cb, B.y, ne);
}

void tp_deep::attn_fwd(int r, int il, int T, bool rec) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int H = S.Hl, HKV = S.HKVl, HD = M_.HD_, grp = H / HKV;
    const float scale = 1.0f / sqrtf((float) HD), one = 1.0f, zero = 0.0f;
    lin(r, *find(il, "q"), B.cur, B.qg, T);
    k::split_q_gate(B.qg, B.q0, B.gate, T, H, HD, S.s);
    M_.norm(B.q0, S.f[bnd(il, "attn_q_norm.weight")], B.qr, (int64_t) T * H, HD, S.s);
    lin(r, *find(il, "k"), B.cur, B.k0, T);
    M_.norm(B.k0, S.f[bnd(il, "attn_k_norm.weight")], B.kr, (int64_t) T * HKV, HD, S.s);
    lin(r, *find(il, "v"), B.cur, B.v, T);
    k::rope_neox(B.qr, B.pos, T, H, HD, M_.NROT_, M_.rope_base_, S.s);
    k::rope_neox(B.kr, B.pos, T, HKV, HD, M_.NROT_, M_.rope_base_, S.s);
    const int ldq = H * HD, ldk = HKV * HD;
    for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        float * P = B.P + (size_t) h * T * T;
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &scale, B.kr + hk * HD, ldk, B.qr + h * HD, ldq, &zero, P, T));
        softmax_k<<<T, 1, 0, S.s>>>(P, T);
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one, B.v + hk * HD, ldk, P, T, &zero, B.b + h * HD, ldq));
    }
    const int64_t n = (int64_t) T * H * HD;
    gate_k<<<nb256(n), 256, 0, S.s>>>(B.b, B.gate, B.bg, n);
    lin(r, *find(il, "o"), B.bg, B.y, T, rec && skip_);
}

// B.xb -> partial cotangent of cur in B.y
void tp_deep::attn_rev(int r, int il, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int H = S.Hl, HKV = S.HKVl, HD = M_.HD_, grp = H / HKV;
    const float scale = 1.0f / sqrtf((float) HD), one = 1.0f, zero = 0.0f;
    const int ldq = H * HD, ldk = HKV * HD;
    lin_rev(r, *find(il, "o"), B.bg, B.xb, B.bgb, T);
    const int64_t n = (int64_t) T * H * HD, nk = (int64_t) T * HKV * HD, ne = (int64_t) T * M_.E_;
    gate_rev_k<<<nb256(n), 256, 0, S.s>>>(B.bgb, B.b, B.gate, B.bb, B.qg, n);
    CK(cudaMemsetAsync(B.kb, 0, (size_t) nk * 4, S.s));
    CK(cudaMemsetAsync(B.vb, 0, (size_t) nk * 4, S.s));
    for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        const float * P = B.P + (size_t) h * T * T;
        const float * bh = B.bb + h * HD, * vh = B.v + hk * HD, * kh = B.kr + hk * HD, * qh = B.qr + h * HD;
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &one, bh, ldq, P, T, &one, B.vb + hk * HD, ldk));
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &one, vh, ldk, bh, ldq, &zero, B.cc, T));
        score_rev_k<<<T, 1, 0, S.s>>>(P, B.cc, T);
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &scale, kh, ldk, B.cc, T, &zero, B.qb + h * HD, ldq));
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &scale, qh, ldq, B.cc, T, &one, B.kb + hk * HD, ldk));
    }
    k::rope_neox(B.qb, B.neg, T, H, HD, M_.NROT_, M_.rope_base_, S.s);
    k::rope_neox(B.kb, B.neg, T, HKV, HD, M_.NROT_, M_.rope_base_, S.s);
    rms_rev_k<<<(unsigned) ((int64_t) T * H), 1, 0, S.s>>>(B.q0, S.f[bnd(il, "attn_q_norm.weight")], B.qb, B.bb, HD, M_.eps_);
    rms_rev_k<<<(unsigned) ((int64_t) T * HKV), 1, 0, S.s>>>(B.k0, S.f[bnd(il, "attn_k_norm.weight")], B.kb, B.kb2, HD, M_.eps_);
    merge_k<<<nb256(n), 256, 0, S.s>>>(B.bb, B.qg, B.qgb, n, HD);
    lin_rev(r, *find(il, "q"), B.cur, B.qgb, B.y, T);
    lin_rev(r, *find(il, "k"), B.cur, B.kb2, B.tb, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(B.y, B.tb, B.cb, ne);
    lin_rev(r, *find(il, "v"), B.cur, B.vb, B.tb, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(B.cb, B.tb, B.y, ne);
}

void tp_deep::gdn_prep(int r, int il, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int C = S.Cl, Hk = S.HKl, Hv = S.HVl, D = M_.DK_;
    const int64_t nh = (int64_t) T * Hv;
    if (o_.mixer) lin(r, *find(il, "qkv"), B.cur, B.y0, T);
    else prod(r, wt(r, bnd(il, "attn_qkv.weight")), B.cur, B.y0, T);
    conv_fwd_k<<<(C + 255) / 256, 256, 0, S.s>>>(B.y0, S.f[bnd(il, "ssm_conv1d.weight")], B.o, B.so, T, C);
    l2n_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.so, C, B.hqn, B.hq, Hk, D);
    l2n_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.so + Hk * D, C, B.hkn, B.hk, Hk, D);
    CB(cublasSetStream(S.cb, S.s));
    prod(r, wt(r, bnd(il, "ssm_beta.weight")), B.cur, B.ba, T);
    prod(r, wt(r, bnd(il, "ssm_alpha.weight")), B.cur, B.aa, T);
    if (o_.mixer) lin(r, *find(il, "z"), B.cur, B.zz, T);
    else prod(r, wt(r, bnd(il, "attn_gate.weight")), B.cur, B.zz, T);
    gates_k<<<nb256(nh), 256, 0, S.s>>>(B.aa, B.ba, S.f[bnd(il, "ssm_dt.bias")], S.f[bnd(il, "ssm_a")], B.e, B.beta, nh, Hv);
}

// the scan over all T tokens; ck: the state before each 64-token chunk in B.Sck
void tp_deep::gdn_fwd(int r, int il, int T, bool ck, bool rec, bool have) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int Hk = S.HKl, Hv = S.HVl, D = M_.DK_, C = S.Cl;
    const size_t St = (size_t) Hv * D * D;
    if (!have) {
        CK(cudaMemsetAsync(B.St, 0, St * 4, S.s));
        for (int t0 = 0; t0 < T; t0 += CHUNK) {
            if (ck) CK(cudaMemcpyAsync(B.Sck + (size_t) (t0 / CHUNK) * St, B.St, St * 4, cudaMemcpyDeviceToDevice, S.s));
            gdn_scan_k<<<Hv, D, 0, S.s>>>(B.hq, B.hk, B.hv, B.e, B.beta, B.St, B.gout, nullptr, t0, std::min(T, t0 + CHUNK), Hk, Hv, D);
        }
    }
    k::rmsnorm_gated(B.gout, S.f[bnd(il, "ssm_norm.weight")], B.zz, B.nn, (int64_t) T * Hv, D, M_.eps_, S.s);
    if (o_.mixer) lin(r, *find(il, "out"), B.nn, B.y, T, rec && skip_);
    else if (!(rec && skip_)) prod(r, wt(r, bnd(il, "ssm_out.weight")), B.nn, B.y, T);
    (void) C;
}

// B.xb -> partial cotangent of cur in B.y; gdn_prep + gdn_fwd(ck) have run
void tp_deep::gdn_rev(int r, int il, int T) {
    rank_state & S = M_.rk_[r];
    rbuf & B = rb_[r];
    const int Hk = S.HKl, Hv = S.HVl, D = M_.DK_, C = S.Cl;
    const size_t St = (size_t) Hv * D * D;
    const int64_t nh = (int64_t) T * Hv, ne = (int64_t) T * M_.E_;
    if (o_.mixer) lin_rev(r, *find(il, "out"), B.nn, B.xb, B.nb, T);
    else tprod(r, wt(r, bnd(il, "ssm_out.weight")), B.xb, B.nb, T, false);
    rms_gated_rev_k<<<(unsigned) nh, 1, 0, S.s>>>(B.gout, S.f[bnd(il, "ssm_norm.weight")], B.zz, B.nb, B.oub, B.zb, D, M_.eps_);
    CK(cudaMemsetAsync(B.Sb, 0, St * 4, S.s));
    for (int t0 = (T - 1) / CHUNK * CHUNK; t0 >= 0; t0 -= CHUNK) {
        const int t1 = std::min(T, t0 + CHUNK);
        const float * ck = B.Sck + (size_t) (t0 / CHUNK) * St;
        CK(cudaMemcpyAsync(B.St, ck, St * 4, cudaMemcpyDeviceToDevice, S.s));
        gdn_scan_k<<<Hv, D, 0, S.s>>>(B.hq, B.hk, B.hv, B.e, B.beta, B.St, B.ss, B.Sall, t0, t1, Hk, Hv, D);
        gdn_adj_k<<<Hv, D, 0, S.s>>>(B.hq, B.hk, B.hv, B.e, B.beta, ck, B.Sall, B.Sb, B.oub, B.qbh, B.kbh, B.vbh, B.bth, B.ebh, t0, t1, Hk, Hv, D);
    }
    gather_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.qbh, B.gq, Hk, Hv, D);
    gather_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.kbh, B.gk, Hk, Hv, D);
    l2n_rev_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.hqn, B.gq, B.qbn, D);
    l2n_rev_k<<<(unsigned) ((int64_t) T * Hk), 1, 0, S.s>>>(B.hkn, B.gk, B.kbn, D);
    so_merge_k<<<T, 1, 0, S.s>>>(B.qbn, B.kbn, B.vbh, B.ss, C, Hk * D);
    conv_rev_k<<<(C + 255) / 256, 256, 0, S.s>>>(B.ss, B.o, S.f[bnd(il, "ssm_conv1d.weight")], B.y0b, T, C);
    gates_rev_k<<<nb256(nh), 256, 0, S.s>>>(B.ebh, B.bth, B.e, B.beta, B.aa, S.f[bnd(il, "ssm_dt.bias")], S.f[bnd(il, "ssm_a")], B.ab2, B.bb2, nh, Hv);
    if (o_.mixer) {
        lin_rev(r, *find(il, "qkv"), B.cur, B.y0b, B.y, T);
        lin_rev(r, *find(il, "z"), B.cur, B.zb, B.tb, T);
        add_k<<<nb256(ne), 256, 0, S.s>>>(B.y, B.tb, B.cb, ne);
        CK(cudaMemcpyAsync(B.y, B.cb, (size_t) ne * 4, cudaMemcpyDeviceToDevice, S.s));
    } else {
        tprod(r, wt(r, bnd(il, "attn_qkv.weight")), B.y0b, B.y, T, false);
        tprod(r, wt(r, bnd(il, "attn_gate.weight")), B.zb, B.y, T, true);
    }
    tprod(r, wt(r, bnd(il, "ssm_beta.weight")), B.bb2, B.y, T, true);
    tprod(r, wt(r, bnd(il, "ssm_alpha.weight")), B.ab2, B.y, T, true);
}

// dst = sum over ranks of src (add_to_dst: dst += that), on every rank
void tp_deep::sum_ranks(float * rbuf::*src, float * rbuf::*dst, int64_t n, bool add_to_dst) {
    const int R = (int) rb_.size();
    for (int r = 0; r < R; ++r) { CK(cudaSetDevice(M_.rk_[r].dev)); CK(cudaStreamSynchronize(M_.rk_[r].s)); }
    const double t0 = now_s();       // (the wait for the GPUs above is compute, not the exchange)
    if (R == 2 && p2p_) {
        for (int r = 0; r < 2; ++r) {
            rbuf & P = rb_[1 - r];
            CK(cudaSetDevice(M_.rk_[r].dev));
            CK(cudaMemcpyPeerAsync(P.peer, M_.rk_[1 - r].dev, rb_[r].*src, M_.rk_[r].dev, (size_t) n * 4, M_.rk_[r].s));
        }
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(M_.rk_[r].dev)); CK(cudaStreamSynchronize(M_.rk_[r].s)); }
        for (int r = 0; r < 2; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            // the same two addends in the same order on both ranks, so the replicas stay bit-identical
            if (r == 0) add_k<<<nb256(n), 256, 0, S.s>>>(B.*src, B.peer, B.tb, n);
            else add_k<<<nb256(n), 256, 0, S.s>>>(B.peer, B.*src, B.tb, n);
            CK(cudaMemcpyAsync(B.*src, B.tb, (size_t) n * 4, cudaMemcpyDeviceToDevice, S.s));
            if (add_to_dst) {
                add_k<<<nb256(n), 256, 0, S.s>>>(B.*dst, B.*src, B.cb, n);
                CK(cudaMemcpyAsync(B.*dst, B.cb, (size_t) n * 4, cudaMemcpyDeviceToDevice, S.s));
            } else if (&(B.*dst) != &B.tb) {
                CK(cudaMemcpyAsync(B.*dst, B.*src, (size_t) n * 4, cudaMemcpyDeviceToDevice, S.s));
            }
        }
        tm.sum += now_s() - t0;
        return;
    }
    if (R > 1) {
        std::fill(host_.begin(), host_.begin() + n, 0.0f);
        for (int r = 0; r < R; ++r) {
            CK(cudaSetDevice(M_.rk_[r].dev));
            CK(cudaMemcpy(host2_.data(), rb_[r].*src, (size_t) n * 4, cudaMemcpyDeviceToHost));
            for (int64_t i = 0; i < n; ++i) host_[i] += host2_[i];
        }
    }
    for (int r = 0; r < R; ++r) {
        rank_state & S = M_.rk_[r];
        rbuf & B = rb_[r];
        CK(cudaSetDevice(S.dev));
        if (R > 1) {
            h2d(S.s, B.*src, host_.data(), (size_t) n * 4);
        }
        if (add_to_dst) {
            add_k<<<nb256(n), 256, 0, S.s>>>(B.*dst, B.*src, B.cb, n);
            CK(cudaMemcpyAsync(B.*dst, B.cb, (size_t) n * 4, cudaMemcpyDeviceToDevice, S.s));
        } else {
            CK(cudaMemcpyAsync(B.*dst, B.*src, (size_t) n * 4, cudaMemcpyDeviceToDevice, S.s));
        }
    }
    tm.sum += now_s() - t0;
}

void tp_deep::forward(const std::vector<int32_t> & tokens, const float * x0) {
    const double t0 = now_s();
    const int T = (int) tokens.size(), E = M_.E_, R = (int) rb_.size(), L = M_.L_;
    if (T > o_.max_t) throw std::runtime_error("tp_deep: sample longer than max_t");
    // embeddings in max_batch pieces through the engine's own path, into every rank's x
    std::vector<float> xh((size_t) T * E);
    rank_state & S0 = M_.rk_[0];
    if (first_ > 0 && !x0) throw std::runtime_error("tp_deep: first_layer needs the cached x0");
    if (x0) memcpy(xh.data(), x0, xh.size() * 4);
    else for (int i = 0; i < T; i += M_.max_batch_) {
        const int n = std::min(M_.max_batch_, T - i);
        M_.embed(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + n));
        for (auto & S : M_.rk_) { CK(cudaSetDevice(S.dev)); CK(cudaStreamSynchronize(S.s)); }
        CK(cudaSetDevice(S0.dev));
        CK(cudaMemcpy(xh.data() + (size_t) i * E, S0.x, (size_t) n * E * 4, cudaMemcpyDeviceToHost));
    }
    const int64_t ne = (int64_t) T * E;
    for (int r = 0; r < R; ++r) {
        CK(cudaSetDevice(M_.rk_[r].dev));
        CB(cublasSetStream(M_.rk_[r].cb, M_.rk_[r].s));
        h2d(M_.rk_[r].s, rb_[r].x, xh.data(), (size_t) ne * 4);
    }
    for (int il = first_; il < L; ++il) {
        const bool attn = (il + 1) % M_.full_attn_interval_ == 0;
        xin_[il].resize((size_t) ne);
        CK(cudaSetDevice(M_.rk_[0].dev));
        CK(cudaStreamSynchronize(M_.rk_[0].s));
        CK(cudaMemcpy(xin_[il].data(), rb_[0].x, (size_t) ne * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            M_.norm(B.x, S.f[bnd(il, "attn_norm.weight")], B.cur, T, E, S.s);
            if (attn) attn_fwd(r, il, T);
            else {
                gdn_prep(r, il, T);
                const int C = S.Cl, nq = 2 * S.HKl * M_.DK_, nv = S.HVl * M_.DK_;
                CK(cudaMemcpy2DAsync(B.hv, nv * 4, B.so + nq, C * 4, nv * 4, T, cudaMemcpyDeviceToDevice, S.s));
                gdn_fwd(r, il, T, gck_);
                if (gck_) {
                    CK(cudaStreamSynchronize(S.s));
                    const size_t no = (size_t) T * S.HVl * M_.DK_, St = (size_t) S.HVl * M_.DK_ * M_.DK_ * ((T + CHUNK - 1) / CHUNK);
                    std::vector<float> & k = gkept_[(size_t) il * R + r];
                    k.resize(no + St);
                    const double t1 = now_s();
                    CK(cudaMemcpy(k.data(), B.gout, no * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(k.data() + no, B.Sck, St * 4, cudaMemcpyDeviceToHost));
                    tm.keep += now_s() - t1;
                }
            }
        }
        sum_ranks(&rbuf::y, &rbuf::x, ne, true);
        xmid_[il].resize((size_t) ne);
        CK(cudaSetDevice(M_.rk_[0].dev));
        CK(cudaStreamSynchronize(M_.rk_[0].s));
        CK(cudaMemcpy(xmid_[il].data(), rb_[0].x, (size_t) ne * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            M_.norm(B.x, S.f[bnd(il, "post_attention_norm.weight")], B.cur, T, E, S.s);
            ffn_fwd(r, il, T);
            if (keep_) {
                CK(cudaStreamSynchronize(S.s));
                const size_t nf = (size_t) T * S.FFl, nt = (size_t) T * o_.r;
                std::vector<float> & k = kept_[(size_t) il * R + r];
                k.resize(nf * 3 + nt * 3);
                const double t1 = now_s();
                CK(cudaMemcpy(k.data(), B.g, nf * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k.data() + nf, B.u, nf * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k.data() + 2 * nf, B.a, nf * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k.data() + 3 * nf, B.tmp[find(il, "gate")->slot], nt * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k.data() + 3 * nf + nt, B.tmp[find(il, "up")->slot], nt * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(k.data() + 3 * nf + 2 * nt, B.tmp[find(il, "down")->slot], nt * 4, cudaMemcpyDeviceToHost));
                tm.keep += now_s() - t1;
            }
        }
        sum_ranks(&rbuf::y, &rbuf::x, ne, true);
    }
    for (int r = 0; r < R; ++r) { CK(cudaSetDevice(M_.rk_[r].dev)); CK(cudaStreamSynchronize(M_.rk_[r].s)); }
    tm.fwd += now_s() - t0;
}

// ref_tail.loss_fwd + the head part of backward (tp_train::head_step on the whole x); B.xb = cotangent of x on every rank
double tp_deep::head_step(const std::vector<int32_t> & labels, int T, bool grad) {
    const double t00 = now_s();
    const int E = M_.E_, R = (int) rb_.size();
    rank_state & S0 = M_.rk_[0];
    rbuf & B0 = rb_[0];
    std::vector<int> rows;
    for (int t = 0; t < T; ++t) if (labels[t] != -100) rows.push_back(t);
    const int N = (int) rows.size();
    if (!N) throw std::runtime_error("tp_deep: no labelled rows");
    CK(cudaSetDevice(S0.dev));
    M_.norm(B0.x, S0.f["output_norm.weight"], B0.y, T, E, S0.s);
    CK(cudaStreamSynchronize(S0.s));
    std::vector<float> hh((size_t) T * E), hbh((size_t) T * E, 0.0f), m2(HEAD_ROWS * 2), mx(HEAD_ROWS), v(HEAD_ROWS), cy(HEAD_ROWS), ch((size_t) HEAD_ROWS * E);
    std::vector<double> z(HEAD_ROWS), dv(HEAD_ROWS), ly(HEAD_ROWS);
    std::vector<int> li(HEAD_ROWS);
    CK(cudaMemcpy(hh.data(), B0.y, hh.size() * 4, cudaMemcpyDeviceToHost));
    double loss = 0.0;
    const float one = 1.0f, zero = 0.0f;
    for (int i0 = 0; i0 < N; i0 += HEAD_ROWS) {
        const int M = std::min(HEAD_ROWS, N - i0);
        for (int i = 0; i < M; ++i) memcpy(ch.data() + (size_t) i * E, hh.data() + (size_t) rows[i0 + i] * E, (size_t) E * 4);
        std::fill(mx.begin(), mx.end(), -INFINITY);
        std::fill(z.begin(), z.end(), 0.0);
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & H = rb_[r];
            const fast::packed_weight & pk = S.w["output.weight"].pk;
            CK(cudaSetDevice(S.dev));
            CB(cublasSetStream(S.cb, S.s));
            CK(cudaMemcpyAsync(H.hh, ch.data(), (size_t) M * E * 4, cudaMemcpyHostToDevice, S.s));
            for (int64_t r0 = 0; r0 < pk.n_out; r0 += RT_) {
                const int64_t nr = std::min((int64_t) RT_, pk.n_out - r0), n = nr * E;
                fast::packed_to_f16(pk, r0, nr, H.w16, S.s);
                widen_k<<<nb256(n), 256, 0, S.s>>>(H.w16, H.w32, n);
                CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) nr, M, E, &one, H.w32, E, H.hh, E, &zero, H.hl + r0, S.VL));
            }
            row_max_k<<<M, 1, 0, S.s>>>(H.hl, H.rv, S.VL);
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(v.data(), rb_[r].rv, (size_t) M * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) mx[i] = std::max(mx[i], v[i]);
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & H = rb_[r];
            CK(cudaSetDevice(S.dev));
            h2d(S.s, H.rv, mx.data(), (size_t) M * 4);
            for (int i = 0; i < M; ++i) {
                const int64_t lb = labels[rows[i0 + i]] - S.v0;
                li[i] = lb >= 0 && lb < S.VL ? (int) lb : -1;
                if (li[i] >= 0) {
                    float lv;
                    CK(cudaMemcpy(&lv, H.hl + (size_t) i * S.VL + lb, 4, cudaMemcpyDeviceToHost));
                    ly[i] = lv;
                }
            }
            h2d(S.s, H.li, li.data(), (size_t) M * 4);
            row_sum_k<<<M, 1, 0, S.s>>>(H.hl, H.rv, H.li, H.rd, S.VL);
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(dv.data(), H.rd, (size_t) M * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) z[i] += dv[i];
        }
        for (int i = 0; i < M; ++i) {
            const double e = std::exp(ly[i] - (double) mx[i]), zt = z[i] + e;
            loss -= ly[i] - (double) mx[i] - std::log(zt);
            cy[i] = (float) (-z[i] / zt / N);
            m2[2 * i] = mx[i];
            m2[2 * i + 1] = (float) zt;
        }
        if (!grad) continue;
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & H = rb_[r];
            const fast::packed_weight & pk = S.w["output.weight"].pk;
            CK(cudaSetDevice(S.dev));
            h2d(S.s, H.rv, m2.data(), (size_t) M * 8);
            row_cot_k<<<M, 1, 0, S.s>>>(H.hl, H.rv, S.VL, 1.0f / N);
            CK(cudaStreamSynchronize(S.s));
            for (int i = 0; i < M; ++i) {
                const int64_t lb = labels[rows[i0 + i]] - S.v0;
                if (lb < 0 || lb >= S.VL) continue;
                h2d(S.s, H.hl + (size_t) i * S.VL + lb, &cy[i], 4);
            }
            float beta = 0.0f;
            for (int64_t r0 = 0; r0 < pk.n_out; r0 += RT_) {
                const int64_t nr = std::min((int64_t) RT_, pk.n_out - r0), n = nr * E;
                fast::packed_to_f16(pk, r0, nr, H.w16, S.s);
                widen_k<<<nb256(n), 256, 0, S.s>>>(H.w16, H.w32, n);
                CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, E, M, (int) nr, &one, H.w32, E, H.hl + r0, S.VL, &beta, H.hg, E));
                beta = 1.0f;
            }
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(ch.data(), rb_[r].hg, (size_t) M * E * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) {
                float * o = hbh.data() + (size_t) rows[i0 + i] * E;
                for (int e = 0; e < E; ++e) o[e] += ch[(size_t) i * E + e];
            }
        }
    }
    if (grad) {
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & H = rb_[r];
            CK(cudaSetDevice(S.dev));
            CB(cublasSetStream(S.cb, S.s));
            h2d(S.s, H.tb, hbh.data(), hbh.size() * 4);
            rms_rev_k<<<T, 1, 0, S.s>>>(H.x, S.f["output_norm.weight"], H.tb, H.xb, E, M_.eps_);
        }
    }
    tm.head += now_s() - t00;
    return loss / N;
}

void tp_deep::backward(int T) {
    const double t0 = now_s();
    const int E = M_.E_, R = (int) rb_.size(), L = M_.L_;
    const int64_t ne = (int64_t) T * E;
    wc_on_ = once_;
    for (int il = L - 1; il >= first_; --il) {
        const bool attn = (il + 1) % M_.full_attn_interval_ == 0;
        wc_reset();
        // FFN: recompute from x_mid, reverse
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            h2d(S.s, B.x, xmid_[il].data(), (size_t) ne * 4);
            M_.norm(B.x, S.f[bnd(il, "post_attention_norm.weight")], B.cur, T, E, S.s);
            if (keep_) {
                const size_t nf = (size_t) T * S.FFl, nt = (size_t) T * o_.r;
                const std::vector<float> & k = kept_[(size_t) il * R + r];
                const double t1 = now_s();
                CK(cudaMemcpyAsync(B.g, k.data(), nf * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(B.u, k.data() + nf, nf * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(B.a, k.data() + 2 * nf, nf * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(B.tmp[find(il, "gate")->slot], k.data() + 3 * nf, nt * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(B.tmp[find(il, "up")->slot], k.data() + 3 * nf + nt, nt * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaMemcpyAsync(B.tmp[find(il, "down")->slot], k.data() + 3 * nf + 2 * nt, nt * 4, cudaMemcpyHostToDevice, S.s));
                CK(cudaStreamSynchronize(S.s));
                tm.keep += now_s() - t1;
            } else ffn_fwd(r, il, T, true);
            ffn_rev(r, il, T);
        }
        sum_ranks(&rbuf::y, &rbuf::tb, ne, false);
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            rms_rev_k<<<T, 1, 0, S.s>>>(B.x, S.f[bnd(il, "post_attention_norm.weight")], B.tb, B.cb, E, M_.eps_);
            add_k<<<nb256(ne), 256, 0, S.s>>>(B.xb, B.cb, B.tb, ne);
            CK(cudaMemcpyAsync(B.xb, B.tb, (size_t) ne * 4, cudaMemcpyDeviceToDevice, S.s));
        }
        // mixer: recompute from x_in, reverse
        wc_reset();
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            h2d(S.s, B.x, xin_[il].data(), (size_t) ne * 4);
            M_.norm(B.x, S.f[bnd(il, "attn_norm.weight")], B.cur, T, E, S.s);
            if (attn) { attn_fwd(r, il, T, true); attn_rev(r, il, T); }
            else {
                gdn_prep(r, il, T);
                const int C = S.Cl, nq = 2 * S.HKl * M_.DK_, nv = S.HVl * M_.DK_;
                CK(cudaMemcpy2DAsync(B.hv, nv * 4, B.so + nq, C * 4, nv * 4, T, cudaMemcpyDeviceToDevice, S.s));
                if (gck_) {
                    const size_t no = (size_t) T * S.HVl * M_.DK_, St = (size_t) S.HVl * M_.DK_ * M_.DK_ * ((T + CHUNK - 1) / CHUNK);
                    const std::vector<float> & k = gkept_[(size_t) il * R + r];
                    const double t1 = now_s();
                    CK(cudaMemcpyAsync(B.gout, k.data(), no * 4, cudaMemcpyHostToDevice, S.s));
                    CK(cudaMemcpyAsync(B.Sck, k.data() + no, St * 4, cudaMemcpyHostToDevice, S.s));
                    CK(cudaStreamSynchronize(S.s));
                    tm.keep += now_s() - t1;
                }
                const double t2 = now_s();
                gdn_fwd(r, il, T, true, true, gck_);
                gdn_rev(r, il, T);
                if (prof_) { CK(cudaStreamSynchronize(S.s)); tm.gdn += now_s() - t2; }
            }
        }
        sum_ranks(&rbuf::y, &rbuf::tb, ne, false);
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            rbuf & B = rb_[r];
            CK(cudaSetDevice(S.dev));
            rms_rev_k<<<T, 1, 0, S.s>>>(B.x, S.f[bnd(il, "attn_norm.weight")], B.tb, B.cb, E, M_.eps_);
            add_k<<<nb256(ne), 256, 0, S.s>>>(B.xb, B.cb, B.tb, ne);
            CK(cudaMemcpyAsync(B.xb, B.tb, (size_t) ne * 4, cudaMemcpyDeviceToDevice, S.s));
        }
    }
    wc_on_ = false;
    for (int r = 0; r < R; ++r) { CK(cudaSetDevice(M_.rk_[r].dev)); CK(cudaStreamSynchronize(M_.rk_[r].s)); }
    // the pieces -> host accumulators
    std::vector<float> h;
    for (mod & m : mods_) {
        for (int r = 0; r < R; ++r) {
            const piece & p = m.p[r];
            CK(cudaSetDevice(M_.rk_[r].dev));
            h.resize((size_t) o_.r * p.an);
            CK(cudaMemcpy(h.data(), p.dA, h.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < o_.r; ++i) {
                const float * q = h.data() + (size_t) i * p.an;
                for (auto & v : p.ar) {
                    float * o = m.dA.data() + (size_t) i * m.n_in + v.first;
                    for (int64_t j = 0; j < v.second - v.first; ++j) o[j] += q[j];
                    q += v.second - v.first;
                }
            }
            h.resize((size_t) p.bn * o_.r);
            CK(cudaMemcpy(h.data(), p.dB, h.size() * 4, cudaMemcpyDeviceToHost));
            const float * q = h.data();
            for (auto & v : p.br) {
                const size_t n = (size_t) (v.second - v.first) * o_.r;
                float * o = m.dB.data() + (size_t) v.first * o_.r;
                for (size_t j = 0; j < n; ++j) o[j] += q[j];
                q += n;
            }
        }
    }
    zero_grad();
    tm.bwd += now_s() - t0;
}

std::vector<float> tp_deep::trunk_x(const std::vector<int32_t> & tokens) {
    const int T = (int) tokens.size(), E = M_.E_;
    if (first_ < 1) throw std::runtime_error("tp_deep::trunk_x needs first_layer > 0");
    M_.reset();
    std::vector<float> x((size_t) T * E);
    const int L = M_.L_;
    M_.le_ = first_;
    M_.train_cut_ = true;
    try {
        int i = 0;
        for (int c : M_.ubatch_chunks(T, 1)) {
            M_.forward_n(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + c), 1, false);
            rank_state & S = M_.rk_[0];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(x.data() + (size_t) i * E, S.x, (size_t) c * E * 4, cudaMemcpyDeviceToHost));
            i += c;
        }
    } catch (...) { M_.le_ = L; M_.train_cut_ = false; throw; }
    M_.le_ = L;
    M_.train_cut_ = false;
    return x;
}

double tp_deep::step(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const float * x0) {
    forward(tokens, x0);
    const double l = head_step(labels, (int) tokens.size(), true);
    backward((int) tokens.size());
    return l;
}

double tp_deep::eval(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const float * x0) {
    forward(tokens, x0);
    return head_step(labels, (int) tokens.size(), false);
}

double tp_deep::fd_check(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const std::vector<int> & layers, double h, const float * x0) {
    for (mod & m : mods_) { std::fill(m.dA.begin(), m.dA.end(), 0.0f); std::fill(m.dB.begin(), m.dB.end(), 0.0f); }
    const double l0 = step(tokens, labels, x0);
    printf("loss %.8f\n", l0);
    double worst = 0.0;
    std::normal_distribution<float> nd;
    for (int il : layers) {
        if (il < first_) continue;
        const bool gdn_l = (il + 1) % M_.full_attn_interval_ != 0 && o_.mixer;
        for (const char * nm : {"down", "gate", "qkv", "z", "out"}) {
            if (!gdn_l && nm[0] != 'd' && nm[1] != 'a') continue;
            mod & m = *find(il, nm);
            // half along the gradient so the change stands above rounding, half random so a wrong sign or scale cannot hide
            double gn = 0.0;
            for (float v : m.dB) gn += (double) v * v;
            gn = sqrt(gn);
            std::vector<float> d(m.B.size());
            double rn = 0.0;
            for (float & v : d) { v = nd(rng_); rn += (double) v * v; }
            rn = sqrt(rn);
            double pred = 0.0;
            for (size_t i = 0; i < d.size(); ++i) { d[i] = (float) (0.7 * m.dB[i] / gn + 0.7 * d[i] / rn); pred += (double) d[i] * m.dB[i]; }
            const std::vector<float> keep = m.B;
            for (size_t i = 0; i < d.size(); ++i) m.B[i] = keep[i] + (float) h * d[i];
            push_lora();
            const double lp = eval(tokens, labels, x0);
            for (size_t i = 0; i < d.size(); ++i) m.B[i] = keep[i] - (float) h * d[i];
            push_lora();
            const double lm = eval(tokens, labels, x0);
            m.B = keep;
            const double fd = (lp - lm) / (2 * h), e = fabs(fd - pred) / std::max(fabs(pred), 1e-12);
            printf("layer %2d %-4s |g| %.4e  predicted %.6e  measured %.6e  rel err %.3e\n", il, nm, gn, pred, fd, e);
            worst = std::max(worst, e);
        }
    }
    push_lora();
    return worst;
}

void tp_deep::opt_step(float lr, float scale) {
    const double t0 = now_s();
    ++adam_t_;
    const float b1p = 1.0f - powf(0.9f, (float) adam_t_), b2p = 1.0f - powf(0.999f, (float) adam_t_);
    auto upd = [&](std::vector<float> & p, std::vector<float> & g, std::vector<float> & m, std::vector<float> & v) {
        for (size_t i = 0; i < p.size(); ++i) {
            const float d = g[i] * scale;
            m[i] = 0.9f * m[i] + 0.1f * d;
            v[i] = 0.999f * v[i] + 0.001f * d * d;
            p[i] = p[i] * (1.0f - lr * o_.weight_decay) - lr * (m[i] / b1p) / (sqrtf(v[i] / b2p) + 1e-8f);
            g[i] = 0.0f;
        }
    };
    for (mod & m : mods_) { upd(m.A, m.dA, m.mA, m.vA); upd(m.B, m.dB, m.mB, m.vB); }
    push_lora();
    tm.opt += now_s() - t0;
}

void tp_deep::save_adapter(const std::string & dir) const {
    std::filesystem::create_directories(dir);
    std::string j = "{\"__metadata__\":{\"format\":\"pt\"}";
    size_t off = 0;
    std::vector<std::pair<const float *, size_t>> parts;
    auto put = [&](const std::string & key, const float * d, int64_t a, int64_t b) {
        const size_t n = (size_t) a * b * 4;
        j += ",\"" + key + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(a) + "," + std::to_string(b) + "],\"data_offsets\":[" +
             std::to_string(off) + "," + std::to_string(off + n) + "]}";
        off += n;
        parts.push_back({d, n});
    };
    for (const mod & m : mods_) {
        put("base_model.model." + m.hf + ".lora_A.weight", m.A.data(), o_.r, m.n_in);
        put("base_model.model." + m.hf + ".lora_B.weight", m.B.data(), m.n_out, o_.r);
    }
    j += "}";
    while (j.size() % 8) j += ' ';
    std::ofstream f(dir + "/adapter_model.safetensors", std::ios::binary);
    const uint64_t hl = j.size();
    f.write((const char *) &hl, 8);
    f.write(j.data(), (std::streamsize) j.size());
    for (auto & p : parts) f.write((const char *) p.first, (std::streamsize) p.second);
    if (!f) throw std::runtime_error("save_adapter: write failed");
    std::ofstream c(dir + "/adapter_config.json");
    c << "{\n  \"peft_type\": \"LORA\",\n  \"r\": " << o_.r << ",\n  \"lora_alpha\": " << o_.alpha
      << ",\n  \"use_rslora\": false,\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"inference_mode\": true,\n"
         "  \"init_lora_weights\": true,\n  \"target_modules\": [\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"]\n}\n";
}

void tp_deep::dump(const std::string & dir, const std::vector<int32_t> & labels, double loss) {
    if (rb_.size() != 1) throw std::runtime_error("tp_deep::dump: one rank only");
    std::filesystem::create_directories(dir);
    rank_state & S = M_.rk_[0];
    rbuf & B = rb_[0];
    CK(cudaSetDevice(S.dev));
    const int L = M_.L_;
    auto wr = [&](const std::string & n, const void * d, size_t bytes) { write_file(dir + "/" + n + ".f32", d, bytes); };
    auto dev = [&](const std::string & n, const float * d, size_t floats) {
        std::vector<float> h(floats);
        CK(cudaMemcpy(h.data(), d, floats * 4, cudaMemcpyDeviceToHost));
        wr(n, h.data(), floats * 4);
    };
    auto weight = [&](const std::string & name, const std::string & file) {   // the f16-rounded rows the products use
        const dev_weight & w = wt(0, name);
        const int I = (int) w.pk.n_in, O = (int) w.pk.n_out;
        std::vector<float> h((size_t) I * O);
        for (int r0 = 0; r0 < O; r0 += RT_) {
            const int nr = std::min(RT_, O - r0);
            const int64_t n = (int64_t) nr * I;
            fast::packed_to_f16(w.pk, r0, nr, B.w16, S.s);
            widen_k<<<nb256(n), 256, 0, S.s>>>(B.w16, B.w32, n);
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(h.data() + (size_t) r0 * I, B.w32, (size_t) n * 4, cudaMemcpyDeviceToHost));
        }
        wr(file, h.data(), h.size() * 4);
    };
    std::ofstream j(dir + "/meta.json");
    j << "{\"E\":" << M_.E_ << ",\"FF\":" << M_.FF_ << ",\"H\":" << M_.H_ << ",\"HKV\":" << M_.HKV_ << ",\"HD\":" << M_.HD_ << ",\"NROT\":" << M_.NROT_
      << ",\"VOCAB\":" << M_.VOCAB_ << ",\"rope_base\":" << M_.rope_base_ << ",\"eps\":" << M_.eps_ << ",\"r\":" << o_.r << ",\"alpha\":" << o_.alpha
      << ",\"T\":" << labels.size() << ",\"loss\":" << loss << ",\"L\":" << L << ",\"HK\":" << M_.HK_ << ",\"HV\":" << M_.HV_ << ",\"D\":" << M_.DK_
      << ",\"K\":" << M_.CONV_K_ << ",\"attn_every\":" << M_.full_attn_interval_ << "}\n";
    for (const mod & m : mods_) {
        weight(m.w, m.name + ".W");
        wr(m.name + ".A", m.A.data(), m.A.size() * 4);
        wr(m.name + ".B", m.B.data(), m.B.size() * 4);
        wr(m.name + ".dA", m.dA.data(), m.dA.size() * 4);
        wr(m.name + ".dB", m.dB.data(), m.dB.size() * 4);
    }
    const int C = S.Cl, D = M_.DK_;
    for (int il = 0; il < L; ++il) {
        const std::string p = "l" + std::to_string(il) + ".";
        dev(p + "attn_norm", S.f[bnd(il, "attn_norm.weight")], M_.E_);
        dev(p + "post", S.f[bnd(il, "post_attention_norm.weight")], M_.E_);
        if ((il + 1) % M_.full_attn_interval_ == 0) {
            dev(p + "qn", S.f[bnd(il, "attn_q_norm.weight")], M_.HD_);
            dev(p + "kn", S.f[bnd(il, "attn_k_norm.weight")], M_.HD_);
        } else {
            weight(bnd(il, "attn_qkv.weight"), p + "qkv");
            weight(bnd(il, "attn_gate.weight"), p + "z");
            weight(bnd(il, "ssm_beta.weight"), p + "b");
            weight(bnd(il, "ssm_alpha.weight"), p + "a");
            weight(bnd(il, "ssm_out.weight"), p + "out");
            dev(p + "conv", S.f[bnd(il, "ssm_conv1d.weight")], (size_t) C * 4);
            dev(p + "dt", S.f[bnd(il, "ssm_dt.bias")], S.HVl);
            dev(p + "ssm_a", S.f[bnd(il, "ssm_a")], S.HVl);
            dev(p + "gnorm", S.f[bnd(il, "ssm_norm.weight")], D);
        }
    }
    dev("n.out", S.f["output_norm.weight"], M_.E_);
    weight("output.weight", "head");
    wr("x0", xin_[0].data(), xin_[0].size() * 4);
    write_file(dir + "/labels.i32", labels.data(), labels.size() * 4);
}

} // namespace p100e
