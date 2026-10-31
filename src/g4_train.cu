// Gemma 4 E4B LoRA training, see g4_train.h. (section 8:
// the backward); the product / LoRA / head patterns are tp_deep's, on resident fp16 weights instead of packed Q6.
#include "g4_train.h"
#include "g4_attn.cuh"
#include "kernels.cuh"
#include "g4_gemm.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace p100e {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS error ") + std::to_string((int) e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

#include "tp_train_k.cuh"

namespace {

// h0[t] = E[ids[t]] * scale, one block per token
__global__ void embed_k(const half * __restrict__ tab, const int * __restrict__ ids, float * __restrict__ y, int E, float scale) {
    const half * r = tab + (int64_t) ids[blockIdx.x] * E;
    float * o = y + (int64_t) blockIdx.x * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) o[i] = __half2float(r[i]) * scale;
}
// the gathered per-layer embedding rows (bf16) * sqrt(P)
__global__ void ple_tok_k(const uint16_t * __restrict__ a, float * __restrict__ y, float scale, int64_t n) {
    FOR_N(n);
    y[i] = __uint_as_float((uint32_t) a[i] << 16) * scale;
}
// ple = (normed projection + token part) * 2^-0.5, into t
__global__ void ple_mix_k(const float * __restrict__ c, float * t, int64_t n) { FOR_N(n); t[i] = (c[i] + t[i]) * 0.70710678f; }
// hh[i] = x[rows[i]]
__global__ void gather_rows_k(const float * __restrict__ x, const int * __restrict__ rows, float * __restrict__ hh, int E) {
    const float * r = x + (int64_t) rows[blockIdx.x] * E;
    float * o = hh + (int64_t) blockIdx.x * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x) o[i] = r[i];
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const char * SLOT_NAME[7] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

} // namespace

float * g4_train::alloc(size_t floats) {
    void * p = nullptr;
    CK(cudaMalloc(&p, floats * 4));
    allocs_.push_back(p);
    return (float *) p;
}

g4_train::mod * g4_train::find(int il, int slot) {
    const int i = lmod_[il][slot];
    return i < 0 ? nullptr : &mods_[i];
}

g4_train::g4_train(g4_model & m, const opts & o) : M_(m), o_(o), rng_(o.seed) {
    const g4_cfg & c = M_.c;
    const int T = o_.max_t, E = c.E, L = c.L, H = c.H, HKV = c.HKV, FF = c.FF, P_ = c.P, rr = o_.r;
    s_ = o_.alpha / o_.r;
    CK(cudaSetDevice(M_.dev));
    // LoRA modules
    std::vector<bool> on(L, o_.lora_layers.empty());
    for (int il : o_.lora_layers) if (il >= 0 && il < L) on[il] = true;
    lmod_.assign(L, std::vector<int>(7, -1));
    for (int il = 0; il < L; ++il) {
        if (!on[il]) continue;
        const g4_layer_w & w = M_.ly[il];
        const g4_mat * ws[7] = {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down};
        for (int sl = 0; sl < 7; ++sl) {
            if (!ws[sl]->d) continue;      // k / v of a KV-shared layer
            mod x;
            x.name = SLOT_NAME[sl]; x.il = il; x.slot = sl; x.w = ws[sl];
            x.hf = "model.language_model.layers." + std::to_string(il) + (sl < 4 ? ".self_attn." : ".mlp.") + x.name;
            x.n_in = ws[sl]->n_in; x.n_out = ws[sl]->n_out;
            x.hA.resize((size_t) rr * x.n_in); x.hB.assign((size_t) x.n_out * rr, 0.0f);
            // PEFT's default: A kaiming-uniform(a = sqrt 5) = U(-1/sqrt(in), 1/sqrt(in)), B zero
            std::uniform_real_distribution<float> ud(-1.0f / sqrtf((float) x.n_in), 1.0f / sqrtf((float) x.n_in));
            for (float & v : x.hA) v = ud(rng_);
            if (o_.b_std > 0.0f) { std::normal_distribution<float> nd(0.0f, o_.b_std); for (float & v : x.hB) v = nd(rng_); }
            x.A = alloc(x.hA.size()); x.B = alloc(x.hB.size()); x.dA = alloc(x.hA.size()); x.dB = alloc(x.hB.size());
            CK(cudaMemcpy(x.A, x.hA.data(), x.hA.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x.B, x.hB.data(), x.hB.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(x.dA, 0, x.hA.size() * 4));
            CK(cudaMemset(x.dB, 0, x.hB.size() * 4));
            lmod_[il][sl] = (int) mods_.size();
            mods_.push_back(std::move(x));
        }
    }
    low_ = L;
    for (const mod & mm : mods_) low_ = std::min(low_, mm.il);
    // the row cut starts at the lowest layer followed only by KV-shared layers (23 on E4B)
    cut_from_ = L - 1;
    while (cut_from_ > 0 && c.ly[cut_from_].kv_src >= 0) --cut_from_;
    int hdmax = 0, maxin = E;
    for (const g4_layer_cfg & l : c.ly) hdmax = std::max(hdmax, l.hd);
    for (const g4_layer_w & w : M_.ly) for (const g4_mat * q : {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down, &w.pl_gate, &w.pl_proj}) maxin = std::max<int>(maxin, (int) q->n_in);
    const size_t TE = (size_t) T * E, TQ = (size_t) T * H * hdmax, TK = (size_t) T * HKV * hdmax, TF = (size_t) T * FF, TLP = (size_t) T * L * P_;
    for (float ** p : {&x, &cur, &y, &h0, &yo, &x1, &cur2, &yd, &x2, &yp, &xb, &yb, &dc}) *p = alloc(TE);
    for (float ** p : {&q, &qn, &ob, &dob, &qb, &qb2}) *p = alloc(TQ);
    for (float ** p : {&kv0, &v0, &kn, &vn, &kb, &vb, &kb2}) *p = alloc(TK);
    // the per-head score blocks: [H][T][T] for the full path, else only the short query blocks of the cut ([H][QMAX][T])
    const int pq = o_.fast_attn ? std::min(T, (int) QMAX) : T;
    P = alloc((size_t) H * pq * T);
    cc = alloc((size_t) pq * T);
    if (o_.fast_attn) {
        lse_ = alloc((size_t) T * H);
        for (const g4_layer_cfg & l : c.ly) {
            g4_attn_shape sh;
            sh.T = T; sh.H = H; sh.HKV = HKV; sh.hd = l.hd; sh.win = l.sliding ? c.window : 0;
            aws_n_ = std::max(aws_n_, g4_attn_ws_floats(sh));
        }
        aws_ = alloc(aws_n_);
    }
    for (float ** p : {&g, &u, &a, &ab}) *p = alloc(TF);
    for (float ** p : {&pg, &pa, &dpa}) *p = alloc((size_t) T * P_);
    rtmp = alloc((size_t) T * rr);
    ple_ = alloc(TLP); plc = alloc(TLP);
    ple16 = (uint16_t *) alloc(TLP / 2 + 1);
    // the f32 products widen a whole weight at once when it fits (one SGEMM; the head keeps its RT-row tiles)
    w32n_ = (size_t) RT * maxin;
    for (const g4_layer_w & w : M_.ly) for (const g4_mat * q : {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down, &w.pl_gate, &w.pl_proj}) w32n_ = std::max<size_t>(w32n_, (size_t) q->n_out * q->n_in);
    w32n_ = std::max<size_t>(w32n_, (size_t) M_.plp.n_out * M_.plp.n_in);
    w32 = alloc(w32n_);
    for (float *& p : tmp) p = alloc((size_t) T * rr);
    hh = alloc((size_t) HEAD_ROWS * E); hg = alloc((size_t) HEAD_ROWS * E); hl = alloc((size_t) HEAD_ROWS * c.V); rv = alloc(HEAD_ROWS * 6);
    rd = (double *) alloc(HEAD_ROWS * 2);
    li = (int *) alloc(HEAD_ROWS * 2);
    ids = (int *) alloc(T);
    pos = (int32_t *) alloc((size_t) T * 2);
    std::vector<int32_t> ph((size_t) T * 2);
    for (int t = 0; t < T; ++t) { ph[t] = t; ph[(size_t) T + t] = -t; }
    CK(cudaMemcpy(pos, ph.data(), ph.size() * 4, cudaMemcpyHostToDevice));
    xin_.resize(L + 1);
    for (float *& p : xin_) p = alloc(TE);
    hub_k_.assign(L, nullptr); hub_v_.assign(L, nullptr); hub_dk_.assign(L, nullptr); hub_dv_.assign(L, nullptr);
    for (int il = 0; il < L; ++il) {
        const int src = c.ly[il].kv_src;
        if (src >= 0 && !hub_k_[src]) {
            const size_t n = (size_t) T * HKV * c.ly[src].hd;
            hub_k_[src] = alloc(n); hub_v_[src] = alloc(n); hub_dk_[src] = alloc(n); hub_dv_[src] = alloc(n);
        }
    }
    ple_host_.resize(TLP);
    // speed S7, P100E_G4_GEMM:
    //   f32     y = x W^T and dX = dY W by widen + SGEMM (the whole weight widened at once: one SGEMM per product)
    //   mixed   the forward (and the backward's recompute) as f32; dX = dY W (+ the LoRA dX term) on the f16 fold
    //   fold    both on the fold (fast::fold_gemm, 256-value f16 chains); foldN: N-value chains (64 / 32 / 16 / 8)
    const char * ge = getenv("P100E_G4_GEMM");
    const std::string gm = ge && *ge ? ge : "fold";
    if (gm != "f32") {
        if (gm != "mixed" && gm.compare(0, 4, "fold") != 0) throw std::runtime_error("g4_train: P100E_G4_GEMM=" + gm + " (f32 | mixed | fold | foldN)");
        int64_t kmax = 0, wtmax = 0, imax = 0;
        auto fit = [&](const g4_mat & q) {
            if (!q.d) return;
            const int64_t kp = (q.n_out + rr + 63) / 64 * 64;
            kmax = std::max({kmax, q.n_in, kp}); wtmax = std::max(wtmax, q.n_in * kp); imax = std::max(imax, q.n_in);
        };
        for (const g4_layer_w & w : M_.ly) for (const g4_mat * q : {&w.q, &w.k, &w.v, &w.o, &w.gate, &w.up, &w.down, &w.pl_gate, &w.pl_proj}) fit(*q);
        kmax = std::max<int64_t>(kmax, M_.plp.n_in);
        gs_ = new g4g::scratch();
        gs_->fwd_on = gm != "mixed";
        if (gm.size() > 4 && gm != "mixed") gs_->chain = atoi(gm.c_str() + 4);
        g4g::alloc(*gs_, T, kmax, wtmax, imax);
    }
    size_t fr = 0, tot = 0, np = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    for (const mod & mm : mods_) np += mm.hA.size() + mm.hB.size();
    printf("g4_train: dev %d, %zu LoRA modules (%.2fM params), r %d, alpha %.1f, up to %d rows, %.0f MiB free\n",
           M_.dev, mods_.size(), np / 1e6, o_.r, o_.alpha, T, fr / 1048576.0);
    printf("g4_train: P100E_G4_GEMM=%s: y = x W^T %s, dX = dY W %s\n", gm.c_str(), gs_ && gs_->fwd_on ? "fold" : "f32", gs_ ? "fold" : "f32");
}

g4_train::~g4_train() {
    cudaSetDevice(M_.dev);
    if (gs_) { g4g::release(*gs_); delete gs_; }
    for (void * p : allocs_) cudaFree(p);
}

size_t g4_train::vram_used() const {
    size_t fr = 0, tot = 0;
    CK(cudaSetDevice(M_.dev));
    CK(cudaMemGetInfo(&fr, &tot));
    return tot - fr;
}

void g4_train::push(mod & m) {
    CK(cudaSetDevice(M_.dev));
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(m.A, m.hA.data(), m.hA.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.B, m.hB.data(), m.hB.size() * 4, cudaMemcpyHostToDevice));
}

bool g4_train::set_lora(int il, const std::string & name, const std::vector<float> & A, const std::vector<float> & B) {
    for (mod & m : mods_) {
        if (m.il != il || m.name != name) continue;
        if (A.size() != m.hA.size() || B.size() != m.hB.size()) throw std::runtime_error("g4_train: LoRA size mismatch on " + m.hf);
        m.hA = A; m.hB = B;
        push(m);
        return true;
    }
    return false;
}

void g4_train::set_params(const std::vector<std::vector<float>> & p) {
    if (p.size() != 2 * mods_.size()) throw std::runtime_error("g4_train::set_params: module count");
    for (size_t i = 0; i < mods_.size(); ++i) {
        mod & m = mods_[i];
        if (p[2 * i].size() != m.hA.size() || p[2 * i + 1].size() != m.hB.size()) throw std::runtime_error("g4_train::set_params: size on " + m.hf);
        m.hA = p[2 * i]; m.hB = p[2 * i + 1];
        push(m);
    }
}

void g4_train::zero_grad() {
    CK(cudaSetDevice(M_.dev));
    for (mod & m : mods_) {
        CK(cudaMemsetAsync(m.dA, 0, m.hA.size() * 4, M_.s));
        CK(cudaMemsetAsync(m.dB, 0, m.hB.size() * 4, M_.s));
    }
    CK(cudaStreamSynchronize(M_.s));
}

void g4_train::grads(std::vector<std::vector<float>> & gr, bool add) {
    CK(cudaSetDevice(M_.dev));
    CK(cudaStreamSynchronize(M_.s));
    gr.resize(2 * mods_.size());
    std::vector<float> h;
    for (size_t i = 0; i < mods_.size(); ++i) {
        const mod & m = mods_[i];
        for (int k = 0; k < 2; ++k) {
            const float * d = k ? m.dB : m.dA;
            const size_t n = k ? m.hB.size() : m.hA.size();
            std::vector<float> & o = gr[2 * i + k];
            if (!add || o.size() != n) { o.resize(n); CK(cudaMemcpy(o.data(), d, n * 4, cudaMemcpyDeviceToHost)); continue; }
            h.resize(n);
            CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < n; ++j) o[j] += h[j];
        }
    }
    zero_grad();
}

// y [T][O] = x [T][I] W^T, W fp16 widened to f32 per tile of RT rows
void g4_train::prod(const g4_mat & w, const float * xx, float * yy, int T) {
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) w.n_in, O = (int) w.n_out;
    if (gs_ && gs_->fwd_on) { const g4g::fseg sg{w.d, O, yy, O}; g4g::fwd(&sg, 1, xx, I, T, I, *gs_, M_.s); return; }
    const int RT = (int) std::min<int64_t>(O, w32n_ / I);   // the whole weight when it fits
    for (int r0 = 0; r0 < O; r0 += RT) {
        const int nr = std::min(RT, O - r0);
        const int64_t n = (int64_t) nr * I;
        widen_k<<<nb256(n), 256, 0, M_.s>>>(w.d + (size_t) r0 * I, w32, n);
        CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, I, &one, w32, I, xx, I, &zero, yy + r0, O));
    }
}

// xb [T][I] (+)= yb [T][O] W (the transposed product), W widened per tile as in prod
void g4_train::tprod(const g4_mat & w, const float * ybb, float * xbb, int T, bool add) {
    const float one = 1.0f;
    float beta = add ? 1.0f : 0.0f;
    const int I = (int) w.n_in, O = (int) w.n_out;
    if (gs_ && gs_->bwd_on) { const g4g::bseg sg{w.d, nullptr, O, ybb, O, 1.0f}; g4g::bwd(&sg, 1, xbb, I, T, I, add, *gs_, M_.s); return; }
    const int RT = (int) std::min<int64_t>(O, w32n_ / I);
    for (int r0 = 0; r0 < O; r0 += RT) {
        const int nr = std::min(RT, O - r0);
        const int64_t n = (int64_t) nr * I;
        widen_k<<<nb256(n), 256, 0, M_.s>>>(w.d + (size_t) r0 * I, w32, n);
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, nr, &one, w32, I, ybb + r0, O, &beta, xbb, I));
        beta = 1.0f;
    }
}

void g4_train::lin(int il, int slot, const g4_mat & w, const float * xx, float * yy, int T) {
    prod(w, xx, yy, T);
    mod * m = slot >= 0 ? find(il, slot) : nullptr;
    if (!m) return;
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) m->n_in, O = (int) m->n_out, rr = o_.r;
    float * t = tmp[slot];
    CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, rr, T, I, &one, m->A, I, xx, I, &zero, t, rr));
    CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, rr, &s_, m->B, rr, t, rr, &one, yy, O));
}

// tp_deep::lin_rev: xb (+)= yb W + s (yb B) A; dA += s (yb B)^T x, dB += s yb^T (x A^T) (x A^T kept in tmp[slot] by lin)
void g4_train::lin_rev(int il, int slot, const g4_mat & w, const float * xx, const float * ybb, float * xbb, int T, bool add) {
    mod * m = slot >= 0 ? find(il, slot) : nullptr;
    if (gs_ && gs_->bwd_on && m) {   // fold: the grads first, then one product over K = [W ; A] for xb (+)= yb W + s (yb B) A
        const float one = 1.0f, zero = 0.0f;
        const int I = (int) m->n_in, O = (int) m->n_out, rr = o_.r;
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, rr, T, O, &one, m->B, rr, ybb, O, &zero, rtmp, rr));
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, I, rr, T, &s_, xx, I, rtmp, rr, &one, m->dA, I));
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, rr, O, T, &s_, tmp[slot], rr, ybb, O, &one, m->dB, rr));
        const g4g::bseg sg[2] = {{w.d, nullptr, O, ybb, O, 1.0f}, {nullptr, m->A, rr, rtmp, rr, s_}};
        g4g::bwd(sg, 2, xbb, I, T, I, add, *gs_, M_.s);
        return;
    }
    tprod(w, ybb, xbb, T, add);
    if (!m) return;
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) m->n_in, O = (int) m->n_out, rr = o_.r;
    const float * t = tmp[slot];
    CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, rr, T, O, &one, m->B, rr, ybb, O, &zero, rtmp, rr));
    CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, I, rr, T, &s_, xx, I, rtmp, rr, &one, m->dA, I));
    CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, rr, O, T, &s_, t, rr, ybb, O, &one, m->dB, rr));
    CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, rr, &s_, m->A, I, rtmp, rr, &one, xbb, I));
}

void g4_train::attn_fwd(int il, int r0, int nq, int nkv, float * out) {
    const g4_cfg & c = M_.c;
    const g4_layer_cfg & lc = c.ly[il];
    const g4_layer_w & w = M_.ly[il];
    cudaStream_t s = M_.s;
    const int H = c.H, HKV = c.HKV, hd = lc.hd, grp = H / HKV, ldq = H * hd, ldk = HKV * hd;
    const float one = 1.0f, zero = 0.0f;
    // q, qn, ob: the nq query rows from index 0; K / V: nkv key rows
    lin(il, 0, w.q, cur + (size_t) r0 * c.E, q, nq);
    k::rmsnorm(q, w.q_norm, qn, (int64_t) nq * H, hd, c.eps, s);
    rope_g4_k<<<nb256((int64_t) nq * H * lc.n_rot), 256, 0, s>>>(qn, pos + r0, nq, H, hd, lc.n_rot, lc.theta);
    const float * K, * V;
    if (lc.kv_src < 0) {
        float * Kd = hub_k_[il] ? hub_k_[il] : kn, * Vd = hub_v_[il] ? hub_v_[il] : vn;
        lin(il, 1, w.k, cur, kv0, nkv);
        k::rmsnorm(kv0, w.k_norm, Kd, (int64_t) nkv * HKV, hd, c.eps, s);
        rope_g4_k<<<nb256((int64_t) nkv * HKV * lc.n_rot), 256, 0, s>>>(Kd, pos, nkv, HKV, hd, lc.n_rot, lc.theta);
        lin(il, 2, w.v, cur, v0, nkv);
        k::rmsnorm(v0, nullptr, Vd, (int64_t) nkv * HKV, hd, c.eps, s);      // v_norm: no weight
        K = Kd; V = Vd;
    } else {
        K = hub_k_[lc.kv_src]; V = hub_v_[lc.kv_src];
    }
    const int win = lc.sliding ? c.window : 0;
    if (o_.fast_attn && r0 == 0 && nq == nkv) {
        g4_attn_shape sh;
        sh.T = nq; sh.H = H; sh.HKV = HKV; sh.hd = hd; sh.win = win;
        if (g4_attn_ws_floats(sh) > aws_n_) throw std::runtime_error("g4_train: g4_attn workspace too small");
        g4_attn_fwd(M_.cb, s, sh, qn, K, V, ob, lse_, aws_);
        lin(il, 3, w.o, ob, out, nq);
        return;
    }
    for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        float * Ph = P + (size_t) h * nq * nkv;
        // scores [i][s] = q[r0 + i] . k[s], scale 1.0
        CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, nkv, nq, hd, &one, K + hk * hd, ldk, qn + h * hd, ldq, &zero, Ph, nkv));
        softmax_wq_k<<<(nq + 7) / 8, 256, 0, s>>>(Ph, nq, nkv, r0, win);
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, nkv, &one, V + hk * hd, ldk, Ph, nkv, &zero, ob + h * hd, ldq));
    }
    lin(il, 3, w.o, ob, out, nq);
}

// yb (cotangent of the o_proj output) -> dc (of cur). Spec section 8: softmax reverse with scale 1 and the window, GQA
// (dK / dV summed over the 4 query heads of a KV head), rope reversed by the negative positions, q_norm / k_norm and the
// weightless v_norm reversed. A KV-shared layer adds its dK / dV into its source's hub cotangents and stops there; the
// source (22 / 23, reversed after 24-41) adds its own and reverses k_norm / rope / v_norm once for the sum. With the row
// cut, layer 23's q path covers rows r0.. only and its k / v path every row: k / v write dc first, q adds on its rows
void g4_train::attn_rev(int il, int r0, int nq, int nkv) {
    const g4_cfg & c = M_.c;
    const g4_layer_cfg & lc = c.ly[il];
    const g4_layer_w & w = M_.ly[il];
    cudaStream_t s = M_.s;
    const int H = c.H, HKV = c.HKV, hd = lc.hd, grp = H / HKV, ldq = H * hd, ldk = HKV * hd;
    const float one = 1.0f, zero = 0.0f;
    const int64_t nk = (int64_t) nkv * HKV * hd;
    const int32_t * neg = pos + o_.max_t;
    const size_t ro = (size_t) r0 * c.E;
    lin_rev(il, 3, w.o, ob, yb + ro, dob, nq, false);
    const bool own = lc.kv_src < 0, mixed = own && nq != nkv;
    const int src = own ? il : lc.kv_src;
    const float * K = hub_k_[src] ? hub_k_[src] : kn, * V = hub_v_[src] ? hub_v_[src] : vn;
    float * KB = hub_dk_[src] ? hub_dk_[src] : kb, * VB = hub_dv_[src] ? hub_dv_[src] : vb;
    if (!hub_dk_[src]) {
        CK(cudaMemsetAsync(KB, 0, (size_t) nk * 4, s));
        CK(cudaMemsetAsync(VB, 0, (size_t) nk * 4, s));
    }
    const int win = lc.sliding ? c.window : 0;
    if (o_.fast_attn && r0 == 0 && nq == nkv) {
        // q / K / V / ob / lse_ are the recompute's (layer_rec ran attn_fwd just before); dK / dV add into KB / VB
        g4_attn_shape sh;
        sh.T = nq; sh.H = H; sh.HKV = HKV; sh.hd = hd; sh.win = win;
        g4_attn_bwd(M_.cb, s, sh, qn, K, V, ob, dob, lse_, qb, KB, VB, aws_);
    } else for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        const float * Ph = P + (size_t) h * nq * nkv;
        const float * bh = dob + h * hd, * vh = V + hk * hd, * kh = K + hk * hd, * qh = qn + h * hd;
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, nkv, nq, &one, bh, ldq, Ph, nkv, &one, VB + hk * hd, ldk));
        CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, nkv, nq, hd, &one, vh, ldk, bh, ldq, &zero, cc, nkv));
        score_rev_wq_k<<<(nq + 7) / 8, 256, 0, s>>>(Ph, cc, nq, nkv, r0, win);
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, nkv, &one, kh, ldk, cc, nkv, &zero, qb + h * hd, ldq));
        CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_T, hd, nkv, nq, &one, qh, ldq, cc, nkv, &one, KB + hk * hd, ldk));
    }
    rope_g4_k<<<nb256((int64_t) nq * H * lc.n_rot), 256, 0, s>>>(qb, neg + r0, nq, H, hd, lc.n_rot, lc.theta);
    rms_rev_w_k<<<(unsigned) (((int64_t) nq * H + 7) / 8), 256, 0, s>>>(q, w.q_norm, qb, qb2, (int64_t) nq * H, hd, c.eps, false);
    if (!mixed) lin_rev(il, 0, w.q, cur + ro, qb2, dc + ro, nq, false);
    if (!own) return;
    rope_g4_k<<<nb256((int64_t) nkv * HKV * lc.n_rot), 256, 0, s>>>(KB, neg, nkv, HKV, hd, lc.n_rot, lc.theta);
    const unsigned nbk = (unsigned) (((int64_t) nkv * HKV + 7) / 8);
    rms_rev_w_k<<<nbk, 256, 0, s>>>(kv0, w.k_norm, KB, kb2, (int64_t) nkv * HKV, hd, c.eps, false);
    lin_rev(il, 1, w.k, cur, kb2, dc, nkv, !mixed);
    rms_rev_w_k<<<nbk, 256, 0, s>>>(v0, nullptr, VB, kb2, (int64_t) nkv * HKV, hd, c.eps, false);
    lin_rev(il, 2, w.v, cur, kb2, dc, nkv, true);
    if (mixed) lin_rev(il, 0, w.q, cur + ro, qb2, dc + ro, nq, true);
}

void g4_train::ffn_fwd(int il, int T, const float * in, float * out) {
    const g4_layer_w & w = M_.ly[il];
    const int FF = M_.c.FF;
    lin(il, 4, w.gate, in, g, T);
    lin(il, 5, w.up, in, u, T);
    const int64_t n = (int64_t) T * FF;
    geglu_k<<<nb256(n), 256, 0, M_.s>>>(g, u, a, n, FF, FF);
    lin(il, 6, w.down, a, out, T);
}

// layer il again from xin_[il], every intermediate in its own buffer (the forward keeps only xin_). Rows [r0, r0 + n);
// a layer with its own K / V normalises every key row [0, nkv) for them
void g4_train::layer_rec(int il, int r0, int n, int nkv) {
    const g4_cfg & c = M_.c;
    const g4_layer_w & w = M_.ly[il];
    cudaStream_t s = M_.s;
    const int E = c.E, P_ = c.P, LP = c.L * c.P;
    const int64_t ne = (int64_t) n * E;
    const size_t ro = (size_t) r0 * E;
    const bool own = c.ly[il].kv_src < 0;
    const int c0 = own ? 0 : r0, cn = own ? nkv : n;
    const float * xi = xin_[il];
    k::rmsnorm(xi + (size_t) c0 * E, w.in_ln, cur + (size_t) c0 * E, cn, E, c.eps, s);
    attn_fwd(il, r0, n, nkv, yo + ro);
    k::rmsnorm(yo + ro, w.post_attn, x1 + ro, n, E, c.eps, s);
    k::add(x1 + ro, xi + ro, ne, s);
    k::rmsnorm(x1 + ro, w.pre_ffn, cur2 + ro, n, E, c.eps, s);
    ffn_fwd(il, n, cur2 + ro, yd + ro);
    k::rmsnorm(yd + ro, w.post_ffn, x2 + ro, n, E, c.eps, s);
    k::add(x2 + ro, x1 + ro, ne, s);
    prod(w.pl_gate, x2 + ro, pg, n);
    geglu_k<<<nb256((int64_t) n * P_), 256, 0, s>>>(pg, ple_ + (size_t) r0 * LP + (size_t) il * P_, pa, (int64_t) n * P_, P_, LP);
    prod(w.pl_proj, pa, yp + ro, n);
}

// xb: the cotangent of layer il's output -> of its input (spec section 8, step 5), rows [r0, r0 + n); a mixed layer
// (its own K / V on [0, nkv), the rest on fewer rows) returns xb on every key row
void g4_train::layer_rev(int il, int r0, int n, int nkv) {
    const g4_cfg & c = M_.c;
    const g4_layer_w & w = M_.ly[il];
    cudaStream_t s = M_.s;
    const int E = c.E, P_ = c.P, LP = c.L * c.P, FF = c.FF;
    const int64_t ne = (int64_t) n * E, nf = (int64_t) n * FF, np = (int64_t) n * P_;
    const unsigned nbr = (unsigned) ((n + 7) / 8);
    const size_t ro = (size_t) r0 * E;
    const bool own = c.ly[il].kv_src < 0;
    const int c0 = own ? 0 : r0, cn = own ? nkv : n;
    float * xr = xb + ro, * ybr = yb + ro, * dcr = dc + ro;
    scale_k<<<nb256(ne), 256, 0, s>>>(xr, c.ly[il].scalar, ne);
    // per-layer input block: x3 = x2 + norm(pl_proj(gelu(pl_gate(x2)) * ple)), frozen; the gradient flows on to x2
    rms_rev_w_k<<<nbr, 256, 0, s>>>(yp + ro, w.post_pl, xr, ybr, n, E, c.eps, false);
    tprod(w.pl_proj, ybr, dpa, n, false);
    geglu_rev_k<<<nb256(np), 256, 0, s>>>(dpa, pg, ple_ + (size_t) r0 * LP + (size_t) il * P_, np, P_, LP, false);
    tprod(w.pl_gate, pg, xr, n, true);
    // MLP block: x2 = x1 + norm(down(gelu(gate(n)) * up(n))), n = norm(x1)
    rms_rev_w_k<<<nbr, 256, 0, s>>>(yd + ro, w.post_ffn, xr, ybr, n, E, c.eps, false);
    lin_rev(il, 6, w.down, a, ybr, ab, n, false);
    geglu_rev_k<<<nb256(nf), 256, 0, s>>>(ab, g, u, nf, FF, FF, true);
    lin_rev(il, 4, w.gate, cur2 + ro, g, dcr, n, false);
    lin_rev(il, 5, w.up, cur2 + ro, u, dcr, n, true);
    rms_rev_w_k<<<nbr, 256, 0, s>>>(x1 + ro, w.pre_ffn, dcr, xr, n, E, c.eps, true);
    // attention block: x1 = x0 + norm(attn(norm(x0)))
    rms_rev_w_k<<<nbr, 256, 0, s>>>(yo + ro, w.post_attn, xr, ybr, n, E, c.eps, false);
    attn_rev(il, r0, n, nkv);
    if (cn != n) {
        // the residual cotangent is zero on the rows this layer's output does not reach
        if (r0 > 0) CK(cudaMemsetAsync(xb, 0, ro * 4, s));
        if (r0 + n < nkv) CK(cudaMemsetAsync(xb + (size_t) (r0 + n) * E, 0, (size_t) (nkv - r0 - n) * E * 4, s));
    }
    rms_rev_w_k<<<(unsigned) ((cn + 7) / 8), 256, 0, s>>>(xin_[il] + (size_t) c0 * E, w.in_ln, dc + (size_t) c0 * E, xb + (size_t) c0 * E, cn, E, c.eps, true);
}

void g4_train::backward() {
    const double t0 = now_s();
    const g4_cfg & c = M_.c;
    const int T = T_;
    CK(cudaSetDevice(M_.dev));
    CB(cublasSetStream(M_.cb, M_.s));
    for (int il = 0; il < c.L; ++il) {
        if (!hub_dk_[il]) continue;
        const size_t n = (size_t) T * c.HKV * c.ly[il].hd * 4;
        CK(cudaMemsetAsync(hub_dk_[il], 0, n, M_.s));
        CK(cudaMemsetAsync(hub_dv_[il], 0, n, M_.s));
    }
    for (int il = c.L - 1; il >= low_; --il) {
        layer_rec(il, lrow0(il), lrows(il), T);
        layer_rev(il, lrow0(il), lrows(il), T);
    }
    CK(cudaStreamSynchronize(M_.s));
    tm.bwd += now_s() - t0;
}

double g4_train::step(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels) {
    forward_(tokens, &labels);
    const double l = head(labels, true);
    backward();
    return l;
}

double g4_train::eval(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels) {
    forward_(tokens, &labels);
    return head(labels, false);
}

void g4_train::forward(const std::vector<int32_t> & tokens) { forward_(tokens, nullptr); }

void g4_train::forward_(const std::vector<int32_t> & tokens, const std::vector<int32_t> * labels) {
    const g4_cfg & c = M_.c;
    const int E = c.E, L = c.L, P_ = c.P, LP = L * P_;
    int T = (int) tokens.size();
    if (T > o_.max_t || T < 1) throw std::runtime_error("g4_train: sample length out of range");
    for (int32_t t : tokens) if (t < 0 || t >= c.V) throw std::runtime_error("g4_train: token id out of range");
    cut_ = false;
    if (labels && o_.row_cut) {
        if ((int) labels->size() != T) throw std::runtime_error("g4_train: labels length");
        int lo = -1, hi = -1;
        for (int t = 0; t < T; ++t) if ((*labels)[t] != -100) { if (lo < 0) lo = t; hi = t; }
        // a span wider than the short attention's buffers (never on the matcher data: at most 36 rows) runs uncut
        if (lo >= 0 && (!o_.fast_attn || hi - lo + 1 <= QMAX || lo == 0)) { cut_ = true; lo_ = lo; nq_ = hi - lo + 1; T = hi + 1; }
    }
    T_ = T;
    cudaStream_t s = M_.s;
    CK(cudaSetDevice(M_.dev));
    CB(cublasSetStream(M_.cb, s));
    double t0 = now_s();
    CK(cudaMemcpyAsync(ids, tokens.data(), (size_t) T * 4, cudaMemcpyHostToDevice, s));
    embed_k<<<T, 256, 0, s>>>(M_.embed.d, ids, h0, E, o_.embed_scale);
    // per-layer inputs: the token rows from the host mapping, the context part from h0
    for (int t = 0; t < T; ++t) memcpy(ple_host_.data() + (size_t) t * LP, M_.ple_host + (size_t) tokens[t] * LP, (size_t) LP * 2);
    const int64_t nlp = (int64_t) T * LP, ne = (int64_t) T * E;
    CK(cudaMemcpyAsync(ple16, ple_host_.data(), (size_t) nlp * 2, cudaMemcpyHostToDevice, s));
    ple_tok_k<<<nb256(nlp), 256, 0, s>>>(ple16, ple_, sqrtf((float) P_), nlp);
    prod(M_.plp, h0, plc, T);
    scale_k<<<nb256(nlp), 256, 0, s>>>(plc, 1.0f / sqrtf((float) E), nlp);
    k::rmsnorm(plc, M_.pln, plc, (int64_t) T * L, P_, c.eps, s);
    ple_mix_k<<<nb256(nlp), 256, 0, s>>>(plc, ple_, nlp);
    CK(cudaMemcpyAsync(x, h0, (size_t) ne * 4, cudaMemcpyDeviceToDevice, s));
    CK(cudaStreamSynchronize(s));
    tm.embed += now_s() - t0;
    t0 = now_s();
    for (int il = 0; il < L; ++il) {
        const g4_layer_w & w = M_.ly[il];
        const int r0 = lrow0(il), n = lrows(il);
        const bool own = c.ly[il].kv_src < 0;
        const int c0 = own ? 0 : r0, cn = own ? T : n;      // a layer with its own K / V needs every row's norm
        const size_t ro = (size_t) r0 * E, co = (size_t) c0 * E;
        const int64_t nr = (int64_t) n * E;
        float * xr = x + ro, * yr = y + ro;
        CK(cudaMemcpyAsync(xin_[il] + co, x + co, (size_t) cn * E * 4, cudaMemcpyDeviceToDevice, s));
        // attention block
        k::rmsnorm(x + co, w.in_ln, cur + co, cn, E, c.eps, s);
        attn_fwd(il, r0, n, T, yr);
        k::rmsnorm(yr, w.post_attn, yr, n, E, c.eps, s);
        k::add(xr, yr, nr, s);
        // MLP block
        k::rmsnorm(xr, w.pre_ffn, cur + ro, n, E, c.eps, s);
        ffn_fwd(il, n, cur + ro, yr);
        k::rmsnorm(yr, w.post_ffn, yr, n, E, c.eps, s);
        k::add(xr, yr, nr, s);
        // per-layer input block (input x itself, no pre-norm)
        prod(w.pl_gate, xr, pg, n);
        geglu_k<<<nb256((int64_t) n * P_), 256, 0, s>>>(pg, ple_ + (size_t) r0 * LP + (size_t) il * P_, pa, (int64_t) n * P_, P_, LP);
        prod(w.pl_proj, pa, yr, n);
        k::rmsnorm(yr, w.post_pl, yr, n, E, c.eps, s);
        k::add(xr, yr, nr, s);
        scale_k<<<nb256(nr), 256, 0, s>>>(xr, c.ly[il].scalar, nr);
    }
    {
        const size_t ro = (size_t) lrow0(L) * E;
        CK(cudaMemcpyAsync(xin_[L] + ro, x + ro, (size_t) lrows(L) * E * 4, cudaMemcpyDeviceToDevice, s));
    }
    CK(cudaStreamSynchronize(s));
    tm.fwd += now_s() - t0;
}

void g4_train::head_logits(int Mr) {
    const g4_cfg & c = M_.c;
    const float one = 1.0f, zero = 0.0f;
    const int E = c.E;
    for (int64_t v0_ = 0; v0_ < c.V; v0_ += RT) {
        const int nr = (int) std::min<int64_t>(RT, c.V - v0_);
        const int64_t n = (int64_t) nr * E;
        widen_k<<<nb256(n), 256, 0, M_.s>>>(M_.embed.d + (size_t) v0_ * E, w32, n);
        CB(cublasSgemm(M_.cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, Mr, E, &one, w32, E, hh, E, &zero, hl + v0_, c.V));
    }
    softcap_k<<<nb256((int64_t) Mr * c.V), 256, 0, M_.s>>>(hl, c.softcap, (int64_t) Mr * c.V);
}

double g4_train::loss(const std::vector<int32_t> & labels) { return head(labels, false); }

// tp_deep::head_step on one card: the labelled rows in tiles of HEAD_ROWS, logits softcapped, CE (mean over the labelled
// rows) with the f64 sum without the label. grad: each softcapped row's cotangent (softmax - onehot) / N times
// 1 - (c / cap)^2, back through the tied embedding into dc, then the final norm reversed into xb
double g4_train::head(const std::vector<int32_t> & labels, bool grad) {
    const double t00 = now_s();
    const g4_cfg & c = M_.c;
    const int T = T_, E = c.E, V = c.V;
    // labels: the row's full length (the cut forward drops the unlabelled rows after the last label)
    if ((int) labels.size() < T) throw std::runtime_error("g4_train: labels length");
    std::vector<int> rows;
    for (int t = 0; t < (int) labels.size(); ++t) if (labels[t] != -100) rows.push_back(t);
    const int r0 = lrow0(c.L), nr = lrows(c.L);
    const size_t ro = (size_t) r0 * E;
    for (int t : rows) if (t < r0 || t >= r0 + nr) throw std::runtime_error("g4_train: a labelled row outside the forward's rows");
    const int N = (int) rows.size();
    if (!N) throw std::runtime_error("g4_train: no labelled rows");
    cudaStream_t s = M_.s;
    CK(cudaSetDevice(M_.dev));
    CB(cublasSetStream(M_.cb, s));
    k::rmsnorm(xin_[c.L] + ro, M_.final_norm, cur + ro, nr, E, c.eps, s);
    if (grad) CK(cudaMemsetAsync(dc + ro, 0, (size_t) nr * E * 4, s));
    std::vector<float> mx(HEAD_ROWS), ly(HEAD_ROWS), m2(2 * HEAD_ROWS), cy(HEAD_ROWS);
    std::vector<double> z(HEAD_ROWS);
    std::vector<int> lb(HEAD_ROWS);
    const float one = 1.0f;
    double loss = 0.0;
    for (int i0 = 0; i0 < N; i0 += HEAD_ROWS) {
        const int Mr = std::min(HEAD_ROWS, N - i0);
        for (int i = 0; i < Mr; ++i) {
            lb[i] = labels[rows[i0 + i]];
            if (lb[i] < 0 || lb[i] >= V) throw std::runtime_error("g4_train: label out of range");
        }
        CK(cudaMemcpyAsync(li + HEAD_ROWS, rows.data() + i0, (size_t) Mr * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(li, lb.data(), (size_t) Mr * 4, cudaMemcpyHostToDevice, s));
        gather_rows_k<<<Mr, 256, 0, s>>>(cur, li + HEAD_ROWS, hh, E);
        head_logits(Mr);
        row_max_b_k<<<Mr, 256, 0, s>>>(hl, rv, V);
        row_sum_b_k<<<Mr, 256, 0, s>>>(hl, rv, li, rd, rv + HEAD_ROWS, V);
        CK(cudaMemcpyAsync(mx.data(), rv, (size_t) Mr * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(ly.data(), rv + HEAD_ROWS, (size_t) Mr * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(z.data(), rd, (size_t) Mr * 8, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (int i = 0; i < Mr; ++i) {
            const double zt = z[i] + std::exp((double) ly[i] - (double) mx[i]);
            loss -= (double) ly[i] - (double) mx[i] - std::log(zt);
            cy[i] = (float) (-z[i] / zt / N);
            m2[2 * i] = mx[i];
            m2[2 * i + 1] = (float) zt;
        }
        if (!grad) continue;
        CK(cudaMemcpyAsync(rv + 2 * HEAD_ROWS, m2.data(), (size_t) Mr * 8, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(rv + 4 * HEAD_ROWS, cy.data(), (size_t) Mr * 4, cudaMemcpyHostToDevice, s));
        row_cot_sc_k<<<Mr, 256, 0, s>>>(hl, rv + 2 * HEAD_ROWS, li, rv + 4 * HEAD_ROWS, V, 1.0f / N, c.softcap);
        float beta = 0.0f;
        for (int64_t v0_ = 0; v0_ < V; v0_ += RT) {
            const int nr = (int) std::min<int64_t>(RT, V - v0_);
            const int64_t n = (int64_t) nr * E;
            widen_k<<<nb256(n), 256, 0, s>>>(M_.embed.d + (size_t) v0_ * E, w32, n);
            CB(cublasSgemm(M_.cb, CUBLAS_OP_N, CUBLAS_OP_N, E, Mr, nr, &one, w32, E, hl + v0_, V, &beta, hg, E));
            beta = 1.0f;
        }
        scatter_rows_k<<<Mr, 256, 0, s>>>(hg, li + HEAD_ROWS, dc, E);
        CK(cudaStreamSynchronize(s));
    }
    if (grad) rms_rev_w_k<<<(unsigned) ((nr + 7) / 8), 256, 0, s>>>(xin_[c.L] + ro, M_.final_norm, dc + ro, xb + ro, nr, E, c.eps, false);
    CK(cudaStreamSynchronize(s));
    tm.head += now_s() - t00;
    return loss / N;
}

double g4_train::fd_check(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const std::vector<int> & layers, double h,
                          const std::string & only) {
    zero_grad();
    const double l0 = step(tokens, labels);
    std::vector<std::vector<float>> gr;
    grads(gr, false);
    printf("FD loss %.8f, T %zu, target loss change %.1e\n", l0, tokens.size(), h);
    double worst = 0.0;
    std::normal_distribution<float> nd;
    for (int il : layers) {
        if (il < 0 || il >= M_.c.L) continue;
        for (int sl = 0; sl < 7; ++sl) {
            const int mi = lmod_[il][sl];
            if (mi < 0) continue;
            mod & m = mods_[mi];
            if (!only.empty() && ("," + only + ",").find("," + m.name + ",") == std::string::npos) continue;
            for (int k = 0; k < 2; ++k) {
                std::vector<float> & p = k ? m.hB : m.hA;
                const std::vector<float> & gg = gr[2 * mi + k];
                double gn = 0.0;
                size_t ie = 0;
                for (size_t i = 0; i < gg.size(); ++i) { gn += (double) gg[i] * gg[i]; if (fabsf(gg[i]) > fabsf(gg[ie])) ie = i; }
                gn = sqrt(gn);
                if (gn == 0.0) { printf("FD layer %2d %-9s %s: zero gradient, skipped\n", il, m.name.c_str(), k ? "B" : "A"); continue; }
                const std::vector<float> keep = p;
                auto slope = [&](const std::vector<float> & dir, double st) {
                    for (size_t i = 0; i < p.size(); ++i) p[i] = keep[i] + (float) st * dir[i];
                    push(m);
                    const double lp = eval(tokens, labels);
                    for (size_t i = 0; i < p.size(); ++i) p[i] = keep[i] - (float) st * dir[i];
                    push(m);
                    const double lm = eval(tokens, labels);
                    p = keep;
                    push(m);
                    return (lp - lm) / (2 * st);
                };
                // (1) a unit direction half along the gradient (stands above rounding), half random (a wrong sign or
                // scale cannot hide); the step makes the predicted loss change about h
                std::vector<float> d(p.size());
                double rn = 0.0;
                for (float & v : d) { v = nd(rng_); rn += (double) v * v; }
                rn = sqrt(rn);
                double pred = 0.0;
                for (size_t i = 0; i < d.size(); ++i) { d[i] = (float) (0.7 * gg[i] / gn + 0.7 * d[i] / rn); pred += (double) d[i] * gg[i]; }
                const double fd = slope(d, std::min(0.1, h / fabs(pred))), e = fabs(fd - pred) / std::max(fabs(pred), 1e-30);
                // (2) the single entry of largest |g|
                std::vector<float> d1(p.size(), 0.0f);
                d1[ie] = 1.0f;
                const double ge = gg[ie];
                const double fd1 = slope(d1, std::min(0.05, h / fabs(ge))), e1 = fabs(fd1 - ge) / std::max(fabs(ge), 1e-30);
                printf("FD layer %2d %-9s %s |g| %.4e  dir: pred %+.6e meas %+.6e rel %.2e | entry %zu: g %+.6e meas %+.6e rel %.2e\n",
                       il, m.name.c_str(), k ? "B" : "A", gn, pred, fd, e, ie, ge, fd1, e1);
                worst = std::max(worst, std::max(e, e1));
            }
        }
    }
    return worst;
}

std::vector<float> g4_train::hidden(int il) const {
    if (cut_ && il >= cut_from_) throw std::runtime_error("g4_train::hidden: the last forward ran with the row cut");
    const size_t n = (size_t) T_ * M_.c.E;
    std::vector<float> h(n);
    CK(cudaSetDevice(M_.dev));
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(h.data(), xin_[il + 1], n * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> g4_train::final_normed() const {
    if (cut_) throw std::runtime_error("g4_train::final_normed: the last forward ran with the row cut");
    const size_t n = (size_t) T_ * M_.c.E;
    std::vector<float> h(n);
    CK(cudaSetDevice(M_.dev));
    k::rmsnorm(xin_[M_.c.L], M_.final_norm, cur, T_, M_.c.E, M_.c.eps, M_.s);
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(h.data(), cur, n * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> g4_train::logits_row(int t) {
    if (cut_) throw std::runtime_error("g4_train::logits_row: the last forward ran with the row cut");
    const g4_cfg & c = M_.c;
    CK(cudaSetDevice(M_.dev));
    CB(cublasSetStream(M_.cb, M_.s));
    k::rmsnorm(xin_[c.L], M_.final_norm, cur, T_, c.E, c.eps, M_.s);
    CK(cudaMemcpyAsync(li + HEAD_ROWS, &t, 4, cudaMemcpyHostToDevice, M_.s));
    gather_rows_k<<<1, 256, 0, M_.s>>>(cur, li + HEAD_ROWS, hh, c.E);
    head_logits(1);
    std::vector<float> h(c.V);
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(h.data(), hl, (size_t) c.V * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> g4_train::embeds() const {
    std::vector<float> h((size_t) T_ * M_.c.E);
    CK(cudaSetDevice(M_.dev));
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(h.data(), h0, h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> g4_train::ple() const {
    std::vector<float> h((size_t) T_ * M_.c.L * M_.c.P);
    CK(cudaSetDevice(M_.dev));
    CK(cudaStreamSynchronize(M_.s));
    CK(cudaMemcpy(h.data(), ple_, h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}

} // namespace p100e
