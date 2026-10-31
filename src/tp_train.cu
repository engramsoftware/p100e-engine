// LoRA training of one layer, see tp_train.h. Every function here is a line of tools/train/ref_tail.py.
// Bound: the products are cuBLAS (issue-bound on f32 FMA, the tiles fit L2 per column block). The kernels below are short
// per-row loops, one thread per row where a row needs a sum: they run a few ms per sample, well under 1% of the step, so
// they stay plain CUDA until a measurement says otherwise.
#include "tp_train.h"
#include "kernels.cuh"
#include "fast/fused.cuh"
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

float * tp_train::alloc(size_t floats) {
    void * p = nullptr;
    CK(cudaMalloc(&p, floats * 4));
    own_.push_back(p);
    return (float *) p;
}

tp_train::tp_train(tp_model & m, const opts & o) : M_(m), o_(o), rng_(o.seed) {
    if (M_.net_ || M_.pnet_) throw std::runtime_error("tp_train: one process only");
    const int L = M_.L_, E = M_.E_, FF = M_.FF_, H = M_.H_, HKV = M_.HKV_, HD = M_.HD_;
    if ((L - 1 + 1) % M_.full_attn_interval_ != 0 || (L - 1) % M_.full_attn_interval_ == 0)
        throw std::runtime_error("tp_train: the last layer must be full attention and the one before it a delta net");
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
    s_ = o_.alpha / o_.r;
    if (o_.no_tail) return;
    const int a = L - 2, b = L - 1;
    const std::string p0 = "model.language_model.layers." + std::to_string(a) + ".", p1 = "model.language_model.layers." + std::to_string(b) + ".";
    struct def { const char * n; int il; const char * t; std::string hf; };
    const def defs[] = {{"l62.gate", a, "ffn_gate.weight", p0 + "mlp.gate_proj"}, {"l62.up", a, "ffn_up.weight", p0 + "mlp.up_proj"},
                        {"l62.down", a, "ffn_down.weight", p0 + "mlp.down_proj"}, {"l63.q", b, "attn_q.weight", p1 + "self_attn.q_proj"},
                        {"l63.k", b, "attn_k.weight", p1 + "self_attn.k_proj"}, {"l63.v", b, "attn_v.weight", p1 + "self_attn.v_proj"},
                        {"l63.o", b, "attn_output.weight", p1 + "self_attn.o_proj"}, {"l63.gate", b, "ffn_gate.weight", p1 + "mlp.gate_proj"},
                        {"l63.up", b, "ffn_up.weight", p1 + "mlp.up_proj"}, {"l63.down", b, "ffn_down.weight", p1 + "mlp.down_proj"}};
    const int T = o_.max_t, r = o_.r;
    for (const def & d : defs) {
        const std::string nm = bn(d.il, d.t);
        const gguf_tensor * t = M_.g_.find(nm);
        if (!t) throw std::runtime_error("tp_train: missing " + nm);
        mod x;
        x.name = d.n; x.hf = d.hf; x.n_in = t->ne[0]; x.n_out = t->ne[1];
        const size_t n = (size_t) x.n_in * x.n_out;
        x.W = alloc(n);
        void * raw = nullptr;
        CK(cudaMalloc(&raw, t->nbytes));
        h2d(S.s, raw, t->data, t->nbytes);
        if (t->type == GGML_TYPE_F32) CK(cudaMemcpyAsync(x.W, raw, n * 4, cudaMemcpyDeviceToDevice, S.s));
        else {
            to_fp32_cuda_t f = ggml_get_to_fp32_cuda((ggml_type) t->type);
            if (!f) throw std::runtime_error("tp_train: no dequant for " + nm);
            f(raw, x.W, (int64_t) n, S.s);
        }
        CK(cudaStreamSynchronize(S.s));
        CK(cudaFree(raw));
        const size_t na = (size_t) r * x.n_in, nb = (size_t) x.n_out * r;
        x.A = alloc(na); x.B = alloc(nb); x.dA = alloc(na); x.dB = alloc(nb); x.mA = alloc(na); x.vA = alloc(na); x.mB = alloc(nb); x.vB = alloc(nb);
        x.tmp = alloc((size_t) T * r);
        // PEFT's init: A kaiming uniform (a = sqrt 5) = uniform(-1 / sqrt(n_in), 1 / sqrt(n_in)), B zero
        std::uniform_real_distribution<float> u(-1.0f / sqrtf((float) x.n_in), 1.0f / sqrtf((float) x.n_in));
        std::vector<float> h(na);
        for (float & v : h) v = u(rng_);
        h2d(S.s, x.A, h.data(), na * 4);
        CK(cudaMemsetAsync(x.B, 0, nb * 4, S.s));
        for (float * q : {x.dA, x.mA, x.vA}) CK(cudaMemsetAsync(q, 0, na * 4, S.s));
        for (float * q : {x.dB, x.mB, x.vB}) CK(cudaMemsetAsync(q, 0, nb * 4, S.s));
        mods_.push_back(x);
    }
    const size_t TE = (size_t) T * E, TF = (size_t) T * FF, TQ = (size_t) T * H * HD, TK = (size_t) T * HKV * HD;
    for (float ** p : {&x0_, &x1_, &x2_, &x3_, &cur0_, &cur1_, &cur2_, &y_, &tb_, &cb_, &xb3_, &xb2_, &xb1_, &curb_}) *p = alloc(TE);
    h_ = y_; hb_ = tb_;      // the head step's rows share two scratch buffers
    for (float ** p : {&g0_, &u0_, &a0_, &g1_, &u1_, &a1_, &ab_}) *p = alloc(TF);
    for (float ** p : {&q0_, &gate_, &qr_, &b_, &bg_, &qb_, &bgb_, &bb_}) *p = alloc(TQ);
    for (float ** p : {&k0_, &kr_, &v_, &kb_, &vb_, &kb2_}) *p = alloc(TK);
    qg_ = alloc(TQ * 2); qgb_ = alloc(TQ * 2);
    P_ = alloc((size_t) H * T * T); cc_ = alloc((size_t) T * T);
    rtmp_ = alloc((size_t) T * r);
    CK(cudaMalloc((void **) &pos_, (size_t) T * 8));
    own_.push_back(pos_);
    neg_ = pos_ + T;
    std::vector<int32_t> ph((size_t) T * 2);
    for (int t = 0; t < T; ++t) { ph[t] = t; ph[(size_t) T + t] = -t; }
    h2d(S.s, pos_, ph.data(), ph.size() * 4);

    hr_.resize(M_.rk_.size());
    for (size_t q = 0; q < M_.rk_.size(); ++q) {
        rank_state & R = M_.rk_[q];
        CK(cudaSetDevice(R.dev));
        head_rank & h = hr_[q];
        h.w16 = (half *) alloc((size_t) HEAD_TILE * E / 2 + 1);
        h.w32 = alloc((size_t) HEAD_TILE * E);
        h.l = alloc((size_t) HEAD_ROWS * R.VL);
        h.h = alloc((size_t) HEAD_ROWS * E);
        h.g = alloc((size_t) HEAD_ROWS * E);
        h.rv = alloc((size_t) HEAD_ROWS * 2);
        h.rd = (double *) alloc((size_t) HEAD_ROWS * 2);
        h.li = (int *) alloc((size_t) HEAD_ROWS);
    }
    CK(cudaSetDevice(S.dev));
    printf("tp_train: %zu modules, r %d, alpha %.1f, up to %d rows; rank 0 free after alloc:", mods_.size(), o_.r, o_.alpha, T);
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    printf(" %.0f MiB\n", fr / 1048576.0);
}

tp_train::~tp_train() {
    // (own_ is freed per device: the pointers carry their device context, the process exit frees them otherwise)
    for (void * p : own_) cudaFree(p);
}

std::vector<float> tp_train::tail_x(const std::vector<int32_t> & tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    const int T = (int) tokens.size(), E = M_.E_, L = M_.L_;
    if (T > o_.max_t) throw std::runtime_error("tail_x: sample longer than max_t");
    M_.reset();
    std::vector<float> x((size_t) T * E);
    const std::vector<int> ch = M_.ubatch_chunks(T, 1);
    M_.le_ = L - 2;
    M_.train_cut_ = true;
    try {
        int i = 0;
        for (int c : ch) {
            const int p0 = M_.sq().n_past;
            M_.forward_n(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + c), 1, false);
            M_.layer(L - 2, p0, c, false, false, true);    // the mixer of the last delta-net layer
            rank_state & S = M_.rk_[0];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(x.data() + (size_t) i * E, S.x, (size_t) c * E * 4, cudaMemcpyDeviceToHost));
            i += c;
        }
    } catch (...) { M_.le_ = L; M_.train_cut_ = false; throw; }
    M_.le_ = L;
    M_.train_cut_ = false;
    tm.trunk += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return x;
}

void tp_train::lin(mod & m, const float * x, float * y, int T) {
    rank_state & S = M_.rk_[0];
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) m.n_in, O = (int) m.n_out, r = o_.r;
    CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, I, &one, m.W, I, x, I, &zero, y, O));
    CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, r, T, I, &one, m.A, I, x, I, &zero, m.tmp, r));
    CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, O, T, r, &s_, m.B, r, m.tmp, r, &one, y, O));
}

void tp_train::lin_rev(mod & m, const float * x, const float * yb, float * xb, int T) {
    rank_state & S = M_.rk_[0];
    const float one = 1.0f, zero = 0.0f;
    const int I = (int) m.n_in, O = (int) m.n_out, r = o_.r;
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, r, T, O, &one, m.B, r, yb, O, &zero, rtmp_, r));    // ybb = yb B
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, I, r, T, &s_, x, I, rtmp_, r, &one, m.dA, I));      // dA += s ybb^T x
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, r, O, T, &s_, m.tmp, r, yb, O, &one, m.dB, r));     // dB += s yb^T (x A^T)
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, O, &one, m.W, I, yb, O, &zero, xb, I));       // xb = yb W
    CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, I, T, r, &s_, m.A, I, rtmp_, r, &one, xb, I));      //    + s ybb A
}

void tp_train::ffn_fwd(mod * m, const float * cur, float * g, float * u, float * a, float * y, int T) {
    cudaStream_t s = M_.rk_[0].s;
    lin(m[0], cur, g, T);
    lin(m[1], cur, u, T);
    const int64_t n = (int64_t) T * M_.FF_;
    glu_k<<<nb256(n), 256, 0, s>>>(g, u, a, n);
    lin(m[2], a, y, T);
}

void tp_train::ffn_rev(mod * m, const float * cur, const float * g, const float * u, const float * a, const float * yb, float * curb, int T) {
    cudaStream_t s = M_.rk_[0].s;
    const int64_t n = (int64_t) T * M_.FF_, ne = (int64_t) T * M_.E_;
    lin_rev(m[2], a, yb, ab_, T);
    glu_rev_k<<<nb256(n), 256, 0, s>>>(ab_, const_cast<float *>(g), const_cast<float *>(u), n);    // g, u = their cotangents now
    lin_rev(m[0], cur, g, tb_, T);
    lin_rev(m[1], cur, u, cb_, T);
    add_k<<<nb256(ne), 256, 0, s>>>(tb_, cb_, curb, ne);
}

void tp_train::attn_fwd(const float * cur, float * y, int T) {
    rank_state & S = M_.rk_[0];
    const int H = M_.H_, HKV = M_.HKV_, HD = M_.HD_, grp = H / HKV, L = M_.L_;
    const float scale = 1.0f / sqrtf((float) HD), one = 1.0f, zero = 0.0f;
    lin(mods_[3], cur, qg_, T);
    k::split_q_gate(qg_, q0_, gate_, T, H, HD, S.s);
    M_.norm(q0_, S.f[bn(L - 1, "attn_q_norm.weight")], qr_, (int64_t) T * H, HD, S.s);
    lin(mods_[4], cur, k0_, T);
    M_.norm(k0_, S.f[bn(L - 1, "attn_k_norm.weight")], kr_, (int64_t) T * HKV, HD, S.s);
    lin(mods_[5], cur, v_, T);
    k::rope_neox(qr_, pos_, T, H, HD, M_.NROT_, M_.rope_base_, S.s);
    k::rope_neox(kr_, pos_, T, HKV, HD, M_.NROT_, M_.rope_base_, S.s);
    const int ldq = H * HD, ldk = HKV * HD;
    for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        float * P = P_ + (size_t) h * T * T;
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &scale, kr_ + hk * HD, ldk, qr_ + h * HD, ldq, &zero, P, T));
        softmax_k<<<T, 1, 0, S.s>>>(P, T);
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one, v_ + hk * HD, ldk, P, T, &zero, b_ + h * HD, ldq));
    }
    const int64_t n = (int64_t) T * H * HD;
    gate_k<<<nb256(n), 256, 0, S.s>>>(b_, gate_, bg_, n);
    lin(mods_[6], bg_, y, T);
}

void tp_train::attn_rev(const float * cur, const float * yb, float * curb, int T) {
    rank_state & S = M_.rk_[0];
    const int H = M_.H_, HKV = M_.HKV_, HD = M_.HD_, grp = H / HKV, L = M_.L_;
    const float scale = 1.0f / sqrtf((float) HD), one = 1.0f, zero = 0.0f;
    const int ldq = H * HD, ldk = HKV * HD;
    lin_rev(mods_[6], bg_, yb, bgb_, T);
    const int64_t n = (int64_t) T * H * HD, nk = (int64_t) T * HKV * HD, ne = (int64_t) T * M_.E_;
    gate_rev_k<<<nb256(n), 256, 0, S.s>>>(bgb_, b_, gate_, bb_, qg_, n);     // qg_ (done with) = gateb
    CK(cudaMemsetAsync(kb_, 0, (size_t) nk * 4, S.s));
    CK(cudaMemsetAsync(vb_, 0, (size_t) nk * 4, S.s));
    for (int h = 0; h < H; ++h) {
        const int hk = h / grp;
        const float * P = P_ + (size_t) h * T * T;
        const float * bh = bb_ + h * HD, * vh = v_ + hk * HD, * kh = kr_ + hk * HD, * qh = qr_ + h * HD;
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &one, bh, ldq, P, T, &one, vb_ + hk * HD, ldk));   // vb += p^T bb
        CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &one, vh, ldk, bh, ldq, &zero, cc_, T));           // cc = bb v^T
        score_rev_k<<<T, 1, 0, S.s>>>(P, cc_, T);                                                                    // cc = sb
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &scale, kh, ldk, cc_, T, &zero, qb_ + h * HD, ldq));  // qb = sb k
        CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &scale, qh, ldq, cc_, T, &one, kb_ + hk * HD, ldk));  // kb += sb^T q
    }
    k::rope_neox(qb_, neg_, T, H, HD, M_.NROT_, M_.rope_base_, S.s);
    k::rope_neox(kb_, neg_, T, HKV, HD, M_.NROT_, M_.rope_base_, S.s);
    rms_rev_k<<<(unsigned) ((int64_t) T * H), 1, 0, S.s>>>(q0_, S.f[bn(L - 1, "attn_q_norm.weight")], qb_, bb_, HD, M_.eps_);
    rms_rev_k<<<(unsigned) ((int64_t) T * HKV), 1, 0, S.s>>>(k0_, S.f[bn(L - 1, "attn_k_norm.weight")], kb_, kb2_, HD, M_.eps_);
    merge_k<<<nb256(n), 256, 0, S.s>>>(bb_, qg_, qgb_, n, HD);
    lin_rev(mods_[3], cur, qgb_, curb, T);
    lin_rev(mods_[4], cur, kb2_, tb_, T);
    lin_rev(mods_[5], cur, vb_, cb_, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(curb, tb_, y_, ne);
    add_k<<<nb256(ne), 256, 0, S.s>>>(y_, cb_, curb, ne);
}

// ref_tail.loss_fwd + the head part of backward, HEAD_ROWS labelled rows at a time: every rank holds its vocab slice
double tp_train::head_step(const float * x3, float * x3b, const std::vector<int32_t> & labels, int T) {
    const int E = M_.E_, R = (int) M_.rk_.size();
    rank_state & S0 = M_.rk_[0];
    std::vector<int> rows;
    for (int t = 0; t < T; ++t) if (labels[t] != -100) rows.push_back(t);
    const int N = (int) rows.size();
    if (!N) throw std::runtime_error("tail_step: no labelled rows");
    M_.norm(x3, S0.f["output_norm.weight"], h_, T, E, S0.s);
    CK(cudaStreamSynchronize(S0.s));
    std::vector<float> hh((size_t) T * E), hbh((size_t) T * E, 0.0f), m2(HEAD_ROWS * 2), mx(HEAD_ROWS), v(HEAD_ROWS), cy(HEAD_ROWS);
    std::vector<double> z(HEAD_ROWS), dv(HEAD_ROWS), ly(HEAD_ROWS);
    std::vector<int> li(HEAD_ROWS);
    CK(cudaMemcpy(hh.data(), h_, hh.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> ch((size_t) HEAD_ROWS * E);
    double loss = 0.0;
    const float one = 1.0f, zero = 0.0f;
    for (int i0 = 0; i0 < N; i0 += HEAD_ROWS) {
        const int M = std::min(HEAD_ROWS, N - i0);
        for (int i = 0; i < M; ++i) memcpy(ch.data() + (size_t) i * E, hh.data() + (size_t) rows[i0 + i] * E, (size_t) E * 4);
        std::fill(mx.begin(), mx.end(), -INFINITY);
        std::fill(z.begin(), z.end(), 0.0);
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            head_rank & H = hr_[r];
            const fast::packed_weight & pk = S.w["output.weight"].pk;
            CK(cudaSetDevice(S.dev));
            CB(cublasSetStream(S.cb, S.s));
            CK(cudaMemcpyAsync(H.h, ch.data(), (size_t) M * E * 4, cudaMemcpyHostToDevice, S.s));
            for (int64_t r0 = 0; r0 < pk.n_out; r0 += HEAD_TILE) {
                const int64_t nr = std::min(HEAD_TILE, pk.n_out - r0), n = nr * E;
                fast::packed_to_f16(pk, r0, nr, H.w16, S.s);
                widen_k<<<nb256(n), 256, 0, S.s>>>(H.w16, H.w32, n);
                CB(cublasSgemm(S.cb, CUBLAS_OP_T, CUBLAS_OP_N, (int) nr, M, E, &one, H.w32, E, H.h, E, &zero, H.l + r0, S.VL));
            }
            row_max_k<<<M, 1, 0, S.s>>>(H.l, H.rv, S.VL);
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(v.data(), hr_[r].rv, (size_t) M * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) mx[i] = std::max(mx[i], v[i]);
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            head_rank & H = hr_[r];
            CK(cudaSetDevice(S.dev));
            h2d(S.s, H.rv, mx.data(), (size_t) M * 4);
            for (int i = 0; i < M; ++i) {
                const int64_t lb = labels[rows[i0 + i]] - S.v0;
                li[i] = lb >= 0 && lb < S.VL ? (int) lb : -1;
                if (li[i] >= 0) {          // the label's logit, read once, on its rank
                    float lv;
                    CK(cudaMemcpy(&lv, H.l + (size_t) i * S.VL + lb, 4, cudaMemcpyDeviceToHost));
                    ly[i] = lv;
                }
            }
            h2d(S.s, H.li, li.data(), (size_t) M * 4);
            row_sum_k<<<M, 1, 0, S.s>>>(H.l, H.rv, H.li, H.rd, S.VL);
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(dv.data(), H.rd, (size_t) M * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) z[i] += dv[i];
        }
        for (int i = 0; i < M; ++i) {
            const double e = std::exp(ly[i] - (double) mx[i]), zt = z[i] + e;
            loss -= ly[i] - (double) mx[i] - std::log(zt);
            cy[i] = (float) (-z[i] / zt / N);      // the label's cotangent: (p - 1) / N = -(sum without it) / total / N
            m2[2 * i] = mx[i];
            m2[2 * i + 1] = (float) zt;
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            head_rank & H = hr_[r];
            const fast::packed_weight & pk = S.w["output.weight"].pk;
            CK(cudaSetDevice(S.dev));
            h2d(S.s, H.rv, m2.data(), (size_t) M * 8);
            row_cot_k<<<M, 1, 0, S.s>>>(H.l, H.rv, S.VL, 1.0f / N);
            CK(cudaStreamSynchronize(S.s));
            for (int i = 0; i < M; ++i) {
                const int64_t lb = labels[rows[i0 + i]] - S.v0;
                if (lb < 0 || lb >= S.VL) continue;
                h2d(S.s, H.l + (size_t) i * S.VL + lb, &cy[i], 4);
            }
            float beta = 0.0f;
            for (int64_t r0 = 0; r0 < pk.n_out; r0 += HEAD_TILE) {
                const int64_t nr = std::min(HEAD_TILE, pk.n_out - r0), n = nr * E;
                fast::packed_to_f16(pk, r0, nr, H.w16, S.s);
                widen_k<<<nb256(n), 256, 0, S.s>>>(H.w16, H.w32, n);
                CB(cublasSgemm(S.cb, CUBLAS_OP_N, CUBLAS_OP_N, E, M, (int) nr, &one, H.w32, E, H.l + r0, S.VL, &beta, H.g, E));
                beta = 1.0f;
            }
        }
        for (int r = 0; r < R; ++r) {
            rank_state & S = M_.rk_[r];
            CK(cudaSetDevice(S.dev));
            CK(cudaStreamSynchronize(S.s));
            CK(cudaMemcpy(ch.data(), hr_[r].g, (size_t) M * E * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < M; ++i) {
                float * o = hbh.data() + (size_t) rows[i0 + i] * E;
                for (int e = 0; e < E; ++e) o[e] += ch[(size_t) i * E + e];
            }
        }
    }
    CK(cudaSetDevice(S0.dev));
    CB(cublasSetStream(S0.cb, S0.s));
    h2d(S0.s, hb_, hbh.data(), hbh.size() * 4);
    rms_rev_k<<<T, 1, 0, S0.s>>>(x3, S0.f["output_norm.weight"], hb_, x3b, E, M_.eps_);
    return loss / N;
}

double tp_train::tail_step(const std::vector<float> & x0, const std::vector<int32_t> & labels) {
    using clk = std::chrono::steady_clock;
    const int E = M_.E_, T = (int) (x0.size() / E), L = M_.L_;
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
    CB(cublasSetStream(S.cb, S.s));
    const int64_t ne = (int64_t) T * E;
    const float * nf0 = S.f[bn(L - 2, "post_attention_norm.weight")], * na1 = S.f[bn(L - 1, "attn_norm.weight")],
                * nf1 = S.f[bn(L - 1, "post_attention_norm.weight")];
    const auto t0 = clk::now();
    h2d(S.s, x0_, x0.data(), (size_t) ne * 4);
    M_.norm(x0_, nf0, cur0_, T, E, S.s);
    ffn_fwd(&mods_[0], cur0_, g0_, u0_, a0_, y_, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(x0_, y_, x1_, ne);
    M_.norm(x1_, na1, cur1_, T, E, S.s);
    attn_fwd(cur1_, y_, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(x1_, y_, x2_, ne);
    M_.norm(x2_, nf1, cur2_, T, E, S.s);
    ffn_fwd(&mods_[7], cur2_, g1_, u1_, a1_, y_, T);
    add_k<<<nb256(ne), 256, 0, S.s>>>(x2_, y_, x3_, ne);
    CK(cudaStreamSynchronize(S.s));
    const auto t1 = clk::now();
    const double loss = head_step(x3_, xb3_, labels, T);
    CK(cudaStreamSynchronize(S.s));
    const auto t2 = clk::now();
    ffn_rev(&mods_[7], cur2_, g1_, u1_, a1_, xb3_, curb_, T);
    rms_rev_k<<<T, 1, 0, S.s>>>(x2_, nf1, curb_, y_, E, M_.eps_);
    add_k<<<nb256(ne), 256, 0, S.s>>>(xb3_, y_, xb2_, ne);
    attn_rev(cur1_, xb2_, curb_, T);
    rms_rev_k<<<T, 1, 0, S.s>>>(x1_, na1, curb_, y_, E, M_.eps_);
    add_k<<<nb256(ne), 256, 0, S.s>>>(xb2_, y_, xb1_, ne);
    ffn_rev(&mods_[0], cur0_, g0_, u0_, a0_, xb1_, curb_, T);
    CK(cudaStreamSynchronize(S.s));
    const auto t3 = clk::now();
    tm.tail += std::chrono::duration<double>(t1 - t0).count();
    tm.head += std::chrono::duration<double>(t2 - t1).count();
    tm.backward += std::chrono::duration<double>(t3 - t2).count();
    return loss;
}

void tp_train::opt_step(float lr, float scale) {
    const auto t0 = std::chrono::steady_clock::now();
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
    ++adam_t_;
    const float b1p = 1.0f - powf(0.9f, (float) adam_t_), b2p = 1.0f - powf(0.999f, (float) adam_t_);
    for (mod & m : mods_) {
        const int64_t na = (int64_t) o_.r * m.n_in, nb = (int64_t) m.n_out * o_.r;
        adamw_k<<<nb256(na), 256, 0, S.s>>>(m.A, m.dA, m.mA, m.vA, na, lr, o_.weight_decay, b1p, b2p, scale);
        adamw_k<<<nb256(nb), 256, 0, S.s>>>(m.B, m.dB, m.mB, m.vB, nb, lr, o_.weight_decay, b1p, b2p, scale);
    }
    CK(cudaStreamSynchronize(S.s));
    tm.opt += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void tp_train::zero_grad() {
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
    for (mod & m : mods_) {
        CK(cudaMemsetAsync(m.dA, 0, (size_t) o_.r * m.n_in * 4, S.s));
        CK(cudaMemsetAsync(m.dB, 0, (size_t) m.n_out * o_.r * 4, S.s));
    }
    CK(cudaStreamSynchronize(S.s));
}

void tp_train::save_adapter(const std::string & dir) const {
    std::filesystem::create_directories(dir);
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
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
        put("base_model.model." + m.hf + ".lora_A.weight", m.A, o_.r, m.n_in);
        put("base_model.model." + m.hf + ".lora_B.weight", m.B, m.n_out, o_.r);
    }
    j += "}";
    while (j.size() % 8) j += ' ';
    std::ofstream f(dir + "/adapter_model.safetensors", std::ios::binary);
    const uint64_t hl = j.size();
    f.write((const char *) &hl, 8);
    f.write(j.data(), (std::streamsize) j.size());
    std::vector<char> h;
    for (auto & p : parts) {
        h.resize(p.second);
        CK(cudaMemcpy(h.data(), p.first, p.second, cudaMemcpyDeviceToHost));
        f.write(h.data(), (std::streamsize) p.second);
    }
    if (!f) throw std::runtime_error("save_adapter: write failed");
    std::ofstream c(dir + "/adapter_config.json");
    c << "{\n  \"peft_type\": \"LORA\",\n  \"r\": " << o_.r << ",\n  \"lora_alpha\": " << o_.alpha
      << ",\n  \"use_rslora\": false,\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"inference_mode\": true,\n"
         "  \"init_lora_weights\": true,\n  \"target_modules\": [\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"],\n"
         "  \"layers_to_transform\": [" << M_.L_ - 2 << ", " << M_.L_ - 1 << "]\n}\n";
}

void tp_train::dump(const std::string & dir, const std::vector<float> & x0, const std::vector<int32_t> & labels, double loss, bool head) {
    std::filesystem::create_directories(dir);
    rank_state & S = M_.rk_[0];
    CK(cudaSetDevice(S.dev));
    const int L = M_.L_;
    auto get = [&](const std::string & n, const float * d, size_t floats) {
        std::vector<float> h(floats);
        CK(cudaMemcpy(h.data(), d, floats * 4, cudaMemcpyDeviceToHost));
        write_file(dir + "/" + n + ".f32", h.data(), floats * 4);
    };
    std::ofstream j(dir + "/meta.json");
    j << "{\"E\":" << M_.E_ << ",\"FF\":" << M_.FF_ << ",\"H\":" << M_.H_ << ",\"HKV\":" << M_.HKV_ << ",\"HD\":" << M_.HD_ << ",\"NROT\":" << M_.NROT_
      << ",\"VOCAB\":" << M_.VOCAB_ << ",\"rope_base\":" << M_.rope_base_ << ",\"eps\":" << M_.eps_ << ",\"r\":" << o_.r << ",\"alpha\":" << o_.alpha
      << ",\"T\":" << x0.size() / M_.E_ << ",\"loss\":" << loss << "}\n";
    for (const mod & m : mods_) {
        get(m.name + ".W", m.W, (size_t) m.n_in * m.n_out);
        get(m.name + ".A", m.A, (size_t) o_.r * m.n_in);
        get(m.name + ".B", m.B, (size_t) m.n_out * o_.r);
        get(m.name + ".dA", m.dA, (size_t) o_.r * m.n_in);
        get(m.name + ".dB", m.dB, (size_t) m.n_out * o_.r);
    }
    const size_t TE = x0.size(), Tn = TE / M_.E_, TFn = Tn * M_.FF_;
    for (auto & p : std::vector<std::pair<const char *, const float *>>{{"a.x1", x1_}, {"a.x2", x2_}, {"a.x3", x3_}, {"a.cur0", cur0_}, {"a.cur1", cur1_},
                                                                        {"a.cur2", cur2_}, {"a.xb3", xb3_}, {"a.xb2", xb2_}, {"a.xb1", xb1_}})
        get(p.first, p.second, TE);
    get("a.a0", a0_, TFn);
    get("a.qr", qr_, Tn * M_.H_ * M_.HD_); get("a.kr", kr_, Tn * M_.HKV_ * M_.HD_); get("a.v", v_, Tn * M_.HKV_ * M_.HD_);
    get("a.b", b_, Tn * M_.H_ * M_.HD_);
    get("n.l63.attn", S.f[bn(L - 1, "attn_norm.weight")], M_.E_);
    get("n.l63.q", S.f[bn(L - 1, "attn_q_norm.weight")], M_.HD_);
    get("n.l63.k", S.f[bn(L - 1, "attn_k_norm.weight")], M_.HD_);
    get("n.l62.post", S.f[bn(L - 2, "post_attention_norm.weight")], M_.E_);
    get("n.l63.post", S.f[bn(L - 1, "post_attention_norm.weight")], M_.E_);
    get("n.out", S.f["output_norm.weight"], M_.E_);
    write_file(dir + "/x0.f32", x0.data(), x0.size() * 4);
    write_file(dir + "/labels.i32", labels.data(), labels.size() * 4);
    if (head) {   // the f16-rounded rows the head step used, vocab order
        std::ofstream f(dir + "/head.f32", std::ios::binary);
        for (size_t r = 0; r < M_.rk_.size(); ++r) {
            rank_state & Q = M_.rk_[r];
            head_rank & H = hr_[r];
            const fast::packed_weight & pk = Q.w["output.weight"].pk;
            CK(cudaSetDevice(Q.dev));
            std::vector<float> h((size_t) HEAD_TILE * M_.E_);
            for (int64_t r0 = 0; r0 < pk.n_out; r0 += HEAD_TILE) {
                const int64_t nr = std::min(HEAD_TILE, pk.n_out - r0), n = nr * M_.E_;
                fast::packed_to_f16(pk, r0, nr, H.w16, Q.s);
                widen_k<<<nb256(n), 256, 0, Q.s>>>(H.w16, H.w32, n);
                CK(cudaStreamSynchronize(Q.s));
                CK(cudaMemcpy(h.data(), H.w32, (size_t) n * 4, cudaMemcpyDeviceToHost));
                f.write((const char *) h.data(), n * 4);
            }
        }
    }
    CK(cudaSetDevice(S.dev));
}

} // namespace p100e
