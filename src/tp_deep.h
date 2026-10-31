// LoRA training through the whole model: the 256
// modules Unsloth trains, q/k/v/o on the attention layers and gate/up/down on all of them, plus in_proj_qkv, in_proj_z and
// out_proj on the delta-net layers (opts::mixer, 400 in all on the 27B). Nothing can be cached once
// every layer trains, so a step is:
//   forward: all layers on the GPUs, f32 row tiles of the resident packed weights (fast::packed_to_f16 + cuBLAS), LoRA
//            terms added, the residual rows entering each block and each FFN saved in host RAM
//   head:    loss + LM head transpose (as tp_train)
//   backward: layer by layer from the last: one layer is recomputed from its saved rows, then reversed. Attention: the
//            [T][T] formula sheet of tools/train/ref_tail.py per rank. Delta net: tools/train/ref_gdn.py, the state
//            saved every 64 tokens in the recompute, one chunk replayed and reversed token by token.
// Tensor parallel as tp_model: a rank holds its slices, LoRA follows them (output-split weights: a slice of B, input-split
// weights: a slice of A); the partials are summed through the host. Value head h uses key head h % HK, as the engine.
#pragma once

#include "tp_model.h"

#include <random>
#include <string>
#include <vector>

namespace p100e {

class tp_deep {
public:
    struct opts {
        int r = 16;
        float alpha = 16.0f;
        int max_t = 2048;
        float lr = 2e-4f, weight_decay = 0.01f;
        uint32_t seed = 12345;
        bool mixer = true;        // LoRA on the delta-net projections too
        int first_layer = 0;      // train layers [first_layer, L) only; the frozen layers' output comes from trunk_x / a cache
        bool no_tail = false;     // trunk_x only: nothing of the training is allocated
    };
    struct times { double fwd = 0, head = 0, bwd = 0, sum = 0, opt = 0, keep = 0, gdn = 0; };
    tp_deep(tp_model & m, const opts & o);

    // x0: the residual entering layer first_layer [T][E] (first_layer > 0)
    double step(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const float * x0 = nullptr);   // adds to the accumulators
    std::vector<float> trunk_x(const std::vector<int32_t> & tokens);   // the frozen layers through the prefill pipeline
    double eval(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const float * x0 = nullptr);   // forward + loss only
    void opt_step(float lr, float scale);
    void zero_grad();
    // real-model gradient gate: a central difference along a direction in one module per chosen layer against the
    // gradient's prediction; returns the worst relative error
    double fd_check(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const std::vector<int> & layers, double h, const float * x0 = nullptr);
    void save_adapter(const std::string & dir) const;
    void dump(const std::string & dir, const std::vector<int32_t> & labels, double loss);    // one rank only
    int n_mods() const { return (int) mods_.size(); }
    times tm;

private:
    // this rank's part of a module: the columns of A and rows of B it holds, as ranges of the whole matrix (delta-net
    // projections take several ranges, in the order tp_model loads them); an, bn = their totals
    using rng = std::vector<std::pair<int64_t, int64_t>>;
    struct piece { float * A = nullptr, * B = nullptr, * dA = nullptr, * dB = nullptr; rng ar, br; int64_t an = 0, bn = 0; };
    struct mod {
        std::string name, hf, w;     // short name, HF module path, tensor name
        int il = 0, slot = 0;
        int64_t n_in = 0, n_out = 0;
        std::vector<piece> p;        // per rank
        std::vector<float> A, B, dA, dB, mA, vA, mB, vB;   // host, whole
    };
    struct rbuf {
        float *x, *cur, *y, *tb, *cb, *xb, *g, *u, *a, *ab, *qg, *qgb, *q0, *gate, *qr, *b, *bg, *bgb, *bb, *qb, *k0, *kr, *v, *kb, *kb2, *vb, *P, *cc;
        float *so, *o, *y0, *y0b, *hq, *hk, *hqn, *hkn, *hv, *zz, *zb, *aa, *ba, *e, *beta, *gout, *nn, *nb, *oub, *qbh, *kbh, *vbh, *bth, *ebh, *qbn, *kbn, *ab2, *bb2, *ss, *gq, *gk;
        float *St, *Sck, *Sall, *Sb, *rtmp, *tmp[8], *conv_s;
        half * w16; float * w32;
        int32_t * pos, * neg;
        float * hl, * hh, * hg, * rv; double * rd; int * li;
        float * peer; void * gs; size_t gs_bytes;
        float * wc = nullptr;                   // ONCE: f32 rows of the block being reversed
        size_t wc_used = 0;
        std::vector<std::pair<const void *, float *>> wc_map;
    };
    float * alloc(size_t floats);
    const dev_weight & wt(int r, const std::string & name) const;
    void prod(int r, const dev_weight & w, const float * x, float * y, int T);
    void tprod(int r, const dev_weight & w, const float * yb, float * xb, int T, bool add);
    void lin(int r, mod & m, const float * x, float * y, int T, bool tmp_only = false);
    void lin_rev(int r, mod & m, const float * x, const float * yb, float * xb, int T);
    void ffn_fwd(int r, int il, int T, bool rec = false);   // rb.cur -> rb.y; rec: a backward recompute (skip_ drops the last product)
    void ffn_rev(int r, int il, int T);        // rb.xb (output cotangent) -> rb.cb2 in rb.tb
    void attn_fwd(int r, int il, int T, bool rec = false);
    void attn_rev(int r, int il, int T);
    void gdn_prep(int r, int il, int T);       // rb.cur -> so, q / k / v, gates, z
    void gdn_fwd(int r, int il, int T, bool ck, bool rec = false, bool have = false);   // have: state and output restored, no scan
    void gdn_rev(int r, int il, int T);
    void forward(const std::vector<int32_t> & tokens, const float * x0);
    double head_step(const std::vector<int32_t> & labels, int T, bool grad);
    void backward(int T);
    void sum_ranks(float * rbuf::*src, float * rbuf::*dst, int64_t n, bool add_to_dst);
    void push_lora();
    mod * find(int il, const char * s);
    tp_model & M_;
    opts o_;
    std::vector<mod> mods_;
    std::vector<rbuf> rb_;
    std::vector<int> layer_mods_;      // first module index per layer
    std::vector<std::vector<float>> xin_, xmid_;
    std::vector<float> host_, host2_, xfinal_;
    float s_ = 1.0f;
    int adam_t_ = 0, RT_ = 1024;
    // speed switches, each measured on its own (P100E_DEEP_*)
    bool fold_ = false;   // FOLD: forward products through the prefill's fold GEMM (f16 inputs) instead of f32 cuBLAS
    bool p2p_ = false;    // P2P: partials GPU to GPU instead of through the host
    bool skip_ = false;   // SKIP: the backward recompute drops each block's last product, its result is not read
    bool keep_ = false;   // KEEP: FFN activations saved in host RAM by the forward, no FFN recompute
    bool once_ = false;   // ONCE: a weight is unpacked once per block in the backward (recompute + reverse), then reused
    bool gck_ = false;    // GCK: the forward saves each delta-net layer's output and chunk states in host RAM, no full scan in the backward
    bool prof_ = false;   // PROF: sync around the delta-net kernels for a time split (slower)
    size_t wc_bytes_ = 0;
    bool wc_on_ = false;
    void wc_reset();
    const float * wc_get(int r, const dev_weight & w);
    std::vector<std::vector<float>> gkept_;  // [il * R + r]
    int first_ = 0;
    std::vector<std::vector<float>> kept_;   // [il * R + r]
    std::mt19937 rng_;
    static constexpr int HEAD_ROWS = 128, CHUNK = 64;
};

} // namespace p100e
