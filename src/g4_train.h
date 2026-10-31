// Gemma 4 E4B LoRA training on one GPU (one instance per card for data
// parallel). S4 forward + S5 backward. All activations and gradients f32, weights the resident fp16 of g4_model widened
// to f32 per row tile for cuBLAS (as tp_deep). Norms, softmax, softcap and the loss in f32 (the row sums in f64).
//   forward:  embed (x sqrt(E)), per-layer inputs (PLE), 42 layers, the residual entering each layer kept on the GPU
//             (xin_, for the backward's recompute); layers 22 / 23 keep their normed, roped K and V (the KV hub)
//   head:     final norm, tied head on the labelled rows in 128-row tiles, softcap 30, masked CE (mean over the
//             labelled rows); with grad, the softcapped cotangent through the transposed tied embedding
//   backward: layer by layer from 41 down to the lowest LoRA layer: recompute the layer from xin_[il], keep its
//             intermediates, reverse it. The KV-shared layers 24-41 add their dK / dV into the hub gradients of layer
//             22 / 23, which add their own before reversing their k_norm / rope / v_norm
// LoRA (y = x W^T + s (x A^T) B^T) sits on q / k / v / o / gate / up / down of the chosen layers (k / v only on the
// layers that compute their own KV). dA / dB accumulate on the GPU over step() calls until grads() fetches them.
#pragma once

#include "g4_model.h"

#include <random>
#include <string>
#include <vector>

namespace p100e {

namespace g4g { struct scratch; }   // g4_gemm.cuh (the fold GEMM path, speed S7)

class g4_train {
public:
    struct opts {
        int r = 16;
        float alpha = 16.0f;
        int max_t = 2048;
        uint32_t seed = 12345;
        float embed_scale = 50.596443f;   // sqrt(2560) in f32, as the reference (HF bf16 would use 50.5)
        float b_std = 0.0f;               // initial B ~ N(0, b_std) (0: zeros, as PEFT; nonzero only for gradient checks)
        std::vector<int> lora_layers;     // empty: every layer
        // step / eval: run only the rows the loss can see where nothing else reads them (exact). The layers from
        // cut_from_ up (23-41 on E4B) are followed only by KV-shared layers, so a row's output there reaches no other
        // row: they run on the labelled span [lo, hi] alone, the KV source among them (23) still makes K / V for every
        // row. Rows after hi are dropped everywhere (causal). false: every row, as the public forward() always does
        bool row_cut = true;
        // full-length attention (every query row against the same rows of keys: layers 0-22, and all layers without
        // the cut) through g4_attn (banded sliding / chunked causal, no [H][T][T] scores). false: the per-head [T][T]
        // path of S4 / S5 for every layer (allocates the [H][T][T] buffer)
        bool fast_attn = true;
    };
    struct times { double embed = 0, fwd = 0, head = 0, bwd = 0; };
    struct mod {
        std::string name, hf;        // "q_proj", PEFT path "model.language_model.layers.N.self_attn.q_proj"
        int il = 0, slot = 0;
        const g4_mat * w = nullptr;
        int64_t n_in = 0, n_out = 0;
        float * A = nullptr, * B = nullptr, * dA = nullptr, * dB = nullptr;   // device
        std::vector<float> hA, hB;   // host copies of A [r][in], B [out][r]
    };
    g4_train(g4_model & m, const opts & o);
    ~g4_train();

    void forward(const std::vector<int32_t> & tokens);
    double loss(const std::vector<int32_t> & labels);      // after forward; labels[t] = target of row t or -100
    double step(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels);   // forward + head + backward
    double eval(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels);   // forward + loss
    // the accumulated dA / dB of every module, added into (add) or written over g [2 i] = dA, g [2 i + 1] = dB; then
    // the GPU accumulators are zeroed
    void grads(std::vector<std::vector<float>> & g, bool add);
    void zero_grad();
    // every module's A / B from p [2 i] = A, [2 i + 1] = B (host copies and GPU)
    void set_params(const std::vector<std::vector<float>> & p);
    // central-difference check: per module at the given layers, the loss slope along a direction (half the gradient,
    // half random) and on the entry of largest |g| of A and of B, against the backward's dot product. Worst rel err
    // only: comma list of module names to probe ("q_proj,down_proj"), empty = all
    double fd_check(const std::vector<int32_t> & tokens, const std::vector<int32_t> & labels, const std::vector<int> & layers, double h,
                    const std::string & only = "");
    // debugging / gates (after forward)
    std::vector<float> hidden(int il) const;               // output of layer il (after layer_scalar) [T][E]
    std::vector<float> final_normed() const;               // [T][E]
    std::vector<float> logits_row(int t);                  // softcapped logits of row t [V]
    std::vector<float> embeds() const;                     // h0 [T][E]
    std::vector<float> ple() const;                        // [T][L][P]
    // LoRA weights of a module by HF short name ("q_proj", ...): A [r][in], B [out][r]; false when absent
    bool set_lora(int il, const std::string & name, const std::vector<float> & A, const std::vector<float> & B);
    int n_mods() const { return (int) mods_.size(); }
    const std::vector<mod> & mods() const { return mods_; }
    const opts & options() const { return o_; }
    void set_row_cut(bool on) { o_.row_cut = on; }
    size_t vram_used() const;
    times tm;

private:
    float * alloc(size_t floats);
    void prod(const g4_mat & w, const float * x, float * y, int T);
    void tprod(const g4_mat & w, const float * yb, float * xb, int T, bool add);     // xb (+)= yb W
    void lin(int il, int slot, const g4_mat & w, const float * x, float * y, int T);   // slot: the module's index in the layer, -1 none
    void lin_rev(int il, int slot, const g4_mat & w, const float * x, const float * yb, float * xb, int T, bool add);
    // Row buffers ([T][E]) are indexed by absolute row; a layer runs on rows [r0, r0 + n) against nkv key rows
    // (r0 + n <= nkv; a layer with its own K / V makes them from cur's rows [0, nkv)). Full: r0 = 0, n = nkv = T
    void attn_fwd(int il, int r0, int n, int nkv, float * out);   // cur -> out (o_proj output, rows r0..)
    void attn_rev(int il, int r0, int n, int nkv);                // yb (cotangent of the o_proj output) -> dc (of cur)
    void ffn_fwd(int il, int T, const float * in, float * out);
    void layer_rec(int il, int r0, int n, int nkv);   // recompute layer il from xin_[il], keeping its intermediates
    void layer_rev(int il, int r0, int n, int nkv);   // xb: cotangent of xin_[il + 1] -> of xin_[il]
    void forward_(const std::vector<int32_t> & tokens, const std::vector<int32_t> * labels);
    int lrow0(int il) const { return cut_ && il >= cut_from_ ? lo_ : 0; }    // the rows layer il runs on
    int lrows(int il) const { return cut_ && il >= cut_from_ ? nq_ : T_; }
    void head_logits(int M);           // hh [M][E] -> hl [M][V], softcapped
    double head(const std::vector<int32_t> & labels, bool grad);   // grad: xb = cotangent of xin_[L]
    void backward();
    void push(mod & m);
    mod * find(int il, int slot);
    g4_model & M_;
    opts o_;
    std::vector<mod> mods_;
    std::vector<std::vector<int>> lmod_;   // [il][slot] -> index into mods_ or -1; slots q k v o gate up down
    float s_ = 1.0f;
    int T_ = 0, low_ = 0;                  // low_: the lowest layer with a LoRA module (the backward stops there)
    bool cut_ = false;                     // the last forward ran with the row cut: layers >= cut_from_ on [lo_, lo_ + nq_)
    int cut_from_ = 0, lo_ = 0, nq_ = 0;
    // device buffers
    float * x = nullptr, * cur = nullptr, * y = nullptr, * h0 = nullptr;
    float * q = nullptr, * qn = nullptr, * ob = nullptr, * kv0 = nullptr, * v0 = nullptr, * kn = nullptr, * vn = nullptr, * P = nullptr;
    float * g = nullptr, * u = nullptr, * a = nullptr, * pg = nullptr, * pa = nullptr;
    // backward: the recomputed layer's intermediates and the cotangents
    float * yo = nullptr, * x1 = nullptr, * cur2 = nullptr, * yd = nullptr, * x2 = nullptr, * yp = nullptr;
    float * xb = nullptr, * yb = nullptr, * dc = nullptr;
    float * dob = nullptr, * qb = nullptr, * qb2 = nullptr, * kb = nullptr, * vb = nullptr, * kb2 = nullptr, * cc = nullptr;
    float * ab = nullptr, * dpa = nullptr, * rtmp = nullptr;
    float * ple_ = nullptr, * plc = nullptr;
    float * lse_ = nullptr, * aws_ = nullptr;   // g4_attn: the forward's row log-sum-exp [T][H] and its workspace
    size_t aws_n_ = 0;
    uint16_t * ple16 = nullptr;
    float * w32 = nullptr;
    size_t w32n_ = 0;                      // floats in w32
    g4g::scratch * gs_ = nullptr;          // non-null: dX = dY W (and with fwd_on y = x W^T) on the f16 fold (P100E_G4_GEMM)
    float * tmp[7] = {};
    float * hh = nullptr, * hl = nullptr, * rv = nullptr, * hg = nullptr;
    double * rd = nullptr;
    int * li = nullptr, * ids = nullptr;
    int32_t * pos = nullptr;
    std::vector<float *> xin_;            // [L + 1]: entering layer il; xin_[L] = the final residual
    std::vector<float *> hub_k_, hub_v_;  // [L]: the normed, roped K / V of a KV source layer (nullptr elsewhere)
    std::vector<float *> hub_dk_, hub_dv_;   // [L]: their cotangents, summed over the sharing layers and the source
    std::vector<uint16_t> ple_host_;
    std::vector<void *> allocs_;
    std::mt19937 rng_;
    static constexpr int HEAD_ROWS = 128, RT = 1024;
    static constexpr int QMAX = 256;      // most query rows of the short (cut) attention path; a wider span runs uncut
};

} // namespace p100e
