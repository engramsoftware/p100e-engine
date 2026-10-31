// LoRA training on the served weights: layer L-2's FFN
// and layer L-1's attention + FFN, 10 modules, the last delta-net layer's mixer and everything above it frozen.
//
// Each sample: tp_model runs layers [0, L-2) through the prefill pipeline, then the mixer of layer L-2 (tail_x), which
// gives the residual x0 [T][E] entering that layer's FFN. x0 does not depend on the LoRA, so tail_step's forward +
// backward start there and nothing above needs stored activations or a delta-net backward.
//
// The tail is the formula sheet tools/train/ref_tail.py (same names, same order), f32, on device rank 0 except the LM head:
//  - tail weights dequantized once to f32 on rank 0 (the exact Q6_K values)
//  - LM head: each rank's own vocab slice, row tiles unpacked per use (fast::packed_to_f16, so f16-rounded weights, the
//    values the prefill's head uses too), forward and transpose through cuBLAS f32
//  - attention over the whole sample [T][T] per head, no KV cache (a sample starts at position 0)
#pragma once

#include "tp_model.h"

#include <random>
#include <string>
#include <vector>

namespace p100e {

class tp_train {
public:
    struct opts {
        int r = 16;
        float alpha = 16.0f;
        int max_t = 2048;
        float lr = 2e-4f, weight_decay = 0.01f;
        uint32_t seed = 12345;
        bool no_tail = false;     // tail_x only (the trunk pass that caches x0): nothing of the tail is allocated
    };
    struct times { double trunk = 0, tail = 0, head = 0, backward = 0, opt = 0; };

    tp_train(tp_model & m, const opts & o);
    ~tp_train();

    // tokens through the frozen part; returns x0 rows [T][E] (host)
    std::vector<float> tail_x(const std::vector<int32_t> & tokens);
    // labels[t] = the token row t must predict, or -100. Adds this sample's gradients to the accumulators; returns the
    // mean cross entropy over the labelled rows
    double tail_step(const std::vector<float> & x0, const std::vector<int32_t> & labels);
    void opt_step(float lr, float scale);     // AdamW on the accumulated gradients * scale, then zero them
    void zero_grad();
    void save_adapter(const std::string & dir) const;   // PEFT layout: adapter_model.safetensors, adapter_config.json
    // every module's W, A, B, dA, dB + norms + x0 + labels as raw f32 files in dir (tools/train/compare_dump.py)
    void dump(const std::string & dir, const std::vector<float> & x0, const std::vector<int32_t> & labels, double loss, bool head);
    times tm;

private:
    struct mod {
        std::string name, hf;
        int64_t n_in = 0, n_out = 0;
        float * W = nullptr, * A = nullptr, * B = nullptr, * dA = nullptr, * dB = nullptr, * tmp = nullptr;
        float * mA = nullptr, * vA = nullptr, * mB = nullptr, * vB = nullptr;
    };
    void lin(mod & m, const float * x, float * y, int T);
    void lin_rev(mod & m, const float * x, const float * yb, float * xb, int T);   // xb = cotangent of x (overwritten)
    void ffn_fwd(mod * M, const float * cur, float * g, float * u, float * a, float * y, int T);
    void ffn_rev(mod * M, const float * cur, const float * g, const float * u, const float * a, const float * yb, float * curb, int T);
    void attn_fwd(const float * cur, float * y, int T);
    void attn_rev(const float * cur, const float * yb, float * curb, int T);
    double head_step(const float * x3, float * x3b, const std::vector<int32_t> & labels, int T);
    float * alloc(size_t floats);
    tp_model & M_;
    opts o_;
    std::vector<mod> mods_;     // MODS order of ref_tail.py
    std::vector<void *> own_;
    float s_ = 1.0f;            // alpha / r
    int adam_t_ = 0;
    std::mt19937 rng_;
    // tail activations and cotangents on rank 0
    float * x0_ = nullptr, * x1_, * x2_, * x3_, * cur0_, * cur1_, * cur2_, * g0_, * u0_, * a0_, * g1_, * u1_, * a1_;
    float * y_, * ab_, * tb_, * cb_, * rtmp_;
    float * qg_, * q0_, * gate_, * qr_, * k0_, * kr_, * v_, * b_, * bg_, * P_, * cc_, * qb_, * kb_, * vb_, * bgb_, * qgb_, * bb_;
    float * h_ = nullptr, * hb_ = nullptr, * xb3_, * xb2_, * xb1_, * curb_, * kb2_;
    int32_t * pos_ = nullptr, * neg_ = nullptr;
    // LM head scratch per rank
    struct head_rank { half * w16 = nullptr; float * w32 = nullptr, * l = nullptr, * h = nullptr, * g = nullptr, * rv = nullptr; double * rd = nullptr; int * li = nullptr; };
    std::vector<head_rank> hr_;
    static constexpr int HEAD_ROWS = 128;
    static constexpr int64_t HEAD_TILE = 2048;
};

} // namespace p100e
