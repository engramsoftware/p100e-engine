// Clean-room DFlash2 parallel block-diffusion speculative drafter for Qwen4 (fn_model).
// Loads HuggingFace SafeTensors + config.json (e.g. RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0).
// Quantizes dense layers to Q8_0 (or Q4_0) and uses p100e's fast sm_60 GEMV kernels (T = 1..8).
// Keeps the large rank-256 candidate selector codebooks in host RAM (0 MiB VRAM) and runs the
// 7-step walk on CPU (~50 us).
#pragma once

#include "fast/matvec.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace p100e {

// dst [T][E] = mean over the HC residual streams of res [T][HC][E] (the DFlash2 tap of a hyper-connection target:
// a completed layer's output averaged over its streams)
void df2_hc_mean(const float * res, float * dst, int T, int E, int HC, cudaStream_t s);

class fn_dflash2 {
public:
    static constexpr int BLOCK_SIZE = 8;      // anchor + 7 mask tokens
    static constexpr int N_DRAFTS   = 7;      // BLOCK_SIZE - 1
    static constexpr int RING_CAP   = 2064;   // > sliding_window (2048)
    static constexpr int TOP_K      = 16;

    fn_dflash2() = default;
    ~fn_dflash2();
    fn_dflash2(const fn_dflash2 &) = delete;
    fn_dflash2 & operator=(const fn_dflash2 &) = delete;

    // Load config.json + model.safetensors from `dir` onto GPU `dev`.
    // quant_q4: false = Q8_0 (~272 MiB VRAM), true = Q4_0 (~140 MiB VRAM).
    void load(const std::string & dir, int dev, bool quant_q4 = false);
    bool loaded() const { return loaded_; }

    // 0-based Qwen4 trunk layer indices whose block-input (hc_mixed of target_layer_ids[k] + 1) is tapped.
    const std::vector<int> & tap_layers() const { return tap_layers_; }
    const std::vector<int> & target_layer_ids() const { return target_layer_ids_; }
    int mask_token_id() const { return mask_token_id_; }
    int hidden_size() const { return H_; }
    int vocab_size() const { return V_; }
    int n_layers() const { return L_; }
    int n_taps() const { return (int) target_layer_ids_.size(); }
    int block_size() const { return block_size_; }
    int sliding_window() const { return window_; }
    size_t vram_bytes() const { return vram_bytes_; }

    void reset();
    void set_ring_hi(int pos) { ring_hi_ = pos; }
    int ring_hi() const { return ring_hi_; }

    // Push `n` committed context rows starting at position `pos0`.
    // `tap_planes[k]` points to device [>= n][H] f32 for tap k = 0..n_taps()-1.
    void push_context_planes(const float * const * tap_planes, int pos0, int n, cudaStream_t s);

    // Push `n` committed context rows from a single concatenated device buffer [n][n_taps * H] f32.
    void push_context_concat(const float * taps_concat_d, int pos0, int n, cudaStream_t s);

    // Run 8-row block forward + LM head top-16 + rank-256 selector walk.
    // `embed_blk_d`: device [8][H] f32 = [embed(anchor_tok), embed(mask_token) x 7].
    // `lm_head`: target model's packed LM head on `dev` (full vocab or subset head).
    // `head_vocab`: nullptr for full vocab (0..V-1), else host pointer to `lm_head.n_out` token ids.
    // `logits_d`: device [7][lm_head.n_out] f32 buffer (reused from caller's S.logits).
    // `mv_scratch_d`: device scratch >= fast::matvec_scratch_bytes(max_in, 8).
    void draft(int32_t anchor_tok, int pos0, const float * embed_blk_d,
               const fast::packed_weight & lm_head, const int32_t * head_vocab,
               float * logits_d, void * mv_scratch_d,
               int32_t out_tok[N_DRAFTS], float out_prob[N_DRAFTS], cudaStream_t s);

    // Parity test helpers
    std::vector<float> debug_forward_block(int pos0, const float * embed_blk_d, cudaStream_t s);
    void select_walk_host(int32_t anchor_tok, const float * hp_host,
                          const int32_t * top_ids, const float * top_vals,
                          int32_t out_tok[N_DRAFTS], float out_prob[N_DRAFTS]) const;

private:
    struct qweight {
        fast::packed_weight pk;
        void * d = nullptr;
        size_t bytes = 0;
    };
    struct layer_w {
        float * input_ln = nullptr;
        float * post_ln = nullptr;
        float * attn_conv_base = nullptr; // [2][2][H] f32
        qweight attn_conv_proj;           // [2*TAPS*G, H]
        qweight q_proj, k_proj, v_proj, o_proj;
        float * q_norm = nullptr;         // [HD]
        float * k_norm = nullptr;         // [HD]
        float * mlp_conv_base = nullptr;  // [2][2][H] f32
        qweight mlp_conv_proj;            // [2*TAPS*G, H]
        qweight gate_proj, up_proj, down_proj;
    };

    void run_block_backbone(int pos0, const float * embed_blk_d, cudaStream_t s);
    void free_all();

    bool loaded_ = false;
    int dev_ = 0;
    int H_ = 2048;
    int FF_ = 6144;
    int L_ = 5;
    int NH_ = 16;
    int NKV_ = 2;
    int HD_ = 128;
    int V_ = 248320;
    int window_ = 2048;
    int block_size_ = 8;
    int conv_k_ = 2;
    int conv_gs_ = 16;
    int conv_g_ = 128;
    int sel_rank_ = 256;
    int sel_topk_ = 16;
    int mask_token_id_ = 248077;
    bool is_causal_ = true;
    float eps_ = 1e-6f;
    float rope_theta_ = 10000000.0f;
    float out_mult_ = 1.0f;
    std::vector<int> target_layer_ids_;
    std::vector<int> tap_layers_;
    size_t vram_bytes_ = 0;
    int ring_hi_ = 0;

    // Weights on GPU
    qweight fc_;                          // [H, n_taps * H]
    float * hidden_norm_ = nullptr;       // [H]
    float * final_norm_ = nullptr;        // [H]
    qweight sel_hidden_proj_;             // [sel_rank, H]
    std::vector<layer_w> lw_;

    // Selector codebooks in host RAM (BF16: [V, sel_rank] each, 0 MiB VRAM)
    std::vector<uint16_t> pred_cb_;
    std::vector<uint16_t> succ_cb_;

    // KV ring buffers on GPU: [L][RING_CAP][NKV][HD] fp16
    std::vector<__half *> kring_, vring_;
    int32_t * ring_pos_ = nullptr;        // [RING_CAP]

    // Scratch buffers on GPU
    float * d_taps_cat_ = nullptr;        // [8][n_taps * H]
    float * d_fcy_ = nullptr;             // [8][H]
    float * d_kc_ = nullptr;              // [8][NKV * HD]
    float * d_vc_ = nullptr;              // [8][NKV * HD]
    float * d_h_ = nullptr;               // [8][H]
    float * d_xn_ = nullptr;              // [8][H]
    float * d_xc_ = nullptr;              // [8][H]
    float * d_dyn_ = nullptr;             // [8][2 * 2 * conv_g]
    float * d_q_ = nullptr;               // [8][NH * HD]
    float * d_k_ = nullptr;               // [8][NKV * HD]
    float * d_v_ = nullptr;               // [8][NKV * HD]
    float * d_ao_ = nullptr;              // [8][NH * HD]
    float * d_o_ = nullptr;               // [8][H]
    float * d_gate_ = nullptr;            // [8][FF]
    float * d_up_ = nullptr;              // [8][FF]
    float * d_down_ = nullptr;            // [8][H]
    float * d_hp_ = nullptr;              // [7][sel_rank]
    int32_t * d_pos_ = nullptr;           // [8]
    int32_t * d_pos0_ = nullptr;          // [1] device scalar pos0 (for CUDA graph replay)
    int32_t * h_pos0_pin_ = nullptr;      // [1] pinned host scalar pos0
    void * d_mv_scr_ = nullptr;           // fast::matvec scratch for 8 rows

    // CUDA graph for draft() (captures backbone + hidden_proj + lm_head + topk16 + D2H)
    cudaGraphExec_t draft_graph_ = nullptr;
    struct draft_graph_key {
        const float * emb = nullptr;
        const void * head_data = nullptr;
        int64_t head_n_out = 0;
        float * logits = nullptr;
        void * mv_scr = nullptr;
        bool operator==(const draft_graph_key & o) const {
            return emb == o.emb && head_data == o.head_data && head_n_out == o.head_n_out &&
                   logits == o.logits && mv_scr == o.mv_scr;
        }
    } draft_gkey_;
    bool graphs_on_ = true;
    bool graphs_failed_ = false;

    // Top-k scratch (device) + pinned host readback
    float * d_tk_cv_ = nullptr;           // [7][max_chunks][TOP_K]
    int32_t * d_tk_ci_ = nullptr;         // [7][max_chunks][TOP_K]
    float * d_tk_v_ = nullptr;            // [7][TOP_K]
    int32_t * d_tk_i_ = nullptr;          // [7][TOP_K]
    int tk_cap_chunks_ = 0;

    float * h_hp_pin_ = nullptr;          // [7][sel_rank]
    float * h_tk_v_pin_ = nullptr;        // [7][TOP_K]
    int32_t * h_tk_i_pin_ = nullptr;      // [7][TOP_K]
};

} // namespace p100e
