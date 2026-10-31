// Inkling 2 Mini MTP draft head (the checkpoint's mtp.safetensors, "DSpark") on top of ink_model.
// Math and sources: Reference: tools/ink_mtp_ref.py (fp64 numpy).
// Verify / rollback driver: src/ink_spec.h.
//
// The draft reads 4 target features per committed position (taps): the residual-stream input of execution visits 5, 23
// and 41 (slots 5, 29, 47) and the final-norm output (input of the LM head). Each of its 3 dense layers mixes the taps
// (softmax(fuse_weight) weights, RMSNorm) into a context row and keeps that row's K/V (k_proj_ctx / v_proj_ctx, RoPE).
// A draft at anchor position p runs one bidirectional block [anchor, mask x7] at positions p..p+7 over the context
// rows < p (local layers 0 and 2: the last 1024 of them), then the rnn_hidden Markov head turns the mask rows into
// greedy draft tokens for positions p+1.., each step conditioned on the previous token.
//
// Placement: everything of the draft lives on device `dev` (the server uses GPU 1, which has the free memory; GPU 0
// holds the target's dense weights and KV). The taps are copied there by the target's tap hook; with dev != 0 the
// draft keeps its own copy of the LM head. Context rows are kept for positions < ctx_limit() only (the block attention
// keeps its scores in shared memory); draft() past that position is refused (can_draft()).
//
// Fast path (default): the head is folded (vLLM `fold`): logits_i = W_head (h_i + b_ho) + (W_head hidden_out) lat_i,
// the first term for all mask rows in one batched head matvec, the second a [vocab][256] BF16 matvec per step; argmax
// and the Markov token gather run on the device (no host round trip per step). keep_logits (the gate-(a) dump of
// run_cli) uses the exact unfolded head instead: softcap(W_head (h_i + hidden_out lat_i + b_ho)).
#pragma once

#include "ink_model.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace p100e {

struct ink_mtp_layer {
    fast::packed_weight wq, wk, wv, wo, wkc, wvc, gate, up, down;
    float *in_norm = nullptr, *post_norm = nullptr, *ctx_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
          *kc_norm = nullptr;
    float *kc = nullptr, *vc = nullptr;   // context K (normed + RoPE) and V, [ctx_limit][1024], position j in row j
    bool local = false;
};

struct ink_mtp_draft {
    int pos = 0, anchor = 0;
    std::vector<int> tokens;                  // draft tokens for positions pos+1..
    std::vector<std::vector<float>> logits;   // [step][n_vocab_unpadded] softcapped (keep_logits only)
    std::vector<std::vector<std::pair<int, float>>> top5;   // [step] (id, logprob) (keep_logits only)
    std::vector<float> ptop;                  // [step] the draft distribution's top-token probability (fast path)
};

class ink_mtp {
public:
    // Loads mtp.safetensors (BF16) onto device dev and installs the target's tap hook (before its first forward).
    ink_mtp(const std::string & safetensors, ink_model & target, int n_ctx, int dev = 0);
    ~ink_mtp();

    // After target.forward(tokens at p..p+T'-1): store the context rows of positions pos0..pos0+T-1 from the taps of
    // that forward's rows row0..row0+T-1 (pos0 must equal committed()).
    void commit(int pos0, int T, int row0 = 0);
    // forget the context rows >= pos (prompt cache rewinds; rows below pos are never overwritten later)
    void rewind(int pos) { if (pos < committed_) committed_ = pos; }
    int committed() const { return committed_; }
    // context rows [a, b) <-> host (the server's conversation store); rows >= ctx_limit() are not kept and
    // are skipped. Host: layer l K block at host + (2l) * ld * 1024, V at (2l + 1) * ld * 1024, f_rnn at host +
    // 2 * n_layers * ld * 1024 ([ld][E]); row r at (r - row0) inside each. Synchronous. set_committed(pos) after
    // putting rows [0, pos) back (the caller's state is at pos).
    size_t ctx_rows_floats(int ld) const;
    void ctx_rows_copy(int a, int b, float * host, int row0, int ld, bool to_host);
    void set_committed(int pos) { committed_ = pos; }
    int ctx_limit() const { return ctx_lim_; }
    bool can_draft(int pos, int n) const { return pos >= 1 && pos <= committed_ && pos <= ctx_lim_ && n >= 1 && n <= 7; }
    // Draft n (<= 7) tokens after anchor at position pos; uses the context rows < pos (all must be committed).
    ink_mtp_draft draft(int anchor, int pos, int n = 7, bool keep_logits = false);
    // Host copy of the 4 taps of the committed rows [0, n_committed) : [pos][4][E] (keep_features only)
    const std::vector<float> & features() const { return feat_h_; }
    bool keep_features = false;
    double ms_draft = 0, ms_commit = 0;   // host wall time spent in draft() / commit()
    long n_drafts = 0;

    // p100e-ink-run --mtp hook: after the prompt prefill, print drafts + top-5 (anchors from `from`, or the greedy
    // next token after the prompt when from < 0) and optionally write the gate file for tools/ink_mtp_ref.py.
    static int run_cli(ink_model & m, const std::string & safetensors, const std::vector<int32_t> & toks, int from,
                       const std::string & out_path, int out_max, int n_ctx);

private:
    void embed(int token, float * dst);
    void mv(const fast::packed_weight & w, const float * x, float * y, int T);
    ink_model & m_;
    int dev_ = 0;
    cudaStream_t s_ = nullptr;
    void * scr_ = nullptr;
    int E_ = 2304, n_ctx_ = 0, ctx_lim_ = 0, committed_ = 0, rank_ = 256, n_vocab_ = 0, n_vocab_unpadded_ = 0;
    std::vector<ink_mtp_layer> L_;
    float alpha_[4][4] = {};
    float *mask_ = nullptr, *norm_ = nullptr, *mk_norm_ = nullptr, *rnn_b_ = nullptr, *ho_b_ = nullptr, *tok_norm_ = nullptr;
    // inkling2-mtp2: the reduced draft vocabulary (nsub_ ids, 0 = full): head / fold rows of those ids, the id table
    int nsub_ = 0; int32_t * ids_ = nullptr; fast::packed_weight head_sub_, fold_sub_;
    float * ptop_ = nullptr, * apart_ = nullptr;   // draft top probabilities [8]; split-K attention partials
    fast::packed_weight rnn_, ho_, head_, fold_;   // head_: the target's head (dev 0) or a copy on dev; fold_ [vocab][256]
    uint16_t * w1_ = nullptr;               // markov_w1 [n_vocab][rank] BF16 on the device
    float *stage_ = nullptr;                // taps of the last forward, [4][max_t][E] on dev
    float *frnn_ = nullptr;                 // f_rnn row per committed position, [ctx_limit][E]
    std::vector<float> feat_h_;             // [committed][4][E]
    int max_t_ = 0;
    // scratch
    float *x_ = nullptr, *res_ = nullptr, *xn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *o_ = nullptr, *g_ = nullptr, *u_ = nullptr, *mixc_ = nullptr, *hid_ = nullptr, *rin_ = nullptr, *raw_ = nullptr,
          *state_ = nullptr, *lat_ = nullptr, *z_ = nullptr, *lg_ = nullptr, *base_ = nullptr, *amv_ = nullptr;
    int32_t *pos_ = nullptr, *tok_ = nullptr, *ami_ = nullptr;
    std::vector<void *> allocs_;
    std::vector<char> st_map_;   // safetensors file contents
};

} // namespace p100e
