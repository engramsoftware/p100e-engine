// Inkling 2 Mini speculative decoding: draft k tokens with the MTP head (src/ink_mtp.h), verify them in one target
// forward of T = k + 1 rows, keep the rows the caller accepts, roll the rest back.
// Design:; results:
//
// The caller drives it one token at a time, exactly like plain decoding (so any sampler, grammar or stop rule runs
// unchanged and sees every token):
//     tok = sample(logits());  ...  decode(tok);  tok = sample(logits()); ...
// decode(tok) feeds tok at position n_fed(). When tok equals the draft the last verify already ran at that position,
// nothing runs on the GPU: the verify's logits row for it becomes logits(). Otherwise (the first token, a rejected
// draft, or every draft used up) the rows of the last verify past the accepted ones are rolled back, the MTP head
// drafts k tokens after tok and one forward [tok, d1..dk] verifies them.
//
// Because each logits row of a verify is the target's distribution given the real prefix (causal attention and conv),
// the caller samples every token from the same distribution as without MTP, at any temperature; drafts only decide
// how many rows were computed ahead (greedy-match acceptance, no speculative sampling correction is needed).
//
// Rollback (state of the target after "rows 0..i-1 of the verify accepted"):
//   - conv_state of all visits: snapshot before the verify, the conv input rows of the verify captured through
//     ink_model::conv_tap, then new state = the last 3 of [snapshot; accepted input rows] (one kernel);
//   - global KV rows past the accepted ones: left as they are (never read before being rewritten);
//   - SWA ring rows: the ring has n_swa + 8 rows, so an 8-row verify never overwrites a key still in a window;
//   - MTP context rows: only the accepted rows are committed (ink_mtp::commit(p, i));
//   - everything else in a forward (loop bank, blocks, messages) is rebuilt per forward.
// settle() applies the pending rollback now (before save_state(), a prompt-cache decision, or a new prompt feed).
//
// Verify batches never straddle the target's long-mode threshold (positions below lc_thr run short-mode attention, the
// rest long-mode; a T = 1 decode makes that split per token, so a batch must too for identical results).
#pragma once

#include "ink_mtp.h"

#include <cstdint>
#include <vector>

namespace p100e {

struct ink_spec_stats {
    long steps = 0;                 // verify forwards (incl. T = 1 steps without a draft)
    long drafted = 0;               // draft tokens verified
    long accepted = 0;              // draft tokens accepted
    long cut = 0;                   // verifies shortened by the confidence cut
    long hit[8] = {}, tried[8] = {};   // per draft depth (1-based): accepted / reached
    double ms_fwd = 0, ms_draft = 0, ms_roll = 0;
};

class ink_spec {
public:
    // k drafts per verify (1..7). The model must have been created with max_t >= k + 1.
    ink_spec(ink_model & m, ink_mtp & mtp, int k);
    ~ink_spec();

    // The state holds n rows (prompt fed, mtp committed to n) and `logits` is the next-token row (ink_model::logits()
    // after the last prompt forward). Drops any pending verify (call settle() first if its rows are to be kept).
    void start(int n, const std::vector<float> & logits);
    // feed tok at position n_fed(); afterwards logits() is the row after it
    void decode(int32_t tok);
    // roll back the speculative rows now (state == n_fed() rows)
    void settle();

    int n_fed() const { return fed_; }
    const std::vector<float> & logits() const { return logits_; }
    const ink_spec_stats & stats() const { return st_; }
    int k() const { return k_; }

    // tests: replace the drafts (oracle tokens for the positions after the anchor), or force the draft at depth
    // force_reject (1-based) to be wrong
    std::vector<int32_t> oracle;    // oracle[p] = the token at position p (used when non-empty and long enough)
    int force_reject = 0;
    float pmin = 0.0f;              // draft confidence cut (0 = off; env INK_MTP_PMIN)

private:
    void rollback(int i);          // keep rows 0..i-1 of the pending verify
    ink_model & m_;
    ink_mtp & mtp_;
    int k_ = 3, fed_ = 0;
    // auto k (constructor k = 0): acceptance per depth, verify cost per T and draft cost per k (ms, running averages)
    bool autok_ = false; int plain_ = 0, nT_[9] = {};
    double acc_[8] = {0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7}, cost_[9] = {}, dcost_[8] = {};
    int pick_k();
    std::vector<float> logits_;
    // pending verify: batch_ at positions p_.., rows [0, idx_) accepted so far
    bool pend_ = false;
    int p_ = 0, idx_ = 0;
    std::vector<int32_t> batch_;
    // device buffers (GPU 0): conv snapshot [slots][nch * 3], conv input window [slots][8][nch], conv_state pointers
    float * snap_ = nullptr, * win_ = nullptr; bool own_win_ = false;
    float ** cs_ = nullptr;
    int nslot_ = 0, nch_ = 0, KD_ = 0, E_ = 0, wT_ = 0;
    ink_spec_stats st_;
};

} // namespace p100e
