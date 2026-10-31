// engine_fn: server/engine.h on the Flash-Next model (src/fn_model.h); images through prefill_mm (fn_model::forward_mm).
// Sequences (docs/FN_MULTICHAT.md piece 3): engine_fn_params::n_seq time-sliced slots (fn_model::opts::n_seq): every
// call switches the model to the sequence's slot first (fn_model::use_slot); decode() runs one forward per sequence.
// The step contract follows fn_model::generate_mtp exactly (so a greedy request through the server emits the same ids
// as p100e-fn-run --drafts k):
//   prefill():  forward_n in max_t chunks + mtp_catchup per chunk (the draft block sees every prompt row)
//   decode():   forward_n([sampled, drafts...], T) -> T rows of logits (the trunk verifies every row)
//   keep(q):    rollback(T, q) (delta-net / PLE snapshots; attention KV is positional)
//   draft():    after a prefill: mtp_run({next}, N, READY); after a keep: catch-up over the kept drafts + next with the
//               verify's hn rows (MAIN), then chained SELF drafts; k drafts, or fewer with P100E_FN_MTP_TAU
// seq_keep(n): n = 0 resets the model; n = every fed token is a no-op; any other cut is refused (a recurrent state
// cannot be cut in the middle).
// seq_open_cached(): resumes from the deepest checkpoint inside the prefix shared with any conversation the
// conversation cache keeps (server/fn_conv_cache.h: recurrent state checkpoints + the parked
// conversations' attention rows in host RAM). prompts with images too (image rows keyed by
// vision mm_row_keys); their checkpoints are planned only at image boundaries (never between two image rows), so a
// resume point is never inside an image, and prefill_mm cuts its forwards at the planned checkpoints like prefill.
#include "engine.h"
#include "fn_conv_cache.h"
#include "fn_lookup.h"
#include "fn_model.h"
#include "lend_gate.h"
#include "ram_guard.h"
#include "vram_guard.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>

namespace p100e {

namespace {

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
// P100E_FN_PROMPT_TIME=1: wall time of the conversation-cache restore and of each prompt segment
static bool ptime_on_() { static const bool on = getenv("P100E_FN_PROMPT_TIME") && atoi(getenv("P100E_FN_PROMPT_TIME")) != 0; return on; }

static int32_t argmax_row(const float * l, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (l[i] > l[best]) best = i;
    return best;
}

class engine_fn final : public engine {
public:
    explicit engine_fn(const engine_fn_params & p) : p_(p) {
        if (p.mtp_k < 0 || p.mtp_k > fn_model::MTP_ROWS_MAX - 1) throw std::runtime_error("fn: mtp k must be 0..7");
        const int nseq = std::max(1, p.n_seq);
        if (nseq > 1 && !p.pipe_nodes.empty())
            throw std::runtime_error("fn: several sequences (-np " + std::to_string(nseq) + ") are not supported with the pipeline (--p100e-fn-pipe): run with -np 1");
        if (nseq > 1 && !p.rexp_listen.empty())
            throw std::runtime_error("fn: several sequences (-np " + std::to_string(nseq) + ") are not supported with the remote expert tier (--p100e-fn-rexp): run with -np 1");
        sl_.resize((size_t) nseq);
        // prompt-lookup drafts (server/fn_lookup.h): --p100e-fn-lookup-max N or P100E_FN_LOOKUP=1
        // (N = P100E_FN_LOOKUP_MAX, default 7); P100E_FN_LOOKUP=0 forces them off
        lk_max_ = p.lookup_max;
        if (const char * e = getenv("P100E_FN_LOOKUP")) lk_max_ = atoi(e) == 0 ? 0 : lk_max_ > 0 ? lk_max_ : fn_model::VERIFY_ROWS_MAX - 1;
        if (const char * e = getenv("P100E_FN_LOOKUP_MAX"); e && lk_max_ > 0) lk_max_ = atoi(e);
        lk_max_ = std::max(0, std::min(lk_max_, fn_model::VERIFY_ROWS_MAX - 1));
        if (lk_max_ > 0 && p.mtp_k == 0) {   // the rollback snapshots and the catch-up belong to the MTP build
            fprintf(stderr, "engine_fn: lookup drafts need MTP on (--p100e-mtp >= 1): lookup off\n");
            lk_max_ = 0;
        }
        {
            gguf_file g(p.model_path);
            for (const auto & t : g.tensors) {
                info_.n_params += (uint64_t) t.nelements();
                info_.model_bytes += t.nbytes;
            }
        }
        fn_model::opts o;
        o.n_ctx = p.n_ctx;
        o.max_t = std::max(1, p.max_t);
        o.hot_per_rank = p.hot_per_rank;
        o.mtp = p.mtp_k > 0;
        o.verbose = true;   // load progress + free VRAM per layer in the server log
        o.rank_slots = p.rank_slots;
        o.fixed_after_sizing = p.fixed_placement;
        // Auto slots need the adaptive memory planner at load, even with swaps disabled at runtime.
        if (p.fixed_placement && !o.rank_slots.empty() &&
            std::all_of(o.rank_slots.begin(), o.rank_slots.end(), [](int n) { return n >= 0; })) {
            o.adapt = false;
        }
        o.n_seq = nseq;   // 1: nothing extra allocated (docs/FN_MULTICHAT.md piece 2)
        if (p.layer_limit > 0) { o.layer_limit = p.layer_limit; o.mtp_with_limit = true; }
        if (const char * e = getenv("P100E_FN_LAYERS"); e && atoi(e) > 0) { o.layer_limit = atoi(e); o.mtp_with_limit = true; }   // test only: first N layers
        // verify rows: lookup drafts and MTP chains longer than 3 (--p100e-mtp k up to 7) size the
        // rollback snapshots for the longer of the two (P100E_FN_MTP_ROWS can still ask for more)
        if (lk_max_ > 0 || p.mtp_k > fn_model::MTP_ROWS - 1) o.verify_rows = 1 + std::max(p.mtp_k, lk_max_);
        if (!p.pipe_nodes.empty()) {   // node 1 drives; node 0 is a p100e-fn-run worker
            o.net_nodes = p.pipe_nodes; o.net_node = 1; o.pipe_layers = p.pipe_layers != 0 ? p.pipe_layers : -1;
            o.mtp = true;   // node 0 always keeps the rollback snapshots (agreed at connect)
        }
        // the server's prompt pieces (n_ubatch below) are the largest layer-major prompt; its buffers
        // are taken at load. Reserves per device (the vision encoder) and the auto-slot free target go into the plan.
        // P100E_FN_VRAM_LOCK=0: the per-prompt buffers (A/B tests)
        // ON by default (reserve the maximum up front). P100E_FN_PROMPT_ROWS = the prompt piece size (the
        // server splits longer prompts into pieces of this size, so the buffers never grow): default max_t * 8.
        const bool lock_on = !(getenv("P100E_FN_VRAM_LOCK") && atoi(getenv("P100E_FN_VRAM_LOCK")) == 0);
        int piece = o.max_t * 8;
        if (const char * e = getenv("P100E_FN_PROMPT_ROWS"); e && atoi(e) > 0) piece = std::max(o.max_t, atoi(e));
        o.prompt_rows = lock_on ? piece : 0;
        for (size_t i = 0; i < p.devices.size(); ++i) o.reserve_mb.push_back(i < p.vram_reserve_mb.size() ? (double) p.vram_reserve_mb[i] : 0.0);
        o.free_target_mb = (double) p.free_target_mb;
        if (!p.rexp_listen.empty()) {   // the whole model stays here; node 1 computes extra experts
            if (!p.pipe_nodes.empty()) throw std::runtime_error("fn: the remote expert tier and the pipeline cannot run together");
            o.rexp_listen = p.rexp_listen; o.rexp_sum = p.rexp_sum;
            if (p.rexp_max_t > 0) o.rexp_max_t = p.rexp_max_t;
            if (p.rexp_connect_s > 0) o.rexp_connect_s = p.rexp_connect_s;
        }
        m_ = std::make_unique<fn_model>(p.model_path, p.devices, o);
        if (p.fixed_placement) {
            m_->set_adapt(false);
            fprintf(stderr, "engine_fn: fixed expert placement after load\n");
        }
        if (p.mtp_k > 0 && !m_->has_mtp() && !m_->has_dflash2()) throw std::runtime_error("fn: the model has no MTP (nextn) block or DFlash2; run with MTP off");
        if (p.mtp_k > m_->verify_rows() - 1)   // pipe mode keeps MTP_ROWS (or P100E_FN_MTP_ROWS < k + 1)
            throw std::runtime_error("fn: mtp k " + std::to_string(p.mtp_k) + " needs verify rows >= " + std::to_string(p.mtp_k + 1) + " (P100E_FN_MTP_ROWS; not in pipe mode)");
        info_.n_vocab = m_->vocab();
        info_.n_embd = m_->n_embd();
        info_.n_ctx = p.n_ctx;
        info_.n_ubatch = piece;   // the server hands prompt pieces of this size (default 8 chunks: the PLE prefetch runs 8 ahead)
        chunk_ = o.max_t;
        info_.n_seq_max = nseq;
        lk_max_ = std::min(lk_max_, m_->verify_rows() - 1);   // pipe mode keeps MTP_ROWS
        info_.n_draft_max = std::max(p.mtp_k, lk_max_);
        info_.n_rows_max = m_->verify_rows() * nseq;   // at most verify rows per sequence (batched: one forward if <= fn_model::MC_ROWS_MAX)
        info_.kv_type = getenv("P100E_FN_KV") ? getenv("P100E_FN_KV") : (p.n_ctx > 32768 ? "q8" : "f16");
        conv_cache_init_();
        info_.desc = "flash-next fn_model " + std::to_string(m_->n_layer()) + " layers, " + std::to_string(p.devices.size()) +
                     " GPU(s), ctx " + std::to_string(p.n_ctx) + ", chunk " + std::to_string(o.max_t) + ", hot/rank " +
                     std::to_string(p.hot_per_rank) + ", mtp " + std::to_string(p.mtp_k) + ", kv " + info_.kv_type +
                     (p.rexp_listen.empty() ? "" : ", remote experts on " + p.rexp_listen) +
                     (lk_max_ > 0 ? ", lookup drafts <= " + std::to_string(lk_max_) : "") +
                     (nseq > 1 ? ", " + std::to_string(nseq) + " sequences (" + (batch_on_() ? "batched" : "time-sliced") + ")" : "");
    }

    const engine_info & info() const override { return info_; }

    // an exception inside an open closes the sequence again (the server never got its id, so it
    // never calls seq_close: before, every later request failed with "engine has no free sequence"); one inside a request
    // step drops the conversation-cache entries that depended on the model's rows and resets the model (the server's
    // release() then closes the sequence). Both rethrow: the request still fails, the next one runs.
    // P100E_FN_MTP_ARMS="k:tau,k:tau,..." (test): request i uses arm i % n (drafts per step at most k,
    // at most --p100e-mtp; draft tau), so one load A/Bs MTP settings on the same cached conversation; one line per request
    int arm_i_ = 0;
    void mtp_arm_(int s) {
        static const std::vector<std::pair<int, float>> arms = [] {
            std::vector<std::pair<int, float>> v;
            if (const char * e = getenv("P100E_FN_MTP_ARMS"))
                for (const char * p = e; *p;) {
                    const int k = atoi(p); float t = -1.0f;
                    while (*p && *p != ':' && *p != ',') ++p;
                    if (*p == ':') { ++p; t = (float) atof(p); while (*p && *p != ',') ++p; }
                    if (*p == ',') ++p;
                    v.push_back({k, t});
                }
            return v;
        }();
        if (arms.empty()) return;
        const auto & a = arms[(size_t) arm_i_++ % arms.size()];
        sl_[(size_t) s].arm_k = a.first;
        sl_[(size_t) s].arm_tau = a.second;
        if (a.second >= 0.0f) m_->set_mtp_tau(a.second);
        printf("engine_fn mtp arm %d: k %d tau %.2f\n", arm_i_ - 1, sl_[(size_t) s].arm_k, m_->mtp_tau()); fflush(stdout);
    }
    int seq_open() override {
        const int s = pick_slot_(nullptr);
        if (s < 0) return -1;
        sl_[(size_t) s].open = true;
        mtp_arm_(s);
        try { m_->use_slot(s); reset_(s); } catch (...) { recover_(s); sl_[(size_t) s].open = false; throw; }
        return s;
    }
    int seq_open_cached(const std::vector<uint64_t> & keys, int & n_cached) override {
        n_cached = 0;
        const int s = pick_slot_(&keys);
        if (s < 0) return -1;
        sl_[(size_t) s].open = true;
        mtp_arm_(s);
        try { m_->use_slot(s); return open_cached_(s, keys, n_cached); } catch (...) { n_cached = 0; recover_(s); sl_[(size_t) s].open = false; throw; }
    }
    int open_cached_(int s, const std::vector<uint64_t> & keys, int & n_cached) {
        test_throw_("open");
        slot_st & S = sl_[(size_t) s];
        auto & plan_ = S.plan;
        int & pin_at_ = S.pin_at;
        // image rows (key bit 63) take part like text rows (their keys are image-hash based)
        const bool text = cc_ != nullptr && !keys.empty();
        pin_at_ = -1;
        if (text)
            for (int i = 1; i < (int) keys.size(); ++i)   // the first message start after row 0: the system prompt's end
                if (is_split_(keys[(size_t) i])) { pin_at_ = i; break; }
        const auto pt0 = clk::now();
        if (text) n_cached = conv_open_(s, keys);
        else reset_(s);
        if (ptime_on_()) { printf("engine_fn prompt time: open (conversation cache restore) %.0f ms, %d rows reused\n", secs(pt0) * 1e3, n_cached); fflush(stdout); }
        m_->vram_trace("conversation cache open / restore", n_cached);
        plan_.clear();
        if (text) {
            for (int i = n_cached + 1; i < (int) keys.size(); ++i)
                if (is_split_(keys[(size_t) i])) plan_.push_back(i);
            // the last ckpt_tail message starts, plus the first two (the end of the system prompt / the first user
            // message: what another conversation, a subagent, can borrow from the conversation cache)
            if ((int) plan_.size() > p_.ckpt_tail + 2) plan_.erase(plan_.begin() + 2, plan_.end() - p_.ckpt_tail);
            if (p_.ckpt_every > 0) for (int i = (n_cached / p_.ckpt_every + 1) * p_.ckpt_every; i < (int) keys.size(); i += p_.ckpt_every) plan_.push_back(i);
            // P100E_FN_CKPT_SHORT=M: a turn with fewer than M new rows keeps only the system prompt's
            // end (pin_at_), its last message start (the assistant header: what the next turn resumes from when the client
            // re-renders the reply, e.g. without its thinking) and the last row; the other message starts (only for an
            // edit of an earlier message) would each split the prompt into a short, slow forward
            static const int ck_short = getenv("P100E_FN_CKPT_SHORT") ? atoi(getenv("P100E_FN_CKPT_SHORT")) : 0;
            if (ck_short > 0 && (int) keys.size() - n_cached < ck_short && plan_.size() > 1) {
                int last_ms = -1;   // the last message start (plan_ may also hold P100E ckpt_every positions)
                for (int p : plan_)
                    if (is_split_(keys[(size_t) p])) last_ms = std::max(last_ms, p);
                plan_.erase(std::remove_if(plan_.begin(), plan_.end(), [&](int p) { return p != last_ms && p != pin_at_; }), plan_.end());
            }
            if ((int) keys.size() - 1 > n_cached) plan_.push_back((int) keys.size() - 1);
            std::sort(plan_.begin(), plan_.end());
            plan_.erase(std::unique(plan_.begin(), plan_.end()), plan_.end());
            // no checkpoint between two image rows (an image is fed whole; a resume point inside one
            // could not be continued). Message starts are text, so only ckpt_every / last-row positions can go here.
            auto img = [&](int i) { return (keys[(size_t) i] >> 63) != 0; };
            plan_.erase(std::remove_if(plan_.begin(), plan_.end(), [&](int p) { return p > 0 && img(p) && img(p - 1); }), plan_.end());
        }
        return s;
    }
    cache_stats cstats() const override {
        cache_stats c = cs_;
        if (cc_) {
            const auto s = cc_->get();
            c.entries = s.entries; c.ckpts = s.ckpts; c.host_bytes = s.bytes;
        }
        return c;
    }
    void seq_close(int seq) override {
        check(seq);
        slot_st & S = sl_[(size_t) seq];
        S.open = false;
        S.used = ++tick_;
        if (lk_max_ > 0) { S.lk.print(stderr, "request"); S.lk.reset_stats(); }
        if ((++closed_ & 7) == 0) m_->profile_save();
        vram_check_("a closed request");
    }

    // ---- startup warm-up + VRAM lock (engine.h) ----
    // Every path once at its largest size, so no device memory is taken while serving: a prompt piece of n_ubatch rows
    // (layer-major + LM_FFN at their load-time size), prompt tails of 1..8 rows, decode / MTP verify of every row count
    // with every keep count and the drafts after each (3 times: segment graphs are captured on the 3rd run of a shape),
    // the image (max size) and the same steps after it (M-RoPE graphs), a checkpoint save / park / restore through the
    // conversation cache, and one prompt piece + steps near the end of the context. Then every warm-up cache entry is
    // dropped, the model is reset, the statistics zeroed, and VRAM is locked (vram_check_ compares with it).
    void warmup(const warmup_in & w) override {
        const auto t0 = clk::now();
        if (w.text.empty()) throw std::runtime_error("warm-up: no text tokens");
        m_->set_adapt(false);   // the warm-up's tokens must not move resident experts (P100E_FN_ADAPT)
        m_->warm_snapshot();    // ... nor change the routing counts, the lending ranking or the A/B list index
        size_t wi = 0;
        auto text = [&](int n) { std::vector<int32_t> v((size_t) n); for (auto & t : v) t = w.text[wi++ % w.text.size()]; return v; };
        const int k = std::max(0, info_.n_draft_max), vr = std::min(m_->verify_rows(), 1 + k);
        const int U = std::max(1, std::min(info_.n_ubatch, p_.n_ctx / 2 - 16 * vr));   // (a small context: smaller pieces)
        int img_rows = 0;
        for (const auto & pc : w.image) img_rows += pc.n_rows();
        const bool img_ok = !w.image.empty() && p_.pipe_nodes.empty() && img_rows + 200 + 16 * vr < p_.n_ctx;
        decode_res out;
        int ws = 0;   // the slot being warmed (docs/FN_MULTICHAT.md piece 3: every slot runs every path, its own graphs)
        auto steps = [&](int reps) {   // decode T = 1..vr rows, keep 1..T, then the drafts
            for (int rep = 0; rep < reps; ++rep)
                for (int T = 1; T <= vr; ++T)
                    for (int kp = 1; kp <= T; ++kp) {
                        decode_req rq; rq.seq = ws; rq.logits = ((T + kp + rep) & 1) != 0;
                        for (int i = 0; i < T; ++i) rq.tokens.push_back(w.text[wi++ % w.text.size()]);
                        if ((int) sl_[(size_t) ws].toks.size() + T + 8 > p_.n_ctx) return;
                        std::vector<decode_res> o;
                        decode({rq}, o);
                        keep(ws, kp);
                        draft(ws, w.text[wi++ % w.text.size()], k);
                    }
        };
        // a conversation-cache prompt (save / park / restore), opened on slot s
        auto cached = [&](int s, const std::vector<int32_t> & pr, int32_t nx) {
            ws = s; force_slot_ = s;
            std::vector<uint64_t> keys(pr.size());
            for (size_t i = 0; i < pr.size(); ++i) keys[i] = (uint64_t) (uint32_t) pr[i];
            int nc = 0;
            if (seq_open_cached(keys, nc) != s) throw std::runtime_error("warm-up: no free sequence");
            prefill(s, std::vector<int32_t>(pr.begin() + nc, pr.end()), false, out);
            draft(s, nx, k);
            steps(1);
            seq_close(s);
        };
        auto run = [&](int s) {
            ws = s; force_slot_ = s;
            if (seq_open() != s) throw std::runtime_error("warm-up: no free sequence");
            prefill(s, text(U), true, out);            // the largest prompt piece
            draft(s, w.text[0], k);
            steps(3);
            seq_keep(s, 0);
            for (int rep = 0; rep < 3; ++rep)          // prompt tails (forwards of 1..8 rows; <= verify rows are graphed)
                for (int t = 1; t <= 8; ++t) prefill(s, text(t), (t & 1) != 0, out);
            prefill(s, text(std::min(chunk_ + 7, U)), false, out);  // a chunk-major piece (one chunk and a tail)
            draft(s, w.text[1], k);
            steps(1);
            if (img_ok) {                              // images: the encoder's largest grid, then M-RoPE steps
                seq_keep(s, 0);
                prefill(s, text(100), false, out);
                prefill_mm(s, w.image, false, out);
                std::vector<prompt_piece> tail(1);
                tail[0].tokens = text(50);
                prefill_mm(s, tail, true, out);
                draft(s, w.text[2], k);
                steps(3);
                seq_keep(s, 0);
                for (int rep = 0; rep < 3; ++rep) for (int t = 1; t <= 8; ++t) { std::vector<prompt_piece> q(1); q[0].tokens = text(t); prefill_mm(s, q, false, out); }
            }
            seq_close(s);
            if (cc_) {   // checkpoints: save, park (another prompt), restore; host RAM only, but the restores copy rows back
                std::vector<int32_t> a = text(std::min(600, p_.n_ctx / 4)), b = text((int) a.size());
                if (!p_.split_tokens.empty()) { a[0] = b[0] = p_.split_tokens[0]; a[a.size() / 2] = p_.split_tokens[0]; }
                for (const auto * pr : {&a, &b, &a}) cached(s, *pr, w.text[3]);
            }
            // the end of the context: one prompt piece and the steps there (the rows before it are not real: the model
            // is reset right after)
            const int deep = p_.n_ctx - U - 4 * vr - 16;
            if (deep > U) {
                if (seq_open() != s) throw std::runtime_error("warm-up: no free sequence");
                m_->warm_set_past(deep);
                sl_[(size_t) s].toks.assign((size_t) deep, w.text[0]);
                if (m_->has_mtp()) m_->mtp_h_zero();
                prefill(s, text(U), false, out);
                draft(s, w.text[4], k);
                steps(1);
                seq_keep(s, 0);
                seq_close(s);
            }
        };
        try {
            for (int s = 0; s < (int) sl_.size(); ++s) run(s);
            if (cc_ && sl_.size() > 1) {   // a conversation cached on slot 0 resumed on slot 1 (rows copied between slots)
                std::vector<int32_t> a = text(std::min(600, p_.n_ctx / 4));
                if (!p_.split_tokens.empty()) { a[0] = p_.split_tokens[0]; a[a.size() / 2] = p_.split_tokens[0]; }
                cached(0, a, w.text[3]);
                cached(1, a, w.text[3]);
            }
            if (sl_.size() > 1) {
                // Warm up batched segment CUDA graphs (piece 5) before vram::lock() so the first concurrent burst
                // replays captured graphs instead of capturing on the fly after the VRAM lock.
                const int ns = (int) sl_.size();
                for (int s = 0; s < ns; ++s) {
                    force_slot_ = s;
                    if (seq_open() != s) throw std::runtime_error("warm-up: no free sequence for batch");
                    prefill(s, text(32), false, out);
                }
                const int scap = m_->snap_shared_cap();
                const int max_bt = std::min({info_.n_rows_max, fn_model::MC_ROWS_MAX, std::max(8, ns * 3)});
                for (int T = 2; T <= max_bt; ++T) {
                    const int use_n = std::min(ns, T);
                    if (scap > 0 && T - use_n > scap) continue;
                    for (int rep = 0; rep < 3; ++rep) {
                        std::vector<decode_req> rqs((size_t) use_n);
                        int rem = T;
                        for (int i = 0; i < use_n; ++i) {
                            const int qi = std::min(vr, (i + 1 == use_n) ? rem : std::max(1, rem / (use_n - i)));
                            rqs[(size_t) i].seq = i;
                            rqs[(size_t) i].logits = false;
                            rqs[(size_t) i].tokens = text(qi);
                            rem -= qi;
                        }
                        if (rem > 0) continue;
                        std::vector<decode_res> bo;
                        decode(rqs, bo);
                        for (int i = 0; i < use_n; ++i) keep(i, 1);
                    }
                    if (k > 0) {
                        std::vector<draft_req> drs((size_t) use_n);
                        for (int i = 0; i < use_n; ++i) {
                            drs[(size_t) i].seq = i;
                            drs[(size_t) i].next = w.text[wi++ % w.text.size()];
                            drs[(size_t) i].k_max = std::min(k, 2);
                        }
                        std::vector<std::vector<int32_t>> dout;
                        draft_batch(drs, dout);
                    }
                }
                for (int s = 0; s < ns; ++s) seq_close(s);
            }
            force_slot_ = -1;
        } catch (...) {
            force_slot_ = -1;
            m_->set_adapt(!p_.fixed_placement);
            m_->warm_restore();
            throw;
        }
        // back to a fresh load: no cache entries, an empty model, zero statistics
        if (cc_) cc_->clear();
        for (int s = (int) sl_.size() - 1; s >= 0; --s) {   // (slot 0 last: the current slot afterwards, as after a load)
            slot_st & S = sl_[(size_t) s];
            m_->use_slot(s);
            reset_(s);
            S.open = false;
            S.used = 0;
            S.arm_k = 99; S.arm_tau = -1.0f;
            if (lk_max_ > 0) S.lk.reset_stats();
        }
        tick_ = 0;
        m_->set_adapt(!p_.fixed_placement);
        m_->warm_restore();
        closed_ = 0;
        st_ = engine_stats{};
        cs_ = cache_stats{};
        arm_i_ = 0;
        for (int d : p_.devices) { cudaSetDevice(d); cudaDeviceSynchronize(); }
        lock_free_.clear();
        for (int d : p_.devices) {
            size_t fr = 0, tot = 0;
            cudaSetDevice(d);
            cudaMemGetInfo(&fr, &tot);
            lock_free_.push_back(fr);
            lock_tot_.push_back(tot);
        }
        low_free_ = lock_free_;
        vram::lock();
        fprintf(stderr, "engine_fn: warm-up done in %.1f s; VRAM locked\n", secs(t0));
        for (const auto & l : vram_report()) fprintf(stderr, "engine_fn: %s\n", l.c_str());
    }
    std::vector<std::string> vram_report() const override {
        std::vector<std::string> v;
        const double target = p_.free_target_mb;
        for (size_t i = 0; i < p_.devices.size(); ++i) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(p_.devices[i]) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
            char b[512];
            int n = snprintf(b, sizeof b, "GPU %d locked: used %zu MiB, free %zu MiB of %zu MiB (resident slots %d per layer)", p_.devices[i],
                             (tot - fr) >> 20, fr >> 20, tot >> 20, m_->rank_slots((int) i));
            const double sb = m_->slot_bytes((int) i) / 1048576.0;
            if (target > 0 && sb > 0 && n > 0 && n < (int) sizeof b) {   // what the measured free VRAM allows against the target
                const double spare = (double) (fr >> 20) - target;
                const int ds = (int) std::floor(spare / sb);
                snprintf(b + n, sizeof b - n, "; target free %.0f MiB: %+d slots would reach it (one slot %.1f MiB)", target, ds, sb);
            }
            v.push_back(b);
        }
        return v;
    }
    const std::vector<int32_t> & seq_tokens(int seq) const override { check(seq); return sl_[(size_t) seq].toks; }
    bool seq_keep(int seq, int n) override {
        slot_st & S = sel_(seq);
        if (n == (int) S.toks.size()) return true;
        if (n != 0) return false;
        reset_(seq);
        return true;
    }

    void prefill(int seq, const std::vector<int32_t> & tokens, bool want_logits, decode_res & out) override {
        guard_({seq}, [&] { prefill_(seq, tokens, want_logits, out); });
    }
    void prefill_(int seq, const std::vector<int32_t> & tokens, bool want_logits, decode_res & out) {
        slot_st & S = sel_(seq);
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last; const auto & plan_ = S.plan;
        test_throw_("prefill");
        if (tokens.empty()) throw std::runtime_error("prefill: no input");
        if (last_ == op::decode || last_ == op::keep || last_ == op::draft)
            throw std::runtime_error("prefill after generation is not supported (seq_keep(0) first)");
        if ((int) toks_.size() + (int) tokens.size() > p_.n_ctx) throw std::runtime_error("context full");
        const auto t0 = clk::now();
        if (m_->n_past() == 0) { if (m_->has_mtp()) m_->mtp_h_zero(); if (m_->has_dflash2()) m_->df2_reset(); }
        std::vector<float> L;
        // P100E_FN_SHORT_READ: a piece of at most N tokens runs in forwards
        // of the verify rows (decode-sized: decode attention / KV-streaming gather, segment graphs, lent slots filled),
        // not as one prompt-sized forward (prompt KV window, eager launches)
        int sr = 0, w = m_->verify_rows();
        short_read_cfg_(sr, w);
        const bool short_read = sr > 0 && (int) tokens.size() <= sr;
        const int chunk = short_read ? std::max(1, std::min({w, m_->verify_rows(), chunk_})) : chunk_;
        m_->ple_prefetch(tokens);
        const double pt_ple = secs(t0) * 1e3;
        std::string pt_seg;
        for (size_t c0 = 0; c0 < tokens.size();) {
            const auto ts = clk::now();
            const int p0 = m_->n_past();
            auto pl = std::upper_bound(plan_.begin(), plan_.end(), p0);   // segments end on the planned checkpoints
            size_t seg = tokens.size() - c0;
            if (pl != plan_.end() && (size_t) (*pl - p0) < seg) seg = (size_t) (*pl - p0);
            if (!short_read && m_->layer_major() && seg > (size_t) chunk) {   // P100E_FN_LAYER_MAJOR (docs/FLAGS.md), one segment
                const std::vector<int32_t> sg(tokens.begin() + c0, tokens.begin() + c0 + seg);
                L = m_->prefill_layer_major(sg, chunk, m_->has_mtp() || m_->has_dflash2());
                c0 += seg;
            } else {
                const size_t c1 = c0 + std::min(seg, (size_t) chunk);
                const std::vector<int32_t> ch(tokens.begin() + c0, tokens.begin() + c1);
                L = m_->forward_n(ch, 1);
                if (m_->has_mtp()) m_->mtp_catchup(ch, p0);
                if (m_->has_dflash2()) m_->df2_commit(p0, (int) ch.size());
                c0 = c1;
            }
            const double t_run = secs(ts) * 1e3;
            const auto tk = clk::now();
            if (pl != plan_.end() && m_->n_past() == *pl) ck_save_(seq);
            if (ptime_on_()) { char b[96]; snprintf(b, sizeof b, " [%d rows %.0f ms, ckpt %.0f ms]", m_->n_past() - p0, t_run, secs(tk) * 1e3); pt_seg += b; }
        }
        if (ptime_on_()) { printf("engine_fn prompt time: prefill %zu tokens %.0f ms (ple_prefetch %.0f ms):%s\n", tokens.size(), secs(t0) * 1e3, pt_ple, pt_seg.c_str()); fflush(stdout); }
        toks_.insert(toks_.end(), tokens.begin(), tokens.end());
        out.argmax.clear();
        out.logits.clear();
        if (want_logits) out.logits = std::move(L);
        else out.argmax.push_back(argmax_row(L.data(), info_.n_vocab));
        last_ = op::prefill;
        step_.clear();
        st_.t_prompt_s += secs(t0);
        st_.n_prompt += (int64_t) tokens.size();
        if (short_read) fprintf(stderr, "engine_fn: short read: %zu tokens in %d-row forwards, %.1f ms\n", tokens.size(), chunk, secs(t0) * 1e3);
        vram_check_("a prompt piece");
    }

    // text + image pieces in order (fn_model::forward_mm: M-RoPE image positions, image token for the PLE n-gram); the
    // draft block catches up after every chunk with the image rows still staged
    void prefill_mm(int seq, const std::vector<prompt_piece> & pieces, bool want_logits, decode_res & out) override {
        guard_({seq}, [&] { prefill_mm_(seq, pieces, want_logits, out); });
    }
    void prefill_mm_(int seq, const std::vector<prompt_piece> & pieces, bool want_logits, decode_res & out) {
        slot_st & S = sel_(seq);
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last; const auto & plan_ = S.plan;
        if (pieces.empty()) throw std::runtime_error("prefill_mm: no input");
        if (last_ == op::decode || last_ == op::keep || last_ == op::draft)
            throw std::runtime_error("prefill after generation is not supported (seq_keep(0) first)");
        int rows = 0;
        std::vector<fn_model::mm_in> in;
        for (const auto & pc : pieces) {
            fn_model::mm_in q;
            if (pc.embd) {
                if (pc.nx <= 0 || pc.ny <= 0 || pc.n_embd != info_.n_embd)
                    throw std::runtime_error("prefill_mm: bad image piece (grid " + std::to_string(pc.nx) + "x" + std::to_string(pc.ny) +
                                             ", width " + std::to_string(pc.n_embd) + ", model " + std::to_string(info_.n_embd) + ")");
                q.embd = pc.embd.get(); q.nx = pc.nx; q.ny = pc.ny; q.n_embd = pc.n_embd;
            } else {
                if (pc.tokens.empty()) throw std::runtime_error("prefill_mm: empty text piece");
                q.tokens = pc.tokens.data(); q.n_tok = (int) pc.tokens.size();
            }
            rows += pc.n_rows();
            in.push_back(q);
        }
        if ((int) toks_.size() + rows > p_.n_ctx) throw std::runtime_error("context full");
        const auto t0 = clk::now();
        if (m_->n_past() == 0) { if (m_->has_mtp()) m_->mtp_h_zero(); if (m_->has_dflash2()) m_->df2_reset(); }
        // segments end on the planned checkpoints (as prefill_); an image always whole (a planned
        // position inside one - open_cached_ plans none - would be skipped); each segment one forward_mm, layer-major
        // when P100E_FN_LAYER_MAJOR is on and it is longer than a chunk (as prefill_)
        std::vector<float> L;
        std::string pt_seg;
        const auto mtp_cb = [&](int p0, const std::vector<int32_t> & ch) {
            if (m_->has_mtp()) m_->mtp_catchup(ch, p0);
            if (m_->has_dflash2()) m_->df2_commit(p0, (int) ch.size());
        };
        size_t pi = 0;
        int off = 0;   // rows of in[pi] (text) already fed
        while (pi < in.size()) {
            const auto ts = clk::now();
            const int p0 = m_->n_past();
            auto pl = std::upper_bound(plan_.begin(), plan_.end(), p0);
            const int lim = pl != plan_.end() ? *pl - p0 : INT32_MAX;
            std::vector<fn_model::mm_in> seg;
            int n = 0;
            while (pi < in.size() && n < lim) {
                const fn_model::mm_in & q = in[pi];
                if (q.embd) { seg.push_back(q); n += q.nx * q.ny; ++pi; continue; }
                const int take = std::min(q.n_tok - off, lim - n);
                fn_model::mm_in t = q;
                t.tokens = q.tokens + off; t.n_tok = take;
                seg.push_back(t);
                n += take; off += take;
                if (off == q.n_tok) { ++pi; off = 0; }
            }
            L = (m_->has_mtp() || m_->has_dflash2()) ? m_->forward_mm(seg, mtp_cb, chunk_, true) : m_->forward_mm(seg, {}, chunk_, false);
            const double t_run = secs(ts) * 1e3;
            const auto tk = clk::now();
            if (pl != plan_.end() && m_->n_past() == *pl) ck_save_(seq);
            m_->vram_trace("prefill_mm segment (+ checkpoint)", m_->n_past() - p0);
            if (ptime_on_()) { char b[96]; snprintf(b, sizeof b, " [%d rows %.0f ms, ckpt %.0f ms]", m_->n_past() - p0, t_run, secs(tk) * 1e3); pt_seg += b; }
        }
        if (ptime_on_()) { printf("engine_fn prompt time: prefill_mm %d rows %.0f ms:%s\n", rows, secs(t0) * 1e3, pt_seg.c_str()); fflush(stdout); }
        for (const auto & pc : pieces) {
            if (pc.embd) toks_.insert(toks_.end(), (size_t) pc.n_rows(), -1);
            else toks_.insert(toks_.end(), pc.tokens.begin(), pc.tokens.end());
        }
        out.argmax.clear();
        out.logits.clear();
        if (want_logits) out.logits = std::move(L);
        else out.argmax.push_back(argmax_row(L.data(), info_.n_vocab));
        last_ = op::prefill;
        step_.clear();
        st_.t_prompt_s += secs(t0);
        st_.n_prompt += rows;
        vram_check_("an image prompt piece");
    }

    void decode(const std::vector<decode_req> & reqs, std::vector<decode_res> & out) override {
        std::vector<int> seqs;
        for (const decode_req & r : reqs) seqs.push_back(r.seq);
        guard_(seqs, [&] { decode_(reqs, out); });
    }
    // time-sliced (docs/FN_MULTICHAT.md piece 3): every request's checks first, then one forward per sequence in order
    void decode_(const std::vector<decode_req> & reqs, std::vector<decode_res> & out) {
        test_throw_("decode");
        out.assign(reqs.size(), decode_res{});
        if (reqs.empty()) return;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const decode_req & r = reqs[i];
            check(r.seq);
            for (size_t j = 0; j < i; ++j) if (reqs[j].seq == r.seq) throw std::runtime_error("decode: a sequence twice in one step");
            const int T = (int) r.tokens.size();
            if (T < 1 || T > 1 + info_.n_draft_max || T > m_->verify_rows()) throw std::runtime_error("decode: rows must be 1..1+k");
            if (sl_[(size_t) r.seq].last == op::none) throw std::runtime_error("decode before prefill");
        }
        for (const decode_req & r : reqs)   // a full sequence fails alone, before anything ran (engine.h)
            if ((int) sl_[(size_t) r.seq].toks.size() + (int) r.tokens.size() > p_.n_ctx) throw engine_seq_error(r.seq, "context full");
        if (reqs.size() > 1 && batch_on_()) {   // docs/FN_MULTICHAT.md piece 4: one batched forward for every sequence
            std::vector<fn_model::batch_in> b;
            for (const decode_req & r : reqs) b.push_back({r.seq, r.tokens, (int) r.tokens.size()});
            if (m_->batch_refusal(b).empty()) { decode_batch_(reqs, b, out); return; }
        }
        for (size_t i = 0; i < reqs.size(); ++i) decode_one_(reqs[i], out[i]);   // time-sliced: one forward per sequence
    }
    // P100E_FN_MC_BATCH=0: several sequences' steps stay time-sliced (one forward each, piece 3)
    static bool batch_on_() { static const bool on = !(getenv("P100E_FN_MC_BATCH") && atoi(getenv("P100E_FN_MC_BATCH")) == 0); return on; }
    void decode_batch_(const std::vector<decode_req> & reqs, const std::vector<fn_model::batch_in> & b, std::vector<decode_res> & out) {
        const auto t0 = clk::now();
        bool any_logits = false;
        for (const decode_req & r : reqs) any_logits = any_logits || r.logits;
        std::vector<std::vector<int32_t>> g;
        // logits wanted by any request: every row's logits come back (greedy rows picked here, the host rule of forward_n)
        std::vector<std::vector<float>> L = m_->forward_batch(b, any_logits ? nullptr : &g);
        const double dt = secs(t0);
        int rows = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const decode_req & r = reqs[i];
            slot_st & S = sl_[(size_t) r.seq];
            const int T = (int) r.tokens.size();
            if (r.logits) out[i].logits = std::move(L[i]);
            else if (any_logits) for (int t = 0; t < T; ++t) out[i].argmax.push_back(argmax_row(L[i].data() + (size_t) t * info_.n_vocab, info_.n_vocab));
            else out[i].argmax = std::move(g[i]);
            S.toks.insert(S.toks.end(), r.tokens.begin(), r.tokens.end());
            S.step = r.tokens;
            S.last = op::decode;
            if (lk_max_ > 0) S.lk.note_verify(T, dt / (double) reqs.size());
            rows += T;
        }
        st_.t_decode_s += dt;
        st_.n_decode_steps += (int64_t) reqs.size();
        st_.n_decode_rows += rows;
        if (++steps_since_check_ >= 256) { steps_since_check_ = 0; vram_check_("256 decode steps"); }
        m_->vram_trace("decode (batched)", rows);
    }
    void decode_one_(const decode_req & r, decode_res & o) {
        slot_st & S = sel_(r.seq);
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last;
        const int T = (int) r.tokens.size();
        const auto t0 = clk::now();
        if (r.logits) {
            o.logits = m_->forward_n(r.tokens, T);   // T rows of logits (sampling, logprobs)
        } else {
            m_->forward_n(r.tokens, T, &o.argmax);   // greedy ids only (P100E_FN_GPU_ARGMAX=1: picked on the GPU, same rule)
        }
        toks_.insert(toks_.end(), r.tokens.begin(), r.tokens.end());
        step_ = r.tokens;
        last_ = op::decode;
        if (lk_max_ > 0) S.lk.note_verify(T, secs(t0));
        st_.t_decode_s += secs(t0);
        st_.n_decode_steps++;
        st_.n_decode_rows += T;
        if (++steps_since_check_ >= 256) { steps_since_check_ = 0; vram_check_("256 decode steps"); }
        m_->vram_trace("decode", T);
    }

    void keep(int seq, int n_keep) override {
        guard_({seq}, [&] { keep_(seq, n_keep); });
    }
    void keep_(int seq, int n_keep) {
        slot_st & S = sel_(seq);
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last;
        auto & lk_ = S.lk; size_t & lk_valid_ = S.lk_valid; int & lk_n_ = S.lk_n; const bool lk_src_ = S.lk_src; const int lk_b_ = S.lk_b;
        if (last_ != op::decode) throw std::runtime_error("keep() must follow decode()");
        const int T = (int) step_.size();
        if (n_keep < 1 || n_keep > T) throw std::runtime_error("keep: n_keep out of range");
        m_->rollback(T, n_keep);   // n_keep == T: nothing to restore
        toks_.resize(toks_.size() - (size_t) (T - n_keep));
        lk_valid_ = std::min(lk_valid_, toks_.size());
        if (lk_max_ > 0 && lk_n_ > 0 && T > 1) lk_.note_step(lk_src_, lk_b_, T - 1, n_keep - 1);   // (trimmed drafts: a prefix)
        lk_n_ = 0;
        step_.resize((size_t) n_keep);
        last_ = op::keep;
    }

    // docs/FN_MULTICHAT.md piece 6: every sequence's draft chain in batched draft-block passes (mtp_batch): step 0 = the
    // catch-up rows of each (kept drafts + next, or next after a prefill), step j = one row for each sequence still
    // drafting (tau per sequence). Each list is what draft() alone returns. Time-sliced (draft() per sequence) with
    // prompt-lookup drafts, P100E_FN_MTP_ARMS taus, one request or P100E_FN_MC_BATCH=0.
    void draft_batch(const std::vector<draft_req> & reqs, std::vector<std::vector<int32_t>> & out) override {
        std::vector<int> seqs;
        for (const draft_req & r : reqs) seqs.push_back(r.seq);
        guard_(seqs, [&] { draft_batch_(reqs, out); });
    }
    void draft_batch_(const std::vector<draft_req> & reqs, std::vector<std::vector<int32_t>> & out) {
        out.assign(reqs.size(), {});
        bool batch = reqs.size() > 1 && batch_on_() && m_->has_mtp() && p_.mtp_k > 0;
        for (size_t i = 0; i < reqs.size() && batch; ++i) {
            check(reqs[i].seq);
            for (size_t j = 0; j < i; ++j) if (reqs[j].seq == reqs[i].seq) throw std::runtime_error("draft_batch: a sequence twice");
            const slot_st & S = sl_[(size_t) reqs[i].seq];
            if (S.arm_tau >= 0.0f) batch = false;
            if (S.last != op::prefill && S.last != op::keep) throw std::runtime_error("draft() must follow prefill() or keep()");
        }
        if (m_->has_dflash2() && reqs.size() > 1 && p_.mtp_k > 0) {
            // Per-slot DFlash2 rings: keep total batched verify rows <= P100E_FN_MC_MTP_TMAX (default 8)
            // and skip drafting at K >= 4 (where server_context row cap trims drafts to 0; still commits taps)
            static const int mc_tmax = [] {
                const char * e = getenv("P100E_FN_MC_MTP_TMAX");
                if (!e) return 8;
                const int v = atoi(e);
                return v > 0 ? v : 0;
            }();
            const int K = (int) reqs.size();
            const int per_seq = (K >= 4) ? 0 : ((mc_tmax > 0) ? std::max(0, (mc_tmax - K) / K) : p_.mtp_k);
            for (size_t i = 0; i < reqs.size(); ++i) {
                const int km = std::min(reqs[i].k_max, per_seq);
                out[i] = draft_(reqs[i].seq, reqs[i].next, km);
            }
            return;
        }
        if (!batch) { for (size_t i = 0; i < reqs.size(); ++i) out[i] = draft_(reqs[i].seq, reqs[i].next, reqs[i].k_max); return; }
        const auto t0 = clk::now();
        const size_t K = reqs.size();
        std::vector<fn_model::mtp_in> items(K);
        std::vector<int> N(K), kk(K), lk_cap(K);
        std::vector<double> cum(K);
        static const bool mc_mtp_adapt = !(getenv("P100E_FN_MC_MTP_ADAPT") && atoi(getenv("P100E_FN_MC_MTP_ADAPT")) == 0);
        static const int mc_mtp_tmax = [] {
            const char * e = getenv("P100E_FN_MC_MTP_TMAX");
            return e ? atoi(e) : 8;
        }();
        static const bool mc_mtp_d0_tau = !(getenv("P100E_FN_MC_MTP_D0_TAU") && atoi(getenv("P100E_FN_MC_MTP_D0_TAU")) == 0);
        for (size_t i = 0; i < K; ++i) {
            slot_st & S = sl_[(size_t) reqs[i].seq];
            N[i] = (int) S.toks.size();   // position of `next`
            S.lk_n = 0; S.lk_src = false; S.dp.clear();
            items[i].slot = reqs[i].seq;
            if (S.last == op::prefill) { items[i].tokens = {reqs[i].next}; items[i].p0 = N[i]; items[i].hsrc = fn_model::MTP_H_READY; }
            else {
                items[i].tokens.assign(S.step.begin() + 1, S.step.end());   // the kept drafts
                items[i].tokens.push_back(reqs[i].next);
                items[i].p0 = N[i] - (int) S.step.size() + 1;
                items[i].hsrc = fn_model::MTP_H_MAIN;   // h = the verify's hn rows
            }
            lk_cap[i] = std::min(reqs[i].k_max, lk_max_);
            kk[i] = std::min({reqs[i].k_max, p_.mtp_k, S.arm_k});
            // Batch-aware MTP: keep K >= 4 to 1 draft pass and cap total verify rows at T <= mc_mtp_tmax (8)
            // so batched verify stays on the fast a16/q8_wrm GEMV path instead of falling back to gemm_q.
            if (mc_mtp_adapt) kk[i] = std::min(kk[i], K == 2 ? 3 : K == 3 ? 2 : 1);
        }
        // When the shared rollback snapshot pool is active (P100E_FN_SNAP_SHARED), cap total drafts across the batch
        // to snap_shared_cap() round-robin so the subsequent batched verify fits the shared snapshot pool.
        if (const int scap = m_->snap_shared_cap(); scap > 0) {
            std::vector<int> lim(K, 0);
            int rem = scap;
            bool any = true;
            while (rem > 0 && any) {
                any = false;
                for (size_t i = 0; i < K && rem > 0; ++i) {
                    if (lim[i] < kk[i]) { ++lim[i]; --rem; any = true; }
                }
            }
            for (size_t i = 0; i < K; ++i) { kk[i] = lim[i]; lk_cap[i] = std::min(lk_cap[i], lim[i]); }
        }
        const std::vector<int32_t> d0 = m_->mtp_batch(items);
        const double dt0 = secs(t0);
        st_.n_draft_runs += (int64_t) K;
        float tau = m_->mtp_tau();
        if (mc_mtp_adapt && tau > 0.0f) tau = std::max(tau, K == 2 ? 0.65f : K == 3 ? 0.75f : 0.80f);
        if (const char * e = getenv("P100E_FN_MC_MTP_TAU"); e && *e) tau = std::max(0.0f, std::min(1.0f, (float) atof(e)));
        int rem_budget = (mc_mtp_adapt && mc_mtp_tmax > 0) ? std::max(0, mc_mtp_tmax - (int) K) : 1000000;
        std::vector<size_t> cands;
        for (size_t i = 0; i < K; ++i) {
            slot_st & S = sl_[(size_t) reqs[i].seq];
            cum[i] = m_->slot_draft_p(reqs[i].seq);
            if (lk_max_ > 0 && lk_cap[i] > 0 && rem_budget > 0) {   // prompt-lookup proposal per slot (wins for free on code/edits)
                S.lk.note_d0(dt0 / (double) K);
                S.lk.sync(S.toks, S.lk_valid);
                S.lk_valid = S.toks.size();
                int m = 0;
                const int cap = std::min(lk_cap[i], rem_budget);
                const int np = S.lk.propose(reqs[i].next, cap, S.lk_prop, m);
                if (np > 0) {
                    const int b = fn_lookup::bucket(m, S.lk_prop[0] == d0[i]);
                    const int L = std::min(rem_budget, S.lk.choose(b, (int) S.lk_prop.size(), kk[i]));
                    if (L > 0) {
                        out[i].assign(S.lk_prop.begin(), S.lk_prop.begin() + L);
                        S.lk_src = true; S.lk_b = b;
                        rem_budget -= L;
                        continue;
                    }
                }
            }
            if (kk[i] > 0 && (!mc_mtp_adapt || !mc_mtp_d0_tau || tau <= 0.0f || cum[i] >= tau)) cands.push_back(i);
        }
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) { return cum[a] > cum[b]; });
        std::vector<size_t> act;
        for (size_t i : cands) {
            if (rem_budget <= 0) break;
            slot_st & S = sl_[(size_t) reqs[i].seq];
            out[i].push_back(d0[i]);
            S.dp.push_back((float) cum[i]);
            --rem_budget;
            if (kk[i] > 1 && rem_budget > 0) act.push_back(i);
        }
        for (int j = 1; !act.empty() && rem_budget > 0; ++j) {
            const auto tj = clk::now();
            std::vector<fn_model::mtp_in> it;
            for (size_t i : act) it.push_back({reqs[i].seq, {out[i].back()}, N[i] + j, fn_model::MTP_H_SELF});
            const std::vector<int32_t> d = m_->mtp_batch(it);
            const double dtj = secs(tj);
            st_.n_draft_runs += (int64_t) act.size();
            std::vector<std::pair<size_t, int32_t>> pass;
            for (size_t a = 0; a < act.size(); ++a) {
                const size_t i = act[a];
                slot_st & S = sl_[(size_t) reqs[i].seq];
                if (lk_max_ > 0) S.lk.note_d(dtj / (double) act.size());
                cum[i] *= m_->slot_draft_p(reqs[i].seq);
                if (tau > 0.0f && cum[i] < tau) continue;   // this sequence stops (draft() breaks here)
                pass.push_back({i, d[a]});
            }
            std::sort(pass.begin(), pass.end(), [&](const auto & a, const auto & b) { return cum[a.first] > cum[b.first]; });
            std::vector<size_t> next;
            for (const auto & pr : pass) {
                if (rem_budget <= 0) break;
                const size_t i = pr.first;
                slot_st & S = sl_[(size_t) reqs[i].seq];
                out[i].push_back(pr.second);
                S.dp.push_back((float) cum[i]);
                --rem_budget;
                if (j + 1 < kk[i] && rem_budget > 0) next.push_back(i);
            }
            act.swap(next);
        }
        for (size_t i = 0; i < K; ++i) {
            slot_st & S = sl_[(size_t) reqs[i].seq];
            S.lk_n = (int) out[i].size();
            S.last = op::draft;
            st_.n_drafted += (int64_t) out[i].size();
        }
        st_.t_draft_s += secs(t0);
    }

    std::vector<int32_t> draft(int seq, int32_t next, int k_max) override {
        std::vector<int32_t> d;
        guard_({seq}, [&] { d = draft_(seq, next, k_max); });
        return d;
    }
    std::vector<int32_t> draft_(int seq, int32_t next, int k_max) {
        slot_st & S = sel_(seq);
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last; auto & dp_ = S.dp;
        auto & lk_ = S.lk; size_t & lk_valid_ = S.lk_valid; int & lk_n_ = S.lk_n; bool & lk_src_ = S.lk_src; int & lk_b_ = S.lk_b;
        auto & lk_prop_ = S.lk_prop; const int arm_k_ = S.arm_k;
        if (S.arm_tau >= 0.0f) m_->set_mtp_tau(S.arm_tau);   // P100E_FN_MTP_ARMS: this request's tau (several slots)
        std::vector<int32_t> drafts;
        if ((!m_->has_mtp() && !m_->has_dflash2()) || p_.mtp_k == 0) return drafts;
        if (last_ != op::prefill && last_ != op::keep) throw std::runtime_error("draft() must follow prefill() or keep()");
        int n_open = 0;
        for (const slot_st & q : sl_) if (q.open) ++n_open;
        if (const int scap = m_->snap_shared_cap(); scap > 0) {
            if (n_open > 1) k_max = std::min(k_max, std::max(1, scap / n_open));
        }
        if (m_->has_dflash2()) {
            const auto t0 = clk::now();
            const int N = (int) toks_.size();   // position of `next`
            lk_n_ = 0;
            dp_.clear();
            if (last_ == op::keep && !step_.empty()) {
                m_->df2_commit(N - (int) step_.size(), (int) step_.size());
            }
            const int k = std::min({k_max, p_.mtp_k, arm_k_, 7});
            // Try an exact prompt match before running DFlash2. Verify either proposal normally.
            if (lk_max_ > 0 && k > 0) {
                lk_.sync(toks_, lk_valid_);
                lk_valid_ = toks_.size();
                int m = 0;
                const int cap = std::min({k_max, lk_max_, 7});
                const int np = lk_.propose(next, cap, lk_prop_, m);
                if (np > 0 && m >= 8) {
                    const int b = fn_lookup::bucket(m, false);
                    const int L = lk_.choose(b, (int) lk_prop_.size(), k);
                    if (L > 0) {
                        drafts.assign(lk_prop_.begin(), lk_prop_.begin() + L);
                        lk_src_ = true; lk_b_ = b; lk_n_ = L;
                        st_.n_drafted += L;
                        st_.t_draft_s += secs(t0);
                        last_ = op::draft;
                        return drafts;
                    }
                }
            }
            if (k > 0) {
                int32_t dt[7]; float dp[7];
                const auto td = clk::now();
                m_->df2_draft(next, N, dt, dp);
                if (lk_max_ > 0) { lk_.note_d0(secs(td)); lk_.note_d(0.0); }
                st_.n_draft_runs++;
                const float conf = m_->df2_conf() > 0.0f ? m_->df2_conf() : m_->mtp_tau();
                drafts.push_back(dt[0]);
                double cum = dp[0];
                dp_.push_back((float) cum);
                for (int j = 1; j < k; ++j) {
                    cum *= dp[j];
                    if (conf > 0.0f && cum < conf) break;
                    drafts.push_back(dt[j]);
                    dp_.push_back((float) cum);
                }
            }
            lk_src_ = false; lk_n_ = (int) drafts.size();
            st_.n_drafted += (int64_t) drafts.size();
            st_.t_draft_s += secs(t0);
            last_ = op::draft;
            return drafts;
        }
        if (!m_->has_mtp()) return drafts;
        const auto t0 = clk::now();
        const int N = (int) toks_.size();   // position of `next`
        lk_n_ = 0;
        dp_.clear();   // (a lookup step has no draft probabilities: the server treats them as p = 1)
        int32_t d0;
        if (last_ == op::prefill) {
            d0 = m_->mtp_run({next}, N, fn_model::MTP_H_READY);
        } else {
            std::vector<int32_t> acc(step_.begin() + 1, step_.end());   // the kept drafts
            acc.push_back(next);
            d0 = m_->mtp_run(acc, N - (int) step_.size() + 1, fn_model::MTP_H_MAIN);   // h = the verify's hn rows
        }
        st_.n_draft_runs++;
        const int k = std::min({k_max, p_.mtp_k, arm_k_});
        // P100E_FN_MTP_TAU: as fn_model::generate_mtp, the first draft always, draft j > 0 only while
        // the product of the draft head's top-1 probabilities stays >= tau
        const float tau = m_->mtp_tau();
        double cum = m_->last_draft_p();
        if (lk_max_ > 0) {   // prompt-lookup proposal; it replaces the chain when it promises more tokens per second
            lk_.note_d0(secs(t0));
            lk_.sync(toks_, lk_valid_);
            lk_valid_ = toks_.size();
            int m = 0;
            // test hook P100E_FN_LOOKUP_FORCE=N: every step sends exactly N drafts (the proposal, padded with the MTP head's
            // first draft), to measure verify cost by rows; still exact (the trunk decides every token)
            static const int force = getenv("P100E_FN_LOOKUP_FORCE") ? atoi(getenv("P100E_FN_LOOKUP_FORCE")) : 0;
            const int np = lk_.propose(next, std::min(k_max, lk_max_), lk_prop_, m);
            if (force > 0 && k_max > 0) {
                const int n = std::min({force, k_max, lk_max_});
                lk_prop_.resize((size_t) std::min(np, n));
                while ((int) lk_prop_.size() < n) lk_prop_.push_back(d0);
                drafts = lk_prop_;
                lk_src_ = true; lk_b_ = fn_lookup::bucket(m, np > 0 && lk_prop_[0] == d0); lk_n_ = n;
                st_.n_drafted += n;
                st_.t_draft_s += secs(t0);
                last_ = op::draft;
                return drafts;
            }
            if (np > 0) {
                const int b = fn_lookup::bucket(m, lk_prop_[0] == d0);
                const int L = lk_.choose(b, (int) lk_prop_.size(), k);
                if (L > 0) {
                    drafts.assign(lk_prop_.begin(), lk_prop_.begin() + L);
                    lk_src_ = true; lk_b_ = b; lk_n_ = L;
                    st_.n_drafted += L;
                    st_.t_draft_s += secs(t0);
                    last_ = op::draft;
                    return drafts;
                }
            }
        }
        if (k > 0) {
            drafts.push_back(d0);
            dp_.push_back((float) cum);
            for (int j = 1; j < k; ++j) {
                const auto tj = clk::now();
                const int32_t d = m_->mtp_run({drafts.back()}, N + j, fn_model::MTP_H_SELF);
                if (lk_max_ > 0) lk_.note_d(secs(tj));
                st_.n_draft_runs++;
                cum *= m_->last_draft_p();
                if (tau > 0.0f && cum < tau) break;
                drafts.push_back(d);
                dp_.push_back((float) cum);
            }
        }
        lk_src_ = false; lk_n_ = (int) drafts.size();
        st_.n_drafted += (int64_t) drafts.size();
        st_.t_draft_s += secs(t0);
        last_ = op::draft;
        return drafts;
    }

    // cumulative draft-head probabilities of the last draft() list (P100E_FN_MTP_TAU > 0 only; else unknown)
    std::vector<float> draft_probs(int seq) const override {
        if (seq < 0 || seq >= (int) sl_.size() || (m_->mtp_tau() <= 0.0f && m_->df2_conf() <= 0.0f)) return {};
        return sl_[(size_t) seq].dp;
    }
    engine_stats stats() const override { return st_; }
    // the native vision encoder (src/nvit) borrows prefetch arena 0 of every GPU as its activations
    // between request steps (fn_model::borrow_arenas: 2 x 527..554 MiB on the P100s, nvit needs <= 325 MiB per GPU at
    // 2048 image tokens), so the Flash-Next byte plan keeps no VRAM for the encoder. Empty while a step runs (the
    // encoder then uses its own scratch). P100E_FN_NVIT_LEND=0: never lend.
    bool can_lend() const override {
        const char * e = getenv("P100E_FN_NVIT_LEND");
        return !(e && atoi(e) == 0) && m_->can_borrow_arenas();
    }
    std::vector<lent_mem> lend_scratch() override {
        std::vector<lent_mem> v;
        if (!can_lend()) return v;
        std::shared_ptr<void> lease = gate_.try_lend();
        if (!lease) return v;
        for (const auto & b : m_->borrow_arenas()) v.push_back({b.dev, b.p, b.bytes, lease});
        return v;
    }
    void print_mem(const char * tag) const override {
        for (int d : p_.devices) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess)
                fprintf(stderr, "engine_fn %s: GPU %d free %zu MiB of %zu MiB\n", tag, d, fr >> 20, tot >> 20);
        }
    }

private:
    enum class op { none, prefill, decode, keep, draft };
    // per sequence (slot) state; sequence s = fn_model slot s
    struct slot_st {
        bool open = false;
        uint64_t used = 0;                 // tick_ of its last close (a new sequence takes the least recently used slot)
        std::vector<int32_t> toks, step;
        std::vector<float> dp;             // draft_probs()
        op last = op::none;
        std::vector<int> plan;             // this prompt's checkpoint positions
        int pin_at = -1;                   // the system prompt's end in this prompt (a pinned checkpoint there)
        int arm_k = 99;                    // P100E_FN_MTP_ARMS: this request's draft cap and tau (-1: unset)
        float arm_tau = -1.0f;
        // prompt-lookup drafts (fn_lookup.h): the index, how many of toks it still matches, and the pending step's
        // source (lookup or MTP), bucket and draft count (resolved in keep())
        fn_lookup lk;
        size_t lk_valid = 0;
        std::vector<int32_t> lk_prop;
        bool lk_src = false;
        int lk_b = 0, lk_n = 0;
    };
    std::vector<slot_st> sl_;
    uint64_t tick_ = 0;
    int force_slot_ = -1;   // warm-up: the slot the next open takes
    void check(int seq) const { if (seq < 0 || seq >= (int) sl_.size() || !sl_[(size_t) seq].open) throw std::runtime_error("fn: bad sequence"); }
    slot_st & sel_(int seq) { check(seq); m_->use_slot(seq); return sl_[(size_t) seq]; }
    // a free slot: the warm-up's forced one; else the free slot whose GPU rows hold the best cached resume point for
    // these keys; else the least recently used free slot (one slot: 0 while it is free)
    int pick_slot_(const std::vector<uint64_t> * keys) {
        const int n = (int) sl_.size();
        if (force_slot_ >= 0) return force_slot_ < n && !sl_[(size_t) force_slot_].open ? force_slot_ : -1;
        if (keys && cc_ && n > 1 && !keys->empty()) {
            const int b = cc_->best_slot(*keys);
            if (b >= 0 && b < n && !sl_[(size_t) b].open) return b;
        }
        int best = -1;
        for (int s = 0; s < n; ++s)
            if (!sl_[(size_t) s].open && (best < 0 || sl_[(size_t) s].used < sl_[(size_t) best].used)) best = s;
        return best;
    }
    void ck_save_(int s) { if (cc_) cc_->checkpoint(s, m_->n_past() == sl_[(size_t) s].pin_at); }
    // a message start (split token); an image row's key (bit 63) never is one
    bool is_split_(uint64_t k) const {
        return (k >> 63) == 0 && std::find(p_.split_tokens.begin(), p_.split_tokens.end(), (int32_t) k) != p_.split_tokens.end();
    }
    // after the lock, free VRAM per GPU vs the lock (anything else on the GPU counts too: the vision
    // encoder). A drop of more than P100E_FN_VRAM_TOL_MB (default 16) is logged loudly, again at every new low; never fatal.
    std::vector<size_t> lock_free_, lock_tot_, low_free_;
    int64_t steps_since_check_ = 0;
    void vram_check_(const char * where) {
        if (!vram::locked() || lock_free_.empty() || vram::guard_level() <= 0) return;
        static const size_t tol = (size_t) std::max(0, getenv("P100E_FN_VRAM_TOL_MB") ? atoi(getenv("P100E_FN_VRAM_TOL_MB")) : 16) << 20;
        int prev = 0;
        cudaGetDevice(&prev);
        for (size_t i = 0; i < p_.devices.size() && i < lock_free_.size(); ++i) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(p_.devices[i]) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) continue;
            if (fr + tol < lock_free_[i] && fr + ((size_t) 4 << 20) < low_free_[i]) {
                low_free_[i] = fr;
                vram::st().drift_events++;
                fprintf(stderr, "VRAM GUARD: GPU %d free %zu MiB is %zu MiB below the lock (%zu MiB) after %s (context %zu rows)\n",
                        p_.devices[i], fr >> 20, (lock_free_[i] - fr) >> 20, lock_free_[i] >> 20, where, sl_[(size_t) m_->slot()].toks.size());
                fflush(stderr);
            }
        }
        cudaSetDevice(prev);
    }
    // P100E_FN_SHORT_READ: unset / 0 = off, 1 = 64 tokens, N > 1 = N tokens; P100E_FN_SHORT_READ_ROWS=r (test): windows of
    // min(r, verify rows), 1 = token by token. Test hook P100E_FN_SHORT_READ_CTL=<file> holding "N [r]": read at every
    // prefill (A/B arms in one process); a missing or empty file = the env values
    static void short_read_cfg_(int & n, int & rows) {
        auto norm = [](int v) { return v == 1 ? 64 : std::max(0, v); };
        static const int env_n = getenv("P100E_FN_SHORT_READ") ? norm(atoi(getenv("P100E_FN_SHORT_READ"))) : 0;
        static const int env_r = getenv("P100E_FN_SHORT_READ_ROWS") ? atoi(getenv("P100E_FN_SHORT_READ_ROWS")) : 0;
        static const char * ctl = getenv("P100E_FN_SHORT_READ_CTL");
        n = env_n;
        int r = env_r;
        if (ctl && *ctl)
            if (FILE * f = fopen(ctl, "r")) {
                int a = -1, b = 0;
                const int got = fscanf(f, "%d %d", &a, &b);
                fclose(f);
                if (got >= 1) { n = norm(a); r = got >= 2 ? b : 0; }
            }
        if (r > 0) rows = std::min(rows, r);
    }
    // a request step that throws leaves the model and the cache consistent (see seq_open)
    // every request step owns the prefetch arenas (lend_gate busy scope): it waits for a lease the
    // vision encoder still holds, and no lease is handed out while it runs
    // seqs: the sequences of the step (each recovered on a failure; engine_seq_error changed nothing and passes through)
    template <typename F> void guard_(const std::vector<int> & seqs, F && f) {
        lend_gate::busy_scope busy(gate_);
        try { f(); } catch (const engine_fatal_error &) { throw; } catch (const engine_seq_error &) { throw; } catch (...) {
            for (int s : seqs) if (s >= 0 && s < (int) sl_.size()) recover_(s);
            throw;
        }
    }
    void recover_(int s) noexcept {
        fprintf(stderr, "engine_fn: request failed: conversation cache entries on the model's rows dropped, model reset (slot %d)\n", s);
        try { m_->use_slot(s); } catch (...) {}
        try { if (cc_) cc_->abandon(s); } catch (...) {}
        try { m_->reset(); if (m_->has_mtp()) m_->mtp_h_zero(); } catch (const std::exception & e) {
            fprintf(stderr, "engine_fn: model reset after the failure failed too: %s\n", e.what());
        } catch (...) {}
        slot_st & S = sl_[(size_t) s];
        S.plan.clear();
        S.lk_valid = 0; S.lk_n = 0;
        S.toks.clear();
        S.step.clear();
        S.last = op::none;
    }
    // test hook P100E_FN_TEST_THROW=<site>:<n> (site open / prefill / decode): the n-th call at that site throws, once
    static void test_throw_(const char * site) {
        static const char * e = getenv("P100E_FN_TEST_THROW");
        if (!e || !*e) return;
        static int calls[3] = {0, 0, 0};
        const char * names[3] = {"open", "prefill", "decode"};
        for (int i = 0; i < 3; ++i) {
            const size_t l = strlen(names[i]);
            if (strcmp(site, names[i]) == 0 && strncmp(e, names[i], l) == 0 && e[l] == ':' && ++calls[i] == atoi(e + l + 1))
                throw std::runtime_error(std::string("engine_fn: test exception at ") + site + " (P100E_FN_TEST_THROW)");
        }
    }
    // budget = p.conv_cache_mb, else P100E_FN_CONV_CACHE_MIB, else half the RAM free after the
    // load above the host-RAM reserve (src/ram_guard.h), at most 8192 MiB; 0 (or --p100e-cache 0 / ckpt budget 0) = off
    void conv_cache_init_() {
        if (!p_.cache || !p_.pipe_nodes.empty() || p_.ckpt_budget_mb == 0) return;
        int64_t mb = p_.conv_cache_mb;
        if (mb < 0) if (const char * e = getenv("P100E_FN_CONV_CACHE_MIB"); e && *e) mb = atoll(e);
        int n = p_.conv_cache_n;
        if (n <= 0) n = getenv("P100E_FN_CONV_CACHE_N") ? atoi(getenv("P100E_FN_CONV_CACHE_N")) : 4;
        n = std::max(1, n);
        const int64_t reserve = ram_reserve_mb(-1);
        const uint64_t avail = ram_available_bytes();
        if (mb < 0) {
            const int64_t spare = avail ? ((int64_t) (avail >> 20) - std::max<int64_t>(0, reserve)) / 2 : 2048;
            mb = std::max<int64_t>(0, std::min<int64_t>(8192, spare));
        }
        if (mb == 0) { fprintf(stderr, "engine_fn: conversation cache off (budget 0)\n"); return; }
        // reserve the whole budget once (pinned, every page touched) so the process RAM is flat from
        // here on; P100E_FN_CONV_CACHE_RESERVE=0 = the lazy growth of before. Must fit above the RAM reserve, else shrink.
        {
            const char * rs = getenv("P100E_FN_CONV_CACHE_RESERVE");
            if (!(rs && *rs && atoi(rs) == 0)) {
                const int64_t room = avail ? (int64_t) (avail >> 20) - std::max<int64_t>(0, reserve) : mb;
                if (room < mb) {
                    fprintf(stderr, "engine_fn: conversation cache reservation shrunk %lld -> %lld MiB (RAM free %.0f MiB, reserve %lld MiB)\n",
                            (long long) mb, (long long) std::max<int64_t>(0, room), avail / 1048576.0, (long long) reserve);
                    mb = std::max<int64_t>(0, room);
                }
                if (mb < 64) { fprintf(stderr, "engine_fn: conversation cache off (no room above the RAM reserve)\n"); return; }
                fprintf(stderr, "engine_fn: before reservation: %s\n", proc_mem_summary().c_str());
                const auto t0 = std::chrono::steady_clock::now();
                const char * err = nullptr;
                if (!fn_arena()) fn_arena() = fn_host_arena::create((size_t) mb << 20, &err);
                if (fn_arena()) {
                    mb = (int64_t) (fn_arena()->size() >> 20);
                    fprintf(stderr, "engine_fn: conversation cache reserved %lld MiB pinned in %.1f s; after: %s\n", (long long) mb,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), proc_mem_summary().c_str());
                } else {
                    fprintf(stderr, "engine_fn: conversation cache reservation failed (%s); growing lazily\n", err ? err : "?");
                }
            } else {
                fprintf(stderr, "engine_fn: conversation cache reservation off (P100E_FN_CONV_CACHE_RESERVE=0): grows lazily\n");
            }
        }
        n = std::max(n, (int) sl_.size());   // (every slot's active conversation counts)
        const int pins = getenv("P100E_FN_CONV_PINS") ? std::max(0, atoi(getenv("P100E_FN_CONV_PINS"))) : 2;
        cc_ = std::make_unique<fn_conv_cache>(*m_, (size_t) mb << 20, n, reserve, pins);
        fprintf(stderr, "engine_fn: conversation cache %lld MiB for up to %d conversations + %d pinned system prompts (%.1f KiB per "
                "parked row, %.0f MiB RAM free, reserve %lld MiB)\n", (long long) mb, n, pins, m_->row_bytes() / 1024.0, avail / 1048576.0,
                (long long) reserve);
    }
    // a text prompt: the conversation cache restores the best checkpoint of any kept conversation (or resets)
    int conv_open_(int s, const std::vector<uint64_t> & keys) {
        slot_st & S = sl_[(size_t) s];
        auto & toks_ = S.toks; auto & step_ = S.step; op & last_ = S.last; size_t & lk_valid_ = S.lk_valid; int & lk_n_ = S.lk_n;
        const int n = cc_->open(s, keys, S.pin_at);
        if (fn_arena() || getenv("P100E_FN_CONV_CACHE_LOG")) {   // one line per request, the numbers the flat-RAM check reads
            const auto cs = cc_->get();
            fprintf(stderr, "engine_fn: conv cache: %d entries, %d ckpts, %zu MiB used, arena %zu/%zu MiB free, %zu heap fallbacks, %lld ckpts skipped, %lld parks dropped, %lld pool-short evictions; %s\n",
                    cs.entries, cs.ckpts, cs.bytes >> 20, cs.arena_free >> 20, cs.arena_bytes >> 20, cs.arena_miss, (long long) cs.cks_skipped,
                    (long long) cs.parks_dropped, (long long) cs.frag_evicts, proc_mem_summary().c_str());
        }
        // seq_tokens: an image row is -1 (engine.h)
        auto tok = [](uint64_t k) { return (k >> 63) ? (int32_t) -1 : (int32_t) k; };
        {   // prompt-lookup index: it still matches the fed tokens this restore keeps
            size_t same = 0;
            while (same < toks_.size() && same < (size_t) n && toks_[same] == tok(keys[same])) ++same;
            lk_valid_ = std::min(lk_valid_, same); lk_n_ = 0;
        }
        if (n == 0) {
            m_->reset();
            if (m_->has_mtp()) m_->mtp_h_zero();
            toks_.clear();
            cs_.misses++;
        } else {
            toks_.resize((size_t) n);
            for (int i = 0; i < n; ++i) toks_[(size_t) i] = tok(keys[(size_t) i]);
            cs_.hits++; cs_.rows_reused += n;
        }
        step_.clear();
        last_ = op::none;
        return n;
    }
    void reset_(int s) {   // (the model is on slot s)
        slot_st & S = sl_[(size_t) s];
        if (cc_) cc_->reset(s);   // the parked conversations copy the rows they still need first
        S.plan.clear();
        S.lk_valid = 0; S.lk_n = 0;
        m_->reset();
        if (m_->has_mtp()) m_->mtp_h_zero();
        S.toks.clear();
        S.step.clear();
        S.last = op::none;
    }

    engine_fn_params p_;
    lend_gate gate_;   // the prefetch arenas, request steps (owner) vs the vision encoder (borrower)
    std::unique_ptr<fn_conv_cache> cc_;    // null: no checkpoints (cache off, pipeline)
    cache_stats cs_;
    int closed_ = 0;
    int chunk_ = 512;   // rows per forward (fn_model max_t)
    engine_info info_;
    engine_stats st_;
    std::unique_ptr<fn_model> m_;
    int lk_max_ = 0;   // prompt-lookup drafts per step (0 = off); the per-sequence lookup state is in slot_st
};

} // namespace

std::unique_ptr<engine> make_engine_fn(const engine_fn_params & p) { return std::make_unique<engine_fn>(p); }

} // namespace p100e
