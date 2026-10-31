// engine_tp: server/engine.h on the multi-sequence tensor-parallel engine (tp_model sequences + tp_mtp) with a prompt
// cache.
//
// Sequences: every engine sequence is a tp_model sequence (paged KV pool shared by all, one delta-net state slot each).
// Up to n_seq are open (the server's slots); closed ones stay as idle prompt-cache entries: resident while slots /
// pages allow (cache_resident extra slots), then offloaded to pinned host RAM (tp_model::seq_offload, host budget), and
// dropped least-recently-used last.
//
// Per step the decode loop mirrors generate_mtp (src/tp_mtp.cu), split where the server's sampler decides:
//   prefill = the ubatch chunks of the main model (forward_n / forward_mm), each followed by the draft head's KV-only
//             catch-up (catchup_kv) with the sequence's carry loaded before and saved after (other sequences' runs
//             overwrite the draft head's h rows in between);
//   decode  = ONE tp_model::forward_batch_ids over [last, drafts] of every generating sequence (<= 8 rows, <= 4 per
//             sequence; each row bitwise the row of that sequence's own step), logits copied for the rows that sample;
//   keep    = tp_model::rollback of the sequence (its snapshot range in the batched step);
//   draft   = the draft head's catch-up run over the kept drafts + `next` (h = the sequence's main-model rows of the step)
//             and the chained drafts (H_SELF), adaptive length (mtp_opts) - per sequence, right after its keep.
// Greedy outputs are those of the sequence alone (rows bitwise as alone; MTP drafts only decide how many rows a step
// verifies); sampled outputs keep the exact distribution (the server's sample-and-match).
//
// Prompt cache (seq_open_cached): keys per row (token id, or vision mm_row_keys for image rows). The reuse point of an
// idle entry is the longest prefix that agrees with the new prompt AND has a known delta-net state: the entry's current
// end (decoded tokens included: a next turn that resends the conversation continues in place), or a checkpoint. A
// prompt gets checkpoints (state + draft carry, pinned host RAM, ckpt_budget) at its last ckpt_tail message starts
// (split_tokens, e.g. <|im_start|>): prefill chunks end there, so the next request that shares the conversation up to
// one of them reuses it. Reuse never starts inside an image (message starts are text). A reused prefix is computed
// with other chunk boundaries than a cold run of the same prompt, so outputs can differ within rounding from a cold run.
//
// Disk tier (--p100e-cache-dir, server/disk_tier.h): an idle offloaded entry that would be DROPPED
// because the host budget is full is written to disk instead (spill; on a background thread: the engine thread only
// detaches its pinned host copy, ~ms), its row keys stay in RAM and seq_open_cached matches them like a RAM entry's;
// a hit reads it back (disk -> pinned host RAM, then the usual restore to the GPU; this read runs on the engine thread).
// Idle entries still in RAM are written at shutdown (P100E_DISK_EXIT_S), and the directory is listed at startup, so
// the cache survives a restart; files of another model / KV layout / numerics are refused (left in place). Least
// recently used files are deleted past --p100e-cache-disk-mb. Entries with image rows are never written (dropped).
//
// Failure handling: a prefill that saturated the f16 prefill wire is redone on the f32 wire over the sequence's whole
// history (its checkpoints are dropped); a P2P allreduce timeout makes every call throw engine_fatal_error.
#include "engine.h"
#include "ckpt_policy.h"
#include "disk_tier.h"

#include "tp_model.h"
#include "tp_mtp.h"
#include "vram_guard.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace p100e {
namespace {

using clk = std::chrono::steady_clock;

static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

static uint32_t kv_type_of(const std::string & s) {
    if (s == "f16") return fast::KV_F16;
    if (s == "q8_0") return fast::KV_Q8_0;
    if (s == "q4_0") return fast::KV_Q4_0;
    throw std::runtime_error("kv type must be f16, q8_0 or q4_0 (got '" + s + "')");
}

static constexpr uint64_t IMG_BIT = 1ull << 63;

static int env_int(const char * name, int dflt) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : dflt;
}

class engine_tp final : public engine {
public:
    explicit engine_tp(const engine_tp_params & p) : p_(p) {
        // latency switches (by environment):
        //   P100E_LCP_CKPT=N     a checkpoint at the longest prefix the prompt shares with ANY cache entry when that is
        //                        >= N rows past the reuse point (a new chat: the end of the shared system + tools
        //                        prefix; a re-rendered turn: where it diverges). 0 = off. Default 1024.
        //   P100E_CKPT_EVERY=N   also a checkpoint every N rows of a prefill (counted from the reuse point), so a long
        //                        prompt is resumable mid-way even when its message starts are all near its end. 0 = off.
        //                        Default 8192 (the sched's ckpt_every).
        //   P100E_CKPT_ROOM=0/1  a checkpoint that finds no room (host budget full of offloaded entries and no idle
        //                        checkpoint to recycle) drops the least recently used offloaded idle entry instead of
        //                        being skipped silently. Default 1.
        //   P100E_TAKEOVER_TAIL=N  reuse inside an idle entry whose rows past the shared prefix are <= N (the same
        //                        conversation re-rendered its last reply / tool step): cut it in place instead of copying
        //                        the prefix into a new sequence (no near-duplicate entry left behind). 0 = always copy.
        //                        Default 8192.
        //   P100E_TAKEOVER_ANY=0/1  1 (default): take over any entry within the tail; 0: only one the
        //                        prompt still agrees with past its last message start (the same conversation), so chats
        //                        that only share a long system / tools prefix are copied and keep their own tails.
        lcp_min_ = env_int("P100E_LCP_CKPT", 1024);
        ck_every_ = env_int("P100E_CKPT_EVERY", 8192);
        ck_room_ = env_int("P100E_CKPT_ROOM", 1) != 0;
        takeover_tail_ = env_int("P100E_TAKEOVER_TAIL", 8192);
        takeover_any_ = env_int("P100E_TAKEOVER_ANY", 1) != 0;
        sys_ck_ = env_int("P100E_SYS_CKPT", 1) != 0;   // a checkpoint at the end of the system message (plan_ckpts)
        p_.ckpt_tail = ckpol::resolve_ckpt_tail(p_.ckpt_tail, getenv("P100E_CKPT_TAIL"));   // --p100e-ckpt-tail exports it
        ck_keep_lowest_ = env_int("P100E_CKPT_KEEP_LOWEST", 1) != 0;   // ck_pick: an entry's protected checkpoint is evicted last
        ck_keep_sys_ = env_int("P100E_CKPT_KEEP_SYS", 1) != 0;   // ... protected = the one at the system prompt's end (0: the lowest)
        ck_open_first_ = env_int("P100E_CKPT_OPEN_FIRST", 1) != 0;   // ck_alloc: a running chat's plain checkpoint before an idle sole protected one
        fork_open_ = env_int("P100E_FORK_OPEN", 0) != 0;   // open_cached_: a new chat may fork from a busy entry's checkpoint
        if (p.mtp_k < 0 || p.mtp_k > 3) throw std::runtime_error("mtp k must be 0..3 (verify batch <= 4)");
        if (p.n_ubatch < 16) throw std::runtime_error("ubatch must be >= 16");
        if (p.n_seq < 1 || p.n_seq > tp_model::MAX_ROWS) throw std::runtime_error("parallel sequences must be 1..8");
        const uint32_t kv = kv_type_of(p.kv_type);
        {
            gguf_file g(p.model_path);
            for (const auto & t : g.tensors) {
                info_.n_params += (uint64_t) t.nelements();
                info_.model_bytes += t.nbytes;
            }
        }
        tp_model::opts mo;
        mo.n_ctx = p.n_ctx;
        mo.max_batch = p.n_ubatch;
        mo.load_mtp = p.mtp_k > 0;
        mo.kv_type = kv;
        mo.max_seqs = p.n_seq + (p.cache ? std::max(0, p.cache_resident) : 0);
        mo.pool_tokens = -1;   // deferred: after the drafter / snapshots / prefill buffers
        mo.default_seq = false;
        mo.split = p.split;    // tensor-parallel weights per GPU (--p100e-split; empty: P100E_SPLIT or equal)
        m_ = std::make_unique<tp_model>(p.model_path, p.devices, mo);
        if (p.mtp_k > 0) {
            if (!m_->has_nextn()) throw std::runtime_error("model has no MTP (nextn) block; run with MTP off");
            d_ = std::make_unique<tp_mtp>(*m_);
            mo_.k = p.mtp_k;
            mo_.tau = p.mtp_tau;
            mo_.k_min = 1;
        }
        // snapshot rows of one batched verify step: each sequence's rows past its first (forward_batch_ids: nsnap =
        // sum(T_i - 1), T_i <= 1 + mtp_k, decode_ refuses more), so n_seq * k, at most MAX_ROWS - 1. -np 1 k 3: 3 rows
        // (224 MiB per GPU) instead of 7 (524 MiB). P100E_RB_ROWS=N overrides (N snapshot rows, for tests).
        {
            int nsnap = std::min(tp_model::MAX_ROWS - 1, p.n_seq * std::max(0, p.mtp_k));
            if (const char * e = getenv("P100E_RB_ROWS")) nsnap = std::max(0, std::min(tp_model::MAX_ROWS - 1, atoi(e)));
            m_->enable_rollback(1 + nsnap);
        }
        if (!getenv("P100E_HOST_BUDGET_MB")) m_->set_host_budget(p.host_budget_mb << 20);
        m_->prefill_setup();
        // VRAM lock: the async checkpoint staging (75 MiB per GPU on the 27B) at load, not at the first checkpoint
        if (p.cache && ck_async()) m_->reserve_ckpt_stage();
        if (p.margin_mb >= 0) m_->alloc_pool(p.pool_tokens, p.reserve_mb, (size_t) p.margin_mb);
        else m_->alloc_pool(p.pool_tokens, p.reserve_mb);
        ck_bytes_ = m_->state_bytes() * (size_t) m_->n_ranks() + (size_t) m_->n_embd() * 4;
        info_.n_vocab = m_->vocab();
        info_.n_embd = m_->n_embd();
        info_.n_ctx = p.n_ctx;
        info_.n_ubatch = p.n_ubatch;
        info_.n_prompt_call = m_->prefill_call_rows();   // P100E_PF_GEMM_ROWS: larger text prompt calls
        info_.n_seq_max = p.n_seq;
        info_.n_draft_max = p.mtp_k;
        info_.n_rows_max = tp_model::MAX_ROWS;
        info_.kv_type = p.kv_type;
        char buf[512];
        snprintf(buf, sizeof buf,
                 "p100e tp_model on %zu GPU(s), %d sequence(s) (+%d cached resident), n_ctx %d per sequence, KV pool %lld "
                 "tokens, ubatch %d, KV %s, MTP %s, prompt cache %s (checkpoints %.0f MiB each, budget %zu MiB, host %zu MiB; "
                 "lcp ckpt %d, ckpt every %d, ckpt room %d, takeover tail %d, keep sys %d, open first %d)",
                 p.devices.size(), p.n_seq, mo.max_seqs - p.n_seq, p.n_ctx, (long long) m_->pool_tokens(), p.n_ubatch,
                 p.kv_type.c_str(),
                 p.mtp_k > 0 ? (std::string("k <= ") + std::to_string(p.mtp_k) + ", tau " + std::to_string(p.mtp_tau)).c_str()
                             : "off",
                 p.cache ? "on" : "off", ck_bytes_ / 1048576.0, p.ckpt_budget_mb, m_->host_budget() >> 20, lcp_min_,
                 ck_every_, (int) ck_room_, takeover_tail_, (int) ck_keep_sys_, (int) ck_open_first_);
        info_.desc = buf;
        ck_topup();   // the first checkpoints' pinned buffers are ready before the first prompt
        dt_init();
        if (dt_on_) info_.desc += ", disk tier " + p_.cache_dir;
    }

    ~engine_tp() override {
        dt_exit();
        ck_thread_stop();
        for (auto & kv : E_) for (auto & c : kv.second.cps) ck_free(c.buf);
        for (char * b : ck_spare_) cudaFreeHost(b);
    }

    const engine_info & info() const override { return info_; }

    int seq_open() override {
        return fatal([&] { return open_fresh(); });
    }

    int seq_open_cached(const std::vector<uint64_t> & keys, int & n_cached) override {
        return fatal([&] { return open_cached(keys, n_cached); });
    }

    void seq_close(int seq) override {
        fatal([&] { close_(seq); });
    }

    const std::vector<int32_t> & seq_tokens(int seq) const override {
        static const std::vector<int32_t> none;
        const auto it = E_.find(seq);
        return it == E_.end() ? none : it->second.toks;
    }

    bool seq_keep(int seq, int n) override {
        return fatal([&] { return seq_keep_(seq, n); });
    }
    void prefill(int seq, const std::vector<int32_t> & tokens, bool want_logits, decode_res & out) override {
        fatal([&] {
            prompt_piece t;
            t.tokens = tokens;
            prefill_(seq, {t}, want_logits, out);
        });
    }
    void prefill_mm(int seq, const std::vector<prompt_piece> & pieces, bool want_logits, decode_res & out) override {
        fatal([&] { prefill_(seq, pieces, want_logits, out); });
    }
    void decode(const std::vector<decode_req> & reqs, std::vector<decode_res> & out) override {
        fatal([&] { decode_(reqs, out); });
    }
    void keep(int seq, int n_keep) override {
        fatal([&] { keep_(seq, n_keep); });
    }
    std::vector<int32_t> draft(int seq, int32_t next, int k_max) override {
        return fatal([&] { return draft_(seq, next, k_max); });
    }
    void draft_batch(const std::vector<draft_req> & reqs, std::vector<std::vector<int32_t>> & out) override {
        fatal([&] { draft_batch_(reqs, out); });
    }
    std::vector<float> draft_probs(int seq) const override {
        auto it = E_.find(seq);
        return it == E_.end() ? std::vector<float>{} : it->second.dp;
    }

    engine_stats stats() const override { return st_; }
    cache_stats cstats() const override {
        cache_stats c = cs_;
        c.entries = c.offloaded = c.ckpts = 0;
        for (const auto & kv : E_) {
            if (kv.second.open) continue;
            c.entries++;
            if (!m_->seq_resident(kv.first)) c.offloaded++;
        }
        for (const auto & kv : E_) c.ckpts += (int) kv.second.cps.size();
        c.host_bytes = m_->host_used();
        c.disk_entries = dt_n_.load();
        c.disk_bytes = (size_t) dt_bytes_.load();
        c.pool_tokens = m_->pool_tokens();
        c.free_tokens = m_->free_tokens();
        return c;
    }
    void print_mem(const char * tag) const override { m_->print_mem(tag); }
    bool can_lend() const override { return m_->can_lend(); }
    std::vector<lent_mem> lend_scratch() override {
        std::vector<lent_mem> v;
        for (const auto & s : m_->idle_scratch()) v.push_back({s.dev, s.p, s.bytes, s.lease});
        return v;
    }

    void warmup(const warmup_in & w) override { fatal([&] { warmup_(w); }); }
    std::vector<std::string> vram_report() const override { return m_->vram_budget(); }

private:
    enum class op { none, prefill, decode, keep, draft };
    // ---- startup warm-up + VRAM lock ----
    // Runs the server's own engine calls (as the slot loop makes them) through every path at its largest size, so every
    // lazy device allocation (CUDA graphs per step shape and state slot, kernel code, cuBLAS / library workspaces, the
    // host pinned staging of the paths) happens now. Afterwards every cache entry it made is dropped and the device
    // state is reset to load-time zeros (tp_model::scrub_after_warmup, tp_mtp::scrub), so the first real request sees
    // what a fresh load gives, and VRAM is locked: vram_check() compares free memory with the value here after each
    // request and logs (P100E_ALLOC_GUARD=2: aborts) when it dropped.
    void warmup_(const warmup_in & w) {
        if (w.text.size() < 16) throw std::runtime_error("warmup: needs some text tokens");
        // the warm-up's entries never reach the disk tier, and its prompts never match a disk entry
        dt_warm_ = true;
        struct unwarm { bool & b; ~unwarm() { b = false; } } uw{dt_warm_};
        const auto t0 = clk::now();
        const int g0 = m_->n_graphs();
        const int U = p_.n_ubatch, W = std::max(info_.n_prompt_call, U);
        const int32_t sp = p_.split_tokens.empty() ? w.text[0] : p_.split_tokens[0];
        size_t ti = 0;
        auto text = [&](int n) {
            std::vector<int32_t> v;
            for (int i = 0; i < n; ++i) v.push_back(w.text[ti++ % w.text.size()]);
            return v;
        };
        auto cat = [](std::vector<int32_t> a, const std::vector<int32_t> & b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        auto keys_of = [](const std::vector<int32_t> & t) {
            std::vector<uint64_t> k;
            for (int32_t x : t) k.push_back((uint64_t) (uint32_t) x);
            return k;
        };
        auto pick = [&](const decode_res & o, int row) {
            return o.logits.empty() ? o.argmax.at(row)
                                    : (int32_t) argmax(o.logits.data() + (size_t) row * info_.n_vocab, info_.n_vocab);
        };
        // prompt rows from `from` in the server's call size (n_prompt_call rows: the PF_GEMM_ROWS grouped forward)
        auto feed = [&](int seq, const std::vector<int32_t> & toks, int from) {
            decode_res o;
            int ncall = 0;
            for (int a = from; a < (int) toks.size(); ++ncall) {
                const int b = std::min((int) toks.size(), a + W);
                prefill(seq, std::vector<int32_t>(toks.begin() + a, toks.begin() + b), ncall % 2 == 1, o);
                a = b;
            }
            return pick(o, 0);
        };
        // decode steps of every sequence in seqs: drafts, then a verify of exactly 1 + k rows (k cycles 3, 3, 2, 1, 0 for
        // one sequence; every combination over 16 steps for two; the draft list is padded with `next` when the adaptive
        // head proposed fewer, so every step shape is reached), keep() of a varying number of rows (the rollback runs),
        // argmax or host logits alternately
        auto gen = [&](const std::vector<int> & seqs, std::vector<int32_t> next, int steps) {
            static const int kpat[5] = {3, 3, 2, 1, 0};
            std::vector<decode_res> out;
            for (int s = 0; s < steps; ++s) {
                std::vector<int> kk;
                for (size_t i = 0; i < seqs.size(); ++i)
                    kk.push_back(std::min(p_.mtp_k, seqs.size() > 1 ? (s >> (2 * (int) i)) & 3 : kpat[s % 5]));
                std::vector<std::vector<int32_t>> dr;
                if (seqs.size() > 1) {
                    std::vector<draft_req> q;
                    for (size_t i = 0; i < seqs.size(); ++i) q.push_back({seqs[i], next[i], kk[i]});
                    draft_batch(q, dr);
                } else {
                    dr.push_back(draft(seqs[0], next[0], kk[0]));
                }
                std::vector<decode_req> reqs;
                for (size_t i = 0; i < seqs.size(); ++i) {
                    decode_req r;
                    r.seq = seqs[i];
                    r.tokens.push_back(next[i]);
                    for (int32_t t : dr[i]) if ((int) r.tokens.size() < 1 + kk[i]) r.tokens.push_back(t);
                    while ((int) r.tokens.size() < 1 + kk[i]) r.tokens.push_back(next[i]);
                    r.logits = (s + (int) i) % 3 == 0;
                    reqs.push_back(r);
                }
                decode(reqs, out);
                for (size_t i = 0; i < seqs.size(); ++i) {
                    const int T = (int) reqs[i].tokens.size();
                    const int nk = 1 + (s * 7 + (int) i) % T;
                    keep(seqs[i], nk);
                    next[i] = pick(out[i], nk - 1);
                }
            }
        };
        auto with_image = [&](int n_after) {
            std::vector<prompt_piece> v = w.image;
            prompt_piece t;
            t.tokens = text(n_after);
            v.push_back(t);
            return v;
        };
        int n_cached = 0;
        // A: a long prompt in W-row calls with a checkpoint at the second message start (P100E_SYS_CKPT / tail), decode
        const std::vector<int32_t> a_toks = cat(cat(cat({sp}, text(2 * W + 37)), {sp}), text(U + 5));
        const int ck_pos = 2 * W + 38;
        const int A = seq_open_cached(keys_of(a_toks), n_cached);
        if (A < 0) throw std::runtime_error("warmup: no sequence");
        gen({A}, {feed(A, a_toks, n_cached)}, 15);
        seq_close(A);
        // B: shares A's prefix up to the checkpoint: restored from it (state_load + carry), decode
        const std::vector<int32_t> b_toks =
            cat(cat(std::vector<int32_t>(a_toks.begin(), a_toks.begin() + ck_pos), {sp}), text(W / 2 + 3));
        const int B = seq_open_cached(keys_of(b_toks), n_cached);
        if (B < 0) throw std::runtime_error("warmup: no sequence");
        gen({B}, {feed(B, b_toks, n_cached)}, 10);
        const std::vector<uint64_t> b_keys = E_.at(B).keys;
        seq_close(B);
        // prompt calls of 1..8 rows (a prompt's tail chunk): the main model runs them as fused steps (a CUDA graph per
        // T, state slot and M-RoPE) and the draft head's catch-up as draft runs of T <= 4
        auto tails = [&](int s) {
            decode_res o;
            for (int n = 1; n <= 8; ++n) prefill(s, text(n), n % 2 == 0, o);
            return pick(o, 0);
        };
        // fresh sequences: each takes the free state slot, or the least recently used entry's (that entry is offloaded to
        // host RAM), so the runs cover text rows and then image rows on every slot: prompt, tails, [image, tails], decode
        const int n_slots = p_.n_seq + (p_.cache ? std::max(0, p_.cache_resident) : 0);
        for (int i = 0; i < 2 * n_slots; ++i) {
            const bool img = i >= n_slots;
            if (img && w.image.empty()) break;
            const int s = seq_open();
            if (s < 0) throw std::runtime_error("warmup: no sequence");
            decode_res o;
            prefill(s, text(W / 2 + 21 + 13 * i), false, o);
            int32_t nx = tails(s);
            if (img) {
                prefill_mm(s, with_image(17), true, o);
                nx = tails(s);
            }
            gen({s}, {nx}, 15);
            seq_close(s);
        }
        // deep context: a sequence filled to near the context limit with random KV rows (tp_model::bench_fill_kv: no
        // compute, a few seconds), then a prefill call, tails and decode steps there, so the deepest attention splits
        // (prefill fold and decode) run once; the entry is dropped at close (poisoned: its rows are not real)
        {
            const int depth = (int) std::min<int64_t>(p_.n_ctx, m_->pool_tokens()) - W - 256;
            if (depth > W && !(getenv("P100E_WARMUP_DEEP") && atoi(getenv("P100E_WARMUP_DEEP")) == 0)) {
                const int s = seq_open();
                if (s < 0) throw std::runtime_error("warmup: no sequence");
                need_pages(s, depth + W + 64);
                m_->seq_select(s);
                m_->bench_fill_kv(depth);
                {
                    ent & e = E_.at(s);
                    e.poisoned = true;
                    for (int32_t t : text(depth)) { e.keys.push_back((uint64_t) (uint32_t) t); e.toks.push_back(t); }
                }
                decode_res o;
                prefill(s, text(W), false, o);
                gen({s}, {tails(s)}, 10);
                E_.at(s).poisoned = true;
                seq_close(s);
            }
        }
        // E: B again: restored from host RAM (seq_restore_prefix), continued in place
        {
            std::vector<uint64_t> k = b_keys;
            for (int32_t t : text(40)) k.push_back((uint64_t) (uint32_t) t);
            const int s = seq_open_cached(k, n_cached);
            if (s < 0) throw std::runtime_error("warmup: no sequence");
            std::vector<int32_t> toks;
            for (uint64_t x : k) toks.push_back((int32_t) (uint32_t) x);
            gen({s}, {feed(s, toks, n_cached)}, 6);
            seq_close(s);
        }
        // F (-np > 1): every sequence open at once, batched verify steps and batched drafts, then again with image rows
        // in one of them (M-RoPE in a batched step)
        for (int round = 0; p_.n_seq > 1 && round < (w.image.empty() ? 1 : 2); ++round) {
            std::vector<int> ss;
            std::vector<int32_t> nx;
            for (int i = 0; i < p_.n_seq; ++i) {
                const int s = seq_open();
                if (s < 0) break;
                decode_res o;
                if (round == 1 && i == 0) prefill_mm(s, with_image(9), false, o);
                else prefill(s, text(64 + 37 * i), false, o);
                ss.push_back(s);
                nx.push_back(o.argmax.at(0));
            }
            gen(ss, nx, 16);
            for (int s : ss) seq_close(s);
        }
        const double t_run = secs(t0);
        const int n_gr = m_->n_graphs() - g0;
        // forget everything the warm-up cached, back to the load-time state
        {
            std::vector<int> ids;
            for (const auto & kv : E_) ids.push_back(kv.first);
            for (int id : ids) {
                if (E_.at(id).open) throw std::runtime_error("warmup: a sequence is still open");
                drop_entry(id);
            }
        }
        ck_join();
        if (d_) d_->scrub();
        m_->scrub_after_warmup();
        cs_ = cache_stats{};
        st_ = engine_stats{};
        ck_fail_ = 0;
        lock_now();
        fprintf(stderr, "engine_tp: warm-up done in %.1f s (%d CUDA graph(s) captured, %d-row prefill calls, image %s); "
                        "VRAM locked (P100E_ALLOC_GUARD=%d)\n",
                t_run, n_gr, W, w.image.empty() ? "no" : "yes", vram::guard_level());
        for (const std::string & l : m_->vram_budget()) fprintf(stderr, "VRAM budget: %s\n", l.c_str());
        fflush(stderr);
    }

    // the free memory per GPU now becomes the reference of vram_check
    void lock_now() {
        base_free_.clear();
        for (int dev : p_.devices) {
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                cudaMemGetInfo(&fr, &tot) != cudaSuccess)
                throw std::runtime_error("warmup: cudaMemGetInfo failed");
            base_free_.push_back(fr);
        }
        vram::lock();
    }

    // after a request phase: free memory per GPU vs the lock (P100E_ALLOC_GUARD: 0 off, 1 log, 2 abort; tolerance
    // P100E_ALLOC_GUARD_MB, default 16). Logs each new low once.
    void vram_check(const char * phase) {
        if (!vram::locked() || vram::guard_level() <= 0 || base_free_.size() != p_.devices.size()) return;
        static const long long tol = (getenv("P100E_ALLOC_GUARD_MB") ? atoll(getenv("P100E_ALLOC_GUARD_MB")) : 16) << 20;
        for (size_t i = 0; i < p_.devices.size(); ++i) {
            if (cudaSetDevice(p_.devices[i]) != cudaSuccess) { cudaGetLastError(); return; }
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { cudaGetLastError(); return; }
            if ((long long) fr < (long long) base_free_[i] - tol) {
                vram::st().drift_events++;
                fprintf(stderr, "VRAM GUARD: GPU %d free memory dropped %.1f MiB below the lock (%.0f MiB free now, %.0f at "
                                "the lock or the last report), after %s; engine allocations after the lock: %lld, late "
                                "graphs: %lld\n",
                        p_.devices[i], ((double) base_free_[i] - (double) fr) / 1048576.0, fr / 1048576.0,
                        base_free_[i] / 1048576.0, phase, vram::st().late_allocs.load(), vram::st().late_graphs.load());
                fflush(stderr);
                if (vram::guard_level() >= 2) { fprintf(stderr, "VRAM GUARD: P100E_ALLOC_GUARD=2: fatal\n"); abort(); }
                base_free_[i] = fr;   // the next report is a further drop
            }
        }
    }
    std::vector<size_t> base_free_;   // free bytes per GPU at the VRAM lock (lowered by each reported drop)

    struct ckpt { int pos = 0; char * buf = nullptr; bool carry = false; uint64_t lru = 0; };
    struct ent {
        bool open = false;
        std::vector<uint64_t> want;      // keys of the prompt being fed (seq_open_cached), for the rows' keys
        std::vector<uint64_t> keys;      // keys of the rows fed (size = state length)
        std::vector<int32_t> toks;       // tokens fed (-1: image rows)
        std::vector<prompt_piece> hist;  // pieces fed, for the f32-wire redo (only kept when the sequence has images)
        bool has_img = false;
        std::vector<int> ck_at;          // planned checkpoint positions of the prompt being fed (ascending)
        std::vector<ckpt> cps;           // ascending pos
        std::vector<int32_t> step;       // rows of the last decode (after keep: the kept rows)
        int row0 = 0;                    // its first row in that batched step
        op last = op::none;
        std::vector<float> dp;           // cumulative draft-head p of the latest drafts (draft_probs)
        bool draft_ok = true;            // the draft head has a row for every position
        bool poisoned = false;           // a prefill / decode / keep failed part-way: the state may not match keys,
                                         //   so close_ drops the entry instead of caching it
        uint64_t t_used = 0;
        bool disk_clean = false;         // read back from the disk tier and unchanged since: disk = its file, which
        dtier::rec disk;                 //   goes back on the disk list when the entry leaves RAM (no rewrite)
        // per-request prompt-read stats (host wall times of calls that already exist; no extra GPU sync): started by
        // open_cached, one summary line when the prefill calls have fed all of `want`
        struct req_stat {
            clk::time_point t0{};
            double open_ms = 0, pf_ms = 0, ck_ms = 0;
            int calls = 0, segs = 0, cuts = 0, rows = 0, cached = 0;
        } rq;
    };

    template <class F>
    auto fatal(F && f) -> decltype(f()) {
        try {
            return f();
        } catch (const engine_fatal_error &) {
            throw;
        } catch (const std::exception & e) {
            if (m_->ar_failed()) {
                throw engine_fatal_error(std::string("P2P allreduce timed out, the engine is unusable until the process "
                                                     "restarts: ") + e.what());
            }
            throw;
        }
    }

    ent & get(int seq) {
        auto it = E_.find(seq);
        if (it == E_.end() || !it->second.open) throw std::runtime_error("engine_tp: invalid sequence " + std::to_string(seq));
        return it->second;
    }

    int n_open() const {
        int n = 0;
        for (const auto & kv : E_) n += kv.second.open;
        return n;
    }

    // ---- cache entries: room for slots / pages ----
    // the least recently used idle entry (resident only: resident = true), or -1
    int lru_idle(bool resident) const {
        int best = -1;
        uint64_t bt = 0;
        for (const auto & kv : E_) {
            if (kv.second.open) continue;
            if (resident && !m_->seq_resident(kv.first)) continue;
            if (best < 0 || kv.second.t_used < bt) { best = kv.first; bt = kv.second.t_used; }
        }
        return best;
    }

    void drop_entry(int id) {
        auto it = E_.find(id);
        if (it == E_.end()) return;
        if (it->second.disk_clean && dt_on_) {   // its file is still valid: listed again
            D_.push_back(it->second.disk);
            dt_count();
        }
        for (auto & c : it->second.cps) ck_free(c.buf);
        E_.erase(it);
        if (d_) d_->carry_drop(id);
        m_->seq_free(id);
    }

    // the least recently used idle offloaded entry, or -1
    int lru_offloaded() const {
        int o = -1;
        uint64_t bt = 0;
        for (const auto & kv : E_)
            if (!kv.second.open && !m_->seq_resident(kv.first) && (o < 0 || kv.second.t_used < bt)) {
                o = kv.first; bt = kv.second.t_used;
            }
        return o;
    }

    // an idle offloaded entry leaves host RAM: written to the disk tier when it is on and the entry can be saved (an
    // entry read back from disk and unchanged only goes back on the disk list), else dropped
    void release_offloaded(int o) {
        if (dt_on() && !E_.at(o).disk_clean && dt_spill(o)) return;
        drop_entry(o);
    }

    // an idle resident entry off the GPU: to host RAM when the budget allows, else dropped
    void evict_one(int id) {
        bool off = false;
        if (p_.cache) {
            try {
                m_->seq_offload(id);
                off = true;
            } catch (const std::exception &) {
                // host budget (or pinned allocation): drop the least recently used offloaded entries and retry once
                while (true) {
                    const int o = lru_offloaded();
                    if (o < 0) break;
                    release_offloaded(o);   // to the disk tier, else dropped
                    try { m_->seq_offload(id); off = true; break; } catch (const std::exception &) {}
                }
            }
        }
        if (!off) drop_entry(id);
    }

    void need_slot() {
        while (m_->free_slots() == 0) {
            const int v = lru_idle(true);
            if (v < 0) throw std::runtime_error("no free sequence slot");
            evict_one(v);
        }
    }

    // pages so that sequence `seq` can grow to n positions (+ the draft head's lookahead); a full pool throws
    // engine_seq_error (nothing of the sequence changed: a batched caller fails it alone)
    void need_pages(int seq, int n) {
        const int ps = m_->page_size();
        n = std::min(m_->n_ctx(), n + 8);
        const int need = (n + ps - 1) / ps - m_->seq_pages(seq);
        while (need > m_->free_pages()) {
            const int v = lru_idle(true);
            if (v < 0) throw engine_seq_error(seq, "KV pool full (" + std::to_string(m_->free_tokens()) + " free positions)");
            evict_one(v);
        }
    }

    int open_fresh() {
        if (n_open() >= p_.n_seq) return -1;
        need_slot();
        const int id = m_->seq_create();
        ent e;
        e.open = true;
        e.draft_ok = d_ != nullptr;
        e.t_used = ++tick_;
        E_[id] = std::move(e);
        if (d_) d_->carry_drop(id);   // a stale carry of an earlier sequence with this id
        return id;
    }

    // planned checkpoints: the last ckpt_tail message starts in (from, P)
    std::vector<int> plan_ckpts(const std::vector<uint64_t> & keys, int from) const {
        std::vector<int> v;
        if (p_.cache && ck_every_ > 0) {   // P100E_CKPT_EVERY: every N rows from the reuse point (outside images)
            for (int x = from + ck_every_; x < (int) keys.size() - 1; x += ck_every_) {
                int y = x;
                while (y > from && (keys[y] & IMG_BIT) && (keys[y - 1] & IMG_BIT)) --y;
                if (y > from && (v.empty() || v.back() != y)) v.push_back(y);
            }
        }
        // P100E_SYS_CKPT: the second message start (the end of the system message, tools included), shared by every
        // chat with the same system + tools prefix: a new chat, or a chat whose history was compacted, resumes there
        // instead of at the last P100E_CKPT_EVERY point or row 0 ('reuse 0, shared prefix 11753')
        if (p_.cache && sys_ck_) {
            const int sp = ckpol::sys_pos(keys, p_.split_tokens, IMG_BIT);   // -1: none (the eviction protects it: ck_keep_idx)
            if (sp > from) v.push_back(sp);
        }
        std::vector<int> t = plan_tail(keys, from);
        v.insert(v.end(), t.begin(), t.end());
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    }

    std::vector<int> plan_tail(const std::vector<uint64_t> & keys, int from) const {
        std::vector<int> v;
        if (!p_.cache || p_.ckpt_tail <= 0 || p_.split_tokens.empty()) return v;
        for (int i = (int) keys.size() - 1; i > from && (int) v.size() < p_.ckpt_tail; --i) {
            if (keys[i] & IMG_BIT) continue;
            const int32_t t = (int32_t) keys[i];
            if (std::find(p_.split_tokens.begin(), p_.split_tokens.end(), t) != p_.split_tokens.end()) v.push_back(i);
        }
        std::reverse(v.begin(), v.end());
        return v;
    }

    // P100E_LCP_CKPT: a planned checkpoint at the longest prefix the prompt shares with any entry (from = the reuse
    // point), never inside an image (backed off to the image's first row) and never at the prompt's last row
    void add_lcp_ckpt(ent & e, const std::vector<uint64_t> & keys, int from, int lcp) const {
        if (!p_.cache || lcp_min_ <= 0) return;
        int x = std::min(lcp, (int) keys.size() - 1);
        while (x > 0 && (keys[x] & IMG_BIT) && (keys[x - 1] & IMG_BIT)) --x;
        if (x - from < lcp_min_) return;
        auto it = std::lower_bound(e.ck_at.begin(), e.ck_at.end(), x);
        if (it == e.ck_at.end() || *it != x) e.ck_at.insert(it, x);
    }

    // one log line when the prompt shares more with the cache than the reuse point (the rows in between are fed again)
    void log_lcp(int c, int lcp, int P, bool takeover) const {
        fprintf(stderr, "engine_tp: prompt cache: reuse %d, shared prefix %d of %d rows (%s)%s\n", c, lcp, P,
                lcp_min_ > 0 && lcp - c >= lcp_min_ ? "checkpoint planned there" : "no checkpoint planned",
                takeover ? ", entry cut in place" : "");
    }

    // "reuse 0, shared prefix N": why no entry (RAM or disk) could serve the shared prefix from a checkpoint. Runs only on
    // that rare path (a full key compare per entry); busy entries are scanned too, they are skipped by the reuse rule
    void log_why_no_ckpt(const std::vector<uint64_t> & keys, int lcp) const {
        const int P = (int) keys.size();
        auto lcp_of = [&](const std::vector<uint64_t> & k) {
            int l = 0;
            const int lim = std::min((int) k.size(), P);
            while (l < lim && k[l] == keys[l]) ++l;
            return l;
        };
        int bid = -1, bl = 0, iid = -1, il = 0;   // best entry overall / best idle RAM entry
        for (const auto & kv : E_) {
            const int l = lcp_of(kv.second.keys);
            if (l > bl) { bl = l; bid = kv.first; }
            if (!kv.second.open && l > il) { il = l; iid = kv.first; }
        }
        int di = -1, dl = 0;
        for (size_t i = 0; i < D_.size(); ++i) {
            const int l = lcp_of(D_[i].keys);
            if (l > dl) { dl = l; di = (int) i; }
        }
        if (di >= 0 && dl > bl) {
            const auto & d = D_[di];
            int n_le = 0;
            for (const auto & c : d.cks) if (c.pos <= std::min(dl, P - 1)) ++n_le;
            fprintf(stderr, "engine_tp: prompt cache: no checkpoint for the shared prefix %d: best match is a DISK entry (%zu rows, "
                            "%zu checkpoints, lowest %d, highest %d, %d at or below the shared length), not reused (read-back not "
                            "worth it or failed)\n", dl, d.keys.size(), d.cks.size(), d.cks.empty() ? -1 : (int) d.cks.front().pos,
                    d.cks.empty() ? -1 : (int) d.cks.back().pos, n_le);
            return;
        }
        if (bid < 0) {
            fprintf(stderr, "engine_tp: prompt cache: no checkpoint for the shared prefix %d: no RAM entry shares rows (cache off or "
                            "the match is on disk only)\n", lcp);
            return;
        }
        const ent & e = E_.at(bid);
        int n_le = 0;
        for (const auto & c : e.cps) if (c.pos <= std::min(bl, P - 1)) ++n_le;
        const char * why = e.open ? "entry is OPEN (busy, skipped by the reuse rule)"
                         : e.cps.empty() ? "entry has NO checkpoints"
                         : n_le == 0 ? "every checkpoint of the entry is PAST the shared length"
                                     : "entry has a usable checkpoint (unexpected)";
        fprintf(stderr, "engine_tp: prompt cache: no checkpoint for the shared prefix %d: best entry %d shares %d (%zu rows): %s; "
                        "%zu checkpoint(s), lowest %d, highest %d, %d at or below the shared length; %s%s%s",
                lcp, bid, bl, e.keys.size(), why, e.cps.size(), e.cps.empty() ? -1 : e.cps.front().pos,
                e.cps.empty() ? -1 : e.cps.back().pos, n_le, e.open ? "open" : "idle",
                m_->seq_resident(bid) ? ", resident on GPU" : ", offloaded to host RAM", e.disk_clean ? ", also on disk" : "");
        if (e.open && iid >= 0 && iid != bid)
            fprintf(stderr, "; best idle entry %d shares %d, %zu checkpoint(s)", iid, il, E_.at(iid).cps.size());
        fprintf(stderr, "\n");
    }

    int open_cached(const std::vector<uint64_t> & keys, int & n_cached) {
        const auto t_open = clk::now();
        const int id = open_cached_(keys, n_cached);
        if (prof_) fprintf(stderr, "PFPROF open_cached: %d of %zu rows reused, %.1f ms\n", n_cached, keys.size(), 1e3 * secs(t_open));
        if (id >= 0) {
            auto it = E_.find(id);
            if (it != E_.end()) {
                it->second.rq = ent::req_stat();
                it->second.rq.t0 = t_open;
                it->second.rq.open_ms = 1e3 * secs(t_open);
                it->second.rq.cached = n_cached;
            }
        }
        return id;
    }
    // P100E_PREFILL_PROF=1: per-request prefill breakdown on stderr (segments, forward / MTP catch-up / checkpoint ms)
    bool prof_ = getenv("P100E_PREFILL_PROF") && atoi(getenv("P100E_PREFILL_PROF")) != 0;

    // no entry to reuse (or none usable): a fresh sequence, with the checkpoints this prompt plans
    int open_miss(const std::vector<uint64_t> & keys, int lcp) {
        cs_.misses++;
        const int id = open_fresh();
        if (id >= 0) {
            ent & e = E_.at(id);
            e.want = keys;
            e.ck_at = plan_ckpts(keys, 0);
            add_lcp_ckpt(e, keys, 0, lcp);
            if (lcp >= 1024) { log_lcp(0, lcp, (int) keys.size(), false); log_why_no_ckpt(keys, lcp); }
        }
        return id;
    }

    int open_cached_(const std::vector<uint64_t> & keys, int & n_cached, bool from_disk = true) {
        n_cached = 0;
        if (n_open() >= p_.n_seq) return -1;
        dt_finish(dt_w_.poll());
        const int P = (int) keys.size();
        int best = -1, best_c = 0, best_ck = -1, best_l = 0;
        bool best_busy = false;
        int lcp = 0;   // the longest prefix shared with any entry (P100E_LCP_CKPT)
        if (p_.cache) {
            for (auto & kv : E_) {
                const ent & e = kv.second;
                // P100E_FORK_OPEN: a busy (open) entry is a source too, at one of its checkpoints only (its end is
                // still being written; an entry with image rows is skipped: its piece list is not final while it runs)
                const bool busy = e.open;
                if (busy && (!fork_open_ || e.has_img)) continue;
                const int len = (int) e.keys.size();
                int l = 0;
                const int lim = std::min(len, P);
                while (l < lim && e.keys[l] == keys[l]) ++l;
                lcp = std::max(lcp, l);
                int c = 0, ck = -1;
                if (!busy && l == len && len <= P - 1) c = len;   // in place (the entry's end, decoded tokens included)
                for (int i = (int) e.cps.size() - 1; i >= 0; --i)
                    if (e.cps[i].pos <= std::min(l, P - 1) && e.cps[i].pos > c && (!busy || e.cps[i].pos < len)) {
                        c = e.cps[i].pos; ck = i; break;
                    }
                if (c > best_c) { best = kv.first; best_c = c; best_ck = ck; best_l = l; best_busy = busy; }
            }
        }
        // disk tier: the same reuse rule over the disk entries' keys; a disk entry that beats every RAM entry by enough
        // rows to pay for its read (P100E_DISK_MIN_ROWS, read MB/s vs prefill rows/s) is read back into host RAM as an
        // idle offloaded entry, then the match runs again (RAM only) and reuses it like any other entry
        if (p_.cache && dt_on() && !D_.empty()) {
            int di = -1;
            dtier::hit dh;
            for (size_t i = 0; i < D_.size(); ++i) {
                const dtier::hit h = dtier::reuse_point(D_[i].keys, D_[i].cks, keys);
                lcp = std::max(lcp, h.l);
                if (h.c > dh.c) { dh = h; di = (int) i; }
            }
            if (from_disk && di >= 0 && dh.c > best_c && dt_worth(dh.c - best_c, D_[di].bytes)) {
                if (dt_load((size_t) di) >= 0) return open_cached_(keys, n_cached, false);
            }
        }
        if (best < 0) return open_miss(keys, lcp);
        int id = best;
        bool forked = false;
        try {
            return reuse_(keys, n_cached, best, best_c, best_ck, best_l, lcp, id, forked, best_busy);
        } catch (...) {
            // a throw while the entry is reused (pages, restore, truncate, checkpoint load) must not leave it open with
            // no slot owning it (leaked until restart): its state may be half-restored, so it is dropped; a fork's
            // source keeps its rows and goes back to idle
            try {
                if (forked) {
                    auto s = E_.find(best);
                    if (s != E_.end() && !best_busy) s->second.open = false;   // a busy source stays the running request's
                    if (E_.count(id)) drop_entry(id); else m_->seq_free(id);
                } else if (!best_busy) {
                    drop_entry(best);
                }
            } catch (...) {}
            throw;
        }
    }

    // the cache hit path of open_cached_: entry best, reused at best_c (id / forked are set as soon as they change, for
    // the caller's cleanup on a throw)
    int reuse_(const std::vector<uint64_t> & keys, int & n_cached, int best, int best_c, int best_ck, int best_l, int lcp,
               int & id, bool & forked, bool src_busy) {
        const int P = (int) keys.size();
        // reuse at c: the entry's own end (c == len: the same conversation goes on, the entry is taken over), or a
        // checkpoint inside it (c < len: another request shares a prefix - its rows are COPIED into a new sequence so the
        // entry stays for its own conversation; taken over only when there is no room for the copy)
        const int c = best_c;
        const int len = (int) E_.at(best).keys.size();
        E_.at(best).open = true;   // not evicted while room is made below (a busy source already is)
        // the same conversation re-rendered its tail (a reply / tool step): the entry's rows past the shared prefix are
        // few, so it is cut in place - a copy would leave an abandoned near-duplicate filling the host RAM
        // Same conversation = the prompt still agrees with the entry past its last message start; another chat that only
        // shares the system / tools prefix diverges before it and gets a copy, so two such chats do not cut each
        // other's tails every turn (P100E_TAKEOVER_ANY=0; the default 1 takes over any entry within the tail)
        const bool takeover = !src_busy && c < len && takeover_tail_ > 0 && len - best_l <= takeover_tail_ &&
                              (takeover_any_ || best_l > last_msg_start(E_.at(best).keys));
        if (c < len && !takeover) {
            try {
                const int ps = m_->page_size();
                // seq_fork handles both resident (D2D) and offloaded (direct H2D prefix) sources without restoring best
                need_slot();
                make_pages((c + ps - 1) / ps + 1);
                id = m_->seq_fork(best, c);
                forked = true;
            } catch (const std::exception & ex) {
                if (src_busy) {   // the running request keeps its sequence: this prompt starts from row 0
                    fprintf(stderr, "engine_tp: prompt cache: no room to copy %d rows from busy entry %d (%s): fresh sequence\n",
                            c, best, ex.what());
                    return open_miss(keys, lcp);
                }
                fprintf(stderr, "engine_tp: prompt cache: no room to copy %d rows (%s): the entry is taken over\n", c, ex.what());
            }
        }
        ent & src = E_.at(best);
        if (forked) {
            ent ne;
            ne.keys.assign(src.keys.begin(), src.keys.begin() + c);
            ne.toks.assign(src.toks.begin(), src.toks.begin() + c);
            ne.hist = src.hist;
            ne.has_img = src.has_img;
            cut_hist(ne, c);
            ne.draft_ok = src.draft_ok;
            // the checkpoints of the shared prefix move with the copy: the source is most often the abandoned branch
            // of the same conversation (a re-rendered tool loop or reply), dropped first by LRU, and its checkpoints
            // (the previous reply's start) would go with it, so the next turn found no cache point and re-prefilled
            // (a busy source keeps all its checkpoints: the running request needs them, and a copy would cost a
            // 150 MiB buffer each; the new chat finds the system-prompt checkpoint in the source while it lives)
            if (src_busy) {
                fprintf(stderr, "engine_tp: prompt cache: forked %d rows from BUSY entry %d at its checkpoint (shared prefix %d, "
                                "%d rows in the source)\n", c, best, best_l, len);
            } else {
                for (auto it = src.cps.begin(); it != src.cps.end();) {
                    if (it->pos <= c) { ne.cps.push_back(*it); it = src.cps.erase(it); } else ++it;
                }
                src.open = false;   // the source stays an idle entry
                src.t_used = ++tick_;
            }
            E_[id] = std::move(ne);
        } else if (!m_->seq_resident(best)) {
            need_slot();
            make_pages((c + m_->page_size() - 1) / m_->page_size() + 1);
            m_->seq_restore_prefix(best, c);   // the state too when c == len
        } else if (c < len) {
            m_->seq_truncate(best, c);
        }
        if (best_ck >= 0 && c != len) {   // the delta-net state (+ draft carry) of position c (moved to id on a fork)
            auto & cv = (forked && src_busy ? E_.at(best) : E_.at(id)).cps;   // a busy source's own buffer is read, not moved
            auto kit = std::find_if(cv.begin(), cv.end(), [c](const ckpt & q) { return q.pos == c; });
            if (kit == cv.end()) throw std::runtime_error("engine_tp: prompt cache: checkpoint lost");
            ckpt & k = *kit;
            k.lru = ++tick_;
            const size_t sb = m_->state_bytes();
            std::vector<const char *> sv;
            for (int r = 0; r < m_->n_ranks(); ++r) sv.push_back(k.buf + (size_t) r * sb);
            ck_join();
            m_->state_load(id, sv);
            if (d_) {
                if (k.carry) d_->carry_from_host(id, (const float *) (k.buf + (size_t) m_->n_ranks() * sb));
                else d_->carry_drop(id);
            }
        }
        ent & e = E_.at(id);
        if (!forked) {   // checkpoints beyond c no longer describe this sequence
            dt_dirty(e);   // the entry changes from here: its disk file (if any) is stale
            while (!e.cps.empty() && e.cps.back().pos > c) { ck_free(e.cps.back().buf); e.cps.pop_back(); }
            e.keys.resize(c);
            e.toks.resize(c);
            cut_hist(e, c);
        }
        e.open = true;
        e.want = keys;
        e.ck_at = plan_ckpts(keys, c);
        add_lcp_ckpt(e, keys, c, lcp);
        if (lcp - c >= 1024) log_lcp(c, lcp, P, takeover);
        e.step.clear();
        e.last = op::none;
        // the draft head has rows for the reused prefix when the entry's draft rows covered it (prefill catch-ups and
        // decode steps always draft); a missing carry only zeroes h for the next catch-up's first row (drafts only)
        e.draft_ok = d_ != nullptr && e.draft_ok;
        e.t_used = ++tick_;
        cs_.hits++;
        cs_.rows_reused += c;
        n_cached = c;
        return id;
    }

    // the row of the last message start (split_tokens) in an entry's keys, -1 when none (no split tokens: any entry
    // within the takeover tail is taken over)
    int last_msg_start(const std::vector<uint64_t> & keys) const {
        if (p_.split_tokens.empty()) return -1;
        for (int i = (int) keys.size() - 1; i >= 0; --i) {
            if (keys[i] & IMG_BIT) continue;
            const int32_t t = (int32_t) keys[i];
            if (std::find(p_.split_tokens.begin(), p_.split_tokens.end(), t) != p_.split_tokens.end()) return i;
        }
        return -1;
    }

    // free pages >= n: idle resident entries leave the GPU (least recently used first)
    void make_pages(int n) {
        while (m_->free_pages() < n) {
            const int v = lru_idle(true);
            if (v < 0) throw std::runtime_error("KV pool full (" + std::to_string(m_->free_tokens()) + " free positions)");
            evict_one(v);
        }
    }

    static void cut_hist(ent & e, int rows) {
        if (!e.has_img) { e.hist.clear(); return; }
        std::vector<prompt_piece> h;
        int n = 0;
        for (const auto & pc : e.hist) {
            if (n >= rows) break;
            if (pc.embd) {
                if (n + pc.n_rows() > rows) break;   // never happens: cuts are outside images
                h.push_back(pc);
                n += pc.n_rows();
            } else {
                const int take = std::min((int) pc.tokens.size(), rows - n);
                prompt_piece q;
                q.tokens.assign(pc.tokens.begin(), pc.tokens.begin() + take);
                h.push_back(std::move(q));
                n += take;
            }
        }
        e.hist = std::move(h);
        e.has_img = false;
        for (const auto & pc : e.hist) e.has_img = e.has_img || pc.embd != nullptr;
    }

    void close_(int seq) {
        auto it = E_.find(seq);
        if (it == E_.end() || !it->second.open) throw std::runtime_error("engine_tp: invalid sequence " + std::to_string(seq));
        ent & e = it->second;
        e.open = false;
        e.t_used = ++tick_;
        e.want.clear();
        e.ck_at.clear();
        bool keep = p_.cache && !e.keys.empty() && !e.poisoned;
        if (keep) {
            try {
                m_->seq_select(seq);
                if (m_->needs_reset()) keep = false;   // a multimodal forward failed part-way
            } catch (const std::exception &) { keep = false; }
        }
        if (!keep) drop_entry(seq);
        vram_check("a request (sequence closed)");
    }

    bool seq_keep_(int seq, int n) {
        ent & e = get(seq);
        const int len = (int) e.keys.size();
        if (n == len) return true;
        if (n == 0) {
            m_->seq_select(seq);
            m_->reset();   // KV pages, delta-net state, image list / broken flag of the sequence
            if (d_) d_->carry_drop(seq);
            for (auto & c : e.cps) ck_free(c.buf);
            e.cps.clear();
            e.keys.clear();
            e.toks.clear();
            e.hist.clear();
            e.has_img = false;
            e.step.clear();
            e.last = op::none;
            e.draft_ok = d_ != nullptr;
            e.poisoned = false;   // an empty state again
            return true;
        }
        return false;
    }

    // ---- checkpoints ----
    // ---- spare pinned buffers, allocated off the critical path (P100E_PF_CKPT_SPARE, default 2, 0 = off) ----
    // cudaHostAlloc of a ~300 MB checkpoint buffer costs ~12 ms, which
    // take_ckpt paid at every cut. A helper thread allocates ahead; the budget is charged on the engine thread when the
    // allocation is requested (ck_n_ / host_extra_add), so ck_alloc's checks stay consistent. Buffers only move between
    // threads through ck_ready_ (mutex); ck_spare_ stays engine-thread only.
    static int ck_spare_target() {
        static const int v = getenv("P100E_PF_CKPT_SPARE") ? atoi(getenv("P100E_PF_CKPT_SPARE")) : 2;
        return std::max(0, std::min(v, 8));
    }
    void ck_drain_ready() {
        std::vector<char *> got;
        {
            std::lock_guard<std::mutex> lk(ck_mu_);
            got.swap(ck_ready_);
        }
        for (char * b : got) {
            if (b) { ck_spare_.push_back(b); continue; }
            --ck_n_;   // a failed allocation: undo the charge made at request time
            m_->host_extra_add(-(long long) ck_bytes_);
        }
    }
    void ck_topup() {   // engine thread: request allocations until spare + pending reach the target
        const int target = ck_spare_target();
        if (target <= 0) return;
        ck_drain_ready();
        int pending;
        {
            std::lock_guard<std::mutex> lk(ck_mu_);
            pending = ck_pending_;
        }
        int want = 0;
        while ((int) ck_spare_.size() + pending + want < target &&
               (size_t) (ck_n_ + want + 1) * ck_bytes_ <= (p_.ckpt_budget_mb << 20) &&
               m_->host_used() + (size_t) (want + 1) * ck_bytes_ <= m_->host_budget()) {
            ++ck_n_;   // charged now; the buffer arrives through ck_ready_
            m_->host_extra_add((long long) ck_bytes_);
            ++want;
        }
        if (!want) return;
        {
            std::lock_guard<std::mutex> lk(ck_mu_);
            ck_pending_ += want;
            if (!ck_thread_.joinable()) ck_thread_ = std::thread([this] { ck_thread_main(); });
        }
        ck_cv_.notify_one();
    }
    void ck_thread_main() {
        std::unique_lock<std::mutex> lk(ck_mu_);
        for (;;) {
            ck_cv_.wait(lk, [this] { return ck_quit_ || ck_pending_ > 0; });
            if (ck_quit_) return;
            lk.unlock();
            char * b = nullptr;
            if (cudaHostAlloc((void **) &b, ck_bytes_, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); b = nullptr; }
            lk.lock();
            --ck_pending_;
            ck_ready_.push_back(b);
        }
    }
    void ck_thread_stop() {
        {
            std::lock_guard<std::mutex> lk(ck_mu_);
            ck_quit_ = true;
        }
        ck_cv_.notify_one();
        if (ck_thread_.joinable()) ck_thread_.join();
        ck_drain_ready();
    }

    // The checkpoint to recycle when the budget is full (be / bi / be_id; be stays null when there is none), among the
    // idle entries' checkpoints, or every entry's when open_too. Plain least-recently-used drops the checkpoint at the
    // end of the system prompt first (the oldest of its chat), yet it is the one every new chat resumes from; with
    // P100E_CKPT_KEEP_LOWEST (default 1) each entry's lowest checkpoint goes last (ckpol::pick_victim: periodic / old
    // tail checkpoints first, then a lowest one another entry also holds, then a sole one). Which checkpoint is dropped
    // never changes what the engine computes: a missing checkpoint only means a request re-reads rows from further back.
    //
    // sys-ckpt-keep: "lowest" was a stand-in for "the end of the system prompt". Once a system + tools
    // prefix is longer than P100E_CKPT_EVERY the lowest checkpoint is a periodic one INSIDE that prefix, so the real
    // resume point was recycled like any other ('entry has NO checkpoints', a new chat re-read 17,950 shared rows).
    // P100E_CKPT_KEEP_SYS (default 1) protects the checkpoint at the system prompt's end instead when the entry holds it
    // (ck_keep_idx). open_plain: only the unprotected checkpoints of OPEN entries (ck_alloc, P100E_CKPT_OPEN_FIRST).
    // sole (optional): the pick is a protected checkpoint no other entry holds.
    void ck_pick(bool open_too, ent *& be, size_t & bi, int & be_id, bool * sole = nullptr, bool open_plain = false) {
        std::vector<ckpol::cand> v;
        for (auto & kv : E_) {
            if (kv.second.open && !open_too) continue;
            if (open_plain && (!kv.second.open || kv.first == ck_loading_)) continue;   // not the entry dt_load is reading back
            const ent & e = kv.second;
            const int keep = ck_keep_idx(e);
            for (size_t i = 0; i < e.cps.size(); ++i) {
                ckpol::cand c;
                c.entry = kv.first;
                c.idx = i;
                c.lru = e.cps[i].lru;
                c.lowest = (int) i == keep;
                if (open_plain && c.lowest) continue;
                if (ck_keep_lowest_ && c.lowest) c.dup = ck_dup(kv.first, e.cps[i].pos);
                v.push_back(c);
            }
        }
        const int k = ckpol::pick_victim(v, ck_keep_lowest_);
        if (k < 0) return;
        be = &E_.at(v[(size_t) k].entry);
        bi = v[(size_t) k].idx;
        be_id = v[(size_t) k].entry;
        if (sole) *sole = ckpol::is_sole_protected(v[(size_t) k], ck_keep_lowest_);
    }
    // the index in e.cps of the checkpoint the eviction protects (ckpol::keep_index), -1 when e has none
    int ck_keep_idx(const ent & e) const {
        if (e.cps.empty()) return -1;
        if (!ck_keep_sys_ || e.cps.size() == 1) return 0;
        std::vector<int> pos;
        for (const auto & c : e.cps) pos.push_back(c.pos);
        // an open entry's rows end where its prefill is (a chat forked at the system prompt's end holds that checkpoint
        // with keys.size() == its position, the second message start not fed yet): the prompt being fed shows it
        const std::vector<uint64_t> & k = e.want.size() > e.keys.size() ? e.want : e.keys;
        return ckpol::keep_index(pos, ckpol::sys_pos(k, p_.split_tokens, IMG_BIT), true);
    }
    // another entry holds a checkpoint at `pos` over the same rows as entry `id` (the same state)
    bool ck_dup(int id, int pos) const {
        const ent & a = E_.at(id);
        if ((int) a.keys.size() < pos) return false;
        for (const auto & kv : E_) {
            if (kv.first == id || (int) kv.second.keys.size() < pos) continue;
            bool has = false;
            for (const auto & c : kv.second.cps) has = has || c.pos == pos;
            if (has && std::equal(a.keys.begin(), a.keys.begin() + pos, kv.second.keys.begin())) return true;
        }
        return false;
    }

    char * ck_alloc() {
        ck_drain_ready();
        if (!ck_spare_.empty()) { char * b = ck_spare_.back(); ck_spare_.pop_back(); return b; }
        if ((ck_n_ + 1) * ck_bytes_ > (p_.ckpt_budget_mb << 20) || m_->host_used() + ck_bytes_ > m_->host_budget()) {
            // the checkpoint of an idle entry that is worth least (ck_pick: value-aware, P100E_CKPT_KEEP_LOWEST), else none
            ent * be = nullptr;
            size_t bi = 0;
            int be_id = -1;
            bool sole = false;
            ck_pick(false, be, bi, be_id, &sole);
            if (be && sole && ck_room_ && ck_open_first_) {
                // the idle pick is the only copy of a system-prompt resume point: an old unprotected checkpoint of a
                // running chat goes first (P100E_CKPT_OPEN_FIRST; before, one long chat's checkpoints outlived every
                // idle chat's, protected ones included)
                ent * oe = nullptr;
                size_t oi = 0;
                int oid = -1;
                ck_pick(true, oe, oi, oid, nullptr, true);
                if (oe) { be = oe; bi = oi; be_id = oid; }
            }
            if (!be) {
                // no idle checkpoint to recycle: the host budget is held by offloaded entries. P100E_CKPT_ROOM drops the
                // least recently used offloaded one (a checkpoint of the running prompt is worth more than an old
                // entry's rows); otherwise the checkpoint is skipped (logged, the next request re-reads from further back)
                int o = -1;
                uint64_t bt = 0;
                if (ck_room_ && (ck_n_ + 1) * ck_bytes_ <= (p_.ckpt_budget_mb << 20))
                    for (const auto & kv : E_)
                        if (!kv.second.open && !m_->seq_resident(kv.first) && (o < 0 || kv.second.t_used < bt)) {
                            o = kv.first; bt = kv.second.t_used;
                        }
                if (o >= 0) {
                    fprintf(stderr, "engine_tp: prompt cache: host budget full, %s offloaded entry %d (%zu rows) "
                                    "for a checkpoint\n", dt_on() ? "spilling" : "dropping", o, E_.at(o).keys.size());
                    release_offloaded(o);   // to the disk tier (its host copy leaves the budget now), else dropped
                    return ck_alloc();
                }
                // the checkpoint budget is held by open sequences (a long chat accumulates checkpoints every turn):
                // recycle the least recently used one of them (a loaded checkpoint is never needed again by its load)
                if (ck_room_) ck_pick(true, be, bi, be_id);
            }
            if (!be) {
                if (ck_fail_++ % 32 == 0)
                    fprintf(stderr, "engine_tp: prompt cache: no room for a checkpoint (%d buffers, host %zu of %zu MiB), "
                                    "skipped (%llu so far)\n", ck_n_, m_->host_used() >> 20, m_->host_budget() >> 20,
                            (unsigned long long) ck_fail_);
                return nullptr;
            }
            char * b = be->cps[bi].buf;
            {
                int n_all = 0;
                for (const auto & kv : E_) n_all += (int) kv.second.cps.size();
                fprintf(stderr, "engine_tp: prompt cache: checkpoint evicted: entry %d (%s) pos %d%s, lru age %llu ticks, "
                                "%d checkpoint(s) remain in all entries (%d buffers of %llu allowed, host %zu of %zu MiB)\n",
                        be_id, be->open ? "open" : "idle", be->cps[bi].pos,
                        (int) bi == ck_keep_idx(*be) ? (bi == 0 ? " = its PROTECTED (lowest) checkpoint"
                                                                : " = its PROTECTED (system-prompt end) checkpoint")
                                                     : bi == 0 ? " = its lowest checkpoint (not the protected one)" : "",
                        (unsigned long long) (tick_ - be->cps[bi].lru), n_all - 1, ck_n_,
                        (unsigned long long) ((p_.ckpt_budget_mb << 20) / std::max<size_t>(1, ck_bytes_)),
                        m_->host_used() >> 20, m_->host_budget() >> 20);
            }
            be->cps.erase(be->cps.begin() + bi);
            ck_join();   // the evicted buffer may be the pending async save
            return b;   // still counted in ck_n_
        }
        char * b = nullptr;
        if (cudaHostAlloc((void **) &b, ck_bytes_, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        ++ck_n_;
        m_->host_extra_add((long long) ck_bytes_);
        return b;
    }
    // P100E_PF_CKPT_ASYNC=0: take_ckpt waits for its D2H copy (state_save) instead of overlapping the next segment
    static bool ck_async() {
        static const bool v = !getenv("P100E_PF_CKPT_ASYNC") || atoi(getenv("P100E_PF_CKPT_ASYNC")) != 0;
        return v;
    }
    void ck_join() { m_->state_save_join(); }   // a pending async checkpoint copy: wait before its buffer is read / freed
    void ck_free(char * b) {
        if (!b) return;
        ck_join();
        if ((int) ck_spare_.size() < std::max(2, ck_spare_target())) { ck_spare_.push_back(b); return; }
        cudaFreeHost(b);
        --ck_n_;
        m_->host_extra_add(-(long long) ck_bytes_);
    }
    void take_ckpt(int seq, ent & e) {
        const int pos = (int) e.keys.size();
        for (const auto & c : e.cps) if (c.pos == pos) return;
        const auto ta = clk::now();
        char * b = ck_alloc();
        if (!b) return;
        const double a_ms = 1e3 * secs(ta);
        const size_t sb = m_->state_bytes();
        std::vector<char *> dst;
        for (int r = 0; r < m_->n_ranks(); ++r) dst.push_back(b + (size_t) r * sb);
        const auto ts = clk::now();
        if (ck_async()) m_->state_save_async(seq, dst);   // joined by ck_join (end of prefill_, ck_free, open_cached)
        else m_->state_save(seq, dst);
        const double s_ms = 1e3 * secs(ts);
        const auto tc = clk::now();
        static const bool ck_check = getenv("P100E_PF_CKPT_CHECK") && atoi(getenv("P100E_PF_CKPT_CHECK")) != 0;
        if (ck_check) {   // verification: the synchronous copy of the same state must be byte-identical
            std::vector<char> ref((size_t) m_->n_ranks() * sb);
            std::vector<char *> rd;
            for (int r = 0; r < m_->n_ranks(); ++r) rd.push_back(ref.data() + (size_t) r * sb);
            m_->state_save(seq, rd);
            ck_join();
            const bool same = memcmp(ref.data(), b, ref.size()) == 0;
            fprintf(stderr, "CKCHECK pos %d: async checkpoint %s sync copy (%zu bytes)\n", pos, same ? "==" : "DIFFERS FROM", ref.size());
        }
        ckpt c;
        c.pos = pos;
        c.buf = b;
        c.carry = d_ && d_->carry_to_host(seq, (float *) (b + (size_t) m_->n_ranks() * sb));
        if (prof_) fprintf(stderr, "PFPROF ckpt parts: alloc %.1f, save %.1f, carry %.1f ms\n", a_ms, s_ms, 1e3 * secs(tc));
        ck_topup();   // the next checkpoint's buffer is allocated while this prompt / its reply runs
        c.lru = ++tick_;
        auto it = std::lower_bound(e.cps.begin(), e.cps.end(), pos, [](const ckpt & a, int p) { return a.pos < p; });
        e.cps.insert(it, c);
    }

    // ---- prefill ----
    // grid0 (P100E_PF_GEMM_ROWS): the start of the prefill call this segment belongs to. The server feeds
    // prefill_call_rows()-row calls (whole ubatches) from the reuse point, where it fed ubatch-sized ones, so the
    // ubatch chunks one call per ubatch would have run are the ubatch grid from grid0, cut at the segment's ends (the
    // planned checkpoints); forward_subs runs exactly those chunks (several per forward) and the MTP catch-up per chunk.
    // cut_rows / snaps / on_cut (P100E_PF_CUT_FUSE, prefill_): the chunks also end at these row offsets (sorted, inside
    // the call), snaps are passed to forward_subs, and on_cut(pos) runs right after the MTP catch-up of the chunk ending
    // at absolute position pos (the draft head's carry is then h_{pos-1}, what a segment ending there leaves)
    std::vector<float> run_text(int seq, const std::vector<int32_t> & tokens, int P0, int grid0 = -1,
                                const std::vector<int> * cut_rows = nullptr,
                                std::vector<tp_model::state_snap> * snaps = nullptr,
                                const std::function<void(int)> & on_cut = nullptr) {
        if (d_) d_->carry_load(seq);   // h of position P0 - 1 (zero for a fresh sequence)
        std::vector<float> L;
        if (m_->prefill_call_rows() > m_->max_batch() && grid0 >= 0 && grid0 <= P0) {
            const int U = m_->max_batch(), n = (int) tokens.size();
            std::vector<int> subs;
            size_t ci = 0;
            for (int a = 0; a < n;) {
                const int g = grid0 + ((P0 + a - grid0) / U + 1) * U;   // the next grid point after P0 + a
                int b = std::min(n, g - P0);
                if (cut_rows) {
                    while (ci < cut_rows->size() && (*cut_rows)[ci] <= a) ++ci;
                    if (ci < cut_rows->size()) b = std::min(b, (*cut_rows)[ci]);
                }
                subs.push_back(b - a);
                a = b;
            }
            const auto tf = clk::now();
            double tc = 0;
            L = m_->forward_subs(tokens, subs, 1, [&](int p0, int h0, const std::vector<int32_t> & ch) {
                const auto t1 = clk::now();
                if (d_) d_->catchup_kv(ch, p0, h0);
                if (on_cut && cut_rows && std::binary_search(cut_rows->begin(), cut_rows->end(), p0 + (int) ch.size() - P0))
                    on_cut(p0 + (int) ch.size());
                tc += secs(t1);
            }, snaps);
            if (prof_) fprintf(stderr, "PFPROF seg T=%d at %d (%zu chunks): forward %.1f ms, mtp catch-up %.1f ms\n", n, P0,
                               subs.size(), 1e3 * (secs(tf) - tc), 1e3 * tc);
            if (d_) d_->carry_save(seq);
            return L;
        }
        int c0 = 0;
        for (int c : m_->ubatch_chunks((int) tokens.size(), 1)) {
            const std::vector<int32_t> ch(tokens.begin() + c0, tokens.begin() + c0 + c);
            const auto tf = clk::now();
            L = m_->forward_n(ch, 1);
            const double f_ms = 1e3 * secs(tf);
            const auto tc = clk::now();
            if (d_) d_->catchup_kv(ch, P0 + c0);
            if (prof_) fprintf(stderr, "PFPROF seg T=%d at %d: forward %.1f ms, mtp catch-up %.1f ms\n", c, P0 + c0, f_ms, 1e3 * secs(tc));
            c0 += c;
        }
        if (d_) d_->carry_save(seq);
        return L;
    }

    std::vector<float> run_pieces(int seq, const std::vector<prompt_piece> & pieces, int P0, int grid0 = -1) {
        bool img = false;
        for (const auto & pc : pieces) img = img || pc.embd != nullptr;
        if (!img) {
            std::vector<int32_t> t;
            for (const auto & pc : pieces) t.insert(t.end(), pc.tokens.begin(), pc.tokens.end());
            return run_text(seq, t, P0, grid0);
        }
        if (d_) d_->carry_load(seq);
        std::vector<tp_model::mm_in> in;
        for (const auto & pc : pieces) {
            tp_model::mm_in q;
            if (pc.embd) { q.embd = pc.embd.get(); q.nx = pc.nx; q.ny = pc.ny; q.n_embd = pc.n_embd; }
            else { q.tokens = pc.tokens.data(); q.n_tok = (int) pc.tokens.size(); }
            in.push_back(q);
        }
        std::vector<float> L = d_ ? m_->forward_mm(in, [&](int p0, const std::vector<int32_t> & ch) { d_->catchup_kv(ch, p0); })
                                  : m_->forward_mm(in);
        if (d_) d_->carry_save(seq);
        return L;
    }

    static void append_pieces(std::vector<prompt_piece> & dst, const std::vector<prompt_piece> & more) {
        for (const auto & pc : more) {
            if (!pc.embd && !dst.empty() && !dst.back().embd) {
                dst.back().tokens.insert(dst.back().tokens.end(), pc.tokens.begin(), pc.tokens.end());
            } else {
                dst.push_back(pc);
            }
        }
    }

    // record rows fed: keys from the planned prompt where they agree with what was fed, else token ids / fresh keys
    void record(ent & e, const std::vector<prompt_piece> & pieces) {
        for (const auto & pc : pieces) {
            if (pc.embd) {
                for (int i = 0; i < pc.n_rows(); ++i) {
                    const size_t at = e.keys.size();
                    e.keys.push_back(at < e.want.size() && (e.want[at] & IMG_BIT) ? e.want[at] : (IMG_BIT | ++img_uniq_));
                    e.toks.push_back(-1);
                }
            } else {
                for (int32_t t : pc.tokens) {
                    e.keys.push_back((uint64_t) (uint32_t) t);
                    e.toks.push_back(t);
                }
            }
        }
    }

    // pieces [rows a, rows b) of a piece list (text cut anywhere, images whole: callers cut outside images)
    static std::vector<prompt_piece> slice(const std::vector<prompt_piece> & v, int a, int b) {
        std::vector<prompt_piece> out;
        int n = 0;
        for (const auto & pc : v) {
            const int r = pc.n_rows();
            const int lo = std::max(a, n), hi = std::min(b, n + r);
            if (lo < hi) {
                if (pc.embd) out.push_back(pc);
                else {
                    prompt_piece q;
                    q.tokens.assign(pc.tokens.begin() + (lo - n), pc.tokens.begin() + (hi - n));
                    out.push_back(std::move(q));
                }
            }
            n += r;
        }
        return out;
    }

    void prefill_(int seq, const std::vector<prompt_piece> & pieces, bool want_logits, decode_res & out) {
        ent & e = get(seq);
        if (pieces.empty()) throw std::runtime_error("prefill: no input");
        if (e.last == op::decode || e.last == op::keep || e.last == op::draft)
            throw std::runtime_error("prefill after generation is not supported (seq_keep(0) first)");
        int rows = 0;
        bool img = false;
        for (const auto & pc : pieces) {
            if (pc.embd && (pc.nx <= 0 || pc.ny <= 0 || pc.n_embd != info_.n_embd))
                throw std::runtime_error("prefill_mm: bad image piece (grid " + std::to_string(pc.nx) + "x" +
                                         std::to_string(pc.ny) + ", width " + std::to_string(pc.n_embd) + ", model " +
                                         std::to_string(info_.n_embd) + ")");
            if (!pc.embd && pc.tokens.empty()) throw std::runtime_error("prefill: empty text piece");
            rows += pc.n_rows();
            img = img || pc.embd != nullptr;
        }
        const int P0 = (int) e.keys.size();
        if (P0 + rows > p_.n_ctx) throw std::runtime_error("context full");
        const auto t0 = clk::now();
        need_pages(seq, P0 + rows);
        m_->seq_select(seq);
        const uint64_t sat0 = m_->prefill_saturations();
        // segments ending at the planned checkpoints inside this call (never inside an image: message starts are text)
        std::vector<int> cuts;
        for (int c : e.ck_at) if (c > P0 && c < P0 + rows) cuts.push_back(c - P0);
        cuts.push_back(rows);
        if (img && !e.has_img) {   // the history so far is text: kept as pieces from now on (f32-wire redo)
            e.hist.clear();
            if (!e.toks.empty()) {
                prompt_piece t;
                t.tokens = e.toks;
                e.hist.push_back(std::move(t));
            }
        }
        std::vector<float> L;
        int n_ck = 0;
        double ck_ms = 0;
        // P100E_PF_CUT_FUSE=1 (default 0 = one prefill call per segment): a text call with planned
        // checkpoints inside runs as ONE run_text whose chunks end at the cuts; forward_subs snapshots the delta-net
        // state at each cut (inside a grouped forward between the mixer steps, P100E_PF_GROUP_MIN) straight into the
        // checkpoint buffer, and the draft head's carry is read right after the cut chunk's catch-up. Same chunks, same
        // per-chunk forwards unless grouping joins them (bit-identical for groups of chunks > fast_maxt rows), the
        // same checkpoint bytes; saves the extra forward (and its f16 weight unpack) each cut cost.
        static const bool cut_fuse = getenv("P100E_PF_CUT_FUSE") && atoi(getenv("P100E_PF_CUT_FUSE")) != 0;
        const bool fuse_cuts = cut_fuse && !img && cuts.size() > 1 && m_->prefill_call_rows() > m_->max_batch();
        struct cut_ck { int pos; char * buf; bool carry; };
        std::vector<cut_ck> fck;   // fused cuts' checkpoint buffers not yet in e.cps (freed on a throw)
        try {
          if (fuse_cuts) {
            const size_t sb = m_->state_bytes();
            std::vector<tp_model::state_snap> snaps;
            std::vector<int> cut_rows(cuts.begin(), cuts.end() - 1);
            const auto ta = clk::now();
            for (int c : cut_rows) {
                bool have = false;
                for (const auto & q : e.cps) have = have || q.pos == P0 + c;
                if (have) continue;
                char * b = ck_alloc();
                if (!b) continue;
                fck.push_back({P0 + c, b, false});
                tp_model::state_snap sn;
                sn.pos = P0 + c;
                for (int r = 0; r < m_->n_ranks(); ++r) sn.dst.push_back(b + (size_t) r * sb);
                snaps.push_back(sn);
            }
            ck_ms += 1e3 * secs(ta);
            std::vector<int32_t> t;
            for (const auto & pc : pieces) t.insert(t.end(), pc.tokens.begin(), pc.tokens.end());
            L = run_text(seq, t, P0, P0, &cut_rows, &snaps, [&](int pos) {
                for (auto & f : fck)
                    if (f.pos == pos && d_) {
                        d_->carry_save(seq);   // carry_[seq] = h_{pos-1} (run_text saves it again at its end)
                        f.carry = d_->carry_to_host(seq, (float *) (f.buf + (size_t) m_->n_ranks() * sb));
                    }
            });
            record(e, pieces);
            if (e.has_img) append_pieces(e.hist, pieces);
            const bool sat_ok = m_->prefill_saturations() == sat0;
            for (size_t q = 0; q < fck.size(); ++q) {
                ++n_ck;
                if (!sat_ok || !snaps[q].done) { ck_free(fck[q].buf); continue; }
                ckpt c;
                c.pos = fck[q].pos;
                c.buf = fck[q].buf;
                c.carry = fck[q].carry;
                c.lru = ++tick_;
                auto it = std::lower_bound(e.cps.begin(), e.cps.end(), c.pos, [](const ckpt & x, int p) { return x.pos < p; });
                e.cps.insert(it, c);
                if (prof_) fprintf(stderr, "PFPROF ckpt at %d: fused into the call\n", c.pos);
            }
            fck.clear();
            ck_topup();
          } else {
            int a = 0;
            for (int b : cuts) {
                const std::vector<prompt_piece> seg = slice(pieces, a, b);
                L = run_pieces(seq, seg, P0 + a, P0);
                record(e, seg);
                if (e.has_img || img) append_pieces(e.hist, seg);
                e.has_img = e.has_img || img;
                if (b < rows && m_->prefill_saturations() == sat0) {
                    const auto tk = clk::now();
                    take_ckpt(seq, e);
                    ck_ms += 1e3 * secs(tk);
                    ++n_ck;
                    if (prof_) fprintf(stderr, "PFPROF ckpt at %d: %.1f ms\n", P0 + b, 1e3 * secs(tk));
                }
                a = b;
            }
          }
            // a planned checkpoint exactly at this call's end: the server feeds ubatch-sized calls counted from the reuse
            // point, so every P100E_CKPT_EVERY position (a multiple of the ubatch past it) and any message start / LCP
            // point on a chunk boundary lands here, where the in-call cut above (c < P0 + rows) never sees it
            if (m_->prefill_saturations() == sat0 && std::binary_search(e.ck_at.begin(), e.ck_at.end(), P0 + rows)) {
                const auto tk = clk::now();
                take_ckpt(seq, e);
                ck_ms += 1e3 * secs(tk);
                ++n_ck;
            }
            ck_join();
            if (m_->prefill_saturations() != sat0) L = redo_exact(seq, e, pieces, P0, m_->prefill_saturations() - sat0);
        } catch (...) {
            // a segment (or the f32 redo) failed part-way: the state may be past the recorded keys, or clamped under
            // the full history's keys - the entry must not serve a later request from the cache
            for (auto & f : fck) ck_free(f.buf);
            e.poisoned = true;
            throw;
        }
        if (!e.has_img) e.hist.clear();
        out.argmax.clear();
        out.logits.clear();
        if (want_logits) out.logits = std::move(L);
        else out.argmax.push_back(argmax(L.data(), info_.n_vocab));
        e.last = op::prefill;
        e.step.clear();
        st_.t_prompt_s += secs(t0);
        st_.n_prompt += rows;
        if (prof_) fprintf(stderr, "PFPROF prefill_ call: %d rows at %d, %zu segment(s), total %.1f ms\n", rows, P0, cuts.size(), 1e3 * secs(t0));
        // always-on per-request summary: the call that feeds the last row of the prompt opened by open_cached prints it
        e.rq.calls++;
        e.rq.segs += (int) cuts.size();
        e.rq.cuts += n_ck;
        e.rq.rows += rows;
        e.rq.pf_ms += 1e3 * secs(t0);
        e.rq.ck_ms += ck_ms;
        if (!e.want.empty() && P0 + rows >= (int) e.want.size() && e.rq.t0 != clk::time_point()) {
            fprintf(stderr, "engine_tp: prompt read done: seq %d, %d rows (%d reused from cache), total %.0f ms since open "
                            "(open_cached %.0f ms; %d prefill call(s) %.0f ms in %d segment(s); %d checkpoint(s) attempted, %.0f ms "
                            "host time issuing them, their D2H copies overlap the next segment)\n",
                    seq, P0 + rows, e.rq.cached, 1e3 * secs(e.rq.t0), e.rq.open_ms, e.rq.calls, e.rq.pf_ms, e.rq.segs, e.rq.cuts,
                    e.rq.ck_ms);
            e.rq = ent::req_stat();
        }
        vram_check(img ? "a multimodal prefill call" : "a prefill call");
    }

    // the f16 prefill wire saturated: the sequence's whole history again from an empty state on the f32 wire (the
    // instance stays on the f32 wire); checkpoints of the clamped run are dropped
    std::vector<float> redo_exact(int seq, ent & e, const std::vector<prompt_piece> & more, int P0, uint64_t n_sat) {
        std::vector<prompt_piece> all;
        if (e.has_img) {
            all = e.hist;   // includes `more` already
        } else {
            prompt_piece t;
            t.tokens.assign(e.toks.begin(), e.toks.end());
            all.push_back(t);
        }
        (void) more; (void) P0;
        int rows = 0;
        for (const auto & pc : all) rows += pc.n_rows();
        fprintf(stderr, "engine_tp: the f16 prefill wire saturated (%llu partial group(s)); redoing the %d-row %sprompt "
                        "on the f32 wire\n", (unsigned long long) n_sat, rows, e.has_img ? "multimodal " : "");
        for (auto & c : e.cps) ck_free(c.buf);
        e.cps.clear();
        m_->seq_select(seq);
        m_->reset();
        if (d_) d_->carry_drop(seq);
        const uint64_t sat1 = m_->prefill_saturations();
        std::vector<float> L = run_pieces(seq, all, 0);
        if (m_->prefill_saturations() != sat1) throw std::runtime_error("prefill: saturated again on the f32 wire");
        st_.n_prefill_redo++;
        return L;
    }

    // ---- decode ----
    void decode_(const std::vector<decode_req> & reqs, std::vector<decode_res> & out) {
        // results reuse the caller's buffers of the previous step (no fresh multi-MB logits vectors per step)
        out.resize(reqs.size());
        for (decode_res & o : out) { o.argmax.clear(); o.logits.clear(); }
        if (reqs.empty()) return;
        int rows = 0;
        std::set<int> seen;
        for (const decode_req & r : reqs) {
            ent & e = get(r.seq);
            const int T = (int) r.tokens.size();
            if (T < 1 || T > 1 + p_.mtp_k || T > 4) throw std::runtime_error("decode: rows must be 1..1+k");
            if (e.last == op::none) throw std::runtime_error("decode before prefill");
            if (!seen.insert(r.seq).second) throw std::runtime_error("decode: a sequence twice in one step");
            if ((int) e.keys.size() + T > p_.n_ctx) throw engine_seq_error(r.seq, "context full");
            rows += T;
        }
        if (rows > tp_model::MAX_ROWS) throw std::runtime_error("decode: more than 8 rows in one step");
        // pages of every sequence before anything runs: a sequence the pool has no room for fails alone
        // (engine_seq_error), the step is repeated for the others
        for (const decode_req & r : reqs) need_pages(r.seq, (int) get(r.seq).keys.size() + (int) r.tokens.size());
        const auto t0 = clk::now();
        std::vector<tp_model::seq_rows> b;
        std::vector<int> lrows;
        int row = 0;
        bool keep = false;
        for (const decode_req & r : reqs) {
            ent & e = get(r.seq);
            if (d_ && e.last != op::draft) e.draft_ok = false;
            b.push_back({r.seq, r.tokens});
            e.row0 = row;
            if (r.logits) for (int t = 0; t < (int) r.tokens.size(); ++t) lrows.push_back(row + t);
            keep = keep || r.tokens.size() > 1;
            row += (int) r.tokens.size();
        }
        std::vector<float> & L = dec_L_;   // kept across steps: assign() below reuses its capacity
        std::vector<int32_t> g;
        try {
            g = m_->forward_batch_ids(b, keep, lrows.empty() ? nullptr : &lrows, &L);
        } catch (...) {
            // the forward may have advanced the KV / delta-net state of any of these sequences past their keys:
            // none of them may be kept as a cache entry
            for (const decode_req & r : reqs) get(r.seq).poisoned = true;
            throw;
        }
        int li = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const decode_req & r = reqs[i];
            ent & e = get(r.seq);
            const int T = (int) r.tokens.size();
            decode_res & o = out[i];
            if (r.logits) {
                if (li == 0 && (size_t) T * info_.n_vocab == L.size()) {
                    o.logits.swap(L);   // the only logits rows: no copy; L keeps o's old buffer for the next step
                } else {
                    o.logits.assign(L.begin() + (size_t) li * info_.n_vocab, L.begin() + (size_t) (li + T) * info_.n_vocab);
                }
                li += T;
            } else {
                o.argmax.assign(g.begin() + e.row0, g.begin() + e.row0 + T);
            }
            for (int32_t t : r.tokens) { e.keys.push_back((uint64_t) (uint32_t) t); e.toks.push_back(t); }
            e.step = r.tokens;
            e.last = op::decode;
        }
        st_.t_decode_s += secs(t0);
        st_.n_decode_steps++;
        st_.n_decode_rows += rows;
        if (st_.n_decode_steps % 256 == 0) vram_check("256 decode steps");
    }

    void keep_(int seq, int n_keep) {
        ent & e = get(seq);
        if (e.last != op::decode) throw std::runtime_error("keep() must follow decode()");
        const int T = (int) e.step.size();
        if (n_keep < 1 || n_keep > T) throw std::runtime_error("keep: n_keep out of range");
        if (n_keep < T) {
            try {
                m_->seq_select(seq);
                m_->rollback(T, n_keep);
            } catch (...) {
                e.poisoned = true;   // the state holds rows the keys are about to drop
                throw;
            }
            e.keys.resize(e.keys.size() - (size_t) (T - n_keep));
            e.toks.resize(e.toks.size() - (size_t) (T - n_keep));
            e.step.resize((size_t) n_keep);
        }
        if (e.has_img) {   // decoded rows are history too (a later reuse of this entry cuts hist by rows)
            prompt_piece t;
            t.tokens = e.step;
            append_pieces(e.hist, {t});
        }
        e.last = op::keep;
    }

    std::vector<int32_t> draft_(int seq, int32_t next, int k_max) {
        ent & e = get(seq);
        std::vector<int32_t> drafts;
        e.dp.clear();
        if (!d_) return drafts;
        if (e.last != op::prefill && e.last != op::keep) throw std::runtime_error("draft() must follow prefill() or keep()");
        if (!e.draft_ok) {
            e.last = op::draft;
            return drafts;
        }
        const auto t0 = clk::now();
        const int N = (int) e.keys.size();   // position of `next`
        m_->seq_select(seq);
        need_pages(seq, N + 1 + mo_.k);
        int32_t d0;
        if (e.last == op::prefill) {
            d_->carry_load(seq);   // h input row 0 = h_{N-1}, the catch-up's carry
            d0 = d_->run({next}, N, tp_mtp::H_READY);
        } else {
            std::vector<int32_t> acc(e.step.begin() + 1, e.step.end());
            acc.push_back(next);
            d_->h_from_main(0, e.row0, (int) acc.size());   // this sequence's rows of the batched step
            d_->carry_save_row(seq, (int) acc.size() - 1);  // h of `next`'s predecessor (a later prefill continues here)
            d0 = d_->run(acc, N - (int) e.step.size() + 1, tp_mtp::H_READY);
        }
        st_.n_draft_runs++;
        const int k = std::min(k_max, mo_.k);
        if (k > 0) {
            double cum = d_->last_p();
            drafts.push_back(d0);
            e.dp.push_back((float) cum);
            for (int j = 1; j < k; ++j) {
                const int32_t dj = d_->run({drafts.back()}, N + j, tp_mtp::H_SELF);
                st_.n_draft_runs++;
                cum *= d_->last_p();
                if (mo_.tau > 0.0f && j >= mo_.k_min && cum < mo_.tau) break;
                drafts.push_back(dj);
                e.dp.push_back((float) cum);
            }
        }
        st_.n_drafted += (int64_t) drafts.size();
        st_.t_draft_s += secs(t0);
        e.last = op::draft;
        return drafts;
    }

    // draft_() of several sequences after the same decode step, as ONE draft-head pass (tp_mtp::run_multi) over every
    // sequence's catch-up rows (kept drafts + next, h = its main-model rows of the step), then one run_multi per chained
    // round over the sequences still drafting (the last one alone: the single-sequence run) - sched::draft_batched with
    // draft_()'s policy. Every run_multi row is bitwise the single-sequence run's row, so out[i] == draft_(reqs[i]).
    // Sequences that cannot join (first draft after a prefill, draft head out of sync) and P100E_DRAFT_BATCH=0: draft_().
    void draft_batch_(const std::vector<draft_req> & reqs, std::vector<std::vector<int32_t>> & out) {
        out.assign(reqs.size(), {});
        // the pages of every sequence that will draft (the need_pages calls of draft_ and of the batched pass below)
        // before any draft runs: one the pool has no room for fails alone (engine_seq_error) with nothing changed
        if (d_)
            for (const draft_req & rq : reqs) {
                ent & e = get(rq.seq);
                if ((e.last == op::prefill || e.last == op::keep) && e.draft_ok) need_pages(rq.seq, (int) e.keys.size() + 1 + mo_.k);
            }
        static const bool on = !getenv("P100E_DRAFT_BATCH") || atoi(getenv("P100E_DRAFT_BATCH")) != 0;
        std::vector<int> bi;   // indices of reqs that join the batched pass
        if (d_ && on && d_->fused()) {
            std::set<int> seen;
            for (size_t i = 0; i < reqs.size(); ++i) {
                ent & e = get(reqs[i].seq);
                if (!seen.insert(reqs[i].seq).second) throw std::runtime_error("draft_batch: a sequence twice");
                if (e.last == op::keep && e.draft_ok) bi.push_back((int) i);
            }
        }
        if (bi.size() < 2) bi.clear();
        std::vector<char> in_b(reqs.size(), 0);
        for (int i : bi) in_b[i] = 1;
        for (size_t i = 0; i < reqs.size(); ++i)
            if (!in_b[i]) out[i] = draft_(reqs[i].seq, reqs[i].next, reqs[i].k_max);
        if (bi.empty()) return;

        const auto t0 = clk::now();
        const int n = (int) bi.size();
        std::vector<tp_model::seq_rows> rows;
        std::vector<int> p0s, N(n);
        int r = 0;
        for (int q = 0; q < n; ++q) {
            const draft_req & rq = reqs[bi[q]];
            ent & e = get(rq.seq);
            N[q] = (int) e.keys.size();   // position of `next`
            need_pages(rq.seq, N[q] + 1 + mo_.k);
            std::vector<int32_t> acc(e.step.begin() + 1, e.step.end());
            acc.push_back(rq.next);
            d_->h_from_main(r, e.row0, (int) acc.size());          // this sequence's rows of the batched step
            d_->carry_save_row(rq.seq, r + (int) acc.size() - 1);  // h of `next`'s predecessor
            p0s.push_back(N[q] - (int) e.step.size() + 1);
            r += (int) acc.size();
            rows.push_back({rq.seq, std::move(acc)});
        }
        const std::vector<int32_t> picks = d_->run_multi(rows, p0s);
        st_.n_draft_runs += n;
        struct cs { double cum; int k; bool active, single; int midx; };
        std::vector<cs> st(n);
        int kmax = 0;
        for (int q = 0; q < n; ++q) {
            const int k = std::min(reqs[bi[q]].k_max, mo_.k);
            st[q] = {d_->multi_p(q), k, k > 1, false, q};
            get(reqs[bi[q]].seq).dp.clear();
            if (k > 0) { out[bi[q]].push_back(picks[q]); get(reqs[bi[q]].seq).dp.push_back((float) st[q].cum); }
            kmax = std::max(kmax, k);
        }
        for (int j = 1; j < kmax; ++j) {
            std::vector<int> act;
            for (int q = 0; q < n; ++q) if (st[q].active && j < st[q].k) act.push_back(q);
            if (act.empty()) break;
            std::vector<int32_t> pk;
            if (act.size() == 1) {
                cs & s = st[act[0]];
                const int seq = reqs[bi[act[0]]].seq;
                m_->seq_select(seq);
                if (!s.single) d_->h_from_multi(0, s.midx);
                pk.push_back(d_->run({out[bi[act[0]]].back()}, N[act[0]] + j, s.single ? tp_mtp::H_SELF : tp_mtp::H_READY));
                s.single = true;
            } else {
                std::vector<tp_model::seq_rows> cr;
                std::vector<int> cp;
                for (size_t m = 0; m < act.size(); ++m) {
                    d_->h_from_multi((int) m, st[act[m]].midx);
                    cr.push_back({reqs[bi[act[m]]].seq, {out[bi[act[m]]].back()}});
                    cp.push_back(N[act[m]] + j);
                }
                pk = d_->run_multi(cr, cp);
            }
            for (size_t m = 0; m < act.size(); ++m) {
                cs & s = st[act[m]];
                st_.n_draft_runs++;
                const float p = act.size() == 1 ? d_->last_p() : d_->multi_p((int) m);
                if (act.size() > 1) s.midx = (int) m;
                s.cum *= p;
                if (j + 1 >= s.k) s.active = false;
                if (mo_.tau > 0.0f && j >= mo_.k_min && s.cum < mo_.tau) { s.active = false; continue; }
                out[bi[act[m]]].push_back(pk[m]);
                get(reqs[bi[act[m]]].seq).dp.push_back((float) s.cum);
            }
        }
        for (int q = 0; q < n; ++q) {
            st_.n_drafted += (int64_t) out[bi[q]].size();
            get(reqs[bi[q]].seq).last = op::draft;
        }
        st_.t_draft_s += secs(t0);
    }

    // ---- disk tier (--p100e-cache-dir; server/disk_tier.h) ----
    // Env switches (defaults):
    //   P100E_DISK_CKPTS=8         checkpoints written per entry (the first - usually the system prompt's end - and the
    //                              newest); 0 = none (only the entry's end is reusable after a read-back)
    //   P100E_DISK_INFLIGHT_MB=8192  pinned host RAM that spills still being written may hold beyond the host budget;
    //                              a spill past it waits for the writer (the only spill stall)
    //   P100E_DISK_MIN_ROWS=1024   a disk entry is read back only when it reuses at least this many rows more than the
    //                              best RAM entry, and its read (P100E_DISK_READ_MBPS=1500) is estimated faster than
    //                              prefilling those rows (P100E_DISK_PF_TPS=400 rows/s, measured prefill is 360-450)
    //   P100E_DISK_EXIT_S=20       at shutdown, idle entries still only in RAM are written for at most this many
    //                              seconds (most recently used first; systemd's TimeoutStopSec is 30); 0 = none
    bool dt_on() const { return dt_on_ && !dt_warm_; }

    static int fseek64(FILE * f, uint64_t off) {
#ifdef _WIN32
        return _fseeki64(f, (long long) off, SEEK_SET);
#else
        return fseeko(f, (off_t) off, SEEK_SET);
#endif
    }

    void dt_init() {
        if (!p_.cache || p_.cache_dir.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(p_.cache_dir, ec);
        if (ec || !std::filesystem::is_directory(p_.cache_dir, ec)) {
            fprintf(stderr, "engine_tp: disk tier: cannot use %s (%s): off\n", p_.cache_dir.c_str(), ec.message().c_str());
            return;
        }
        dt_id_.numerics = m_->numerics_hash();
        dt_id_.fp = m_->seq_fingerprint();
        dt_id_.n_embd = (uint32_t) m_->n_embd();
        dt_id_.ck_bytes = ck_bytes_;
        dt_cap_ = (uint64_t) p_.cache_disk_mb << 20;
        dt_max_ck_ = std::max(0, std::min(64, env_int("P100E_DISK_CKPTS", 8)));
        dt_inflight_cap_ = (uint64_t) std::max(0, env_int("P100E_DISK_INFLIGHT_MB", 8192)) << 20;
        dt_min_rows_ = std::max(1, env_int("P100E_DISK_MIN_ROWS", 1024));
        dt_read_mbps_ = std::max(1, env_int("P100E_DISK_READ_MBPS", 1500));
        dt_pf_tps_ = std::max(1, env_int("P100E_DISK_PF_TPS", 400));
        dt_exit_s_ = std::max(0, env_int("P100E_DISK_EXIT_S", 20));
        std::vector<std::pair<std::string, std::string>> bad;
        dtier::scan_dir(p_.cache_dir, dt_id_, D_, bad);
        for (const auto & b : bad)
            fprintf(stderr, "engine_tp: disk tier: %s refused (%s), left in place\n", b.first.c_str(), b.second.c_str());
        dt_on_ = true;
        dt_cap_now(0);
        dt_count();
        fprintf(stderr, "engine_tp: disk tier: %s, %d entr%s (%.2f GiB, cap %.1f GiB), %zu file(s) refused; "
                        "checkpoints per entry %d, numerics %016llx\n",
                p_.cache_dir.c_str(), dt_n_.load(), dt_n_.load() == 1 ? "y" : "ies", dt_bytes_.load() / 1073741824.0,
                dt_cap_ / 1073741824.0, bad.size(), dt_max_ck_, (unsigned long long) dt_id_.numerics);
        fflush(stderr);
    }

    // entries on disk (listed + read back and unchanged) for /metrics (read by other threads)
    void dt_count() {
        uint64_t b = 0;
        int n = 0;
        for (const auto & r : D_) { b += r.bytes; ++n; }
        for (const auto & kv : E_) if (kv.second.disk_clean) { b += kv.second.disk.bytes; ++n; }
        dt_n_ = n;
        dt_bytes_ = b;
    }

    // least recently used files deleted until the disk tier plus `extra` bytes fit in the cap (files of entries read
    // back into RAM count, but stay)
    void dt_cap_now(uint64_t extra) {
        for (const auto & kv : E_) if (kv.second.disk_clean) extra += kv.second.disk.bytes;
        std::vector<size_t> del = dtier::over_cap(D_, dt_cap_, extra);
        std::sort(del.begin(), del.end());
        for (size_t k = del.size(); k-- > 0;) {
            const dtier::rec & r = D_[del[k]];
            fprintf(stderr, "engine_tp: disk tier: cap %.1f GiB: deleting %s (%zu rows, %.0f MiB)\n", dt_cap_ / 1073741824.0,
                    r.path.c_str(), r.keys.size(), r.bytes / 1048576.0);
            std::remove(r.path.c_str());
            D_.erase(D_.begin() + (long) del[k]);
        }
        dt_count();
    }

    // finished writes: the spill's checkpoint buffers back to the pool, its record final (or removed on a failure)
    void dt_finish(std::vector<dtier::writer::done> && v) {
        for (auto & d : v) {
            auto f = dt_fly_.find(d.id);
            if (f != dt_fly_.end()) {
                // the pinned host copy is freed here, on the engine thread: cudaFreeHost can synchronize the device,
                // which must not happen on another thread while this one captures a CUDA graph (estimated a few
                // tens of ms per GB, paid when the write ends instead of as a stall at the spill)
                if (f->second.hc) tp_model::free_host_copy(*f->second.hc);
                dt_inflight_ -= std::min(dt_inflight_, f->second.bytes);
                dt_fly_.erase(f);
            }
            for (char * b : d.give_back) ck_free(b);
            auto r = std::find_if(D_.begin(), D_.end(), [&](const dtier::rec & x) { return x.job == d.id; });
            if (d.ok) {
                cs_.disk_spills++;
                if (r != D_.end()) {
                    r->job = 0;
                    fprintf(stderr, "engine_tp: disk tier: wrote %s (%zu rows, %.0f MiB) in %.2f s (%.0f MB/s)\n",
                            r->path.c_str(), r->keys.size(), d.bytes / 1048576.0, d.secs, d.bytes / 1e6 / std::max(1e-6, d.secs));
                }
            } else {
                cs_.disk_fails++;
                fprintf(stderr, "engine_tp: disk tier: write of %s failed (%s): entry dropped\n",
                        r != D_.end() ? r->path.c_str() : "?", d.why.c_str());
                if (r != D_.end()) D_.erase(r);
            }
        }
        if (!v.empty()) dt_count();
    }

    // checkpoints an entry's file keeps: the protected one (the system prompt's end, shared by new chats: ck_keep_idx;
    // the first one before sys-ckpt-keep) and the newest
    std::vector<size_t> dt_pick_ckpts(const ent & e) const {
        std::vector<size_t> v;
        const size_t n = e.cps.size(), m = (size_t) dt_max_ck_;
        const int keep = ck_keep_idx(e);
        for (size_t i = 0; i < n && m > 0; ++i) if ((int) i == keep || n - i < m) v.push_back(i);
        return v;
    }

    static bool dt_saveable(const ent & e) {
        if (e.has_img || e.keys.empty() || e.poisoned) return false;
        for (uint64_t k : e.keys) if (k & IMG_BIT) return false;
        return true;
    }

    std::string dt_new_path(const ent & e) {
        const uint64_t h = dtier::fnv(dtier::FNV0, e.keys.data(), e.keys.size() * 8);
        char b[96];
        snprintf(b, sizeof b, "pc-%016llx-%zu-%llu%s", (unsigned long long) h, e.keys.size(),
                 (unsigned long long) dtier::now_us(), dtier::EXT);
        return (std::filesystem::path(p_.cache_dir) / b).string();
    }

    // spill: the idle offloaded entry o -> a background write; it leaves E_ at once (its host copy leaves the host
    // budget, its checkpoint buffers stay charged until the write ends). false: not saveable (nothing changed)
    bool dt_spill(int o) {
        ent & e = E_.at(o);
        if (!dt_saveable(e) || m_->seq_resident(o) || (int) e.keys.size() != m_->seq_len(o)) return false;
        const auto t0 = clk::now();
        const std::vector<size_t> pick = dt_pick_ckpts(e);
        std::vector<dtier::ck_rec> cks;
        for (size_t i : pick) cks.push_back({e.cps[i].pos, e.cps[i].carry ? 1 : 0});
        const bool has_carry = d_ && d_->has_carry(o);
        const uint64_t seq_bytes = m_->seq_file_bytes(o), host_need = m_->seq_read_host_bytes(o);
        std::vector<char> hdr = dtier::encode_header(dt_id_, e.keys, cks, d_ && e.draft_ok, has_carry, seq_bytes, host_need);
        const uint64_t bytes = hdr.size() + dtier::payload_bytes(dt_id_, has_carry, seq_bytes, cks.size());
        if (bytes > dt_cap_) return false;
        dt_cap_now(bytes);
        const uint64_t held = host_need + (uint64_t) pick.size() * ck_bytes_;
        if (dt_inflight_ > 0 && dt_inflight_ + held > dt_inflight_cap_) {   // the writer is behind: wait for it
            const auto tw = clk::now();
            dt_finish(dt_w_.wait(0));
            fprintf(stderr, "engine_tp: disk tier: waited %.2f s for earlier writes (in-flight cap %llu MiB)\n", secs(tw),
                    (unsigned long long) (dt_inflight_cap_ >> 20));
        }
        std::vector<char> carry;
        if (has_carry) {
            carry.resize((size_t) dt_id_.n_embd * 4);
            d_->carry_to_host(o, (float *) carry.data());
        }
        ck_join();
        auto hc = std::make_shared<tp_model::host_copy>();
        try {
            *hc = m_->seq_detach_host(o);   // the tp_model sequence is gone from here on
        } catch (const std::exception & ex) {
            fprintf(stderr, "engine_tp: disk tier: entry %d not spilled (%s)\n", o, ex.what());
            return false;
        }
        dtier::writer::job j;
        j.path = dt_new_path(e);
        j.own.reserve(3);
        j.own.push_back(std::move(hdr));
        j.own.push_back(std::move(carry));
        j.own.push_back(hc->head);
        for (const auto & v : j.own) if (!v.empty()) j.segs.push_back({v.data(), v.size()});
        for (size_t r = 0; r < hc->host.size(); ++r) j.segs.push_back({hc->host[r], hc->bytes[r]});
        for (size_t i : pick) {
            j.segs.push_back({e.cps[i].buf, ck_bytes_});
            j.give_back.push_back(e.cps[i].buf);
        }
        for (size_t i = 0; i < e.cps.size(); ++i)   // checkpoints not written: back to the pool now
            if (std::find(pick.begin(), pick.end(), i) == pick.end()) ck_free(e.cps[i].buf);
        j.bytes = bytes;
        dtier::rec r;
        r.path = j.path;
        r.keys = std::move(e.keys);
        r.cks = cks;
        r.draft_ok = d_ && e.draft_ok;
        r.has_carry = has_carry;
        r.seq_bytes = seq_bytes;
        r.host_need = host_need;
        r.hdr_bytes = j.own[0].size();
        r.bytes = bytes;
        r.used = dtier::now_us();
        E_.erase(o);
        if (d_) d_->carry_drop(o);
        r.job = dt_w_.submit(std::move(j));
        dt_fly_[r.job] = {held, hc};
        dt_inflight_ += held;
        fprintf(stderr, "engine_tp: disk tier: spilling entry %d (%zu rows, %zu checkpoint(s), %.0f MiB) to %s (engine "
                        "thread %.1f ms, %llu MiB in flight)\n", o, r.keys.size(), cks.size(), bytes / 1048576.0,
                r.path.c_str(), 1e3 * secs(t0), (unsigned long long) (dt_inflight_ >> 20));
        D_.push_back(std::move(r));
        dt_count();
        return true;
    }

    // a read-back is worth it: `rows` more reused rows than the best RAM entry, the read estimated faster than their
    // prefill
    bool dt_worth(int rows, uint64_t bytes) const {
        if (rows < dt_min_rows_) return false;
        const double t_read = (double) bytes / (dt_read_mbps_ * 1e6), t_pf = (double) rows / dt_pf_tps_;
        return t_read < t_pf;
    }

    // the disk entry D_[di] back into host RAM as an idle offloaded entry (pinned host copy + its checkpoints); its id,
    // or -1 (the entry stays listed when only room was missing, else its file is deleted)
    int dt_load(size_t di) {
        if (D_[di].job) {   // still being written: wait for it, then find it again
            const std::string path = D_[di].path;
            dt_finish(dt_w_.wait(D_[di].job));
            auto it = std::find_if(D_.begin(), D_.end(), [&](const dtier::rec & x) { return x.path == path; });
            if (it == D_.end()) return -1;
            di = (size_t) (it - D_.begin());
        }
        dtier::rec r = D_[di];
        D_.erase(D_.begin() + (long) di);
        const auto t0 = clk::now();
        // host room: other offloaded entries go to disk (or are dropped), least recently used first
        while (m_->host_used() + r.host_need > m_->host_budget()) {
            const int o = lru_offloaded();
            if (o < 0) break;
            release_offloaded(o);
        }
        if (m_->host_used() + r.host_need > m_->host_budget()) {
            fprintf(stderr, "engine_tp: disk tier: no host room to read %s (%.0f MiB; host %zu of %zu MiB)\n",
                    r.path.c_str(), r.host_need / 1048576.0, m_->host_used() >> 20, m_->host_budget() >> 20);
            D_.push_back(r);
            dt_count();
            return -1;
        }
        FILE * f = fopen(r.path.c_str(), "rb");
        if (!f) {
            cs_.disk_fails++;
            fprintf(stderr, "engine_tp: disk tier: %s is gone: entry forgotten\n", r.path.c_str());
            dt_count();
            return -1;
        }
        int id = -1;
        size_t n_ck = 0;
        try {
            std::vector<float> carry(dt_id_.n_embd, 0.0f);
            if (fseek64(f, r.carry_off()) != 0) throw std::runtime_error("seek failed");
            if (r.has_carry && fread(carry.data(), 4, carry.size(), f) != carry.size()) throw std::runtime_error("short file");
            if (fseek64(f, r.seq_off(dt_id_.n_embd)) != 0) throw std::runtime_error("seek failed");
            id = m_->seq_read(f);   // fingerprint checked again; pinned host copy, counted in the host budget
            const std::vector<int32_t> & tk = m_->seq_tokens(id);
            if ((size_t) m_->seq_len(id) != r.keys.size() || tk.size() != r.keys.size())
                throw std::runtime_error("sequence length does not match the keys");
            for (size_t i = 0; i < tk.size(); ++i)
                if ((uint64_t) (uint32_t) tk[i] != r.keys[i]) throw std::runtime_error("tokens do not match the keys");
            ent e;
            e.open = true;   // not evicted / its checkpoints not recycled while they are read
            e.keys = r.keys;
            e.toks = tk;
            e.draft_ok = d_ != nullptr && r.draft_ok;
            e.t_used = ++tick_;
            E_[id] = std::move(e);
            ck_loading_ = id;   // ck_alloc's open-first pick leaves this entry's just-read checkpoints alone
            if (d_) {
                if (r.has_carry) d_->carry_from_host(id, carry.data());
                else d_->carry_drop(id);
            }
            for (size_t i = 0; i < r.cks.size(); ++i) {
                char * b = ck_alloc();
                if (!b) break;   // no checkpoint room: the rest stay on disk only (the entry's end is still reusable)
                if (fseek64(f, r.ck_off(dt_id_.n_embd, (int) i, ck_bytes_)) != 0 || fread(b, 1, ck_bytes_, f) != ck_bytes_) {
                    ck_free(b);
                    throw std::runtime_error("short file (checkpoint)");
                }
                ckpt c;
                c.pos = r.cks[i].pos;
                c.buf = b;
                c.carry = r.cks[i].carry != 0 && d_;
                c.lru = ++tick_;
                auto & cv = E_.at(id).cps;
                cv.insert(std::lower_bound(cv.begin(), cv.end(), c.pos, [](const ckpt & a, int p) { return a.pos < p; }), c);
                ++n_ck;
            }
        } catch (const std::exception & ex) {
            ck_loading_ = -1;
            fclose(f);
            if (id >= 0) { if (E_.count(id)) drop_entry(id); else m_->seq_free(id); }
            cs_.disk_fails++;
            const std::string w = ex.what();
            const bool transient = w.find("pinned") != std::string::npos || w.find("budget") != std::string::npos;
            fprintf(stderr, "engine_tp: disk tier: reading %s failed (%s): %s\n", r.path.c_str(), w.c_str(),
                    transient ? "kept" : "file deleted");
            if (transient) D_.push_back(r);
            else std::remove(r.path.c_str());
            dt_count();
            return -1;
        }
        ck_loading_ = -1;
        fclose(f);
        ent & e = E_.at(id);
        e.open = false;
        e.t_used = ++tick_;
        r.used = dtier::now_us();
        r.job = 0;
        dtier::touch(r.path);
        e.disk = r;
        e.disk_clean = true;
        cs_.disk_hits++;
        dt_count();
        const double s = secs(t0);
        fprintf(stderr, "engine_tp: disk tier: read %s back (%zu rows, %zu of %zu checkpoint(s), %.0f MiB) in %.2f s "
                        "(%.0f MB/s)\n", r.path.c_str(), r.keys.size(), n_ck, r.cks.size(), r.bytes / 1048576.0, s,
                r.bytes / 1e6 / std::max(1e-6, s));
        return id;
    }

    // the entry is about to change: its file (read back earlier) no longer describes it and is deleted
    void dt_dirty(ent & e) {
        if (!e.disk_clean) return;
        std::remove(e.disk.path.c_str());
        e.disk_clean = false;
        e.disk = dtier::rec{};
        dt_count();
    }

    // the idle entry id (resident or offloaded) -> its file, synchronously (shutdown)
    bool dt_write_sync(int id, std::string & path) {
        ent & e = E_.at(id);
        const std::vector<size_t> pick = dt_pick_ckpts(e);
        std::vector<dtier::ck_rec> cks;
        for (size_t i : pick) cks.push_back({e.cps[i].pos, e.cps[i].carry ? 1 : 0});
        std::vector<float> carry(dt_id_.n_embd, 0.0f);
        const bool has_carry = d_ && d_->carry_to_host(id, carry.data());
        const uint64_t seq_bytes = m_->seq_file_bytes(id), host_need = m_->seq_read_host_bytes(id);
        const std::vector<char> hdr =
            dtier::encode_header(dt_id_, e.keys, cks, d_ && e.draft_ok, has_carry, seq_bytes, host_need);
        const uint64_t bytes = hdr.size() + dtier::payload_bytes(dt_id_, has_carry, seq_bytes, cks.size());
        if (bytes > dt_cap_) return false;
        dt_cap_now(bytes);
        path = dt_new_path(e);
        const std::string tmp = path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (!f) return false;
        bool ok = true;
        try {
            auto wr = [&](const void * p, size_t n) {
                if (n && fwrite(p, 1, n, f) != n) throw std::runtime_error("write failed (disk full?)");
            };
            wr(hdr.data(), hdr.size());
            if (has_carry) wr(carry.data(), carry.size() * 4);
            m_->seq_write(id, f);
            ck_join();
            for (size_t i : pick) wr(e.cps[i].buf, ck_bytes_);
            if (fflush(f) != 0) throw std::runtime_error("flush failed");
#ifdef _WIN32
            if (_commit(_fileno(f)) != 0) throw std::runtime_error("commit failed");
#else
            if (fsync(fileno(f)) != 0) throw std::runtime_error("fsync failed");
#endif
        } catch (const std::exception & ex) {
            fprintf(stderr, "engine_tp: disk tier: writing entry %d failed (%s)\n", id, ex.what());
            ok = false;
        }
        if (fclose(f) != 0) ok = false;
        std::error_code ec;
        if (ok && std::filesystem::file_size(tmp, ec) != bytes) ok = false;
        if (ok) {
            std::filesystem::rename(tmp, path, ec);
            ok = !ec;
        }
        if (!ok) { std::remove(tmp.c_str()); return false; }
        dtier::rec r;   // counted by the cap of the next writes (shutdown only: no keys needed)
        r.path = path;
        r.bytes = bytes;
        r.used = dtier::now_us();
        D_.push_back(std::move(r));
        return true;
    }

    // shutdown: pending spills finish, then idle entries only in RAM are written (most recently used first, within
    // P100E_DISK_EXIT_S); their mtimes are set oldest first so the next start's LRU order is the use order
    void dt_exit() {
        if (!dt_on_) return;
        try {
            dt_finish(dt_w_.wait(0));
            std::vector<std::pair<uint64_t, int>> v;
            for (const auto & kv : E_)
                if (!kv.second.open && dt_saveable(kv.second)) v.push_back({kv.second.t_used, kv.first});
            std::sort(v.rbegin(), v.rend());
            const auto t0 = clk::now();
            std::vector<std::string> done;   // most recent first
            int n_ok = 0, n_skip = 0;
            uint64_t b = 0;
            for (const auto & x : v) {
                ent & e = E_.at(x.second);
                if (e.disk_clean) { done.push_back(e.disk.path); continue; }   // its file is current
                // estimated at P100E_DISK_WRITE_MBPS (default 400; an NVMe SSD wrote 487 MB/s with fsync)
                const double est = (double) (m_->seq_file_bytes(x.second) + dt_pick_ckpts(e).size() * ck_bytes_) /
                                   (std::max(1, env_int("P100E_DISK_WRITE_MBPS", 400)) * 1e6);
                if (dt_exit_s_ <= 0 || secs(t0) + est > dt_exit_s_ || m_->ar_failed()) { ++n_skip; continue; }
                std::string path;
                if (dt_write_sync(x.second, path)) {
                    done.push_back(path);
                    ++n_ok;
                    b += std::filesystem::file_size(path);
                }
            }
            for (size_t k = done.size(); k-- > 0;) dtier::touch(done[k]);
            fprintf(stderr, "engine_tp: disk tier: shutdown: %d entr%s written (%.0f MiB) in %.1f s, %d skipped (time)\n",
                    n_ok, n_ok == 1 ? "y" : "ies", b / 1048576.0, secs(t0), n_skip);
        } catch (const std::exception & ex) {
            fprintf(stderr, "engine_tp: disk tier: shutdown write stopped (%s)\n", ex.what());
        } catch (...) {
        }
        dt_w_.stop();
        dt_finish(dt_w_.poll());
        fflush(stderr);
    }

    engine_tp_params p_;
    engine_info info_;
    std::unique_ptr<tp_model> m_;
    std::unique_ptr<tp_mtp> d_;
    mtp_opts mo_;
    std::map<int, ent> E_;           // open sequences and idle cache entries, by tp_model sequence id
    uint64_t tick_ = 0;
    uint64_t img_uniq_ = 0;
    size_t ck_bytes_ = 0;
    int ck_n_ = 0;                   // pinned checkpoint buffers (live + spare)
    std::vector<char *> ck_spare_;
    std::vector<char *> ck_ready_;   // allocated by ck_thread_ (nullptr = failed), under ck_mu_
    std::mutex ck_mu_;
    std::condition_variable ck_cv_;
    std::thread ck_thread_;
    int ck_pending_ = 0;             // allocations requested, not yet in ck_ready_ (under ck_mu_)
    bool ck_quit_ = false;
    cache_stats cs_;
    engine_stats st_;
    int lcp_min_ = 1024;             // P100E_LCP_CKPT
    int ck_every_ = 8192;            // P100E_CKPT_EVERY
    bool ck_room_ = true;            // P100E_CKPT_ROOM
    int takeover_tail_ = 8192;       // P100E_TAKEOVER_TAIL
    bool takeover_any_ = true;       // P100E_TAKEOVER_ANY
    bool sys_ck_ = true;             // P100E_SYS_CKPT
    bool ck_keep_lowest_ = true;     // P100E_CKPT_KEEP_LOWEST
    bool ck_keep_sys_ = true;        // P100E_CKPT_KEEP_SYS
    bool ck_open_first_ = true;      // P100E_CKPT_OPEN_FIRST
    int ck_loading_ = -1;            // the entry dt_load is reading its checkpoints into (open, not a running prompt)
    bool fork_open_ = false;         // P100E_FORK_OPEN
    uint64_t ck_fail_ = 0;
    std::vector<float> dec_L_;       // decode_'s logits rows, reused across steps
    // disk tier (engine thread only, except dt_n_ / dt_bytes_ for /metrics)
    bool dt_on_ = false;             // --p100e-cache-dir given and usable
    bool dt_warm_ = false;           // the warm-up runs: no spills, no disk matches
    dtier::ident dt_id_;             // what a file must match (fingerprint, numerics hash, sizes)
    std::vector<dtier::rec> D_;      // entries on disk (or being written: job != 0), not in E_
    dtier::writer dt_w_;             // the background writer of spills
    struct dt_flight { uint64_t bytes = 0; std::shared_ptr<tp_model::host_copy> hc; };
    std::map<uint64_t, dt_flight> dt_fly_;   // writer job -> the pinned host copy (+ checkpoints) it still reads
    uint64_t dt_inflight_ = 0, dt_inflight_cap_ = 0, dt_cap_ = 0;
    int dt_max_ck_ = 8, dt_min_rows_ = 1024, dt_read_mbps_ = 1500, dt_pf_tps_ = 400, dt_exit_s_ = 20;
    std::atomic<int> dt_n_{0};
    std::atomic<uint64_t> dt_bytes_{0};
};

} // namespace

std::unique_ptr<engine> make_engine_tp(const engine_tp_params & p) {
    return std::make_unique<engine_tp>(p);
}

} // namespace p100e
