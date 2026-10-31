// fn_conv_cache: engine_fn's multi-conversation cache. Several conversations keep their
// checkpoints (fn_model::state_ck: delta-net state, PLE history, indexer tail, draft carry) in host RAM; a new prompt
// resumes from the deepest checkpoint inside the prefix it shares with ANY kept conversation, not only the last one.
//
// Attention KV (and the QSA block keys) are positional: one copy on the GPU, rows [0, n) of whatever ran last. Each
// entry therefore keeps kv_from: the GPU rows [0, kv_from) still hold this conversation's rows (invariant), and its
// host row copies (fn_model::rows_ck) cover [kv_from, deepest checkpoint). Before the GPU rows from d0 on are
// overwritten (a restore of another entry's rows, a prefill, a reset), every entry with kv_from > d0 copies the GPU
// rows [d0, min(kv_from, its deepest checkpoint)) to host RAM first and moves kv_from down to d0. The active entry
// (the one being fed) has no host rows: its kv_from follows its newest checkpoint.
//
// A request that extends an entry's whole checkpointed part (its deepest checkpoint is the resume point) continues that
// entry; otherwise (a borrowed prefix: a subagent with the same system prompt, an edited last message) the entry stays
// parked and the request gets a new entry. Eviction: whole entries, least recently used first, when the byte budget
// or the entry count is exceeded or free RAM drops under the reserve; the active entry only loses its oldest
// checkpoints.
//
// Sequence slots (docs/FN_MULTICHAT.md piece 3, fn_model::opts::n_seq): every slot has its own GPU rows, so each entry
// records the slot whose rows [0, kv_from) it relies on (`slot`; meaningless while kv_from == 0) and every slot has its
// own active entry (live_[slot]). open / reset / checkpoint / abandon name the slot (the cache switches the model to it)
// and park only the entries on that slot. A prefix whose rows sit on another slot is copied through host RAM (that
// entry is left as it was), so a cached conversation can be restored into any free slot. With one slot every entry is
// on slot 0 and the behaviour is the single-slot one.
#pragma once

#include "fn_model.h"
#include "ram_guard.h"
#include "fn_host_arena.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

namespace p100e {

class fn_conv_cache {
public:
    struct stats { int entries = 0, parked_rows = 0, ckpts = 0; size_t bytes = 0, row_bytes = 0; int64_t rows_saved = 0, rows_restored = 0; double t_save = 0, t_restore = 0;
                  size_t arena_bytes = 0, arena_free = 0, arena_miss = 0; int64_t cks_skipped = 0, parks_dropped = 0, frag_evicts = 0, abandons = 0; };

    fn_conv_cache(fn_model & m, size_t budget_bytes, int max_convs, int64_t reserve_mb, int max_pins = 2)
        : m_(m), budget_(budget_bytes), max_(std::max(1, max_convs)), pins_(std::max(0, max_pins)), reserve_mb_(reserve_mb), res_(fn_arena() != nullptr),
          live_((size_t) std::max(1, m.n_slots()), nullptr) {}

    bool on() const { return budget_ > 0; }

    // a prompt (row keys = token ids; image rows bit 63 | hash, vision mm_row_keys): restores the
    // model to the best checkpoint of any entry (or resets it to 0) and makes the prompt the active entry; returns the
    // rows reused (always < keys.size(); a checkpoint position, never inside an image: engine_fn plans none there)
    // pin_at: the prompt's system-prompt end (-1: none); a borrow of exactly that prefix pins it (it is shared)
    // slot: the model slot the prompt runs on (free; the model is left on it)
    int open(int slot, const std::vector<uint64_t> & keys, int pin_at = -1) {
        on_slot_(slot);
        ++tick_;
        int r = 0;
        entry * c = best_(keys, r);
        if (!c) {
            prep_park_(0, nullptr, -1);
            park_all_(0);
            live_[cur_] = add_(keys, 0);
            return 0;
        }
        // c's rows are on another slot: copied from there (c unchanged); c is continued only when no other slot has it
        // active (nothing of c lies past the resume point)
        const bool away = c->kv_from > 0 && c->slot != cur_;
        const bool cont = !c->pinned && c->cks.back().n_past == r && !(is_live_(c) && c != live_[cur_]);
        const int d0 = away ? 0 : std::min(c->kv_from, r);
        // the recurrent state first (it does not touch the attention rows; a park_ below may drop c's checkpoints)
        {   // an image row's key (bit 63 | hash) is the PLE n-gram's image token in the history
            std::vector<int32_t> h((size_t) r);
            for (int i = 0; i < r; ++i) h[(size_t) i] = (keys[(size_t) i] >> 63) ? m_.image_token() : (int32_t) keys[(size_t) i];
            m_.history_set(h);
        }
        for (auto it = c->cks.rbegin(); it != c->cks.rend(); ++it) if (it->n_past == r) { m_.state_restore(*it); break; }
        prep_park_(d0, c, (!away && c->kv_from > r && !cont) ? r : -1, away ? std::min(c->kv_from, r) : 0);
        for (auto & e : ents_) if (&e != c && e.slot == cur_) park_(e, d0);   // their rows before the restore / prefill overwrites them
        if (away) {                                   // c's rows [0, min(kv_from, r)) from its slot, then its host rows
            const auto t0 = clk::now();
            {
                fn_model::rows_ck tmp;
                m_.use_slot(c->slot);
                m_.rows_save(0, std::min(c->kv_from, r), tmp);
                m_.use_slot(cur_);
                m_.rows_restore(tmp, r);
            }
            if (c->kv_from < r) for (const auto & s : c->segs) m_.rows_restore(s, r);
            st_.rows_restored += r;
            st_.t_restore += secs_(t0);
        } else if (c->kv_from > r) {                  // c's rows [0, kv_from) are still on the GPU
            if (!cont) park_(*c, r);                  // branch: c keeps its rows past r
        } else if (c->kv_from < r) {
            const auto t0 = clk::now();
            for (const auto & s : c->segs) { m_.rows_restore(s, r); st_.rows_restored += std::max(0, std::min(r, s.r1) - s.r0); }
            st_.t_restore += secs_(t0);
        }
        if (cont) {   // the same conversation, one turn on
            c->keys = keys;
            c->segs.clear();
            c->kv_from = r;
            c->slot = cur_;
            c->used = tick_;
            live_[cur_] = c;
        } else {
            c->used = tick_;
            if (pin_at == r && pins_ > 0 && !c->pinned) {   // a second conversation with this system prompt: pin it
                const std::vector<uint64_t> pre(keys.begin(), keys.begin() + r);
                bool have = false;
                for (auto & e : ents_) have = have || (e.pinned && e.keys == pre);
                if (!have) {
                    entry * p = add_(pre, r);
                    p->pinned = true;
                    for (const auto & k : c->cks) if (k.n_past == r) p->cks.push_back(k);
                    remember_(pre);
                    trim_pins_();
                }
            }
            live_[cur_] = add_(keys, r);
        }
        evict_();
        return r;
    }

    // the slot whose GPU rows hold the best resume point for these keys (-1: none there): engine_fn opens the prompt on
    // that slot when it is free (no row copies)
    int best_slot(const std::vector<uint64_t> & keys) {
        int r = 0;
        const entry * c = best_(keys, r);
        return c && c->kv_from > 0 ? c->slot : -1;
    }

    // a plain seq_open or a reset on this slot: its GPU rows from 0 on are about to change
    void reset(int slot) {
        on_slot_(slot);
        prep_park_(0, nullptr, -1);
        park_all_(0);
        live_[cur_] = nullptr;
        evict_();
    }

    // an exception escaped a request (open, park, restore, prefill, decode): the model's rows are no
    // longer known. Every entry that relies on rows still in the model (kv_from > 0: the active one, a half-parked one,
    // one whose park threw) is dropped; entries kept wholly in host RAM (kv_from == 0) stay. The caller resets the model.
    // Never throws (no row copies).
    // slot: the failed request's slot; only the entries on its rows go (entries on other slots' rows stay)
    void abandon(int slot) {
        on_slot_(slot);
        for (auto it = ents_.begin(); it != ents_.end();) {
            if (&*it == live_[cur_] || (it->kv_from > 0 && it->slot == cur_)) { unlive_(&*it); it = ents_.erase(it); } else ++it;
        }
        live_[cur_] = nullptr;
        ++st_.abandons;
    }

    // the active entry's checkpoint at the model's n_past (during its prefill). pin: the end of the prompt's system
    // message. A system prompt seen before (in the last 32 conversations) gets a pinned prefix entry instead (kept
    // outside the conversation LRU, so a new conversation with it borrows it even after every conversation that had it
    // was evicted); a first-seen one stays an ordinary checkpoint (one-off prompts do not push the shared ones out)
    void checkpoint(int slot, bool pin = false) {
        on_slot_(slot);
        entry * const live = live_[cur_];
        if (!live) return;
        if (res_) {   // free blocks in the pool first (older checkpoints / parked entries make room)
            const auto sz = m_.state_sizes();
            size_t add = 0;
            for (size_t b : sz) add += fn_host_arena::blocks_for(b) * fn_host_arena::kBlk;
            evict_(add, &sz, nullptr, true);
            if (!fn_arena()->fits(sz)) {   // nothing left to give up: the checkpoint is skipped (the rows stay valid)
                live->kv_from = m_.n_past();
                live->used = ++tick_;
                ++st_.cks_skipped;
                return;
            }
        }
        fn_model::state_ck ck;
        m_.state_save(ck);
        const int n = ck.n_past;
        live->kv_from = n;
        live->used = ++tick_;
        if (pin && pins_ > 0 && n > 0 && (size_t) n <= live->keys.size()) {
            const std::vector<uint64_t> pre(live->keys.begin(), live->keys.begin() + n);
            entry * have = nullptr;
            for (auto & e : ents_) if (e.pinned && e.keys == pre) have = &e;
            const bool seen = remember_(pre);
            if (!have && !seen) {
                live->cks.push_back(std::move(ck));
            } else if (!have) {
                have = add_(pre, n);
                have->pinned = true;
                have->cks.push_back(std::move(ck));
            }
            if (have) {
            if (have->kv_from == 0 || have->slot == cur_) {   // (a prefix whose rows sit on another slot keeps them there)
                have->slot = cur_;
                have->kv_from = std::max(have->kv_from, n);   // the GPU holds rows [0, n) of the prefix now
            }
            have->used = tick_;
            }
            trim_pins_();
        } else {
            live->cks.push_back(std::move(ck));
        }
        evict_();
    }

    // drop every entry (engine_fn::warmup: nothing of the warm-up stays cached); host blocks only
    void clear() {
        ents_.clear();
        for (auto & l : live_) l = nullptr;
        seen_.clear();
        st_ = stats{};
    }

    stats get() const {
        stats s = st_;
        s.entries = (int) ents_.size();
        s.bytes = 0; s.ckpts = 0; s.parked_rows = 0;
        for (const auto & e : ents_) { s.bytes += e.bytes(); s.ckpts += (int) e.cks.size(); for (const auto & g : e.segs) s.parked_rows += g.r1 - g.r0; }
        s.row_bytes = (size_t) m_.row_bytes();
        if (res_) { s.arena_bytes = fn_arena()->size(); s.arena_free = fn_arena()->free_bytes(); s.arena_miss = fn_arena()->misses(); }
        return s;
    }
    size_t budget() const { return budget_; }
    int max_convs() const { return max_; }

private:
    using clk = std::chrono::steady_clock;
    static double secs_(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

    struct entry {
        std::vector<uint64_t> keys;
        std::deque<fn_model::state_ck> cks;    // ascending n_past
        int kv_from = 0;                       // GPU rows [0, kv_from) hold this conversation's rows
        std::vector<fn_model::rows_ck> segs;   // host rows from kv_from on, ascending and contiguous
        uint64_t used = 0;
        bool pinned = false;                   // a shared system-prompt prefix (outside the conversation LRU)
        int slot = 0;                          // the model slot whose GPU rows [0, kv_from) these are
        int need() const { return cks.empty() ? 0 : cks.back().n_past; }
        size_t bytes() const { size_t b = 0; for (const auto & c : cks) b += c.bytes; for (const auto & s : segs) b += s.bytes; return b; }
    };

    // true when this system prompt was seen in the last 32 (then it is not added again)
    bool remember_(const std::vector<uint64_t> & pre) {
        uint64_t h = 1469598103934665603ull ^ (uint64_t) pre.size();
        for (uint64_t k : pre) h = (h ^ k) * 1099511628211ull;
        if (std::find(seen_.begin(), seen_.end(), h) != seen_.end()) return true;
        seen_.push_back(h);
        if (seen_.size() > 32) seen_.pop_front();
        return false;
    }
    void trim_pins_() {   // the least recently used pinned prefixes beyond pins_ go
        int np = 0;
        for (auto & e : ents_) np += e.pinned;
        while (np > pins_) {
            auto v = ents_.end();
            for (auto it = ents_.begin(); it != ents_.end(); ++it) if (it->pinned && !is_live_(&*it) && (v == ents_.end() || it->used < v->used)) v = it;
            if (v == ents_.end()) break;
            ents_.erase(v); --np;
        }
    }
    // the best resume point for these keys over every entry (r = its rows; ties: the current slot's active entry)
    entry * best_(const std::vector<uint64_t> & keys, int & r) {
        entry * c = nullptr;
        r = 0;
        for (auto & e : ents_) {
            size_t l = 0;
            while (l < keys.size() && l < e.keys.size() && keys[l] == e.keys[l]) ++l;
            int best = 0;
            for (auto it = e.cks.rbegin(); it != e.cks.rend(); ++it)
                if ((size_t) it->n_past <= l && (size_t) it->n_past < keys.size()) { best = it->n_past; break; }
            if (best > r || (best == r && best > 0 && &e == live_[cur_])) { r = best; c = &e; }   // ties: the active one (no copies)
        }
        return c;
    }
    void on_slot_(int s) {
        if (s < 0 || s >= (int) live_.size()) throw std::runtime_error("fn_conv_cache: bad slot " + std::to_string(s));
        cur_ = s;
        m_.use_slot(s);
    }
    bool is_live_(const entry * e) const { for (const entry * l : live_) if (l == e) return true; return false; }
    void unlive_(const entry * e) { for (auto & l : live_) if (l == e) l = nullptr; }

    entry * add_(const std::vector<uint64_t> & keys, int kv_from) {
        ents_.emplace_back();
        entry & e = ents_.back();
        e.keys = keys; e.kv_from = kv_from; e.used = tick_; e.slot = cur_;
        return &e;
    }

    // the GPU rows from d0 on are about to change: e copies the ones it still needs
    void park_(entry & e, int d0) {
        if (e.kv_from <= d0) return;
        const int need = e.need();
        if (need <= e.kv_from) e.segs.clear();   // host rows past the deepest checkpoint are never read
        const int hi = std::min(e.kv_from, need);
        if (hi > d0) {
            const double want = m_.row_bytes() * (hi - d0);
            const uint64_t avail = res_ ? 0 : ram_available_bytes();   // reserved: the memory is already ours
            if (res_ && !fn_arena()->fits(m_.rows_sizes(d0, hi))) {
                e.cks.clear(); e.segs.clear();    // too few free pool blocks: the entry is dropped (evict_ erases it)
                ++st_.parks_dropped;
            } else if (reserve_mb_ > 0 && avail && (double) avail < want + (double) ((uint64_t) reserve_mb_ << 20)) {
                e.cks.clear(); e.segs.clear();    // no room: the entry is dropped (evict_ erases it)
            } else {
                const auto t0 = clk::now();
                fn_model::rows_ck s;
                m_.rows_save(d0, hi, s);
                e.segs.insert(e.segs.begin(), std::move(s));
                st_.rows_saved += hi - d0;
                st_.t_save += secs_(t0);
            }
        }
        e.kv_from = d0;
    }
    void park_all_(int d0) { for (auto & e : ents_) if (e.slot == cur_) park_(e, d0); }   // the current slot's entries

    // before the parks of an open() / reset(): evict until the pool has free blocks for every row
    // copy the parks will make (entries other than `c` park rows [d0, ...); c itself parks [rc, ...) when rc >= 0; only
    // entries on the current slot park), plus the temporary copy of rows [0, tmp_rows) of open()'s slot-to-slot restore
    void prep_park_(int d0, const entry * c, int rc, int tmp_rows = 0) {
        if (!res_) return;
        std::vector<size_t> sz;
        size_t add = 0;
        if (tmp_rows > 0) for (size_t b : m_.rows_sizes(0, tmp_rows)) { sz.push_back(b); add += fn_host_arena::blocks_for(b) * fn_host_arena::kBlk; }
        for (auto & e : ents_) {
            if (&e != c && e.slot != cur_) continue;
            const int from = &e == c ? rc : d0;
            if (from < 0 || e.kv_from <= from) continue;
            const int hi = std::min(e.kv_from, e.need());
            if (hi <= from) continue;
            for (size_t b : m_.rows_sizes(from, hi)) { sz.push_back(b); add += fn_host_arena::blocks_for(b) * fn_host_arena::kBlk; }
        }
        if (!sz.empty()) evict_(add, &sz, c, false, true);
    }

    // over the entry count: whole conversations, least recently used first. Over the byte budget (or under the RAM
    // reserve), spread: first the parked conversations' middle checkpoints (each keeps its deepest one, the resume
    // point of its next turn, and its first one), least recently used first, then whole parked conversations, then
    // pinned prefixes; the active entry only loses its oldest checkpoints, and only to the byte budget.
    void evict_(size_t add = 0, const std::vector<size_t> * need_runs = nullptr, const entry * prot = nullptr, bool trim_live = false, bool live_ok = false) {
        const bool pre = need_runs != nullptr;   // making room for a save (see prep_park_ / checkpoint), not the end-of-turn pass
        const size_t limit = budget_ > add ? budget_ - add : 0;
        auto short_ = [&] { return pre && !fn_arena()->fits(*need_runs); };
        for (auto it = ents_.begin(); it != ents_.end();) {   // entries without a checkpoint cannot be resumed
            if (!pre && !is_live_(&*it) && it->cks.empty()) it = ents_.erase(it); else ++it;
        }
        auto total = [&] { size_t b = 0; for (const auto & e : ents_) b += e.bytes(); return b; };
        auto low_ram = [&] {
            if (reserve_mb_ <= 0 || res_) return false;   // reserved: the cache's RAM is already locked, evicting frees nothing for others
            const uint64_t a = ram_available_bytes();
            return a != 0 && a < ((uint64_t) reserve_mb_ << 20);
        };
        auto lru = [&](auto pred) {
            auto v = ents_.end();
            for (auto it = ents_.begin(); it != ents_.end(); ++it)
                if ((!is_live_(&*it) || (live_ok && &*it == live_[cur_])) && &*it != prot && pred(*it) && (v == ents_.end() || it->used < v->used)) v = it;
            return v;
        };
        auto convs = [&] { int n = 0; for (const auto & e : ents_) n += !e.pinned; return n; };
        while (!pre && convs() > max_) {
            auto v = lru([](const entry & e) { return !e.pinned; });
            if (v == ents_.end()) break;
            ents_.erase(v);
        }
        while (total() > limit || low_ram() || short_()) {
            if (pre && total() <= limit) ++st_.frag_evicts;   // over only because the pool has too few free blocks (budget rounding)
            auto v = lru([](const entry & e) { return !e.pinned && e.cks.size() > 2; });
            if (v != ents_.end()) { v->cks.erase(v->cks.end() - 2); continue; }
            v = lru([](const entry & e) { return !e.pinned; });
            if (v == ents_.end() && !pre) v = lru([](const entry &) { return true; });   // pinned prefixes
            if (v == ents_.end() && pre) v = lru([](const entry & e) { return e.pinned; });
            if (v == ents_.end()) break;
            unlive_(&*v);   // (live_ok only, the current slot's: open() / reset() set it again right after)
            ents_.erase(v);
        }
        // only the active entry is left over the budget: its oldest checkpoints go (low RAM alone does not trim it: the
        // single-conversation checkpoints never had a RAM check)
        // (the current slot's first, then the other slots' active entries)
        for (size_t i = 0; i < live_.size() && (!pre || trim_live); ++i) {
            entry * const l = live_[((size_t) cur_ + i) % live_.size()];
            while (l && !l->cks.empty() && (total() > limit || short_())) l->cks.pop_front();
        }
    }

    fn_model & m_;
    size_t budget_;
    int max_;
    int pins_;
    int64_t reserve_mb_;
    bool res_;   // the cache lives in the pinned arena (fn_host_arena.h)
    std::list<entry> ents_;
    std::vector<entry *> live_;   // per model slot: the entry being fed there (after its close: the last one fed there)
    int cur_ = 0;                 // the slot of the current open / reset / checkpoint / abandon
    uint64_t tick_ = 0;
    std::deque<uint64_t> seen_;   // hashes of the last 32 system-prompt prefixes
    stats st_;
};

} // namespace p100e
