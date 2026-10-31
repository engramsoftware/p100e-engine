// ink_engine (server/ink_engine.h) on ink_model + inkv::encoder.
#include "ink_engine.h"
#include "ink_model.h"
#include "ink_mtp.h"
#include "ink_spec.h"
#include "ink_vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>

namespace p100e {

int ink_piece::n_rows() const { return embd ? (int) (embd->size() / 2304) : (int) tokens.size(); }

struct ink_engine::impl {
    ink_engine_params p;
    std::unique_ptr<ink_model> m;
    std::unique_ptr<inkv::encoder> enc;
    std::vector<uint64_t> fed;          // keys of the rows in the state
    std::vector<float> logits;          // next-token logits after the last fed row (valid when !fed.empty())
    // Checkpoints: ink_model::save_state after the first n rows of `fed`. Every
    // checkpoint's rows are a prefix of `fed` (dropped when fed is cut below them), so the global visits' KV rows
    // under it are still the ones it was taken with. Kinds: at the end of a request's prompt (snap_at; the newest
    // INK_CKPT_KEEP are kept, default 4) and every INK_CKPT_ROWS rows of a long prefill (default 4096; 0 = off).
    // Why: some agent clients rewrite the previous turn's tool round on the next turn, so a new prompt can leave the cached
    // rows right after the previous user message, before the last snapshot (one snapshot = a full 22K re-read).
    struct pinned {
        float * p = nullptr;
        pinned() = default;
        pinned(const pinned &) = delete;
        pinned & operator=(const pinned &) = delete;
        pinned(pinned && o) noexcept : p(o.p) { o.p = nullptr; }
        pinned & operator=(pinned && o) noexcept { std::swap(p, o.p); return *this; }
        ~pinned() { if (p) cudaFreeHost(p); }
    };
    struct ckpt { int n; bool end; uint64_t age; std::shared_ptr<pinned> st; size_t st_n = 0; bool sys = false; };   // sys: end of the system messages (never dropped by ck_keep)
    std::vector<ckpt> ck;               // sorted by n
    uint64_t ck_age = 0;
    int ck_rows = 4096, ck_keep = 4;
    void ck_drop_above(int n) { ck.erase(std::remove_if(ck.begin(), ck.end(), [&](const ckpt & c) { return c.n > n; }), ck.end()); }
    void ck_save(int n, bool end, bool sys = false) {
        for (auto & c : ck) if (c.n == n) { c.end |= end; c.sys |= sys; c.age = ++ck_age; return; }   // same rows: same state
        ckpt c; c.n = n; c.end = end; c.sys = sys; c.age = ++ck_age;
        set0();
        const size_t nf = m->state_floats();
        auto sp = std::make_shared<pinned>();
        if (cudaHostAlloc((void **) &sp->p, nf * 4, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("ink_engine: checkpoint: no pinned host RAM");
        }
        m->save_state_to(sp->p);
        c.st = std::move(sp);
        c.st_n = nf;
        ck.insert(std::upper_bound(ck.begin(), ck.end(), n, [](int v, const ckpt & x) { return v < x.n; }), std::move(c));
        int n_end = 0;
        for (const auto & x : ck) n_end += x.end;
        while (n_end > ck_keep) {   // drop the oldest prompt-end checkpoint (keep it if it is also on the interval)
            auto it = std::min_element(ck.begin(), ck.end(), [](const ckpt & a, const ckpt & b) {
                return (a.end ? a.age : UINT64_MAX) < (b.end ? b.age : UINT64_MAX); });
            if ((ck_rows > 0 && it->n % ck_rows == 0) || it->sys) it->end = false; else ck.erase(it);
            n_end--;
        }
    }
    static size_t lcp(const std::vector<uint64_t> & x, const std::vector<uint64_t> & y) {
        size_t n = 0;
        while (n < x.size() && n < y.size() && x[n] == y[n]) n++;
        return n;
    }
    // Conversation store. When a prompt shares no checkpoint with the state (another chat, or a
    // short side request such as an agent client's permission check), the state's rows up to its last checkpoint go to host RAM first (the global visits'
    // KV rows + the MTP context rows, in pinned chunks of CHR rows, plus the checkpoints), and a later prompt that
    // matches a stored conversation further than the state gets it back. A stored copy whose rows are still a prefix of
    // the state (its "shadow", left by a restore) is only extended, so stashing the same chat again copies only its new
    // rows. INK_CONV_MB caps the RAM (default 24576; 0 = off), INK_CONV_MAX the count (default 6); oldest go first.
    static constexpr int CHR = 2048;
    struct conv { uint64_t id = 0, age = 0; std::vector<uint64_t> keys; std::vector<pinned> chunks; std::vector<ckpt> ck; };
    std::vector<conv> store;
    size_t conv_mb = 24576;
    int conv_max = 6;
    uint64_t conv_id = 0;
    size_t chunk_floats() const { return m->global_rows_floats(CHR) + (mtp ? mtp->ctx_rows_floats(CHR) : 0); }
    size_t conv_bytes(const conv & c) const {
        size_t b = c.chunks.size() * chunk_floats() * 4;
        for (const auto & k : c.ck) b += k.st_n * 4;
        return b;
    }
    int conv_find(uint64_t id) const {
        for (int i = 0; i < (int) store.size(); i++) if (store[i].id == id) return i;
        return -1;
    }
    // state rows [a, b) -> conv c's chunks (to_host) or back
    void conv_rows(conv & c, int a, int b, bool to_host) {
        const size_t gf = m->global_rows_floats(CHR);
        while (a < b) {
            const int ci = a / CHR, e = std::min(b, (ci + 1) * CHR);
            while ((int) c.chunks.size() <= ci) {
                if (!to_host) throw std::runtime_error("ink_engine: conversation store: missing rows");
                pinned pc;
                if (cudaHostAlloc((void **) &pc.p, chunk_floats() * 4, cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    throw std::runtime_error("ink_engine: conversation store: no pinned host RAM");
                }
                c.chunks.push_back(std::move(pc));
            }
            float * h = c.chunks[ci].p;
            set0();
            m->global_rows_copy(a, e, h, ci * CHR, CHR, to_host);
            if (mtp) mtp->ctx_rows_copy(a, e, h + gf, ci * CHR, CHR, to_host);
            set0();
            a = e;
        }
    }
    void conv_evict(uint64_t keep) {
        auto total = [&]() { size_t t = 0; for (const auto & c : store) t += conv_bytes(c); return t; };
        while (!store.empty() && ((int) store.size() > conv_max || total() > conv_mb * 1048576ull)) {
            int o = -1;
            for (int i = 0; i < (int) store.size(); i++)
                if (store[i].id != keep && (o < 0 || store[i].age < store[o].age)) o = i;
            if (o < 0) break;
            store.erase(store.begin() + o);
        }
    }
    // the state's rows up to its last checkpoint -> the store; moves the checkpoints out (the caller then resets or
    // replaces the state). Never throws: a failed stash only loses the cached copy.
    void stash(uint64_t keep) {
        if (!conv_mb || ck.empty() || ck.back().n < 512) return;
        const int n = ck.back().n;
        const auto t0 = std::chrono::steady_clock::now();
        int si = -1;
        for (int i = 0; i < (int) store.size(); i++) {
            const conv & c = store[i];
            if (c.keys.size() <= (size_t) n && lcp(c.keys, fed) >= c.keys.size() &&
                (si < 0 || c.keys.size() > store[si].keys.size())) si = i;
        }
        if (si < 0) { store.emplace_back(); store.back().id = ++conv_id; si = (int) store.size() - 1; }
        const uint64_t sid = store[si].id;
        // shadows (no checkpoints) other than this one can never be restored: free them
        store.erase(std::remove_if(store.begin(), store.end(), [&](const conv & c) { return c.id != sid && c.ck.empty(); }),
                    store.end());
        conv & c = store[conv_find(sid)];
        const int from = (int) c.keys.size();
        try {
            conv_rows(c, from, n, true);
        } catch (const std::exception & e) {
            fprintf(stderr, "ink_engine: conversation store: stash failed (%s), dropped\n", e.what());
            store.erase(store.begin() + conv_find(sid));
            ck.clear();
            return;
        }
        c.keys.assign(fed.begin(), fed.begin() + n);
        for (auto & k : ck) {
            auto it = std::find_if(c.ck.begin(), c.ck.end(), [&](const ckpt & x) { return x.n == k.n; });
            if (it != c.ck.end()) *it = std::move(k); else c.ck.push_back(std::move(k));
        }
        std::sort(c.ck.begin(), c.ck.end(), [](const ckpt & a, const ckpt & b) { return a.n < b.n; });
        ck.clear();
        c.age = ++ck_age;
        conv_evict(sid);
        size_t tot = 0;
        for (const auto & x : store) tot += conv_bytes(x);
        fprintf(stderr, "ink_engine: conversation store: kept %d rows (%d new) with %zu checkpoints in %.0f ms; %zu stored, %.1f GiB\n",
                n, n - from, conv_find(sid) >= 0 ? store[conv_find(sid)].ck.size() : (size_t) 0,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), store.size(),
                tot / 1073741824.0);
    }
    // MTP: draft head + verify driver; spec_on = this request uses it; spec_live = the driver holds the state
    // (started at the first decode after a prompt feed; settled before any other state change)
    std::unique_ptr<ink_mtp> mtp;
    std::unique_ptr<ink_spec> spec;
    bool spec_on = false, spec_live = false;

    // make the model state exactly the fed rows (rolls back verified-ahead rows)
    void settle() {
        if (spec_live) { set0(); spec->settle(); spec_live = false; }
    }

    void set0() { cudaSetDevice(0); }   // ink_model runs on the current device 0 (the encoder switches devices)

    void hard_reset() {
        set0();
        spec_live = false;
        m->reset_state();
        if (mtp) mtp->rewind(0);
        fed.clear();
        logits.clear();
    }

    // run rows [a, b) of the prompt (in pieces) at positions a.. in one forward
    void run(const std::vector<ink_piece> & pieces, int a, int b) {
        std::vector<int32_t> toks;
        std::vector<float> emb;
        bool any_img = false;
        int row = 0;
        for (const auto & pc : pieces) {
            const int n = pc.n_rows();
            const int lo = std::max(a, row), hi = std::min(b, row + n);
            if (lo < hi) any_img |= (bool) pc.embd;
            row += n;
        }
        // a forward is either all text or all image rows: the caller's chunking splits at piece borders
        row = 0;
        for (const auto & pc : pieces) {
            const int n = pc.n_rows();
            const int lo = std::max(a, row), hi = std::min(b, row + n);
            if (lo < hi) {
                if (pc.embd) {
                    emb.insert(emb.end(), pc.embd->begin() + (size_t) (lo - row) * 2304, pc.embd->begin() + (size_t) (hi - row) * 2304);
                    toks.insert(toks.end(), (size_t) (hi - lo), 0);
                } else {
                    toks.insert(toks.end(), pc.tokens.begin() + (lo - row), pc.tokens.begin() + (hi - row));
                }
            }
            row += n;
        }
        set0();
        m->forward(toks, a, any_img ? emb.data() : nullptr, false);
        if (mtp) mtp->commit(a, b - a);
        logits = m->logits();
    }
};

ink_engine::ink_engine(const ink_engine_params & p) : p_(std::make_unique<impl>()) {
    p_->p = p;
    p_->set0();
    const bool use_mtp = !p.mtp_path.empty();
    p_->m = std::make_unique<ink_model>(p.model_path, 0, p.n_ctx, use_mtp ? std::max(p.n_ubatch, 8) : p.n_ubatch,
                                        p.expert_host, p.n_gpu);
    if (!p_->m->has_head()) throw std::runtime_error("ink_engine: the model has no output head");
    p_->m->reset_state();
    if (const char * e = getenv("INK_CKPT_ROWS")) p_->ck_rows = std::max(0, atoi(e));
    if (const char * e = getenv("INK_CKPT_KEEP")) p_->ck_keep = std::max(1, atoi(e));
    if (const char * e = getenv("INK_CONV_MB")) p_->conv_mb = (size_t) std::max(0, atoi(e));
    if (const char * e = getenv("INK_CONV_MAX")) p_->conv_max = std::max(1, atoi(e));
    fprintf(stderr, "ink_engine: prompt cache checkpoints every %d rows + the last %d prompt ends; conversation store %zu MiB, "
            "up to %d chats\n", p_->ck_rows, p_->ck_keep, p_->conv_mb, p_->conv_max);
    if (use_mtp) {
        const int dev = p.mtp_device >= 0 ? p.mtp_device : (p.n_gpu > 1 ? 1 : 0);
        p_->mtp = std::make_unique<ink_mtp>(p.mtp_path, *p_->m, p.n_ctx, dev);
        p_->spec = std::make_unique<ink_spec>(*p_->m, *p_->mtp, p.mtp_k);
        if (p.mtp_pmin > 0) p_->spec->pmin = p.mtp_pmin;
        p_->spec_on = true;
        p_->set0();
        fprintf(stderr, "ink_engine: MTP speculative decoding on (k %d%s, pmin %.2f, draft on GPU %d)\n", p.mtp_k,
                p.mtp_k == 0 ? " = auto" : "", p_->spec->pmin, dev);
    }
    if (!p.mmproj_path.empty()) {
        p_->enc = std::make_unique<inkv::encoder>(p.mmproj_path, p.vision_device);
        if (p_->enc->n_embd() != p_->m->hp().n_embd) throw std::runtime_error("ink_engine: mmproj width != model width");
        p_->set0();
    }
}

ink_engine::~ink_engine() = default;

int ink_engine::n_vocab() const { return p_->m->hp().n_vocab_unpadded; }
int ink_engine::n_embd() const { return p_->m->hp().n_embd; }
int ink_engine::n_ctx() const { return p_->p.n_ctx; }
bool ink_engine::has_vision() const { return (bool) p_->enc; }

std::shared_ptr<std::vector<float>> ink_engine::encode_image(const uint8_t * data, size_t n, int & n_rows, double & ms) {
    if (!p_->enc) throw std::runtime_error("image input needs --mmproj");
    const auto t0 = std::chrono::steady_clock::now();
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    std::string err;
    if (!inkv::load_rgb_mem(data, n, w, h, rgb, &err)) throw std::runtime_error("image decode failed: " + err);
    inkv::image img = inkv::preprocess(rgb.data(), w, h, p_->p.image_max_tokens);
    auto out = std::make_shared<std::vector<float>>();
    p_->enc->encode(img, *out);
    p_->set0();
    n_rows = (int) (out->size() / 2304);
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "ink_engine: image %d x %d -> %d x %d = %d rows, %.0f ms\n", w, h, img.tx(), img.ty(), n_rows, ms);
    return out;
}

std::vector<uint64_t> ink_engine::row_keys(const std::vector<ink_piece> & pieces) {
    std::vector<uint64_t> k;
    for (const auto & pc : pieces) {
        if (pc.embd) k.insert(k.end(), (size_t) pc.n_rows(), pc.key | (1ull << 63));
        else for (int32_t t : pc.tokens) k.push_back((uint64_t) (uint32_t) t);
    }
    return k;
}

static bool starts_with(const std::vector<uint64_t> & a, const std::vector<uint64_t> & pre) {
    return pre.size() <= a.size() && std::equal(pre.begin(), pre.end(), a.begin());
}

int ink_engine::prepare(const std::vector<uint64_t> & keys) {
    auto & q = *p_;
    try {
        q.settle();
    } catch (...) {
        q.ck.clear();
        try { q.hard_reset(); } catch (...) {}
        throw;
    }
    if (!q.fed.empty() && !q.logits.empty() && starts_with(keys, q.fed)) return (int) q.fed.size();   // (a)
    // (b): the newest checkpoint inside the rows the prompt shares with the state (and short of the whole prompt:
    // at least one row is fed for the next-token logits)
    const size_t L = impl::lcp(keys, q.fed);
    int best = -1;
    for (int i = 0; i < (int) q.ck.size(); i++)
        if ((size_t) q.ck[i].n <= L && (size_t) q.ck[i].n < keys.size()) best = i;   // ck sorted by n
    // going back far inside the state (e.g. a new chat on the same system prompt): keep the state's rows first, the
    // stored copy then serves this prompt as a branch (no rows to copy back) and the old chat stays whole
    if (best >= 0 && q.ck.back().n > q.ck[best].n + 1024) {
        q.stash(0);
        best = -1;
        for (int i = 0; i < (int) q.ck.size(); i++)
            if ((size_t) q.ck[i].n <= L && (size_t) q.ck[i].n < keys.size()) best = i;
    }
    const int n_cur = best >= 0 ? q.ck[best].n : 0;
    // a stored conversation that reaches further than the state: stash the state, put that one back
    {
        int ti = -1, tj = -1, n_t = 0;
        for (int i = 0; i < (int) q.store.size(); i++) {
            const size_t Ls = impl::lcp(keys, q.store[i].keys);
            for (int j = 0; j < (int) q.store[i].ck.size(); j++) {
                const int n = q.store[i].ck[j].n;
                if ((size_t) n <= Ls && (size_t) n < keys.size() && n > n_t) { n_t = n; ti = i; tj = j; }
            }
        }
        if (ti >= 0 && n_t > n_cur + 256) {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t tid = q.store[ti].id;
            q.stash(tid);
            ti = q.conv_find(tid);
            impl::conv & c = q.store[ti];
            tj = -1;
            for (int j = 0; j < (int) c.ck.size(); j++) if (c.ck[j].n == n_t) tj = j;
            const int x = (int) std::min(impl::lcp(q.fed, c.keys), (size_t) n_t);   // device rows below x already match
            try {
                q.conv_rows(c, x, n_t, false);
                q.set0();
                q.m->load_state_from(c.ck[tj].st->p);
            } catch (...) {
                q.ck.clear();
                q.store.erase(q.store.begin() + ti);
                try { q.hard_reset(); } catch (...) {}
                throw;
            }
            q.spec_live = false;
            if (q.mtp) q.mtp->set_committed(n_t);
            q.fed.assign(c.keys.begin(), c.keys.begin() + n_t);
            q.logits.clear();
            q.ck.clear();
            // a short tail past n_t (the last tool round, which some clients rewrite) is not worth a second copy: take it over
            const bool branch = c.keys.size() > (size_t) n_t + 2048;
            if (!branch) c.keys.resize((size_t) n_t);
            if (branch) {
                // only a prefix of the stored chat (e.g. a new chat on the same system prompt): copy, keep it whole
                for (const auto & k : c.ck) if (k.n <= n_t) q.ck.push_back(k);
            } else {
                for (auto & k : c.ck) if (k.n <= n_t) q.ck.push_back(std::move(k));   // later ones: rows about to change
                c.ck.clear();              // the stored copy is now this state's shadow
            }
            c.age = ++q.ck_age;
            fprintf(stderr, "ink_engine: conversation store: restored a stored chat at %d rows (%d copied back) in %.0f ms\n",
                    n_t, n_t - x, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            return n_t;
        }
    }
    if (best >= 0) {
        const int n = q.ck[best].n;
        q.set0();
        try {
            q.m->load_state_from(q.ck[best].st->p);
        } catch (...) {
            q.ck.clear();
            try { q.hard_reset(); } catch (...) {}
            throw;
        }
        q.fed.resize((size_t) n);
        q.ck_drop_above(n);   // their rows are about to be overwritten
        if (q.mtp) q.mtp->rewind(n);
        q.logits.clear();
        fprintf(stderr, "ink_engine: prompt cache: shares %zu rows, restored the checkpoint at %d (%zu kept)\n", L, n,
                q.ck.size());
        return n;
    }
    // (c): the global visits' KV rows get overwritten from row 0: keep the state in the conversation store first
    if (!q.ck.empty())
        fprintf(stderr, "ink_engine: prompt cache: shares %zu rows, no checkpoint at or below (%zu)\n", L, q.ck.size());
    q.stash(0);
    q.ck.clear();
    q.hard_reset();
    return 0;
}

bool ink_engine::feed(const std::vector<ink_piece> & pieces, const std::vector<uint64_t> & keys, int from, int snap_at,
                      const std::function<bool(int)> & progress, int sys_at) {
    auto & q = *p_;
    const int total = (int) keys.size();
    if (from != (int) q.fed.size()) throw std::runtime_error("ink_engine: feed() must start where prepare() left the state");
    if (q.spec_live) throw std::runtime_error("ink_engine: feed() without prepare() after a generation");
    if (total > q.p.n_ctx) throw std::runtime_error("ink_engine: prompt longer than the context");
    // chunk ends: every n_ubatch rows, every piece border (a forward is all text or all image rows), snap_at
    std::vector<int> cuts;
    {
        int row = 0;
        for (const auto & pc : pieces) { row += pc.n_rows(); cuts.push_back(row); }
        if (snap_at > from && snap_at <= total) cuts.push_back(snap_at);
        if (sys_at > from && sys_at < total) cuts.push_back(sys_at);
        if (q.ck_rows > 0)
            for (int r = (from / q.ck_rows + 1) * q.ck_rows; r < total; r += q.ck_rows) cuts.push_back(r);
        std::sort(cuts.begin(), cuts.end());
    }
    try {
        int a = from;
        size_t ci = 0;
        while (a < total) {
            while (ci < cuts.size() && cuts[ci] <= a) ci++;
            int b = std::min(total, a + q.p.n_ubatch);
            if (ci < cuts.size()) b = std::min(b, cuts[ci]);
            q.run(pieces, a, b);
            q.fed.insert(q.fed.end(), keys.begin() + a, keys.begin() + b);
            a = b;
            const bool at_end = a == snap_at && snap_at > from;
            const bool at_int = q.ck_rows > 0 && a % q.ck_rows == 0 && a < total;
            const bool at_sys = a == sys_at && sys_at > from;
            if (at_end || at_int || at_sys) q.ck_save(a, at_end, at_sys);
            if (progress && !progress(a)) return false;
        }
    } catch (...) {
        q.ck.clear();
        try { q.hard_reset(); } catch (...) {}
        throw;
    }
    return true;
}

void ink_engine::decode(int32_t token) {
    auto & q = *p_;
    if ((int) q.fed.size() >= q.p.n_ctx) throw std::runtime_error("ink_engine: context full");
    q.set0();
    try {
        if (q.spec && q.spec_on) {
            if (!q.spec_live) { q.spec->start((int) q.fed.size(), q.logits); q.spec_live = true; }
            q.spec->decode(token);
            q.logits = q.spec->logits();
        } else {
            q.m->forward({token}, (int) q.fed.size(), nullptr, false);
            if (q.mtp) q.mtp->commit((int) q.fed.size(), 1);
            q.logits = q.m->logits();
        }
    } catch (...) {
        q.ck.clear();
        try { q.hard_reset(); } catch (...) {}
        throw;
    }
    q.fed.push_back((uint64_t) (uint32_t) token);
}

void ink_engine::set_mtp(bool on) {
    auto & q = *p_;
    if (!q.spec) return;
    if (q.spec_on != on) q.settle();
    q.spec_on = on;
}

bool ink_engine::has_mtp() const { return (bool) p_->spec; }

const std::vector<float> & ink_engine::last_logits() const { return p_->logits; }

ink_engine_stats ink_engine::stats() const {
    ink_engine_stats s;
    s.n_fed = (int64_t) p_->fed.size();
    s.n_snapshot = p_->ck.empty() ? -1 : p_->ck.back().n;   // the longest checkpoint
    if (p_->spec) {
        const ink_spec_stats & st = p_->spec->stats();
        s.mtp_steps = st.steps; s.mtp_drafted = st.drafted; s.mtp_accepted = st.accepted;
        for (int d = 0; d < 8; d++) { s.mtp_hit[d] = st.hit[d]; s.mtp_tried[d] = st.tried[d]; }
    }
    return s;
}

void ink_engine::reset() {
    p_->ck.clear();
    p_->store.clear();
    p_->hard_reset();
}

} // namespace p100e
