// engine_fn's conversation cache on the real model: a request that resumes from a checkpoint of
// ANY kept conversation (the attention rows of a parked one restored from host RAM) must give the ids of a full reread.
// Conversations: A and B share a system prompt (rows [0, 200]); C shares nothing; A2 = A + its answer + a new message.
//   fresh reads (seq_open, no cache) of A, A, B, C, A2: references (the first two: the noise floor)
//   cached: A (miss), B (borrows A's prefix), C (miss: every row of A and B parked), A again (resumes A from its
//   parked rows), B again, A2 (A one turn on: continues A's entry)
// mode "turns" (pinned system prompts): new conversations D1 E1 X1 D2 E2 X2 D3 (D* share system
// prompt S1, E* share S2, X* share nothing), each one turn; prints the rows reused and the prompt time per turn (run it
// with P100E_FN_CONV_PINS=0 for the comparison) and checks D3 against a fresh read.
// usage: p100e-engine-fn-ckpt-test <gguf> <device> [layers = 4] [rows = 600] [conv cache MiB = 2048] [conversations = 4]
//        [system prompt rows = 200, a multiple of 100] [mode = ident | turns | short]
// mode "short" (needs P100E_FN_SHORT_READ_CTL=<file>): new pieces of 1..64 tokens after a base
// prompt, read by the prompt path, by short read (verify-row forwards) and token by token; gate below.
// mode "mm": image chats through prefill_mm with synthetic image rows (deterministic random
// [nx * ny][n_embd] rows keyed like vision mm_row_keys). Every cached turn is compared with a plain read (seq_open, no
// cache) of the same prompt fed in prefill_mm calls cut at the same rows (the checkpoints the cached history took):
// ids and logits must be bit-equal. Also reported (info): vs a plain read in one call (other chunk boundaries).
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace p100e;

static int mm_test(engine & E, const engine_fn_params & p, int32_t im, int sys);

struct run_res { int n_cached = 0; std::vector<int32_t> ids; std::vector<float> logits; double t_open = 0, t_prompt = 0; };

static double since(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); }

// split > 0 (seq_open only): prefill(prompt[0, split)) first, then the timed, compared prefill of the rest (a new turn)
static run_res run(engine & E, const std::vector<int32_t> & prompt, bool cached, size_t split = 0) {
    run_res r;
    std::vector<uint64_t> keys(prompt.size());
    for (size_t i = 0; i < prompt.size(); ++i) keys[i] = (uint64_t) (uint32_t) prompt[i];
    int n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const int seq = cached ? E.seq_open_cached(keys, n) : E.seq_open();
    if (seq < 0) throw std::runtime_error("no sequence");
    r.t_open = since(t0);
    r.n_cached = n;
    decode_res out;
    if (split > 0 && !cached) { E.prefill(seq, std::vector<int32_t>(prompt.begin(), prompt.begin() + split), false, out); n = (int) split; }
    const auto t1 = std::chrono::steady_clock::now();
    E.prefill(seq, std::vector<int32_t>(prompt.begin() + n, prompt.end()), true, out);
    r.t_prompt = since(t1);
    r.logits = out.logits;
    const int nv = E.info().n_vocab;
    auto top = [&](const float * l) { int b = 0; for (int i = 1; i < nv; ++i) if (l[i] > l[b]) b = i; return (int32_t) b; };
    int32_t next = top(out.logits.data());
    std::vector<int32_t> dr = E.draft(seq, next, 3);
    while (r.ids.size() < 24) {
        decode_req rq; rq.seq = seq; rq.logits = true;
        rq.tokens.push_back(next);
        rq.tokens.insert(rq.tokens.end(), dr.begin(), dr.end());
        std::vector<decode_res> o;
        E.decode({rq}, o);
        std::vector<int32_t> g;
        for (size_t k = 0; k < rq.tokens.size(); ++k) g.push_back(top(o[0].logits.data() + k * nv));
        int keep = 1;
        while (keep < (int) rq.tokens.size() && g[keep - 1] == rq.tokens[keep]) ++keep;
        E.keep(seq, keep);
        for (int j = 0; j < keep; ++j) r.ids.push_back(g[j]);
        next = g[keep - 1];
        dr = E.draft(seq, next, 3);
    }
    r.ids.resize(24);
    E.seq_close(seq);
    return r;
}

// FNV-1a over the logits' bits and the ids (printed per step, so two runs compare bit for bit)
static unsigned long long run_hash(const run_res & r) {
    unsigned long long h = 1469598103934665603ull;
    for (float f : r.logits) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    for (int32_t i : r.ids) h = (h ^ (uint32_t) i) * 1099511628211ull;
    return h;
}

static double maxdiff(const std::vector<float> & a, const std::vector<float> & b) {
    double d = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, (double) std::fabs(a[i] - b[i]));
    return d;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <gguf> <device> [layers] [rows] [cache MiB] [conversations]\n", argv[0]); return 2; }
    try {
        engine_fn_params p;
        p.model_path = argv[1];
        p.devices = {atoi(argv[2])};
        p.layer_limit = argc > 3 ? atoi(argv[3]) : 4;
        const int rows = argc > 4 ? atoi(argv[4]) : 600;
        p.conv_cache_mb = argc > 5 ? atoll(argv[5]) : 2048;
        p.conv_cache_n = argc > 6 ? atoi(argv[6]) : 4;
        p.n_ctx = rows + 256;
        p.max_t = 256;
        p.hot_per_rank = 8;
        p.ckpt_tail = 4;
        const int32_t im = 7;   // any id: only the positions matter here
        p.split_tokens = {im};
        const int sys = argc > 7 ? atoi(argv[7]) : 200;
        const std::string mode = argc > 8 ? argv[8] : "ident";
        if (mode == "mm") {   // ckpt_every small enough that some planned positions fall inside images
            p.n_ctx = sys + 4096;
            p.ckpt_every = argc > 9 ? atoi(argv[9]) : 700;
            auto E = make_engine_fn(p);
            return mm_test(*E, p, im, sys);
        }
        if (rows < sys + 200 || sys < 100 || sys % 100) throw std::runtime_error("need rows >= sys + 200, sys a multiple of 100");
        auto E = make_engine_fn(p);
        // message starts at row 0, at the system prompt's end (sys) and every 100 rows after it
        auto conv = [&](uint32_t salt, int shared, uint32_t sys_salt = 0) {   // rows [0, shared) common
            std::vector<int32_t> v(rows);
            for (int i = 0; i < rows; ++i) v[i] = 1000 + (int32_t) (((uint64_t) i * 7919 + (i >= shared ? salt : sys_salt)) % 20000);
            v[0] = im;
            for (int i = sys; i < rows; i += 100) v[i] = im;
            return v;
        };
        if (mode == "turns") {
            struct turn { const char * name; std::vector<int32_t> v; };
            std::vector<turn> ts = {
                {"D1 (system S1)", conv(11, sys + 1, 0)}, {"E1 (system S2)", conv(13, sys + 1, 777)}, {"X1 (no system)", conv(17, 1, 999)},
                {"D2 (system S1)", conv(19, sys + 1, 0)}, {"E2 (system S2)", conv(23, sys + 1, 777)}, {"X2 (no system)", conv(29, 1, 555)},
                {"D3 (system S1)", conv(31, sys + 1, 0)},
            };
            const run_res ref = run(*E, ts.back().v, false);
            double t_new = 0; int n_new = 0; bool ok = true;
            for (const auto & tu : ts) {
                const run_res r = run(*E, tu.v, true);
                printf("%-18s reused %5d rows  prompt %.3f s  open %.3f s\n", tu.name, r.n_cached, r.t_prompt, r.t_open);
                if (tu.name[1] != '1' && tu.name[0] != 'X') { t_new += r.t_prompt + r.t_open; ++n_new; }
                if (&tu == &ts.back()) {   // pins on: D3 must borrow the pinned S1 (D2, its last holder, was evicted)
                    const bool pins_off = getenv("P100E_FN_CONV_PINS") && atoi(getenv("P100E_FN_CONV_PINS")) == 0;
                    ok = pins_off || r.n_cached >= sys;
                    printf("D3 vs plain read (other chunking, info only): ids %s, max logit diff %.6f (plain prompt %.3f s)\n",
                           r.ids == ref.ids ? "IDENTICAL" : "DIFFERENT", maxdiff(r.logits, ref.logits), ref.t_prompt);
                }
            }
            printf("mean turn prompt time of D2 E2 D3: %.3f s (pins %s)\n", t_new / std::max(1, n_new), getenv("P100E_FN_CONV_PINS") ? getenv("P100E_FN_CONV_PINS") : "default 2");
            printf("%s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
        if (mode == "short") {
            // a base prompt of `rows` rows, then a new piece of n tokens (a message start + n - 1),
            // read three ways: the prompt path (P100E_FN_SHORT_READ off), short read in verify-row windows, and short
            // read token by token (the decode path's reference). Gate per n: the same 24 greedy ids as the prompt path,
            // or no farther from the token-by-token logits than the prompt path is.
            const char * ctl = getenv("P100E_FN_SHORT_READ_CTL");
            if (!ctl || !*ctl) throw std::runtime_error("mode short needs P100E_FN_SHORT_READ_CTL=<file>");
            auto arm = [&](const char * v) { FILE * f = fopen(ctl, "w"); if (!f) throw std::runtime_error("cannot write the ctl file"); fputs(v, f); fclose(f); };
            const std::vector<int32_t> base = conv(0, rows);
            bool ok = true;
            for (int n : {1, 3, 4, 5, 10, 30, 64}) {
                std::vector<int32_t> pr = base;
                pr.push_back(im);
                for (int i = 1; i < n; ++i) pr.push_back(1000 + (int32_t) (((uint64_t) i * 104729 + 17) % 20000));
                arm("0");      const run_res off = run(*E, pr, false, base.size());
                arm("64");     const run_res sr = run(*E, pr, false, base.size());
                arm("64 1");   const run_res tk = run(*E, pr, false, base.size());
                const double d_sr_off = maxdiff(sr.logits, off.logits), d_off_tk = maxdiff(off.logits, tk.logits), d_sr_tk = maxdiff(sr.logits, tk.logits);
                const bool pass = sr.ids == off.ids || d_sr_tk <= d_off_tk + 1e-4;
                ok = ok && pass;
                printf("n %3d: prompt path %.1f ms, short read %.1f ms, token by token %.1f ms | ids short vs prompt %s, vs token %s | max logit diff short-prompt %.6f, prompt-token %.6f, short-token %.6f | %s\n",
                       n, off.t_prompt * 1e3, sr.t_prompt * 1e3, tk.t_prompt * 1e3, sr.ids == off.ids ? "IDENTICAL" : "DIFFERENT",
                       sr.ids == tk.ids ? "IDENTICAL" : "DIFFERENT", d_sr_off, d_off_tk, d_sr_tk, pass ? "ok" : "GATE FAIL");
                printf("HASH n %3d prompt %016llx short %016llx token %016llx\n", n, run_hash(off), run_hash(sr), run_hash(tk));
            }
            arm("0");
            printf("%s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }
        const std::vector<int32_t> a = conv(0, rows), b = conv(104729, sys + 1), c = conv(15485863, 0);
        std::vector<int32_t> c2 = c; c2[100] = 1000 + 31337 % 20000;   // C: nothing shared with A or B (row 0 differs too)
        c2[0] = 1999;

        const run_res fa = run(*E, a, false), fa2 = run(*E, a, false);
        const double nf = maxdiff(fa.logits, fa2.logits);
        printf("noise floor (two fresh reads of A): ids %s, max logit diff %.6f\n", fa.ids == fa2.ids ? "IDENTICAL" : "DIFFERENT", nf);
        std::vector<int32_t> a2 = a;
        a2.insert(a2.end(), fa.ids.begin(), fa.ids.end());
        a2.push_back(im);
        for (int i = 0; i < 60; ++i) a2.push_back(1000 + (i * 977) % 20000);
        const run_res fb = run(*E, b, false), fc = run(*E, c2, false), fa2n = run(*E, a2, false);

        // identity (required): "A again" / "B again" (resumed from parked rows after other conversations ran) must give
        // the ids of their first cached run: the same prompt read on a fresh server takes the same checkpoint segments.
        // vs the plain reads (seq_open, other prefill chunk boundaries): reported only; a different chunking alone can
        // move logits by ~0.2 on the 8-layer subset and flip near-tie ids.
        struct step { const char * name; const std::vector<int32_t> * prompt; const run_res * ref; int want; int same_as; };
        const step steps[] = {
            {"A (first)", &a, &fa, 0, -1},
            {"B (borrows A's system prompt)", &b, &fb, sys, -1},
            {"C (nothing shared)", &c2, &fc, 0, -1},
            {"A again", &a, &fa, rows - 1, 0},
            {"B again", &b, &fb, rows - 1, 1},
            {"A2 (A one turn on)", &a2, &fa2n, rows - 1, -1},
        };
        bool ok = true;
        std::vector<run_res> got;
        for (const auto & s : steps) {
            run_res r = run(*E, *s.prompt, true);
            const bool same = r.ids == s.ref->ids, rows_ok = r.n_cached == s.want;
            printf("HASH %-30s %016llx\n", s.name, run_hash(r));
            printf("%-32s reused %4d rows (want %4d)  open %.3f s  prompt %.3f s (plain read %.3f s)  vs plain read: ids %s, max logit diff %.6f\n",
                   s.name, r.n_cached, s.want, r.t_open, r.t_prompt, s.ref->t_prompt + s.ref->t_open, same ? "IDENTICAL" : "DIFFERENT",
                   maxdiff(r.logits, s.ref->logits));
            ok = ok && rows_ok;
            if (s.same_as >= 0) {
                const run_res & q = got[(size_t) s.same_as];
                const bool id = r.ids == q.ids;
                ok = ok && id;
                printf("%-32s vs its first cached run: ids %s, max logit diff %.6f\n", "", id ? "IDENTICAL" : "DIFFERENT", maxdiff(r.logits, q.logits));
            }
            got.push_back(std::move(r));
        }
        const auto cs = E->cstats();
        printf("hits %lld misses %lld rows %lld entries %d ckpts %d host MB %.1f\n", (long long) cs.hits, (long long) cs.misses,
               (long long) cs.rows_reused, cs.entries, cs.ckpts, cs.host_bytes / 1048576.0);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

// ---- mode "mm" ----
namespace {

struct mpiece { std::vector<int32_t> toks; int nx = 0, ny = 0; uint64_t seed = 0; std::shared_ptr<const float> embd; };
using mprompt = std::vector<mpiece>;

uint64_t mix64(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33; return x; }

std::vector<uint64_t> mkeys(const mprompt & pr) {
    std::vector<uint64_t> k;
    for (const auto & pc : pr) {
        if (pc.nx == 0) { for (int32_t t : pc.toks) k.push_back((uint64_t) (uint32_t) t); continue; }
        for (int i = 0; i < pc.nx * pc.ny; ++i) k.push_back((1ull << 63) | mix64(mix64(pc.seed) + (uint64_t) i));
    }
    return k;
}

// rows [a, b) as engine pieces (an image must lie wholly inside)
std::vector<prompt_piece> slice(const mprompt & pr, int a, int b, int n_embd) {
    std::vector<prompt_piece> out;
    int r = 0;
    for (const auto & pc : pr) {
        const int n = pc.nx ? pc.nx * pc.ny : (int) pc.toks.size();
        const int lo = std::max(a, r), hi = std::min(b, r + n);
        if (lo < hi) {
            prompt_piece q;
            if (pc.nx) {
                if (lo != r || hi != r + n) throw std::runtime_error("test: a cut inside an image");
                q.embd = pc.embd; q.nx = pc.nx; q.ny = pc.ny; q.n_embd = n_embd;
            } else {
                q.tokens.assign(pc.toks.begin() + (lo - r), pc.toks.begin() + (hi - r));
            }
            out.push_back(std::move(q));
        }
        r += n;
    }
    return out;
}

// engine_fn's checkpoint plan for keys from n_cached (open_cached_, P100E_FN_CKPT_SHORT unset)
std::vector<int> plan_of(const std::vector<uint64_t> & keys, int nc, int32_t im, int tail, int every) {
    std::vector<int> pl;
    const int N = (int) keys.size();
    for (int i = nc + 1; i < N; ++i) if (keys[(size_t) i] == (uint64_t) (uint32_t) im) pl.push_back(i);
    if ((int) pl.size() > tail + 2) pl.erase(pl.begin() + 2, pl.end() - tail);
    if (every > 0) for (int i = (nc / every + 1) * every; i < N; i += every) pl.push_back(i);
    if (N - 1 > nc) pl.push_back(N - 1);
    std::sort(pl.begin(), pl.end());
    pl.erase(std::unique(pl.begin(), pl.end()), pl.end());
    auto img = [&](int i) { return (keys[(size_t) i] >> 63) != 0; };
    pl.erase(std::remove_if(pl.begin(), pl.end(), [&](int q) { return q > 0 && img(q) && img(q - 1); }), pl.end());
    return pl;
}

struct mres { int n_cached = 0; std::vector<int32_t> ids; std::vector<float> logits; double t_prompt = 0; };

// feed (after the open) rows [from, N) in prefill_mm calls cut at `cuts` (positions > from), then 24 greedy ids with drafts
mres feed(engine & E, int seq, const mprompt & pr, int N, int from, const std::vector<int> & cuts) {
    mres r;
    decode_res out;
    std::vector<int> b;
    for (int c : cuts) if (c > from && c < N) b.push_back(c);
    b.push_back(N);
    const auto t0 = std::chrono::steady_clock::now();
    int a = from;
    for (int e : b) { E.prefill_mm(seq, slice(pr, a, e, E.info().n_embd), e == N, out); a = e; }
    r.t_prompt = since(t0);
    r.logits = out.logits;
    const int nv = E.info().n_vocab;
    auto top = [&](const float * l) { int q = 0; for (int i = 1; i < nv; ++i) if (l[i] > l[q]) q = i; return (int32_t) q; };
    int32_t next = top(out.logits.data());
    std::vector<int32_t> dr = E.draft(seq, next, 3);
    while (r.ids.size() < 24) {
        decode_req rq; rq.seq = seq; rq.logits = true;
        rq.tokens.push_back(next);
        rq.tokens.insert(rq.tokens.end(), dr.begin(), dr.end());
        std::vector<decode_res> o;
        E.decode({rq}, o);
        std::vector<int32_t> g;
        for (size_t k = 0; k < rq.tokens.size(); ++k) g.push_back(top(o[0].logits.data() + k * nv));
        int keep = 1;
        while (keep < (int) rq.tokens.size() && g[keep - 1] == rq.tokens[keep]) ++keep;
        E.keep(seq, keep);
        for (int j = 0; j < keep; ++j) r.ids.push_back(g[j]);
        next = g[keep - 1];
        dr = E.draft(seq, next, 3);
    }
    r.ids.resize(24);
    E.seq_close(seq);
    return r;
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace

static int mm_test(engine & E, const engine_fn_params & p, int32_t im, int sys) {
    const int D = E.info().n_embd;
    auto text = [&](int n, uint64_t salt, std::vector<int> starts = {}) {   // n rows; message starts (im) at these offsets
        mpiece pc;
        for (int i = 0; i < n; ++i) pc.toks.push_back(1000 + (int32_t) (mix64(salt * 1000003ull + (uint64_t) i) % 20000));
        for (int s : starts) pc.toks[(size_t) s] = im;
        return pc;
    };
    auto image = [&](int nx, int ny, uint64_t seed) {
        mpiece pc; pc.nx = nx; pc.ny = ny; pc.seed = seed;
        std::shared_ptr<float> v(new float[(size_t) nx * ny * D], std::default_delete<float[]>());
        std::mt19937_64 g(seed);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (size_t i = 0; i < (size_t) nx * ny * D; ++i) v.get()[i] = nd(g);
        pc.embd = v;
        return pc;
    };
    auto cat = [](std::initializer_list<mprompt> l) { mprompt o; for (const auto & x : l) o.insert(o.end(), x.begin(), x.end()); return o; };
    auto ans = [&](const std::vector<int32_t> & ids) { mpiece pc; pc.toks = ids; return mprompt{pc}; };
    const mprompt S = {text(sys, 1, {0})};   // shared system prompt (sys rows: over 2K makes the QSA selection matter); its end is the next message start
    const mpiece imgA = image(24, 20, 101), imgB = image(16, 16, 202), imgC = image(20, 12, 303), imgD = image(18, 18, 404);
    const mprompt X1 = cat({S, {text(40, 2, {0})}, {imgA}, {text(150, 3, {120})}, {text(6, 4, {0})}});                    // image in the middle
    const mprompt Y1 = cat({{imgB}, {text(320, 5, {10, 200})}, {text(6, 6, {0})}});                                       // image at row 0
    const mprompt Z1 = cat({S, {text(30, 7, {0})}, {imgA}, {text(60, 8)}, {imgC}, {text(100, 9, {70})}, {text(6, 10, {0})}});   // two images
    const mprompt T1 = cat({S, {text(400, 11, {0, 150, 300})}, {text(6, 12, {0})}});                                      // a text chat
    struct hist { std::vector<uint64_t> keys; std::set<int> cuts; };
    std::vector<hist> past;
    bool ok = true;
    const int tail = p.ckpt_tail, every = p.ckpt_every;
    // one cached turn and its references; want_min: the least rows it must reuse
    auto turn = [&](const char * name, const mprompt & pr, int want_min, const mres * same_as = nullptr) {
        const std::vector<uint64_t> keys = mkeys(pr);
        const int N = (int) keys.size();
        int nc = 0;
        const auto to = std::chrono::steady_clock::now();
        const int seq = E.seq_open_cached(keys, nc);
        const double t_open = since(to);
        // the rows before nc were computed with the cuts of the run whose checkpoint this is (an earlier run that shares
        // the prefix and cut there; a borrowed prefix inherits its lender's cuts)
        std::set<int> cuts;
        if (nc > 0) {
            const hist * h = nullptr;
            for (auto it = past.rbegin(); it != past.rend() && !h; ++it) {
                size_t l = 0;
                while (l < keys.size() && l < it->keys.size() && keys[l] == it->keys[l]) ++l;
                if ((int) l >= nc && it->cuts.count(nc)) h = &*it;
            }
            if (!h) { printf("%s: resumed at %d but no earlier run cut there\n", name, nc); ok = false; }
            else for (int c : h->cuts) if (c <= nc) cuts.insert(c);
        }
        const std::vector<int> pl = plan_of(keys, nc, im, tail, every);
        mres got = feed(E, seq, pr, N, nc, pl);
        got.n_cached = nc;
        for (int c : pl) cuts.insert(c);
        past.push_back({keys, cuts});
        const std::vector<int> cv(cuts.begin(), cuts.end());
        const mres ref = feed(E, E.seq_open(), pr, N, 0, cv);   // plain read, same cuts: bit-equal required
        const mres one = feed(E, E.seq_open(), pr, N, 0, {});   // plain read in one call (info)
        const bool same = got.ids == ref.ids && bit_equal(got.logits, ref.logits);
        const bool rows_ok = nc >= want_min;
        double d1 = 0;
        for (size_t i = 0; i < got.logits.size() && i < one.logits.size(); ++i) d1 = std::max(d1, (double) std::fabs(got.logits[i] - one.logits[i]));
        printf("%-32s rows %5d reused %5d (want >= %4d) open %.3f s prompt %.3f s (plain %.3f s) | same cuts: ids %s logits %s | one call: ids %s max diff %.6f\n",
               name, N, nc, want_min, t_open, got.t_prompt, ref.t_prompt, got.ids == ref.ids ? "IDENTICAL" : "DIFFERENT",
               bit_equal(got.logits, ref.logits) ? "BIT-EQUAL" : "DIFFER", got.ids == one.ids ? "IDENTICAL" : "DIFFERENT", d1);
        if (same_as) {
            const bool s2 = got.ids == same_as->ids && bit_equal(got.logits, same_as->logits);
            printf("%-32s vs its first run: %s\n", "", s2 ? "ids IDENTICAL, logits BIT-EQUAL" : "DIFFERENT");
            ok = ok && s2;
        }
        {   // FNV-1a of the cached turn's logits + ids (compare two builds / env arms, e.g. P100E_FN_LAYER_MAJOR=0 vs 1)
            unsigned long long h = 1469598103934665603ull;
            for (float f : got.logits) { uint32_t u; memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
            for (int32_t i : got.ids) h = (h ^ (uint32_t) i) * 1099511628211ull;
            printf("%-32s hash %016llx\n", "", h);
        }
        if (!rows_ok) printf("%-32s FAIL: reused fewer rows than wanted\n", "");
        ok = ok && same && rows_ok;
        fflush(stdout);
        return got;
    };
    const mres x1 = turn("X1 image in the middle", X1, 0);
    const mres t1 = turn("T1 text chat (borrows S)", T1, sys);
    const mres y1 = turn("Y1 image at row 0", Y1, 0);
    const mres z1 = turn("Z1 two images (borrows S)", Z1, sys);
    const mprompt X2 = cat({X1, ans(x1.ids), {text(80, 13, {0})}, {text(6, 14, {0})}});   // a text turn after an image turn
    turn("X2 X one text turn on", X2, (int) mkeys(X1).size() - 1);
    const mprompt T2 = cat({T1, ans(t1.ids), {text(50, 15, {0})}, {text(6, 16, {0})}});
    turn("T2 back to the text chat", T2, (int) mkeys(T1).size() - 1);
    const mprompt Z2 = cat({Z1, ans(z1.ids), {text(20, 17, {0})}, {imgD}, {text(40, 18)}, {text(6, 19, {0})}});   // new image in turn 2
    turn("Z2 Z one turn on, new image", Z2, (int) mkeys(Z1).size() - 1);
    turn("X1 again (after 6 turns)", X1, (int) mkeys(X1).size() - 1, &x1);
    turn("Y1 again", Y1, (int) mkeys(Y1).size() - 1, &y1);
    const auto cs = E.cstats();
    printf("hits %lld misses %lld rows %lld entries %d ckpts %d host MB %.1f\n", (long long) cs.hits, (long long) cs.misses,
           (long long) cs.rows_reused, cs.entries, cs.ckpts, cs.host_bytes / 1048576.0);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
