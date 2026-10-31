// p100e-engine-disk-test: engine_tp's disk tier on a real model (GPU). One chat A, checked bit for
// bit (host logits of every generated row) against a reference engine that never evicts it:
//   R  reference engine (no disk tier, large host budget): A turn 1, A turn 2 (continues A's entry in place), turn 3
//   S  disk engine (--dir, small host budget): A turn 1, then filler chats until A is pushed GPU -> host RAM -> disk,
//      then A turn 2: must reuse the same rows as R (read back from disk) with identical logits; the read-back time
//      is printed. The engine is destroyed: the shutdown writes A (turn 2) again.
//   T  a new engine on the same directory (a restart): A turn 3 must reuse the rows R reused, from disk, identical logits.
//
//   p100e-engine-disk-test model.gguf --dir DIR [--devices 0,1] [--rows 40000] [--gen 32] [--ctx N] [--host-mb 4096]
//                          [--fill N] [--ub 512] [--kv q8_0]
// --host-mb: the disk engines' pinned host budget, about A's offload (rows x KV bytes per row + 150 MiB state) plus its
// checkpoints (150 MiB each on the 27B) plus a little: a filler's offload must not fit next to A (27B q8_0: 40000 rows
// -> --host-mb 3072, 100000 rows -> --host-mb 6144).
// Prompts are random tokens with a message start token SPLIT (7) at message starts. DIR is emptied first.
// Prints PASS / FAIL lines; exit code 0 when all pass.
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace p100e;

static const int32_t SPLIT = 7;
static std::mt19937 rng(4242);

static std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    for (const char * p = s; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
    return v;
}
static std::vector<int32_t> rnd(int n, int V) {
    std::vector<int32_t> v(n);
    for (auto & t : v) { do t = (int32_t) (rng() % (uint32_t) V); while (t == SPLIT); }
    return v;
}
static void cat(std::vector<int32_t> & a, const std::vector<int32_t> & b) { a.insert(a.end(), b.begin(), b.end()); }
static int top1(const float * L, int n) { return (int) (std::max_element(L, L + n) - L); }

struct result { int n_cached = 0; double t_open = 0, t_total = 0; std::vector<int32_t> toks; std::vector<float> logits; };

// one request: open cached, feed from the reuse point in ubatch chunks, greedy decode with MTP drafts, host logits of
// every kept row (the bit-identity check)
static result run(engine & E, const std::vector<int32_t> & prompt, int gen) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    result r;
    std::vector<uint64_t> keys;
    for (int32_t t : prompt) keys.push_back((uint64_t) (uint32_t) t);
    const int seq = E.seq_open_cached(keys, r.n_cached);
    r.t_open = std::chrono::duration<double>(clk::now() - t0).count();
    if (seq < 0) throw std::runtime_error("no sequence");
    const int U = E.info().n_ubatch, nv = E.info().n_vocab;
    decode_res o;
    for (int i = r.n_cached; i < (int) prompt.size();) {
        const int c = std::min(U, (int) prompt.size() - i);
        E.prefill(seq, std::vector<int32_t>(prompt.begin() + i, prompt.begin() + i + c), true, o);
        i += c;
    }
    int32_t next = top1(o.logits.data(), nv);
    r.logits.insert(r.logits.end(), o.logits.begin(), o.logits.begin() + nv);
    r.toks.push_back(next);
    std::vector<int32_t> dr = E.draft(seq, next, 3);
    while ((int) r.toks.size() < gen) {
        decode_req rq;
        rq.seq = seq;
        rq.logits = true;
        rq.tokens.push_back(next);
        rq.tokens.insert(rq.tokens.end(), dr.begin(), dr.end());
        std::vector<decode_res> out;
        E.decode({rq}, out);
        std::vector<int32_t> g;
        for (size_t k = 0; k < rq.tokens.size(); ++k) g.push_back(top1(out[0].logits.data() + k * nv, nv));
        int keep = 1;
        while (keep < (int) rq.tokens.size() && g[keep - 1] == rq.tokens[keep]) ++keep;
        E.keep(seq, keep);
        for (int j = 0; j < keep && (int) r.toks.size() < gen; ++j) {
            r.toks.push_back(g[j]);
            r.logits.insert(r.logits.end(), out[0].logits.begin() + (size_t) j * nv, out[0].logits.begin() + (size_t) (j + 1) * nv);
        }
        next = g[keep - 1];
        dr = E.draft(seq, next, 3);
    }
    E.seq_close(seq);
    r.t_total = std::chrono::duration<double>(clk::now() - t0).count();
    return r;
}

static int fails = 0;
static void expect(bool ok, const std::string & what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++fails;
}
static bool same(const result & a, const result & b) {
    return a.toks == b.toks && a.logits.size() == b.logits.size() &&
           memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
}
static void show(const char * tag, const result & r, const engine & E) {
    const auto c = E.cstats();
    printf("%-14s reused %6d rows, open %.2f s, total %.2f s | entries %d (offloaded %d), disk %d (%.0f MiB), spills %lld, "
           "disk hits %lld, fails %lld\n", tag, r.n_cached, r.t_open, r.t_total, c.entries, c.offloaded, c.disk_entries,
           c.disk_bytes / 1048576.0, (long long) c.disk_spills, (long long) c.disk_hits, (long long) c.disk_fails);
}

static int main_(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf --dir DIR [--devices 0,1] [--rows N] ...\n", argv[0]); return 2; }
    engine_tp_params p;
    p.model_path = argv[1];
    p.devices = {0, 1};
    p.n_ubatch = 512;
    p.mtp_k = 3;
    p.n_seq = 1;
    p.cache = true;
    p.cache_resident = 1;
    p.split_tokens = {SPLIT};
    int rows = 40000, gen = 32, fill = -1;
    size_t host_mb = 0;
    std::string dir;
    int ctx = 0;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--devices") && i + 1 < argc) p.devices = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host-mb") && i + 1 < argc) host_mb = (size_t) atoll(argv[++i]);
        else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ub") && i + 1 < argc) p.n_ubatch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) p.kv_type = argv[++i];
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
    }
    if (dir.empty() || host_mb == 0) { fprintf(stderr, "--dir and --host-mb are required\n"); return 2; }
    p.n_ctx = ctx > 0 ? ctx : rows + 4096;
    p.pool_tokens = p.n_ctx + 8192;
    if (fill < 0) fill = std::max(2048, rows / 4);
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    // the chat: system (one message start), user turns; turn 2 / 3 append the reply + a new user message
    int V = 0;
    std::vector<int32_t> a1, a2, a3;
    auto build = [&](int vocab) {
        V = vocab;
        a1 = {SPLIT};
        cat(a1, rnd(1500, V));
        a1.push_back(SPLIT);
        cat(a1, rnd(rows - 1502 - 40, V));
        a1.push_back(SPLIT);
        cat(a1, rnd(39, V));
    };
    auto next_turn = [&](const std::vector<int32_t> & prev, const result & r) {
        std::vector<int32_t> t = prev;
        cat(t, r.toks);
        t.push_back(SPLIT);
        cat(t, rnd(200, V));
        t.push_back(SPLIT);
        cat(t, rnd(3, V));
        return t;
    };

    // ---- R: the reference (A never leaves the cache) ----
    result r1, r2, r3;
    {
        engine_tp_params q = p;
        q.cache_dir.clear();
        q.host_budget_mb = 65536;
        std::unique_ptr<engine> E = make_engine_tp(q);
        printf("R: %s\n", E->info().desc.c_str());
        build(E->info().n_vocab);
        r1 = run(*E, a1, gen);
        show("R turn 1", r1, *E);
        a2 = next_turn(a1, r1);
        r2 = run(*E, a2, gen);
        show("R turn 2", r2, *E);
        a3 = next_turn(a2, r2);
        r3 = run(*E, a3, gen);
        show("R turn 3", r3, *E);
    }
    // ---- S: A goes to disk and comes back ----
    {
        engine_tp_params q = p;
        q.cache_dir = dir;
        q.cache_disk_mb = 1 << 20;
        q.host_budget_mb = host_mb;   // room for A's offload, not for A plus a filler: a filler pushes A to disk
        std::unique_ptr<engine> E = make_engine_tp(q);
        printf("S: %s\n", E->info().desc.c_str());
        const result s1 = run(*E, a1, gen);
        show("S turn 1", s1, *E);
        expect(same(s1, r1), "S turn 1 == R turn 1 (cold run, bit-identical logits)");
        int nf = 0;
        while (E->cstats().disk_entries < 1 && nf < 64) {
            run(*E, rnd(fill, V), 4);
            ++nf;
        }
        show("S fillers", s1, *E);
        expect(E->cstats().disk_entries >= 1, "A pushed to disk after " + std::to_string(nf) + " filler chat(s)");
        const result s2 = run(*E, a2, gen);
        show("S turn 2", s2, *E);
        expect(s2.n_cached == r2.n_cached, "S turn 2 reuses " + std::to_string(s2.n_cached) + " rows (R: " +
                                               std::to_string(r2.n_cached) + ")");
        expect(E->cstats().disk_hits >= 1, "S turn 2 read A back from disk");
        expect(same(s2, r2), "S turn 2 == R turn 2 after spill + read-back (bit-identical logits)");
        printf("read-back: %d rows reused, open (disk read + host restore) %.2f s\n", s2.n_cached, s2.t_open);
    }   // shutdown: A (turn 2) written again
    // ---- T: restart on the same directory ----
    {
        engine_tp_params q = p;
        q.cache_dir = dir;
        q.cache_disk_mb = 1 << 20;
        q.host_budget_mb = host_mb;
        std::unique_ptr<engine> E = make_engine_tp(q);
        printf("T: %s\n", E->info().desc.c_str());
        expect(E->cstats().disk_entries >= 1, "T lists " + std::to_string(E->cstats().disk_entries) + " disk entr(ies) at start");
        const result t3 = run(*E, a3, gen);
        show("T turn 3", t3, *E);
        expect(t3.n_cached == r3.n_cached, "T turn 3 reuses " + std::to_string(t3.n_cached) + " rows (R: " +
                                               std::to_string(r3.n_cached) + ")");
        expect(same(t3, r3), "T turn 3 == R turn 3 after a restart (bit-identical logits)");
        printf("restart read-back: %d rows, open %.2f s\n", t3.n_cached, t3.t_open);
    }
    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

int main(int argc, char ** argv) {
    try {
        return main_(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
