// p100e-fn-run: Qwen3.8-Flash-Next (qwen4exp expert-split GGUF) through fn_model.
//   p100e-fn-run <model.gguf> --devices 0,1 --tokens 760,6511,314,9338,369 [--gen N] [--ctx 4096] [--hot-per-rank 80]
//                [--ref <dir>] [--chunk T] [--max-t N]   (--max-t: activation buffers for up to N rows; default max(64, chunk))
//                [--synth N]: N synthetic prompt ids 760 + (i*7919) % 200000 (long prompts without a long command line)
// --tokens: the prompt as token ids (the reference dump's tokens.txt); fed as chunks of --chunk tokens (default 1 = the
//   decode path; larger = the prefill path) and then --gen greedy tokens.
// --ref <dir>: compare the per-layer activations of every prompt token against a llama.cpp fn-ref-dump directory
//   (t<idx>_<name>.bin raw f32): prints max |diff| / max |ref| per tensor family and the top-5
//   logits of both. The reference runs one token per decode, so --ref implies --chunk 1 unless --chunk is given.
// Hybrid pipeline: --net-nodes host0:port,host1:port --net-node 0|1 --pipe-layers k|auto (or
//   --pipe-split a,b): node 0 loads layers [0, k) and serves them (this program then only waits for commands), node 1
//   loads [k, L) + head + draft block and runs the prompt / generation as usual. --slots a,b|auto: resident experts per
//   local GPU (auto: what fits it). --pipe-plan "F0a,F0b:H0/F1a,F1b:H1": offline byte plan (MiB of free VRAM per GPU and
//   available RAM per node), no GPU work. --ram-reserve-mb N (P100E_RAM_RESERVE_MB): RAM the plan leaves free.
//   --layers-mtp: keep the draft block under --layers (debug). P100E_FN_RUN_HASH=1: hash of every returned logit row.
// Remote expert tier: --rexp-listen host:port (node 0 waits for p100e-fn-expert-server --connect),
//   --rexp-max-t N (forwards of <= N rows use it, default 4 = decode / MTP verify / drafts), --rexp-sum (per-row sums
//   back, fewer bytes, not bit-equal), --rexp-connect-s S (how long to wait for node 1).
// --plan "F0,F1:H": print the one-process byte plan for F0, F1 MiB of free VRAM per GPU and H MiB of available RAM
//   (with --slots a,b|auto, --ctx, --max-t, P100E_FN_KV / _PREFETCH_T as for a real run), no GPU work.
// --multi N [--piece R] (docs/FN_MULTICHAT.md piece 2): N sequence slots; N prompts (--prompt-files, cycled, else seq 0 =
//   --tokens / --synth and seq i > 0 synthetic of 37*i more rows) solo, then interleaved; see run_multi. --gen, --chunk,
//   --mtp k (adds the MTP variant). R = prompt rows per call (default --chunk). --batched (piece 4 + 6): the interleaved
//   run's generation steps go through fn_model::forward_batch / mtp_batch (all sequences in one forward). --speed: for
//   n = 1..N sequences decoding together (batched, --mtp k if given) prints total and per-sequence tok/s.
#include "fn_model.h"
#include "fn_qsa.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <exception>
#include <map>
#include <string>
#include <vector>

using namespace p100e;

static std::vector<float> read_bin(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end); const size_t n = (size_t) f.tellg() / 4; f.seekg(0);
    std::vector<float> v(n);
    f.read((char *) v.data(), n * 4);
    return v;
}

static void top5(const char * tag, const std::vector<float> & l, size_t off, int V) {
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return l[off + a] > l[off + b]; });
    printf("%s top5:", tag);
    for (int i = 0; i < 5; ++i) printf(" %d:%.4f", idx[i], l[off + idx[i]]);
    printf("\n");
}

// docs/FN_MULTICHAT.md piece 2 gate (--multi N): N prompts, each run solo on slot 0 from a reset, then all N interleaved
// over slots 0..N-1 (use_slot): prompt pieces alternating, then greedy steps alternating; plain greedy and (with the draft
// block) MTP. Cases: diff (the given prompts), equal (all cut to the same length: equal n_past in every slot at every
// step), same (N copies of prompt 0). Every returned logits row prints 'LOGITS run=solo|inter case= mtp= seq=i T= n_past=
// hash'; tools/cmp_hash_runs.py --multi <file> (or the MULTI lines here) compares each sequence's interleaved rows to its
// solo rows. piece: rows per prompt call (chunk-major: forward_n of `chunk` rows; layer-major: prefill_layer_major).
struct multi_seq {
    std::vector<int32_t> prompt, out, drafts;
    size_t pos = 0;          // prompt rows fed
    int32_t last = -1;
    int N = 0;               // position of `last`
    bool done = false;
    std::vector<uint64_t> hashes;
};

static uint64_t fnv_rows(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char * p = (const unsigned char *) v.data();
    for (size_t k = 0; k < v.size() * 4; ++k) h = (h ^ p[k]) * 1099511628211ull;
    return h;
}

static int32_t argmax_row(const std::vector<float> & l, size_t off, int V) {
    int32_t c = 0;
    for (int i = 1; i < V; ++i) if (l[off + i] > l[off + c]) c = i;
    return c;
}

static int run_multi(fn_model & m, const std::vector<std::vector<int32_t>> & prompts, int chunk, int piece, int gen, int mtp_k, bool batched, bool speed) {
    const int V = m.vocab(), n = (int) prompts.size();
    if (m.n_slots() < n) { fprintf(stderr, "error: --multi %d needs %d slots, the model has %d\n", n, n, m.n_slots()); return 2; }
    const bool lm = m.layer_major();
    chunk = std::max(1, chunk);
    piece = std::max(chunk, piece - piece % chunk);   // whole chunks per call: the same chunk grid solo and interleaved
    std::vector<int> ks{0};
    if (mtp_k > 0 && m.has_mtp()) ks.push_back(mtp_k);
    else if (mtp_k > 0) printf("MULTI note: no draft block loaded, MTP variant skipped\n");
    const float tau = m.mtp_tau();
    bool all_ok = true;
    bool quiet = false;   // --speed: no LOGITS lines
    // one sequence: `step` = one prompt piece (while rows are left) or one generation step
    auto prompt_piece = [&](multi_seq & q, int k, const char * run, const char * cs, int i) {
        const size_t e = std::min(q.prompt.size(), q.pos + (size_t) piece);
        const std::vector<int32_t> part(q.prompt.begin() + q.pos, q.prompt.begin() + e);
        if (q.pos == 0 && k > 0 && m.n_past() == 0) m.mtp_h_zero();
        std::vector<float> L;
        auto line = [&](int T, const std::vector<float> & l) {
            if (l.empty()) return;
            const uint64_t h = fnv_rows(l);
            q.hashes.push_back(h);
            if (!quiet) printf("LOGITS run=%s case=%s mtp=%d seq=%d T=%d n_past=%d hash %016llx\n", run, cs, k, i, T, m.n_past(), (unsigned long long) h);
        };
        if (lm) {
            std::vector<std::vector<float>> rows;
            const int p0 = m.n_past();
            L = m.prefill_layer_major(part, chunk, k > 0, &rows);
            for (size_t c = 0; c < rows.size(); ++c) {
                const int T = (int) std::min((size_t) chunk, part.size() - c * (size_t) chunk);
                if (rows[c].empty()) continue;
                const uint64_t h = fnv_rows(rows[c]);
                q.hashes.push_back(h);
                if (!quiet) printf("LOGITS run=%s case=%s mtp=%d seq=%d T=%d n_past=%d hash %016llx\n", run, cs, k, i, T, p0 + (int) (c * (size_t) chunk) + T, (unsigned long long) h);
            }
        } else {
            for (size_t c0 = 0; c0 < part.size(); c0 += (size_t) chunk) {
                const std::vector<int32_t> ch(part.begin() + c0, part.begin() + std::min(part.size(), c0 + (size_t) chunk));
                const int p0 = m.n_past();
                L = m.forward_n(ch, 1);
                if (k > 0) m.mtp_catchup(ch, p0);
                line((int) ch.size(), L);
            }
        }
        q.pos = e;
        if (q.pos < q.prompt.size()) return;
        // prompt done: the first token, then (MTP) the first drafts
        if (L.empty() || gen < 1) { q.done = true; return; }
        q.last = argmax_row(L, 0, V);
        q.out.push_back(q.last);
        q.N = m.n_past();
        if ((int) q.out.size() >= gen) { q.done = true; return; }
        if (k > 0) {
            q.drafts.assign(1, m.mtp_run({q.last}, q.N, fn_model::MTP_H_READY));
            double cum = m.last_draft_p();
            for (int j = 1; j < k; ++j) {
                const int32_t d = m.mtp_run({q.drafts.back()}, q.N + j, fn_model::MTP_H_SELF);
                cum *= m.last_draft_p();
                if (tau > 0.0f && cum < tau) break;
                q.drafts.push_back(d);
            }
        }
    };
    auto gen_step = [&](multi_seq & q, int k, const char * run, const char * cs, int i) {
        std::vector<int32_t> batch{q.last};
        if (k > 0) batch.insert(batch.end(), q.drafts.begin(), q.drafts.end());
        const int T = (int) batch.size();
        std::vector<int32_t> g;
        const std::vector<float> l = m.forward_n(batch, T, &g);
        if (!l.empty()) {
            const uint64_t h = fnv_rows(l);
            q.hashes.push_back(h);
            printf("LOGITS run=%s case=%s mtp=%d seq=%d T=%d n_past=%d hash %016llx\n", run, cs, k, i, T, m.n_past(), (unsigned long long) h);
        }
        if (g.empty() && l.empty()) throw std::runtime_error("--multi: forward_n returned neither logits nor greedy ids");
        if (g.empty()) for (int t = 0; t < T; ++t) g.push_back(argmax_row(l, (size_t) t * V, V));
        if (k == 0) {
            q.last = g[0];
            q.out.push_back(q.last);
            if ((int) q.out.size() >= gen) q.done = true;
            return;
        }
        int acc = 0;
        while (acc < (int) q.drafts.size() && g[acc] == q.drafts[acc]) ++acc;
        const int32_t nt = g[acc];
        std::vector<int32_t> acct(q.drafts.begin(), q.drafts.begin() + acc);
        acct.push_back(nt);
        const int keep = std::min((int) acct.size(), gen - (int) q.out.size());
        m.rollback(T, keep);
        for (int j = 0; j < keep; ++j) q.out.push_back(acct[j]);
        if ((int) q.out.size() >= gen) { q.done = true; return; }
        const int32_t d0 = m.mtp_run(acct, q.N + 1, fn_model::MTP_H_MAIN);
        q.N += acc + 1;
        q.last = nt;
        q.drafts.assign(1, d0);
        double cum = m.last_draft_p();
        for (int j = 1; j < k; ++j) {
            const int32_t d = m.mtp_run({q.drafts.back()}, q.N + j, fn_model::MTP_H_SELF);
            cum *= m.last_draft_p();
            if (tau > 0.0f && cum < tau) break;
            q.drafts.push_back(d);
        }
    };
    auto step = [&](multi_seq & q, int k, const char * run, const char * cs, int i) {
        if (q.pos < q.prompt.size()) prompt_piece(q, k, run, cs, i); else gen_step(q, k, run, cs, i);
    };
    // --batched (docs/FN_MULTICHAT.md piece 4 + 6): one generation step of every unfinished sequence (slot i = qs[i]) as ONE
    // forward_batch, the rollbacks per slot, then the next drafts of all of them as mtp_batch passes (gen_step's rules)
    double t_ver = 0, t_drf = 0; long n_ver_rows = 0, n_drf = 0, n_drf_rows = 0;   // --speed: where a step's time goes
    using sclk = std::chrono::steady_clock;
    auto since = [](sclk::time_point a) { return std::chrono::duration<double>(sclk::now() - a).count(); };
    auto batched_step = [&](std::vector<multi_seq> & qs, int k, const char * cs) {
        std::vector<fn_model::batch_in> b;
        std::vector<int> who;
        for (int i = 0; i < (int) qs.size(); ++i) {
            multi_seq & q = qs[(size_t) i];
            if (q.done) continue;
            fn_model::batch_in x; x.slot = i; x.tokens.push_back(q.last);
            if (k > 0) x.tokens.insert(x.tokens.end(), q.drafts.begin(), q.drafts.end());
            x.n_logits = (int) x.tokens.size();
            b.push_back(x); who.push_back(i);
        }
        if (b.empty()) return;
        std::vector<std::vector<int32_t>> G;
        auto tv = sclk::now();
        const std::vector<std::vector<float>> L = m.forward_batch(b, &G);
        t_ver += since(tv); for (auto & x : b) n_ver_rows += (long) x.tokens.size();
        std::vector<fn_model::mtp_in> d0;
        std::vector<int32_t> nts; std::vector<int> accs;
        for (size_t a = 0; a < b.size(); ++a) {
            const int i = who[a]; multi_seq & q = qs[(size_t) i];
            const int T = (int) b[a].tokens.size();
            std::vector<int32_t> g = G[a];
            if (!L[a].empty()) {
                const uint64_t h = fnv_rows(L[a]);
                q.hashes.push_back(h);
                if (!quiet) printf("LOGITS run=inter case=%s mtp=%d seq=%d T=%d n_past=%d hash %016llx\n", cs, k, i, T, m.slot_n_past(i), (unsigned long long) h);
                if (g.empty()) for (int t = 0; t < T; ++t) g.push_back(argmax_row(L[a], (size_t) t * V, V));
            }
            if (k == 0) { q.last = g[0]; q.out.push_back(q.last); if ((int) q.out.size() >= gen) q.done = true; continue; }
            int acc = 0;
            while (acc < (int) q.drafts.size() && g[acc] == q.drafts[acc]) ++acc;
            const int32_t nt = g[acc];
            std::vector<int32_t> acct(q.drafts.begin(), q.drafts.begin() + acc);
            acct.push_back(nt);
            const int keep = std::min((int) acct.size(), gen - (int) q.out.size());
            m.use_slot(i); m.rollback(T, keep);
            for (int j = 0; j < keep; ++j) q.out.push_back(acct[j]);
            if ((int) q.out.size() >= gen) { q.done = true; continue; }
            fn_model::mtp_in x; x.slot = i; x.tokens = acct; x.p0 = q.N + 1; x.hsrc = fn_model::MTP_H_MAIN;
            d0.push_back(x); nts.push_back(nt); accs.push_back(acc);
        }
        m.use_slot(0);
        if (d0.empty()) return;
        auto td = sclk::now();
        const std::vector<int32_t> r0 = m.mtp_batch(d0);
        ++n_drf; for (auto & x : d0) n_drf_rows += (long) x.tokens.size();
        std::vector<double> cum(d0.size());
        std::vector<size_t> act;
        for (size_t a = 0; a < d0.size(); ++a) {
            multi_seq & q = qs[(size_t) d0[a].slot];
            q.N += accs[a] + 1; q.last = nts[a];
            q.drafts.assign(1, r0[a]);
            cum[a] = m.slot_draft_p(d0[a].slot);
            if (k > 1) act.push_back(a);
        }
        for (int j = 1; !act.empty(); ++j) {
            std::vector<fn_model::mtp_in> it;
            for (size_t a : act) { const multi_seq & q = qs[(size_t) d0[a].slot]; fn_model::mtp_in x; x.slot = d0[a].slot; x.tokens = {q.drafts.back()}; x.p0 = q.N + j; x.hsrc = fn_model::MTP_H_SELF; it.push_back(x); }
            const std::vector<int32_t> r = m.mtp_batch(it);
            ++n_drf; n_drf_rows += (long) it.size();
            std::vector<size_t> next;
            for (size_t c = 0; c < act.size(); ++c) {
                const size_t a = act[c];
                cum[a] *= m.slot_draft_p(d0[a].slot);
                if (tau > 0.0f && cum[a] < tau) continue;
                qs[(size_t) d0[a].slot].drafts.push_back(r[c]);
                if (j + 1 < k) next.push_back(a);
            }
            act.swap(next);
        }
        t_drf += since(td);
    };
    if (speed) {   // --speed: N = 1..n sequences decoding together (prompts fed first, untimed), total and per-sequence tok/s
        quiet = true;
        const int k = ks.back();
        for (int nn = 1; nn <= n; ++nn) {
            std::vector<multi_seq> qs((size_t) nn);
            for (int i = 0; i < nn; ++i) { qs[(size_t) i].prompt = prompts[(size_t) i]; m.use_slot(i); m.reset(); while (qs[(size_t) i].pos < qs[(size_t) i].prompt.size()) prompt_piece(qs[(size_t) i], k, "speed", "speed", i); }
            m.use_slot(0);
            size_t t0n = 0; for (auto & q : qs) t0n += q.out.size();
            const auto t0 = std::chrono::steady_clock::now();
            t_ver = t_drf = 0; n_ver_rows = n_drf = n_drf_rows = 0;
            int steps = 0;
            for (bool more = true; more; ++steps) { more = false; for (auto & q : qs) more = more || !q.done; if (more) batched_step(qs, k, "speed"); }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t tok = 0; for (auto & q : qs) tok += q.out.size();
            tok -= t0n;
            printf("SPEED n=%d mtp=%d: %zu tokens in %.2f s (%d steps): total %.1f tok/s, per sequence %.1f tok/s\n", nn, k, tok, sec, steps - 1, tok / sec, tok / sec / nn);
            const int ns = std::max(1, steps - 1);
            printf("SPEEDT n=%d: verify %.1f ms/step (%.1f rows/step), draft %.1f ms/step (%ld passes, %.1f rows/pass), other %.1f ms/step\n", nn,
                   1e3 * t_ver / ns, (double) n_ver_rows / ns, 1e3 * t_drf / ns, n_drf, (double) n_drf_rows / std::max(1L, n_drf), 1e3 * (sec - t_ver - t_drf) / ns);
        }
        return 0;
    }
    size_t minlen = prompts[0].size();
    for (auto & p : prompts) minlen = std::min(minlen, p.size());
    for (const char * cs : {"diff", "equal", "same"}) {
        std::vector<std::vector<int32_t>> P = prompts;
        if (!strcmp(cs, "equal")) for (auto & p : P) p.resize(minlen);
        if (!strcmp(cs, "same")) for (auto & p : P) p = prompts[0];
        for (int k : ks) {
            std::vector<multi_seq> solo((size_t) n), inter((size_t) n);
            for (int i = 0; i < n; ++i) {   // solo: slot 0, one sequence at a time from a reset (today's path)
                multi_seq & q = solo[(size_t) i];
                q.prompt = P[(size_t) i];
                m.use_slot(0); m.reset();
                while (!q.done) step(q, k, "solo", cs, i);
            }
            for (int i = 0; i < n; ++i) { inter[(size_t) i].prompt = P[(size_t) i]; m.use_slot(i); m.reset(); }
            if (batched) {   // prompts slot by slot, then every generation step batched
                for (int i = 0; i < n; ++i) { m.use_slot(i); while (inter[(size_t) i].pos < inter[(size_t) i].prompt.size()) step(inter[(size_t) i], k, "inter", cs, i); }
                for (bool more = true; more;) { more = false; for (auto & q : inter) more = more || !q.done; if (more) batched_step(inter, k, cs); }
            } else {
            // interleaved: every sequence's prompt piece by piece in turn, then every sequence's generation step by step
            for (bool more = true; more;) {
                more = false;
                for (int i = 0; i < n; ++i) if (inter[(size_t) i].pos < inter[(size_t) i].prompt.size()) { m.use_slot(i); step(inter[(size_t) i], k, "inter", cs, i); more = true; }
            }
            for (bool more = true; more;) {
                more = false;
                for (int i = 0; i < n; ++i) if (!inter[(size_t) i].done) { m.use_slot(i); step(inter[(size_t) i], k, "inter", cs, i); more = true; }
            }
            }
            m.use_slot(0);
            for (int i = 0; i < n; ++i) {
                const multi_seq & a = solo[(size_t) i], & b = inter[(size_t) i];
                size_t fd = 0;
                while (fd < a.hashes.size() && fd < b.hashes.size() && a.hashes[fd] == b.hashes[fd]) ++fd;
                const bool rows_ok = a.hashes.size() == b.hashes.size() && fd == a.hashes.size();
                const bool ids_ok = a.out == b.out;
                const bool same_ok = strcmp(cs, "same") || b.out == inter[0].out;
                all_ok = all_ok && rows_ok && ids_ok && same_ok;
                printf("MULTI case=%s mtp=%d seq=%d prompt=%zu: logits rows %zu solo / %zu inter, %s; ids %s%s\n", cs, k, i, P[(size_t) i].size(),
                       a.hashes.size(), b.hashes.size(), rows_ok ? "all same" : ("first DIFF at row " + std::to_string(fd)).c_str(),
                       ids_ok ? "same" : "DIFF", same_ok ? "" : " (differs from seq 0)");
                printf("MULTI ids case=%s mtp=%d seq=%d:", cs, k, i); for (int32_t t : b.out) printf(" %d", t); printf("\n");
            }
            fflush(stdout);
        }
    }
    printf("MULTI RESULT %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

static int run(int argc, char ** argv);
int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "p100e-fn-run: %s\n", e.what()); return 1; }
}

static int run(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: p100e-fn-run <model.gguf> --devices 0,1 --tokens a,b,c [--gen N] [--ref dir] [--chunk T]\n"); return 2; }
    std::string path = argv[1], ref, logits_out;
    std::vector<int> devices = {0};
    std::vector<int32_t> toks;
    int gen = 0, ctx = 4096, hpr = -1, chunk = 1, layers = -1, max_t = FN_MAX_T, mtp_k = 0, rounds = 1;
    bool verbose = false;
    // hybrid pipeline: two processes / machines; node 0 serves layers [0, k), node 1 runs this program
    std::vector<std::string> net_nodes;
    int net_node = -1, pipe_layers = 0, pipe_total = 0;
    std::vector<int> slots;            // --slots a,b|auto: resident expert slots per local rank (auto = fill the GPU)
    bool layers_mtp = false;           // --layers-mtp: keep the draft block under --layers (debug)
    int ram_reserve = -1;              // --ram-reserve-mb N (default P100E_RAM_RESERVE_MB, else 12288 Windows / 6144 Linux)
    std::string plan1;                 // --plan "F0,F1:H": the one-process byte plan for that free VRAM / RAM, no GPU work
    std::string rexp_listen;           // --rexp-listen host:port: remote expert tier node 0 (p100e-fn-expert-server connects)
    int rexp_max_t = -1, rexp_connect_s = -1;
    bool rexp_sum = false;
    std::string pipe_plan;             // --pipe-plan "F0a,F0b:H0/F1a,F1b:H1" (MiB): offline byte plan, no GPU work
    // a sweep in one load: --prompt-files a,b,.. (token files), --mtp-list 0,3,5 (0 = plain greedy),
    // --tau-list 0,0.5 (the draft tau per run); every (prompt, k, tau) on a fresh context, ids compared to k = 0
    std::vector<std::string> pfiles; std::vector<int> klist; std::vector<float> taulist;
    int multi = 0, piece = 0;          // --multi N --piece R (docs/FN_MULTICHAT.md piece 2)
    bool batched = false, speed = false;   // --batched: generation steps as one forward_batch (piece 4); --speed: N = 1..multi tok/s
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--devices") { std::string d = next(); devices.clear(); for (char * p = strtok(&d[0], ","); p; p = strtok(nullptr, ",")) devices.push_back(atoi(p)); }
        else if (a == "--tokens") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) toks.push_back(atoi(p)); }
        else if (a == "--gen") gen = atoi(next().c_str());
        else if (a == "--rounds") rounds = std::max(1, atoi(next().c_str()));   // prompt + generation N times (reset between)
        else if (a == "--ctx") ctx = atoi(next().c_str());
        else if (a == "--hot-per-rank") hpr = atoi(next().c_str());
        else if (a == "--ref") ref = next();
        else if (a == "--chunk") chunk = atoi(next().c_str());
        else if (a == "--verbose") verbose = true;
        else if (a == "--layers") layers = atoi(next().c_str());
        else if (a == "--max-t") max_t = atoi(next().c_str());
        else if (a == "--drafts" || a == "--mtp") mtp_k = atoi(next().c_str());   // speculative decoding: guesses (drafts) per step, 1..3
        else if (a == "--multi") multi = atoi(next().c_str());
        else if (a == "--piece") piece = atoi(next().c_str());
        else if (a == "--batched") batched = true;
        else if (a == "--speed") speed = true;
        else if (a == "--prompt-files") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) pfiles.push_back(p); }
        else if (a == "--mtp-list") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) klist.push_back(atoi(p)); }
        else if (a == "--tau-list") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) taulist.push_back((float) atof(p)); }
        else if (a == "--tokens-file") {   // whitespace / comma separated token ids (prompts beyond the command-line limit)
            std::ifstream f(next());
            toks.clear();
            std::string s;
            while (f >> s) { for (char & ch : s) if (ch == ',') ch = ' '; std::istringstream ss(s); int v; while (ss >> v) toks.push_back(v); }
        }
        else if (a == "--rexp-listen") rexp_listen = next();   // remote expert tier: host:port node 0 listens on
        else if (a == "--rexp-max-t") rexp_max_t = atoi(next().c_str());
        else if (a == "--rexp-sum") rexp_sum = true;
        else if (a == "--rexp-connect-s") rexp_connect_s = atoi(next().c_str());
        else if (a == "--logits-out") logits_out = next();   // f32 logits of the prompt's last row, then of every greedy step
        else if (a == "--net-nodes") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) net_nodes.push_back(p); }
        else if (a == "--net-node") net_node = atoi(next().c_str());
        else if (a == "--pipe-layers") { const std::string v = next(); pipe_layers = v == "auto" ? -1 : atoi(v.c_str()); }
        else if (a == "--pipe-split") { const std::string v = next(); const int x = atoi(v.c_str()); const size_t c = v.find(','); const int y = c == std::string::npos ? 0 : atoi(v.c_str() + c + 1); pipe_layers = x; pipe_total = x + y; }
        else if (a == "--slots") { std::string s = next(); for (char * p = strtok(&s[0], ","); p; p = strtok(nullptr, ",")) slots.push_back(!strcmp(p, "auto") ? -1 : atoi(p)); }
        else if (a == "--layers-mtp") layers_mtp = true;
        else if (a == "--pipe-plan") pipe_plan = next();
        else if (a == "--plan") plan1 = next();   // one-process byte plan offline: "F0,F1:H" MiB free VRAM per GPU : available RAM
        else if (a == "--ram-reserve-mb" || a == "--p100e-ram-reserve-mb") ram_reserve = atoi(next().c_str());   // RAM kept free (P100E_RAM_RESERVE_MB)
        else if (a == "--synth") { const int n = atoi(next().c_str()); toks.clear(); for (int i = 0; i < n; ++i) toks.push_back(760 + (int) (((int64_t) i * 7919) % 200000)); }
    }
    fn_model::opts o; o.n_ctx = ctx; o.hot_per_rank = hpr; o.verbose = verbose; o.layer_limit = layers;
    o.max_t = std::max({max_t, chunk, 1});
    o.mtp_with_limit = layers_mtp;
    o.ram_reserve_mb = ram_reserve;
    if (multi > 1) o.n_seq = multi;
    if (!plan1.empty()) {
        o.plan_only = true;
        fn_model m(path, devices, o);
        std::vector<double> fr;
        const size_t c = plan1.find(':');
        std::string gs = plan1.substr(0, c);
        for (char * q = strtok(&gs[0], ","); q; q = strtok(nullptr, ",")) fr.push_back(atof(q) * 1048576.0);
        const double host = c == std::string::npos ? 0 : atof(plan1.c_str() + c + 1) * 1048576.0;
        std::vector<int> s1 = slots;
        if (!s1.empty() && s1.size() != fr.size()) s1.assign(fr.size(), s1[0]);
        const fn_model::node_plan p = m.plan_node(0, m.n_layer(), true, fr, s1, host);
        m.print_plan("plan", 0, m.n_layer(), p);
        return p.fits ? 0 : 1;
    }
    if (!pipe_plan.empty()) {
        // offline plan: "F0a,F0b:H0/F1a,F1b:H1" = free VRAM per rank (MiB) and available host RAM (MiB) of each node
        o.plan_only = true;
        fn_model m(path, devices, o);
        std::vector<double> fr[2]; double hf[2] = {0, 0};
        const size_t sl = pipe_plan.find('/');
        for (int j = 0; j < 2; ++j) {
            const std::string part = j == 0 ? pipe_plan.substr(0, sl) : pipe_plan.substr(sl + 1);
            const size_t c = part.find(':');
            std::string g = part.substr(0, c);
            for (char * q = strtok(&g[0], ","); q; q = strtok(nullptr, ",")) fr[j].push_back(atof(q) * 1048576.0);
            hf[j] = atof(part.c_str() + c + 1) * 1048576.0;
        }
        std::vector<int> s0, s1;
        if (!slots.empty()) { s0.assign(fr[0].size(), slots[0]); s1.assign(fr[1].size(), slots[0]); }
        // reserves: node 0 Linux 6144 MiB, node 1 Windows 12288 MiB (P100E_RAM_RESERVE_MB / --ram-reserve-mb sets both)
        const char * re = getenv("P100E_RAM_RESERVE_MB");
        const double r0 = (ram_reserve >= 0 ? ram_reserve : re ? atof(re) : 6144) * 1048576.0, r1 = (ram_reserve >= 0 ? ram_reserve : re ? atof(re) : 12288) * 1048576.0;
        const int k = m.plan_split(fr[0], hf[0], s0, fr[1], hf[1], s1, pipe_layers > 0 ? pipe_layers : -1, true, r0, r1);
        printf("pipe plan: %s k = %d\n", pipe_layers > 0 ? "requested" : "auto", k);
        return k > 0 ? 0 : 1;
    }
    if (!net_nodes.empty()) {
        if (net_node < 0) net_node = getenv("P100E_NET_NODE") ? atoi(getenv("P100E_NET_NODE")) : 0;
        if (pipe_layers == 0) { fprintf(stderr, "error: --net-nodes needs --pipe-layers k|auto or --pipe-split a,b\n"); return 2; }
        o.net_nodes = net_nodes; o.net_node = net_node; o.pipe_layers = pipe_layers; o.pipe_total = pipe_total;
    }
    o.rank_slots = slots;
    o.rexp_listen = rexp_listen; o.rexp_sum = rexp_sum;
    if (rexp_max_t > 0) o.rexp_max_t = rexp_max_t;
    if (rexp_connect_s > 0) o.rexp_connect_s = rexp_connect_s;
    auto t0 = std::chrono::steady_clock::now();
    fn_model m(path, devices, o);
    printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (m.pipe_worker()) {   // node 0: serve the driver's commands until it quits
        m.pipe_serve();
        return 0;
    }
    const int V = m.vocab();
    if (multi > 0) {   // docs/FN_MULTICHAT.md piece 2: slots solo vs interleaved
        std::vector<std::vector<int32_t>> ps;
        for (const std::string & pf : pfiles) {
            std::vector<int32_t> pt;
            { std::ifstream f(pf); std::string s; while (f >> s) { for (char & ch : s) if (ch == ',') ch = ' '; std::istringstream ss(s); int v; while (ss >> v) pt.push_back(v); } }
            if (pt.empty()) { fprintf(stderr, "error: no tokens in %s\n", pf.c_str()); return 2; }
            ps.push_back(pt);
        }
        std::vector<std::vector<int32_t>> prompts;
        const int base = toks.empty() ? 700 : (int) toks.size();
        for (int i = 0; i < multi; ++i) {
            if (!ps.empty()) { prompts.push_back(ps[(size_t) i % ps.size()]); continue; }
            if (i == 0 && !toks.empty()) { prompts.push_back(toks); continue; }
            std::vector<int32_t> pt;
            for (int j = 0; j < base + 37 * i; ++j) pt.push_back(760 + (int) (((int64_t) j * 7919 + (int64_t) i * 104729) % 200000));
            prompts.push_back(pt);
        }
        return run_multi(m, prompts, chunk, piece > 0 ? piece : chunk, gen, mtp_k, batched, speed);
    }
    if (!pfiles.empty()) {   // the sweep
        if (klist.empty()) klist = {0, mtp_k > 0 ? mtp_k : 3};
        if (taulist.empty()) taulist = {m.mtp_tau()};
        for (const std::string & pf : pfiles) {
            std::vector<int32_t> pt;
            { std::ifstream f(pf); std::string s; while (f >> s) { for (char & ch : s) if (ch == ',') ch = ' '; std::istringstream ss(s); int v; while (ss >> v) pt.push_back(v); } }
            if (pt.empty()) { fprintf(stderr, "error: no tokens in %s\n", pf.c_str()); return 2; }
            std::vector<int32_t> ref_ids;
            for (int k : klist) for (float tau : (k == 0 ? std::vector<float>{0.0f} : taulist)) {
                m.reset();
                m.set_mtp_tau(tau);
                std::vector<int32_t> out;
                double s = 0;
                fn_model::mtp_stats st;
                if (k == 0) {   // plain greedy: the prompt in the same chunks, then one forward per token
                    std::vector<float> l;
                    for (size_t i = 0; i < pt.size(); i += chunk) l = m.forward_n(std::vector<int32_t>(pt.begin() + i, pt.begin() + std::min(pt.size(), i + (size_t) chunk)), 1);
                    int32_t cur = 0;
                    for (int i = 1; i < V; ++i) if (l[i] > l[cur]) cur = i;
                    out.push_back(cur);
                    const auto tg = std::chrono::steady_clock::now();
                    for (int g = 1; g < gen; ++g) out.push_back(cur = m.forward1_argmax(cur));
                    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
                    st.steps = gen - 1;
                } else {
                    const auto tg = std::chrono::steady_clock::now();
                    out = m.generate_mtp(pt, gen, chunk, k, st);
                    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count() - st.t_prompt - st.t_catchup;
                }
                if (ref_ids.empty() && k == 0) ref_ids = out;
                const char * idn = ref_ids.empty() ? "no-ref" : out == ref_ids ? "IDENTICAL" : "DIFFERENT";
                printf("sweep %s k=%d tau=%.2f rows=%d: %zu tokens in %.2f s = %.2f t/s; steps %d drafted %d accepted %d dropped %d = %.3f tok/pass; draft %.2f s verify %.2f s; ids %s\n",
                       pf.c_str(), k, tau, m.mtp_rows(), out.size(), s, out.size() / s, st.steps, st.drafted, st.accepted, st.n_dropped,
                       k == 0 ? 1.0 : st.steps ? (double) out.size() / st.steps : 0.0, st.t_draft, st.t_verify, idn);
                printf("sweep ids:"); for (int32_t t : out) printf(" %d", t); printf("\n");
                fflush(stdout);
            }
        }
        return 0;
    }
    if (const char * ld = getenv("P100E_FN_RUN_LADDER"); ld && mtp_k > 0 && !toks.empty()) {
        // test: one context grown in steps: the prompt up to each mark (comma list of token counts),
        // then --gen tokens of MTP decode on top of it (they stay in the context), one 'ladder' line per mark, and the
        // P100E_FN_QSA_PROF averages of that decode. The next mark's prompt slice continues after the previous one.
        // P100E_FN_RUN_ARMS=0,S,D,SD: at each mark one decode per arm (S = P100E_FN_QSA_SPLIT, D = P100E_FN_KV_DEDUP),
        // the arm order rotated per mark (P100E_FN_RUN_ARMS_ROTATE=0: as listed, e.g. W,0,SD,SD,0,0,SD with a warm-up
        // arm W = switches off); arms after the first start from a 1-token prompt (the last generated id)
        std::vector<int> marks;
        for (const char * p = ld; *p;) { marks.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
        std::vector<std::string> arms;
        { std::string a = getenv("P100E_FN_RUN_ARMS") ? getenv("P100E_FN_RUN_ARMS") : "", c; for (char ch : a + ",") { if (ch == ',') { if (!c.empty()) arms.push_back(c); c.clear(); } else c += ch; } }
        if (arms.empty()) arms.push_back("env");
        size_t at = 0;
        int32_t lastid = -1;
        for (size_t mi = 0; mi < marks.size(); ++mi) {
            const size_t end = std::min(toks.size(), (size_t) marks[mi]);
            if (end <= at) break;
            const std::vector<int32_t> prompt_part(toks.begin() + at, toks.begin() + end);
            at = end;
            for (size_t ai = 0; ai < arms.size(); ++ai) {
            static const bool rot = !(getenv("P100E_FN_RUN_ARMS_ROTATE") && atoi(getenv("P100E_FN_RUN_ARMS_ROTATE")) == 0);
            const std::string & arm = arms[rot ? (ai + mi) % arms.size() : ai];
            if (arm != "env") { qsa::set_split(arm.find('S') != std::string::npos); qsa::set_dedup(arm.find('D') != std::string::npos); }
            const std::vector<int32_t> part = ai == 0 ? prompt_part : std::vector<int32_t>{lastid};
            m.qsa_prof_report("(prompt)");   // drops the prompt's numbers
            fn_model::mtp_stats st;
            auto tg = std::chrono::steady_clock::now();
            const std::vector<int32_t> out = m.generate_mtp(part, gen, chunk, mtp_k, st);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count() - st.t_prompt - st.t_catchup;
            uint64_t ih = 1469598103934665603ull;
            for (int32_t t : out) ih = (ih ^ (uint32_t) t) * 1099511628211ull;
            if (!out.empty()) lastid = out.back();
            printf("ladder arm=%s ctx=%d: prompt %zu tokens in %.1f s; %zu tokens in %.2f s = %.2f t/s, %d steps = %.2f tok/step, %.1f ms/step (verify %.1f, draft %.1f ms/step); ids %016llx\n",
                   arm.c_str(), m.n_past(), part.size(), st.t_prompt + st.t_catchup, out.size(), s, out.size() / s, st.steps, st.steps ? (double) out.size() / st.steps : 0.0,
                   st.steps ? 1e3 * s / st.steps : 0.0, st.steps ? 1e3 * st.t_verify / st.steps : 0.0, st.steps ? 1e3 * st.t_draft / st.steps : 0.0, (unsigned long long) ih);
            char tag[64]; snprintf(tag, sizeof(tag), "arm=%s ctx=%d", arm.c_str(), m.n_past());
            m.qsa_prof_report(tag);
            fflush(stdout);
            }
        }
        return 0;
    }
    m.set_dump(!ref.empty());
    // per-family max relative error over the prompt tokens
    std::map<std::string, std::pair<double, double>> err;   // family -> (max |diff|, max |ref|)
    auto cmp = [&](int ti, const std::string & name, const std::vector<float> & ours) {
        std::string fname = name;
        if (name.rfind("hc_mixed_ffn-", 0) == 0) fname = "hc_mixed-" + name.substr(13) + "_dup1";
        std::vector<float> r = read_bin(ref + "/t" + std::to_string(ti) + "_" + fname + ".bin");
        if (r.empty() && name == "model.input_embed") r = read_bin(ref + "/t" + std::to_string(ti) + "_model_input_embed.bin");
        if (r.empty() || r.size() != ours.size()) { if (ti == 0) printf("  no ref for %s (ours %zu, ref %zu)\n", name.c_str(), ours.size(), r.size()); return; }
        double md = 0, mr = 0;
        for (size_t i = 0; i < r.size(); ++i) { md = std::max(md, (double) fabs(r[i] - ours[i])); mr = std::max(mr, (double) fabs(r[i])); }
        std::string fam = name.substr(0, name.find('-'));
        auto & e = err[fam]; e.first = std::max(e.first, md); e.second = std::max(e.second, mr);
        if (md > 0.05 * mr + 1e-4) printf("  t%d %-18s max|diff| %.4g  max|ref| %.4g  (ours[0..2] %.4g %.4g %.4g ref %.4g %.4g %.4g)\n", ti, name.c_str(), md, mr, ours[0], ours[1], ours[2], r[0], r[1], r[2]);
    };
    std::vector<float> last_logits;
    // P100E_FN_RUN_HASH=1: FNV-1a over every logit row the run returns (prompt chunks, then each greedy step): a bitwise
    // fingerprint of the numerics for identity checks between builds / configurations
    const bool hash_on = getenv("P100E_FN_RUN_HASH") && atoi(getenv("P100E_FN_RUN_HASH")) != 0;
    uint64_t lhash = 1469598103934665603ull;
    auto hash_f = [](uint64_t h, const std::vector<float> & v) { const unsigned char * p = (const unsigned char *) v.data(); for (size_t k = 0; k < v.size() * 4; ++k) h = (h ^ p[k]) * 1099511628211ull; return h; };
    // docs/FN_MULTICHAT.md piece 1 gate: one 'LOGITS T= n_past= hash' line per returned row (that row's own FNV-1a), the format
    // tools/cmp_hash_runs.py compares step by step between runs
    auto hash_line = [&](int T, int n_past, const std::vector<float> & v) { printf("LOGITS T=%d n_past=%d hash %016llx\n", T, n_past, (unsigned long long) hash_f(1469598103934665603ull, v)); };
    // --rounds N: the prompt + the generation N times on a fresh context each (the hash runs on over every round): a
    // prompt after a decode (P100E_FN_LEND reclaims its lent slots there); with P100E_FN_ADAPT=0 every round is the same
    for (int round = 0; round < rounds; ++round) {
    if (round > 0) { m.reset(); printf("round %d\n", round + 1); }
    const auto tp0 = std::chrono::steady_clock::now();
    const int64_t h2d0 = m.expert_h2d_bytes();
    const bool lm = ref.empty() && !toks.empty() && m.layer_major();   // P100E_FN_LAYER_MAJOR: the same chunks, layer by layer
    if (lm) {
        std::vector<std::vector<float>> rows;
        last_logits = m.prefill_layer_major(toks, chunk, false, &rows);
        for (size_t c = 0; c < rows.size(); ++c) {
            const size_t i = std::min(toks.size(), (c + 1) * (size_t) chunk);
            if (hash_on) { lhash = hash_f(lhash, rows[c]); printf("logits hash after prompt row %zu: %016llx\n", i - 1, (unsigned long long) lhash); hash_line((int) (i - c * (size_t) chunk), (int) i, rows[c]); }
        }
    }
    for (size_t i = lm ? toks.size() : 0; i < toks.size();) {
        const int T = std::min<int>(chunk, (int) (toks.size() - i));
        std::vector<int32_t> ch(toks.begin() + i, toks.begin() + i + T);
        auto ts = std::chrono::steady_clock::now();
        std::vector<float> l = m.forward_n(ch, 1);
        last_logits = l;
        if (hash_on) { lhash = hash_f(lhash, l); printf("logits hash after prompt row %zu: %016llx\n", i + T - 1, (unsigned long long) lhash); hash_line(T, m.n_past(), l); }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
        printf("prompt tokens %zu..%zu (%d): %.1f ms\n", i, i + T - 1, T, ms);
        if (!ref.empty() && T == 1) {
            for (auto & [n, v] : m.dump()) cmp((int) i, n, v);
            std::vector<float> rl = read_bin(ref + "/t" + std::to_string(i) + "_result_output.bin");
            top5("  ours", l, 0, V);
            if (!rl.empty()) top5("  ref ", rl, 0, V);
        }
        i += T;
    }
    if (!toks.empty()) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        printf("prompt total: %zu tokens in %.1f ms = %.1f tok/s (%s, chunk %d); host experts copied %.2f GiB\n", toks.size(), ms,
               toks.size() * 1000.0 / ms, lm ? "layer-major" : "chunk-major", chunk, (m.expert_h2d_bytes() - h2d0) / 1073741824.0);
    }
    if (!ref.empty()) {
        printf("max |diff| / max |ref| per family over the prompt:\n");
        for (auto & [f, e] : err) printf("  %-18s %.4g / %.4g  (%.2f%%)\n", f.c_str(), e.first, e.second, e.second > 0 ? 100.0 * e.first / e.second : 0.0);
    }
    m.set_dump(false);
    // greedy generation: the first token is the argmax of the prompt's last logits, then one forward per token
    // test: P100E_FN_CPU_ARMS="i16,fast,q8" with plain greedy (--mtp 0) and --logits-out F: per arm
    // (fn_model::set_cpu_mode) the prompt on a fresh context and --gen greedy tokens, logits to F.<arm> (the prompt's last
    // row, then every step), one "ARM" line each with the ids hash
    if (mtp_k == 0 && gen > 0 && getenv("P100E_FN_CPU_ARMS") && ref.empty()) {
        auto split = [](const std::string & s) { std::vector<std::string> v; std::string c; for (char ch : s + ",") { if (ch == ',') { if (!c.empty()) v.push_back(c); c.clear(); } else c += ch; } return v; };
        for (const std::string & arm : split(getenv("P100E_FN_CPU_ARMS"))) {
            if (!m.set_cpu_mode(arm)) { printf("ARM %s: no CPU pool or unknown arm\n", arm.c_str()); return 1; }
            m.reset();
            std::vector<float> l = lm ? m.prefill_layer_major(toks, chunk, false, nullptr) : std::vector<float>();
            for (size_t i = lm ? toks.size() : 0; i < toks.size();) {
                const int T = std::min<int>(chunk, (int) (toks.size() - i));
                std::vector<int32_t> ch(toks.begin() + i, toks.begin() + i + T);
                l = m.forward_n(ch, 1);
                i += T;
            }
            FILE * lf = logits_out.empty() ? nullptr : fopen((logits_out + "." + arm).c_str(), "wb");
            std::vector<int32_t> ids;
            auto tg = std::chrono::steady_clock::now();
            for (int g = 0; g < gen; ++g) {
                if (lf) fwrite(l.data(), 4, V, lf);
                int32_t cur = 0;
                for (int k = 1; k < V; ++k) if (l[k] > l[cur]) cur = k;
                ids.push_back(cur);
                if (g + 1 < gen) l = m.forward1(cur);
            }
            if (lf) fclose(lf);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
            uint64_t ih = 1469598103934665603ull;
            for (int32_t t : ids) ih = (ih ^ (uint32_t) t) * 1099511628211ull;
            printf("ARM %s: %d tokens in %.2f s = %.2f t/s; ids %016llx:", arm.c_str(), gen, s, gen / s, (unsigned long long) ih);
            for (int32_t t : ids) printf(" %d", t);
            printf("\n"); fflush(stdout);
        }
        return 0;
    }
    if (mtp_k > 0 && (getenv("P100E_FN_AB") || getenv("P100E_FN_AB_CPU"))) {
        // test: P100E_FN_AB="0,M,S,P,MSP" cache-policy arms (fn_model::set_cache_policy), one load:
        // per prompt (P100E_FN_AB_FILES=a.txt,b.txt, token-id files; default the given prompt), per arm, --rounds
        // generations in a row (the first one warms the arm up); one "AB" line each
        auto split = [](const std::string & s) { std::vector<std::string> v; std::string c; for (char ch : s + ",") { if (ch == ',') { if (!c.empty()) v.push_back(c); c.clear(); } else c += ch; } return v; };
        // P100E_FN_AB_CPU: the arms are CPU pool kernel modes (fn_model::set_cpu_mode) instead
        const char * ab_cpu = getenv("P100E_FN_AB_CPU");
        const std::vector<std::string> arms = split(ab_cpu ? ab_cpu : getenv("P100E_FN_AB"));
        std::vector<std::string> files = getenv("P100E_FN_AB_FILES") ? split(getenv("P100E_FN_AB_FILES")) : std::vector<std::string>{""};
        for (const std::string & fpath : files) {
            std::vector<int32_t> pt = toks;
            if (!fpath.empty()) {
                pt.clear();
                std::ifstream f(fpath); std::string s;
                while (f >> s) { for (char & ch : s) if (ch == ',') ch = ' '; std::istringstream ss(s); int v; while (ss >> v) pt.push_back(v); }
            }
            // P100E_FN_AB_INTERLEAVE=1: rep-major (every arm once per rep), so slow drifts (adaptive residency, lent
            // slots kept across short prompts) spread over all arms instead of favouring the later ones
            const bool il_on = getenv("P100E_FN_AB_INTERLEAVE") && atoi(getenv("P100E_FN_AB_INTERLEAVE")) != 0;
            const int outer = il_on ? rounds : (int) arms.size(), inner = il_on ? (int) arms.size() : rounds;
            for (int oi = 0; oi < outer; ++oi)
            for (int ii = 0; ii < inner; ++ii) {
                const std::string & arm = arms[il_on ? ii : oi];
                const int rr = il_on ? oi : ii;
                if (ab_cpu) { if (!m.set_cpu_mode(arm)) { printf("AB arm %s: no CPU pool or unknown arm\n", arm.c_str()); return 1; } }
                else fn_model::set_cache_policy(arm == "0" ? "" : arm);
                {
                    m.reset();
                    fn_model::mtp_stats st;
                    const int64_t h2d_g = m.expert_h2d_bytes();
                    auto tg = std::chrono::steady_clock::now();
                    const std::vector<int32_t> out = m.generate_mtp(pt, gen, chunk, mtp_k, st);
                    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count() - st.t_prompt - st.t_catchup;
                    uint64_t ih = 1469598103934665603ull;
                    for (int32_t t : out) ih = (ih ^ (uint32_t) t) * 1099511628211ull;
                    printf("AB file=%s arm=%s rep=%d prompt=%zu: %zu tokens in %.2f s = %.2f t/s (%.2f tok/step); prompt %.2f s; host experts %.2f GiB; ids %016llx\n",
                           fpath.c_str(), arm.c_str(), rr, pt.size(), out.size(), s, out.size() / s, st.steps ? (double) out.size() / st.steps : 0.0,
                           st.t_prompt + st.t_catchup, (m.expert_h2d_bytes() - h2d_g) / 1073741824.0, (unsigned long long) ih);
                    fflush(stdout);
                }
            }
        }
        return 0;
    }
    if (mtp_k > 0) {
        // MTP: the prompt again in `chunk`-row forwards on a fresh context (with the draft block's catch-up), then gen tokens
        for (int rr = 0; rr < rounds; ++rr) {   // --rounds: prompt + generation again after a generation
        m.reset();
        fn_model::mtp_stats st;
        const int64_t h2d_g = m.expert_h2d_bytes();
        auto tg = std::chrono::steady_clock::now();
        const std::vector<int32_t> out = m.generate_mtp(toks, gen, chunk, mtp_k, st);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count() - st.t_prompt - st.t_catchup;
        printf("mtp gen:");
        for (int32_t t : out) printf(" %d", t);
        printf("\n%zu tokens in %.2f s = %.2f t/s (drafts=%d: %d steps, %d guessed, %d accepted = %.2f tok/step, %d drafts dropped by tau; draft %.2f s, verify %.2f s; prompt %.2f s + catch-up %.2f s)\n",
               out.size(), s, out.size() / s, mtp_k, st.steps, st.drafted, st.accepted, st.steps ? (double) out.size() / st.steps : 0.0, st.n_dropped, st.t_draft, st.t_verify, st.t_prompt, st.t_catchup);
        printf("host experts copied (prompt again + generation): %.2f GiB\n", (m.expert_h2d_bytes() - h2d_g) / 1073741824.0);
        }
        return 0;
    }
    if (gen > 0 && !last_logits.empty()) {
        int32_t cur = 0;
        for (int i = 1; i < V; ++i) if (last_logits[i] > last_logits[cur]) cur = i;
        printf("gen: %d", cur); fflush(stdout);
        // (--rounds > 1: one file per round, <path>.r<round>)
        const std::string lpath = rounds > 1 ? logits_out + ".r" + std::to_string(round) : logits_out;
        FILE * lf = logits_out.empty() ? nullptr : fopen(lpath.c_str(), "wb");
        if (lf) fwrite(last_logits.data(), 4, V, lf);
        const int64_t h2d_g = m.expert_h2d_bytes();
        auto tg = std::chrono::steady_clock::now();
        for (int g = 1; g < gen; ++g) {
            if (lf || hash_on) {   // the full logits (forward1) and the same greedy pick as forward1_argmax (ties: lower index)
                const std::vector<float> l = m.forward1(cur);
                if (lf) fwrite(l.data(), 4, V, lf);
                if (hash_on) { lhash = hash_f(lhash, l); hash_line(1, m.n_past(), l); }
                cur = 0;
                for (int k = 1; k < V; ++k) if (l[k] > l[cur]) cur = k;
            } else cur = m.forward1_argmax(cur);
            printf(" %d", cur); fflush(stdout);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
        if (lf) fclose(lf);
        printf("\n%d tokens in %.2f s = %.2f t/s (decode, T = 1)\n", gen - 1, s, (gen - 1) / s);
        printf("decode host experts copied: %.1f MiB per token\n", (m.expert_h2d_bytes() - h2d_g) / 1048576.0 / std::max(gen - 1, 1));
        if (hash_on) printf("logits hash final: %016llx\n", (unsigned long long) lhash);
    }
    }   // rounds
    return 0;
}
