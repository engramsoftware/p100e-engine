// p100e-ink-spec: gates and timing for MTP speculative decoding (src/ink_spec.h) on Inkling 2 Mini.
//   p100e-ink-spec <model.gguf> --mtp mtp.safetensors (--tokens a,b,.. | --tokens-file f) [--gen N] [--k 2,3,4]
//                  [--ctx n] [--ubatch n] [--expert-host -1|0|1] [--gpus 1|2] [--mtp-dev d]
//                  [--rollback]   gate 2: oracle drafts (the reference's own tokens) with a forced reject at depth
//                                 1..k and none (k accepted), every step; each run must equal the reference
//                  [--bench-t R]  after the gates: R timed forwards of T = 1..8 (all-rows logits) at the prompt end
// Each run: reset, prefill the prompt in --ubatch chunks (MTP context committed), then greedy generation of N tokens.
// The reference is plain T = 1 decoding; every speculative run is compared token for token and logits row for logits
// row (bit-exact hash) against it.
#include "ink_spec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace p100e;
using clk = std::chrono::steady_clock;

static double secs(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }

static uint64_t row_hash(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char * p = (const unsigned char *) v.data();
    for (size_t i = 0; i < v.size() * 4; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static int argmax(const std::vector<float> & v) {
    int b = 0;
    for (int i = 1; i < (int) v.size(); i++) if (v[i] > v[b]) b = i;
    return b;
}
static std::vector<int> parse_list(const std::string & s) {
    std::vector<int> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(atoi(t.c_str()));
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: see tools/p100e_ink_spec.cpp\n"); return 1; }
    std::string model = argv[1], mtp_path;
    std::vector<int> toks, ks{3};
    int ctx = 4096, ub = 512, ehost = -1, ngpu = 1, gen = 64, mdev = -1, bench = 0;
    bool rollback = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--mtp") mtp_path = nx();
        else if (a == "--tokens") toks = parse_list(nx());
        else if (a == "--tokens-file") { std::ifstream f(nx()); std::stringstream b; b << f.rdbuf(); toks = parse_list(b.str()); }
        else if (a == "--gen") gen = atoi(nx().c_str());
        else if (a == "--k") ks = parse_list(nx());
        else if (a == "--ctx") ctx = atoi(nx().c_str());
        else if (a == "--ubatch") ub = atoi(nx().c_str());
        else if (a == "--expert-host") ehost = atoi(nx().c_str());
        else if (a == "--gpus") ngpu = atoi(nx().c_str());
        else if (a == "--mtp-dev") mdev = atoi(nx().c_str());
        else if (a == "--rollback") rollback = true;
        else if (a == "--bench-t") bench = atoi(nx().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (toks.empty() || mtp_path.empty()) { fprintf(stderr, "--tokens and --mtp required\n"); return 1; }
    if (mdev < 0) mdev = ngpu > 1 ? 1 : 0;
    const int N = (int) toks.size();
    try {
        const int max_t = std::max(8, std::min(N, ub));
        ink_model m(model, 0, ctx, max_t, ehost, ngpu);
        ink_mtp mt(mtp_path, m, ctx, mdev);
        cudaSetDevice(0);
        // the prompt is prefilled once; every run starts from its snapshot (conv states + SWA rings; the global KV
        // rows and the MTP context rows below N are never overwritten by later positions)
        std::vector<float> snap, lg0;
        {
            m.reset_state();
            mt.rewind(0);
            auto t0 = clk::now();
            for (int c0 = 0; c0 < N; c0 += max_t) {
                const int c1 = std::min(N, c0 + max_t);
                m.forward(std::vector<int32_t>(toks.begin() + c0, toks.begin() + c1), c0);
                mt.commit(c0, c1 - c0);
            }
            printf("prefill %d rows %.2f s\n", N, secs(t0));
            m.save_state(snap);
            lg0 = m.logits();
        }
        auto prefill = [&]() {
            m.load_state(snap);
            mt.rewind(N);
            return lg0;
        };
        // reference: T = 1 greedy
        std::vector<int32_t> ref;
        std::vector<uint64_t> ref_h;
        {
            std::vector<float> lg = prefill();
            auto t0 = clk::now();
            for (int i = 0; i < gen; i++) {
                const int t = argmax(lg);
                ref.push_back(t); ref_h.push_back(row_hash(lg));
                if (i + 1 < gen) { m.forward({t}, N + i); lg = m.logits(); }
            }
            const double s = secs(t0);
            printf("ref gen %d: %.3f s = %.2f tok/s\nref", gen, s, (gen - 1) / s);
            for (size_t i = 0; i < ref.size(); i++) printf("%s%d", i ? "," : " ", ref[i]);
            printf("\n"); fflush(stdout);
        }
        std::vector<int32_t> oracle(toks.begin(), toks.end());
        oracle.insert(oracle.end(), ref.begin(), ref.end());
        int fails = 0;
        auto run = [&](int k, bool orc, int force, const char * tag) {
            std::vector<float> lg = prefill();
            ink_spec sp(m, mt, k);
            if (orc) sp.oracle = oracle;
            sp.force_reject = force;
            sp.start(N, lg);
            std::vector<int32_t> out;
            int rows_eq = 0, first_bad = -1;
            auto t0 = clk::now();
            for (int i = 0; i < gen; i++) {
                const int t = argmax(sp.logits());
                rows_eq += row_hash(sp.logits()) == ref_h[i];
                out.push_back(t);
                if (first_bad < 0 && t != ref[i]) first_bad = i;
                if (first_bad >= 0 && !orc) break;   // diverged: the rest is not comparable
                if (i + 1 < gen) sp.decode(orc ? ref[i] : t);
            }
            const double s = secs(t0);
            sp.settle();
            const auto & st = sp.stats();
            printf("%s k=%d force=%d: %s (first mismatch %d), logits rows bit-equal %d/%d, %.3f s = %.2f tok/s, steps %ld, "
                   "drafted %ld accepted %ld (%.3f), tokens/step %.2f, ms fwd %.1f draft %.1f roll %.1f\n",
                   tag, k, force, first_bad < 0 ? "MATCH" : "MISMATCH", first_bad, rows_eq, (int) out.size(), s,
                   (out.size() - 1) / s, st.steps, st.drafted, st.accepted, st.drafted ? (double) st.accepted / st.drafted : 0.0,
                   st.steps ? (double) (out.size() - 1) / st.steps : 0.0, st.ms_fwd, st.ms_draft, st.ms_roll);
            printf("  depth");
            for (int d = 1; d <= k; d++) printf(" %d:%ld/%ld=%.2f", d, st.hit[d], st.tried[d], st.tried[d] ? (double) st.hit[d] / st.tried[d] : 0.0);
            printf("\n");
            if (first_bad >= 0) {
                printf("  got");
                for (size_t i = 0; i < out.size(); i++) printf("%s%d", i ? "," : " ", out[i]);
                printf("\n");
            }
            fflush(stdout);
            if (first_bad >= 0 || rows_eq != (int) out.size()) fails++;
        };
        for (int k : ks) {
            run(k, false, 0, "spec");
            if (rollback)
                for (int f = 1; f <= k + 1; f++) run(k, true, f <= k ? f : 0, "rollback");
        }
        if (bench > 0) {
            prefill();
            ink_spec sp(m, mt, 7);   // its buffers only; forwards below are timed directly
            for (int T = 1; T <= 8; T++) {
                std::vector<int32_t> b(T, ref[0]);
                m.all_logits = T > 1;
                m.forward(b, N);   // warm-up
                cudaDeviceSynchronize();
                auto t0 = clk::now();
                for (int r = 0; r < bench; r++) m.forward(b, N);
                printf("bench pos %d T=%d: %.2f ms/forward\n", N, T, 1000 * secs(t0) / bench);
                fflush(stdout);
            }
            m.all_logits = false;
            auto t0 = clk::now();
            for (int r = 0; r < bench; r++) mt.draft(ref[0], N, 3);
            printf("bench draft k=3: %.2f ms\n", 1000 * secs(t0) / bench);
        }
        printf("RESULT %s (%d failing runs)\n", fails ? "FAIL" : "PASS", fails);
        return fails ? 3 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
