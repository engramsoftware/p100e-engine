// p100e-ink-run: Inkling 2 Mini (src/ink_model.h) on one GPU.
//   p100e-ink-run <model.gguf> --tokens 1000,2500,... [--layers N] [--decode tok] [--gen N] [--dump dir] [--ctx 512]
//                 [--expert-host 0|1] [--gpus 1|2]
// The prompt runs as one prefill batch (dumps to <dir>/p), then --decode runs one more token (dumps to <dir>/d).
// --force a,b,..: with --gen, feed these tokens back instead of the greedy picks (stdout line "forced N").
// --ubatch N: prefill chunk size (default 512; max_t = min(prompt, N)). --gen N (whole model only): greedy generation of N tokens after the prompt; prints one line per step
//   "step <i> id <tok> top5 id:logprob,..." (log-softmax over the n_vocab_unpadded softcapped logits), then
//   "gen <id,id,...>". Compared against the llama.cpp b12600 golden by tools/ink_golden_cmp.py.
// --image <file> --mmproj <mmproj.gguf> [--vis-dump dir] [--vis-dev n] (src/ink_vision.h): encode the image; a token -1 in
//   --tokens marks where its embedding rows go (e.g. 200000,200005,-1,200010,...); without --tokens only the encoder
//   runs (the model argument is then not opened).
// --tokens-file f: token ids from a file (any non-digit separates them, so a JSON list works).
// --pf-ab L1,L2,..: prefill A/B of the T > 8 expert paths. For each L, the first L prompt tokens are prefilled in --ubatch
//   chunks twice (batched expert GEMMs, then the 8-token grouped chunks, state reset before each); the logits of every
//   row of the last chunk are compared: "pfab L .. rows .. maxabs .. top1 agree a/r" plus one "pfab-dis" line per
//   disagreeing row (both picks and the run's margin between them). Needs the whole model.
// Dumps: <name>-<slot>#<k>.bin, int64 ne[4] then f32 data, the layout of the llama.cpp b12600 ink_dump tool
// (tools/ink_dump.cpp), compared by tools/ink_cmp.py.
#include "ink_model.h"
#include "ink_vision.h"
#include "ink_mtp.h"

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace p100e;

static void setenv_compat(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: p100e-ink-run <model.gguf> --tokens a,b,.. [--layers N] [--decode tok] [--gen N] [--dump dir] [--ctx n] [--expert-host 0|1]\n");
        return 1;
    }
    std::string model = argv[1], dumpdir, image, mmproj, visdump;
    int visdev = 0;
    int layers = 0, ctx = 512, dec = -1, gen = 0, ehost = -1, ngpu = 1, ub = 512;
    std::string mtp, mtp_out; int mtp_from = -1, mtp_out_max = 4;   // --mtp mtp.safetensors [--mtp-from P] [--mtp-out f] [--mtp-out-max n]: src/ink_mtp.h
    std::vector<int32_t> toks, force;
    std::vector<int> ablens;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--layers") layers = atoi(nx().c_str());
        else if (a == "--ctx") ctx = atoi(nx().c_str());
        else if (a == "--decode") dec = atoi(nx().c_str());
        else if (a == "--gen") gen = atoi(nx().c_str());
        else if (a == "--expert-host") ehost = atoi(nx().c_str());
        else if (a == "--gpus") ngpu = atoi(nx().c_str());
        else if (a == "--ubatch") ub = std::max(1, atoi(nx().c_str()));
        else if (a == "--dump") dumpdir = nx();
        else if (a == "--image") image = nx();
        else if (a == "--mmproj") mmproj = nx();
        else if (a == "--vis-dump") visdump = nx();
        else if (a == "--vis-dev") visdev = atoi(nx().c_str());
        else if (a == "--mtp") mtp = nx(); else if (a == "--mtp-from") mtp_from = atoi(nx().c_str()); else if (a == "--mtp-out") mtp_out = nx(); else if (a == "--mtp-out-max") mtp_out_max = atoi(nx().c_str());
        else if (a == "--force") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) force.push_back(atoi(t.c_str())); }
        else if (a == "--pf-ab") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) ablens.push_back(atoi(t.c_str())); }
        else if (a == "--tokens-file") {
            FILE * f = fopen(nx().c_str(), "rb");
            if (!f) { fprintf(stderr, "cannot open %s\n", argv[i]); return 1; }
            long v = -1; int c;
            while ((c = fgetc(f)) != EOF) {
                if (c >= '0' && c <= '9') v = (v < 0 ? 0 : v * 10) + (c - '0');
                else if (v >= 0) { toks.push_back((int32_t) v); v = -1; }
            }
            if (v >= 0) toks.push_back((int32_t) v);
            fclose(f);
        }
        else if (a == "--tokens") { std::stringstream ss(nx()); std::string t; while (std::getline(ss, t, ',')) toks.push_back(atoi(t.c_str())); }
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    std::vector<float> img_embd;   // image rows for the -1 token (ink_vision)
    if (!image.empty()) {
        try {
            if (!visdump.empty()) std::filesystem::create_directories(visdump);
            img_embd = inkv::encode_file(mmproj, image, visdev, visdump);
        } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
        if (toks.empty()) return 0;
        cudaSetDevice(0);
    }
    if (toks.empty()) { fprintf(stderr, "--tokens required\n"); return 1; }
    // prompt segments: runs of token ids, and the image (token -1) as its own batch of n_img rows
    const int n_img = (int) (img_embd.size() / 2304);
    const std::vector<int32_t> IMG{-1};
    std::vector<std::vector<int32_t>> segs;
    int n_prompt = 0;
    for (int32_t t : toks) {
        if (t == -1) {
            if (!n_img) { fprintf(stderr, "token -1 needs --image\n"); return 1; }
            segs.push_back(IMG); n_prompt += n_img; continue;
        }
        if (segs.empty() || segs.back() == IMG) segs.emplace_back();
        segs.back().push_back(t); n_prompt++;
    }
    int max_seg = 1;
    for (auto & sg : segs) max_seg = std::max(max_seg, sg == IMG ? n_img : (int) sg.size());
    try {
        // text-only prompts prefill in --ubatch chunks; image and --mtp runs keep whole segments
        if (!ablens.empty()) setenv_compat("INK_GRAPH", "0");   // the A/B tap reads logits: no decode-graph capture
        const int max_t = (n_img || !mtp.empty()) ? max_seg : std::max<int>(std::min<int>((int) toks.size(), ub), 1);
        ink_model m(model, layers, ctx, max_t, ehost, ngpu);
        if (!mtp.empty()) return ink_mtp::run_cli(m, mtp, toks, mtp_from, mtp_out, mtp_out_max, ctx);
        std::string sub;
        bool dumping = false;
        if (!dumpdir.empty())
            m.dump = [&](const std::string & name, const float * d, const int64_t * ne) {
                if (!dumping) return;
                const int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
                std::vector<float> h(n);
                cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
                std::string fn = dumpdir + "/" + sub + "/" + name + ".bin";
                FILE * f = fopen(fn.c_str(), "wb");
                if (!f) { fprintf(stderr, "cannot write %s\n", fn.c_str()); return; }
                fwrite(ne, 8, 4, f); fwrite(h.data(), 4, n, f); fclose(f);
            };
        auto run = [&](const std::vector<int32_t> & t, int pos0, const char * s, bool dmp) {
            sub = s; dumping = dmp && !dumpdir.empty();
            if (dumping) std::filesystem::create_directories(dumpdir + "/" + sub);
            std::vector<float> y = m.forward(t, pos0);
            double ss = 0; for (float v : y) ss += (double) v * v;
            fprintf(stderr, "ink: %s T=%zu pos0=%d  last-layer out rms %.6f  y[0..3] %.6f %.6f %.6f %.6f\n", s, t.size(), pos0,
                    sqrt(ss / y.size()), y[0], y[1], y[2], y[3]);
        };
        // greedy pick + top-5 log-probs of the current logits
        auto step = [&](int i) {
            const std::vector<float> & lg = m.logits();
            std::vector<int> idx(lg.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            const double mx = lg[idx[0]];
            double z = 0; for (float v : lg) z += exp((double) v - mx);
            const double lz = mx + log(z);
            printf("step %d id %d top5", i, idx[0]);
            for (int k = 0; k < 5; k++) printf(" %d:%.5f", idx[k], lg[idx[k]] - lz);
            printf("\n"); fflush(stdout);
            return idx[0];
        };
        using clk = std::chrono::steady_clock;
        if (!ablens.empty()) {
            // without the head (--layers): the last visit's output rows [T][n_embd] instead of logits (top1 = argmax of a row)
            const size_t V = m.has_head() ? m.hp().n_vocab_unpadded : m.hp().n_embd;
            for (int L : ablens) {
                if (L < 1 || L > (int) toks.size()) { fprintf(stderr, "pfab: length %d out of range\n", L); continue; }
                std::vector<float> R[2];
                double sec[2] = {};
                for (int pass = 0; pass < 2; pass++) {
                    m.pf_ = pass == 0;
                    m.reset_state();
                    bool last = false;
                    m.tap = [&](int slot, const float * hd, int T) { if (slot == -1 && last) m.head_rows(hd, T, R[pass]); };
                    auto ts = clk::now();
                    for (int c0 = 0; c0 < L; c0 += ub) {
                        const int c1 = std::min(L, c0 + ub);
                        last = c1 == L;
                        std::vector<float> y = m.forward(std::vector<int32_t>(toks.begin() + c0, toks.begin() + c1), c0);
                        if (last && !m.has_head()) R[pass] = std::move(y);
                    }
                    sec[pass] = std::chrono::duration<double>(clk::now() - ts).count();
                    m.tap = nullptr;
                }
                m.pf_ = true;
                const size_t rows = R[0].size() / V;
                double mx = 0, wmx = -1; int agree = 0, nbig = 0; size_t wrow = 0;
                std::vector<std::string> dis;
                for (size_t r = 0; r < rows; r++) {
                    const float * a = R[0].data() + r * V, * b = R[1].data() + r * V;
                    size_t ia = 0, ib = 0;
                    double rmx = 0;
                    for (size_t v = 0; v < V; v++) {
                        rmx = std::max(rmx, (double) fabsf(a[v] - b[v]));
                        if (a[v] > a[ia]) ia = v;
                        if (b[v] > b[ib]) ib = v;
                    }
                    mx = std::max(mx, rmx);
                    if (rmx > 0.01) nbig++;
                    if (rmx > wmx) { wmx = rmx; wrow = r; }
                    if (ia == ib) { agree++; continue; }
                    char buf[256];
                    snprintf(buf, sizeof buf, "pfab-dis L %d row %zu new %zu old %zu old-margin %.5f new-margin %.5f", L, r, ia, ib,
                             b[ib] - b[ia], a[ia] - a[ib]);
                    dis.push_back(buf);
                }
                printf("pfab L %d rows %zu maxabs %.6g (worst row %zu, %d rows > 0.01) top1 agree %d/%zu  new %.3f s old %.3f s\n", L, rows,
                       mx, wrow, nbig, agree, rows, sec[0], sec[1]);
                for (auto & d : dis) printf("%s\n", d.c_str());
                fflush(stdout);
            }
            return 0;
        }
        auto t0 = clk::now();
        if (n_img == 0) {   // the prompt in chunks of --ubatch tokens (dumps cover the last chunk)
            for (size_t c0 = 0; c0 < toks.size(); c0 += ub) {
                const size_t c1 = std::min(toks.size(), c0 + (size_t) ub);
                run(std::vector<int32_t>(toks.begin() + c0, toks.begin() + c1), (int) c0, "p", c1 == toks.size());
            }
        } else {   // image prompt: one forward per segment; the image rows skip tok_norm
            int p0 = 0;
            for (auto & sg : segs) {
                if (sg == IMG) { m.forward(std::vector<int32_t>(n_img, 0), p0, img_embd.data()); p0 += n_img; }
                else { m.forward(sg, p0); p0 += (int) sg.size(); }
            }
        }
        const double tp = std::chrono::duration<double>(clk::now() - t0).count();
        fprintf(stderr, "ink: prefill %d tok %.3f s = %.2f tok/s\n", n_prompt, tp, n_prompt / tp);
        if (dec >= 0) run({dec}, n_prompt, "d", true);
        if (const char * bv = getenv("INK_BENCH")) {   // INK_BENCH=N: N timed T=1 decode steps of token toks[0]
            const int nb = atoi(bv);
            int pos = n_prompt + (dec >= 0);
            run({toks[0]}, pos++, "b", false);   // warm-up
            auto tb = clk::now();
            for (int i = 0; i < nb; i++) m.forward({toks[0]}, pos++);
            const double s = std::chrono::duration<double>(clk::now() - tb).count();
            fprintf(stderr, "ink: bench %d decode steps %.3f s = %.3f tok/s (%.1f us/step)\n", nb, s, nb / s, 1e6 * s / nb);
        }
        if (const char * bt = getenv("INK_BENCHT")) {   // INK_BENCHT=1,2,4: forward(T) at the position after the prompt,
            // INK_BENCHN times each (default 20) after 3 warm-ups; cudaProfilerStart/Stop around them (nvprof --profile-from-start off)
            std::vector<int> ts; { std::stringstream ss(bt); std::string t; while (std::getline(ss, t, ',')) ts.push_back(atoi(t.c_str())); }
            const int nb = getenv("INK_BENCHN") ? atoi(getenv("INK_BENCHN")) : 20;
            const int pos = n_prompt + (dec >= 0);
            for (int T : ts) {
                std::vector<int32_t> bt_toks(T);
                for (int i = 0; i < T; i++) bt_toks[i] = toks[i % toks.size()];
                for (int i = 0; i < 3; i++) m.forward(bt_toks, pos);
                cudaProfilerStart();
                auto tb = clk::now();
                for (int i = 0; i < nb; i++) m.forward(bt_toks, pos);
                const double s = std::chrono::duration<double>(clk::now() - tb).count();
                cudaProfilerStop();
                fprintf(stderr, "ink: bencht T %d pos %d: %.3f ms per forward (%d runs)\n", T, pos, 1e3 * s / nb, nb);
            }
        }
        if (const char * ph = getenv("INK_PFHASH")) {   // INK_PFHASH=L1,L2,..: fresh state, prefill toks[0, L) in --ubatch
            // chunks, then one line per row of the last chunk: 64-bit FNV-1a of its logits (bit comparison across builds)
            std::vector<int> ls; { std::stringstream ss(ph); std::string t; while (std::getline(ss, t, ',')) ls.push_back(atoi(t.c_str())); }
            for (int L : ls) {
                if (L < 1 || L > (int) toks.size()) continue;
                m.reset_state();
                std::vector<float> R; bool last = false;
                m.tap = [&](int slot, const float * hd, int T) { if (slot == -1 && last) m.head_rows(hd, T, R); };
                for (int c0 = 0; c0 < L; c0 += ub) {
                    const int c1 = std::min(L, c0 + ub);
                    last = c1 == L;
                    m.forward(std::vector<int32_t>(toks.begin() + c0, toks.begin() + c1), c0);
                }
                m.tap = nullptr;
                const size_t V = m.hp().n_vocab_unpadded, rows = R.size() / V;
                for (size_t r = 0; r < rows; r++) {
                    uint64_t hsh = 1469598103934665603ull;
                    const unsigned char * b = (const unsigned char *) (R.data() + r * V);
                    for (size_t i = 0; i < V * 4; i++) { hsh ^= b[i]; hsh *= 1099511628211ull; }
                    printf("pfh L %d row %zu %016llx\n", L, r, (unsigned long long) hsh);
                }
                fflush(stdout);
            }
        }
        if (gen > 0) {
            if (!m.has_head()) throw std::runtime_error("--gen needs the whole model (no --layers)");
            if (dec >= 0) throw std::runtime_error("--gen and --decode are exclusive");
            std::vector<int> out;
            int pos = n_prompt;
            if (!force.empty()) printf("forced %zu\n", force.size());
            // --force: feed force[i] after step i instead of our pick (teacher forcing on a reference's tokens)
            auto fed = [&](int i, int t) { return i < (int) force.size() ? force[i] : t; };
            int t = step(0); out.push_back(t);
            double td = 0; int nd = 0;
            for (int i = 1; i < gen; i++) {
                auto ts = clk::now();
                run({fed(i - 1, t)}, pos++, "g", false);
                if (i > 1) { td += std::chrono::duration<double>(clk::now() - ts).count(); nd++; }   // step 1 = warm-up
                t = step(i); out.push_back(t);
            }
            if (nd) fprintf(stderr, "ink: decode %d steps %.3f s = %.3f tok/s\n", nd, td, nd / td);
            if (m.prof_on_) m.prof_print();
            if (m.router_check_) fprintf(stderr, "ink: router check %ld visits, %ld mismatches\n", m.router_checks_, m.router_mismatch_);
            printf("gen");
            for (size_t i = 0; i < out.size(); i++) printf("%s%d", i ? "," : " ", out[i]);
            printf("\n");
        }
        if (m.lc_checks_) fprintf(stderr, "ink: long-mode attention check %ld calls, max |diff|/max|ref| %.3g\n", m.lc_checks_, m.lc_maxerr_);
        if (m.gu_checks_) fprintf(stderr, "ink: gate_up check %ld expert rows, %ld mismatches\n", m.gu_checks_, m.gu_mismatch_);
        static const char * opn[p100e::ink_model::N_OPCHK] = {"q8x", "mix", "attn", "ctl_cat", "gate_up1", "down1", "group", "situ_fused", "ctl_fused", "post_fused", "attn_res", "moe_tail", "rms3", "rtr", "rgrp", "sink", "vt_q8x", "vt_rms3", "vt_post", "vt_attn_res", "vt_rtr", "vt_gate_up", "vt_situ", "vt_down", "vt_moe_tail", "vt_ctl"};
        for (int i = 0; i < p100e::ink_model::N_OPCHK; i++)
            if (m.op_checks_[i]) fprintf(stderr, "ink: op check %s %ld calls, %ld mismatches\n", opn[i], m.op_checks_[i], m.op_mismatch_[i]);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return 0;
}
