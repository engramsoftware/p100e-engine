// p100e-fast-moe-gemv-test: the grouped expert GEMV (launch_q10_grouped, MoE "mul_mat_id") against the single-expert
// kernel it is built from, on Flash-Next expert shapes.
//   - correctness: every (token, expert) group's output column is bitwise the single-expert matvec_prequantized (T = 1)
//     of that expert on that token's a16 column
//   - timing: one grouped launch over G = tokens x top-k groups vs G single launches, repeated for the 48 layers x 3
//     projections of one token step (the launches that grouping saves)
// usage: p100e-fast-moe-gemv-test [--type q1_0|q2_0|q4_k|q4_0] [--experts E] [--topk K] [--tokens T] [--reps N] [--bench-nc]
#include "fast/matvec.cuh"
#include "fast/gemm.cuh"
#include "matvec_internal.cuh"
#include <cublas_v2.h>
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace p100e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct proj { const char * name; int64_t n_in, n_out; };

int main(int argc, char ** argv) {
    int E = 16, K = 10, T = 1, reps = 48*3;
    int64_t n_embd = 2560, n_ff = 640;
    bool bench_nc = false, bench_gemm = false;
    uint32_t ty = GGML_TYPE_Q1_0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--type") && i + 1 < argc) {
            const char * t = argv[++i];
            ty = !strcmp(t, "q4_k") ? GGML_TYPE_Q4_K : !strcmp(t, "q4_0") ? GGML_TYPE_Q4_0 : !strcmp(t, "q2_0") ? GGML_TYPE_Q2_0 : !strcmp(t, "iq2_s") ? GGML_TYPE_IQ2_S :
                 // the 3-bit Flash-Next file's expert types
                 !strcmp(t, "iq2_xxs") ? GGML_TYPE_IQ2_XXS : !strcmp(t, "iq2_xs") ? GGML_TYPE_IQ2_XS : !strcmp(t, "iq3_xxs") ? GGML_TYPE_IQ3_XXS :
                 !strcmp(t, "iq3_s") ? GGML_TYPE_IQ3_S : !strcmp(t, "iq4_nl") ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q1_0;
        }
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) E = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--topk") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench-nc")) bench_nc = true;
        else if (!strcmp(argv[i], "--bench-gemm")) bench_gemm = true;
        else if (!strcmp(argv[i], "--n-in") && i + 1 < argc) n_embd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ff") && i + 1 < argc) n_ff = atoi(argv[++i]);
    }
    // expert shapes: Flash-Next (2560 x 640) by default; --n-in / --ff e.g. 4096 / 2048 (DeepSeek-V4-Flash)
    const proj projs[] = {{"exp_gate|up", n_embd, n_ff}, {"exp_down", n_ff, n_embd}};
    std::mt19937 rng(7);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    int fails = 0;
    const char * tname = ty == GGML_TYPE_Q4_K ? "q4_k" : ty == GGML_TYPE_Q4_0 ? "q4_0" : ty == GGML_TYPE_Q2_0 ? "q2_0" : ty == GGML_TYPE_IQ2_S ? "iq2_s" :
                         ty == GGML_TYPE_IQ2_XXS ? "iq2_xxs" : ty == GGML_TYPE_IQ2_XS ? "iq2_xs" : ty == GGML_TYPE_IQ3_XXS ? "iq3_xxs" :
                         ty == GGML_TYPE_IQ3_S ? "iq3_s" : ty == GGML_TYPE_IQ4_NL ? "iq4_nl" : "q1_0";
    // the NC-column grouped kernels (nc 2..4 checked against single columns below)
    const bool nc_type = ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_IQ2_S || ty == GGML_TYPE_IQ2_XXS || ty == GGML_TYPE_IQ2_XS ||
                         ty == GGML_TYPE_IQ3_XXS || ty == GGML_TYPE_IQ3_S;
    for (const proj & p : projs) {
        const int64_t n_in = p.n_in, n_out = p.n_out;
        const qtype_info & ti = get_type_info(ty);
        if (n_in % ti.blck) { printf("%-12s %s: n_in %lld not a multiple of the %lld-block, skipped\n", p.name, tname, (long long) n_in, (long long) ti.blck); continue; }
        if (ty == GGML_TYPE_IQ4_NL && !fast::iq4nl_fast(n_in)) { printf("%-12s %s: n_in %lld stays on the generic GEMV (P100E_MV_IQ4NL), skipped\n", p.name, tname, (long long) n_in); continue; }
        const size_t nb = (size_t) n_in / ti.blck, bs = ti.size, rb = nb * bs, wbytes = rb * (size_t) n_out;
        // E experts of random blocks with valid fp16 scales (Q1_0 / Q4_0: d at 0; Q4_K: d, dmin at 0 / 2)
        std::vector<uint8_t> hw(wbytes * E);
        for (size_t b = 0; b < (size_t) n_out * nb * E; ++b) {
            uint8_t * blk = hw.data() + b * bs;
            for (size_t i = 0; i < bs; ++i) blk[i] = (uint8_t) rng();
            const half d = __float2half(0.002f + 0.01f * (rng() % 1000) / 1000.0f);
            memcpy(blk, &d, 2);
            if (ty == GGML_TYPE_Q4_K) { const half dm = __float2half(0.001f + 0.005f * (rng() % 1000) / 1000.0f); memcpy(blk + 2, &dm, 2); }
        }
        char * dw;
        CK(cudaMalloc(&dw, hw.size()));
        CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        std::vector<fast::packed_weight> pw(E);
        const int want_layout = ty == GGML_TYPE_Q4_K ? 2 : ty == GGML_TYPE_Q4_0 ? 1 : ty == GGML_TYPE_Q2_0 ? 18 : ty == GGML_TYPE_IQ2_S ? 14 :
                                ty == GGML_TYPE_IQ2_XXS ? 12 : ty == GGML_TYPE_IQ2_XS ? 13 : ty == GGML_TYPE_IQ3_XXS ? 15 : ty == GGML_TYPE_IQ3_S ? 16 :
                                ty == GGML_TYPE_IQ4_NL ? 20 : 17;   // LAYOUT_Q4KR / Q4R / Q20 / IQ2SR / IQ2XXSR / IQ2XSR / IQ3XXSR / IQ3SR / IQ4NL / Q10
        for (int e = 0; e < E; ++e) {
            pw[e] = fast::pack_weight(ty, dw + (size_t) e * wbytes, n_in, n_out, s);
            if (!pw[e].data || pw[e].layout != want_layout) { printf("pack_weight: layout %d for %s expert %d (wanted %d)\n", pw[e].layout, tname, e, want_layout); return 1; }
        }
        CK(cudaStreamSynchronize(s));   // repacks (q4kr / q4r are in-place layouts) before the rows are read
        auto grouped = [&](const fast::mv_group * tab, int G, const fast::a16_args & aa) {
            if (ty == GGML_TYPE_Q4_K) fast::launch_q4kr_grouped(tab, G, aa, s);
            else if (ty == GGML_TYPE_Q4_0) fast::launch_q4r_grouped(tab, G, aa, s);
            else if (ty == GGML_TYPE_Q2_0) fast::launch_q20_grouped(tab, G, aa, s);
            else if (ty == GGML_TYPE_IQ2_S) fast::launch_iq2sr_grouped(tab, G, aa, s);
            else if (ty == GGML_TYPE_IQ2_XXS) fast::launch_iq2xxsr_grouped_nc(tab, G, aa, 1, s);
            else if (ty == GGML_TYPE_IQ2_XS) fast::launch_iq2xsr_grouped_nc(tab, G, aa, 1, s);
            else if (ty == GGML_TYPE_IQ3_XXS) fast::launch_iq3r_grouped_nc(false, tab, G, aa, 1, s);
            else if (ty == GGML_TYPE_IQ3_S) fast::launch_iq3r_grouped_nc(true, tab, G, aa, 1, s);
            else if (ty == GGML_TYPE_IQ4_NL) fast::launch_iq4nl_grouped(tab, G, aa, s);
            else fast::launch_q10_grouped(tab, G, aa, s);
        };
        auto single = [&](const fast::packed_weight & w, const fast::a16_args & aa, int nc = 1) {
            if (ty == GGML_TYPE_Q4_K) fast::launch_q4kr((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_Q4_0) fast::launch_q4r((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_Q2_0) fast::launch_q20((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ2_S) fast::launch_iq2sr((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ2_XXS) fast::launch_iq2xxsr((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ2_XS) fast::launch_iq2xsr((const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ3_XXS) fast::launch_iq3r(false, (const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ3_S) fast::launch_iq3r(true, (const char *) w.data, aa, nc, s);
            else if (ty == GGML_TYPE_IQ4_NL) fast::launch_iq4nl((const char *) w.data, aa, nc, s);
            else fast::launch_q10((const char *) w.data, aa, nc, s);
        };
        // T token activations, a16-quantized once (the decode path)
        std::vector<float> hx((size_t) T * n_in);
        for (auto & v : hx) v = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
        float * dx; void * scr; float * y1; float * yg;
        CK(cudaMalloc(&dx, hx.size() * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&scr, fast::matvec_scratch_bytes(n_in, T)));
        fast::matvec_quantize(dx, n_in, T, scr, s);
        const int G = T * K;
        CK(cudaMalloc(&y1, (size_t) G * n_out * 4));
        CK(cudaMalloc(&yg, (size_t) G * n_out * 4));
        // routing: token t picks K distinct experts
        std::vector<fast::mv_group> hg(G);
        std::vector<int> pick(G);
        for (int t = 0; t < T; ++t) {
            std::vector<int> ids(E);
            for (int e = 0; e < E; ++e) ids[e] = e;
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int k = 0; k < K; ++k) {
                const int g = t * K + k;
                pick[g] = ids[k];
                hg[g].w = pw[ids[k]].data;
                hg[g].col = t;
                hg[g].out = g;
            }
        }
        fast::mv_group * dg;
        CK(cudaMalloc(&dg, G * sizeof(fast::mv_group)));
        CK(cudaMemcpy(dg, hg.data(), G * sizeof(fast::mv_group), cudaMemcpyHostToDevice));
        // the a16 layout matvec_quantize wrote: aq = T * ng * 16 half2, then ads = T * ng half2
        const int ng = (int) (n_in / 32);
        fast::a16_args a;
        a.aq = (const half2 *) scr;
        a.ads = (const half2 *) scr + (size_t) T * ng * 16;
        a.dst = yg;
        a.ngroups = ng; a.nrows = (int) n_out; a.row_bytes = (int) rb;
        // reference: the plain (single-expert, T = 1) launch of the SAME kernel family on the token's own a16 column.
        // (matvec_prequantized would pick the wrp decode family for Q4_K at T = 1: a different summation order.)
        std::vector<fast::a16_args> as(G, a);
        for (int g = 0; g < G; ++g) {
            as[g].aq = a.aq + (size_t) hg[g].col * ng * 16; as[g].ads = a.ads + (size_t) hg[g].col * ng;
            as[g].dst = y1 + (size_t) g * n_out;
        }
        CK(cudaMemsetAsync(y1, 0xff, (size_t) G * n_out * 4, s));
        for (int g = 0; g < G; ++g) single(pw[pick[g]], as[g]);
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        CK(cudaMemsetAsync(yg, 0xff, (size_t) G * n_out * 4, s));
        grouped(dg, G, a);
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        std::vector<float> h1((size_t) G * n_out), hgo(h1.size());
        CK(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hgo.data(), yg, hgo.size() * 4, cudaMemcpyDeviceToHost));
        long long diff = 0;
        for (size_t i = 0; i < h1.size(); ++i) diff += memcmp(&h1[i], &hgo[i], 4) != 0;
        {   // FNV-1a of the grouped output bits: equal across kernel variants (P100E_MV_Q4R_PTX / _Q4KR_PTX) = same bits
            uint32_t hh = 2166136261u;
            for (const float v : hgo) { uint32_t u; memcpy(&u, &v, 4); for (int k = 0; k < 4; ++k) { hh ^= (u >> (8 * k)) & 0xff; hh *= 16777619u; } }
            printf("%-12s %s grouped output hash %08x\n", p.name, tname, hh);
        }
        // T invariance: one NC = T launch over the T a16 columns of expert pick[0] == the T single-column launches
        if (T > 1 && T <= 4) {
            long long tdiff = 0;
            CK(cudaMemsetAsync(yg, 0xff, (size_t) G * n_out * 4, s));
            single(pw[pick[0]], a, T);           // columns 0..T-1 -> yg columns 0..T-1 (stride n_out)
            for (int t = 0; t < T; ++t) {
                fast::a16_args a1 = a;
                a1.aq = a.aq + (size_t) t * ng * 16; a1.ads = a.ads + (size_t) t * ng; a1.dst = y1 + (size_t) t * n_out;
                single(pw[pick[0]], a1);
            }
            CK(cudaStreamSynchronize(s));
            std::vector<float> hm((size_t) T * n_out), hs((size_t) T * n_out);
            CK(cudaMemcpy(hm.data(), yg, hm.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs.data(), y1, hs.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hm.size(); ++i) tdiff += memcmp(&hm[i], &hs[i], 4) != 0;
            // Q4_0's plain launch picks nwarps by the column count (4 at NC = 1, 2 above; q4r_launch), so its NC = 4
            // sum order differs on rows with 2*ngroups >= 64 (gate/up): a pre-existing property of the Q4_0 path,
            // reported but not failed. The grouped MoE launch is always NC = 1, so it is unaffected.
            const bool info_only = ty == GGML_TYPE_Q4_0;
            printf("%-12s %s T invariance (NC=%d vs %d x NC=1): %lld of %zu differ  %s\n", p.name, tname, T, T, tdiff, hm.size(),
                   tdiff == 0 ? "PASS" : info_only ? "DIFFERS (q4r picks nwarps by NC; informational)" : "FAIL");
            fails += tdiff != 0 && !info_only;
        }
        // NC = 4 groups: one group = 4 consecutive a16 columns of one expert (T >= 4) vs the 4 single-column launches
        for (const int NCg : {2, 3, 4, 6, 8})   // NC = 2 / 3 (remainder groups) and 6 / 8 (prompt groups) checked the same way
        if (T >= NCg && (NCg <= 4 || ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q4_0) && nc_type) {
            const int G4 = std::min(E, T / NCg);   // group q: expert pick[q], columns NCg q.. -> outputs NCg q..
            std::vector<fast::mv_group> h4(G4);
            for (int q = 0; q < G4; ++q) { h4[q].w = pw[pick[q]].data; h4[q].col = NCg * q; h4[q].out = NCg * q; }
            fast::mv_group * d4;
            CK(cudaMalloc(&d4, G4 * sizeof(fast::mv_group)));
            CK(cudaMemcpy(d4, h4.data(), G4 * sizeof(fast::mv_group), cudaMemcpyHostToDevice));
            CK(cudaMemsetAsync(yg, 0xff, (size_t) G * n_out * 4, s));
            if (ty == GGML_TYPE_Q4_K) fast::launch_q4kr_grouped_nc(d4, G4, a, NCg, s);
            else if (ty == GGML_TYPE_Q4_0) fast::launch_q4r_grouped_nc(d4, G4, a, NCg, s);
            else if (ty == GGML_TYPE_IQ2_S) fast::launch_iq2sr_grouped_nc(d4, G4, a, NCg, s);
            else if (ty == GGML_TYPE_IQ2_XXS) fast::launch_iq2xxsr_grouped_nc(d4, G4, a, NCg, s);
            else if (ty == GGML_TYPE_IQ2_XS) fast::launch_iq2xsr_grouped_nc(d4, G4, a, NCg, s);
            else fast::launch_iq3r_grouped_nc(ty == GGML_TYPE_IQ3_S, d4, G4, a, NCg, s);
            CK(cudaMemsetAsync(y1, 0xff, (size_t) G * n_out * 4, s));
            for (int q = 0; q < G4; ++q)
                for (int c = 0; c < NCg; ++c) {
                    fast::a16_args a1 = a;
                    a1.aq = a.aq + (size_t) (NCg * q + c) * ng * 16; a1.ads = a.ads + (size_t) (NCg * q + c) * ng; a1.dst = y1 + (size_t) (NCg * q + c) * n_out;
                    single(pw[pick[q]], a1);
                }
            CK(cudaStreamSynchronize(s));
            CK(cudaGetLastError());
            std::vector<float> h4o((size_t) NCg * G4 * n_out), h1o(h4o.size());
            CK(cudaMemcpy(h4o.data(), yg, h4o.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1o.data(), y1, h1o.size() * 4, cudaMemcpyDeviceToHost));
            {
                uint32_t hh = 2166136261u;
                for (const float v : h4o) { uint32_t u; memcpy(&u, &v, 4); for (int k = 0; k < 4; ++k) { hh ^= (u >> (8 * k)) & 0xff; hh *= 16777619u; } }
                printf("%-12s %s NC=%d grouped output hash %08x\n", p.name, tname, NCg, hh);
            }
            long long d4iff = 0;
            for (size_t i = 0; i < h4o.size(); ++i) d4iff += memcmp(&h4o[i], &h1o[i], 4) != 0;
            printf("%-12s %s NC=%d groups (%d) vs %d x single columns: %lld of %zu differ  %s\n", p.name, tname, NCg, G4, NCg, d4iff, h4o.size(), d4iff == 0 ? "PASS" : "FAIL");
            fails += d4iff != 0;
            CK(cudaFree(d4));
        }
        // timing: grouped (one launch per projection per layer) vs single launches, reps = layers x projections
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto ms = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        for (int i = 0; i < 10; ++i) grouped(dg, G, a);
        CK(cudaStreamSynchronize(s));
        auto t0 = now();
        for (int i = 0; i < reps; ++i) grouped(dg, G, a);
        CK(cudaStreamSynchronize(s));
        const double tg = ms(t0);
        for (int g = 0; g < G; ++g) as[g].dst = yg + (size_t) g * n_out;   // timing only: overwrite the grouped buffer
        for (int g = 0; g < G; ++g) single(pw[pick[g]], as[g]);
        CK(cudaStreamSynchronize(s));
        t0 = now();
        for (int i = 0; i < reps; ++i)
            for (int g = 0; g < G; ++g) single(pw[pick[g]], as[g]);
        CK(cudaStreamSynchronize(s));
        const double ts = ms(t0);
        const double macs = (double) G * n_in * n_out * reps;
        printf("%-12s %s %5lld x %5lld  E %d  G %d (tokens %d x top-%d)  grouped vs single: %lld of %zu outputs differ  %s\n"
               "              %d launches: grouped %.2f ms (%.1f us/launch, %.0f GMAC/s), single %.2f ms (%.1f us/launch) -> x%.1f\n",
               p.name, tname, (long long) n_in, (long long) n_out, E, G, T, K, diff, h1.size(), diff ? "FAIL" : "PASS",
               reps, tg, 1e3 * tg / reps, macs / (tg * 1e-3) / 1e9, ts, 1e3 * ts / (reps * G), ts / tg);
        fails += diff != 0;
        // --bench-nc: kernel time of one grouped NC launch (G experts x NC columns, the decode / MTP-verify shape), from a
        // CUDA graph of 100 launches (no host launch cost); needs --tokens >= 4. Q4_0 / Q4_K only.
        if (bench_nc && T >= 4 && (ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_K)) {
            const int Gs[] = {4, 8, 10};
            float * yb;
            CK(cudaMalloc(&yb, (size_t) 8 * 10 * n_out * 4));
            for (const int nc : {1, 2, 3, 4, 6, 8}) {
                if (nc > 4 && T < nc) continue;
                printf("%-12s %s bench NC=%d:", p.name, tname, nc);
                for (const int Gb : Gs) {
                    std::vector<fast::mv_group> hb(Gb);
                    for (int q = 0; q < Gb; ++q) { hb[q].w = pw[q % E].data; hb[q].col = 0; hb[q].out = nc * q; }
                    fast::mv_group * db;
                    CK(cudaMalloc(&db, Gb * sizeof(fast::mv_group)));
                    CK(cudaMemcpy(db, hb.data(), Gb * sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                    fast::a16_args ab = a; ab.dst = yb;
                    auto run = [&] { if (ty == GGML_TYPE_Q4_0) fast::launch_q4r_grouped_nc(db, Gb, ab, nc, s); else fast::launch_q4kr_grouped_nc(db, Gb, ab, nc, s); };
                    run(); CK(cudaStreamSynchronize(s));
                    cudaGraph_t gph; cudaGraphExec_t gx;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    for (int i = 0; i < 100; ++i) run();
                    CK(cudaStreamEndCapture(s, &gph));
                    CK(cudaGraphInstantiate(&gx, gph, 0));
                    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                    CK(cudaGraphLaunch(gx, s)); CK(cudaStreamSynchronize(s));
                    float best = 1e30f;
                    for (int r = 0; r < 7; ++r) {
                        CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(gx, s)); CK(cudaEventRecord(e1, s));
                        CK(cudaEventSynchronize(e1));
                        float ms1; CK(cudaEventElapsedTime(&ms1, e0, e1)); best = std::min(best, ms1);
                    }
                    const double us = 1e3 * best / 100, gb = (double) Gb * wbytes / (us * 1e3);
                    printf("  G=%2d %6.2f us (%4.0f GB/s, %.2f us/col)", Gb, us, gb, us / (Gb * nc));
                    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaGraphExecDestroy(gx); cudaGraphDestroy(gph); cudaFree(db);
                }
                printf("\n");
            }
            cudaFree(yb);
        }
        // --bench-gemm: one expert's projection through the dequant + GEMM paths (fold, cuBLAS f16
        // in / f32 accumulate) at n rows, us per row (= per column of the grouped kernels above), events over 20 calls
        if (bench_gemm) {
            cublasHandle_t cb; if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { printf("cublasCreate failed\n"); return 1; }
            cublasSetStream(cb, s);
            const int Tm = 512;
            const size_t sb = fast::gemm_packed_scratch_bytes(n_in, n_out, Tm);
            void * gs; float * gx; float * gy;
            CK(cudaMalloc(&gs, sb)); CK(cudaMalloc(&gx, (size_t) Tm * n_in * 4)); CK(cudaMalloc(&gy, (size_t) Tm * n_out * 4));
            std::vector<float> hxx((size_t) Tm * n_in);
            for (auto & v : hxx) v = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
            CK(cudaMemcpy(gx, hxx.data(), hxx.size() * 4, cudaMemcpyHostToDevice));
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (int mode = 0; mode < 2; ++mode) {
                printf("%-12s %s bench GEMM %s:", p.name, tname, mode ? "cublas32" : "fold    ");
                for (const int n : {8, 16, 32, 64, 128, 256, 512}) {
                    auto run = [&] { if (mode) fast::gemm_packed_cublas32(pw[0], gx, gy, n, gs, sb, s, cb); else fast::gemm_packed(pw[0], gx, gy, n, gs, sb, s, cb); };
                    for (int i = 0; i < 3; ++i) run();
                    CK(cudaEventRecord(e0, s));
                    for (int i = 0; i < 20; ++i) run();
                    CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
                    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                    printf("  n=%d %.1f us (%.2f us/row)", n, 1e3 * ms / 20, 1e3 * ms / 20 / n);
                }
                printf("\n");
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(gs); cudaFree(gx); cudaFree(gy); cublasDestroy(cb);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(scr); cudaFree(y1); cudaFree(yg); cudaFree(dg);
    }
    printf("MOE GEMV TEST: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
