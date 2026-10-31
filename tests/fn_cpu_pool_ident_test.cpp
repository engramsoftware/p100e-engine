// p100e-fn-cpu-pool-ident-test: CPU only, no GPU.
//   (no args)            1. bit identity: the current pool (src/fn_cpu_pool.cpp) vs the reference pool
//                           (tests/ref/fn_cpu_pool_ref.cpp, namespace p100e_ref) on random experts of every layout the
//                           old pool supports (gate / up q4kr q4r iq2sr iq2xxsr iq2xsr iq3xxsr iq3sr x down q4r q20 iq4nl),
//                           rows 1..8 per expert (and 12, 17: several passes of 8), memcmp of every output byte; the
//                           default int16 kernels with and without P100E_FN_CPU_PIPE, plus the Q8 / K16 / FAST modes on
//                           the q4kr / q4r pairs; then three decode steps of one job with new activations each
//                        2. row-count invariance of the current pool: each token's output computed alone (1 row) equals
//                           the same token inside an 8-row job, bit for bit (the NT = 1 scalar path vs the vector path)
//                        3. q8r (FNCPU_Q8R, Q8_0 [qs plane][d plane]) at the Qwen4-35B-A3B expert shape (gate / up
//                           2048 -> 512, down 512 -> 2048): pool output vs a scalar fp64 dequant-dot reference of the
//                           whole expert (gate, up, silu * up, down), max |err| / max |ref| <= 5e-3, rows 1..8
//                        4. q6r3 / q5kr gate / up + q6r2 down (the Qwen4 UD-Q6_K experts): raw GGUF blocks
//                           packed by a host port of the CUDA packers, vs ggml's raw dequant in fp64, same bound, rows
//                           1..8; plus 0 vs 3 workers and each row alone vs in the job bit-identical
//   bench [rounds] [iters] [workers] [only]  speed: old vs new pool, same jobs, PIPE=1 PF=2048 (the usual serving settings), 10 experts per job
//                           drawn at random from >= 384 MB of experts, rows 1, 2, 4, 8; each timing is the median of
//                           iters jobs, repeated rounds times alternating old / new, best median reported. Pin the
//                           process away from a running server's pool (taskset -c 6-11): the workers take the affinity set's
//                           cores but the first (as in the server). workers: -1 = that default, 0 = the calling
//                           thread alone (one core: the compute cost per row); only: run the layout pairs whose
//                           name contains it (e.g. q4kr+q4r); P100E_FN_CPU_PF overrides the 2048 B prefetch.
#include "fn_cpu_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

using namespace p100e;

// tests/ref/fn_cpu_pool_ref_wrap.cpp
void * fnref_new(int workers);
void fnref_free(void * p);
void fnref_set_mode(void * p, int q8, bool k16, bool fast, int pf);
void fnref_set_sched(void * p, bool pipe);
void fnref_run(void * p, const float * x, int T, int E, int F, const void * jobs, int n_jobs);

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static uint16_t f2h(float f) { return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0); }
static double h2d(const uint8_t * p) { uint16_t h; memcpy(&h, p, 2); return (double) _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

static const char * lay_name(int l) {
    switch (l) {
        case FNCPU_Q4R: return "q4r"; case FNCPU_Q4KR: return "q4kr"; case FNCPU_IQ2SR: return "iq2sr"; case FNCPU_Q20: return "q20";
        case FNCPU_IQ2XXSR: return "iq2xxsr"; case FNCPU_IQ2XSR: return "iq2xsr"; case FNCPU_IQ3XXSR: return "iq3xxsr";
        case FNCPU_IQ3SR: return "iq3sr"; case FNCPU_IQ4NL: return "iq4nl"; case FNCPU_Q8R: return "q8r";
        case FNCPU_Q6R2: return "q6r2"; case FNCPU_Q6R3: return "q6r3"; case FNCPU_Q5KR: return "q5kr";
    }
    return "?";
}
static size_t row_bytes(int l, int n) {
    switch (l) {
        case FNCPU_Q4R: case FNCPU_IQ4NL: return (size_t) 18 * n / 32;
        case FNCPU_Q4KR: return (size_t) 144 * n / 256;
        case FNCPU_IQ2SR: return (size_t) 82 * n / 256;
        case FNCPU_IQ2XXSR: return (size_t) 66 * n / 256;
        case FNCPU_IQ2XSR: return (size_t) 74 * n / 256;
        case FNCPU_IQ3XXSR: return (size_t) 98 * n / 256;
        case FNCPU_IQ3SR: return (size_t) 110 * n / 256;
        case FNCPU_Q20: return (size_t) 18 * n / 64;
        case FNCPU_Q8R: return (size_t) 34 * n / 32;
        case FNCPU_Q6R2: case FNCPU_Q6R3: return (size_t) 210 * n / 256;
        case FNCPU_Q5KR: return (size_t) 176 * n / 256;
    }
    return 0;
}

struct rng64 {   // xorshift64*: fast enough to fill hundreds of MB
    uint64_t s;
    explicit rng64(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
    float uni(float a, float b) { return a + (b - a) * (float) ((next() >> 40) * (1.0 / 16777216.0)); }
};

// random codes, sane f16 scales (every layout's d / dmin fields), nrows rows of n_in
static void fill_rows(int l, uint8_t * w, int nrows, int n_in, rng64 & R) {
    const size_t rb = row_bytes(l, n_in);
    const size_t tot = rb * nrows;
    size_t i = 0;
    for (; i + 8 <= tot; i += 8) { const uint64_t v = R.next(); memcpy(w + i, &v, 8); }
    for (; i < tot; ++i) w[i] = (uint8_t) R.next();
    for (int r = 0; r < nrows; ++r) {
        uint8_t * row = w + rb * r;
        auto put = [&](uint8_t * p, float v) { const uint16_t h = f2h(v); memcpy(p, &h, 2); };
        const int n32 = n_in / 32, n256 = n_in / 256, n64 = n_in / 64;
        switch (l) {
            case FNCPU_Q4R: for (int b = 0; b < n32; ++b) put(row + 16 * n32 + 2 * b, R.uni(0.002f, 0.02f)); break;
            case FNCPU_Q8R: for (int b = 0; b < n32; ++b) put(row + 32 * n32 + 2 * b, R.uni(0.0002f, 0.002f)); break;
            case FNCPU_IQ4NL: for (int b = 0; b < n32; ++b) put(row + 18 * b, R.uni(0.0002f, 0.002f)); break;
            case FNCPU_Q20: for (int b = 0; b < n64; ++b) put(row + 18 * b, R.uni(0.002f, 0.02f)); break;
            case FNCPU_Q4KR:
                for (int sb = 0; sb < n256; ++sb) { const float d = R.uni(0.0001f, 0.001f); put(row + 128 * n256 + 16 * sb, d); put(row + 128 * n256 + 16 * sb + 2, 0.5f * d); }
                break;
            case FNCPU_IQ2SR: for (int sb = 0; sb < n256; ++sb) put(row + 80 * n256 + 2 * sb, R.uni(0.002f, 0.02f)); break;
            case FNCPU_IQ2XXSR: for (int sb = 0; sb < n256; ++sb) put(row + 64 * n256 + 2 * sb, R.uni(0.002f, 0.02f)); break;
            case FNCPU_IQ2XSR: for (int sb = 0; sb < n256; ++sb) put(row + 72 * n256 + 2 * sb, R.uni(0.002f, 0.02f)); break;
            case FNCPU_IQ3XXSR: for (int sb = 0; sb < n256; ++sb) put(row + 96 * n256 + 2 * sb, R.uni(0.002f, 0.02f)); break;
            case FNCPU_IQ3SR: for (int sb = 0; sb < n256; ++sb) put(row + 108 * n256 + 2 * sb, R.uni(0.0005f, 0.005f)); break;
            case FNCPU_Q6R2: case FNCPU_Q6R3: for (int sb = 0; sb < n256; ++sb) put(row + 208 * n256 + 2 * sb, R.uni(0.00002f, 0.0002f)); break;
            case FNCPU_Q5KR:
                for (int sb = 0; sb < n256; ++sb) { const float d = R.uni(0.0001f, 0.001f); put(row + 160 * n256 + 16 * sb, d); put(row + 160 * n256 + 16 * sb + 2, 0.5f * d); }
                break;
        }
    }
}

struct expert {
    int lgu, ld, E, F;
    size_t rbgu, rbd, bytes;
    uint8_t * mem = nullptr;
    uint8_t * gate() const { return mem; }
    uint8_t * up() const { return mem + rbgu * F; }
    uint8_t * down() const { return mem + 2 * rbgu * F; }
};
static expert make_expert(int lgu, int ld, int E, int F, rng64 & R) {
    expert e{lgu, ld, E, F, row_bytes(lgu, E), row_bytes(ld, F), 0};
    e.bytes = 2 * e.rbgu * F + e.rbd * E;
    e.mem = (uint8_t *) _mm_malloc(e.bytes, 64);
    fill_rows(lgu, e.gate(), F, E, R);
    fill_rows(lgu, e.up(), F, E, R);
    fill_rows(ld, e.down(), E, F, R);
    return e;
}
static fn_cpu_job job_of(const expert & e, int n, const int32_t * tok, float * y) {
    fn_cpu_job J;
    J.gate = e.gate(); J.up = e.up(); J.down = e.down();
    J.rb_gu = e.rbgu; J.rb_d = e.rbd; J.lay_gu = e.lgu; J.lay_d = e.ld;
    J.n = n; J.tok = tok; J.y = y;
    return J;
}
static std::vector<float> rand_x(int T, int E, rng64 & R) {
    std::vector<float> x((size_t) T * E);
    std::mt19937 g((unsigned) R.next());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(g);
    for (int t = 0; t < T; ++t) x[(size_t) t * E + (size_t) (R.next() % E)] *= 20.0f;   // an outlier per token
    return x;
}

// ---- 1 + 2: bit identity
static int ident() {
    int fails = 0, cases = 0;
    const int E = 2560, F = 640;
    const int gus[] = {FNCPU_Q4KR, FNCPU_Q4R, FNCPU_IQ2SR, FNCPU_IQ2XXSR, FNCPU_IQ2XSR, FNCPU_IQ3XXSR, FNCPU_IQ3SR};
    const int dns[] = {FNCPU_Q4R, FNCPU_Q20, FNCPU_IQ4NL};
    const int Ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 17};
    rng64 R(1234);
    fn_cpu_pool np0(0), np3(3);
    void * rp = fnref_new(0);
    for (int lg : gus)
        for (int ld : dns) {
            expert ex[2] = {make_expert(lg, ld, E, F, R), make_expert(lg, ld, E, F, R)};
            struct mode { const char * nm; int q8; bool k16, fast, pipe; };
            std::vector<mode> modes = {{"int16", 0, false, false, false}, {"int16 pipe", 0, false, false, true}};
            if ((lg == FNCPU_Q4KR || lg == FNCPU_Q4R) && ld == FNCPU_Q4R) {
                modes.push_back({"Q8=1", 1, false, false, false}); modes.push_back({"Q8=2", 2, false, false, false});
                modes.push_back({"K16", 0, true, false, false}); modes.push_back({"FAST", 0, false, true, false});
            }
            int bad = 0, n = 0;
            for (int T : Ts) {
                std::vector<float> x = rand_x(T, E, R);
                std::vector<int32_t> tok0(T), tok1(T);
                for (int t = 0; t < T; ++t) { tok0[t] = t; tok1[t] = T - 1 - t; }
                const size_t ny = (size_t) 2 * T * E;
                for (const mode & m : modes) {
                    std::vector<float> yn(ny, -1.0f), yr(ny, -2.0f), y3(ny, -3.0f);
                    fn_cpu_job jn[2] = {job_of(ex[0], T, tok0.data(), yn.data()), job_of(ex[1], T, tok1.data(), yn.data() + (size_t) T * E)};
                    fn_cpu_job jr[2] = {job_of(ex[0], T, tok0.data(), yr.data()), job_of(ex[1], T, tok1.data(), yr.data() + (size_t) T * E)};
                    fn_cpu_job j3[2] = {job_of(ex[0], T, tok0.data(), y3.data()), job_of(ex[1], T, tok1.data(), y3.data() + (size_t) T * E)};
                    np0.set_mode(m.q8, m.k16, m.fast, 0); np0.set_sched(m.pipe);
                    np3.set_mode(m.q8, m.k16, m.fast, 0); np3.set_sched(m.pipe);
                    fnref_set_mode(rp, m.q8, m.k16, m.fast, 0); fnref_set_sched(rp, m.pipe);
                    np0.submit(x.data(), T, E, F, jn, 2); np0.wait();
                    np3.submit(x.data(), T, E, F, j3, 2); np3.wait();
                    fnref_run(rp, x.data(), T, E, F, jr, 2);
                    ++n; ++cases;
                    const bool same = !memcmp(yn.data(), yr.data(), ny * 4), same3 = !memcmp(yn.data(), y3.data(), ny * 4);
                    if (!same || !same3) {
                        size_t first = 0; double md = 0;
                        for (size_t i = 0; i < ny; ++i) { const double dd = std::fabs((double) yn[i] - yr[i]); if (dd > 0 && !md) first = i; md = std::max(md, dd); }
                        printf("  FAIL %s + %s T=%d %s: %s%s (first diff at %zu, max|diff| %.3g)\n", lay_name(lg), lay_name(ld), T, m.nm,
                               same ? "" : "new != old ", same3 ? "" : "0 vs 3 workers differ", first, md);
                        ++bad;
                    }
                }
                // the next decode step: the same shapes (same internal buffers), new activations, both pools again
                {
                    std::vector<float> x2 = rand_x(T, E, R), yn(ny), yr(ny);
                    np0.set_mode(0, false, false, 0); np0.set_sched(true);
                    fnref_set_mode(rp, 0, false, false, 0); fnref_set_sched(rp, true);
                    for (int step = 0; step < 3; ++step) {   // one job: nothing else runs between the steps
                        const std::vector<float> & xs = step == 1 ? x : x2;
                        fn_cpu_job jn = job_of(ex[0], T, tok0.data(), yn.data()), jr = job_of(ex[0], T, tok0.data(), yr.data());
                        np0.submit(xs.data(), T, E, F, &jn, 1); np0.wait();
                        fnref_run(rp, xs.data(), T, E, F, &jr, 1);
                        ++n; ++cases;
                        if (memcmp(yn.data(), yr.data(), ny / 2 * 4)) { printf("  FAIL %s + %s T=%d: next step %d (new activations, same buffers): new != old\n", lay_name(lg), lay_name(ld), T, step); ++bad; }
                    }
                }
                // 2. row-count invariance (int16 default): token t alone == token t inside the T-row job
                if (T <= 8) {
                    np0.set_mode(0, false, false, 0); np0.set_sched(false);
                    std::vector<float> yall((size_t) T * E), y1((size_t) E);
                    fn_cpu_job ja = job_of(ex[0], T, tok0.data(), yall.data());
                    np0.submit(x.data(), T, E, F, &ja, 1); np0.wait();
                    for (int t = 0; t < T; ++t) {
                        fn_cpu_job j1 = job_of(ex[0], 1, tok0.data() + t, y1.data());
                        np0.submit(x.data(), T, E, F, &j1, 1); np0.wait();
                        ++n; ++cases;
                        if (memcmp(y1.data(), yall.data() + (size_t) t * E, (size_t) E * 4)) { printf("  FAIL %s + %s T=%d: token %d alone != in the job\n", lay_name(lg), lay_name(ld), T, t); ++bad; }
                    }
                }
            }
            printf("%-8s + %-6s: %4d comparisons, %s\n", lay_name(lg), lay_name(ld), n, bad ? "FAIL" : "bit-identical");
            fails += bad;
            _mm_free(ex[0].mem); _mm_free(ex[1].mem);
        }
    fnref_free(rp);
    printf("bit identity: %d cases, %d failures\n", cases, fails);
    return fails;
}

// ---- 3: q8r vs a scalar fp64 dequant-dot reference
static double q8r_w(const uint8_t * row, int n_in, int i) {   // dequantized weight i of a q8r row
    const int nb = n_in / 32;
    return (double) (int8_t) row[i] * h2d(row + 32 * (size_t) nb + 2 * (i / 32));
}
static int q8r_test() {
    const int E = 2048, F = 512;   // Qwen4-35B-A3B experts
    if (!fn_cpu_pool::supports(FNCPU_Q8R, FNCPU_Q8R)) { printf("q8r: not supported: FAIL\n"); return 1; }
    rng64 R(99);
    expert e = make_expert(FNCPU_Q8R, FNCPU_Q8R, E, F, R);
    fn_cpu_pool P(0);
    int fails = 0;
    for (int T = 1; T <= 8; ++T) {
        std::vector<float> x = rand_x(T, E, R);
        std::vector<int32_t> tok(T);
        for (int t = 0; t < T; ++t) tok[t] = (t * 5 + 3) % T;   // a permutation
        std::vector<float> y((size_t) T * E);
        fn_cpu_job J = job_of(e, T, tok.data(), y.data());
        P.submit(x.data(), T, E, F, &J, 1); P.wait();
        double me = 0, mr = 0;
        std::vector<double> h(F);
        for (int k = 0; k < T; ++k) {
            const float * xk = x.data() + (size_t) tok[k] * E;
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int i = 0; i < E; ++i) { g += q8r_w(e.gate() + e.rbgu * f, E, i) * xk[i]; u += q8r_w(e.up() + e.rbgu * f, E, i) * xk[i]; }
                h[f] = g / (1.0 + std::exp(-g)) * u;
            }
            for (int o = 0; o < E; ++o) {
                double s = 0;
                for (int f = 0; f < F; ++f) s += q8r_w(e.down() + e.rbd * o, F, f) * h[f];
                me = std::max(me, std::fabs(s - (double) y[(size_t) k * E + o]));
                mr = std::max(mr, std::fabs(s));
            }
        }
        const bool ok = me <= 5e-3 * mr && mr > 0;
        printf("q8r T=%d: max|err| %.3g of max|ref| %.3g (%.4f%%) %s\n", T, me, mr, 100.0 * me / mr, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    _mm_free(e.mem);
    return fails;
}

// ---- 4: q6r2 / q6r3 / q5kr. Raw GGUF Q6_K / Q5_K blocks (random codes and scales), packed on the host
// by a line-for-line port of the CUDA packers (src/fast/matvec_pack_body.inc: q6r_convert + q6r2_permute [+ q6r3_convert],
// q5kr_convert), run through the pool; the reference is ggml's dequantize_row_q6_K / q5_K on the RAW blocks, in fp64.
// So a wrong reading of the packed layout in the pool kernels fails here, independent of the packers' own description.
static void q6_raw_dequant(const uint8_t * blk, double * y) {   // ggml dequantize_row_q6_K, one block
    const double d = h2d(blk + 208);
    const uint8_t * ql = blk, * qh = blk + 128;
    const int8_t * sc = (const int8_t *) (blk + 192);
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}
static void k4_scale_min(int j, const uint8_t * q, int & d, int & m) {   // ggml get_scale_min_k4
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void q5_raw_dequant(const uint8_t * blk, double * y) {   // ggml dequantize_row_q5_K, one block
    const double d = h2d(blk), dmin = h2d(blk + 2);
    const uint8_t * scales = blk + 4, * qh = blk + 16, * ql = blk + 48;
    int is = 0; uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        int sc, m;
        k4_scale_min(is + 0, scales, sc, m); const double d1 = d * sc, m1 = dmin * m;
        k4_scale_min(is + 1, scales, sc, m); const double d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}
// host ports of the CUDA pack kernels (pack = true), one row
static void q6_pack_row(const uint8_t * src, uint8_t * dst, int nb, bool r3) {
    const int n16 = 105 * nb;
    std::vector<uint16_t> row(n16), d16(n16);
    memcpy(row.data(), src, 210 * (size_t) nb);
    for (int i = 0; i < n16; ++i) {   // q6r_convert<true>
        int src_i;
        if      (i < 64*nb)  { const int b = i >> 6;                         src_i = 105*b +      (i & 63); }
        else if (i < 96*nb)  { const int j = i - 64*nb; const int b = j >> 5; src_i = 105*b + 64 + (j & 31); }
        else if (i < 104*nb) { const int j = i - 96*nb; const int b = j >> 3; src_i = 105*b + 96 + (j &  7); }
        else                 { const int b = i - 104*nb;                      src_i = 105*b + 104; }
        d16[i] = row[src_i];
    }
    uint8_t * d = dst;
    memcpy(d, d16.data(), 210 * (size_t) nb);
    std::vector<uint8_t> pl(d, d + 192 * (size_t) nb);   // q6r2_permute<true> (in place: the planes staged)
    const uint8_t * ql = pl.data(), * qh = pl.data() + 128*nb;
    for (int o = 0; o < 128*nb; ++o) {
        const int G = o >> 4, j = o & 15, sb = G >> 3, g = G & 7, n = g >> 2, t = g & 3;
        const int l0 = j, l1 = 16 + j;
        const int base = 128*sb + 64*n + 32*(t & 1), sh = 4*(t >> 1);
        d[o] = ((ql[base + l0] >> sh) & 0xF) | (((ql[base + l1] >> sh) & 0xF) << 4);
    }
    for (int o = 0; o < 64*nb; ++o) {
        const int G = o >> 3, i = o & 7, sb = G >> 3, g = G & 7, n = g >> 2, t = g & 3;
        const uint8_t * h = qh + 64*sb + 32*n + 4*i;
        uint8_t v = 0;
        for (int p = 0; p < 4; ++p) v |= ((h[p] >> (2*t)) & 3) << (2*p);
        d[128*nb + o] = v;
    }
    if (!r3) return;
    for (int G = 0; G < 8*nb; ++G) {   // q6r3_convert<true>: q6r3_qh_permute(pack)
        uint8_t * p = d + 128*nb + 8*G;
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = p[i];
        const uint32_t H[2] = {(uint32_t) b[0] | (uint32_t) b[1] << 8 | (uint32_t) b[2] << 16 | (uint32_t) b[3] << 24,
                               (uint32_t) b[4] | (uint32_t) b[5] << 8 | (uint32_t) b[6] << 16 | (uint32_t) b[7] << 24};
        uint32_t o[2] = {0u, 0u};
        for (int v = 0; v < 32; ++v) {
            const int u = v & 15, k = u >> 2, jj = u & 3;
            const int from = 2*(v & 15), to = 16*(jj >> 1) + 2*(2*k + (jj & 1));   // q6r3_pos
            o[v >> 4] |= ((H[v >> 4] >> from) & 3u) << to;
        }
        for (int i = 0; i < 8; ++i) p[i] = (uint8_t) (o[i >> 2] >> (8*(i & 3)));
    }
}
static int q5kr_pos_h(int v) {
    const int u = v & 15, k = u >> 2, j = u & 3;
    if (v < 16) return (j == 0 ? 0 : j == 1 ? 4 : j == 2 ? 16 : 20) + k;
    return (j == 0 ? 8 : j == 1 ? 12 : j == 2 ? 24 : 28) + k;
}
static void q5kr_pack_row(const uint8_t * src, uint8_t * dst, int nb) {   // q5kr_convert<true> / q5kr_word(pack)
    std::vector<uint32_t> row32(44 * (size_t) nb);
    memcpy(row32.data(), src, 176 * (size_t) nb);
    const uint8_t * row8 = (const uint8_t *) row32.data();
    for (int o = 0; o < 44*nb; ++o) {
        uint32_t v = 0;
        if (o < 32*nb) {
            const int sb = o >> 5, g = (o >> 2) & 7, w = o & 3, j = g >> 1, p = 4*(g & 1);
            const uint32_t lo = row32[44*sb + 12 + 8*j + w];
            const uint32_t hi = row32[44*sb + 16 + 8*j + w];
            v = ((lo >> p) & 0x0F0F0F0Fu) | (((hi >> p) & 0x0F0F0F0Fu) << 4);
        } else if (o < 40*nb) {
            const int t = o - 32*nb, sb = t >> 3, g = t & 7;
            const uint8_t * qh = row8 + 176*sb + 16;
            for (int l = 0; l < 32; ++l) v |= (uint32_t) ((qh[l] >> g) & 1) << q5kr_pos_h(l);
        } else {
            const int k = o - 40*nb;
            v = row32[44*(k >> 2) + (k & 3)];
        }
        memcpy(dst + 4 * (size_t) o, &v, 4);
    }
}
// raw random blocks of a Q6_K (q6 true) / Q5_K matrix [nrows][n_in]: packed into w (layout lay), dequantized into ref
static void q6q5_matrix(int lay, int nrows, int n_in, uint8_t * w, std::vector<double> & ref, rng64 & R) {
    const bool q6 = lay != FNCPU_Q5KR;
    const int nb = n_in / 256, bb = q6 ? 210 : 176;
    std::vector<uint8_t> raw((size_t) bb * nb);
    ref.resize((size_t) nrows * n_in);
    auto put = [&](uint8_t * p, float v) { const uint16_t h = f2h(v); memcpy(p, &h, 2); };
    for (int r = 0; r < nrows; ++r) {
        for (auto & c : raw) c = (uint8_t) R.next();
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = raw.data() + (size_t) bb * b;
            if (q6) put(blk + 208, R.uni(0.00002f, 0.0002f));
            else { const float d = R.uni(0.0001f, 0.001f); put(blk, d); put(blk + 2, R.uni(0.2f, 0.8f) * d); }
            if (q6) q6_raw_dequant(blk, ref.data() + (size_t) r * n_in + 256 * b);
            else q5_raw_dequant(blk, ref.data() + (size_t) r * n_in + 256 * b);
        }
        uint8_t * dst = w + (size_t) r * bb * nb;
        if (q6) q6_pack_row(raw.data(), dst, nb, lay == FNCPU_Q6R3); else q5kr_pack_row(raw.data(), dst, nb);
    }
}
static int q6q5_test() {
    const int E = 2048, F = 512;   // Qwen4-35B-A3B experts: gate / up 2048 -> 512, down 512 -> 2048
    struct cfg { int lg, ld; };
    // the UD-Q6_K file: gate / up q6r3 (24 layers) or q5kr (16), down q6r2; q6r2 gate / up = P100E_MV_OLD_LAYOUTS=1
    const cfg cfgs[] = {{FNCPU_Q6R3, FNCPU_Q6R2}, {FNCPU_Q5KR, FNCPU_Q6R2}, {FNCPU_Q6R2, FNCPU_Q6R2}};
    int fails = 0;
    rng64 R(4242);
    fn_cpu_pool P0(0), P3(3);
    for (const cfg & c : cfgs) {
        char name[40]; snprintf(name, sizeof name, "%s+%s", lay_name(c.lg), lay_name(c.ld));
        if (!fn_cpu_pool::supports(c.lg, c.ld)) { printf("%s: not supported: FAIL\n", name); ++fails; continue; }
        expert e{c.lg, c.ld, E, F, row_bytes(c.lg, E), row_bytes(c.ld, F), 0};
        e.bytes = 2 * e.rbgu * F + e.rbd * E;
        e.mem = (uint8_t *) _mm_malloc(e.bytes, 64);
        std::vector<double> rg, ru, rd;
        q6q5_matrix(c.lg, F, E, e.gate(), rg, R);
        q6q5_matrix(c.lg, F, E, e.up(), ru, R);
        q6q5_matrix(c.ld, E, F, e.down(), rd, R);
        double worst = 0;
        for (int T = 1; T <= 8; ++T) {
            std::vector<float> x = rand_x(T, E, R);
            std::vector<int32_t> tok(T);
            for (int t = 0; t < T; ++t) tok[t] = (t * 5 + 3) % T;
            std::vector<float> y((size_t) T * E), y3((size_t) T * E), y1((size_t) E);
            fn_cpu_job J = job_of(e, T, tok.data(), y.data()), J3 = job_of(e, T, tok.data(), y3.data());
            P0.set_sched(T & 1); P3.set_sched(!(T & 1));   // both schedulers
            P0.submit(x.data(), T, E, F, &J, 1); P0.wait();
            P3.submit(x.data(), T, E, F, &J3, 1); P3.wait();
            bool inv = !memcmp(y.data(), y3.data(), y.size() * 4);
            for (int k = 0; k < T && inv; ++k) {   // the row alone (NT = 1 path) == the row inside the job
                fn_cpu_job J1 = job_of(e, 1, tok.data() + k, y1.data());
                P0.submit(x.data(), T, E, F, &J1, 1); P0.wait();
                inv = !memcmp(y1.data(), y.data() + (size_t) k * E, (size_t) E * 4);
            }
            double me = 0, mr = 0;
            std::vector<double> h(F);
            for (int k = 0; k < T; ++k) {
                const float * xk = x.data() + (size_t) tok[k] * E;
                for (int f = 0; f < F; ++f) {
                    double g = 0, u = 0;
                    const double * wg = rg.data() + (size_t) f * E, * wu = ru.data() + (size_t) f * E;
                    for (int i = 0; i < E; ++i) { g += wg[i] * xk[i]; u += wu[i] * xk[i]; }
                    h[f] = g / (1.0 + std::exp(-g)) * u;
                }
                for (int o = 0; o < E; ++o) {
                    double s = 0;
                    const double * wd = rd.data() + (size_t) o * F;
                    for (int f = 0; f < F; ++f) s += wd[f] * h[f];
                    me = std::max(me, std::fabs(s - (double) y[(size_t) k * E + o]));
                    mr = std::max(mr, std::fabs(s));
                }
            }
            const bool ok = me <= 5e-3 * mr && mr > 0 && inv;
            worst = std::max(worst, me / mr);
            printf("%s T=%d: max|err| %.3g of max|ref| %.3g (%.4f%%)%s %s\n", name, T, me, mr, 100.0 * me / mr,
                   inv ? "" : " (0 vs 3 workers or 1-row vs in-job outputs differ)", ok ? "ok" : "FAIL");
            fails += !ok;
        }
        printf("%s: worst max|err| / max|ref| %.4f%%\n", name, 100.0 * worst);
        _mm_free(e.mem);
    }
    return fails;
}

// ---- bench
static double now_s() { return 1e-9 * (double) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void spin_us(int us) { const double t = now_s() + 1e-6 * us; while (now_s() < t) _mm_pause(); }
static void pin_main_first() {
#ifndef _WIN32
    cpu_set_t s; CPU_ZERO(&s);
    sched_getaffinity(0, sizeof(s), &s);
    for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) { cpu_set_t o; CPU_ZERO(&o); CPU_SET(c, &o); pthread_setaffinity_np(pthread_self(), sizeof(o), &o); break; }
#endif
}

static void bench(int rounds, int iters, int workers, const char * only) {
    set_env("P100E_FN_CPU_PIPE", "1");
    if (!getenv("P100E_FN_CPU_PF")) set_env("P100E_FN_CPU_PF", "2048");   // the usual setting unless given
    struct cfg { int lg, ld, E, F; };
    const cfg cfgs[] = {{FNCPU_Q4KR, FNCPU_Q4R, 2560, 640}, {FNCPU_Q4R, FNCPU_Q4R, 2560, 640}, {FNCPU_IQ2SR, FNCPU_Q20, 2560, 640},
                        {FNCPU_IQ2XXSR, FNCPU_IQ4NL, 2560, 640}, {FNCPU_IQ2XSR, FNCPU_IQ4NL, 2560, 640}, {FNCPU_IQ3XXSR, FNCPU_IQ4NL, 2560, 640},
                        {FNCPU_IQ3SR, FNCPU_IQ4NL, 2560, 640}, {FNCPU_Q8R, FNCPU_Q8R, 2048, 512},
                        {FNCPU_Q6R3, FNCPU_Q6R2, 2048, 512}, {FNCPU_Q5KR, FNCPU_Q6R2, 2048, 512}};
    const int K = 10, Ts[] = {1, 2, 4, 8};
    fn_cpu_pool np(workers);
    void * rp = fnref_new(workers);
    pin_main_first();
    printf("pool: %s\n", np.placement());
    printf("%-16s %2s | %9s %9s | %8s %8s | %7s %9s\n", "gate/up + down", "T", "old us", "new us", "old GB/s", "new GB/s", "new/old", "floor us");
    rng64 R(7);
    for (const cfg & c : cfgs) {
        const bool has_old = c.lg != FNCPU_Q8R && c.lg != FNCPU_Q6R3 && c.lg != FNCPU_Q5KR;   // layouts the frozen pool has
        char name[40]; snprintf(name, sizeof name, "%s+%s", lay_name(c.lg), lay_name(c.ld));
        if (only && !strstr(name, only)) continue;
        std::vector<expert> ex;
        size_t tot = 0;
        while (tot < ((size_t) 384 << 20) || ex.size() < 64) { ex.push_back(make_expert(c.lg, c.ld, c.E, c.F, R)); tot += ex.back().bytes; }
        const size_t job_bytes = (size_t) K * ex[0].bytes;
        for (int T : Ts) {
            std::vector<float> x = rand_x(T, c.E, R);
            std::vector<int32_t> tok(T);
            for (int t = 0; t < T; ++t) tok[t] = t;
            std::vector<float> y((size_t) K * T * c.E);
            std::vector<std::vector<int>> sched(iters + 3, std::vector<int>(K));
            std::vector<int> ids(ex.size());
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int) i;
            std::mt19937 g((unsigned) R.next());
            for (auto & s : sched) { std::shuffle(ids.begin(), ids.end(), g); for (int j = 0; j < K; ++j) s[j] = ids[j]; }
            auto run = [&](bool old) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));   // the other pool's workers stop spinning and sleep
                std::vector<double> ts;
                std::vector<fn_cpu_job> js(K);
                for (int it = 0; it < iters + 3; ++it) {
                    for (int j = 0; j < K; ++j) js[j] = job_of(ex[sched[it][j]], T, tok.data(), y.data() + (size_t) j * T * c.E);
                    const double t0 = now_s();
                    if (old) fnref_run(rp, x.data(), T, c.E, c.F, js.data(), K);
                    else { np.submit(x.data(), T, c.E, c.F, js.data(), K); np.wait(); }
                    const double t1 = now_s();
                    if (it >= 3) ts.push_back(t1 - t0);
                    spin_us(300);
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };
            double bo = 1e9, bn = 1e9;
            for (int r = 0; r < rounds; ++r) {
                if (r & 1) { bn = std::min(bn, run(false)); if (has_old) bo = std::min(bo, run(true)); }
                else { if (has_old) bo = std::min(bo, run(true)); bn = std::min(bn, run(false)); }
            }
            const double floor_us = 1e6 * job_bytes / 44.5e9;
            if (has_old) printf("%-16s %2d | %9.1f %9.1f | %8.1f %8.1f | %6.3fx %9.1f\n", name, T, 1e6 * bo, 1e6 * bn, job_bytes / bo / 1e9, job_bytes / bn / 1e9, bn / bo, floor_us);
            else printf("%-16s %2d | %9s %9.1f | %8s %8.1f | %7s %9.1f\n", name, T, "-", 1e6 * bn, "-", job_bytes / bn / 1e9, "-", floor_us);
            fflush(stdout);
        }
        for (auto & e : ex) _mm_free(e.mem);
    }
    fnref_free(rp);
}

int main(int argc, char ** argv) {
    if (!fn_cpu_pool::cpu_ok()) { printf("no AVX2/FMA/F16C: skipped\n"); return 0; }
    if (argc > 1 && !strcmp(argv[1], "bench")) {
        bench(argc > 2 ? atoi(argv[2]) : 7, argc > 3 ? atoi(argv[3]) : 40, argc > 4 ? atoi(argv[4]) : -1, argc > 5 ? argv[5] : nullptr);
        return 0;
    }
    int f = ident();
    f += q8r_test();
    f += q6q5_test();
    printf("%s\n", f ? "FAILED" : "ALL PASSED");
    return f ? 1 : 0;
}
