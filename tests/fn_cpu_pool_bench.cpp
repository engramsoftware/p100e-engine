// p100e-fn-cpu-pool-bench: CPU-only microbenchmark + accuracy check of the CPU expert pool
// (src/fn_cpu_pool.cpp) on synthetic Flash-Next experts in the split Q4 file layouts: gate / up q4kr (Q4_K, 2560 -> 640),
// down q4r (Q4_0, 640 -> 2560). The packed bytes are random with sane fp16 scales (speed does not depend on values).
//
//   p100e-fn-cpu-pool-bench bw [threads]            DRAM read bandwidth: threads pinned like the pool (+ the host core)
//   p100e-fn-cpu-pool-bench pool [n_exp] [k] [T] [iters]   one job = k distinct experts (drawn from n_exp, so the set
//                                                    is far larger than L3 when n_exp >= 64) x T routed rows each
//   p100e-fn-cpu-pool-bench acc                      max |err| / max |ref| vs an fp64 reference of the packed bytes,
//                                                    int16 vs P100E_FN_CPU_Q8=1 / 2, for 1 and 4 rows
// The pool reads P100E_FN_CPU_WORKERS / _Q8 / _PF / _SMT / _SPIN_US as in the server; the main thread (the "host" that
// helps in wait()) is pinned to logical processor 0.
#include "fn_cpu_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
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

static const int E = 2560, F = 640;
static const size_t RB_GU = (size_t) E / 256 * 144, RB_D = (size_t) F / 32 * 18;   // bytes per row
static const size_t GU_BYTES = RB_GU * F, D_BYTES = RB_D * E, EXP_BYTES = 2 * GU_BYTES + D_BYTES;

static void pin_self(int cpu) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#endif
}
static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static uint16_t f2h(float f) { return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0); }
static float h2f(const uint8_t * p) { uint16_t h; memcpy(&h, p, 2); return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

// one expert record: gate | up | down, packed layouts as fn_model keeps them
static void fill_expert(uint8_t * rec, std::mt19937 & rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    for (size_t i = 0; i < EXP_BYTES; ++i) rec[i] = (uint8_t) byte(rng);
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < F; ++r) {
            uint8_t * hp = rec + m * GU_BYTES + r * RB_GU + 128 * (E / 256);
            for (int sb = 0; sb < E / 256; ++sb) {
                const float dv = 0.05f * sc(rng);
                const uint16_t d = f2h(dv), dm = f2h(0.5f * dv);
                memcpy(hp + 16 * sb, &d, 2); memcpy(hp + 16 * sb + 2, &dm, 2);
            }
        }
    for (int r = 0; r < E; ++r) {
        uint8_t * dp = rec + 2 * GU_BYTES + r * RB_D + 16 * (F / 32);
        for (int b = 0; b < F / 32; ++b) { const uint16_t d = f2h(sc(rng)); memcpy(dp + 2 * b, &d, 2); }
    }
}

// fp64 dequantization of the packed rows (the kernels' definitions)
static void deq_q4kr(const uint8_t * row, double * y) {
    const int nb = E / 256;
    const uint8_t * hp = row + 128 * nb;
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * sb, * q = h + 4;
        const double d = h2f(h), dmin = h2f(h + 2);
        int sc[8], m[8];
        for (int j = 0; j < 4; ++j) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) { sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
        for (int g = 0; g < 8; ++g) {
            const uint8_t * p = row + 16 * (8 * sb + g);
            for (int i = 0; i < 16; ++i) {
                y[256 * sb + 32 * g + i] = d * sc[g] * (p[i] & 15) - dmin * m[g];
                y[256 * sb + 32 * g + 16 + i] = d * sc[g] * (p[i] >> 4) - dmin * m[g];
            }
        }
    }
}
static void deq_q4r(const uint8_t * row, double * y) {
    const int nb = F / 32;
    const uint8_t * dp = row + 16 * nb;
    for (int b = 0; b < nb; ++b) {
        const double d = h2f(dp + 2 * b);
        for (int i = 0; i < 16; ++i) { y[32 * b + i] = ((row[16 * b + i] & 15) - 8) * d; y[32 * b + 16 + i] = ((row[16 * b + i] >> 4) - 8) * d; }
    }
}

static void make_job(fn_cpu_job & J, const uint8_t * rec, int n, const int32_t * tok, float * y) {
    J.gate = rec; J.up = rec + GU_BYTES; J.down = rec + 2 * GU_BYTES;
    J.rb_gu = RB_GU; J.rb_d = RB_D; J.lay_gu = FNCPU_Q4KR; J.lay_d = FNCPU_Q4R;
    J.n = n; J.tok = tok; J.y = y;
}

static int bw_main(int nth) {
    // nth threads: logical processors of the pool's placement (cores 1..nth by first logical processor) + host on 0
    const size_t per = (size_t) 256 << 20;   // 256 MiB per thread
    std::vector<uint8_t *> buf(nth);
    std::vector<int> cpus;
#ifdef _WIN32
    const int step = 2;   // Windows numbers the two logical processors of a core next to each other
#else
    const int step = 1;   // Linux: cpu k and k + ncores are siblings
#endif
    for (int i = 0; i < nth; ++i) cpus.push_back(i * step);
    std::vector<double> gbs(nth);
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<std::thread> th;
        std::atomic<int> ready{0}; std::atomic<bool> go{false};
        std::vector<double> sec(nth);
        for (int i = 0; i < nth; ++i)
            th.emplace_back([&, i] {
                pin_self(cpus[i]);
                if (!buf[i]) { buf[i] = (uint8_t *) _mm_malloc(per, 64); memset(buf[i], i + 1, per); }
                ++ready; while (!go) _mm_pause();
                const auto t0 = std::chrono::steady_clock::now();
                __m256i acc = _mm256_setzero_si256();
                for (int pass = 0; pass < 2; ++pass)
                    for (size_t o = 0; o < per; o += 128) {
                        acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *) (buf[i] + o)));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *) (buf[i] + o + 32)));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *) (buf[i] + o + 64)));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *) (buf[i] + o + 96)));
                    }
                sec[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                volatile int sink = _mm256_extract_epi32(acc, 0); (void) sink;
            });
        while (ready < nth) _mm_pause();
        go = true;
        for (auto & t : th) t.join();
        const double tmax = *std::max_element(sec.begin(), sec.end());
        printf("bw: %d threads, %.1f GB/s total (%.2f GB/s per thread)\n", nth, 2.0 * per * nth / tmax / 1e9, 2.0 * per / tmax / 1e9);
    }
    for (auto * b : buf) _mm_free(b);
    return 0;
}

static int pool_main(int n_exp, int k, int T, int iters) {
    std::vector<uint8_t *> recs(n_exp);
    std::mt19937 rng(7);
    for (int e = 0; e < n_exp; ++e) { recs[e] = (uint8_t *) _mm_malloc(EXP_BYTES, 64); fill_expert(recs[e], rng); }
    std::vector<float> x((size_t) T * E);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(rng);
    std::vector<int32_t> tok(T); for (int t = 0; t < T; ++t) tok[t] = t;
    std::vector<float> y((size_t) k * T * E);
    std::vector<fn_cpu_job> js(k);
    fn_cpu_pool pool;   // before pinning this thread: on Linux the pool reads the process affinity
    pin_self(0);
    printf("pool: %s; job = %d experts x %d rows, %d distinct experts (%.0f MB), %.2f MB per expert\n", pool.placement(), k, T, n_exp,
           n_exp * EXP_BYTES / 1e6, EXP_BYTES / 1e6);
    std::vector<int> ids(n_exp); for (int e = 0; e < n_exp; ++e) ids[e] = e;
    std::vector<double> ts;
    for (int it = 0; it < iters + 3; ++it) {
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int j = 0; j < k; ++j) make_job(js[j], recs[ids[j]], T, tok.data(), y.data() + (size_t) j * T * E);
        pool.submit(x.data(), T, E, F, js.data(), k);
        pool.wait();
        if (it >= 3) ts.push_back(pool.job_seconds());
        // a gap like a decode step's GPU part (workers stay spinning at the default 2 ms spin)
        const auto g0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - g0 < std::chrono::microseconds(300)) _mm_pause();
    }
    std::sort(ts.begin(), ts.end());
    const double med = ts[ts.size() / 2], best = ts[0];
    printf("pool: median %.3f ms (best %.3f): %.4f ms per expert, %.1f GB/s of expert bytes (best %.1f)\n", med * 1e3, best * 1e3,
           med * 1e3 / k, k * EXP_BYTES / med / 1e9, k * EXP_BYTES / best / 1e9);
    for (auto * r : recs) _mm_free(r);
    return 0;
}

static int acc_main() {
    std::mt19937 rng(11);
    std::vector<uint8_t> rec(EXP_BYTES);
    fill_expert(rec.data(), rng);
    const int T = 4;
    // activations: normal plus a few large outliers per row (real hidden states have them)
    std::vector<float> x((size_t) T * E);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(rng);
    for (int t = 0; t < T; ++t) for (int i = 0; i < 6; ++i) x[(size_t) t * E + (rng() % E)] *= 20.0f;
    std::vector<double> wg((size_t) F * E), wu((size_t) F * E), wd((size_t) E * F);
    for (int r = 0; r < F; ++r) { deq_q4kr(rec.data() + r * RB_GU, wg.data() + (size_t) r * E); deq_q4kr(rec.data() + GU_BYTES + r * RB_GU, wu.data() + (size_t) r * E); }
    for (int r = 0; r < E; ++r) deq_q4r(rec.data() + 2 * GU_BYTES + r * RB_D, wd.data() + (size_t) r * F);
    std::vector<double> ref((size_t) T * E);
    for (int t = 0; t < T; ++t) {
        std::vector<double> h(F);
        for (int f = 0; f < F; ++f) {
            double a = 0, b = 0;
            for (int e = 0; e < E; ++e) { a += wg[(size_t) f * E + e] * x[(size_t) t * E + e]; b += wu[(size_t) f * E + e] * x[(size_t) t * E + e]; }
            h[f] = a / (1.0 + std::exp(-a)) * b;
        }
        for (int e = 0; e < E; ++e) { double s = 0; for (int f = 0; f < F; ++f) s += wd[(size_t) e * F + f] * h[f]; ref[(size_t) t * E + e] = s; }
    }
    std::vector<int32_t> tok = {0, 1, 2, 3};
    std::vector<float> y16;
    for (const char * mode : {"0", "1", "2", "k16", "fast"}) {
        const bool k16 = mode[0] == 'k', fast = mode[0] == 'f';
        set_env("P100E_FN_CPU_Q8", k16 || fast ? "0" : mode);
        set_env("P100E_FN_CPU_K16", k16 ? "1" : "0");
        set_env("P100E_FN_CPU_FAST", fast ? "1" : "0");
        fn_cpu_pool pool(0);
        for (int n : {1, 4}) {
            std::vector<float> y((size_t) n * E);
            fn_cpu_job J; make_job(J, rec.data(), n, tok.data(), y.data());
            pool.submit(x.data(), T, E, F, &J, 1); pool.wait();
            double md = 0, mr = 0, se = 0, sr = 0;
            for (size_t i = 0; i < y.size(); ++i) { const double d = y[i] - ref[i]; md = std::max(md, std::fabs(d)); mr = std::max(mr, std::fabs(ref[i])); se += d * d; sr += ref[i] * ref[i]; }
            double m16 = 0;
            if (n == 4 && mode[0] == '0') y16 = y;
            if (n == 4 && !y16.empty()) for (size_t i = 0; i < y.size(); ++i) m16 = std::max(m16, (double) std::fabs(y[i] - y16[i]));
            printf("acc: Q8=%s rows %d: max|err| %.4g of max|ref| %.4g (%.4f%%), rms err / rms ref %.3g%s", mode, n, md, mr, 100 * md / mr, std::sqrt(se / sr),
                   n == 4 ? "" : "\n");
            if (n == 4) printf(", max|diff| vs int16 %.4g\n", m16);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (!fn_cpu_pool::cpu_ok()) { printf("no AVX2/FMA/F16C\n"); return 0; }
    const std::string m = argc > 1 ? argv[1] : "pool";
    auto ai = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; };
    if (m == "bw") return bw_main(ai(2, 6));
    if (m == "acc") return acc_main();
    return pool_main(ai(2, 160), ai(3, 8), ai(4, 1), ai(5, 200));
}
