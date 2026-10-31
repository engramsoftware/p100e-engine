// p100e fast: wrm instantiations for the q4kr layout (matvec_wrm.cuh), and the kqh switches (matvec_dec_kqh.cuh).
#include "matvec_wrm.cuh"
#include "matvec_dec_kqh.cuh"

namespace p100e::fast {

// P100E_MV_Q4K_H16 / P100E_MV_Q5K_H16 / P100E_MV_Q3_H16: 0 (default) = dec_q4kr / dec_q5kr / dec_q3r,
// 1 = dec_q4kh / dec_q5kh / dec_q3h for every T of that layout, 2 (Q5_K, Q3_K) = the same bits from the q5x / q3x
// load-time repack (matvec_dec_q5x.cuh / matvec_dec_q3x.cuh). P100E_MV_Q4K_GEO / Q5K_GEO / Q3_GEO: a wrm geometry id for
// that layout's kqh path (0 = by shape). A whole-string number only; anything else keeps the default.
static int kqh_env(const char * name, int lo, int hi, int def) {
    const char * e = getenv(name);
    if (!e) return def;
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end != e && *end == '\0' && v >= lo && v <= hi) return (int) v;
    fprintf(stderr, "p100e: %s=%s ignored (%d..%d), keeping %d\n", name, e, lo, hi, def);
    return def;
}

kqh_tune_t kqh_tune = [] {
    kqh_tune_t t;
    t.q4k = kqh_env("P100E_MV_Q4K_H16", 0, 1, t.q4k);
    t.q5k = kqh_env("P100E_MV_Q5K_H16", 0, 2, t.q5k);
    t.q3  = kqh_env("P100E_MV_Q3_H16",  0, 2, t.q3);
    // 2 = repacked weights. P100E_MV_VARIANT=-1 (the legacy kernels, which read q5kr / q3r only) cannot decode them: the
    // repack is turned off (the env is read here, not through mv_tune: another translation unit)
    const bool legacy = getenv("P100E_MV_VARIANT") && atoi(getenv("P100E_MV_VARIANT")) < 0;
    if (legacy && (t.q5k == 2 || t.q3 == 2)) {
        fprintf(stderr, "p100e: WARNING: P100E_MV_Q5K_H16=2 / P100E_MV_Q3_H16=2 with P100E_MV_VARIANT=-1: the legacy kernels "
                        "cannot read q5x / q3x, using 1 (no repack)\n");
        if (t.q5k == 2) t.q5k = 1;
        if (t.q3 == 2) t.q3 = 1;
    }
    t.q4k_geo = kqh_env("P100E_MV_Q4K_GEO", 0, 99, t.q4k_geo);
    t.q5k_geo = kqh_env("P100E_MV_Q5K_GEO", 0, 99, t.q5k_geo);
    t.q3_geo  = kqh_env("P100E_MV_Q3_GEO",  0, 99, t.q3_geo);
    return t;
}();

bool kqh_on(int layout) {
    switch (layout) {
        case LAYOUT_Q4KR: return kqh_tune.q4k != 0;
        case LAYOUT_Q5KR: return kqh_tune.q5k != 0;
        case LAYOUT_Q3R:  return kqh_tune.q3 != 0;
        default: return false;
    }
}

bool wrm_run_q4kr(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (kqh_tune.q4k) return wrm_run_q4kh(vx, a, ncols, geo > 0 ? geo : kqh_tune.q4k_geo, kpg, s);   // P100E_MV_Q4K_H16
    return wrm_t<dec_q4kr<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
