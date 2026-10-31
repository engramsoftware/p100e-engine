// CPU expert pool for fn_model (see fn_cpu_pool.h). Compiled with AVX2 + FMA + F16C (CMakeLists: this file only).
#include "fn_cpu_pool.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"   // iq2s_grid, iq2xxs / iq2xs / iq3xxs / iq3s grids, ksigns_iq2xs, kvalues_iq4nl

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <cpuid.h>
#include <pthread.h>
#include <sched.h>
#include <map>
#include <set>
#include <utility>
#endif

namespace p100e {

namespace {

inline float h2f(const uint8_t * p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
inline float hsum8(__m256 v) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

using q8g = fn_cpu_q8;

// 32 f32 -> int16 codes, scale amax / 32767, code sum (scalar, round to nearest even). int16 rather than ggml's int8:
// the activation rounding (2^-15 of the group's max) stays well below the GPU's a16 (fp16) rounding, so a CPU-computed
// expert lands as close to the GPU-computed one as the GPU's own rounding allows (int8 put it ~10x further off)
inline void quant32(const float * x, q8g & o) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8);
    const __m256 x2 = _mm256_loadu_ps(x + 16), x3 = _mm256_loadu_ps(x + 24);
    __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, x0), _mm256_andnot_ps(sign, x1)),
                             _mm256_max_ps(_mm256_andnot_ps(sign, x2), _mm256_andnot_ps(sign, x3)));
    __m128 m1 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m1 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    m1 = _mm_max_ss(m1, _mm_movehdup_ps(m1));
    const float amax = _mm_cvtss_f32(m1);
    const float d = amax / 32767.0f, id = amax > 0.0f ? 32767.0f / amax : 0.0f;
    const __m256 vid = _mm256_set1_ps(id);
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid));
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    _mm256_storeu_si256((__m256i *) o.q, p01);
    _mm256_storeu_si256((__m256i *) (o.q + 16), p23);
    const __m256i sv = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
    s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 8));
    s1 = _mm_add_epi32(s1, _mm_srli_si128(s1, 4));
    o.d = d; o.s = _mm_cvtsi128_si32(s1);
}

// 16 bytes: low nibble = value i, high nibble = value i + 16 (Q4_0 order) -> codes of values 0..15 / 16..31 as int16
inline void nib32(const uint8_t * p, __m256i & lo, __m256i & hi) {
    const __m128i raw = _mm_loadu_si128((const __m128i *) p);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    lo = _mm256_cvtepu8_epi16(_mm_and_si128(raw, m4));
    hi = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(raw, 4), m4));
}
// 16 code bytes of a Q2_0 block (value 4i + k at bits 2k of byte i) -> codes of values 0..63 as four int16 vectors
inline void unpack64(const uint8_t * codes, __m256i w[4]) {
    const __m128i b = _mm_loadu_si128((const __m128i *) codes);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);
    w[0] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi16(a0, a1));   // values 0..15
    w[1] = _mm256_cvtepu8_epi16(_mm_unpackhi_epi16(a0, a1));   // 16..31
    w[2] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi16(b0, b1));   // 32..47
    w[3] = _mm256_cvtepu8_epi16(_mm_unpackhi_epi16(b0, b1));   // 48..63
}
// sum over 32 values of w * a (w as two int16 vectors: values 0..15, 16..31): 8 int32 lanes
inline __m256i dot16(__m256i wlo, __m256i whi, const int16_t * a) {
    return _mm256_add_epi32(_mm256_madd_epi16(wlo, _mm256_loadu_si256((const __m256i *) a)),
                            _mm256_madd_epi16(whi, _mm256_loadu_si256((const __m256i *) (a + 16))));
}

// ---- row dots: one packed weight row against NT activation vectors a[t] (groups of 32 along n_in), out[t]
// per 32-value group the weight codes are decoded once (shared by the NT rows); every row then costs
// two vpmaddwd + add + cvt + FMA plus its scale (scalar multiply + broadcast). The q4kr min term and the q20 offset term
// (scalar multiply, int -> float, FMA per row and group in the kernels) are computed for all rows at once in one
// vector whose lanes are the rows t: dot_rows transposes the activation scales (adT[8 gi + t] = a[t][gi].d, asT the same
// for (float) a[t][gi].s) once per set of activation rows and reuses them across calls (gate then up, the next task of
// the same job). Every lane does exactly the per-row float operations in the plain order (the fused forms gcc
// -ffp-contract=fast, the gnu++17 CMake default, made of the old scalar code), so the outputs are bit-identical to the
// old kernels (tests/fn_cpu_pool_ident_test.cpp against the frozen copy in tests/ref/). NT == 1 keeps the scalar code.

// one group gi: acc[t] += (ws x a[t][gi].d) x (int32 lane sums of w . a[t][gi].q), t < NT. The scale stays one scalar
// multiply + broadcast per row: a vector of the NT scales (one multiply) plus a lane broadcast per row (vpermps, or a
// store and vbroadcastss loads) measured 10-120% slower on the Ryzen 5 5500
template <int NT>
inline void grp_rows(__m256 * acc, __m256i wlo, __m256i whi, const q8g * const * a, int gi, float ws) {
    for (int t = 0; t < NT; ++t)
        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ws * a[t][gi].d), _mm256_cvtepi32_ps(dot16(wlo, whi, a[t][gi].q)), acc[t]);
}
template <int NT>
inline void finish_rows(const __m256 * acc, float * out) { for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]); }
template <int NT>
inline void finish_rows(const __m256 * acc, __m256 corr, float * out) {
    alignas(32) float c[8];
    _mm256_store_ps(c, corr);
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]) - c[t];
}

// q4r (Q4_0): [qs 16 B x nb][d 2 B x nb], value = (q - 8) * d
template <int NT>
void dot_q4r(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 32;
    const uint8_t * dp = row + 16 * (size_t) nb;
    const __m256i eight = _mm256_set1_epi16(8);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i lo, hi; nib32(row + 16 * (size_t) b, lo, hi);
        lo = _mm256_sub_epi16(lo, eight); hi = _mm256_sub_epi16(hi, eight);
        grp_rows<NT>(acc, lo, hi, a, b, h2f(dp + 2 * b));
    }
    finish_rows<NT>(acc, out);
}

// q4kr (Q4_K): [qs plane: group t = 8 sb + g, 16 B in Q4_0 nibble order][header plane: 16 B per sb = d, dmin, scales[12]]
// value = d * sc[g] * q - dmin * m[g]
template <int NT>
void dot_q4kr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float * asT, float * out) {
    const int nb = n_in / 256;
    const uint8_t * hp = row + 128 * (size_t) nb;
    __m256 acc[NT]; float corr1 = 0.0f; __m256 corr = _mm256_setzero_ps();
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        const uint8_t * q = h + 4;
        uint8_t sc[8], m[8];
        for (int j = 0; j < 4; ++j) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) { sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
        for (int g = 0; g < 8; ++g) {
            const int gi = 8 * sb + g;
            __m256i lo, hi; nib32(row + 16 * (size_t) gi, lo, hi);
            const float ds = d * sc[g], dm = dmin * m[g];
            grp_rows<NT>(acc, lo, hi, a, gi, ds);
            if constexpr (NT == 1) {
                const q8g & aq = a[0][gi];
                corr1 += dm * aq.d * (float) aq.s;
            } else {
                corr = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(dm), _mm256_load_ps(adT + 8 * (size_t) gi)), _mm256_load_ps(asT + 8 * (size_t) gi), corr);
            }
        }
    }
    if constexpr (NT == 1) out[0] = hsum8(acc[0]) - corr1;
    else finish_rows<NT>(acc, corr, out);
}

// iq2sr (IQ2_S): [group plane: 4 grid-low bytes, 4 sign bytes per group][qh 8 B per sb][scales 8 B per sb][d 2 B per sb]
// value = d * (2 * scale + 1) * 0.125 * grid * sign; chunks 0, 1 take the low scale nibble, 2, 3 the high one.
// The signed grid value times (2 * scale + 1) is an exact int16 (|43 * 31| < 2^15).
template <int NT>
void dot_iq2sr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * qhp = row + 64 * (size_t) nb, * scp = row + 72 * (size_t) nb, * dp = row + 80 * (size_t) nb;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    const __m256i mask2 = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = 0.125f * h2f(dp + 2 * sb);
        for (int g = 0; g < 8; ++g) {
            const uint8_t * gp = row + 8 * (size_t) (8 * sb + g);
            const int qh = qhp[8 * sb + g], sc = scp[8 * sb + g];
            __m256i w = _mm256_set_epi64x((long long) iq2s_grid[gp[3] | ((qh << 2) & 0x300)], (long long) iq2s_grid[gp[2] | ((qh << 4) & 0x300)],
                                          (long long) iq2s_grid[gp[1] | ((qh << 6) & 0x300)], (long long) iq2s_grid[gp[0] | ((qh << 8) & 0x300)]);
            uint32_t sg; std::memcpy(&sg, gp + 4, 4);
            __m256i sm = _mm256_shuffle_epi8(_mm256_set1_epi32((int) sg), mask1);
            sm = _mm256_cmpeq_epi8(_mm256_and_si256(sm, mask2), mask2);
            w = _mm256_sub_epi8(_mm256_xor_si256(w, sm), sm);   // signed grid values (|v| <= 43)
            const __m256i wlo = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)), _mm256_set1_epi16((short) (2 * (sc & 15) + 1)));
            const __m256i whi = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)), _mm256_set1_epi16((short) (2 * (sc >> 4) + 1)));
            grp_rows<NT>(acc, wlo, whi, a, 8 * sb + g, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// q20 (Q2_0, raw GGUF): 18-byte blocks of 64 values, f16 d + 16 code bytes, value = (code - 1) * d
template <int NT>
void dot_q20(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float * asT, float * out) {
    const int nb = n_in / 64;
    __m256 acc[NT]; float corr1 = 0.0f; __m256 corr = _mm256_setzero_ps();
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + 18 * (size_t) b;
        const float dw = h2f(blk);
        __m256i w[4];
        unpack64(blk + 2, w);
        if constexpr (NT == 1) {
            const q8g & q0 = a[0][2 * b], & q1 = a[0][2 * b + 1];
            const float s0 = dw * q0.d, s1 = dw * q1.d;
            acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(s0), _mm256_cvtepi32_ps(dot16(w[0], w[1], q0.q)), acc[0]);
            acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(s1), _mm256_cvtepi32_ps(dot16(w[2], w[3], q1.q)), acc[0]);
            corr1 += s0 * (float) q0.s + s1 * (float) q1.s;
        } else {
            // per row t the plain order: acc += s0 . block 2b, acc += s1 . block 2b+1, corr += fma(s0, S0, s1 * S1)
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[t][2 * b].d), _mm256_cvtepi32_ps(dot16(w[0], w[1], a[t][2 * b].q)), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[t][2 * b + 1].d), _mm256_cvtepi32_ps(dot16(w[2], w[3], a[t][2 * b + 1].q)), acc[t]);
            }
            const __m256 dwv = _mm256_set1_ps(dw);
            const __m256 s0 = _mm256_mul_ps(dwv, _mm256_load_ps(adT + 16 * (size_t) b)), s1 = _mm256_mul_ps(dwv, _mm256_load_ps(adT + 16 * (size_t) b + 8));
            corr = _mm256_add_ps(corr, _mm256_fmadd_ps(s0, _mm256_load_ps(asT + 16 * (size_t) b), _mm256_mul_ps(s1, _mm256_load_ps(asT + 16 * (size_t) b + 8))));
        }
    }
    if constexpr (NT == 1) out[0] = hsum8(acc[0]) - corr1;
    else finish_rows<NT>(acc, corr, out);
}

// ---- the 3-bit Flash-Next file's types (packed layouts: src/fast/matvec_iq2r.cu, matvec_pack_body.inc)
// 32 signed int8 values (grid bytes w, sign bit e of sg = element e negative) -> times the odd scale factor m as int16
// (values 0..15 / 16..31); |grid| <= 62 and m <= 31: exact int16
inline void signed_scaled(__m256i w, uint32_t sg, int m_lo, int m_hi, __m256i & wlo, __m256i & whi) {
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    const __m256i mask2 = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    __m256i sm = _mm256_shuffle_epi8(_mm256_set1_epi32((int) sg), mask1);
    sm = _mm256_cmpeq_epi8(_mm256_and_si256(sm, mask2), mask2);
    w = _mm256_sub_epi8(_mm256_xor_si256(w, sm), sm);
    wlo = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)), _mm256_set1_epi16((short) m_lo));
    whi = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1)), _mm256_set1_epi16((short) m_hi));
}
inline uint32_t ksign4(uint32_t aux) {   // four 7-bit sign indices (bits 0..27) -> 32 sign bits (ksigns_iq2xs)
    return (uint32_t) ksigns_iq2xs[aux & 127] | ((uint32_t) ksigns_iq2xs[(aux >> 7) & 127] << 8) |
           ((uint32_t) ksigns_iq2xs[(aux >> 14) & 127] << 16) | ((uint32_t) ksigns_iq2xs[(aux >> 21) & 127] << 24);
}

// iq2xxsr (IQ2_XXS): [group plane: 4 grid bytes + aux32 (4 x 7-bit sign idx | scale << 28) per group][d plane 2 B per sb]
// value = d * (0.5 + scale) * 0.25 * grid * sign = d * 0.125 * (2 scale + 1) * grid * sign
template <int NT>
void dot_iq2xxsr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * dp = row + 64 * (size_t) nb;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = 0.125f * h2f(dp + 2 * sb);
        for (int g = 0; g < 8; ++g) {
            const uint8_t * gp = row + 8 * (size_t) (8 * sb + g);
            uint32_t aux; std::memcpy(&aux, gp + 4, 4);
            const __m256i w = _mm256_set_epi64x((long long) iq2xxs_grid[gp[3]], (long long) iq2xxs_grid[gp[2]], (long long) iq2xxs_grid[gp[1]], (long long) iq2xxs_grid[gp[0]]);
            const int m = 2 * (int) (aux >> 28) + 1;
            __m256i wlo, whi; signed_scaled(w, ksign4(aux), m, m, wlo, whi);
            grp_rows<NT>(acc, wlo, whi, a, 8 * sb + g, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// iq2xsr (IQ2_XS): [group plane: 4 x u16 (grid idx 9 bits | sign idx << 9)][scales plane 8 B per sb][d plane]
// chunks 0, 1 take the low scale nibble, 2, 3 the high one
template <int NT>
void dot_iq2xsr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * scp = row + 64 * (size_t) nb, * dp = row + 72 * (size_t) nb;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = 0.125f * h2f(dp + 2 * sb);
        for (int g = 0; g < 8; ++g) {
            const uint8_t * gp = row + 8 * (size_t) (8 * sb + g);
            uint16_t q[4]; std::memcpy(q, gp, 8);
            const __m256i w = _mm256_set_epi64x((long long) iq2xs_grid[q[3] & 511], (long long) iq2xs_grid[q[2] & 511],
                                                (long long) iq2xs_grid[q[1] & 511], (long long) iq2xs_grid[q[0] & 511]);
            const uint32_t sg = (uint32_t) ksigns_iq2xs[q[0] >> 9] | ((uint32_t) ksigns_iq2xs[q[1] >> 9] << 8) |
                                ((uint32_t) ksigns_iq2xs[q[2] >> 9] << 16) | ((uint32_t) ksigns_iq2xs[q[3] >> 9] << 24);
            const int sc = scp[8 * sb + g];
            __m256i wlo, whi; signed_scaled(w, sg, 2 * (sc & 15) + 1, 2 * (sc >> 4) + 1, wlo, whi);
            grp_rows<NT>(acc, wlo, whi, a, 8 * sb + g, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// iq3xxsr (IQ3_XXS): [qs plane 8 B per group (grid idx of 8 entries of 4 values)][aux32 plane 4 B per group][d plane 2 B per sb]
// value = d * (0.5 + (aux >> 28)) * 0.5 * grid * sign = d * 0.25 * (2 scale + 1) * grid * sign (grid bytes <= 62)
template <int NT>
void dot_iq3xxsr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * ssp = row + 64 * (size_t) nb, * dp = row + 96 * (size_t) nb;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = 0.25f * h2f(dp + 2 * sb);
        for (int g = 0; g < 8; ++g) {
            const int tg = 8 * sb + g;
            const uint8_t * q = row + 8 * (size_t) tg;
            uint32_t aux; std::memcpy(&aux, ssp + 4 * (size_t) tg, 4);
            const __m256i w = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                                               (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
            const int m = 2 * (int) (aux >> 28) + 1;
            __m256i wlo, whi; signed_scaled(w, ksign4(aux), m, m, wlo, whi);
            grp_rows<NT>(acc, wlo, whi, a, tg, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// iq3sr (IQ3_S): [qs 8 B per group][signs 4 B per group][qh 1 B per group][scales 4 B per sb][d 2 B per sb]
// grid idx of entry m = qs[m] | (qh bit m) << 8; value = d * (1 + 2 * scale nibble (g & 1)) * grid * sign (grid <= 15)
template <int NT>
void dot_iq3sr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * sgp = row + 64 * (size_t) nb, * qhp = row + 96 * (size_t) nb, * scp = row + 104 * (size_t) nb, * dp = row + 108 * (size_t) nb;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = h2f(dp + 2 * sb);
        for (int g = 0; g < 8; ++g) {
            const int tg = 8 * sb + g;
            const uint8_t * q = row + 8 * (size_t) tg;
            const int qh = qhp[tg];
            auto gi = [&](int m) { return (int) iq3s_grid[q[m] | ((qh >> m) & 1) << 8]; };
            const __m256i w = _mm256_set_epi32(gi(7), gi(6), gi(5), gi(4), gi(3), gi(2), gi(1), gi(0));
            uint32_t sg; std::memcpy(&sg, sgp + 4 * (size_t) tg, 4);
            const int sc = (scp[4 * sb + (g >> 1)] >> (4 * (g & 1))) & 15;
            const int m = 2 * sc + 1;
            __m256i wlo, whi; signed_scaled(w, sg, m, m, wlo, whi);
            grp_rows<NT>(acc, wlo, whi, a, tg, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// iq4nl (IQ4_NL, raw GGUF): 18-byte blocks of 32 values, f16 d + 16 bytes (Q4_0 nibble order), value = d * kvalues_iq4nl[q]
template <int NT>
void dot_iq4nl(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 32;
    const __m128i kv = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row + 18 * (size_t) b;
        const float dw = h2f(blk);
        const __m128i raw = _mm_loadu_si128((const __m128i *) (blk + 2));
        const __m256i wlo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(kv, _mm_and_si128(raw, m4)));
        const __m256i whi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(raw, 4), m4)));
        grp_rows<NT>(acc, wlo, whi, a, b, dw);
    }
    finish_rows<NT>(acc, out);
}

// IQ4_XS: eight groups of 32 values per raw superblock. The 6-bit scale
// is biased by 32. Apply it in float after the unscaled integer dot.
template <int NT>
void dot_iq4xs(const uint8_t * row, int n_in, const q8g * const * a, float * out) {
    static_assert(sizeof(block_iq4_xs) == 136, "IQ4_XS block layout");
    const __m128i kv = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < n_in / 256; ++b) {
        const uint8_t * blk = row + sizeof(block_iq4_xs) * b;
        const float d = h2f(blk);
        const int high = blk[2] | (blk[3] << 8);
        for (int g = 0; g < 8; ++g) {
            const int low = (blk[4 + g/2] >> (4 * (g & 1))) & 15;
            const int scale = (low | (((high >> (2*g)) & 3) << 4)) - 32;
            const __m128i raw = _mm_loadu_si128((const __m128i *) (blk + 8 + 16*g));
            const __m256i wlo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(kv, _mm_and_si128(raw, m4)));
            const __m256i whi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(raw, 4), m4)));
            grp_rows<NT>(acc, wlo, whi, a, 8*b + g, d * scale);
        }
    }
    finish_rows<NT>(acc, out);
}

// q8r (Q8_0 repacked, fast::LAYOUT_Q8R / q8r_convert in src/fast/matvec.cu): [qs plane 32 B x nb]
// [d plane 2 B x nb], value = q * d (q int8). The int8 codes widen to int16 (|q a| <= 128 * 32767: the pair sums are
// exact int32), so the numerics are the int16 per-32 ones of the other layouts.
template <int NT>
void dot_q8r(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float *, float * out) {
    const int nb = n_in / 32;
    const uint8_t * dp = row + 32 * (size_t) nb;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i raw = _mm256_loadu_si256((const __m256i *) (row + 32 * (size_t) b));
        const __m256i wlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(raw));     // values 0..15
        const __m256i whi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(raw, 1)); // 16..31
        grp_rows<NT>(acc, wlo, whi, a, b, h2f(dp + 2 * b));
    }
    finish_rows<NT>(acc, out);
}

// ---- Qwen4-35B-A3B UD-Q6_K experts (src/fast/matvec_pack_body.inc: q6r_convert + q6r2_permute
// [+ q6r3_convert], q5kr_convert). The high bits of a group sit at layout-specific bit positions; one vpshufb brings
// value v's byte to byte lane v, a per-lane mask tests its bit (vpcmpeqb), so q6r2 / q6r3 / q5kr share one decode and
// differ only in three 32-byte tables. Codes are exact integers, numerics as the other layouts (int16 per-32 activations).
struct hbtab { uint8_t idx[32], ma[32], mb[32]; };   // byte of value v (within its 128-bit lane), bit masks
// q6r2: hi2 of value v at bits 2v of the group's 8 qh bytes (u64). q6r3: two u32, HA (values 0..15) and HB (16..31,
// u = v - 16), hi2 of u = 4k + j at bit 16 (j >> 1) + 2 (2k + (j & 1)) (q6r3_pos). q5kr: one u32 H per group, the high
// bit of value v at bit q5kr_pos(v) (v < 16: j 0, 1, 2, 3 -> k, 4 + k, 16 + k, 20 + k; v >= 16: + 8)
constexpr hbtab make_hbtab(int kind) {   // 0 q6r2, 1 q6r3, 2 q5kr
    hbtab t{};
    for (int v = 0; v < 32; ++v) {
        int pos = 0;
        const int u = v & 15, k = u >> 2, j = u & 3;
        if (kind == 0) pos = 2 * v;
        else if (kind == 1) pos = 32 * (v >> 4) + 16 * (j >> 1) + 2 * (2 * k + (j & 1));
        else pos = (v < 16 ? (j == 0 ? 0 : j == 1 ? 4 : j == 2 ? 16 : 20) : (j == 0 ? 8 : j == 1 ? 12 : j == 2 ? 24 : 28)) + k;
        t.idx[v] = (uint8_t) (pos >> 3);
        t.ma[v] = (uint8_t) (1 << (pos & 7));
        t.mb[v] = (uint8_t) (kind == 2 ? 0 : 2 << (pos & 7));
    }
    return t;
}
alignas(32) constexpr hbtab hb_q6r2 = make_hbtab(0);
alignas(32) constexpr hbtab hb_q6r3 = make_hbtab(1);
alignas(32) constexpr hbtab hb_q5kr = make_hbtab(2);
inline __m256i ld32(const uint8_t * p) { return _mm256_loadu_si256((const __m256i *) p); }
// 16 bytes in Q4_0 nibble order -> 32 bytes in value order (low lane values 0..15, high lane 16..31)
inline __m256i nib_bytes(const uint8_t * p, __m256i m4) {
    const __m128i raw = _mm_loadu_si128((const __m128i *) p);
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
}
inline __m256i bit_to(__m256i hb, __m256i m, __m256i val) {   // per byte: (hb & m) ? val : 0
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, m), m), val);
}

// q6r2 / q6r3 (Q6_K): [ql plane 16 B per group, Q4_0 nibble order][qh plane 8 B per group][scales 16 B per sb, int8,
// one per 16 values][d 2 B per sb]. value = d * sc * (q - 32), q = low4 | hi2 << 4. sc * (q - 32) is an exact int16
// (|.| <= 128 * 32), so the 16-value scales go into the codes (vpmullw) and the group scale is d alone; the vpmaddwd
// lane sums stay below 2^31 (4 * 4096 * 32767)
template <int NT, bool R3>
void dot_q6r(const uint8_t * row, int n_in, const q8g * const * a, const float *, const float *, float * out) {
    const int nb = n_in / 256;
    const uint8_t * qhp = row + 128 * (size_t) nb, * scp = row + 192 * (size_t) nb, * dp = row + 208 * (size_t) nb;
    const hbtab & tb = R3 ? hb_q6r3 : hb_q6r2;
    const __m256i idx = ld32(tb.idx), ma = ld32(tb.ma), mb = ld32(tb.mb);
    const __m256i m4 = _mm256_set1_epi8(0x0F), c16 = _mm256_set1_epi8(16), c32 = _mm256_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const float d = h2f(dp + 2 * sb);
        const int8_t * sc = (const int8_t *) (scp + 16 * (size_t) sb);
        for (int g = 0; g < 8; ++g) {
            const int gi = 8 * sb + g;
            uint64_t h; std::memcpy(&h, qhp + 8 * (size_t) gi, 8);
            const __m256i hb = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long) h), idx);
            const __m256i q = _mm256_sub_epi8(_mm256_or_si256(nib_bytes(row + 16 * (size_t) gi, m4),
                                                              _mm256_or_si256(bit_to(hb, ma, c16), bit_to(hb, mb, c32))), c32);
            const __m256i wlo = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), _mm256_set1_epi16((short) sc[2 * g]));
            const __m256i whi = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1)), _mm256_set1_epi16((short) sc[2 * g + 1]));
            grp_rows<NT>(acc, wlo, whi, a, gi, d);
        }
    }
    finish_rows<NT>(acc, out);
}

// q5kr (Q5_K): [qs plane as q4kr][qh plane: u32 H per group][header plane as q4kr: d, dmin, scales[12] per sb]
// value = d * sc[g] * q - dmin * m[g], q = low4 | high bit << 4 (0..31); the min term as in dot_q4kr
template <int NT>
void dot_q5kr(const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float * asT, float * out) {
    const int nb = n_in / 256;
    const uint8_t * qhp = row + 128 * (size_t) nb, * hp = row + 160 * (size_t) nb;
    const __m256i idx = ld32(hb_q5kr.idx), ma = ld32(hb_q5kr.ma);
    const __m256i m4 = _mm256_set1_epi8(0x0F), c16 = _mm256_set1_epi8(16);
    __m256 acc[NT]; float corr1 = 0.0f; __m256 corr = _mm256_setzero_ps();
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        const uint8_t * q = h + 4;
        uint8_t sc[8], m[8];
        for (int j = 0; j < 4; ++j) { sc[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) { sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
        for (int g = 0; g < 8; ++g) {
            const int gi = 8 * sb + g;
            uint32_t H; std::memcpy(&H, qhp + 4 * (size_t) gi, 4);
            const __m256i hb = _mm256_shuffle_epi8(_mm256_set1_epi32((int) H), idx);
            const __m256i w = _mm256_or_si256(nib_bytes(row + 16 * (size_t) gi, m4), bit_to(hb, ma, c16));
            const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(w)), hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(w, 1));
            const float ds = d * sc[g], dm = dmin * m[g];
            grp_rows<NT>(acc, lo, hi, a, gi, ds);
            if constexpr (NT == 1) {
                const q8g & aq = a[0][gi];
                corr1 += dm * aq.d * (float) aq.s;
            } else {
                corr = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(dm), _mm256_load_ps(adT + 8 * (size_t) gi)), _mm256_load_ps(asT + 8 * (size_t) gi), corr);
            }
        }
    }
    if constexpr (NT == 1) out[0] = hsum8(acc[0]) - corr1;
    else finish_rows<NT>(acc, corr, out);
}

#if defined(_MSC_VER)
#define FNCPU_INLINE __forceinline
#else
#define FNCPU_INLINE inline __attribute__((always_inline))
#endif
template <int NT>
FNCPU_INLINE void dot_any(int lay, const uint8_t * row, int n_in, const q8g * const * a, const float * adT, const float * asT, float * out) {
    switch (lay) {
        case FNCPU_Q4R:   dot_q4r<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_Q4KR:  dot_q4kr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ2SR: dot_iq2sr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ2XXSR: dot_iq2xxsr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ2XSR:  dot_iq2xsr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ3XXSR: dot_iq3xxsr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ3SR:   dot_iq3sr<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ4NL:   dot_iq4nl<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_IQ4XS:   dot_iq4xs<NT>(row, n_in, a, out); break;
        case FNCPU_Q8R:     dot_q8r<NT>(row, n_in, a, adT, asT, out); break;
        case FNCPU_Q6R2:    dot_q6r<NT, false>(row, n_in, a, adT, asT, out); break;
        case FNCPU_Q6R3:    dot_q6r<NT, true>(row, n_in, a, adT, asT, out); break;
        case FNCPU_Q5KR:    dot_q5kr<NT>(row, n_in, a, adT, asT, out); break;
        default:          dot_q20<NT>(row, n_in, a, adT, asT, out); break;
    }
}
// rows [r0, r1) of a weight (row stride rb) against nt activations; out[t][r] = out_base[t] + r.
// q4kr / q20 with nt > 1: the activation scales of each pass of up to 8 rows, transposed (adT / asT: 8 lanes per group,
// unused lanes 0), built once per thread for a given activation set and reused while the next call has the same one:
// same job (job, a process-wide id taken by submit: the activation buffers are reused from job to job) and the same
// activation row pointers
inline bool needs_t(int lay) { return lay == FNCPU_Q4KR || lay == FNCPU_Q20 || lay == FNCPU_Q5KR; }
struct tcache {
    std::vector<float> buf;          // [pass][adT ng x 8 | asT ng x 8], 32-byte aligned from base()
    std::vector<const void *> key;   // the activation row pointers it was built from
    uint64_t job = 0;                // ... and the job id
    int ng = -1;
    float * base() { return (float *) (((uintptr_t) buf.data() + 31) & ~(uintptr_t) 31); }
};
const float * act_t(const q8g * const * a, int nt, int ng, uint64_t job) {
    thread_local tcache c;
    const size_t per = (size_t) 16 * ng;
    const int npass = (nt + 7) / 8;
    bool same = c.job == job && c.ng == ng && (int) c.key.size() == nt;
    for (int t = 0; same && t < nt; ++t) same = c.key[t] == (const void *) a[t];
    if (same) return c.base();
    if (c.buf.size() < per * npass + 8) c.buf.resize(per * npass + 8);
    c.key.assign(a, a + nt);   // (const q8g *) -> const void *
    c.ng = ng; c.job = job;
    for (int p = 0; p < npass; ++p) {
        float * adT = c.base() + per * p, * asT = adT + 8 * (size_t) ng;
        const int k = std::min(8, nt - 8 * p);
        for (int gi = 0; gi < ng; ++gi)
            for (int t = 0; t < 8; ++t) {
                adT[8 * (size_t) gi + t] = t < k ? a[8 * p + t][gi].d : 0.0f;
                asT[8 * (size_t) gi + t] = t < k ? (float) a[8 * p + t][gi].s : 0.0f;
            }
    }
    return c.base();
}
void dot_rows(int lay, const uint8_t * w, size_t rb, int n_in, int r0, int r1, const q8g * const * a, int nt, float * const * outp, int pf, uint64_t job) {
    float res[8];
    if (nt == 1) {   // one activation row (most decode jobs): the plain loop
        for (int r = r0; r < r1; ++r) {
            const uint8_t * row = w + (size_t) r * rb;
            if (pf > 0) for (size_t o = 0; o < rb; o += 64) _mm_prefetch((const char *) (row + pf + o), _MM_HINT_T0);
            dot_any<1>(lay, row, n_in, a, nullptr, nullptr, res);
            outp[0][r] = res[0];
        }
        return;
    }
    const int ng = n_in / 32;
    const size_t per = (size_t) 16 * ng;
    const float * tb = needs_t(lay) ? act_t(a, nt, ng, job) : nullptr;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = w + (size_t) r * rb;
        if (pf > 0) for (size_t o = 0; o < rb; o += 64) _mm_prefetch((const char *) (row + pf + o), _MM_HINT_T0);   // P100E_FN_CPU_PF
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = std::min(8, nt - t0);
            const float * adT = tb ? tb + per * (t0 / 8) : nullptr, * asT = tb ? adT + 8 * (size_t) ng : nullptr;
            switch (k) {
                case 1: dot_any<1>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 2: dot_any<2>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 3: dot_any<3>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 4: dot_any<4>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 5: dot_any<5>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 6: dot_any<6>(lay, row, n_in, a + t0, adT, asT, res); break;
                case 7: dot_any<7>(lay, row, n_in, a + t0, adT, asT, res); break;
                default: dot_any<8>(lay, row, n_in, a + t0, adT, asT, res); break;
            }
            for (int t = 0; t < k; ++t) outp[t0 + t][r] = res[t];
        }
    }
}

// ---- int8 activation path (P100E_FN_CPU_Q8): ggml-cpu style 32-wide u8 x s8 dot products
using q8b = fn_cpu_q8b;
using q8k = fn_cpu_q8k;

// 32 f32 -> int8 codes, scale amax / 127, code sum (round to nearest even, as quant32)
inline void quant32_8(const float * x, q8b & o) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int s = 0;
    for (int i = 0; i < 32; ++i) { const int q = (int) std::nearbyint(x[i] * id); o.q[i] = (int8_t) q; s += q; }
    o.d = amax / 127.0f; o.s = s;
}
// 256 f32 -> int8 codes with one scale (Q8_K style), code sums per 32
inline void quant256_8(const float * x, q8k & o) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int g = 0; g < 8; ++g) {
        int s = 0;
        for (int i = 32 * g; i < 32 * g + 32; ++i) { const int q = (int) std::nearbyint(x[i] * id); o.q[i] = (int8_t) q; s += q; }
        o.s[g] = s;
    }
    o.d = amax / 127.0f;
}
// 16 bytes in Q4_0 nibble order -> 32 unsigned codes in value order (low lane values 0..15, high lane 16..31)
inline __m256i nib256(const uint8_t * p) {
    const __m128i raw = _mm_loadu_si128((const __m128i *) p);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4), _mm_and_si128(raw, m4));
}
// 32 u8 codes x 32 s8 activations -> 8 int32 lane sums (|pair sum| <= 2 * 15 * 127: no vpmaddubsw saturation)
inline __m256i dot8(__m256i w, const int8_t * a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_loadu_si256((const __m256i *) a)), _mm256_set1_epi16(1));
}
inline void pf_row(const uint8_t * p, size_t rb, int pf) {
    if (pf <= 0) return;
    for (size_t o = 0; o < rb; o += 64) _mm_prefetch((const char *) (p + pf + o), _MM_HINT_T0);
}

template <int NT>
void dot8_q4r(const uint8_t * row, int n_in, const q8b * const * a, float * out) {
    const int nb = n_in / 32;
    const uint8_t * dp = row + 16 * (size_t) nb;
    __m256 acc[NT]; float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const __m256i w = nib256(row + 16 * (size_t) b);
        const float dw = h2f(dp + 2 * b);
        for (int t = 0; t < NT; ++t) {
            const q8b & q = a[t][b];
            const float s = dw * q.d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(dot8(w, q.q)), acc[t]);
            corr[t] += s * (float) (8 * q.s);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]) - corr[t];
}

// the 12 packed 6-bit scale / min bytes -> sc[8], m[8] (ggml's 32-bit mask form of the definition in dot_q4kr)
inline void q4k_scales(const uint8_t * h, uint8_t sc[8], uint8_t m[8]) {
    uint32_t u[4];
    std::memcpy(u, h + 4, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    const uint32_t mlo = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = mlo;
    u[0] &= k1;
    std::memcpy(sc, u, 8); std::memcpy(m, u + 2, 8);
}

// Q8=1: per-32 activation scales
template <int NT>
void dot8_q4kr(const uint8_t * row, int n_in, const q8b * const * a, float * out) {
    const int nb = n_in / 256;
    const uint8_t * hp = row + 128 * (size_t) nb;
    __m256 acc[NT]; float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        uint8_t sc[8], m[8]; q4k_scales(h, sc, m);
        for (int g = 0; g < 8; ++g) {
            const __m256i w = nib256(row + 16 * (size_t) (8 * sb + g));
            const float ds = d * sc[g], dm = dmin * m[g];
            for (int t = 0; t < NT; ++t) {
                const q8b & aq = a[t][8 * sb + g];
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds * aq.d), _mm256_cvtepi32_ps(dot8(w, aq.q)), acc[t]);
                corr[t] += dm * aq.d * (float) aq.s;
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]) - corr[t];
}

// Q8=2: one activation scale per 256: sub-block sums times the 6-bit scales stay int32, one FMA per super-block
template <int NT>
void dot8k_q4kr(const uint8_t * row, int n_in, const q8k * const * a, float * out) {
    const int nb = n_in / 256;
    const uint8_t * hp = row + 128 * (size_t) nb;
    __m256 acc[NT]; float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        uint8_t sc[8], m[8]; q4k_scales(h, sc, m);
        __m256i is[NT];
        for (int t = 0; t < NT; ++t) is[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; ++g) {
            const __m256i w = nib256(row + 16 * (size_t) (8 * sb + g));
            const __m256i scv = _mm256_set1_epi16((short) sc[g]);
            for (int t = 0; t < NT; ++t) {
                const __m256i p = _mm256_maddubs_epi16(w, _mm256_loadu_si256((const __m256i *) (a[t][sb].q + 32 * g)));
                is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(p, scv));   // |lane| <= 8 * 2 * 3810 * 63 < 2^31
            }
        }
        for (int t = 0; t < NT; ++t) {
            const q8k & aq = a[t][sb];
            int ms = 0;
            for (int g = 0; g < 8; ++g) ms += (int) m[g] * aq.s[g];
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * aq.d), _mm256_cvtepi32_ps(is[t]), acc[t]);
            corr[t] += dmin * aq.d * (float) ms;
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]) - corr[t];
}

// K16=1: int16 activations with one scale per 256; the sub-scales multiply the int16 weight codes (q * sc <= 945), the
// 8 sub-block dot products sum in int32 (|lane| <= 8 * 2 * 2 * 945 * 32767 < 2^31), one FMA per super-block
using q16k = fn_cpu_q16k;
inline void quant256_16(const float * x, q16k & o) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float id = amax > 0.0f ? 32767.0f / amax : 0.0f;
    for (int g = 0; g < 8; ++g) {
        int s = 0;
        for (int i = 32 * g; i < 32 * g + 32; ++i) { const int q = (int) std::nearbyint(x[i] * id); o.q[i] = (int16_t) q; s += q; }
        o.s[g] = s;
    }
    o.d = amax / 32767.0f;
}
template <int NT>
void dot16k_q4kr(const uint8_t * row, int n_in, const q16k * const * a, float * out) {
    const int nb = n_in / 256;
    const uint8_t * hp = row + 128 * (size_t) nb;
    __m256 acc[NT]; float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        uint8_t sc[8], m[8]; q4k_scales(h, sc, m);
        __m256i is[NT];
        for (int t = 0; t < NT; ++t) is[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; ++g) {
            __m256i lo, hi; nib32(row + 16 * (size_t) (8 * sb + g), lo, hi);
            const __m256i scv = _mm256_set1_epi16((short) sc[g]);
            lo = _mm256_mullo_epi16(lo, scv); hi = _mm256_mullo_epi16(hi, scv);
            for (int t = 0; t < NT; ++t) is[t] = _mm256_add_epi32(is[t], dot16(lo, hi, a[t][sb].q + 32 * g));
        }
        for (int t = 0; t < NT; ++t) {
            const q16k & aq = a[t][sb];
            int ms = 0;
            for (int g = 0; g < 8; ++g) ms += (int) m[g] * aq.s[g];
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * aq.d), _mm256_cvtepi32_ps(is[t]), acc[t]);
            corr[t] += dmin * aq.d * (float) ms;
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]) - corr[t];
}

// int8 rows [r0, r1): q4r / q4kr with q8b activations, or q4kr with q8k / q16k activations
template <typename A, int NT>
inline void dot8_any(int lay, const uint8_t * row, int n_in, const A * const * a, float * out) {
    if constexpr (std::is_same<A, q8k>::value) { (void) lay; dot8k_q4kr<NT>(row, n_in, a, out); }
    else if constexpr (std::is_same<A, q16k>::value) { (void) lay; dot16k_q4kr<NT>(row, n_in, a, out); }
    else if (lay == FNCPU_Q4KR) dot8_q4kr<NT>(row, n_in, a, out);
    else dot8_q4r<NT>(row, n_in, a, out);
}
template <typename A>
void dot8_rows(int lay, const uint8_t * w, size_t rb, int n_in, int r0, int r1, const A * const * a, int nt, float * const * outp, int pf) {
    float res[4];
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = w + (size_t) r * rb;
        pf_row(row, rb, pf);
        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = std::min(4, nt - t0);
            switch (k) {
                case 1: dot8_any<A, 1>(lay, row, n_in, a + t0, res); break;
                case 2: dot8_any<A, 2>(lay, row, n_in, a + t0, res); break;
                case 3: dot8_any<A, 3>(lay, row, n_in, a + t0, res); break;
                default: dot8_any<A, 4>(lay, row, n_in, a + t0, res); break;
            }
            for (int t = 0; t < k; ++t) outp[t0 + t][r] = res[t];
        }
    }
}

// ---- FAST=1: the int16 per-32 numerics of the default path (same integer block sums), but the
// float work batched over 8 blocks. Per block and token: two vpmaddwd + one add (int32 lanes); 8 blocks' lane vectors
// fold into one vector of 8 block sums (vphaddd x6, vperm2i128 x2, add), then one cvt + one FMA against the 8 scale
// products (weight scale x activation scale, as a vector). Q4_0 codes are made signed (q - 8) once per row, so no
// correction term; Q4_K sub-scales are folded into the int16 codes (q * sc <= 945, exact), its min term is one FMA
// per super-block against the activation's per-block d * sum(codes).
// Activations: struct a16v per token row = codes [n] int16 (value order), d [n/32] f32, ds [n/32] f32 (= d * code sum).
struct a16v { const int16_t * q; const float * d; const float * ds; };

// 8 vectors of 8 int32 lanes -> one vector of the 8 vectors' lane sums, in order
inline __m256i fold8(const __m256i v[8]) {
    const __m256i h0 = _mm256_hadd_epi32(v[0], v[1]), h1 = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i h2 = _mm256_hadd_epi32(v[4], v[5]), h3 = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i X = _mm256_hadd_epi32(h0, h1), Y = _mm256_hadd_epi32(h2, h3);
    return _mm256_add_epi32(_mm256_permute2x128_si256(X, Y, 0x20), _mm256_permute2x128_si256(X, Y, 0x31));
}
// int16 codes of 32 values from a Q4_0-order nibble block: lo = values 0..15, hi = 16..31, unsigned
inline void nib32u(const uint8_t * p, __m256i & lo, __m256i & hi) { nib32(p, lo, hi); }

// q4r (Q4_0) rows, n_in % 32 == 0; blocks in chunks of 8 (a short last chunk adds zero vectors)
template <int NT>
void fast_q4r(const uint8_t * row, int n_in, const a16v * a, float * out) {
    const int nb = n_in / 32;
    const uint8_t * dp = row + 16 * (size_t) nb;
    const __m256i eight = _mm256_set1_epi16(8);
    alignas(32) __m256i w[16];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int nc = std::min(8, nb - b0);
        __m256 dw;
        if (nc == 8) dw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dp + 2 * b0)));
        else { alignas(16) uint16_t tmp[8] = {}; std::memcpy(tmp, dp + 2 * b0, 2 * (size_t) nc); dw = _mm256_cvtph_ps(_mm_load_si128((const __m128i *) tmp)); }
        if constexpr (NT == 1) {   // one row: no weight buffer
            if (nc == 8) {
                const int16_t * q = a[0].q + 32 * (size_t) b0;
                __m256i v[8];
                for (int k = 0; k < 8; ++k) {
                    __m256i lo, hi; nib32u(row + 16 * (size_t) (b0 + k), lo, hi);
                    v[k] = _mm256_add_epi32(_mm256_madd_epi16(_mm256_sub_epi16(lo, eight), _mm256_loadu_si256((const __m256i *) (q + 32 * k))),
                                            _mm256_madd_epi16(_mm256_sub_epi16(hi, eight), _mm256_loadu_si256((const __m256i *) (q + 32 * k + 16))));
                }
                acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(fold8(v)), _mm256_mul_ps(dw, _mm256_loadu_ps(a[0].d + b0)), acc[0]);
                continue;
            }
        }
        for (int k = 0; k < nc; ++k) {
            __m256i lo, hi; nib32u(row + 16 * (size_t) (b0 + k), lo, hi);
            w[2 * k] = _mm256_sub_epi16(lo, eight); w[2 * k + 1] = _mm256_sub_epi16(hi, eight);
        }
        for (int t = 0; t < NT; ++t) {
            const int16_t * q = a[t].q + 32 * (size_t) b0;
            __m256i v[8];
            for (int k = 0; k < 8; ++k)
                v[k] = k < nc ? _mm256_add_epi32(_mm256_madd_epi16(w[2 * k], _mm256_loadu_si256((const __m256i *) (q + 32 * k))),
                                                 _mm256_madd_epi16(w[2 * k + 1], _mm256_loadu_si256((const __m256i *) (q + 32 * k + 16))))
                              : _mm256_setzero_si256();
            __m256 ad;
            if (nc == 8) ad = _mm256_loadu_ps(a[t].d + b0);
            else { alignas(32) float tmp[8] = {}; std::memcpy(tmp, a[t].d + b0, 4 * (size_t) nc); ad = _mm256_load_ps(tmp); }
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(fold8(v)), _mm256_mul_ps(dw, ad), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

// q4kr (Q4_K) rows: per super-block, the 8 groups' codes x 6-bit scales (int16), block sums x (d x activation d),
// minus dmin x m[g] x (activation d x code sum)
template <int NT>
void fast_q4kr(const uint8_t * row, int n_in, const a16v * a, float * out) {
    const int nb = n_in / 256;
    const uint8_t * hp = row + 128 * (size_t) nb;
    alignas(32) __m256i w[16];
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t * h = hp + 16 * (size_t) sb;
        const float d = h2f(h), dmin = h2f(h + 2);
        alignas(8) uint8_t sc[8], m[8]; q4k_scales(h, sc, m);
        uint64_t m8; std::memcpy(&m8, m, 8);
        const __m256 mv = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) m8))));
        const __m256 dv = _mm256_set1_ps(d);
        if constexpr (NT == 1) {   // one row: no weight buffer
            const int16_t * q = a[0].q + 256 * (size_t) sb;
            __m256i v[8];
            for (int g = 0; g < 8; ++g) {
                __m256i lo, hi; nib32u(row + 16 * (size_t) (8 * sb + g), lo, hi);
                const __m256i scv = _mm256_set1_epi16((short) sc[g]);
                v[g] = _mm256_add_epi32(_mm256_madd_epi16(_mm256_mullo_epi16(lo, scv), _mm256_loadu_si256((const __m256i *) (q + 32 * g))),
                                        _mm256_madd_epi16(_mm256_mullo_epi16(hi, scv), _mm256_loadu_si256((const __m256i *) (q + 32 * g + 16))));
            }
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(fold8(v)), _mm256_mul_ps(dv, _mm256_loadu_ps(a[0].d + 8 * sb)), acc[0]);
            acc[0] = _mm256_fnmadd_ps(mv, _mm256_loadu_ps(a[0].ds + 8 * sb), acc[0]);
            continue;
        }
        for (int g = 0; g < 8; ++g) {
            __m256i lo, hi; nib32u(row + 16 * (size_t) (8 * sb + g), lo, hi);
            const __m256i scv = _mm256_set1_epi16((short) sc[g]);
            w[2 * g] = _mm256_mullo_epi16(lo, scv); w[2 * g + 1] = _mm256_mullo_epi16(hi, scv);
        }
        for (int t = 0; t < NT; ++t) {
            const int16_t * q = a[t].q + 256 * (size_t) sb;
            __m256i v[8];
            for (int g = 0; g < 8; ++g)
                v[g] = _mm256_add_epi32(_mm256_madd_epi16(w[2 * g], _mm256_loadu_si256((const __m256i *) (q + 32 * g))),
                                        _mm256_madd_epi16(w[2 * g + 1], _mm256_loadu_si256((const __m256i *) (q + 32 * g + 16))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(fold8(v)), _mm256_mul_ps(dv, _mm256_loadu_ps(a[t].d + 8 * sb)), acc[t]);
            acc[t] = _mm256_fnmadd_ps(mv, _mm256_loadu_ps(a[t].ds + 8 * sb), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(acc[t]);
}

template <int NT>
inline void fast_any(int lay, const uint8_t * row, int n_in, const a16v * a, float * out) {
    if (lay == FNCPU_Q4KR) fast_q4kr<NT>(row, n_in, a, out); else fast_q4r<NT>(row, n_in, a, out);
}
void fast_rows(int lay, const uint8_t * w, size_t rb, int n_in, int r0, int r1, const a16v * a, int nt, float * const * outp, int pf) {
    float res[8];
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = w + (size_t) r * rb;
        pf_row(row, rb, pf);
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = std::min(8, nt - t0);
            switch (k) {
                case 1: fast_any<1>(lay, row, n_in, a + t0, res); break;
                case 2: fast_any<2>(lay, row, n_in, a + t0, res); break;
                case 3: fast_any<3>(lay, row, n_in, a + t0, res); break;
                case 4: fast_any<4>(lay, row, n_in, a + t0, res); break;
                case 5: fast_any<5>(lay, row, n_in, a + t0, res); break;
                case 6: fast_any<6>(lay, row, n_in, a + t0, res); break;
                case 7: fast_any<7>(lay, row, n_in, a + t0, res); break;
                default: fast_any<8>(lay, row, n_in, a + t0, res); break;
            }
            for (int t = 0; t < k; ++t) outp[t0 + t][r] = res[t];
        }
    }
}
// n f32 -> SoA int16 codes + d + d * code sum per 32 (the numerics of quant32)
inline void quant_soa(const float * x, int n, int16_t * q, float * d, float * ds) {
    for (int g = 0; g < n / 32; ++g) {
        q8g o; quant32(x + 32 * g, o);
        std::memcpy(q + 32 * g, o.q, 64);
        d[g] = o.d; ds[g] = o.d * (float) o.s;
    }
}

int env_int(const char * n, int def) { const char * e = getenv(n); return e && *e ? atoi(e) : def; }

// logical processors to pin the workers to: the first of each physical core, the first core left to the host thread.
// smt (P100E_FN_CPU_SMT=1): then the second logical processor of each of those worker cores, in the same order
std::vector<int> worker_cpus(std::string & why, bool smt) {
    std::vector<int> cpus;
    std::vector<std::pair<int, int>> sib;   // (first, second logical processor) of a core
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            auto * info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
            if (info->Relationship == RelationProcessorCore && info->Processor.GroupMask[0].Group == 0) {
                const KAFFINITY m = info->Processor.GroupMask[0].Mask;
                int first = -1;
                for (int b = 0; b < 64; ++b) if (m & ((KAFFINITY) 1 << b)) { if (first < 0) { first = b; cpus.push_back(b); } else { sib.push_back({first, b}); break; } }
            }
            off += info->Size;
        }
        why = "GetLogicalProcessorInformationEx";
    }
#else
    cpu_set_t set; CPU_ZERO(&set);
    sched_getaffinity(0, sizeof(set), &set);
    std::map<std::pair<int, int>, int> seen;   // (package, core) -> its first logical processor
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        auto rd = [&](const char * f) { char p[128]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/%s", c, f); FILE * fp = fopen(p, "r"); int v = -1; if (fp) { if (fscanf(fp, "%d", &v) != 1) v = -1; fclose(fp); } return v; };
        const int core = rd("core_id"), pkg = rd("physical_package_id");
        if (core < 0) { cpus.push_back(c); continue; }
        auto it = seen.find({pkg, core});
        if (it == seen.end()) { seen[{pkg, core}] = c; cpus.push_back(c); }
        else if (it->second >= 0) { sib.push_back({it->second, c}); it->second = -1; }
    }
    why = "/sys topology";
#endif
    if (cpus.empty()) { const int n = (int) std::max(1u, std::thread::hardware_concurrency()); for (int i = 0; i < n; ++i) cpus.push_back(i); why = "no topology: every logical processor"; }
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(cpus.begin());   // the first core: the host thread's
    if (smt) {
        const size_t np = cpus.size();
        for (size_t i = 0; i < np; ++i)
            for (const auto & p : sib) if (p.first == cpus[i]) { cpus.push_back(p.second); break; }
    }
    if (cpus.size() > 32) cpus.resize(32);
    return cpus;
}

void pin_thread(std::thread & t, int cpu) {
#ifdef _WIN32
    GROUP_AFFINITY ga{};
    ga.Group = 0; ga.Mask = (KAFFINITY) 1 << cpu;
    SetThreadGroupAffinity((HANDLE) t.native_handle(), &ga, nullptr);
#else
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(t.native_handle(), sizeof(s), &s);
#endif
}

}  // namespace

bool fn_cpu_pool::cpu_ok() {
    int r[4];
#ifdef _WIN32
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, f16c = (r[2] >> 29) & 1, osx = (r[2] >> 27) & 1;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
#else
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
    const bool fma = (c >> 12) & 1, f16c = (c >> 29) & 1, osx = (c >> 27) & 1;
    __cpuid_count(7, 0, a, b, c, d);
    const bool avx2 = (b >> 5) & 1;
    (void) r;
#endif
    return fma && f16c && osx && avx2;
}

// q6r2 / q6r3 / q5kr as fast::pack_weight leaves them by default. P100E_Q6_REPACK=1 re-orders q6r3 rows in
// place to q6x and P100E_MV_Q5K_H16=2 q5kr rows to q5x (same layout id, other bytes): then those experts stay on the GPU
// path (a conservative test: the engine may still turn q6x off, e.g. with P100E_MV_VARIANT=-1)
static bool q6q5_ok(int lay) {
    static const bool q6x = [] { const char * e = getenv("P100E_Q6_REPACK"); return e && atoi(e) != 0; }();
    static const bool q5x = [] { const char * e = getenv("P100E_MV_Q5K_H16"); return e && atoi(e) == 2; }();
    return lay == FNCPU_Q6R2 || (lay == FNCPU_Q6R3 && !q6x) || (lay == FNCPU_Q5KR && !q5x);
}

bool fn_cpu_pool::supports(int lay_gu, int lay_d) {
    const bool gu = lay_gu == FNCPU_Q4KR || lay_gu == FNCPU_IQ2SR || lay_gu == FNCPU_Q4R ||
                    lay_gu == FNCPU_IQ2XXSR || lay_gu == FNCPU_IQ2XSR || lay_gu == FNCPU_IQ3XXSR || lay_gu == FNCPU_IQ3SR ||
                    lay_gu == FNCPU_Q8R ||
                    q6q5_ok(lay_gu);
    return (gu || lay_gu == FNCPU_IQ4XS) && (lay_d == FNCPU_Q4R || lay_d == FNCPU_Q20 ||
            lay_d == FNCPU_IQ4NL || lay_d == FNCPU_IQ4XS || lay_d == FNCPU_Q8R || q6q5_ok(lay_d));
}

// state word: generation << 32 | participants inside. Odd generation = a job is open.
static inline uint64_t pack_st(uint32_t g, uint32_t n) { return ((uint64_t) g << 32) | n; }

fn_cpu_pool::fn_cpu_pool(int workers) {
    std::string why;
    const bool smt = env_int("P100E_FN_CPU_SMT", 0) != 0;
    smt_ = smt;
    std::vector<int> cpus = worker_cpus(why, smt);
    q8_ = std::min(2, std::max(0, env_int("P100E_FN_CPU_Q8", 0)));
    pf_ = std::max(0, env_int("P100E_FN_CPU_PF", 0));
    k16_ = q8_ == 0 && env_int("P100E_FN_CPU_K16", 0) != 0;
    fast_ = q8_ == 0 && !k16_ && env_int("P100E_FN_CPU_FAST", 0) != 0;
    int n = env_int("P100E_FN_CPU_WORKERS", workers);
    const bool auto_n = n < 0;
    if (auto_n) n = (int) cpus.size();
    const bool pin = env_int("P100E_FN_CPU_PIN", 1) != 0;
    spin_us_ = std::max(0, env_int("P100E_FN_CPU_SPIN_US", 2000));
    pipe_ = env_int("P100E_FN_CPU_PIPE", 0) != 0;
    for (int k = 0; k < NPH; ++k) { next_[k] = 0; done_[k] = 0; }
    th_.reserve(n);
    std::string where;
    for (int i = 0; i < n; ++i) {
        th_.emplace_back([this, i] { worker(i); });
        if (pin && i < (int) cpus.size()) { pin_thread(th_.back(), cpus[i]); where += (where.empty() ? "" : ",") + std::to_string(cpus[i]); }
    }
    placement_ = std::to_string(n) + " workers" + (auto_n ? std::string(smt ? " (both logical processors of every physical core but the first, " : " (one per physical core but the first, ") + why + ")" : " (P100E_FN_CPU_WORKERS)") +
                 (where.empty() ? std::string(", not pinned") : ", pinned to logical processors " + where);
    if (pipe_) placement_ += ", pipelined scheduling (P100E_FN_CPU_PIPE)";
    if (q8_ || pf_ || k16_ || fast_) placement_ += ", int" + std::string(q8_ ? (q8_ == 2 ? "8 activations (Q8_K gate/up)" : "8 activations") : k16_ ? "16 activations (one scale per 256 for gate/up)" : fast_ ? "16 activations, batched-scale kernels (FAST)" : "16 activations") + ", prefetch " + std::to_string(pf_) + " B";
}

fn_cpu_pool::~fn_cpu_pool() {
    stop_ = true;
    { std::lock_guard<std::mutex> lk(mu_); }
    cv_.notify_all();
    for (auto & t : th_) t.join();
}

void fn_cpu_pool::set_mode(int q8, bool k16, bool fast, int pf, int spin_us) {
    if (active_) wait();
    if (spin_us >= 0) spin_us_ = spin_us;   // read by idle workers each spin round (an int; a stale read only delays)
    q8_ = std::min(2, std::max(0, q8));
    k16_ = q8_ == 0 && k16;
    fast_ = q8_ == 0 && !k16_ && fast;
    pf_ = std::max(0, pf);
}

void fn_cpu_pool::set_sched(bool pipe) {
    if (active_) wait();
    pipe_ = pipe;
}

bool fn_cpu_pool::use8(const fn_cpu_job & J) const {
    return q8_ && (J.lay_gu == FNCPU_Q4KR || (q8_ == 1 && J.lay_gu == FNCPU_Q4R)) && J.lay_d == FNCPU_Q4R;
}

void fn_cpu_pool::submit(const float * x, int T, int E, int F, const fn_cpu_job * jobs, int n_jobs) {
    if (active_) wait();
    t0_ = std::chrono::steady_clock::now();
    t_end_ns_.store(0, std::memory_order_relaxed);
    static std::atomic<uint64_t> next_job{0};
    job_id_ = next_job.fetch_add(1, std::memory_order_relaxed) + 1;   // never 0 (the empty cache's id)
    x_ = x; T_ = T; E_ = E; F_ = F; jobs_ = jobs; nj_ = n_jobs;
    const int ge = E / 32, gf = F / 32;
    if ((int) qx_.size() < T * ge) qx_.resize((size_t) T * ge);   // (int16 copy only used by int16 jobs; cheap)
    row0_.resize(n_jobs + 1);
    row0_[0] = 0;
    for (int j = 0; j < n_jobs; ++j) row0_[j + 1] = row0_[j] + jobs[j].n;
    const int rows = row0_[n_jobs];
    if ((int) (g_.size() / std::max(F, 1)) < rows) { g_.resize((size_t) rows * F); u_.resize((size_t) rows * F); }
    need16_ = false; need8_ = false;
    needk16_ = false; nx16_ = false; needfast_ = false;
    for (int j = 0; j < n_jobs; ++j) {   // need16_: int16 per-32 down activations; nx16_: the same for x
        const fn_cpu_job & J = jobs[j];
        if (usefast(J)) { needfast_ = true; continue; }
        (use8(J) ? need8_ : need16_) = true;
        needk16_ = needk16_ || usek16(J); nx16_ = nx16_ || (!use8(J) && !usek16(J));
    }
    if (needfast_) {
        if ((int) fxd_.size() < T * ge) { fxq_.resize((size_t) T * E); fxd_.resize((size_t) T * ge); fxds_.resize((size_t) T * ge); }
        if ((int) (fhd_.size() / std::max(gf, 1)) < rows) { fhq_.resize((size_t) rows * F); fhd_.resize((size_t) rows * gf); fhds_.resize((size_t) rows * gf); }
    }
    if (needk16_ && (int) qx16k_.size() < T * (E / 256)) qx16k_.resize((size_t) T * (E / 256));
    if (need16_ && (int) (qh_.size() / std::max(gf, 1)) < rows) qh_.resize((size_t) rows * gf);
    if (need8_) {
        if ((int) (qh8_.size() / std::max(gf, 1)) < rows) qh8_.resize((size_t) rows * gf);
        if (q8_ == 2) { if ((int) qxk_.size() < T * (E / 256)) qxk_.resize((size_t) T * (E / 256)); }
        else if ((int) qx8_.size() < T * ge) qx8_.resize((size_t) T * ge);
    }
    // tasks: phase 1 = (job, CH1 gate|up rows), phase 3 = (job, CH3 down rows)
    t1_.clear(); t3_.clear();
    for (int j = 0; j < n_jobs; ++j) {
        for (int r = 0; r < F; r += CH1) t1_.push_back({j, r, std::min(F, r + CH1)});
        const int ch3 = pipe_ ? CH3P : CH3;
        for (int r = 0; r < E; r += ch3) t3_.push_back({j, r, std::min(E, r + ch3)});
    }
    ntask_[0] = T; ntask_[1] = (int) t1_.size(); ntask_[2] = rows; ntask_[3] = (int) t3_.size();
    for (int k = 0; k < NPH; ++k) { next_[k].store(0, std::memory_order_relaxed); done_[k].store(0, std::memory_order_relaxed); }
    if (pipe_) {   // one list: P0 tokens, every job's P1 tasks, then per job its P2 (SwiGLU + quantize) and P3 tasks
        ut_.clear();
        for (int i = 0; i < T; ++i) ut_.push_back((uint32_t) i);
        for (int i = 0; i < (int) t1_.size(); ++i) ut_.push_back(1u << 28 | (uint32_t) i);
        n1_.assign(n_jobs, 0);
        for (const tk & q : t1_) ++n1_[q.j];
        for (int j = 0, i3 = 0; j < n_jobs; ++j) {
            ut_.push_back(2u << 28 | (uint32_t) j);
            for (; i3 < (int) t3_.size() && t3_[i3].j == j; ++i3) ut_.push_back(3u << 28 | (uint32_t) i3);
        }
        if (jdcap_ < 1 + 2 * n_jobs) { jdcap_ = 1 + 2 * n_jobs; jd_.reset(new std::atomic<int>[jdcap_]); }
        for (int k = 0; k < 1 + 2 * n_jobs; ++k) jd_[k].store(0, std::memory_order_relaxed);
    }
    active_ = true;
    const uint64_t s = st_.load();
    // open (odd generation). seq_cst, not release: with the worker's ++sleepers_ then st_.load(), both seq_cst,
    // one side must see the other (a release store may pass the sleepers_ load and lose the wakeup)
    st_.store(pack_st((uint32_t) (s >> 32) + 1, 0), std::memory_order_seq_cst);
    if (sleepers_.load() > 0) { std::lock_guard<std::mutex> lk(mu_); cv_.notify_all(); }
}

void fn_cpu_pool::wait() {
    if (!active_) return;
    run_phases();
    // close the job once no worker is inside: CAS (g, 0) -> (g + 1, 0); a worker joining later sees an even generation
    for (;;) {
        uint64_t s = st_.load(std::memory_order_acquire);
        if ((uint32_t) s == 0 && st_.compare_exchange_weak(s, pack_st((uint32_t) (s >> 32) + 1, 0))) break;
        _mm_pause();
    }
    active_ = false;
}

void fn_cpu_pool::run_pipe() {
    const int n = (int) ut_.size(), t0n = T_;
    for (;;) {
        const int i = next_[0].fetch_add(1, std::memory_order_relaxed);
        if (i >= n) break;
        const uint32_t u = ut_[i];
        const int p = (int) (u >> 28), k = (int) (u & 0x0fffffffu);
        if (p == 0) { task(0, k); jd_[0].fetch_add(1, std::memory_order_release); }
        else if (p == 1) {   // gate / up rows: after every token's x is quantized
            while (jd_[0].load(std::memory_order_acquire) < t0n) _mm_pause();
            task(1, k);
            jd_[1 + 2 * t1_[k].j].fetch_add(1, std::memory_order_release);
        } else if (p == 2) {   // job k's rows: SwiGLU + quantize, after the job's own gate / up tasks
            while (jd_[1 + 2 * k].load(std::memory_order_acquire) < n1_[k]) _mm_pause();
            for (int r = row0_[k]; r < row0_[k + 1]; ++r) task(2, r);
            jd_[2 + 2 * k].store(1, std::memory_order_release);
        } else {   // down rows of job t3_[k].j, after its P2
            while (jd_[2 + 2 * t3_[k].j].load(std::memory_order_acquire) < 1) _mm_pause();
            task(3, k);
        }
        done_[0].fetch_add(1, std::memory_order_release);
    }
    while (done_[0].load(std::memory_order_acquire) < n) _mm_pause();
    int64_t z = 0;   // the first thread out times the job
    t_end_ns_.compare_exchange_strong(z, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0_).count(), std::memory_order_relaxed);
}

void fn_cpu_pool::run_phases() {
    if (pipe_) { run_pipe(); return; }
    for (int p = 0; p < NPH; ++p) {
        for (;;) {
            const int i = next_[p].fetch_add(1, std::memory_order_relaxed);
            if (i >= ntask_[p]) break;
            task(p, i);
            done_[p].fetch_add(1, std::memory_order_release);
        }
        while (done_[p].load(std::memory_order_acquire) < ntask_[p]) _mm_pause();
    }
    int64_t z = 0;   // the first thread out of the last phase times the job
    t_end_ns_.compare_exchange_strong(z, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0_).count(), std::memory_order_relaxed);
}

void fn_cpu_pool::worker(int) {
    uint32_t last = 0;   // generation of the last job this worker took part in
    for (;;) {
        uint64_t s = st_.load(std::memory_order_acquire);
        auto t0 = std::chrono::steady_clock::now();
        int spins = 0;
        while (!stop_ && !((s >> 32) & 1 && (uint32_t) (s >> 32) != last)) {
            _mm_pause();
            if (++spins == 256) {
                spins = 0;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) {
                    std::unique_lock<std::mutex> lk(mu_);
                    ++sleepers_;
                    cv_.wait_for(lk, std::chrono::milliseconds(20), [&] {
                        const uint64_t v = st_.load();
                        return stop_.load() || (((v >> 32) & 1) && (uint32_t) (v >> 32) != last);
                    });
                    --sleepers_;
                    t0 = std::chrono::steady_clock::now();
                }
            }
            s = st_.load(std::memory_order_acquire);
        }
        if (stop_) return;
        // join: (g, n) -> (g, n + 1) while g is still the open generation
        if (!st_.compare_exchange_strong(s, s + 1, std::memory_order_acq_rel)) continue;
        last = (uint32_t) (s >> 32);
        run_phases();
        st_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void fn_cpu_pool::task(int p, int i) {
    const int ge = E_ / 32, gf = F_ / 32;
    if (p == 0) {   // quantize x row i
        const float * xi = x_ + (size_t) i * E_;
        if (nx16_) for (int g = 0; g < ge; ++g) quant32(xi + 32 * g, qx_[(size_t) i * ge + g]);
        if (needfast_) quant_soa(xi, E_, fxq_.data() + (size_t) i * E_, fxd_.data() + (size_t) i * ge, fxds_.data() + (size_t) i * ge);
        if (needk16_) for (int g = 0; g < E_ / 256; ++g) quant256_16(xi + 256 * g, qx16k_[(size_t) i * (E_ / 256) + g]);
        if (need8_) {
            if (q8_ == 2) for (int g = 0; g < E_ / 256; ++g) quant256_8(xi + 256 * g, qxk_[(size_t) i * (E_ / 256) + g]);
            else for (int g = 0; g < ge; ++g) quant32_8(xi + 32 * g, qx8_[(size_t) i * ge + g]);
        }
        return;
    }
    if (p == 2) {   // routed row i: h = silu(gate) * up, quantized for the down projection
        float * g = g_.data() + (size_t) i * F_;
        const float * u = u_.data() + (size_t) i * F_;
        {
            const __m256 vhi = _mm256_set1_ps(88.3762626647949f), vlo = _mm256_set1_ps(-88.3762626647949f);
            const __m256 log2e = _mm256_set1_ps(1.44269504088896341f), ln2_hi = _mm256_set1_ps(0.693359375f), ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
            const __m256 c0 = _mm256_set1_ps(1.9875691500e-4f), c1 = _mm256_set1_ps(1.3981999507e-3f), c2 = _mm256_set1_ps(8.3334519073e-3f);
            const __m256 c3 = _mm256_set1_ps(4.1665795894e-2f), c4 = _mm256_set1_ps(1.6666665459e-1f), c5 = _mm256_set1_ps(5.0000001201e-1f);
            const __m256 one = _mm256_set1_ps(1.0f);
            const __m256i bias = _mm256_set1_epi32(127);
            int k = 0;
            for (; k + 8 <= F_; k += 8) {
                const __m256 gv = _mm256_loadu_ps(g + k), uv = _mm256_loadu_ps(u + k);
                __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv), vlo), vhi);
                __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                x = _mm256_fnmadd_ps(fx, ln2_hi, x); x = _mm256_fnmadd_ps(fx, ln2_lo, x);
                __m256 y = _mm256_fmadd_ps(c0, x, c1); y = _mm256_fmadd_ps(y, x, c2); y = _mm256_fmadd_ps(y, x, c3);
                y = _mm256_fmadd_ps(y, x, c4); y = _mm256_fmadd_ps(y, x, c5);
                y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, one));
                __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), bias), 23);
                __m256 ex = _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n));
                _mm256_storeu_ps(g + k, _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(one, ex)), uv));
            }
            for (; k < F_; ++k) g[k] = g[k] / (1.0f + expf(-g[k])) * u[k];
        }
        if (need16_) for (int k = 0; k < gf; ++k) quant32(g + 32 * k, qh_[(size_t) i * gf + k]);
        if (needfast_) quant_soa(g, F_, fhq_.data() + (size_t) i * F_, fhd_.data() + (size_t) i * gf, fhds_.data() + (size_t) i * gf);
        if (need8_) for (int k = 0; k < gf; ++k) quant32_8(g + 32 * k, qh8_[(size_t) i * gf + k]);
        return;
    }
    const tk & t = p == 1 ? t1_[i] : t3_[i];
    const fn_cpu_job & J = jobs_[t.j];
    const int base = row0_[t.j];
    if (use8(J)) {
        for (int k0 = 0; k0 < J.n; k0 += MAXN) {
            const int nt = std::min(MAXN, J.n - k0);
            float * o[MAXN];
            if (p == 1) {
                if (q8_ == 2) {
                    const int gk = E_ / 256;
                    const q8k * a[MAXN];
                    for (int k = 0; k < nt; ++k) a[k] = qxk_.data() + (size_t) J.tok[k0 + k] * gk;
                    for (int k = 0; k < nt; ++k) o[k] = g_.data() + (size_t) (base + k0 + k) * F_;
                    dot8_rows<q8k>(J.lay_gu, J.gate, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
                    for (int k = 0; k < nt; ++k) o[k] = u_.data() + (size_t) (base + k0 + k) * F_;
                    dot8_rows<q8k>(J.lay_gu, J.up, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
                } else {
                    const q8b * a[MAXN];
                    for (int k = 0; k < nt; ++k) a[k] = qx8_.data() + (size_t) J.tok[k0 + k] * ge;
                    for (int k = 0; k < nt; ++k) o[k] = g_.data() + (size_t) (base + k0 + k) * F_;
                    dot8_rows<q8b>(J.lay_gu, J.gate, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
                    for (int k = 0; k < nt; ++k) o[k] = u_.data() + (size_t) (base + k0 + k) * F_;
                    dot8_rows<q8b>(J.lay_gu, J.up, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
                }
            } else {
                const q8b * a[MAXN];
                for (int k = 0; k < nt; ++k) a[k] = qh8_.data() + (size_t) (base + k0 + k) * gf;
                for (int k = 0; k < nt; ++k) o[k] = J.y + (size_t) (k0 + k) * E_;
                dot8_rows<q8b>(J.lay_d, J.down, J.rb_d, F_, t.r0, t.r1, a, nt, o, pf_);
            }
        }
        return;
    }
    if (usefast(J)) {
        for (int k0 = 0; k0 < J.n; k0 += MAXN) {
            const int nt = std::min(MAXN, J.n - k0);
            a16v a[MAXN];
            float * o[MAXN];
            if (p == 1) {
                for (int k = 0; k < nt; ++k) { const size_t r = (size_t) J.tok[k0 + k]; a[k] = {fxq_.data() + r * E_, fxd_.data() + r * ge, fxds_.data() + r * ge}; }
                for (int k = 0; k < nt; ++k) o[k] = g_.data() + (size_t) (base + k0 + k) * F_;
                fast_rows(J.lay_gu, J.gate, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
                for (int k = 0; k < nt; ++k) o[k] = u_.data() + (size_t) (base + k0 + k) * F_;
                fast_rows(J.lay_gu, J.up, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
            } else {
                for (int k = 0; k < nt; ++k) { const size_t r = (size_t) (base + k0 + k); a[k] = {fhq_.data() + r * F_, fhd_.data() + r * gf, fhds_.data() + r * gf}; }
                for (int k = 0; k < nt; ++k) o[k] = J.y + (size_t) (k0 + k) * E_;
                fast_rows(J.lay_d, J.down, J.rb_d, F_, t.r0, t.r1, a, nt, o, pf_);
            }
        }
        return;
    }
    if (p == 1 && usek16(J)) {
        const int gk = E_ / 256;
        for (int k0 = 0; k0 < J.n; k0 += MAXN) {
            const int nt = std::min(MAXN, J.n - k0);
            const q16k * a[MAXN];
            float * o[MAXN];
            for (int k = 0; k < nt; ++k) a[k] = qx16k_.data() + (size_t) J.tok[k0 + k] * gk;
            for (int k = 0; k < nt; ++k) o[k] = g_.data() + (size_t) (base + k0 + k) * F_;
            dot8_rows<q16k>(J.lay_gu, J.gate, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
            for (int k = 0; k < nt; ++k) o[k] = u_.data() + (size_t) (base + k0 + k) * F_;
            dot8_rows<q16k>(J.lay_gu, J.up, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_);
        }
        return;
    }
    for (int k0 = 0; k0 < J.n; k0 += MAXN) {
        const int nt = std::min(MAXN, J.n - k0);
        const q8g * a[MAXN];
        float * o[MAXN];
        if (p == 1) {
            for (int k = 0; k < nt; ++k) a[k] = qx_.data() + (size_t) J.tok[k0 + k] * ge;
            for (int k = 0; k < nt; ++k) o[k] = g_.data() + (size_t) (base + k0 + k) * F_;
            dot_rows(J.lay_gu, J.gate, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_, job_id_);
            for (int k = 0; k < nt; ++k) o[k] = u_.data() + (size_t) (base + k0 + k) * F_;
            dot_rows(J.lay_gu, J.up, J.rb_gu, E_, t.r0, t.r1, a, nt, o, pf_, job_id_);
        } else {
            for (int k = 0; k < nt; ++k) a[k] = qh_.data() + (size_t) (base + k0 + k) * gf;
            for (int k = 0; k < nt; ++k) o[k] = J.y + (size_t) (k0 + k) * E_;
            dot_rows(J.lay_d, J.down, J.rb_d, F_, t.r0, t.r1, a, nt, o, pf_, job_id_);
        }
    }
}

} // namespace p100e
