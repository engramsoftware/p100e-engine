// p100e fast: shorter-tail decoders for Q4_K (q4kr), Q5_K (q5kr) and Q3_K (q3r) on mv_wrm.
// Same weight layouts, same loads; switches P100E_MV_Q4K_H16 / P100E_MV_Q5K_H16 / P100E_MV_Q3_H16 (default 0 = the
// dec_q4kr / dec_q5kr / dec_q3r kernels, the plain decoder bits). With a switch on, EVERY GEMV of that layout (T = 1 included:
// matvec, matvec_prequantized, the parts launch; never the fused-quantize wrp / wrq / q8-pair kernels) runs mv_wrm with
// the new decoder, so a row's value depends only on (row, its activation column): column j of a T-column call equals the
// T = 1 call on column j, bit for bit, for every geometry (matvec_wrm.cu:13-17). The bits differ from the plain decoders
// (summation order and fp16 folds): within the a16 tolerance (tests/fast_matvec_types_test.cu --kq-tune).
//
// Why (sm_60 SASS of mv_wrm geo 1, one 2-row group step): the T = 2..4 cost is
// issue-bound and the fp32 tail fin() costs 10 instructions per (row, column, group) - 4 half -> f32 conversions
// (HADD2.F32), 2 FADD, 1 FMUL, 3 FFMA - i.e. 80 of the 359 instructions of a 4-column q4kr step.
//
//   dec_q4kh / dec_q5kh (one scale per group: scale_e == scale_o): kOneChain - ONE HFMA2 chain over the 16 slots in slot
//     order (mv_wrm), then per (row, column): one fp16 lane add, one conversion, and
//       acc = fma(yd, fma(sc, f, bias*ys), acc)        [explicit _rn ops, never contracted]
//     = 5 instructions instead of 10. Range (|a| <= 1, see matvec_dec_q6h.cuh): q4 |q - 8| <= 8, 16 products per lane
//     -> |chain lane| <= 128, lane sum <= 256; q5 |q - 16| <= 16 -> 256 / 512. fp16 max 65504.
//   dec_q3h: the 2 + 1 bit merge in inline PTX (two LOP3 per half2 pair instead of AND + OR + LOP3: the C++ form of
//     dec_q3r compiles to LOP32I.AND + LOP32I.OR + LOP3), the 6-bit sub-block scale pair straight into fp16 with
//     PRMT / funnel shifts / LOP3 (no I2F, a quarter-rate instruction on sm_60), and dec_q6h F = 2's scale fold:
//       h = so*(sc_o - 32) + se*(sc_e - 32) (HMUL2 + HFMA2), acc = fma(yd*d, f32(h.x + h.y), acc)
//     |q3| <= 4: |chain lane| <= 32, |h lane| <= 2 x 32 x 32 = 2048, lane sum <= 4096.
#pragma once
#include "matvec_dec.cuh"

namespace p100e::fast {

// ---- switches (env read once in matvec_wrm_q4kr.cu; the tests flip the struct) ----------------------------------------
// q4k / q5k / q3: 0 = plain decoder (default), 1 = the decoder below for every T, 2 (q5k, q3) = the same bits from the q5x /
// q3x load-time repack (matvec_dec_q5x.cuh / matvec_dec_q3x.cuh). *_geo: wrm geometry id for that layout
// (P100E_MV_Q4K_GEO / Q5K_GEO / Q3_GEO; 0 = wrm_default_geo by shape; P100E_MV_WRM_GEO, when set, wins)
struct kqh_tune_t { int q4k = 0, q5k = 0, q3 = 0, q4k_geo = 0, q5k_geo = 0, q3_geo = 0; };
extern kqh_tune_t kqh_tune;
// layout (LAYOUT_Q4KR / Q5KR / Q3R) runs every T on mv_wrm with the kqh decoder
bool kqh_on(int layout);

// (v & MASK) | MAGIC in one LOP3
template <uint32_t MASK, uint32_t MAGIC>
static __device__ __forceinline__ uint32_t lop_am(const uint32_t v) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(v), "n"(MASK), "n"(MAGIC));
    return r;
}
// f32(h.x + h.y): the lane add in fp16, then one conversion
static __device__ __forceinline__ float kqh_lsum(const half2 h) { return __half2float(__hadd(__low2half(h), __high2half(h))); }

// ------------------------------------------------------------------------------------------------- Q4_K
template <int LP>
struct dec_q4kh : dec_q4kr<LP> {
    using B = dec_q4kr<LP>;
    template <int L> using rebind = dec_q4kh<L>;
    using raw = typename B::raw;
    using sc  = typename B::sc;   // e = d*sc, b = 8*e - dmin*m (dec_q4kr::prep)
    static constexpr bool kAcc = true, kOneChain = true;
    __device__ __forceinline__ explicit dec_q4kh(const int lane) : B(lane) {}
    // dec_q4kr::load with unsigned 32-bit in-row offsets (see dec_q3h::load)
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int nb) const {
        const uint32_t ut = (uint32_t) t;
        r.q = wld<LP>((const uint4 *) (xr + 16u*ut));
        r.h = wld<LP>((const uint4 *) (xr + (128u*(uint32_t) nb + 16u*(ut >> 3))));
    }
    static __device__ __forceinline__ float fin_acc(const float acc, const half2 s16, const half2 /*so = 0*/, const sc & s,
                                                    const float yd, const float ys) {
        return __fmaf_rn(yd, __fmaf_rn(s.e, kqh_lsum(s16), __fmul_rn(s.b, ys)), acc);
    }
};

// ------------------------------------------------------------------------------------------------- Q5_K
template <int LP>
struct dec_q5kh : dec_q5kr<LP> {
    using B = dec_q5kr<LP>;
    template <int L> using rebind = dec_q5kh<L>;
    using raw = typename B::raw;
    using sc  = typename B::sc;   // e = d*sc, b = 16*e - dmin*m (dec_q5kr::prep)
    static constexpr bool kAcc = true, kOneChain = true;
    __device__ __forceinline__ explicit dec_q5kh(const int lane) : B(lane) {}
    // dec_q5kr::load with unsigned 32-bit in-row offsets (see dec_q3h::load)
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int nb) const {
        const uint32_t ut = (uint32_t) t, unb = (uint32_t) nb;
        r.q  = wld<LP>((const uint4 *) (xr + 16u*ut));
        r.h  = wld<LP>((const uint32_t *) (xr + (128u*unb + 4u*ut)));
        r.hd = wld<LP>((const uint4 *) (xr + (160u*unb + 16u*(ut >> 3))));
    }
    static __device__ __forceinline__ float fin_acc(const float acc, const half2 s16, const half2 /*so = 0*/, const sc & s,
                                                    const float yd, const float ys) {
        return __fmaf_rn(yd, __fmaf_rn(s.e, kqh_lsum(s16), __fmul_rn(s.b, ys)), acc);
    }
};

// ------------------------------------------------------------------------------------------------- Q3_K
// q3r raw loads (dec_q3r::load). Per lane (g = lane & 7, fixed for every group a lane visits): the scale bytes of the
// group's two 16-value halves sit in byte b0 = 2(g & 1) and b0 + 1 of wlo (low nibbles, nibble 4(g >= 4)) and of w2
// (high 2 bits at bit 2(g >> 1)) - dec_q3r's lo_shift / hi_shift.
template <int LP>
struct dec_q3h : dec_q3r<LP> {
    using B = dec_q3r<LP>;
    template <int L> using rebind = dec_q3h<L>;
    using raw = typename B::raw;
    static constexpr bool kAcc = true;
    uint32_t sel, s4, rot;   // PRMT selector {b0, 0, b0 + 1, 0}; low-nibble shift 0 / 4; high-bits rotate (4 - 2(g >> 1)) & 31
    __device__ __forceinline__ explicit dec_q3h(const int lane) : B(lane) {
        const int g = lane & 7;
        const uint32_t b0 = 2u*(g & 1);
        sel = b0 | (4u << 4) | ((b0 + 1) << 8) | (4u << 12);
        s4  = g >= 4 ? 4u : 0u;
        rot = (uint32_t) (4 - 2*(g >> 1)) & 31u;
    }
    __device__ __forceinline__ void pin() { asm volatile("" : "+r"(this->widx), "+r"(sel), "+r"(s4), "+r"(rot)); }
    // dec_q3r::load with the in-row byte offsets in unsigned 32-bit arithmetic (a row is far below 4 GB): the same loads,
    // without the sign extensions and 64-bit index math of the int pointer arithmetic
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int nb) const {
        const uint32_t ut = (uint32_t) t, s8 = ut >> 3, unb = (uint32_t) nb;
        const uint32_t * gw = (const uint32_t *) (xr + 12u*ut);
        r.A = wld<LP>(gw); r.B = wld<LP>(gw + 1); r.H = wld<LP>(gw + 2);
        const char * sw = xr + (96u*unb + 12u*s8);
        r.wlo = wld<LP>((const uint32_t *) (sw + 4u*(uint32_t) this->widx));
        r.w2  = wld<LP>((const uint32_t *) (sw + 8));
        r.d   = wld<LP>((const unsigned short *) (xr + (108u*unb + 2u*s8)));
    }

    struct sc { float d; half2 h; };   // d = the super-block scale, h = (sc_e - 32, sc_o - 32) exact in fp16
    __device__ __forceinline__ sc prep(const raw & r) const {
        uint32_t pa, pb;
        asm("prmt.b32 %0, %1, 0, %2;" : "=r"(pa) : "r"(r.wlo), "r"(sel));   // {lo byte, 0, hi byte, 0}
        asm("prmt.b32 %0, %1, 0, %2;" : "=r"(pb) : "r"(r.w2), "r"(sel));
        const uint32_t lo = pa >> s4;                        // low nibbles at bits 0..3 / 16..19
        const uint32_t hi = __funnelshift_l(pb, pb, rot);    // the 2 high bits at bits 4..5 / 20..21 (rotate)
        const uint32_t x = or_and(lop_am<0x000F000Fu, 0x64006400u>(lo), hi, 0x00300030u);   // 1024 + sc, both lanes
        sc s;
        s.h = __hsub2(as_h2(x), __float2half2_rn(1056.0f));
        const uint16_t dbits = r.d;
        s.d = __half2float(*((const half *) &dbits));
        return s;
    }
    // dec_q3r::chunk<K> with the bit merge in two LOP3 per pair: ((W & m1) | M) then | (V & m2)
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        const uint32_t V = K == 0 ? r.H : K == 1 ? r.H >> 1 : K == 2 ? __funnelshift_r(r.H, r.H, 8) : __funnelshift_r(r.H, r.H, 9);
        const uint32_t W = (K < 2 ? r.A : r.B) >> (8*(K & 1));
        w[0] = __hsub2(as_h2(or_and(lop_am<0x00030003u, 0x64006400u>(W), V, 0x00040004u)), __float2half2_rn(1028.0f));
        w[1] = __hsub2(as_h2(or_and(lop_am<0x000C000Cu, 0x5C005C00u>(W), V, 0x00100010u)), __float2half2_rn( 260.0f));
        w[2] = __hsub2(as_h2(or_and(lop_am<0x00300030u, 0x54005400u>(W), V, 0x00400040u)), __float2half2_rn(  68.0f));
        w[3] = __hsub2(as_h2(or_and(lop_am<0x00C000C0u, 0x4C004C00u>(W), V, 0x01000100u)), __float2half2_rn(  20.0f));
    }
    static __device__ __forceinline__ float fin_acc(const float acc, const half2 se, const half2 so, const sc & s,
                                                    const float yd, const float /*ys*/) {
        const half2 h = __hfma2(so, __high2half2(s.h), __hmul2(se, __low2half2(s.h)));
        return __fmaf_rn(__fmul_rn(yd, s.d), kqh_lsum(h), acc);
    }
};

// T = 1..8 columns with the kqh decoders (matvec_wrm_q4kh.cu / q5kh.cu / q3h.cu); never false for a shape the old
// decoder's layout accepts (wrm_t_any: a refused geometry retries K-phased, then unstaged - the same bits)
bool wrm_run_q4kh(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);
bool wrm_run_q5kh(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);
bool wrm_run_q3h (const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
