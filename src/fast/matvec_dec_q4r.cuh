// p100e fast: dec_q4r, the Q4_0 (q4r layout) decoder of the warp-rows family, behind
// P100E_MV_Q4R_WRM (mv_tune.q4r_wrm; matvec.cu routes it, docs/FLAGS.md).
//
// q4r row (matvec_pack_body.inc q4r_convert): [16-byte code blocks x ng][2-byte f16 scales x ng], ng = n_in/32. A code
// block holds ggml's qs bytes unchanged: byte i = q[i] (low nibble) | q[i + 16] << 4, weight = d * (q - 8).
// One 32-value group of the family is one Q4_0 block, so word K of the block expands with exactly dec_q4kr's chunk<K>
// (the same nibble -> a16 slot order: lop_lo(w) = q[4K], q[4K+2] -> slot 4K, lop_hi(w) = q[16+4K], q[18+4K] -> slot
// 4K+1, the same of w >> 8 -> slots 4K+2, 4K+3) and the magic subtract (1032 / 72) gives q - 8 exactly in fp16.
//
// Tail: both fp16 chains share the block's one scale, so they are folded in fp16 before the single half -> f32
// conversion (a quarter-rate instruction on sm_60, see matvec_dec_q6h.cuh):
//     contribution = (yd * d) * f32((se + so).x + (se + so).y)        [__fmul_rn: never contracted into an FMA]
// so per (row, column, group) the tail is HADD2 + HADD + F2F + 2 FMUL, and the accumulate is the plain acc += fin(),
// the same expression in mv_wrm (fin) and in the T = 1 kernels (dot), hence bit-identical rows at every T.
// Range: |a| <= 1 (a16, amax < 65520), |q - 8| <= 8: a chain lane <= 64, the folded lane <= 128, the sum <= 256.
// Precision: 32 fp16 products per group before f32 (the legacy q4r kernel sums 16 per half-block in fp16): within the
// a16 tolerance the types test checks (4e-3 of max |y| vs the fp64 reference) and close to the legacy kernel.
// Needs ng % 8 == 0 (n_in % 256 == 0): the decoder gets nb = ng/8 from the family and finds the scale plane at 128 nb.
#pragma once
#include "matvec_dec.cuh"
#include <type_traits>

namespace p100e::fast {

template <int LP>
struct dec_q4r {
    template <int L> using rebind = dec_q4r<L>;
    struct raw { uint4 q; unsigned short d; };
    static __device__ __forceinline__ void prefetch(const char * xr, const int t, const int nb) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(xr + 16*t));
        (void) nb;
    }
    __device__ __forceinline__ explicit dec_q4r(const int) {}
    __device__ __forceinline__ void pin() {}
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int nb) const {
        r.q = wld<LP>((const uint4 *) (xr + 16*t));
        r.d = wld<LP>((const unsigned short *) (xr + 128*nb + 2*t));
    }
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        const half2 magic_lo = __float2half2_rn(1032.0f);   // 1024 + 8
        const half2 magic_hi = __float2half2_rn(  72.0f);   //   64 + 8
        const uint32_t q = K == 0 ? r.q.x : K == 1 ? r.q.y : K == 2 ? r.q.z : r.q.w;
        w[0] = __hsub2(as_h2(lop_lo(q)),      magic_lo);
        w[1] = __hsub2(as_h2(lop_hi(q)),      magic_hi);
        w[2] = __hsub2(as_h2(lop_lo(q >> 8)), magic_lo);
        w[3] = __hsub2(as_h2(lop_hi(q >> 8)), magic_hi);
    }
    struct sc { float d; };
    __device__ __forceinline__ sc prep(const raw & r) const {
        const uint16_t dbits = r.d;
        sc s;
        s.d = __half2float(*((const half *) &dbits));
        return s;
    }
    static __device__ __forceinline__ float fin(const half2 se, const half2 so, const sc & s, const float yd, const float /*ys*/) {
        const half2 h = __hadd2(se, so);
        const float f = __half2float(__hadd(__low2half(h), __high2half(h)));
        return __fmul_rn(__fmul_rn(yd, s.d), f);
    }
    // the whole group at once (T = 1 kernels wr / wrp / wrq): fin() of the same chains in the same order
    __device__ __forceinline__ float dot(const raw & r, const half2 (&a)[16], const float yd, const float ys) const {
        half2 se = make_half2(0.0f, 0.0f), so = make_half2(0.0f, 0.0f);
        auto step = [&](auto kc) {
            constexpr int K = decltype(kc)::value;
            half2 w[4];
            chunk<K>(r, w);
            se = __hfma2(w[0], a[4*K + 0], se);
            so = __hfma2(w[1], a[4*K + 1], so);
            se = __hfma2(w[2], a[4*K + 2], se);
            so = __hfma2(w[3], a[4*K + 3], so);
        };
        step(std::integral_constant<int, 0>{}); step(std::integral_constant<int, 1>{});
        step(std::integral_constant<int, 2>{}); step(std::integral_constant<int, 3>{});
        return fin(se, so, prep(r), yd, ys);
    }
};

// wrm runner (matvec_wrm_q4r.cu): T = 1..8 columns, never refuses a shape it accepts (wrm_t_any); false = not handled
// (n_in % 256 != 0)
bool wrm_run_q4r(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
