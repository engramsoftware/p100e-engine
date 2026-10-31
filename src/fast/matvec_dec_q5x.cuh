// p100e fast: q5x, a load-time bit repack of the q5kr Q5_K layout for a cheaper decode (P100E_MV_Q5K_H16=2).
// The q6x idea (matvec_dec_q6x.cuh) for Q5_K.
//
// q5kr keeps a group's 32 5-bit codes c = nib + 16*hb (weight value c - 16) as nibbles in the 4 qs words and the high
// bits in one qh word (q5kr_pos): every half2 pair needs a nibble LOP3, a merge LOP3 with a shifted view of the qh word
// and the fp16 subtract, plus 15 shifts per group: 32 LOP3 + 15 shifts + 16 HSUB2 = 63 per group and row (dec_q5kh).
// q5x stores the same 160 bits as whole 5-bit fields in the same five words X0..X3 (the qs plane) and X4 (the qh plane):
// the scale / min header plane is untouched, so the GEMV issues exactly the same loads. Per 16-bit lane (lane hi =
// lane lo + 16 bits; both values of a half2 pair at the same positions), every word Xi holds fields at bits 0, 5 and 10
// and spare bit 15:
//   bits 0 and 5 decode directly: ONE LOP3 ((X & 31 << o) | magic_o, the fp16 magic whose ulp makes bit o weigh 1) and
//   one HSUB2 (magic_o + 16); the field at bit 10 from the view Yi = Xi >> (10 - i), where it sits at bit i (<= 4)
//   slot 15 (the 16th pair): code bit i = Xi's spare bit 15, which is bit 5 + i of Yi - so bits 5..9 of
//   (Y0 & bit 5) | (Y1 & bit 6) | ... | (Y4 & bit 9): five LOP3 and one HSUB2, no extra shift
// Per group: 15 x 2 + 5 shifts + 6 = 41 instead of 63.
// Bits: chunk<K> returns the same half2 values (c - 16, exact) in the same slots as dec_q5kr::chunk<K>; load, prep,
// the one chain and fin_acc are dec_q5kh's, so a q5x GEMV gives the bits of the q5kh GEMV on the q5kr original.
#pragma once
#include "matvec_dec_kqh.cuh"

namespace p100e::fast {

// the a16 slot s = 4K + q of chunk K holds values (lo, hi) = (4K, 4K+2), (16+4K, 18+4K), (4K+1, 4K+3), (17+4K, 19+4K)
static __host__ __device__ __forceinline__ int q5x_val(const int s, const int L) {
    const int K = s >> 2, q = s & 3;
    return (q == 0 ? 4*K : q == 1 ? 16 + 4*K : q == 2 ? 4*K + 1 : 17 + 4*K) + 2*L;
}
// q5kr position of value v's high bit in the group's qh word (matvec_pack_body.inc q5kr_pos)
static __host__ __device__ __forceinline__ int q5x_hpos(const int v) {
    const int u = v & 15, k = u >> 2, j = u & 3;
    if (v < 16) return (j == 0 ? 0 : j == 1 ? 4 : j == 2 ? 16 : 20) + k;
    return (j == 0 ? 8 : j == 1 ? 12 : j == 2 ? 24 : 28) + k;
}
// q5kr group words (qs Q[4]: byte i = value i | value i + 16 << 4; H) -> codes c[2s + L]
static __host__ __device__ __forceinline__ void q5x_codes_from_q5kr(const uint32_t (&Q)[4], const uint32_t H, uint8_t (&c)[32]) {
    for (int s = 0; s < 16; ++s)
        for (int L = 0; L < 2; ++L) {
            const int v = q5x_val(s, L), i = v & 15;
            const uint32_t byte = (Q[i >> 2] >> (8*(i & 3))) & 0xFFu;
            const uint32_t nib = v < 16 ? byte & 15u : byte >> 4;
            c[2*s + L] = (uint8_t) (nib | (((H >> q5x_hpos(v)) & 1u) << 4));
        }
}
static __host__ __device__ __forceinline__ void q5kr_from_codes(const uint8_t (&c)[32], uint32_t (&Q)[4], uint32_t & H) {
    Q[0] = Q[1] = Q[2] = Q[3] = 0; H = 0;
    for (int s = 0; s < 16; ++s)
        for (int L = 0; L < 2; ++L) {
            const int v = q5x_val(s, L), i = v & 15;
            const uint32_t cv = c[2*s + L];
            Q[i >> 2] |= ((cv & 15u) << (v < 16 ? 0 : 4)) << (8*(i & 3));
            H |= ((cv >> 4) & 1u) << q5x_hpos(v);
        }
}
// q5x words X[5] <-> codes: slot s < 15 in word s / 3 at bit 5 (s % 3); slot 15 bit i = bit 15 of Xi
static __host__ __device__ __forceinline__ void q5x_pack(const uint8_t (&c)[32], uint32_t (&X)[5]) {
    for (int i = 0; i < 5; ++i) X[i] = 0;
    for (int L = 0; L < 2; ++L) {
        for (int s = 0; s < 15; ++s) X[s / 3] |= (uint32_t) (c[2*s + L] & 31u) << (5*(s % 3) + 16*L);
        for (int i = 0; i < 5; ++i) X[i] |= (uint32_t) ((c[2*15 + L] >> i) & 1u) << (15 + 16*L);
    }
}
static __host__ __device__ __forceinline__ void q5x_unpack(const uint32_t (&X)[5], uint8_t (&c)[32]) {
    for (int L = 0; L < 2; ++L) {
        for (int s = 0; s < 15; ++s) c[2*s + L] = (uint8_t) ((X[s / 3] >> (5*(s % 3) + 16*L)) & 31u);
        uint32_t v = 0;
        for (int i = 0; i < 5; ++i) v |= ((X[i] >> (15 + 16*L)) & 1u) << i;
        c[2*15 + L] = (uint8_t) v;
    }
}

// dec_q5kh (load, prep, one chain, fin_acc) with the q5x chunk decode
template <int LP>
struct dec_q5x : dec_q5kh<LP> {
    using B = dec_q5kh<LP>;
    template <int L> using rebind = dec_q5x<L>;
    using raw = typename B::raw;   // q = X0..X3, h = X4
    __device__ __forceinline__ explicit dec_q5x(const int lane) : B(lane) {}
    // the field at bit O of v (O <= 5): (v & 31 << O) | magic_O, minus (magic_O + 16) = c - 16
    template <int O>
    static __device__ __forceinline__ half2 fld(const uint32_t v) {
        static_assert(O >= 0 && O <= 5, "q5x field offset");
        constexpr uint32_t M = O == 0 ? 0x6400u : O == 1 ? 0x6000u : O == 2 ? 0x5C00u : O == 3 ? 0x5800u : O == 4 ? 0x5400u : 0x5000u;
        constexpr float S = (float) (1024 >> O) + 16.0f;
        return __hsub2(as_h2(lop_am<(31u << O) * 0x10001u, M * 0x10001u>(v)), __float2half2_rn(S));
    }
    static __device__ __forceinline__ uint32_t xw(const raw & r, const int i) {
        return i == 0 ? r.q.x : i == 1 ? r.q.y : i == 2 ? r.q.z : i == 3 ? r.q.w : r.h;
    }
    // slot s < 15: word s / 3, field s % 3 (the third field from Yi = Xi >> (10 - i), at bit i)
    template <int S>
    static __device__ __forceinline__ half2 slot(const raw & r) {
        constexpr int I = S / 3, F = S % 3;
        const uint32_t x = xw(r, I);
        if constexpr (F == 0) return fld<0>(x);
        else if constexpr (F == 1) return fld<5>(x);
        else return fld<I>(x >> (10 - I));
    }
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        w[0] = slot<4*K>(r); w[1] = slot<4*K + 1>(r); w[2] = slot<4*K + 2>(r);
        if constexpr (K < 3) {
            w[3] = slot<4*K + 3>(r);
        } else {
            uint32_t z = lop_am<0x00200020u, 0x50005000u>(r.q.x >> 10);
            z = or_and(z, r.q.y >> 9, 0x00400040u);
            z = or_and(z, r.q.z >> 8, 0x00800080u);
            z = or_and(z, r.q.w >> 7, 0x01000100u);
            z = or_and(z, r.h   >> 6, 0x02000200u);
            w[3] = __hsub2(as_h2(z), __float2half2_rn(48.0f));
        }
    }
};

// q5kr <-> q5x in place (each group's 4 qs words and its qh word; matvec_wrm_q5x.cu)
bool q5x_repack(void * d, int64_t nrows, int64_t n_in, size_t row_bytes, bool to_x, cudaStream_t s);
// T = 1..8 columns on q5x weights (P100E_MV_Q5K_H16=2)
bool wrm_run_q5x(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
