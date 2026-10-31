// p100e fast: q3x, a load-time bit repack of the q3r Q3_K layout for a cheaper decode (P100E_MV_Q3_H16=2).
// The q6x idea (matvec_dec_q6x.cuh) for Q3_K.
//
// q3r keeps a group's 32 3-bit codes c = low2 + 4*hb (weight value c - 4) as 2-bit fields in A / B and the high bits in
// H: every half2 pair needs (W & m) | M, then | (V & m') and the fp16 subtract (3 instructions, dec_q3h), plus shifts
// for the odd-chunk W and the H views: 32 LOP3 + 16 HSUB2 + 5 shifts = 53 per group and row.
// q3x stores the same 96 bits as whole 3-bit fields in the same three words X0 / X1 / X2 (in place of A, B, H; the
// scale and d planes are untouched, so the GEMV issues exactly the same loads). Per 16-bit lane (lane hi = lane lo + 16
// bits; both values of a half2 pair at the same positions):
//   X0: fields at bits 0, 3, 6, 9, 12 (spare bit 15); X1, X2: fields at bits 1, 4, 7, 10, 13 (spare bit 0)
//   slot 15 (the 16th pair): bit 0 from X1 bit 0, bit 1 from X2 bit 0, bit 2 from X0 bit 15
// A field at bit o <= 7 decodes with ONE LOP3 ((X & 7 << o) | magic_o, the fp16 magic whose ulp makes bit o weigh 1)
// and one HSUB2 (magic_o + 4); fields at 9 / 10 / 12 / 13 from the view X >> 9 (one shift per word).
// Per group: 15 x 2 + 3 shifts + slot 15 (2 shifts, 3 LOP3, 1 HSUB2) = 39 instead of 53.
// Bits: chunk<K> returns the same half2 values (c - 4, exact) in the same slots as dec_q3h::chunk<K>; load, prep and
// fin_acc are dec_q3h's, so a q3x GEMV gives the bits of the q3h GEMV on the q3r original, at every T and geometry.
#pragma once
#include "matvec_dec_kqh.cuh"

namespace p100e::fast {

static __host__ __device__ __forceinline__ uint32_t q3x_rotr(const uint32_t v, const int n) {
    return n == 0 ? v : (v >> n) | (v << (32 - n));
}
// q3r words -> codes c[2s + L] (slot s = 4K + q of chunk K, lane L = 0 lo / 1 hi): dec_q3r::chunk<K>'s bit positions
static __host__ __device__ __forceinline__ void q3x_codes_from_q3r(const uint32_t A, const uint32_t B, const uint32_t H,
                                                                 uint8_t (&c)[32]) {
    for (int K = 0; K < 4; ++K) {
        const uint32_t W = (K < 2 ? A : B) >> (8*(K & 1));
        const uint32_t V = q3x_rotr(H, K == 0 ? 0 : K == 1 ? 1 : K == 2 ? 8 : 9);   // K = 1: H >> 1 on the bits used
        for (int q = 0; q < 4; ++q)
            for (int L = 0; L < 2; ++L)
                c[2*(4*K + q) + L] = (uint8_t) (((W >> (2*q + 16*L)) & 3u) | (((V >> (2*q + 2 + 16*L)) & 1u) << 2));
    }
}
// the inverse (every bit of A, B, H is one code bit)
static __host__ __device__ __forceinline__ void q3r_from_codes(const uint8_t (&c)[32], uint32_t & A, uint32_t & B, uint32_t & H) {
    A = B = H = 0;
    for (int K = 0; K < 4; ++K) {
        const int rot = K == 0 ? 0 : K == 1 ? 1 : K == 2 ? 8 : 9;
        for (int q = 0; q < 4; ++q)
            for (int L = 0; L < 2; ++L) {
                const uint32_t v = c[2*(4*K + q) + L];
                const uint32_t lo2 = (v & 3u) << (2*q + 16*L + 8*(K & 1));
                if (K < 2) A |= lo2; else B |= lo2;
                H |= ((v >> 2) & 1u) << ((2*q + 2 + 16*L + rot) & 31);
            }
    }
}
// slot s < 15 -> (word, bit offset in the lane)
static __host__ __device__ __forceinline__ void q3x_field(const int s, int & w, int & o) {
    w = s < 5 ? 0 : s < 10 ? 1 : 2;
    const int i = s < 5 ? s : s < 10 ? s - 5 : s - 10;
    o = 3*i + (w == 0 ? 0 : 1);
}
static __host__ __device__ __forceinline__ void q3x_pack(const uint8_t (&c)[32], uint32_t (&X)[3]) {
    X[0] = X[1] = X[2] = 0;
    for (int L = 0; L < 2; ++L) {
        for (int s = 0; s < 15; ++s) {
            int w, o;
            q3x_field(s, w, o);
            X[w] |= (uint32_t) (c[2*s + L] & 7u) << (o + 16*L);
        }
        const uint32_t v = c[2*15 + L];
        X[1] |= (v & 1u) << (16*L);
        X[2] |= ((v >> 1) & 1u) << (16*L);
        X[0] |= ((v >> 2) & 1u) << (15 + 16*L);
    }
}
static __host__ __device__ __forceinline__ void q3x_unpack(const uint32_t (&X)[3], uint8_t (&c)[32]) {
    for (int L = 0; L < 2; ++L) {
        for (int s = 0; s < 15; ++s) {
            int w, o;
            q3x_field(s, w, o);
            c[2*s + L] = (uint8_t) ((X[w] >> (o + 16*L)) & 7u);
        }
        c[2*15 + L] = (uint8_t) (((X[1] >> (16*L)) & 1u) | (((X[2] >> (16*L)) & 1u) << 1) | (((X[0] >> (15 + 16*L)) & 1u) << 2));
    }
}

// dec_q3h (load, prep, fin_acc) with the q3x chunk decode
template <int LP>
struct dec_q3x : dec_q3h<LP> {
    using B = dec_q3h<LP>;
    template <int L> using rebind = dec_q3x<L>;
    using raw = typename B::raw;   // A, B, H hold X0, X1, X2
    __device__ __forceinline__ explicit dec_q3x(const int lane) : B(lane) {}
    // the field at bit O of v (O <= 7): (v & 7 << O) | magic_O, minus (magic_O + 4) = c - 4
    template <int O>
    static __device__ __forceinline__ half2 fld(const uint32_t v) {
        constexpr uint32_t M = O == 0 ? 0x6400u : O == 1 ? 0x6000u : O == 3 ? 0x5800u : O == 4 ? 0x5400u : O == 6 ? 0x4C00u : 0x4800u;
        constexpr float S = O == 0 ? 1028.0f : O == 1 ? 516.0f : O == 3 ? 132.0f : O == 4 ? 68.0f : O == 6 ? 20.0f : 12.0f;
        static_assert(O == 0 || O == 1 || O == 3 || O == 4 || O == 6 || O == 7, "q3x field offset");
        return __hsub2(as_h2(lop_am<(7u << O) * 0x10001u, M * 0x10001u>(v)), __float2half2_rn(S));
    }
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        if constexpr (K == 0) {
            w[0] = fld<0>(r.A); w[1] = fld<3>(r.A); w[2] = fld<6>(r.A); w[3] = fld<0>(r.A >> 9);
        } else if constexpr (K == 1) {
            w[0] = fld<3>(r.A >> 9); w[1] = fld<1>(r.B); w[2] = fld<4>(r.B); w[3] = fld<7>(r.B);
        } else if constexpr (K == 2) {
            const uint32_t t = r.B >> 9;
            w[0] = fld<1>(t); w[1] = fld<4>(t); w[2] = fld<1>(r.H); w[3] = fld<4>(r.H);
        } else {
            const uint32_t t = r.H >> 9;
            w[0] = fld<7>(r.H); w[1] = fld<1>(t); w[2] = fld<4>(t);
            uint32_t z = lop_am<0x00010001u, 0x64006400u>(r.B);
            z = or_and(z, r.H << 1, 0x00020002u);
            z = or_and(z, r.A >> 13, 0x00040004u);
            w[3] = __hsub2(as_h2(z), __float2half2_rn(1028.0f));
        }
    }
};

// q3r <-> q3x in place (the 12-byte group records of every row; matvec_wrm_q3x.cu)
bool q3x_repack(void * d, int64_t nrows, int64_t n_in, size_t row_bytes, bool to_x, cudaStream_t s);
// T = 1..8 columns on q3x weights (P100E_MV_Q3_H16=2)
bool wrm_run_q3x(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
