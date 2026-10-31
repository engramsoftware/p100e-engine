// p100e fast: q6x, a load-time bit repack of the q6r3 Q6_K layout for a cheaper decode (P100E_Q6_REPACK).
// Same planes, same sizes, same addresses as q6r3 (ql plane 16 B per group at 16G, qh plane 8 B per
// group at 128nb + 8G, sc plane, d plane): only the 192 bits of ql + qh of each 32-value group are permuted, in place,
// so the VRAM use is unchanged and the GEMV issues exactly the same loads.
//
// Decode cost per group (16 half2 pairs, one row): q6r3 needs 16 + 16 LOP3, 18 shifts, 16 HSUB2 = 66; q6x needs
// 20 LOP3, 10 shifts, 16 HSUB2 = 46. The dequantized values are the same fp16 numbers (q - 32, exact), paired with the
// same activation slots in the same chunk order, so the HFMA2 chains, the dec_q6h F = 2 tail and the bits are unchanged.
//
// Pairs: chunk K, slot s (pair p = 4K + s) is the half2 (lo, hi) = values (v, v + 2) of the group, q6r2 numbering
// (value j = low nibble of ql byte j, value 16 + j = high nibble), with v = 16 (s & 1) + 4K + (s >> 1)
// (dec_q6r3::chunk: w[0] = (4K, 4K+2), w[1] = (16+4K, 18+4K), w[2] = (4K+1, 4K+3), w[3] = (17+4K, 19+4K)).
// Every pair keeps its lo value in bits 0..15 and its hi value at the same bits + 16 of the same word(s).
// Words W0..W3 = the 16 ql bytes of the group, W4 = qh bytes 0..3, W5 = qh bytes 4..7. Fields per 16-bit lane:
//   A_i (i = 0..5): W_i bits 0..5             decode lop3((W & 0x003f003f) | 0x64006400) - 1056        (2 instr)
//   H_i (i = 0..5): W_i bits 10..15           t = W >> 6; lop3((t & 0x03f003f0) | 0x54005400) - 96    (3)
//   S_r (r = 0..3): W_r bits 6..9 = v & 15, W_{4 + r/2} bits 6 + 2(r & 1) .. +1 = v >> 4
//                   t = W_r >> 6 (shared with H_r), p = W_{4+r/2} >> (2 + 2(r & 1));
//                   ((t & 0x000f000f) | 0x64006400) | (p & 0x00300030) - 1056                      (4)
// Chunk K -> fields: K = 0: A0 A1 A2 A3; K = 1: H0 S0 H1 S1; K = 2: H2 S2 H3 S3; K = 3: A4 A5 H4 H5 (each shifted view
// is used inside one chunk only, so it is not kept live across chunks).
#pragma once
#include "matvec_dec_q6h.cuh"

namespace p100e::fast {

// field of chunk K, slot s: kind 0 = A, 1 = H, 2 = S; idx = word (A, H) or r (S)
static __host__ __device__ __forceinline__ void q6x_field(const int K, const int s, int & kind, int & idx) {
    if (K == 0)      { kind = 0; idx = s; }
    else if (K == 3) { kind = s < 2 ? 0 : 1; idx = 4 + (s & 1); }
    else             { const int r = 2*(K - 1) + (s >> 1); kind = (s & 1) ? 2 : 1; idx = r; }
}
static __host__ __device__ __forceinline__ int q6x_pair_v(const int K, const int s) { return 16*(s & 1) + 4*K + (s >> 1); }

// the 32 6-bit values of a q6r3 group (ql words QL[4], qh words QH[2]) - the q6r_direct_k expression
static __host__ __device__ __forceinline__ void q6x_vals_from_q6r3(const uint32_t (&QL)[4], const uint32_t (&QH)[2], uint8_t (&v)[32]) {
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int b = l & 15, u = l & 15;
        const int lo = (QL[b >> 2] >> (8*(b & 3) + 4*(l >> 4))) & 0xF;
        const int pos = 16*((u & 3) >> 1) + 2*(2*(u >> 2) + (u & 1));   // = q6r3_pos(u) (matvec_pack_body.inc)
        const int hi = (QH[l >> 4] >> pos) & 3;
        v[l] = (uint8_t) (lo | (hi << 4));
    }
}
static __host__ __device__ __forceinline__ void q6r3_from_vals(const uint8_t (&v)[32], uint32_t (&QL)[4], uint32_t (&QH)[2]) {
    QL[0] = QL[1] = QL[2] = QL[3] = 0u; QH[0] = QH[1] = 0u;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int b = l & 15, u = l & 15;
        const int pos = 16*((u & 3) >> 1) + 2*(2*(u >> 2) + (u & 1));
        QL[b >> 2] |= (uint32_t) (v[l] & 0xF) << (8*(b & 3) + 4*(l >> 4));
        QH[l >> 4] |= (uint32_t) (v[l] >> 4) << pos;
    }
}
// q6x words W[6] <-> the 32 values
static __host__ __device__ __forceinline__ void q6x_pack(const uint8_t (&v)[32], uint32_t (&W)[6]) {
#pragma unroll
    for (int i = 0; i < 6; ++i) W[i] = 0u;
#pragma unroll
    for (int K = 0; K < 4; ++K)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kind, idx;
            q6x_field(K, s, kind, idx);
            const int v0 = q6x_pair_v(K, s);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t x = v[v0 + 2*h];
                const int ls = 16*h;
                if (kind == 0)      W[idx] |= x << ls;
                else if (kind == 1) W[idx] |= x << (ls + 10);
                else {
                    W[idx] |= (x & 15u) << (ls + 6);
                    W[4 + (idx >> 1)] |= (x >> 4) << (ls + 6 + 2*(idx & 1));
                }
            }
        }
}
static __host__ __device__ __forceinline__ void q6x_unpack(const uint32_t (&W)[6], uint8_t (&v)[32]) {
#pragma unroll
    for (int K = 0; K < 4; ++K)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kind, idx;
            q6x_field(K, s, kind, idx);
            const int v0 = q6x_pair_v(K, s);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ls = 16*h;
                uint32_t x;
                if (kind == 0)      x = (W[idx] >> ls) & 63u;
                else if (kind == 1) x = (W[idx] >> (ls + 10)) & 63u;
                else x = ((W[idx] >> (ls + 6)) & 15u) | (((W[4 + (idx >> 1)] >> (ls + 6 + 2*(idx & 1))) & 3u) << 4);
                v[v0 + 2*h] = (uint8_t) x;
            }
        }
}

static __device__ __forceinline__ uint32_t q6x_lopA(const uint32_t v) {   // (v & 0x003f003f) | 0x64006400
    uint32_t r;
    asm("lop3.b32 %0, %1, 0x003f003f, 0x64006400, 0xea;" : "=r"(r) : "r"(v));
    return r;
}
static __device__ __forceinline__ uint32_t q6x_lopH(const uint32_t v) {   // (v & 0x03f003f0) | 0x54005400
    uint32_t r;
    asm("lop3.b32 %0, %1, 0x03f003f0, 0x54005400, 0xea;" : "=r"(r) : "r"(v));
    return r;
}
template <int N>
static __device__ __forceinline__ uint32_t q6x_shr(const uint32_t v) {
    uint32_t r;
    asm("shr.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "n"(N));
    return r;
}

// dec_q6h F = 2 (load, prep, fin_acc unchanged) with the q6x chunk decode
template <int LP, int VA>
struct dec_q6x : dec_q6h<LP, VA, 2> {
    using B = dec_q6h<LP, VA, 2>;
    template <int L> using rebind = dec_q6x<L, VA>;
    using raw = typename B::raw;
    __device__ __forceinline__ explicit dec_q6x(const int lane) : B(lane) {}
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        const half2 m_lo = __float2half2_rn(1056.0f);   // 1024 + 32
        const half2 m_hi = __float2half2_rn(  96.0f);   //   64 + 32
        if constexpr (K == 0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) w[s] = __hsub2(as_h2(q6x_lopA(r.q[s])), m_lo);
        } else if constexpr (K == 3) {
            w[0] = __hsub2(as_h2(q6x_lopA(r.ha)), m_lo);
            w[1] = __hsub2(as_h2(q6x_lopA(r.hb)), m_lo);
            w[2] = __hsub2(as_h2(q6x_lopH(q6x_shr<6>(r.ha))), m_hi);
            w[3] = __hsub2(as_h2(q6x_lopH(q6x_shr<6>(r.hb))), m_hi);
        } else {
            constexpr int r0 = 2*(K - 1);
            const uint32_t hp = K == 1 ? r.ha : r.hb;   // the donor word of S_r0, S_r0+1
            const uint32_t t0 = q6x_shr<6>(r.q[r0]), t1 = q6x_shr<6>(r.q[r0 + 1]);
            w[0] = __hsub2(as_h2(q6x_lopH(t0)), m_hi);
            w[1] = __hsub2(as_h2(or_and(lop_lo(t0), q6x_shr<2>(hp), 0x00300030u)), m_lo);
            w[2] = __hsub2(as_h2(q6x_lopH(t1)), m_hi);
            w[3] = __hsub2(as_h2(or_and(lop_lo(t1), q6x_shr<4>(hp), 0x00300030u)), m_lo);
        }
    }
};

} // namespace p100e::fast
