// p100e fast: dec_iq4xs, the IQ4_XS decoder of the warp-rows multi-column kernel mv_wrm (matvec_wrm.cuh),
// behind P100E_MV_IQ4XS_WRM (matvec.cu routes it, docs/FLAGS.md).
//
// Weights: the untouched GGUF block_iq4_xs rows (LAYOUT_KQRAW, no repack): a 136-byte super-block of 256 values =
// [d f16][scales_h u16][scales_l 4 B][qs 128 B]; sub-block (= a16 group) g of super-block sb is qs bytes 16g..16g+15,
// byte j = idx(v[j]) | idx(v[j + 16]) << 4, value = d * (ls - 32) * kvalues_iq4nl[idx],
// ls = ((scales_l[g/2] >> 4(g & 1)) & 15) | (((scales_h >> 2g) & 3) << 4). Group t of a row (sb = t >> 3, g = t & 7)
// therefore sits at byte 136 sb + 16 g + 8 = 16 t + 8 (t >> 3) + 8, 8-byte aligned: two 8-byte loads plus the 8-byte
// header of its super-block (the 8 lanes of a super-block read the same header: one sector). g = t & 7 = lane & 7 for
// every group a lane visits, so the scale shifts are per-lane constants.
// No repack: a repack (16-byte code loads, pre-ordered nibbles) would save ~1 instruction per 8 weights but needs a new
// layout in the prefill unpack (matvec_unpack.cu, tp_model.cu packed flags); not worth the blast radius.
//
// Decode of one 32-bit code word (8 indices) without shared memory, the 16-entry table in 4 registers (byte i of
// T0..T3 = kvalues_iq4nl[i] + 127, so all table bytes are 0..240):
//   qp = prmt(q, q, 0x3120)                 bytes b0 b2 b1 b3: low 16 bits = the indices of a16 slots (4K, 4K+1),
//                                           high 16 bits = slots (4K+2, 4K+3) (see chunk)
//   m  = qp & 0x77777777                    low 3 bits of each index (prmt byte selectors, msb 0 = no sign mode)
//   s  = ((qp >> 1) & 0x44444444) | 0x32103210   per byte: lo table (n) or hi table (n + 4) by bit 3 of the index
//   r  = prmt(prmt(T0, T1, m), prmt(T2, T3, m), s)    4 table bytes; the same with m >> 16, s >> 16
//   w  = prmt(r, 0x64, sel) - 1151          two table bytes as fp16 1024 + byte, minus 1024 + 127: exactly kvalue
// = 20 instructions per 8 weights (6 + 6 + 4 prmt/lop/shift, 4 HSUB2), the HFMA2s of the columns on top.
//
// Tail (kAcc): one scale per group, so the two fp16 chains are folded in fp16 before the single half -> f32
// conversion (as dec_q4r): acc = fma(yd * s, f32((se + so).x + (se + so).y), acc), s = d * (ls - 32) exact in f32.
// Range: |a16| <= 1, |kvalue| <= 127: a chain (8 HFMA2 lanes x 2 products) <= 2032, the fold <= 4064 < 65504.
// Every geometry / NC sums a (row, column) the same way (mv_wrm), so rows are T-invariant; the order differs from the
// legacy kq-iq4xs kernel (matvec_kq.cu: fp16 chains of the (j, j + 16) pairs, f32 per chain, 2 warps per row): equal
// within float tolerance, not bit for bit.
#pragma once
#include "matvec_dec.cuh"

namespace p100e::fast {

static __device__ __forceinline__ uint32_t ix_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
template <uint32_t SEL>
static __device__ __forceinline__ uint32_t ix_prmti(const uint32_t a, const uint32_t b) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL));
    return r;
}
template <uint32_t MASK>
static __device__ __forceinline__ uint32_t ix_and(const uint32_t a) {   // a & MASK
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, 0, 0xc0;" : "=r"(r) : "r"(a), "n"(MASK));
    return r;
}
template <uint32_t MASK>
static __device__ __forceinline__ uint32_t ix_andor(const uint32_t a, const uint32_t c) {   // (a & MASK) | c
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "n"(MASK), "r"(c));
    return r;
}
template <int N>
static __device__ __forceinline__ uint32_t ix_shr(const uint32_t v) {
    uint32_t r;
    asm("shr.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "n"(N));
    return r;
}

template <int LP>
struct dec_iq4xs {
    template <int L> using rebind = dec_iq4xs<L>;
    static constexpr bool kAcc = true;
    // table (kvalues_iq4nl + 127, little-endian bytes), the fp16 exponent byte, the select-selector base
    static constexpr uint32_t kT0 = 0x3E2C1700u, kT1 = 0x75695C4Eu, kT2 = 0xA5988C80u, kT3 = 0xF0D8C4B4u;
    static constexpr uint32_t kMag = 0x64646464u, kSel = 0x32103210u;
    uint32_t shl, shh, cg, t0, t1, t2, t3, mg, sb;
    // q: the 16 code bytes of the group; h0 = d | scales_h << 16, h1 = scales_l; T/M/S: the pinned constants (copies of
    // the decoder's registers, so the static chunk<K>() sees them in registers instead of re-materializing them)
    struct raw { uint32_t q[4]; uint32_t h0, h1; uint32_t T[4], M, S; };
    __device__ __forceinline__ explicit dec_iq4xs(const int lane) {
        const int g = lane & 7;
        shl = 4*g;          // scales_l nibble of group g at bit 4g of h1
        shh = 12 + 2*g;     // scales_h bits 2g, 2g+1 (h0 bits 16 + 2g ..) -> bits 4, 5
        cg  = 16*g + 8;     // the group's 16 code bytes after the 8-byte header
        t0 = kT0; t1 = kT1; t2 = kT2; t3 = kT3; mg = kMag; sb = kSel;
    }
    __device__ __forceinline__ void pin() {
        asm volatile("" : "+r"(shl), "+r"(shh), "+r"(cg), "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(mg), "+r"(sb));
    }
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int /*nb*/) const {
        // 136 sb = 17 (t & ~7) as shift + add (no XMAD pair, no sign extension); the code at + 16 g + 8 (per lane)
        const uint32_t tb = (uint32_t) t & ~7u;
        const uint32_t ho = (tb << 4) + tb;
        const uint2 h = wld<LP>((const uint2 *) (xr + ho));
        const uint2 * cp = (const uint2 *) (xr + (ho + cg));
        const uint2 a = wld<LP>(cp), b = wld<LP>(cp + 1);
        r.h0 = h.x; r.h1 = h.y;
        r.q[0] = a.x; r.q[1] = a.y; r.q[2] = b.x; r.q[3] = b.y;
        r.T[0] = t0; r.T[1] = t1; r.T[2] = t2; r.T[3] = t3; r.M = mg; r.S = sb;
    }
    struct sc { float d; };
    __device__ __forceinline__ sc prep(const raw & r) const {
        const uint32_t a = r.h1 >> shl;
        const uint32_t b = r.h0 >> shh;
        // float bits 2^23 + ls: minus (2^23 + 32) = ls - 32 exactly (no I2F)
        const uint32_t bits = ix_andor<0x0000000Fu>(a, ix_andor<0x00000030u>(b, 0x4B000000u));
        const float fl = __uint_as_float(bits) - 8388640.0f;
        const uint16_t dbits = (uint16_t) (r.h0 & 0xFFFFu);
        sc s;
        s.d = __fmul_rn(__half2float(*((const half *) &dbits)), fl);   // exact: 11-bit mantissa x 6-bit integer
        return s;
    }
    // chunk K = a16 slots 4K..4K+3: w[0] = (v[4K], v[4K+2]), w[1] = (v[16+4K], v[18+4K]), w[2] = (v[4K+1], v[4K+3]),
    // w[3] = (v[17+4K], v[19+4K]). Code word K = bytes 4K..4K+3 = nibbles v[4K], v[16+4K], v[4K+1], v[17+4K], v[4K+2],
    // v[18+4K], v[4K+3], v[19+4K]; qp = bytes (0, 2, 1, 3) puts v[4K], v[16+4K], v[4K+2], v[18+4K] in the low half.
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        const half2 mag = __float2half2_rn(1151.0f);   // 1024 + 127
        const uint32_t q  = r.q[K];
        const uint32_t qp = ix_prmti<0x3120u>(q, q);
        const uint32_t m  = ix_and<0x77777777u>(qp);
        const uint32_t s  = ix_andor<0x44444444u>(ix_shr<1>(qp), r.S);
        const uint32_t mh = ix_shr<16>(m), sh = ix_shr<16>(s);
        const uint32_t ra = ix_prmt(ix_prmt(r.T[0], r.T[1], m),  ix_prmt(r.T[2], r.T[3], m),  s);
        const uint32_t rb = ix_prmt(ix_prmt(r.T[0], r.T[1], mh), ix_prmt(r.T[2], r.T[3], mh), sh);
        w[0] = __hsub2(as_h2(ix_prmti<0x4240u>(ra, r.M)), mag);
        w[1] = __hsub2(as_h2(ix_prmti<0x4341u>(ra, r.M)), mag);
        w[2] = __hsub2(as_h2(ix_prmti<0x4240u>(rb, r.M)), mag);
        w[3] = __hsub2(as_h2(ix_prmti<0x4341u>(rb, r.M)), mag);
    }
    static __device__ __forceinline__ float fin_acc(const float acc, const half2 se, const half2 so, const sc & s,
                                                    const float yd, const float /*ys*/) {
        const half2 h = __hadd2(se, so);
        const float f = __half2float(__hadd(__low2half(h), __high2half(h)));
        return fmaf(__fmul_rn(yd, s.d), f, acc);
    }
};

// T = 1..8 columns on raw IQ4_XS rows (matvec_wrm_iq4xs.cu); false = not handled (n_in % 256 or row stride % 8)
bool wrm_run_iq4xs(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
