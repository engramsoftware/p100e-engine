// p100e fast: grouped expert GEMV (MoE) for Q6_K weights in the q6r2 / q6r3 layouts (LAYOUT_Q6R2 / LAYOUT_Q6R3,
// repacked by pack_weight: row = [ql2 16 B per 32-value group][qh2 8 B per group][int8 scales 2 B per group][f16 d 2 B per
// 256-value block], 210 B per 256 values; q6r3 = q6r2 with the 8 qh2 bytes of each group bit-permuted) on a16
// activations (aq / ads, matvec_a16.cu). G groups (mv_group {w, col, out}) of nc = 1..8 consecutive a16 columns per
// launch, the weight rows read once per group.
// Qwen4-35B-A3B UD-Q6_K experts with pack_weight's default settings: ffn_down 512 -> 2048 rows has rb = 420 (rb % 8 = 4)
// -> q6r2; ffn_gate / up 2048 -> 512 rows has rb = 1680 (rb % 16 = 0) -> q6r3. (q6x = P100E_Q6_REPACK=1 is not read here:
// q6r_grouped_ok refuses it. P100E_MV_OLD_LAYOUTS=1 makes the 2048 rows q6r2 too; that works, on the 4-byte loads.)
//
// Numerics: per (row, group) the same half2 weights (q - 32, exact), the same two HFMA2 chains (even slots / odd slots,
// slot order, from 0), the same fp32 tail and the same per-row sum order as the dense GEMV the engine runs today on
// these weights, so a column's result is BITWISE the dense matvec_prequantized of that expert on that column:
//   - q6r3 (rb % 8 == 0): mv_wrm + dec_q6h<F = 2> (P100E_MV_Q6_H16 = 2, the default): lane l of 32 sums groups l, l + 32,
//     .. with acc = fma(yd * 4d, f32(h.lo + h.hi), acc), h = so * sco/4 + se * sce/4 in fp16, then the xor tree 16..1.
//   - q6r2 with rb % 8 != 0: the legacy mul_mat_vec_kq<Q6_K, r2> (matvec_kq.cu): lane t of 32 (one warp per row when
//     ng < 64) sums groups t, t + 32, .. with the fp32 tail sumf = fma(yd, fma(sce, fe.x + fe.y, sco * (fo.x + fo.y)), sumf)
//     (the contraction ptxas chose there, read off its SASS), then the xor tree. With ng <= 16 its lanes >= ng add
//     exact zeros; here a row uses LG = 16 lanes and the tree 8..1, the same values.
// The test (tests/fast_q6r_grouped_test.cu) checks every output against the dense launch bit for bit.
//
// Bound: one 32-value group of one row is 26.25 weight bytes (16 ql + 8 qh + 2 scales + 2/8 d). Per (row, group) the
// decode is ~70 integer / HSUB2 ops once per group launch; per (row, group, column) 16 HFMA2 + the tail (q6r3 6 ops,
// q6r2 ~11) + 5 activation loads. Issue (56 SMs x 4 x 1.33 GHz = 2.98e11 warp-instr/s) vs DRAM (700 GB/s = 26.7e9
// row-groups/s): nc = 1 ~100 instr per row-group -> ~3x headroom, memory-bound; nc = 8 ~330 -> about even, issue-bound
// at the margin ().
//
// Thread mapping: a row group = LG lanes x R rows; lane lt of the group owns the 32-value groups t = lt, lt + LG, ..
// (< ng) of the group's R rows: one 16-byte ql record (q6r3: one LDG.128; q6r2: 4 x LDG.32, its rows are only 4-byte
// aligned), one 8-byte qh record, one scale pair and the block's d per (row, group). Every weight byte is read by one
// load instruction (d by the 8 lanes of its block in the same instruction). LG = 16 when ng <= 16, else 32; it depends on
// ng only, never on nc, and R (rows per lane, chosen by nc for registers) does not change any sum: column c of an
// nc-group is bitwise the nc = 1 launch on it.
#include "matvec.cuh"
#include "matvec_internal.cuh"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace p100e::fast {

namespace q6g {

constexpr int NT = 128;   // threads per block

static __device__ __forceinline__ uint32_t ld32(const char * p) {
    uint32_t r; asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
static __device__ __forceinline__ uint2 ld64(const char * p) {
    uint2 r; asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
static __device__ __forceinline__ uint4 ld128(const char * p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
static __device__ __forceinline__ uint32_t ld16(const char * p) {
    uint32_t r; asm("ld.global.nc.u16 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
static __device__ __forceinline__ float ldh(const char * p) {   // f16 -> f32
    float r;
    asm("{\n\t.reg .b16 h;\n\tld.global.nc.b16 h, [%1];\n\tcvt.f32.f16 %0, h;\n\t}" : "=f"(r) : "l"(p));
    return r;
}

// the raw bytes of one (row, group)
struct raw { uint32_t q[4], h[2], sc, d; };

template <int VA>
static __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int nb) {
    const char * qp = xr + 16*t;
    if constexpr (VA == 16) {
        const uint4 v = ld128(qp);
        r.q[0] = v.x; r.q[1] = v.y; r.q[2] = v.z; r.q[3] = v.w;
    } else if constexpr (VA == 8) {
        const uint2 v0 = ld64(qp), v1 = ld64(qp + 8);
        r.q[0] = v0.x; r.q[1] = v0.y; r.q[2] = v1.x; r.q[3] = v1.y;
    } else {
        r.q[0] = ld32(qp); r.q[1] = ld32(qp + 4); r.q[2] = ld32(qp + 8); r.q[3] = ld32(qp + 12);
    }
    const char * hp = xr + 128*nb + 8*t;
    if constexpr (VA >= 8) { const uint2 v = ld64(hp); r.h[0] = v.x; r.h[1] = v.y; }
    else                   { r.h[0] = ld32(hp); r.h[1] = ld32(hp + 4); }
    r.sc = ld16(xr + 192*nb + 2*t);
    r.d  = ld16(xr + 208*nb + 2*(t >> 3));
}

// The 16 half2 weights of a group in the a16 slot order (slot 4k+0 = values 4k, 4k+2; 4k+1 = 16+4k, 16+4k+2;
// 4k+2 = 4k+1, 4k+3; 4k+3 = 16+4k+1, 16+4k+3), q - 32 exactly: the values of dec_q6r2 / dec_q6r3 (matvec_dec.cuh).
// Low nibbles (values 0..15) go to bits 0..3 of 0x6400 halves (1024 + q, minus 1056), high nibbles (16..31) stay at
// bits 4..7 of 0x5400 halves (64 + q/16 * 16 .., minus 96), the two high bits beside them at bits 4..5 / 8..9.
// q6r3: one shift + LOP3 per half2 (dec_q6r3::chunk). q6r2 (value v's hi2 at bits 2v of the 8 qh bytes): one PRMT per
// half2 from 6 shifted copies of the two qh words, then the same LOP3.
template <int LAY>
static __device__ __forceinline__ void decode(const raw & r, uint32_t (&w)[16]) {
    if constexpr (LAY == 3) {
        asm("{\n\t.reg .b32 s, x, y, ml, mh;\n\tmov.b32 ml, 0x64206420;\n\tmov.b32 mh, 0x56005600;\n\t"
#define Q6D3(Q, S0, S1, S2, S3, SA0, SA2, SB1, SB3) \
            "shr.b32 s, " Q ", 8;\n\t" \
            "lop3.b32 x, " Q ", 0x000f000f, 0x64006400, 0xea;\n\t" SA0 \
            "lop3.b32 " S0 ", x, y, 0x00300030, 0xf8;\n\t" \
            "lop3.b32 x, s, 0x000f000f, 0x64006400, 0xea;\n\t" SA2 \
            "lop3.b32 " S2 ", x, y, 0x00300030, 0xf8;\n\t" \
            "lop3.b32 x, " Q ", 0x00f000f0, 0x54005400, 0xea;\n\t" SB1 \
            "lop3.b32 " S1 ", x, y, 0x03000300, 0xf8;\n\t" \
            "lop3.b32 x, s, 0x00f000f0, 0x54005400, 0xea;\n\t" SB3 \
            "lop3.b32 " S3 ", x, y, 0x03000300, 0xf8;\n\t" \
            "sub.rn.f16x2 " S0 ", " S0 ", ml;\n\t" \
            "sub.rn.f16x2 " S1 ", " S1 ", mh;\n\t" \
            "sub.rn.f16x2 " S2 ", " S2 ", ml;\n\t" \
            "sub.rn.f16x2 " S3 ", " S3 ", mh;\n\t"
            // shifts: t0 ha << (4 - 4K), t2 ha << (2 - 4K), t1 hb << (8 - 4K), t3 hb << (6 - 4K)
            Q6D3("%16", "%0", "%1", "%2", "%3",
                 "shl.b32 y, %20, 4;\n\t", "shl.b32 y, %20, 2;\n\t", "shl.b32 y, %21, 8;\n\t", "shl.b32 y, %21, 6;\n\t")
            Q6D3("%17", "%4", "%5", "%6", "%7",
                 "mov.b32 y, %20;\n\t", "shr.b32 y, %20, 2;\n\t", "shl.b32 y, %21, 4;\n\t", "shl.b32 y, %21, 2;\n\t")
            Q6D3("%18", "%8", "%9", "%10", "%11",
                 "shr.b32 y, %20, 4;\n\t", "shr.b32 y, %20, 6;\n\t", "mov.b32 y, %21;\n\t", "shr.b32 y, %21, 2;\n\t")
            Q6D3("%19", "%12", "%13", "%14", "%15",
                 "shr.b32 y, %20, 8;\n\t", "shr.b32 y, %20, 10;\n\t", "shr.b32 y, %21, 4;\n\t", "shr.b32 y, %21, 6;\n\t")
#undef Q6D3
            "}"
            : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]),
              "=&r"(w[8]), "=&r"(w[9]), "=&r"(w[10]), "=&r"(w[11]), "=&r"(w[12]), "=&r"(w[13]), "=&r"(w[14]), "=&r"(w[15])
            : "r"(r.q[0]), "r"(r.q[1]), "r"(r.q[2]), "r"(r.q[3]), "r"(r.h[0]), "r"(r.h[1]));
    } else {
        // slot 4k+0: hi2(4k) = byte k bits 0-1 of h0 -> bits 4-5: byte k of (h0 << 4); hi2(4k+2) = bits 4-5 of byte k of
        //            h0 -> bits 20-21: byte k of h0 into result byte 2. prmt(h0 << 4, h0, k | (4 + k) << 8).
        // slot 4k+2: hi2(4k+1), hi2(4k+3) = bits 2-3, 6-7 of byte k: prmt(h0 << 2, h0 >> 2, same selector).
        // slot 4k+1: hi2(16+4k), hi2(16+4k+2) = bits 0-1, 4-5 of byte k of h1 -> bits 8-9, 24-25:
        //            prmt(h1, h1 >> 4, k << 4 | (4 + k) << 12). slot 4k+3: prmt(h1 >> 2, h1 >> 6, same).
        asm("{\n\t.reg .b32 a4, a2, b2, c4, c2, c6, s, x, y, ml, mh;\n\tmov.b32 ml, 0x64206420;\n\tmov.b32 mh, 0x56005600;\n\t"
            "shl.b32 a4, %20, 4;\n\tshl.b32 a2, %20, 2;\n\tshr.b32 b2, %20, 2;\n\t"
            "shr.b32 c4, %21, 4;\n\tshr.b32 c2, %21, 2;\n\tshr.b32 c6, %21, 6;\n\t"
#define Q6D2(Q, S0, S1, S2, S3, SL, SH) \
            "shr.b32 s, " Q ", 8;\n\t" \
            "lop3.b32 x, " Q ", 0x000f000f, 0x64006400, 0xea;\n\t" \
            "prmt.b32 y, a4, %20, " SL ";\n\t" \
            "lop3.b32 " S0 ", x, y, 0x00300030, 0xf8;\n\t" \
            "lop3.b32 x, s, 0x000f000f, 0x64006400, 0xea;\n\t" \
            "prmt.b32 y, a2, b2, " SL ";\n\t" \
            "lop3.b32 " S2 ", x, y, 0x00300030, 0xf8;\n\t" \
            "lop3.b32 x, " Q ", 0x00f000f0, 0x54005400, 0xea;\n\t" \
            "prmt.b32 y, %21, c4, " SH ";\n\t" \
            "lop3.b32 " S1 ", x, y, 0x03000300, 0xf8;\n\t" \
            "lop3.b32 x, s, 0x00f000f0, 0x54005400, 0xea;\n\t" \
            "prmt.b32 y, c2, c6, " SH ";\n\t" \
            "lop3.b32 " S3 ", x, y, 0x03000300, 0xf8;\n\t" \
            "sub.rn.f16x2 " S0 ", " S0 ", ml;\n\t" \
            "sub.rn.f16x2 " S1 ", " S1 ", mh;\n\t" \
            "sub.rn.f16x2 " S2 ", " S2 ", ml;\n\t" \
            "sub.rn.f16x2 " S3 ", " S3 ", mh;\n\t"
            Q6D2("%16", "%0",  "%1",  "%2",  "%3",  "0x0400", "0x4000")
            Q6D2("%17", "%4",  "%5",  "%6",  "%7",  "0x0501", "0x5010")
            Q6D2("%18", "%8",  "%9",  "%10", "%11", "0x0602", "0x6020")
            Q6D2("%19", "%12", "%13", "%14", "%15", "0x0703", "0x7030")
#undef Q6D2
            "}"
            : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]),
              "=&r"(w[8]), "=&r"(w[9]), "=&r"(w[10]), "=&r"(w[11]), "=&r"(w[12]), "=&r"(w[13]), "=&r"(w[14]), "=&r"(w[15])
            : "r"(r.q[0]), "r"(r.q[1]), "r"(r.q[2]), "r"(r.q[3]), "r"(r.h[0]), "r"(r.h[1]));
    }
}

// column-independent scales of a (row, group). F = 2 (q6r3, dec_q6h<.., 2>::prep): h = (sce/4, sco/4) in fp16 from the
// int8 pair without I2F, e = 4d. F = 0 (q6r2, the legacy tail): e = d * sce, o = d * sco (exact in fp32).
struct pre { uint32_t h; float e, o; };
template <int F>
static __device__ __forceinline__ pre prep(const raw & r) {
    pre p;
    if constexpr (F == 2) {
        asm("{\n\t.reg .b32 u, k;\n\t.reg .b16 dh;\n\t"
            "xor.b32 u, %3, 0x8080;\n\t"
            "prmt.b32 u, u, 0x64006400, 0x7150;\n\t"
            "mov.b32 k, 0x64806480;\n\tsub.rn.f16x2 u, u, k;\n\t"
            "mov.b32 k, 0x34003400;\n\tmul.rn.f16x2 %0, u, k;\n\t"
            "cvt.u16.u32 dh, %4;\n\t"
            "cvt.f32.f16 %1, dh;\n\t"
            "mul.rn.f32 %1, %1, 0f40800000;\n\t"
            "mov.f32 %2, 0f00000000;\n\t}"
            : "=&r"(p.h), "=&f"(p.e), "=&f"(p.o) : "r"(r.sc), "r"(r.d));
    } else {
        asm("{\n\t.reg .b16 dh;\n\t.reg .f32 d, a, b;\n\t.reg .s32 s0, s1;\n\t"
            "cvt.u16.u32 dh, %4;\n\t"
            "cvt.f32.f16 d, dh;\n\t"
            "bfe.s32 s0, %3, 0, 8;\n\t"
            "bfe.s32 s1, %3, 8, 8;\n\t"
            "cvt.rn.f32.s32 a, s0;\n\t"
            "cvt.rn.f32.s32 b, s1;\n\t"
            "mul.rn.f32 %1, d, a;\n\t"
            "mul.rn.f32 %2, d, b;\n\t"
            "mov.b32 %0, 0;\n\t}"
            : "=&r"(p.h), "=&f"(p.e), "=&f"(p.o) : "r"(r.sc), "r"(r.d));
    }
    return p;
}

// acc + the group's contribution for one column: the two HFMA2 chains (se: even slots, so: odd slots, slot order,
// from 0) and the F tail, all .rn PTX.
#define Q6G_CHAINS \
        "mov.b32 e, 0;\n\tmov.b32 o, 0;\n\t" \
        "fma.rn.f16x2 e, %1, %17, e;\n\tfma.rn.f16x2 o, %2, %18, o;\n\tfma.rn.f16x2 e, %3, %19, e;\n\tfma.rn.f16x2 o, %4, %20, o;\n\t" \
        "fma.rn.f16x2 e, %5, %21, e;\n\tfma.rn.f16x2 o, %6, %22, o;\n\tfma.rn.f16x2 e, %7, %23, e;\n\tfma.rn.f16x2 o, %8, %24, o;\n\t" \
        "fma.rn.f16x2 e, %9, %25, e;\n\tfma.rn.f16x2 o, %10, %26, o;\n\tfma.rn.f16x2 e, %11, %27, e;\n\tfma.rn.f16x2 o, %12, %28, o;\n\t" \
        "fma.rn.f16x2 e, %13, %29, e;\n\tfma.rn.f16x2 o, %14, %30, o;\n\tfma.rn.f16x2 e, %15, %31, e;\n\tfma.rn.f16x2 o, %16, %32, o;\n\t"
#define Q6G_IN(W, A) \
          "r"(W[0]), "r"(W[1]), "r"(W[2]), "r"(W[3]), "r"(W[4]), "r"(W[5]), "r"(W[6]), "r"(W[7]), \
          "r"(W[8]), "r"(W[9]), "r"(W[10]), "r"(W[11]), "r"(W[12]), "r"(W[13]), "r"(W[14]), "r"(W[15]), \
          "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]), \
          "r"(A[8]), "r"(A[9]), "r"(A[10]), "r"(A[11]), "r"(A[12]), "r"(A[13]), "r"(A[14]), "r"(A[15])
template <int F>
static __device__ __forceinline__ float dot(const uint32_t (&w)[16], const uint32_t (&a)[16], const pre & p, const float yd,
                                            const float acc) {
    float r;
    if constexpr (F == 2) {
        // dec_q6h<.., 2>::fin_acc: h = so * (sco/4) + se * (sce/4) (fp16), f = f32(h.lo + h.hi), acc = fma(yd * 4d, f, acc)
        asm("{\n\t.reg .b32 e, o, bl, bh;\n\t.reg .f16 x, y;\n\t.reg .f32 t, u;\n\t"
            Q6G_CHAINS
            "mov.b32 {x, y}, %33;\n\tmov.b32 bl, {x, x};\n\tmov.b32 bh, {y, y};\n\t"
            "mul.rn.f16x2 e, e, bl;\n\t"
            "fma.rn.f16x2 e, o, bh, e;\n\t"
            "mov.b32 {x, y}, e;\n\t"
            "add.rn.f16 x, x, y;\n\t"
            "cvt.f32.f16 t, x;\n\t"
            "mul.rn.f32 u, %35, %34;\n\t"
            "fma.rn.f32 %0, u, t, %36;\n\t}"
            : "=f"(r) : Q6G_IN(w, a), "r"(p.h), "f"(p.e), "f"(yd), "f"(acc));
    } else {
        // mul_mat_vec_kq<Q6_K, r2> (matvec_kq.cu) as compiled: sumf = fma(yd, fma(sce, fe.x + fe.y, sco * (fo.x + fo.y)), sumf)
        asm("{\n\t.reg .b32 e, o;\n\t.reg .f16 x, y;\n\t.reg .f32 fa, fb, fc, fd, se, so, t;\n\t"
            Q6G_CHAINS
            "mov.b32 {x, y}, e;\n\tcvt.f32.f16 fa, x;\n\tcvt.f32.f16 fb, y;\n\t"
            "mov.b32 {x, y}, o;\n\tcvt.f32.f16 fc, x;\n\tcvt.f32.f16 fd, y;\n\t"
            "add.rn.f32 se, fa, fb;\n\tadd.rn.f32 so, fc, fd;\n\t"
            "mul.rn.f32 t, %34, so;\n\t"
            "fma.rn.f32 t, %33, se, t;\n\t"
            "fma.rn.f32 %0, %35, t, %36;\n\t}"
            : "=f"(r) : Q6G_IN(w, a), "f"(p.e), "f"(p.o), "f"(yd), "f"(acc));
    }
    return r;
}
#undef Q6G_CHAINS
#undef Q6G_IN

// The xor tree of one column's R row sums over the W lanes of a row group, transposed (as q8r_grouped's reduce4): level 1
// (xor W/2) keeps the upper rows in the upper half, level 2 (R = 4, xor W/4) the odd row in its upper quarter, then a
// plain butterfly. Each add is the add of warp_reduce_sum's tree at that level (16, 8, .. 1 for W = 32), so every row
// gets the bits of the butterfly. Row 2*h1 + h2 (R = 4) / h1 (R = 2) ends in segment lane h1*W/2 + h2*W/4.
template <int W, int R>
static __device__ __forceinline__ float reduce(const float (&v)[R], const bool h1, const bool h2) {
    float k;
    int m0;
    if constexpr (R == 4) {
        float k0 = h1 ? v[2] : v[0], k1 = h1 ? v[3] : v[1];
        const float o0 = h1 ? v[0] : v[2], o1 = h1 ? v[1] : v[3];
        k0 = __fadd_rn(k0, __shfl_xor_sync(0xffffffffu, o0, W/2, 32));
        k1 = __fadd_rn(k1, __shfl_xor_sync(0xffffffffu, o1, W/2, 32));
        k = h2 ? k1 : k0;
        const float o = h2 ? k0 : k1;
        k = __fadd_rn(k, __shfl_xor_sync(0xffffffffu, o, W/4, 32));
        m0 = W/8;
    } else if constexpr (R == 2) {
        k = h1 ? v[1] : v[0];
        const float o = h1 ? v[0] : v[1];
        k = __fadd_rn(k, __shfl_xor_sync(0xffffffffu, o, W/2, 32));
        m0 = W/4;
    } else {
        k = v[0];
        m0 = W/2;
    }
#pragma unroll
    for (int m = m0; m > 0; m >>= 1) k = __fadd_rn(k, __shfl_xor_sync(0xffffffffu, k, m, 32));
    return k;
}

// rows per lane by nc (registers: the decoded weights of R rows, 16 R, + nc x R accumulators); R never changes a sum
template <int NC> struct rows_of { static constexpr int R = NC <= 2 ? 4 : NC <= 5 ? 2 : 1; };

#ifndef Q6RG_MINB
#define Q6RG_MINB 4
#endif
// the Qwen4-shape kernels: min blocks per SM, rows per lane (q6r3 gate / up: 32 lanes x 2 groups x R3 rows; q6r2 down:
// 16 lanes x 1 group x R2 rows). R never changes a sum (bits), only registers / loads in flight
#ifndef Q6RG_CT_MINB
#define Q6RG_CT_MINB 4
#endif
#ifndef Q6RG_R3
#define Q6RG_R3 2
#endif
#ifndef Q6RG_R2
#define Q6RG_R2 4
#endif

// LAY 2 / 3 (q6r2 / q6r3), VA = weight load width (q6r2: 4, q6r3: 8 or 16), F = tail (q6r2 0, q6r3 2), LG lanes per row
// (16 when ng <= 16, else 32), MG groups per lane held at once (1, 2: all loads issued first; 0: a loop over the groups)
template <int LAY, int VA, int F, int LG, int MG, int NC>
static __global__ void __launch_bounds__(NT, NC >= 6 ? 3 : Q6RG_MINB)
q6r_grouped(const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
            float * __restrict__ dst, const int ng, const int nrows, const int row_bytes) {
    constexpr int R  = rows_of<NC>::R;
    constexpr int RG = NT/LG;   // row groups per block
    const int tid = threadIdx.x;
    const int rg = tid / LG, lt = tid % LG;
    const int row0 = (blockIdx.x*RG + rg)*R;
    const mv_group gr = tab[blockIdx.y];
    const char * const wb = (const char *) gr.w;
    const int nb = ng/8;
    const bool h1 = lt & (LG/2), h2 = lt & (LG/4);
    const bool wr = lt % (LG/R) == 0;
    const int  r  = R == 4 ? 2*(int) h1 + (int) h2 : R == 2 ? (int) h1 : 0;

    const char * xr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) xr[i] = wb + (size_t) min(row0 + i, nrows - 1)*row_bytes;   // rows past the end: never stored
    // column j's activation of group t: aq + ((col + j)*ng + t)*16 half2, yd = low half of ads[(col + j)*ng + t]
    const char * const pa0 = (const char *) (aq  + (size_t) gr.col*ng*16);
    const char * const pd0 = (const char *) (ads + (size_t) gr.col*ng);
    const long long ca = 64LL*ng, cd = 4LL*ng;

    float acc[NC][R];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) acc[j][i] = 0.0f;

    auto group = [&](const raw (&rw)[R], const int t) {
        uint32_t wu[R][16];
        pre p[R];
#pragma unroll
        for (int i = 0; i < R; ++i) { decode<LAY>(rw[i], wu[i]); p[i] = prep<F>(rw[i]); }
        const char * pa = pa0 + 64LL*t;
        const char * pd = pd0 + 4LL*t;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            uint32_t a[16];
            const uint4 a0 = ld128(pa), a1 = ld128(pa + 16), a2 = ld128(pa + 32), a3 = ld128(pa + 48);
            const float yd = ldh(pd);
            a[0] = a0.x; a[1] = a0.y; a[2]  = a0.z; a[3]  = a0.w; a[4]  = a1.x; a[5]  = a1.y; a[6]  = a1.z; a[7]  = a1.w;
            a[8] = a2.x; a[9] = a2.y; a[10] = a2.z; a[11] = a2.w; a[12] = a3.x; a[13] = a3.y; a[14] = a3.z; a[15] = a3.w;
            pa += ca; pd += cd;
#pragma unroll
            for (int i = 0; i < R; ++i) acc[j][i] = dot<F>(wu[i], a, p[i], yd, acc[j][i]);
        }
    };

    if constexpr (MG > 0) {
        raw rw[MG][R];
#pragma unroll
        for (int m = 0; m < MG; ++m) {
            const int t = lt + m*LG;
            if (t < ng) {
#pragma unroll
                for (int i = 0; i < R; ++i) load<VA>(rw[m][i], xr[i], t, nb);
            }
        }
#pragma unroll
        for (int m = 0; m < MG; ++m) {
            const int t = lt + m*LG;
            if (t < ng) group(rw[m], t);
        }
    } else {
        for (int t = lt; t < ng; t += LG) {
            raw rw[R];
#pragma unroll
            for (int i = 0; i < R; ++i) load<VA>(rw[i], xr[i], t, nb);
            group(rw, t);
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float k = reduce<LG, R>(acc[j], h1, h2);
        if (wr && row0 + r < nrows) dst[((size_t) gr.out + j)*nrows + row0 + r] = k;
    }
}

// ---- the Qwen4 shapes with compile-time geometry (NB blocks per row, RB row bytes): every weight and activation load
// is [base + immediate] from 4 + 2 per-lane base pointers (no per-row / per-column address arithmetic), all R x MG
// (row, group) records are loaded before any math, decoded once, and each column is finished (chains, tail, tree, store)
// before the next: no per-column accumulators, so the registers do not grow with nc.
template <int OFF> static __device__ __forceinline__ uint4 ld128o(const char * p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
template <int OFF> static __device__ __forceinline__ uint2 ld64o(const char * p) {
    uint2 r; asm("ld.global.nc.v2.u32 {%0, %1}, [%2+%3];" : "=r"(r.x), "=r"(r.y) : "l"(p), "n"(OFF)); return r;
}
template <int OFF> static __device__ __forceinline__ uint32_t ld32o(const char * p) {
    uint32_t r; asm("ld.global.nc.u32 %0, [%1+%2];" : "=r"(r) : "l"(p), "n"(OFF)); return r;
}
template <int OFF> static __device__ __forceinline__ uint32_t ld16o(const char * p) {
    uint32_t r; asm("ld.global.nc.u16 %0, [%1+%2];" : "=r"(r) : "l"(p), "n"(OFF)); return r;
}
template <int OFF> static __device__ __forceinline__ float ldho(const char * p) {   // f16 -> f32
    float r;
    asm("{ .reg .b16 h; ld.global.nc.b16 h, [%1+%2]; cvt.f32.f16 %0, h; }" : "=f"(r) : "l"(p), "n"(OFF));
    return r;
}

template <int K> using kc = std::integral_constant<int, K>;
template <class Fn, int... I>
static __device__ __forceinline__ void sfor_(Fn && f, std::integer_sequence<int, I...>) { (f(kc<I>{}), ...); }
template <int N, class Fn>
static __device__ __forceinline__ void sfor(Fn && f) { sfor_(f, std::make_integer_sequence<int, N>{}); }

// row (i), group slot (m) record at immediates: ql i*RB + 16*LG*m, qh i*RB + 8*LG*m, scales i*RB + 2*LG*m, d i*RB + 2*(LG/8)*m
template <int VA, int OQ, int OH, int OS, int OD>
static __device__ __forceinline__ void load_ct(raw & r, const char * pq, const char * ph, const char * ps, const char * pd) {
    if constexpr (VA == 16) {
        const uint4 v = ld128o<OQ>(pq);
        r.q[0] = v.x; r.q[1] = v.y; r.q[2] = v.z; r.q[3] = v.w;
    } else if constexpr (VA == 8) {
        const uint2 v0 = ld64o<OQ>(pq), v1 = ld64o<OQ + 8>(pq);
        r.q[0] = v0.x; r.q[1] = v0.y; r.q[2] = v1.x; r.q[3] = v1.y;
    } else {
        r.q[0] = ld32o<OQ>(pq); r.q[1] = ld32o<OQ + 4>(pq); r.q[2] = ld32o<OQ + 8>(pq); r.q[3] = ld32o<OQ + 12>(pq);
    }
    if constexpr (VA >= 8) { const uint2 v = ld64o<OH>(ph); r.h[0] = v.x; r.h[1] = v.y; }
    else                   { r.h[0] = ld32o<OH>(ph); r.h[1] = ld32o<OH + 4>(ph); }
    r.sc = ld16o<OS>(ps);
    r.d  = ld16o<OD>(pd);
}

template <int LAY, int VA, int F, int LG, int MG, int R, int NB, int RB, int NC>
static __global__ void __launch_bounds__(NT, Q6RG_CT_MINB)
q6r_grouped_ct(const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
               float * __restrict__ dst, const int nrows) {
    constexpr int RG = NT/LG;     // row groups per block
    constexpr int NG = 8*NB;      // groups per row
    static_assert(MG*LG == NG || (MG == 1 && LG >= NG), "q6r_grouped_ct: every lane owns MG groups (or ng <= LG)");
    const int tid = threadIdx.x;
    const int rg = tid / LG, lt = tid % LG;
    const int row0 = (blockIdx.x*RG + rg)*R;   // the host launches this kernel only when nrows % (RG*R) == 0
    const mv_group gr = tab[blockIdx.y];
    const bool h1 = lt & (LG/2), h2 = lt & (LG/4);
    const bool wr = lt % (LG/R) == 0;
    const int  r  = R == 4 ? 2*(int) h1 + (int) h2 : R == 2 ? (int) h1 : 0;
    const bool act = MG*LG == NG || lt < NG;  // lanes past ng (ng < LG) add zeros, as the dense kernels' idle lanes

    const char * const x0 = (const char *) gr.w + row0*RB;
    const char * const pq = x0 + 16*lt;
    const char * const ph = x0 + 128*NB + 8*lt;
    const char * const ps = x0 + 192*NB + 2*lt;
    const char * const pd = x0 + 208*NB + 2*(lt >> 3);
    raw rw[MG][R];
    if (act) {
        sfor<MG>([&](auto m) {
            sfor<R>([&](auto i) {
                constexpr int I = decltype(i)::value, M = decltype(m)::value;
                load_ct<VA, I*RB + 16*LG*M, I*RB + 8*LG*M, I*RB + 2*LG*M, I*RB + 2*(LG/8)*M>(rw[M][I], pq, ph, ps, pd);
            });
        });
    } else {
#pragma unroll
        for (int m = 0; m < MG; ++m)
#pragma unroll
            for (int i = 0; i < R; ++i) rw[m][i] = raw{{0u, 0u, 0u, 0u}, {0u, 0u}, 0u, 0u};
    }
    uint32_t wu[MG][R][16];
    pre p[MG][R];
#pragma unroll
    for (int m = 0; m < MG; ++m)
#pragma unroll
        for (int i = 0; i < R; ++i) { decode<LAY>(rw[m][i], wu[m][i]); p[m][i] = prep<F>(rw[m][i]); }

    // column j, group slot m: aq bytes (col + j)*NG*64 + (lt + LG*m)*64, ads bytes (col + j)*NG*4 + (lt + LG*m)*4
    const char * const pa = (const char *) (aq  + (size_t) gr.col*NG*16) + 64*lt;
    const char * const pe = (const char *) (ads + (size_t) gr.col*NG) + 4*lt;
    float * dp = dst + (size_t) gr.out*nrows + row0 + r;   // column J: + J*nrows, a running pointer (no multiply per column)
    const long long dstep = 4LL*nrows;
    sfor<NC>([&](auto jj) {
        constexpr int J = decltype(jj)::value;
        float v[R];
#pragma unroll
        for (int i = 0; i < R; ++i) v[i] = 0.0f;
        if (act) {
            sfor<MG>([&](auto m) {
                constexpr int M = decltype(m)::value, OA = J*NG*64 + LG*64*M, OE = J*NG*4 + LG*4*M;
                const uint4 a0 = ld128o<OA>(pa), a1 = ld128o<OA + 16>(pa), a2 = ld128o<OA + 32>(pa), a3 = ld128o<OA + 48>(pa);
                const float yd = ldho<OE>(pe);
                const uint32_t a[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
                for (int i = 0; i < R; ++i) v[i] = dot<F>(wu[M][i], a, p[M][i], yd, v[i]);
            });
        }
        const float k = reduce<LG, R>(v, h1, h2);
        if (wr) *dp = k;
        asm("add.s64 %0, %0, %1;" : "+l"(dp) : "l"(dstep));
    });
}

// P100E_MV_Q6RG_GENERIC=1 (read once): the Qwen4 shapes on the generic kernel too (tests: same bits)
static bool q6rg_generic() {
    static const bool v = getenv("P100E_MV_Q6RG_GENERIC") && atoi(getenv("P100E_MV_Q6RG_GENERIC")) != 0;
    return v;
}

template <int LAY, int VA, int F, int NC>
static void launch_nc(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    constexpr int R = rows_of<NC>::R;
    const int ng = a.ngroups;
    if (!q6rg_generic()) {
        // ffn_gate / up 2048 -> rows (q6r3, rb 1680): 32 lanes x 2 groups x 2 rows; ffn_down 512 -> rows (q6r2, rb 420):
        // 16 lanes x 1 group x 4 rows
        if constexpr (LAY == 3 && VA == 16) {
            if (ng == 64 && a.row_bytes == 1680 && a.nrows % (4*Q6RG_R3) == 0) {
                q6r_grouped_ct<3, 16, 2, 32, 2, Q6RG_R3, 8, 1680, NC><<<dim3(a.nrows/(4*Q6RG_R3), G, 1), NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.nrows);
                return;
            }
        }
        if constexpr (LAY == 2 && VA == 4) {
            if (ng == 16 && a.row_bytes == 420 && a.nrows % (8*Q6RG_R2) == 0) {
                q6r_grouped_ct<2, 4, 0, 16, 1, Q6RG_R2, 2, 420, NC><<<dim3(a.nrows/(8*Q6RG_R2), G, 1), NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.nrows);
                return;
            }
        }
    }
    const int lg = ng <= 16 ? 16 : 32;
    const int rows_per_block = R*NT/lg;
    const dim3 grid((a.nrows + rows_per_block - 1)/rows_per_block, G, 1);
#define Q6L(L, M) q6r_grouped<LAY, VA, F, L, M, NC><<<grid, NT, 0, s>>>(tab, a.aq, a.ads, a.dst, ng, a.nrows, a.row_bytes)
    if (lg == 16)       Q6L(16, 1);
    else if (ng <= 64)  Q6L(32, 2);
    else                Q6L(32, 0);
#undef Q6L
}

template <int LAY, int VA, int F>
static void launch_lay(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    switch (nc) {
#define C(N) case N: launch_nc<LAY, VA, F, N>(tab, G, a, s); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: break;
    }
}

} // namespace q6g

bool q6r_grouped_ok(int layout, int n_in, int row_bytes) {
    if (n_in <= 0 || n_in % 256 != 0 || row_bytes < 210*(n_in/256)) return false;
    if (layout == LAYOUT_Q6R2) return row_bytes % 4 == 0;
    if (layout == LAYOUT_Q6R3) return row_bytes % 8 == 0 && !mv_tune.q6x;   // q6x bytes (P100E_Q6_REPACK=1): not read here
    return false;
}

static void q6rg_check(int layout, const a16_args & a, int nc) {
    if (nc < 1 || nc > 8 || !q6r_grouped_ok(layout, 32*a.ngroups, a.row_bytes)) {
        fprintf(stderr, "p100e::fast::launch_q6r%c_grouped_nc: unsupported (nc %d, n_in %d, row bytes %d%s)\n",
                layout == LAYOUT_Q6R2 ? '2' : '3', nc, 32*a.ngroups, a.row_bytes, mv_tune.q6x ? ", q6x bytes" : "");
        abort();
    }
}

void launch_q6r2_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    if (G <= 0) return;
    q6rg_check(LAYOUT_Q6R2, a, nc);
    q6g::launch_lay<2, 4, 0>(tab, G, a, nc, s);
}

void launch_q6r3_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    if (G <= 0) return;
    q6rg_check(LAYOUT_Q6R3, a, nc);
    if (a.row_bytes % 16 == 0) q6g::launch_lay<3, 16, 2>(tab, G, a, nc, s);
    else                       q6g::launch_lay<3, 8, 2>(tab, G, a, nc, s);
}

} // namespace p100e::fast
