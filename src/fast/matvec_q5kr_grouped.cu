// p100e fast: grouped expert GEMV (MoE) for Q5_K weights in the q5kr layout (LAYOUT_Q5KR: row = [qs plane 16 B per
// 32-value group][qh plane 4 B per group][header plane 16 B per 256-value super-block (d, dmin, scales[12])], repacked by
// q5kr_convert in matvec_pack_body.inc) on a16 activations (aq / ads, matvec_a16.cu). This is the layout pack_weight gives
// Q5_K at n_in 2048 (rb 1408, rb % 8 == 0, 2*rb <= 48 KiB) with default settings; NOT the q5x re-order that
// P100E_MV_Q5K_H16=2 applies on top (kqh_tune.q5k == 2) and not KQRAW.
// Qwen4-35B-A3B UD-Q6_K: ffn_gate_exps / ffn_up_exps of 16 layers are Q5_K, 2048 -> 512 rows. G groups (mv_group {w, col,
// out}) of nc = 1..8 consecutive a16 columns per launch, the weight rows read once per group.
//
// Bound (P100, ~700 GB/s HBM2, ~2.98e11 warp-instructions/s): one 32-value group of one row is 22 weight bytes (16 qs +
// 4 qh + 2 header share). Per group-row the decode (shared by the nc columns) is ~80 instructions (32 LOP3, 13 shifts,
// 16 HADD2, the scale decode) and each column adds 16 HFMA2 + ~12 fp32 / convert ops + its activation loads. At G = 16
// (11.5 MB) the DRAM floor is 16.5 us; the issue floor is ~6 us at nc = 1 and ~20 us at nc = 8: memory-bound by
// throughput at nc 1..4, at the issue limit around nc = 8 ().
//
// Thread mapping (as matvec_q8r_grouped.cu): a row group = LG threads x 4 rows; thread lt owns groups t = lt, lt + LG, ..
// < nb of its 4 rows (exactly one when nb = LG, the ONE kernel; n_in 2048 -> nb 64 -> LG 64). Per (row, group): one
// 16-byte ld.global.nc (qs), one 4-byte (qh), one 16-byte header load that the 8 lanes of a super-block issue in the same
// warp instruction (one transaction): every weight byte is fetched once per launch (no repeated PCIe reads for mapped
// host memory). LG depends on nb only (never on nc), so column c of an nc-group is bitwise the nc = 1 launch on it.
//
// Numerics = dec_q5kr (matvec_dec.cuh, the dense q5kr GEMV's default decoder): code c - 16 (exact in fp16) via
// lop3 (nibble | high bit | 0x6400 / 0x5400 exponent) minus half2(1040 / 80); scale e = d*sc, bias b = 16e - dmin*m;
// two fp16x2 FMA chains of 8 (slots 4k+0, 4k+2 -> se; 4k+1, 4k+3 -> so), then fp32
// acc = fma(yd, fma(b, ys, fma(e, so.lo + so.hi, e*(se.lo + se.hi))), acc) - every op an explicit .rn PTX op. (The dense
// C++ fin() is contracted by nvcc; this is the contraction it is expected to get, not verified bit for bit; the row
// sums differ anyway in their cross-lane order.)
#include "matvec_internal.cuh"
#include <cstdlib>

namespace p100e::fast {

#ifndef Q5KRG_MINB
#define Q5KRG_MINB 4
#endif
namespace q5g {

template <int OFF>
static __device__ __forceinline__ uint4 ld4(const char * p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
static __device__ __forceinline__ uint32_t ld1(const char * p) {
    uint32_t r;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
template <int N>
static __device__ __forceinline__ void bump(const char * & p) { asm("add.s64 %0, %0, %1;" : "+l"(p) : "n"(N)); }

// the 16 half2 (c - 16) of one group (qs words q, high-bit word H) in the a16 slot order (dec_q5kr::word<K>)
static __device__ __forceinline__ void unpack(const uint4 q, const uint32_t H, uint32_t (&w)[16]) {
    asm("{\n\t.reg .b32 ws, hl, s1, s3, t;\n\t.reg .b32 mlo, mhi;\n\t"
        "mov.b32 mlo, 0x64106410;\n\tmov.b32 mhi, 0x55005500;\n\t"
#define Q5U(QW, HS, S0, S1, S2, S3, S1SHIFT) \
        "shr.b32 ws, " QW ", 8;\n\t" \
        "shl.b32 hl, %20, " HS ";\n\t" \
        S1SHIFT \
        "shr.b32 s3, s1, 4;\n\t" \
        "lop3.b32 t, " QW ", 0x000f000f, 0x64006400, 0xea;\n\t" \
        "lop3.b32 t, t, hl, 0x00100010, 0xf8;\n\t" \
        "sub.rn.f16x2 " S0 ", t, mlo;\n\t" \
        "lop3.b32 t, " QW ", 0x00f000f0, 0x54005400, 0xea;\n\t" \
        "lop3.b32 t, t, s1, 0x01000100, 0xf8;\n\t" \
        "sub.rn.f16x2 " S1 ", t, mhi;\n\t" \
        "lop3.b32 t, ws, 0x000f000f, 0x64006400, 0xea;\n\t" \
        "lop3.b32 t, t, s1, 0x00100010, 0xf8;\n\t" \
        "sub.rn.f16x2 " S2 ", t, mlo;\n\t" \
        "lop3.b32 t, ws, 0x00f000f0, 0x54005400, 0xea;\n\t" \
        "lop3.b32 t, t, s3, 0x01000100, 0xf8;\n\t" \
        "sub.rn.f16x2 " S3 ", t, mhi;\n\t"
        Q5U("%16", "4", "%0",  "%1",  "%2",  "%3",  "mov.b32 s1, %20;\n\t")
        Q5U("%17", "3", "%4",  "%5",  "%6",  "%7",  "shr.b32 s1, %20, 1;\n\t")
        Q5U("%18", "2", "%8",  "%9",  "%10", "%11", "shr.b32 s1, %20, 2;\n\t")
        Q5U("%19", "1", "%12", "%13", "%14", "%15", "shr.b32 s1, %20, 3;\n\t")
#undef Q5U
        "}"
        : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]),
          "=&r"(w[8]), "=&r"(w[9]), "=&r"(w[10]), "=&r"(w[11]), "=&r"(w[12]), "=&r"(w[13]), "=&r"(w[14]), "=&r"(w[15])
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "r"(H));
}

// the group's (e = d*sc, b = 16e - dmin*m) from the super-block header h (dec_q5kr::prep): sub-block g = lane & 7,
// selQ / selV = the byte selectors of its 6-bit scale / min, hi = g >= 4
static __device__ __forceinline__ void scales(const uint4 h, const uint32_t selQ, const uint32_t selV, const int hi,
                                              float & e, float & b) {
    asm("{\n\t.reg .b32 Q, V, x, y, X;\n\t.reg .pred p;\n\t.reg .f16 s0, s1, d0, d1;\n\t.reg .f32 fs0, fs1, fd0, fd1, e16;\n\t"
        "prmt.b32 Q, %3, %4, %6;\n\t"
        "prmt.b32 V, %5, %5, %7;\n\t"
        "lop3.b32 X, Q, 0x003f003f, 0x64006400, 0xea;\n\t"          // g < 4: (Q & 0x3f003f) | 0x64006400
        "shr.b32 x, Q, 2;\n\t"
        "lop3.b32 x, x, 0x00300030, 0x64006400, 0xea;\n\t"          // g >= 4: ((Q >> 2) & 0x300030) | (V & 0xf)
        "lop3.b32 x, V, 0x0000000f, x, 0xea;\n\t"                   //          | ((V >> 4) & 0xf0000) | 0x64006400
        "shr.b32 y, V, 4;\n\t"
        "lop3.b32 x, y, 0x000f0000, x, 0xea;\n\t"
        "setp.ne.s32 p, %8, 0;\n\t"
        "selp.b32 X, x, X, p;\n\t"
        "mov.b32 x, 0x64006400;\n\t"
        "sub.rn.f16x2 X, X, x;\n\t"
        "mov.b32 {s0, s1}, X;\n\t"
        "mov.b32 {d0, d1}, %2;\n\t"
        "cvt.f32.f16 fs0, s0;\n\tcvt.f32.f16 fs1, s1;\n\tcvt.f32.f16 fd0, d0;\n\tcvt.f32.f16 fd1, d1;\n\t"
        "mul.rn.f32 %0, fd0, fs0;\n\t"
        "mul.rn.f32 e16, %0, 0f41800000;\n\t"                       // 16 e (exact)
        "neg.f32 fd1, fd1;\n\t"
        "fma.rn.f32 %1, fd1, fs1, e16;\n\t}"                         // 16 e - dmin m
        : "=f"(e), "=f"(b)
        : "r"(h.x), "r"(h.y), "r"(h.z), "r"(h.w), "r"(selQ), "r"(selV), "r"(hi));
}

// acc + yd * (e * (se.lo + se.hi) + e * (so.lo + so.hi) + b * ys), the chains se (slots 4k+0, 4k+2) / so (4k+1, 4k+3)
static __device__ __forceinline__ float dot(const uint32_t (&w)[16], const uint32_t (&a)[16], const float e, const float b,
                                            const float yd, const float ys, const float acc) {
    float r;
    asm("{\n\t.reg .b32 se, so;\n\t.reg .f16 a, b, c, g;\n\t.reg .f32 fa, fb, fc, fg, fe, fo, t;\n\t"
        "mov.b32 se, 0;\n\tmov.b32 so, 0;\n\t"
        "fma.rn.f16x2 se, %1, %17, se;\n\tfma.rn.f16x2 so, %2, %18, so;\n\tfma.rn.f16x2 se, %3, %19, se;\n\tfma.rn.f16x2 so, %4, %20, so;\n\t"
        "fma.rn.f16x2 se, %5, %21, se;\n\tfma.rn.f16x2 so, %6, %22, so;\n\tfma.rn.f16x2 se, %7, %23, se;\n\tfma.rn.f16x2 so, %8, %24, so;\n\t"
        "fma.rn.f16x2 se, %9, %25, se;\n\tfma.rn.f16x2 so, %10, %26, so;\n\tfma.rn.f16x2 se, %11, %27, se;\n\tfma.rn.f16x2 so, %12, %28, so;\n\t"
        "fma.rn.f16x2 se, %13, %29, se;\n\tfma.rn.f16x2 so, %14, %30, so;\n\tfma.rn.f16x2 se, %15, %31, se;\n\tfma.rn.f16x2 so, %16, %32, so;\n\t"
        "mov.b32 {a, b}, se;\n\tmov.b32 {c, g}, so;\n\t"
        "cvt.f32.f16 fa, a;\n\tcvt.f32.f16 fb, b;\n\tcvt.f32.f16 fc, c;\n\tcvt.f32.f16 fg, g;\n\t"
        "add.rn.f32 fe, fa, fb;\n\tadd.rn.f32 fo, fc, fg;\n\t"
        "mul.rn.f32 t, %33, fe;\n\t"
        "fma.rn.f32 t, %33, fo, t;\n\t"
        "fma.rn.f32 t, %34, %36, t;\n\t"
        "fma.rn.f32 %0, %35, t, %37;\n\t}"
        : "=f"(r)
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]),
          "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]), "r"(w[14]), "r"(w[15]),
          "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
          "r"(a[8]), "r"(a[9]), "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]),
          "f"(e), "f"(b), "f"(yd), "f"(ys), "f"(acc));
    return r;
}

// (yd, ys) of one a16 group: ads half2 (amax, sum / amax) -> f32
static __device__ __forceinline__ void lds2(const char * p, float & yd, float & ys) {
    asm("{\n\t.reg .b32 v;\n\t.reg .f16 l, h;\n\t"
        "ld.global.nc.u32 v, [%2];\n\tmov.b32 {l, h}, v;\n\tcvt.f32.f16 %0, l;\n\tcvt.f32.f16 %1, h;\n\t}"
        : "=f"(yd), "=f"(ys) : "l"(p));
}

constexpr int NT = 128;   // threads per block
constexpr int R  = 4;     // rows per row group

// transposed 4-row reduction over the W lanes of a row group (matvec_q8r_grouped.cu reduce4)
template <int W>
static __device__ __forceinline__ float reduce4(const float (&v)[R], const bool h1, const bool h2) {
    float k0 = h1 ? v[2] : v[0], k1 = h1 ? v[3] : v[1];
    const float o0 = h1 ? v[0] : v[2], o1 = h1 ? v[1] : v[3];
    k0 = __fadd_rn(k0, __shfl_xor_sync(0xffffffffu, o0, W/2, 32));
    k1 = __fadd_rn(k1, __shfl_xor_sync(0xffffffffu, o1, W/2, 32));
    float k = h2 ? k1 : k0;
    const float o = h2 ? k0 : k1;
    k = __fadd_rn(k, __shfl_xor_sync(0xffffffffu, o, W/4, 32));
#pragma unroll
    for (int m = W/8; m > 0; m >>= 1) k = __fadd_rn(k, __shfl_xor_sync(0xffffffffu, k, m, 32));
    return k;
}

// one column's 16 activation words + (yd, ys) at running pointers pa / pd
static __device__ __forceinline__ void load_col(const char * pa, const char * pd, uint32_t (&a)[16], float & yd, float & ys) {
    const uint4 a0 = ld4<0>(pa), a1 = ld4<16>(pa), a2 = ld4<32>(pa), a3 = ld4<48>(pa);
    lds2(pd, yd, ys);
    a[0] = a0.x; a[1] = a0.y; a[2]  = a0.z; a[3]  = a0.w; a[4]  = a1.x; a[5]  = a1.y; a[6]  = a1.z; a[7]  = a1.w;
    a[8] = a2.x; a[9] = a2.y; a[10] = a2.z; a[11] = a2.w; a[12] = a3.x; a[13] = a3.y; a[14] = a3.z; a[15] = a3.w;
}

// LG threads per row group (8, 16, 32: one warp segment; 64, 128: LG/32 warps summed through shared memory).
// ONE (nb == LG): one group per thread per row; a column is reduced and stored right after its dot (registers hold the
// 4 rows' decoded weights + one column at every nc). !ONE: the general group loop, per-(column, row) accumulators; its
// first iteration's fma(yd, t, 0) is ONE's value, so both give the same bits for the same LG.
template <int LG, int NC, bool ONE>
static __global__ void __launch_bounds__(NT, ONE ? Q5KRG_MINB : (NC >= 6 ? 3 : 4))
q5kr_grouped(const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
             float * __restrict__ dst, const int nb, const int nrows, const int row_bytes) {
    constexpr int RG  = NT/LG;
    constexpr int W   = LG < 32 ? LG : 32;
    constexpr int NWG = LG > 32 ? LG/32 : 1;
    const int tid = threadIdx.x;
    const int rg = tid / LG, lt = tid % LG;
    const int row0 = (blockIdx.x*RG + rg)*R;
    const mv_group gr = tab[blockIdx.y];
    const char * const wb = (const char *) gr.w;
    const int ln = lt % W;
    const bool h1 = ln & (W/2), h2 = ln & (W/4);
    const bool wr = ln % (W/4) == 0;
    const int  r  = 2*(int) h1 + (int) h2;
    __shared__ float tmp[LG > 32 ? RG : 1][NWG][NC][R];

    // sub-block of every group this thread visits: g = lt & 7 (LG is a multiple of 8)
    const int g = lt & 7;
    const uint32_t selV = (g & 3)*0x1111u, selQ = selV + 0x4400u;
    const int ghi = g >= 4;

    const char * pq[R];
    const char * ph[R];
    const char * pk[R];
    // 32-bit row offsets (one expert < 4 GiB), two multiplies: the per-row size_t products cost ~50 XMAD on sm_60
    const unsigned rbu = (unsigned) row_bytes;
    const unsigned off0 = (unsigned) row0*rbu, offmax = (unsigned) (nrows - 1)*rbu;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        // rows past the end load the last row; their sums are never stored
        const char * xr = wb + min(off0 + (unsigned) i*rbu, offmax);
        pq[i] = xr + 16*lt;                          // qs plane: 16 B per group
        ph[i] = xr + 16*nb + 4*lt;                   // qh plane at 128 B per super-block = 16 B per group
        pk[i] = xr + 20*nb + 16*(lt >> 3);           // header plane at 160 B per super-block, 16 B per super-block
    }
    const unsigned cnb = (unsigned) gr.col*(unsigned) nb;   // a16 groups before column col (< 2^26 for any real batch)
    const char * pa0 = (const char *) aq  + (cnb*64u + 64u*lt);
    const char * pd0 = (const char *) ads + (cnb*4u + 4u*lt);
    const long long ca = 64LL*nb, cd = 4LL*nb;

    auto store = [&](const int j, const float k) {
        if constexpr (LG <= 32) {
            if (wr && row0 + r < nrows) dst[((size_t) gr.out + j)*nrows + row0 + r] = k;
        } else {
            if (wr) tmp[rg][lt/32][j][r] = k;
        }
    };

    if constexpr (ONE) {
        uint32_t wu[R][16];
        float e[R], b[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint4 q = ld4<0>(pq[i]);
            const uint32_t H = ld1(ph[i]);
            const uint4 h = ld4<0>(pk[i]);
            unpack(q, H, wu[i]);
            scales(h, selQ, selV, ghi, e[i], b[i]);
        }
        const char * pa = pa0;
        const char * pd = pd0;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            uint32_t a[16];
            float yd, ys;
            load_col(pa, pd, a, yd, ys);
            pa += ca; pd += cd;
            float v[R];
#pragma unroll
            for (int i = 0; i < R; ++i) v[i] = dot(wu[i], a, e[i], b[i], yd, ys, 0.0f);
            store(j, reduce4<W>(v, h1, h2));
        }
    } else {
        float sumf[NC][R];
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < R; ++i) sumf[j][i] = 0.0f;
        const char * pab = pa0;
        const char * pdb = pd0;
        for (int t = lt; t < nb; t += LG) {
            uint32_t wu[R][16];
            float e[R], b[R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const uint4 q = ld4<0>(pq[i]);
                const uint32_t H = ld1(ph[i]);
                const uint4 h = ld4<0>(pk[i]);
                unpack(q, H, wu[i]);
                scales(h, selQ, selV, ghi, e[i], b[i]);
                bump<16*LG>(pq[i]); bump<4*LG>(ph[i]); bump<2*LG>(pk[i]);
            }
            const char * pa = pab;
            const char * pd = pdb;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                uint32_t a[16];
                float yd, ys;
                load_col(pa, pd, a, yd, ys);
                pa += ca; pd += cd;
#pragma unroll
                for (int i = 0; i < R; ++i) sumf[j][i] = dot(wu[i], a, e[i], b[i], yd, ys, sumf[j][i]);
            }
            bump<64*LG>(pab); bump<4*LG>(pdb);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) store(j, reduce4<W>(sumf[j], h1, h2));
    }

    if constexpr (LG > 32) {
        __syncthreads();
        if (tid < RG*NC*R) {
            const int gg = tid/(NC*R), j = (tid/R) % NC, rr = tid % R;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWG; ++w) v = __fadd_rn(v, tmp[gg][w][j][rr]);
            const int row = (blockIdx.x*RG + gg)*R + rr;
            if (row < nrows) dst[((size_t) gr.out + j)*nrows + row] = v;
        }
    }
}

// threads per row group from nb only (nb = n_in/32, a multiple of 8 for Q5_K): nb itself when it is a power of two
// <= 128 (the ONE kernel; n_in 2048 -> 64), else the largest power of two <= min(nb, 128) on the loop kernel.
// P100E_MV_Q5KRG_LG (8..128, read once) overrides it for tests; a different LG = different (still nc-invariant) bits.
static int q5krg_lg(int nb) {
    static const int env = getenv("P100E_MV_Q5KRG_LG") ? atoi(getenv("P100E_MV_Q5KRG_LG")) : 0;
    if (env == 8 || env == 16 || env == 32 || env == 64 || env == 128) return env;
    int lg = 8;
    while (lg < 128 && 2*lg <= nb) lg *= 2;
    return lg;
}

template <int NC>
static void launch_nc(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    const int lg = q5krg_lg(a.ngroups);
    const bool one = a.ngroups == lg;
    const int rows_per_block = R*NT/lg;
    const dim3 grid((a.nrows + rows_per_block - 1)/rows_per_block, G, 1);
    switch (lg) {
#define L(N) case N: if (one) q5kr_grouped<N, NC, true ><<<grid, NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes); \
                     else     q5kr_grouped<N, NC, false><<<grid, NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes); break;
        L(8) L(16) L(32) L(64) L(128)
#undef L
        default: break;
    }
}

} // namespace q5g

void launch_q5kr_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    if (G <= 0) return;
    switch (nc) {
#define C(N) case N: q5g::launch_nc<N>(tab, G, a, s); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: break;
    }
}

} // namespace p100e::fast
