// p100e fast: grouped expert GEMV (MoE) for Q8_0 weights in the q8r layout (LAYOUT_Q8R: row = [qs plane 32 B per
// block][d plane 2 B per block], repacked by q8r_convert in matvec.cu) on a16 activations (aq / ads, matvec_a16.cu).
// Qwen4-35B-A3B experts: gate / up 2048 -> 512 rows, down 512 -> 2048 rows; G groups (mv_group {w, col, out}) of nc = 1..8
// consecutive a16 columns per launch, the weight rows read once per group.
//
// Bound (P100, ~700 GB/s HBM2, ~2.98e11 warp-instructions/s at 1.33 GHz): one 32-value block of one row is 34 weight
// bytes. sm_60 SASS of the ONE kernel per thread (4 rows x 1 block): nc = 1 516 instructions (64 HFMA2), nc = 8 1500
// (512 HFMA2); f16 -> f32 converts compile to full-rate HADD2.F32, no F2F. Issue floor at G = 16 (17.8 MB): nc = 1 ~7 us,
// nc = 8 ~21 us vs the 25 us DRAM floor: memory-bound by throughput at every nc. Measured: nc = 1 / 2 run at 67-75% /
// 58-66% of 700 GB/s; nc = 4 / 8 drop to 43-51% / 26-31% (88 us at nc = 8, G = 16): latency-bound there (128 registers ->
// 16 warps per SM; forcing 6 or 8 blocks per SM spills and is 2-6x slower). Per column nc = 8 is still 3x cheaper than
// nc = 1 (0.69 vs 2.1 us). Mapped host weights run at 87-99% of the measured pinned H2D copy rate.
//
//
// Thread mapping: a row group = LG threads x 4 rows; thread lt of the group owns blocks b = lt, lt + LG, .. < nb of the
// group's 4 rows (one block each when nb = LG, the ONE kernel): two 16-byte
// ld.global.nc per row per block, every weight byte read by exactly one load (no double
// reads through PCIe for mapped host memory). Block = 128 threads = 128 / LG row groups. LG depends on nb only (never on
// nc), so a column's sum order is the same at every nc: column c of an nc-group is bitwise the nc = 1 launch on it.
//
// Per block (PTX): x = q ^ 0x80808080 (int8 -> biased u8), prmt into the low byte of 0x64xx halves (1024 + u), minus
// half2(1152) = the int8 exactly (sm_60 has no dp4a / I2F.F16 at rate; this is 2.5 ops per value pair). The a16 slot order
// (slot 4k+0 = x[4k], x[4k+2]; 4k+1 = x[16+4k], x[16+4k+2]; 4k+2 = x[4k+1], x[4k+3]; 4k+3 = x[16+4k+1], x[16+4k+3]) maps to
// word k (bytes 0/2, 1/3) and word k+4. Two fp16x2 FMA chains of 8 (values 0..15: slots r = 0, 2; values 16..31: r = 1, 3),
// then fp32: acc = fma(yd, d * ((f(e.lo) + f(e.hi)) + (f(o.lo) + f(o.hi))), acc), all .rn PTX (no contraction choices).
#include "matvec_internal.cuh"
#include <cstdlib>

namespace p100e::fast {

// min blocks per SM of the ONE kernel (4 -> 128 registers, no spill; 6 / 8 spill and run 2-6x slower at nc >= 4)
#ifndef Q8RG_MINB
#define Q8RG_MINB 4
#endif
namespace q8g {

template <int OFF>
static __device__ __forceinline__ uint4 ld4(const char * p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
static __device__ __forceinline__ float ldh(const char * p) {   // f16 -> f32
    float r;
    asm("{\n\t.reg .b16 h;\n\tld.global.nc.b16 h, [%1];\n\tcvt.f32.f16 %0, h;\n\t}" : "=f"(r) : "l"(p));
    return r;
}
template <int N>
static __device__ __forceinline__ void bump(const char * & p) { asm("add.s64 %0, %0, %1;" : "+l"(p) : "n"(N)); }

// the 16 half2 of one block's 32 int8 (two uint4) in the a16 slot order
static __device__ __forceinline__ void unpack(const uint4 lo, const uint4 hi, uint32_t (&w)[16]) {
    asm("{\n\t.reg .b32 x, y, m, k;\n\t"
        "mov.b32 m, 0x64806480;\n\tmov.b32 k, 0x64646464;\n\t"
#define Q8U(QA, QB, S0, S1, S2, S3) \
        "xor.b32 x, " QA ", 0x80808080;\n\t" \
        "xor.b32 y, " QB ", 0x80808080;\n\t" \
        "prmt.b32 " S0 ", x, k, 0x4240;\n\t" \
        "prmt.b32 " S2 ", x, k, 0x4341;\n\t" \
        "prmt.b32 " S1 ", y, k, 0x4240;\n\t" \
        "prmt.b32 " S3 ", y, k, 0x4341;\n\t" \
        "sub.rn.f16x2 " S0 ", " S0 ", m;\n\t" \
        "sub.rn.f16x2 " S1 ", " S1 ", m;\n\t" \
        "sub.rn.f16x2 " S2 ", " S2 ", m;\n\t" \
        "sub.rn.f16x2 " S3 ", " S3 ", m;\n\t"
        Q8U("%16", "%20", "%0", "%1", "%2", "%3")
        Q8U("%17", "%21", "%4", "%5", "%6", "%7")
        Q8U("%18", "%22", "%8", "%9", "%10", "%11")
        Q8U("%19", "%23", "%12", "%13", "%14", "%15")
#undef Q8U
        "}"
        : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]),
          "=&r"(w[8]), "=&r"(w[9]), "=&r"(w[10]), "=&r"(w[11]), "=&r"(w[12]), "=&r"(w[13]), "=&r"(w[14]), "=&r"(w[15])
        : "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w));
}

// acc + yd * (d * block dot), the block dot as two fp16x2 chains (slots r = 0, 2 / r = 1, 3) summed in fp32
static __device__ __forceinline__ float dot(const uint32_t (&w)[16], const uint32_t (&a)[16], const float d, const float yd,
                                            const float acc) {
    float r;
    asm("{\n\t.reg .b32 e, o;\n\t.reg .f16 a, b, c, g;\n\t.reg .f32 fa, fb, fc, fg, fe, fo, t;\n\t"
        "mov.b32 e, 0;\n\tmov.b32 o, 0;\n\t"
        "fma.rn.f16x2 e, %1, %17, e;\n\tfma.rn.f16x2 o, %2, %18, o;\n\tfma.rn.f16x2 e, %3, %19, e;\n\tfma.rn.f16x2 o, %4, %20, o;\n\t"
        "fma.rn.f16x2 e, %5, %21, e;\n\tfma.rn.f16x2 o, %6, %22, o;\n\tfma.rn.f16x2 e, %7, %23, e;\n\tfma.rn.f16x2 o, %8, %24, o;\n\t"
        "fma.rn.f16x2 e, %9, %25, e;\n\tfma.rn.f16x2 o, %10, %26, o;\n\tfma.rn.f16x2 e, %11, %27, e;\n\tfma.rn.f16x2 o, %12, %28, o;\n\t"
        "fma.rn.f16x2 e, %13, %29, e;\n\tfma.rn.f16x2 o, %14, %30, o;\n\tfma.rn.f16x2 e, %15, %31, e;\n\tfma.rn.f16x2 o, %16, %32, o;\n\t"
        "mov.b32 {a, b}, e;\n\tmov.b32 {c, g}, o;\n\t"
        "cvt.f32.f16 fa, a;\n\tcvt.f32.f16 fb, b;\n\tcvt.f32.f16 fc, c;\n\tcvt.f32.f16 fg, g;\n\t"
        "add.rn.f32 fe, fa, fb;\n\tadd.rn.f32 fo, fc, fg;\n\tadd.rn.f32 t, fe, fo;\n\t"
        "mul.rn.f32 t, %33, t;\n\t"
        "fma.rn.f32 %0, %34, t, %35;\n\t}"
        : "=f"(r)
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]),
          "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]), "r"(w[14]), "r"(w[15]),
          "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
          "r"(a[8]), "r"(a[9]), "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]),
          "f"(d), "f"(yd), "f"(acc));
    return r;
}

constexpr int NT = 128;   // threads per block
constexpr int R  = 4;     // rows per row group

// the transposed reduction of one column's 4 row sums over the W lanes of a row group: level 1 (xor W/2) keeps rows 2, 3
// in the upper half, level 2 (xor W/4) keeps the odd row in its upper quarter, then a plain butterfly over the last W/4
// lanes. Row 2*h1 + h2 ends in segment lane h1*W/2 + h2*W/4. Same ops for every nc.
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

// LG threads per row group (8, 16, 32: one warp segment; 64, 128: LG/32 warps, summed through shared memory).
// ONE (nb == LG, the Qwen4 shapes): each thread owns exactly one block per row, so a column is finished right after its
// dot and reduced at once: the registers hold the 4 rows' unpacked weights (64) plus one column, at every nc (no per-column
// accumulators). Its bits equal the loop path's first iteration (fma(yd, t, 0)). !ONE: the general block loop (nb > LG or
// nb not a power of two), per-(column, row) accumulators.
template <int LG, int NC, bool ONE>
static __global__ void __launch_bounds__(NT, ONE ? Q8RG_MINB : (NC >= 6 ? 3 : 4))
q8r_grouped(const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
            float * __restrict__ dst, const int nb, const int nrows, const int row_bytes) {
    constexpr int RG  = NT/LG;              // row groups per block
    constexpr int W   = LG < 32 ? LG : 32;  // lanes of a row group inside one warp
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

    const char * pw[R];
    const char * ps[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int row = min(row0 + i, nrows - 1);   // rows past the end load the last row; their sums are never stored
        const char * xr = wb + (size_t) row*row_bytes;
        pw[i] = xr + 32*lt;
        ps[i] = xr + 32*nb + 2*lt;
    }
    // column 0's activation pointers; column j = + j*nb*64 / j*nb*4 bytes (running pointers: 4 registers at any nc)
    const char * pa0 = (const char *) (aq  + (size_t) gr.col*nb*16) + 64*lt;
    const char * pd0 = (const char *) (ads + (size_t) gr.col*nb) + 4*lt;   // low half of (amax, sum) = yd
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
        float d[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint4 lo = ld4<0>(pw[i]), hi = ld4<16>(pw[i]);
            d[i] = ldh(ps[i]);
            unpack(lo, hi, wu[i]);
        }
        const char * pa = pa0;
        const char * pd = pd0;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            uint32_t a[16];
            const uint4 a0 = ld4<0>(pa), a1 = ld4<16>(pa), a2 = ld4<32>(pa), a3 = ld4<48>(pa);
            const float yd = ldh(pd);
            a[0] = a0.x; a[1] = a0.y; a[2]  = a0.z; a[3]  = a0.w; a[4]  = a1.x; a[5]  = a1.y; a[6]  = a1.z; a[7]  = a1.w;
            a[8] = a2.x; a[9] = a2.y; a[10] = a2.z; a[11] = a2.w; a[12] = a3.x; a[13] = a3.y; a[14] = a3.z; a[15] = a3.w;
            pa += ca; pd += cd;
            float v[R];
#pragma unroll
            for (int i = 0; i < R; ++i) v[i] = dot(wu[i], a, d[i], yd, 0.0f);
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
        for (int b = lt; b < nb; b += LG) {
            uint32_t wu[R][16];
            float d[R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const uint4 lo = ld4<0>(pw[i]), hi = ld4<16>(pw[i]);
                d[i] = ldh(ps[i]);
                unpack(lo, hi, wu[i]);
                bump<32*LG>(pw[i]); bump<2*LG>(ps[i]);
            }
            const char * pa = pab;
            const char * pd = pdb;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                uint32_t a[16];
                const uint4 a0 = ld4<0>(pa), a1 = ld4<16>(pa), a2 = ld4<32>(pa), a3 = ld4<48>(pa);
                const float yd = ldh(pd);
                a[0] = a0.x; a[1] = a0.y; a[2]  = a0.z; a[3]  = a0.w; a[4]  = a1.x; a[5]  = a1.y; a[6]  = a1.z; a[7]  = a1.w;
                a[8] = a2.x; a[9] = a2.y; a[10] = a2.z; a[11] = a2.w; a[12] = a3.x; a[13] = a3.y; a[14] = a3.z; a[15] = a3.w;
                pa += ca; pd += cd;
#pragma unroll
                for (int i = 0; i < R; ++i) sumf[j][i] = dot(wu[i], a, d[i], yd, sumf[j][i]);
            }
            bump<64*LG>(pab); bump<4*LG>(pdb);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) store(j, reduce4<W>(sumf[j], h1, h2));
    }

    if constexpr (LG > 32) {
        __syncthreads();
        if (tid < RG*NC*R) {
            const int g = tid/(NC*R), j = (tid/R) % NC, rr = tid % R;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < NWG; ++w) v = __fadd_rn(v, tmp[g][w][j][rr]);
            const int row = (blockIdx.x*RG + g)*R + rr;
            if (row < nrows) dst[((size_t) gr.out + j)*nrows + row] = v;
        }
    }
}

// threads per row group from nb only (the sum order of a row never depends on nc): nb itself when it is a power of two
// in 8..128 (one block per thread: the ONE kernel; nb 16 = n_in 512 -> 16, nb 64 = n_in 2048 -> 64), else the largest
// power of two <= min(nb, 128) on the loop kernel. P100E_MV_Q8RG_LG (8..128, read once) overrides it for tests / benches;
// a different LG = different (but still nc-invariant) bits.
static int q8rg_lg(int nb) {
    static const int env = getenv("P100E_MV_Q8RG_LG") ? atoi(getenv("P100E_MV_Q8RG_LG")) : 0;
    if (env == 8 || env == 16 || env == 32 || env == 64 || env == 128) return env;
    int lg = 8;
    while (lg < 128 && 2*lg <= nb) lg *= 2;
    return lg;
}

template <int NC>
static void launch_nc(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    const int lg = q8rg_lg(a.ngroups);
    const bool one = a.ngroups == lg;
    const int rows_per_block = R*NT/lg;
    const dim3 grid((a.nrows + rows_per_block - 1)/rows_per_block, G, 1);
    switch (lg) {
#define L(N) case N: if (one) q8r_grouped<N, NC, true ><<<grid, NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes); \
                     else     q8r_grouped<N, NC, false><<<grid, NT, 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes); break;
        L(8) L(16) L(32) L(64) L(128)
#undef L
        default: break;
    }
}

} // namespace q8g

void launch_q8r_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    if (G <= 0) return;
    switch (nc) {
#define C(N) case N: q8g::launch_nc<N>(tab, G, a, s); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: break;
    }
}

} // namespace p100e::fast
