#include "matvec_internal.cuh"
#include <algorithm>
#include <cstdlib>

namespace p100e::fast {

#define KQ_ROWS 4
#define KQ_NWARPS 4

// ---------------------------------------------------------------- q4kr: Q4_K in the repacked layout of q4r-sm60.cu
//
// Row layout (GGML_KQR_Q4K=1; same bytes and row stride 144*nb, built by q4kr_convert in q4r-sm60.cu):
//     [ qs plane : 128*nb bytes ][ header plane : 16*nb bytes ]
// Group g (0..7, 32 values) of super-block sb is the 16 bytes at 16*t, t = 8*sb + g (= the a16 block index): byte i
// holds value i of the group in its low nibble and value i + 16 in its high nibble (the Q4_0 order), so one
// 128-bit load gives exactly the group and q4r's LOP3 expansion produces the a16 slot order directly.  The header of
// sb (d, dmin, scales[12], the original 16 bytes) is at 128*nb + 16*sb.
//
// Work mapping, activation slots, fp16 dot order (se: even slots, so: odd slots) and the fp32 epilogue and reductions
// are those of mul_mat_vec_kq<Q4_K>, and the dequantized half2 values are the same exact integers q - 8, so at the
// same nwarps the output is bit-identical to it.  What changes is the load and decode work per (row, group): one
// 16-byte qs load (kq: two 16-byte loads, half of it discarded) and one 16-byte header load (kq: four 4-byte loads),
// and a branch-free scale/min decode (two PRMT and four LOP3 into an exact half2 (sc, m); kq: a g < 4 branch and
// two I2F).
// minb = min blocks per SM for __launch_bounds__ (0 = the kq default 4*(KQ_NWARPS/nwarps)).  It only changes the
// register cap and therefore ptxas's load scheduling and occupancy, not the FP operations, so every value is
// bit-identical (selected at run time with GGML_KQR_MINB, see q4kr_launch).
// The kernel body (one block = KQ_ROWS rows at row0 of the row set vx): shared by the plain launch and the grouped
// expert launch below; the arithmetic is the same source in both, so the grouped result is bitwise the plain one.
// ------------------------------------------------------------------------------------------------- PTX hot loop
// P100E_MV_Q4KR_PTX = 1 (default 0 = the C++ loop; see q4kr_ptx): as matvec_q4r.cu's PTX loop. Same work items, the same fp16 values
// and fp16 / fp32 operations in the same order (so the same bits); the loads are explicit ld.global.nc from per-row
// pointers set up once and bumped by constants, the next step's qs / header words are loaded before the current step's
// math, and the unpack + the two 8-long fma.rn.f16x2 chains (se: even slots, so: odd slots) are PTX. The scale / min
// decode and the fp32 epilogue stay the C++ expressions below.
template <int OFF>
static __device__ __forceinline__ uint4 kq_ld4(const char * p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
template <int N>
static __device__ __forceinline__ void kq_bump(const char * & p) { asm("add.s64 %0, %0, %1;" : "+l"(p) : "n"(N)); }
// the 16 dequantized half2 of one group (four words), slot order 4k + {0, 1, 2, 3} = lo(w), hi(w), lo(w >> 8), hi(w >> 8)
static __device__ __forceinline__ void kq_unpack16(const uint4 q, uint32_t (&w)[16]) {
#define KQU(W, O0, O1, O2, O3) \
        "lop3.b32 " O0 ", " W ", 0x000f000f, 0x64006400, 0xea;\n\t" \
        "lop3.b32 " O1 ", " W ", 0x00f000f0, 0x54005400, 0xea;\n\t" \
        "shr.b32 s, " W ", 8;\n\t" \
        "lop3.b32 " O2 ", s, 0x000f000f, 0x64006400, 0xea;\n\t" \
        "lop3.b32 " O3 ", s, 0x00f000f0, 0x54005400, 0xea;\n\t" \
        "sub.rn.f16x2 " O0 ", " O0 ", ml;\n\tsub.rn.f16x2 " O1 ", " O1 ", mh;\n\t" \
        "sub.rn.f16x2 " O2 ", " O2 ", ml;\n\tsub.rn.f16x2 " O3 ", " O3 ", mh;\n\t"
    asm("{\n\t.reg .b32 s, ml, mh;\n\t"
        "mov.b32 ml, 0x64086408;\n\tmov.b32 mh, 0x54805480;\n\t"   // half2(1032, 1032), half2(72, 72)
        KQU("%16", "%0", "%1", "%2", "%3")
        KQU("%17", "%4", "%5", "%6", "%7")
        KQU("%18", "%8", "%9", "%10", "%11")
        KQU("%19", "%12", "%13", "%14", "%15")
        "}"
        : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7]),
          "=&r"(w[8]), "=&r"(w[9]), "=&r"(w[10]), "=&r"(w[11]), "=&r"(w[12]), "=&r"(w[13]), "=&r"(w[14]), "=&r"(w[15])
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
#undef KQU
}
// se = the fma chain over slots 0, 2, .., 14, so = over 1, 3, .., 15 (both from 0, interleaved as the C++ loop)
static __device__ __forceinline__ void kq_dot16(const uint32_t (&w)[16], const uint4 (&a)[4], uint32_t & se, uint32_t & so) {
#define KQF(W0, W1, W2, W3, A0, A1, A2, A3) \
        "fma.rn.f16x2 %0, " W0 ", " A0 ", %0;\n\tfma.rn.f16x2 %1, " W1 ", " A1 ", %1;\n\t" \
        "fma.rn.f16x2 %0, " W2 ", " A2 ", %0;\n\tfma.rn.f16x2 %1, " W3 ", " A3 ", %1;\n\t"
    asm("{\n\tmov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\t"
        KQF("%2", "%3", "%4", "%5", "%18", "%19", "%20", "%21")
        KQF("%6", "%7", "%8", "%9", "%22", "%23", "%24", "%25")
        KQF("%10", "%11", "%12", "%13", "%26", "%27", "%28", "%29")
        KQF("%14", "%15", "%16", "%17", "%30", "%31", "%32", "%33")
        "}"
        : "=&r"(se), "=&r"(so)
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]),
          "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]), "r"(w[14]), "r"(w[15]),
          "r"(a[0].x), "r"(a[0].y), "r"(a[0].z), "r"(a[0].w), "r"(a[1].x), "r"(a[1].y), "r"(a[1].z), "r"(a[1].w),
          "r"(a[2].x), "r"(a[2].y), "r"(a[2].z), "r"(a[2].w), "r"(a[3].x), "r"(a[3].y), "r"(a[3].z), "r"(a[3].w));
#undef KQF
}

// sumf of the PTX path: work items t = tid, tid + nthreads, .. < ngroups, as the C++ loop
template <int ncols_dst, int nwarps>
static __device__ __forceinline__ void q4kr_accum_ptx(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int ngroups, const int row_bytes, const int stride_col_aq, const int stride_col_ads, const int row0,
        const uint32_t selV, const uint32_t selQ, const bool ghi, float (&sumf)[ncols_dst][KQ_ROWS]) {
    constexpr int NT = WARP_SIZE*nwarps;   // a multiple of 8: the header pointer moves by 16*NT/8 bytes per step
    const int tid = threadIdx.x + threadIdx.y*WARP_SIZE;
    if (tid >= ngroups) return;
    const half2 magic_sc = __float2half2_rn(1024.0f);
    const int nb = ngroups/8;
    const char * const xb = vx + (size_t) row0*row_bytes;
    const char * pq[KQ_ROWS];
    const char * ph[KQ_ROWS];
#pragma unroll
    for (int i = 0; i < KQ_ROWS; ++i) {
        pq[i] = xb + (size_t) i*row_bytes + 16*tid;
        ph[i] = xb + (size_t) i*row_bytes + 128*nb + 16*(tid >> 3);
    }
    const char * pa[ncols_dst];
    const char * pd[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        pa[j] = (const char *) (aq + (size_t) j*stride_col_aq) + 64*tid;
        pd[j] = (const char *) (ads + (size_t) j*stride_col_ads) + 4*tid;
    }
    uint4 q[KQ_ROWS], h[KQ_ROWS];
#pragma unroll
    for (int i = 0; i < KQ_ROWS; ++i) { q[i] = kq_ld4<0>(pq[i]); h[i] = kq_ld4<0>(ph[i]); }
    for (int t = tid; ; t += NT) {
        uint4 a[ncols_dst][4];
        float yd[ncols_dst], ys[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            a[j][0] = kq_ld4<0>(pa[j]); a[j][1] = kq_ld4<16>(pa[j]); a[j][2] = kq_ld4<32>(pa[j]); a[j][3] = kq_ld4<48>(pa[j]);
            float2 ds;
            asm volatile("{\n\t.reg .b32 v;\n\t.reg .f16 l, h;\n\tld.global.nc.b32 v, [%2];\n\tmov.b32 {l, h}, v;\n\t"
                         "cvt.f32.f16 %0, l;\n\tcvt.f32.f16 %1, h;\n\t}" : "=f"(ds.x), "=f"(ds.y) : "l"(pd[j]));
            yd[j] = ds.x; ys[j] = ds.y;
            kq_bump<64*NT>(pa[j]); kq_bump<4*NT>(pd[j]);
        }
        const bool more = t + NT < ngroups;
        uint4 qn[KQ_ROWS], hn[KQ_ROWS];
#pragma unroll
        for (int i = 0; i < KQ_ROWS; ++i) {
            kq_bump<16*NT>(pq[i]); kq_bump<2*NT>(ph[i]);
            if (more) { qn[i] = kq_ld4<0>(pq[i]); hn[i] = kq_ld4<0>(ph[i]); }
            else      { qn[i] = make_uint4(0, 0, 0, 0); hn[i] = qn[i]; }
        }
#pragma unroll
        for (int i = 0; i < KQ_ROWS; ++i) {
            const uint4 hh = h[i];
            const uint32_t Q = __byte_perm(hh.y, hh.z, selQ);
            const uint32_t V = __byte_perm(hh.w, hh.w, selV);
            const uint32_t X = ghi ? (((Q >> 2) & 0x00300030u) | (V & 0x0000000Fu) | ((V >> 4) & 0x000F0000u) | 0x64006400u)
                                   : ((Q & 0x003F003Fu) | 0x64006400u);
            const float2 scm = __half22float2(__hsub2(*((const half2 *) &X), magic_sc));
            const float2 dm  = __half22float2(*((const half2 *) &hh.x));
            uint32_t w[16];
            kq_unpack16(q[i], w);
            const float sc = scm.x;
            const float m  = scm.y;
            float scale_e, scale_o, bias;
            scale_e = dm.x*sc;
            scale_o = scale_e;
            bias    = 8.0f*scale_e - dm.y*m;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                uint32_t se, so;
                kq_dot16(w, a[j], se, so);
                const float2 fe = __half22float2(*((const half2 *) &se));
                const float2 fo = __half22float2(*((const half2 *) &so));
                sumf[j][i] += yd[j]*(scale_e*(fe.x + fe.y) + scale_o*(fo.x + fo.y) + bias*ys[j]);
            }
        }
        if (!more) break;
#pragma unroll
        for (int i = 0; i < KQ_ROWS; ++i) { q[i] = qn[i]; h[i] = hn[i]; }
    }
}

template <int ncols_dst, int nwarps, int PTX = 0>
static __device__ __forceinline__ void q4kr_body(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int ngroups, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst, const int row0) {
#if defined(FP16_AVAILABLE)
    const int nb       = ngroups/8;
    const int tid      = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nthreads = WARP_SIZE*nwarps;

    // nthreads is a multiple of 8, so g = t & 7 is the same for every t this thread visits: the scale/min selectors
    // of get_scale_min_k4 (ggml-quants.c) are set once.  With b = g & 3 and s0, s1, s2 = scale bytes 0-3, 4-7, 8-11:
    //   g < 4:  sc = s0[b] & 63,                        m = s1[b] & 63
    //   g >= 4: sc = (s2[b] & 15) | (s0[b] >> 6) << 4,  m = (s2[b] >> 4) | (s1[b] >> 6) << 4
    // Q = (s0[b], s0[b], s1[b], s1[b]) and V = s2[b] in every byte; X gathers sc into the low and m into the high
    // half of a 1024-biased half2, which HSUB2 turns into the exact (sc, m).
    const int      g    = tid & 7;
    const uint32_t selV = (g & 3)*0x1111u;   // every byte <- byte b
    const uint32_t selQ = selV + 0x4400u;    // bytes <- (b, b, 4 + b, 4 + b)
    const bool     ghi  = g >= 4;

    const half2 magic_lo = __float2half2_rn(1032.0f); // 1024 + 8: low-nibble halves 1024 + q  -> q - 8
    const half2 magic_hi = __float2half2_rn(  72.0f); //   64 + 8: high-nibble halves  64 + q  -> q - 8
    const half2 magic_sc = __float2half2_rn(1024.0f);

    float sumf[ncols_dst][KQ_ROWS] = {{0.0f}};
    const char * const xbase = vx + (size_t) row0*row_bytes;
    const int htail = 128*nb;

    if constexpr (PTX == 1) q4kr_accum_ptx<ncols_dst, nwarps>(vx, aq, ads, ngroups, row_bytes, stride_col_aq, stride_col_ads, row0, selV, selQ, ghi, sumf);
    else {
    for (int t = tid; t < ngroups; t += nthreads) {
        const int sb = t >> 3;

        half2 a[ncols_dst][16];
        float yd[ncols_dst], ys[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int4 * ap = (const int4 *) (aq + (size_t) j*stride_col_aq + t*16);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int4 av = ap[c];
                a[j][4*c + 0] = *((const half2 *) &av.x);
                a[j][4*c + 1] = *((const half2 *) &av.y);
                a[j][4*c + 2] = *((const half2 *) &av.z);
                a[j][4*c + 3] = *((const half2 *) &av.w);
            }
            const float2 ds = __half22float2(ads[j*stride_col_ads + t]);
            yd[j] = ds.x;
            ys[j] = ds.y;
        }

#pragma unroll
        for (int i = 0; i < KQ_ROWS; ++i) {
            const char * xr = xbase + i*row_bytes;
            // PTX = 3: the same loop with the qs / header reads as ld.global.nc (__ldg; the grouped row set comes from the table)
            const uint4 q = (PTX == 3 || PTX == 4) ? __ldg((const uint4 *) (xr + 16*t)) : *((const uint4 *) (xr + 16*t));
            const uint4 h = (PTX == 3 || PTX == 4) ? __ldg((const uint4 *) (xr + htail + 16*sb)) : *((const uint4 *) (xr + htail + 16*sb));

            const uint32_t Q = __byte_perm(h.y, h.z, selQ);
            const uint32_t V = __byte_perm(h.w, h.w, selV);
            const uint32_t X = ghi ? (((Q >> 2) & 0x00300030u) | (V & 0x0000000Fu) | ((V >> 4) & 0x000F0000u) | 0x64006400u)
                                   : ((Q & 0x003F003Fu) | 0x64006400u);
            const float2 scm = __half22float2(__hsub2(*((const half2 *) &X), magic_sc));
            const float2 dm  = __half22float2(*((const half2 *) &h.x));

            // word k of the group: bytes 4k..4k+3 = values 4k..4k+3 (low nibbles) and 4k+16..4k+19 (high nibbles)
            //   slot 4k+0 = (v[4k],    v[4k+2]),  slot 4k+1 = (v[4k+16], v[4k+18]),
            //   slot 4k+2 = (v[4k+1],  v[4k+3]),  slot 4k+3 = (v[4k+17], v[4k+19])  -- kq's w[] order.
            // Each word is consumed right away (fewer live registers); se still sees slots 0, 2, ..., 14 and so
            // slots 1, 3, ..., 15 in kq's order, so every fp16 partial sum is the same.
            half2 se[ncols_dst], so[ncols_dst];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                se[j] = make_half2(0.0f, 0.0f);
                so[j] = make_half2(0.0f, 0.0f);
            }
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w32  = qw[k];
                const uint32_t w32s = qw[k] >> 8;
                uint32_t t0, t1, t2, t3;
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(w32),  "n"(0x000f000f), "n"(0x64006400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(w32),  "n"(0x00f000f0), "n"(0x54005400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2) : "r"(w32s), "n"(0x000f000f), "n"(0x64006400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3) : "r"(w32s), "n"(0x00f000f0), "n"(0x54005400));
                const half2 w0 = __hsub2(*((const half2 *) &t0), magic_lo);
                const half2 w1 = __hsub2(*((const half2 *) &t1), magic_hi);
                const half2 w2 = __hsub2(*((const half2 *) &t2), magic_lo);
                const half2 w3 = __hsub2(*((const half2 *) &t3), magic_hi);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    se[j] = __hfma2(w0, a[j][4*k + 0], se[j]);
                    so[j] = __hfma2(w1, a[j][4*k + 1], so[j]);
                    se[j] = __hfma2(w2, a[j][4*k + 2], se[j]);
                    so[j] = __hfma2(w3, a[j][4*k + 3], so[j]);
                }
            }

            // Same float expressions as kq_decode<Q4_K> + mul_mat_vec_kq (sc, m exact either way), so the compiler
            // contracts them the same way (checked in SASS).
            const float sc = scm.x;
            const float m  = scm.y;
            float scale_e, scale_o, bias;
            scale_e = dm.x*sc;
            scale_o = scale_e;
            bias    = 8.0f*scale_e - dm.y*m;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 fe = __half22float2(se[j]);
                const float2 fo = __half22float2(so[j]);
                sumf[j][i] += yd[j]*(scale_e*(fe.x + fe.y) + scale_o*(fo.x + fo.y) + bias*ys[j]);
            }
        }
    }

    }   // C++ loop

    if constexpr (PTX == 4 || PTX == 5) {
        // PTX = 4 (= 3 + this; 5 = 0's plain loads + this): transposed warp reduction of the 4 rows, as matvec_q4r.cu mode 4. The same xor partners
        // in the same order (16, 8, 4, 2, 1) as warp_reduce_sum, so every row is summed by the same tree (fp add is
        // commutative); only the lanes whose copy is never read are skipped. 6 SHFL per column instead of 20. Row r ends in
        // lane 8r; the cross-warp sum keeps the w = 0, 1, .. order of the path below.
        const int lane = threadIdx.x;
        const bool h16 = lane & 16, h8 = lane & 8;
        float red[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float k0 = h16 ? sumf[j][2] : sumf[j][0], k1 = h16 ? sumf[j][3] : sumf[j][1];
            const float o0 = h16 ? sumf[j][0] : sumf[j][2], o1 = h16 ? sumf[j][1] : sumf[j][3];
            k0 += __shfl_xor_sync(0xffffffffu, o0, 16, 32);
            k1 += __shfl_xor_sync(0xffffffffu, o1, 16, 32);
            float k = h8 ? k1 : k0;
            const float o = h8 ? k0 : k1;
            k += __shfl_xor_sync(0xffffffffu, o, 8, 32);
            k += __shfl_xor_sync(0xffffffffu, k, 4, 32);
            k += __shfl_xor_sync(0xffffffffu, k, 2, 32);
            k += __shfl_xor_sync(0xffffffffu, k, 1, 32);
            red[j] = k;
        }
        const bool wr = (lane & 7) == 0;
        const int  r  = lane >> 3;
        if constexpr (nwarps == 1) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) if (wr) dst[j*stride_col_dst + row0 + r] = red[j];
        } else {
            __shared__ float tmp4[nwarps][ncols_dst][KQ_ROWS];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) if (wr) tmp4[threadIdx.y][j][r] = red[j];
            __syncthreads();
            if (threadIdx.y != 0) return;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (threadIdx.x < KQ_ROWS) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < nwarps; ++w) v += tmp4[w][j][threadIdx.x];
                    dst[j*stride_col_dst + row0 + threadIdx.x] = v;
                }
            }
        }
    } else if constexpr (nwarps == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < KQ_ROWS; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == i) {
                    dst[j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][KQ_ROWS];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < KQ_ROWS; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == 0) {
                    tmp[threadIdx.y][j][i] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.y != 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if (threadIdx.x < KQ_ROWS) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
                    v += tmp[w][j][threadIdx.x];
                }
                dst[j*stride_col_dst + row0 + threadIdx.x] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx, aq, ads, dst, ngroups, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, row0);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst, int nwarps, int minb = 0, int PTX = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, minb > 0 ? minb : 4*(KQ_NWARPS/nwarps))
mul_mat_vec_q4kr(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int ngroups, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    q4kr_body<ncols_dst, nwarps, PTX>(vx, aq, ads, dst, ngroups, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, blockIdx.x*KQ_ROWS);
}

// grouped expert launch (MoE): blockIdx.y = group g of the device table: expert row set tab[g].w, a16 column tab[g].col,
// output column tab[g].out (matvec_internal.cuh mv_group); one column per group
template <int nwarps, int minb = 0, int NC = 1, int PTX = 0>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, minb > 0 ? minb : 4*(KQ_NWARPS/nwarps))
mul_mat_vec_q4kr_grouped(
        const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int ngroups, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    const mv_group gr = tab[blockIdx.y];
    q4kr_body<NC, nwarps, PTX>((const char *) gr.w, aq + (size_t) gr.col*stride_col_aq, ads + (size_t) gr.col*stride_col_ads,
                          dst + (size_t) gr.out*stride_col_dst, ngroups, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                          blockIdx.x*KQ_ROWS);
}

// P100E_MV_Q4KR_PTX (read once; every value gives the same bits): 6 (default) = mode 5 at NC = 1, 4 at NC >= 2; 0 = the C++ loop; 1 = the PTX loop; 3 = the C++
// loop with ld.global.nc qs / header reads; 4 = 3 + the transposed 4-row warp
// reduction of matvec_q4r.cu mode 4; 5 = 0's plain loads + that reduction (P100: the ld.global.nc reads cost ~6 % at NC = 1,
// the reduction saves 3-8 % at NC = 2..4); 6 = 5 at NC = 1, 4 at NC >= 2.
static int q4kr_ptx() {
    static const int on = getenv("P100E_MV_Q4KR_PTX") ? atoi(getenv("P100E_MV_Q4KR_PTX")) : 6;   // default 6
    return on;
}

template <int ncols_dst, int PTX>
static void q4kr_launch_p(const char * vx, const a16_args & a, cudaStream_t stream) {
    const dim3 grid(a.nrows/KQ_ROWS, 1, 1);
    const int sa = a.ngroups*16, sd = a.ngroups, so = a.nrows;
    int nw = 2;
    while (nw > 1 && a.ngroups < WARP_SIZE*nw) nw /= 2;
    if (nw == 1) {
        mul_mat_vec_q4kr<ncols_dst, 1, 0, PTX><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(vx, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    } else if (ncols_dst == 4) {   // fork default for width 4: launch bounds minb = 6 (no spill)
        mul_mat_vec_q4kr<ncols_dst, 2, 6, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(vx, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    } else {
        mul_mat_vec_q4kr<ncols_dst, 2, 0, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(vx, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    }
}
template <int ncols_dst>
static void q4kr_launch_n(const char * vx, const a16_args & a, cudaStream_t stream) {
    switch (q4kr_ptx()) { case 0: q4kr_launch_p<ncols_dst, 0>(vx, a, stream); break; case 3: q4kr_launch_p<ncols_dst, 3>(vx, a, stream); break; case 4: q4kr_launch_p<ncols_dst, 4>(vx, a, stream); break; case 5: q4kr_launch_p<ncols_dst, 5>(vx, a, stream); break;
        case 6: if (ncols_dst == 1) q4kr_launch_p<ncols_dst, 5>(vx, a, stream); else q4kr_launch_p<ncols_dst, 4>(vx, a, stream); break; default: q4kr_launch_p<ncols_dst, 1>(vx, a, stream); break; }
}
// G groups in one launch: grid (nrows / KQ_ROWS, G); nwarps as the plain launch picks for this ngroups
// NC consecutive a16 columns per group (an expert's routed rows): nwarps from ngroups only, so every column's bits equal
// the NC = 1 launch (the fork's width-4 minb = 6 launch bound keeps NC = 4 spill-free)
template <int NC, int PTX>
static void q4kr_grouped_p(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    const dim3 grid(a.nrows/KQ_ROWS, G, 1);
    const int sa = a.ngroups*16, sd = a.ngroups, so = a.nrows;
    int nw = 2;
    while (nw > 1 && a.ngroups < WARP_SIZE*nw) nw /= 2;
    // NC = 6 / 8 (prompt groups) hold NC x 16 activation half2 per thread; the default bound
    // (8 blocks of 64 threads -> 128 registers) spills them, so wide groups take minb = P100E_MV_Q4KR_WIDE_MINB
    // (2 / 3 / 4 / 5, default 4: 255 registers). Launch bounds change register allocation only, not the arithmetic.
    static const int wide_minb = getenv("P100E_MV_Q4KR_WIDE_MINB") ? atoi(getenv("P100E_MV_Q4KR_WIDE_MINB")) : 4;
    if (nw == 1)           mul_mat_vec_q4kr_grouped<1, 0, NC, PTX><<<grid, dim3(WARP_SIZE, 1, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (NC == 4)      mul_mat_vec_q4kr_grouped<2, 6, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (NC >= 6 && wide_minb == 2) mul_mat_vec_q4kr_grouped<2, 2, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (NC >= 6 && wide_minb == 3) mul_mat_vec_q4kr_grouped<2, 3, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (NC >= 6 && wide_minb == 5) mul_mat_vec_q4kr_grouped<2, 5, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (NC >= 6)      mul_mat_vec_q4kr_grouped<2, 4, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else                   mul_mat_vec_q4kr_grouped<2, 0, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
}
template <int NC>
static void q4kr_grouped_n(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    switch (q4kr_ptx()) { case 0: q4kr_grouped_p<NC, 0>(tab, G, a, s); break; case 3: q4kr_grouped_p<NC, 3>(tab, G, a, s); break; case 4: q4kr_grouped_p<NC, 4>(tab, G, a, s); break; case 5: q4kr_grouped_p<NC, 5>(tab, G, a, s); break;
        case 6: if (NC == 1) q4kr_grouped_p<NC, 5>(tab, G, a, s); else q4kr_grouped_p<NC, 4>(tab, G, a, s); break; default: q4kr_grouped_p<NC, 1>(tab, G, a, s); break; }
}
void launch_q4kr_grouped(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) { q4kr_grouped_n<1>(tab, G, a, s); }
void launch_q4kr_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    switch (nc) {
        case 1: q4kr_grouped_n<1>(tab, G, a, s); break;
        case 2: q4kr_grouped_n<2>(tab, G, a, s); break;
        case 3: q4kr_grouped_n<3>(tab, G, a, s); break;
        case 6: q4kr_grouped_n<6>(tab, G, a, s); break;   // prompt groups (P100E_FN_PROMPT_NC)
        case 8: q4kr_grouped_n<8>(tab, G, a, s); break;
        default: q4kr_grouped_n<4>(tab, G, a, s); break;
    }
}

void launch_q4kr(const char * vx, const a16_args & a, int ncols, cudaStream_t s) {
    switch (ncols) {
        case 1: q4kr_launch_n<1>(vx, a, s); break;
        case 2: q4kr_launch_n<2>(vx, a, s); break;
        case 3: q4kr_launch_n<3>(vx, a, s); break;
        case 4: q4kr_launch_n<4>(vx, a, s); break;
        default: break;
    }
}

} // namespace p100e::fast
