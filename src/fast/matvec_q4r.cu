#include "matvec_internal.cuh"
#include <algorithm>
#include <cstdlib>

namespace p100e::fast {

#define Q4R_ROWS 4
#define Q4R_QK 32
#define Q4R_NWARPS 4

// Same activation format and LOP3 half2 expansion as mul_mat_vec_q4_0_a16 in mmvq-f16-sm60.cu; the only
// difference is the weight load: one aligned 8-byte load per thread per row instead of three 4-byte loads
// and two funnel shifts, plus a scale read from the row's scale tail.
// ------------------------------------------------------------------------------------------------- PTX hot loop
// P100E_MV_Q4R_PTX = 1 or 2 (default 4, see q4r_ptx; 0 = the C++ loop below): the same work items, fp16 and fp32 operations in the same
// order, so the same bits (tools/types-test, p100e-fast-moe-gemv-test, P100E_FN_RUN_HASH). What changes:
//   - every load is an explicit ld.global.nc from a per-row pointer set up once and bumped by a constant
//     (the C++ grouped kernel reads its row set through a pointer loaded from the group table, so nvcc emits generic
//     LD.E with 64-bit address math per row and per step; the plain kernel re-derives row*row_bytes every step);
//   - the next step's weight and scale words are loaded before the current step's math (one round trip in flight
//     ahead: most threads of an expert row run 1-2 steps, so the second step's latency was fully exposed);
//   - the unpack (lop3 + sub.rn.f16x2), the 8-long fma.rn.f16x2 chain and the fp16 lo + hi add are written in PTX.
// The fp32 tail (sumf += yd*d*af) stays C++, the expression nvcc contracted before (FMUL yd*d, FFMA af).
template <int OFF>
static __device__ __forceinline__ uint2 q4r_ld2(const char * p) {
    uint2 r;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2+%3];" : "=r"(r.x), "=r"(r.y) : "l"(p), "n"(OFF));
    return r;
}
template <int OFF>
static __device__ __forceinline__ uint4 q4r_ld4(const char * p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
static __device__ __forceinline__ float q4r_ldh(const char * p) {   // one fp16 -> f32 (__half2float of a 2-byte load)
    float r;
    asm volatile("{\n\t.reg .b16 h;\n\tld.global.nc.b16 h, [%1];\n\tcvt.f32.f16 %0, h;\n\t}" : "=f"(r) : "l"(p));
    return r;
}
// p += N in PTX (opaque to NVVM: the pointers stay loop-carried registers, see matvec_wrx.cu bump)
template <int N>
static __device__ __forceinline__ void q4r_bump(const char * & p) { asm("add.s64 %0, %0, %1;" : "+l"(p) : "n"(N)); }
// the 8 dequantized half2 of one 16-value half block (two words), in the C++ loop's w[] order
static __device__ __forceinline__ void q4r_unpack(const uint2 q, uint32_t (&w)[8]) {
    asm("{\n\t.reg .b32 s, ml, mh;\n\t"
        "mov.b32 ml, 0x64086408;\n\tmov.b32 mh, 0x54805480;\n\t"   // half2(1032, 1032), half2(72, 72)
        "lop3.b32 %0, %8, 0x000f000f, 0x64006400, 0xea;\n\t"
        "lop3.b32 %1, %8, 0x00f000f0, 0x54005400, 0xea;\n\t"
        "shr.s32 s, %8, 8;\n\t"
        "lop3.b32 %2, s, 0x000f000f, 0x64006400, 0xea;\n\t"
        "lop3.b32 %3, s, 0x00f000f0, 0x54005400, 0xea;\n\t"
        "lop3.b32 %4, %9, 0x000f000f, 0x64006400, 0xea;\n\t"
        "lop3.b32 %5, %9, 0x00f000f0, 0x54005400, 0xea;\n\t"
        "shr.s32 s, %9, 8;\n\t"
        "lop3.b32 %6, s, 0x000f000f, 0x64006400, 0xea;\n\t"
        "lop3.b32 %7, s, 0x00f000f0, 0x54005400, 0xea;\n\t"
        "sub.rn.f16x2 %0, %0, ml;\n\tsub.rn.f16x2 %1, %1, mh;\n\tsub.rn.f16x2 %2, %2, ml;\n\tsub.rn.f16x2 %3, %3, mh;\n\t"
        "sub.rn.f16x2 %4, %4, ml;\n\tsub.rn.f16x2 %5, %5, mh;\n\tsub.rn.f16x2 %6, %6, ml;\n\tsub.rn.f16x2 %7, %7, mh;\n\t}"
        : "=&r"(w[0]), "=&r"(w[1]), "=&r"(w[2]), "=&r"(w[3]), "=&r"(w[4]), "=&r"(w[5]), "=&r"(w[6]), "=&r"(w[7])
        : "r"(q.x), "r"(q.y));
}
// af = float(lo(s) + hi(s)), s = fma chain from 0 over the 8 slots in order (the C++ loop's s / af)
static __device__ __forceinline__ float q4r_dot8(const uint32_t (&w)[8], const uint4 a0, const uint4 a1) {
    float af;
    asm("{\n\t.reg .b32 s;\n\t.reg .f16 l, h;\n\t"
        "mov.b32 s, 0;\n\t"
        "fma.rn.f16x2 s, %1, %9, s;\n\tfma.rn.f16x2 s, %2, %10, s;\n\tfma.rn.f16x2 s, %3, %11, s;\n\tfma.rn.f16x2 s, %4, %12, s;\n\t"
        "fma.rn.f16x2 s, %5, %13, s;\n\tfma.rn.f16x2 s, %6, %14, s;\n\tfma.rn.f16x2 s, %7, %15, s;\n\tfma.rn.f16x2 s, %8, %16, s;\n\t"
        "mov.b32 {l, h}, s;\n\tadd.rn.f16 l, l, h;\n\tcvt.f32.f16 %0, l;\n\t}"
        : "=f"(af)
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]),
          "r"(a0.x), "r"(a0.y), "r"(a0.z), "r"(a0.w), "r"(a1.x), "r"(a1.y), "r"(a1.z), "r"(a1.w));
    return af;
}

// sumf of the PTX path: thread work items t = tid, tid + nthreads, .. < 2*nblocks, as the C++ loop
template <int ncols_dst, int nwarps, int MODE>
static __device__ __forceinline__ void q4r_accum_ptx(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        const int nblocks, const int row_bytes, const int stride_col_aq, const int stride_col_ads, const int row0,
        float (&sumf)[ncols_dst][Q4R_ROWS]) {
    constexpr int NT = WARP_SIZE*nwarps;
    const int tid = threadIdx.x + threadIdx.y*WARP_SIZE;
    const int nt  = 2*nblocks;
    if (tid >= nt) return;
    // item t: weights at 16*(t >> 1) + 8*(t & 1) = 8t, scale at 16*nblocks + 2*(t >> 1); activations at byte 32t,
    // scale yd at byte 4*(t >> 1) of the column. NT is even, so each step adds 8*NT / NT / 32*NT / 2*NT bytes.
    const char * const xb = vx + (size_t) row0*row_bytes;
    const char * pw[Q4R_ROWS];
    const char * ps[Q4R_ROWS];
#pragma unroll
    for (int i = 0; i < Q4R_ROWS; ++i) {
        pw[i] = xb + (size_t) i*row_bytes + 8*tid;
        ps[i] = xb + (size_t) i*row_bytes + 16*nblocks + 2*(tid >> 1);
    }
    const char * pa[ncols_dst];
    const char * pd[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        pa[j] = (const char *) (aq + (size_t) j*stride_col_aq) + 32*tid;
        pd[j] = (const char *) (ads + (size_t) j*stride_col_ads) + 4*(tid >> 1);
    }
    uint2 q[Q4R_ROWS];
    float d[Q4R_ROWS];
    if constexpr (MODE == 1) {
#pragma unroll
        for (int i = 0; i < Q4R_ROWS; ++i) { q[i] = q4r_ld2<0>(pw[i]); d[i] = q4r_ldh(ps[i]); }
    }
    for (int t = tid; ; t += NT) {
        if constexpr (MODE != 1) {
#pragma unroll
            for (int i = 0; i < Q4R_ROWS; ++i) { q[i] = q4r_ld2<0>(pw[i]); d[i] = q4r_ldh(ps[i]); }
        }
        uint4 a0[ncols_dst], a1[ncols_dst];
        float yd[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            a0[j] = q4r_ld4<0>(pa[j]); a1[j] = q4r_ld4<16>(pa[j]);
            yd[j] = q4r_ldh(pd[j]);
            q4r_bump<32*NT>(pa[j]); q4r_bump<2*NT>(pd[j]);
        }
        const bool more = t + NT < nt;
        uint2 qn[Q4R_ROWS];
        float dn[Q4R_ROWS];
#pragma unroll
        for (int i = 0; i < Q4R_ROWS; ++i) {
            q4r_bump<8*NT>(pw[i]); q4r_bump<NT>(ps[i]);
            if constexpr (MODE == 1) {
                if (more) { qn[i] = q4r_ld2<0>(pw[i]); dn[i] = q4r_ldh(ps[i]); }
                else      { qn[i] = make_uint2(0, 0); dn[i] = 0.0f; }
            } else if constexpr (MODE == 2) {
                if (more) asm volatile("prefetch.global.L2 [%0];" :: "l"(pw[i]));
            }
        }
#pragma unroll
        for (int i = 0; i < Q4R_ROWS; ++i) {
            uint32_t w[8];
            q4r_unpack(q[i], w);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float af = q4r_dot8(w, a0[j], a1[j]);
                sumf[j][i] += yd[j]*d[i]*af;
            }
        }
        if (!more) break;
        if constexpr (MODE == 1) {
#pragma unroll
            for (int i = 0; i < Q4R_ROWS; ++i) { q[i] = qn[i]; d[i] = dn[i]; }
        }
    }
}

// Kernel body (one block = Q4R_ROWS rows at row0 of the row set vx), shared by the plain and the grouped expert launch:
// same source, so the grouped result is bitwise the plain one.
template <int ncols_dst, int nwarps, int PTX>
static __device__ __forceinline__ void q4r_body(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst, const int row0) {
#if defined(FP16_AVAILABLE)
    // nwarps == 1: the warp works alone (threadIdx.y = 0 in the classic launch; the IW launch below puts IW such warps,
    // each on its own 4 rows, in one block)
    const int tid      = nwarps == 1 ? (int) threadIdx.x : (int) (threadIdx.x + threadIdx.y*WARP_SIZE);
    const int nthreads = WARP_SIZE*nwarps;

    const half2 magic_lo = __float2half2_rn(1032.0f);
    const half2 magic_hi = __float2half2_rn(  72.0f);

    float sumf[ncols_dst][Q4R_ROWS] = {{0.0f}};

    const char * const xbase = vx + (size_t) row0*row_bytes;
    const int dtail = 16*nblocks;

    if constexpr (PTX == 1 || PTX == 2) q4r_accum_ptx<ncols_dst, nwarps, PTX>(vx, aq, ads, nblocks, row_bytes, stride_col_aq, stride_col_ads, row0, sumf);
    else {
    for (int t = tid; t < 2*nblocks; t += nthreads) {
        const int kb = t >> 1;
        const int kh = t &  1;

        half2 a[ncols_dst][8];
        float yd[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const half2 * ap = aq + (size_t) j*stride_col_aq + kb*(Q4R_QK/2) + kh*8;
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int4 av = *((const int4 *) (ap + 4*c2));
                a[j][4*c2 + 0] = *((const half2 *) &av.x);
                a[j][4*c2 + 1] = *((const half2 *) &av.y);
                a[j][4*c2 + 2] = *((const half2 *) &av.z);
                a[j][4*c2 + 3] = *((const half2 *) &av.w);
            }
            yd[j] = __low2float(ads[j*stride_col_ads + kb]);
        }

#pragma unroll
        for (int i = 0; i < Q4R_ROWS; ++i) {
            const char * xr = xbase + i*row_bytes;
            // PTX = 3: the same loop with the weight and scale reads as ld.global.nc (__ldg); the grouped kernel's row set comes
            // from the group table, so without it nvcc emits generic LD.E for them
            const uint2 q = PTX >= 3 ? __ldg((const uint2 *) (xr + 16*kb + 8*kh)) : *((const uint2 *) (xr + 16*kb + 8*kh));
            const float d = __half2float(PTX >= 3 ? __ldg((const half *) (xr + dtail + 2*kb)) : *((const half *) (xr + dtail + 2*kb)));

            half2 w[8];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int w32  = k == 0 ? (int) q.x : (int) q.y;
                const int w32s = w32 >> 8;
                int t0, t1, t2, t3;
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t0) : "r"(w32),  "n"(0x000f000f), "n"(0x64006400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t1) : "r"(w32),  "n"(0x00f000f0), "n"(0x54005400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t2) : "r"(w32s), "n"(0x000f000f), "n"(0x64006400));
                asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(t3) : "r"(w32s), "n"(0x00f000f0), "n"(0x54005400));
                w[4*k + 0] = __hsub2(*((const half2 *) &t0), magic_lo);
                w[4*k + 1] = __hsub2(*((const half2 *) &t1), magic_hi);
                w[4*k + 2] = __hsub2(*((const half2 *) &t2), magic_lo);
                w[4*k + 3] = __hsub2(*((const half2 *) &t3), magic_hi);
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                half2 s = make_half2(0.0f, 0.0f);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    s = __hfma2(w[c], a[j][c], s);
                }
                const float af = __half2float(__hadd(__low2half(s), __high2half(s)));
                sumf[j][i] += yd[j]*d*af;
            }
        }
    }

    }   // C++ loop

    if constexpr (PTX == 4) {
        // Transposed warp reduction of the 4 rows: the same xor partners in the same order (16, 8, 4, 2, 1) as
        // warp_reduce_sum, so every row is summed by the same tree (fp add is commutative, so a + b and b + a are the same
        // bits); it only skips the lanes whose copy is never read. 6 SHFL per column instead of 20. Row r ends in lane 8r.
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
            __shared__ float tmp4[nwarps][ncols_dst][Q4R_ROWS];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) if (wr) tmp4[threadIdx.y][j][r] = red[j];
            __syncthreads();
            if (threadIdx.y != 0) return;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (threadIdx.x < Q4R_ROWS) {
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
            for (int i = 0; i < Q4R_ROWS; ++i) {
                const float v = warp_reduce_sum(sumf[j][i]);
                if (threadIdx.x == i) {
                    dst[j*stride_col_dst + row0 + i] = v;
                }
            }
        }
    } else {
        __shared__ float tmp[nwarps][ncols_dst][Q4R_ROWS];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < Q4R_ROWS; ++i) {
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
            if (threadIdx.x < Q4R_ROWS) {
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
    GGML_UNUSED_VARS(vx, aq, ads, dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, row0);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

template <int ncols_dst, int nwarps, int PTX>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, (ncols_dst >= 6 ? 2 : 4)*(Q4R_NWARPS/nwarps))
mul_mat_vec_q4r(
        const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    q4r_body<ncols_dst, nwarps, PTX>(vx, aq, ads, dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, blockIdx.x*Q4R_ROWS);
}

// grouped expert launch (MoE): blockIdx.y = group of the device table (matvec_internal.cuh mv_group), one column per group
template <int nwarps, int NC, int PTX>
static __global__ void __launch_bounds__(WARP_SIZE*nwarps, (NC >= 6 ? 2 : 4)*(Q4R_NWARPS/nwarps))
mul_mat_vec_q4r_grouped(
        const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    const mv_group gr = tab[blockIdx.y];
    q4r_body<NC, nwarps, PTX>((const char *) gr.w, aq + (size_t) gr.col*stride_col_aq, ads + (size_t) gr.col*stride_col_ads,
                         dst + (size_t) gr.out*stride_col_dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                         blockIdx.x*Q4R_ROWS);
}

// P100E_MV_Q4R_IW = 2 or 4 (default 1): the one-warp shapes (the expert ffn_down, n_in 640) with IW
// independent warps per block, warp y on rows (IW*bx + y)*4 .. +3: the same per-row work as the one-warp launch (the
// body sees nwarps = 1), so the same bits; it lifts the 32-blocks-per-SM cap (sm_60: 32 one-warp blocks = 32 of 64 warps).
template <int IW, int NC, int PTX>
static __global__ void __launch_bounds__(WARP_SIZE*IW, (NC >= 6 ? 2 : 4)*Q4R_NWARPS/IW)
mul_mat_vec_q4r_grouped_iw(
        const mv_group * __restrict__ tab, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
        float * __restrict__ dst, const int nblocks, const int row_bytes,
        const int stride_col_aq, const int stride_col_ads, const int stride_col_dst) {
    const mv_group gr = tab[blockIdx.y];
    q4r_body<NC, 1, PTX>((const char *) gr.w, aq + (size_t) gr.col*stride_col_aq, ads + (size_t) gr.col*stride_col_ads,
                         dst + (size_t) gr.out*stride_col_dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst,
                         (blockIdx.x*IW + threadIdx.y)*Q4R_ROWS);
}
static int q4r_iw() {
    static const int v = getenv("P100E_MV_Q4R_IW") ? atoi(getenv("P100E_MV_Q4R_IW")) : 1;
    return v;
}

// G groups in one launch: grid (nrows / Q4R_ROWS, G); nwarps as q4r_launch<1> picks
// NC consecutive a16 columns per group: nwarps from ngroups only (as the NC = 1 grouped launch), so a column's bits never
// depend on NC (the plain launch_q4r picks nwarps by NC, which is why its NC = 4 sums differ; the grouped path does not)
// P100E_MV_Q4R_PTX (read once; every value gives the same bits): 4 = 3 + transposed reduction; 0 = the C++ loop; 1 = the PTX loop with the next
// step's weights double-buffered; 2 = the PTX loop with an L2 prefetch of the next step instead; 3 = the C++ loop with
// ld.global.nc weight / scale reads; 4 = 3 plus a transposed 4-row warp reduction (same trees, fewer shuffles). 1 and 2 are slower on the RTX 3070.
static int q4r_ptx() {
    static const int on = getenv("P100E_MV_Q4R_PTX") ? atoi(getenv("P100E_MV_Q4R_PTX")) : 4;
    return on;
}

template <int NC, int PTX>
static void q4r_grouped_p(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    const dim3 grid(a.nrows/Q4R_ROWS, G, 1);
    const int sa = a.ngroups*16, sd = a.ngroups, so = a.nrows;
    int nw = 4;
    while (nw > 1 && 2*a.ngroups < WARP_SIZE*nw) nw /= 2;
    const int iw = PTX >= 3 ? q4r_iw() : 1;   // the PTX loops (1, 2) index by threadIdx.y: classic launch only
    if (nw == 1 && iw == 2 && (a.nrows/Q4R_ROWS) % 2 == 0)
        mul_mat_vec_q4r_grouped_iw<2, NC, PTX><<<dim3(a.nrows/(2*Q4R_ROWS), G, 1), dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (nw == 1 && iw == 4 && (a.nrows/Q4R_ROWS) % 4 == 0)
        mul_mat_vec_q4r_grouped_iw<4, NC, PTX><<<dim3(a.nrows/(4*Q4R_ROWS), G, 1), dim3(WARP_SIZE, 4, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (nw == 1) mul_mat_vec_q4r_grouped<1, NC, PTX><<<grid, dim3(WARP_SIZE, 1, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else if (nw == 2) mul_mat_vec_q4r_grouped<2, NC, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
    else              mul_mat_vec_q4r_grouped<4, NC, PTX><<<grid, dim3(WARP_SIZE, 4, 1), 0, s>>>(tab, a.aq, a.ads, a.dst, a.ngroups, a.row_bytes, sa, sd, so);
}
template <int NC>
static void q4r_grouped_n(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    switch (q4r_ptx()) {
        case 0:  q4r_grouped_p<NC, 0>(tab, G, a, s); break;
        case 2:  q4r_grouped_p<NC, 2>(tab, G, a, s); break;
        case 3:  q4r_grouped_p<NC, 3>(tab, G, a, s); break;
        case 4:  q4r_grouped_p<NC, 4>(tab, G, a, s); break;
        default: q4r_grouped_p<NC, 1>(tab, G, a, s); break;
    }
}
void launch_q4r_grouped(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) { q4r_grouped_n<1>(tab, G, a, s); }
void launch_q4r_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    switch (nc) {
        case 1: q4r_grouped_n<1>(tab, G, a, s); break;
        case 2: q4r_grouped_n<2>(tab, G, a, s); break;
        case 3: q4r_grouped_n<3>(tab, G, a, s); break;
        case 6: q4r_grouped_n<6>(tab, G, a, s); break;   // prompt groups (P100E_FN_PROMPT_NC)
        case 8: q4r_grouped_n<8>(tab, G, a, s); break;
        default: q4r_grouped_n<4>(tab, G, a, s); break;
    }
}

template <int ncols_dst, int PTX>
static void q4r_launch_p(const char * vx, const half2 * aq, const half2 * ads, float * dst, int nblocks, int nrows,
        int row_bytes, int stride_col_aq, int stride_col_ads, int stride_col_dst, cudaStream_t stream) {
    const dim3 grid(nrows/Q4R_ROWS, 1, 1);
    // The split of a row over threads and the cross-warp sum depend on nwarps. Default (P100E_MV_Q4R_TINV unset / 0):
    // 4 warps at T = 1, 2 warps for T >= 2 (columns at T >= 2 differ from
    // T = 1 in the low bits). P100E_MV_Q4R_TINV=1: 4 warps for NC <= 4 too, so the MTP verify columns equal the T = 1
    // call bit for bit, at the same speed (3070: 5120 x 5120 T = 2 / 4 42.6 / 44.5 -> 42.2 / 44.3 us). =2: 4 warps for
    // every NC (T-invariant batched decode too; costs 12-25% at T = 8: 56 -> 63, 162 -> 187, 169 -> 211 us, the 2.5
    // groups per thread of a 5120 row leave threads idle). Read once, at the first launch.
    static const int tinv = getenv("P100E_MV_Q4R_TINV") ? atoi(getenv("P100E_MV_Q4R_TINV")) : 0;
    int nw = ncols_dst == 1 || (tinv >= 1 && ncols_dst <= 4) || tinv >= 2 ? Q4R_NWARPS : 2;
    while (nw > 1 && 2*nblocks < WARP_SIZE*nw) {
        nw /= 2;
    }
    switch (nw) {
        case 1:
            mul_mat_vec_q4r<ncols_dst, 1, PTX><<<grid, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            break;
        case 2:
            mul_mat_vec_q4r<ncols_dst, 2, PTX><<<grid, dim3(WARP_SIZE, 2, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            break;
        default:
            mul_mat_vec_q4r<ncols_dst, 4, PTX><<<grid, dim3(WARP_SIZE, 4, 1), 0, stream>>>(
                vx, aq, ads, dst, nblocks, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst);
            break;
    }
}
template <int ncols_dst>
static void q4r_launch(const char * vx, const half2 * aq, const half2 * ads, float * dst, int nblocks, int nrows,
        int row_bytes, int stride_col_aq, int stride_col_ads, int stride_col_dst, cudaStream_t stream) {
    switch (q4r_ptx()) {
        case 0:  q4r_launch_p<ncols_dst, 0>(vx, aq, ads, dst, nblocks, nrows, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream); break;
        case 2:  q4r_launch_p<ncols_dst, 2>(vx, aq, ads, dst, nblocks, nrows, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream); break;
        case 3:  q4r_launch_p<ncols_dst, 3>(vx, aq, ads, dst, nblocks, nrows, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream); break;
        case 4:  q4r_launch_p<ncols_dst, 4>(vx, aq, ads, dst, nblocks, nrows, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream); break;
        default: q4r_launch_p<ncols_dst, 1>(vx, aq, ads, dst, nblocks, nrows, row_bytes, stride_col_aq, stride_col_ads, stride_col_dst, stream); break;
    }
}

void launch_q4r(const char * vx, const a16_args & a, int ncols, cudaStream_t s) {
    const int sa = a.ngroups*16, sd = a.ngroups, so = a.nrows;
    // q4r_launch takes nblocks = n_in/32 (= ngroups)
    switch (ncols) {
#define C(N) case N: q4r_launch<N>(vx, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes, sa, sd, so, s); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: break;
    }
}

} // namespace p100e::fast
