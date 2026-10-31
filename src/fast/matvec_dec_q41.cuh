// p100e fast: Q4_1 decoder for the warp-rows multi-column kernel mv_wrm (matvec_wrm.cuh), .
//
// The weights stay the untouched GGUF block_q4_1 rows (LAYOUT_KQRAW, no repack): one 20-byte block = (d, m) half2 +
// 16 bytes of nibbles = exactly one 32-value a16 group, so group t of a row is block t. qs byte i holds value i (low
// nibble) and value i + 16 (high nibble); the a16 slot order (matvec_dec.cuh a16_group: slot 4k = (v[4k], v[4k+2]),
// 4k+1 = (v[16+4k], v[18+4k]), 4k+2 = (v[4k+1], v[4k+3]), 4k+3 = (v[17+4k], v[19+4k])) is the q4kr order, so qs word
// K expands with the same LOP3 magic as dec_q4kr::chunk<K> (lo nibbles of bytes 0 / 2 -> slot 4K, hi -> 4K+1, the word
// >> 8 -> slots 4K+2 / 4K+3). The nibbles are centred (q - 8, magic 1032 / 72) so the fp16 HFMA2 partial sums stay
// small; the block's value d*q + m = d*(q - 8) + (8d + m), so per (row, column, group)
//   acc = fma(yd, fma(d, se + so, (8d + m)*ys), acc)        yd = the group's amax, ys = its normalized sum
// (fin_acc, the wrm kAcc tail). Loads: the block is only 4-byte aligned (20t), so five 32-bit loads per (row, group);
// the 32 lanes of a warp read 32 consecutive blocks = 640 contiguous bytes, every sector used.
// Every geometry / NC sums a (row, column) the same way (mv_wrm), so the rows are T-invariant; the order differs from
// the fork's kernel (matvec_q41.cu: uncentred nibbles, half blocks per thread, smem warp reduction): equal within fp
// tolerance, not bitwise.
#pragma once
#include "matvec_dec.cuh"

namespace p100e::fast {

template <int LP>
struct dec_q41 {
    template <int L> using rebind = dec_q41<L>;
    static constexpr bool kAcc = true;
    struct raw { uint32_t dm; uint32_t q[4]; };
    __device__ __forceinline__ explicit dec_q41(const int) {}
    __device__ __forceinline__ void pin() {}
    __device__ __forceinline__ void load(raw & r, const char * xr, const int t, const int /*nb*/) const {
        const uint32_t * p = (const uint32_t *) (xr + 20*t);
        r.dm = wld<LP>(p);
        r.q[0] = wld<LP>(p + 1); r.q[1] = wld<LP>(p + 2); r.q[2] = wld<LP>(p + 3); r.q[3] = wld<LP>(p + 4);
    }
    struct sc { float e, b; };
    __device__ __forceinline__ sc prep(const raw & r) const {
        const float2 dm = __half22float2(as_h2(r.dm));
        sc s;
        s.e = dm.x;
        s.b = fmaf(8.0f, dm.x, dm.y);
        return s;
    }
    template <int K>
    static __device__ __forceinline__ void chunk(const raw & r, half2 (&w)[4]) {
        const half2 magic_lo = __float2half2_rn(1032.0f);   // 1024 + 8
        const half2 magic_hi = __float2half2_rn(  72.0f);   //   64 + 8
        const uint32_t q = r.q[K];
        w[0] = __hsub2(as_h2(lop_lo(q)),      magic_lo);
        w[1] = __hsub2(as_h2(lop_hi(q)),      magic_hi);
        w[2] = __hsub2(as_h2(lop_lo(q >> 8)), magic_lo);
        w[3] = __hsub2(as_h2(lop_hi(q >> 8)), magic_hi);
    }
    static __device__ __forceinline__ float fin_acc(const float acc, const half2 se, const half2 so, const sc & s,
                                                    const float yd, const float ys) {
        const float2 fe = __half22float2(se);
        const float2 fo = __half22float2(so);
        return fmaf(yd, fmaf(s.e, (fe.x + fe.y) + (fo.x + fo.y), s.b*ys), acc);
    }
};

// T = 1..8 columns on raw Q4_1 rows (matvec_wrm_q41.cu); never false for a 4-byte aligned row stride (the unstaged
// geometry takes any shape)
bool wrm_run_q41(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s);

} // namespace p100e::fast
