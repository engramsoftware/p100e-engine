// p100e fast: "wrm" - warp rows over NC = 1..8 activation columns with the weight loads AND the dequant shared by the
// columns (the MTP verify batches T = 2..4, prefill chunks of <= 8 columns), and q8_wrm, the q8_0 counterpart.
//
// Why: the P100 (GP100) issues one warp instruction per cycle on each of its 2 schedulers per SM, and the decode GEMVs
// are close to that limit already at T = 1. wrcp (matvec_wr.cu) runs dot() once per (row, column): the compiler shares
// the half2 dequant across the columns but re-runs the scale/header decode per column and re-derives the 64-bit row
// addresses every iteration (~219 instructions per row and 32-group step at T = 3 vs ~121 at T = 1, SASS of
// mv_wrcp<q4kr, 16, 2, 3>), so T = 3 cost ~1.6x T = 1 although the weights are read once.
// Here every (row, group) is decoded once: prep() (scales / bias) once per row, then chunk by chunk (4 half2 weights
// at a time) the HFMA2s of every column, then fin() per (row, column). Per (row, column, group) that is the 16 HFMA2
// and the fp32 epilogue, nothing else (mv_wrm<q4kr, 16, 2, 4>: ~180 instructions per row-group step vs ~260).
//
// Bit identity: per (row, column) the fp16 partial sums se (even slots 0, 2, .., 14) and so (odd slots) are the same
// HFMA2 chains in the same order as dot(), and fin() is dot()'s fp32 expression (matvec_dec.cuh), so every group adds
// the same value; a lane walks its groups t = lane, lane + 32, ... in order and the row closes with the same xor warp
// tree. Column j of a call therefore equals the T = 1 warp-rows kernels (wr / wrp / wrq) on column j, bit for bit,
// whatever NC, geometry, staging mode or phase split.
//
// Activation staging (shared memory, group-major records, see wrm_rec):
//   MODE 1: all groups of the NC columns staged once per block, persistent row tiles (as wrcp);
//   MODE 2: K phases of kpg groups (a multiple of 32, so a lane's group order is unchanged): per round of tiles the
//           block stages phase by phase (2 syncs per phase) - n_in 8704 (ffn_down) at 3-4 columns, which do not fit
//           in 48 KB (wrcp: 2 + 2 columns = the weights read twice);
//   MODE 3: hybrid - the first NS columns staged (all groups), the others read through the read-only cache, every
//           block's warps walking the same groups at about the same time (no syncs after the staging);
//   MODE 0: no staging, activations through the read-only cache, one tile per warp: tiny n_out (the 24-row
//           ssm_alpha / ssm_beta shards: wrcp put all 24 rows on ONE block of 16 warps).
// Output: mv_dst, so one launch over a concatenated weight (gate|up, qkv|gate|beta|alpha) can write every part to its
// own [T][n_part] buffer (matvec_prequantized_parts).
#include "matvec_wrm.cuh"
#include "matvec_q8s.cuh"
#include "matvec_dec_q4r.cuh"

namespace p100e::fast {

const char * wrm_geo_name(int g) {
    static char buf[64];
    switch (g) {
#define X(ID, KIND, NW, RW, PF, NS, LP, WIDE) case ID: \
        snprintf(buf, sizeof buf, "wrm %s nw%d rw%d pf%d ns%d lp%d", KIND == 1 ? "st" : KIND == 0 ? "ldg" : "hyb", NW, RW, \
                 (int) PF, KIND == 3 ? NS : KIND == 1 ? 4 : 0, LP); \
        return buf;
        WRM_GEOS(X)
#undef X
        default: return "?";
    }
}

// T = 1..8 columns (up to 4 per launch) on the warp-rows layouts; false = not handled (the caller falls back to wrcp)
bool launch_wrm(int layout, const char * vx, const a16_args & a, int ncols, cudaStream_t s) {
    const int geo = mv_tune.wrm_geo, kpg = mv_tune.wrm_kpg;
    switch (layout) {
        case LAYOUT_Q4KR: return wrm_run_q4kr(vx, a, ncols, geo, kpg, s);
        case LAYOUT_Q3R:  return wrm_run_q3r(vx, a, ncols, geo, kpg, s);
        case LAYOUT_Q5KR: return wrm_run_q5kr(vx, a, ncols, geo, kpg, s);
        case LAYOUT_Q6R2: return wrm_run_q6r2(vx, a, ncols, geo, kpg, s);
        case LAYOUT_Q4R:  return wrm_run_q4r(vx, a, ncols, geo, kpg, s);   // Q4_0, P100E_MV_Q4R_WRM
        case LAYOUT_Q6R3:
            // P100E_MV_Q6_H16 = 1 / 2: the dec_q6h tail (matvec_dec_q6h.cuh); a16_gemv routes T = 1 here too
            if (mv_tune.q6h == 1) return wrm_run_q6h1(vx, a, ncols, geo, kpg, s);
            if (mv_tune.q6h == 2) return mv_tune.q6x ? wrm_run_q6x(vx, a, ncols, geo, kpg, s) : wrm_run_q6h2(vx, a, ncols, geo, kpg, s);
            return wrm_run_q6r3(vx, a, ncols, geo, kpg, s);
        default: return false;
    }
}

// ------------------------------------------------------------------------------------------------- q8_0, T columns
// Q8_0 repacked row (matvec.cu): [qs plane 32*nb][d plane nb halves]; chunk c = 16 weights = one uint4 at 16c, scale
// d[c >> 1]. Per (row, column) exactly the sums of q8r_gemv / q8_wr / q8_wrt: lane l takes the chunks l, l + 32, ...
// in order, acc = fma(d, chunk FMA chain, acc), then the xor warp tree - so column j equals the T = 1 kernels on
// column j. The q8_0 verify shards (24-row ssm_alpha / ssm_beta, 512-row attn_k / attn_v) are latency bound at
// T >= 2 (a few warps per SM, one DRAM round trip per chunk step): U chunk steps of weight loads are issued at once.
static __device__ __forceinline__ float q8m_chunk(const uint4 q, const float4 (&xv)[4]) {   // = q8_chunk (matvec_wr.cu)
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        s = fmaf((float) (int8_t) (qw[c]      ), xv[c].x, s);
        s = fmaf((float) (int8_t) (qw[c] >>  8), xv[c].y, s);
        s = fmaf((float) (int8_t) (qw[c] >> 16), xv[c].z, s);
        s = fmaf((float) (int8_t) (qw[c] >> 24), xv[c].w, s);
    }
    return s;
}

template <int NW, int RW, int T, int U>
static __global__ void __launch_bounds__(WARP_SIZE*NW)
q8_wrm(const char * __restrict__ w, const float * __restrict__ x, const mv_dst dst, const int nb, const int n_in,
       const int n_out, const int row_bytes) {
    const int lane = threadIdx.x;
    const int nch  = 2*nb;
    const int row0 = (blockIdx.x*NW + threadIdx.y)*RW;
    if (row0 >= n_out) return;
    const char * xr[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) xr[i] = wrm_pin(w + (size_t) min(row0 + i, n_out - 1)*row_bytes);
    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) acc[i][j] = 0.0f;
    for (int c0 = lane; c0 < nch; c0 += WARP_SIZE*U) {
        uint4 q[U][RW];
        unsigned short db[U][RW];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + WARP_SIZE*u;
            if (U == 1 || c < nch) {
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    q[u][i]  = __ldg((const uint4 *) (xr[i] + 16*c));
                    db[u][i] = __ldg((const unsigned short *) (xr[i] + 32*nb + 2*(c >> 1)));
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + WARP_SIZE*u;
            if (U == 1 || c < nch) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    float4 xv[4];
                    const float4 * xp = (const float4 *) (x + (size_t) j*n_in + 16*c);
#pragma unroll
                    for (int k = 0; k < 4; ++k) xv[k] = __ldg(xp + k);
#pragma unroll
                    for (int i = 0; i < RW; ++i) {
                        const float d = __half2float(*((const half *) &db[u][i]));
                        acc[i][j] = fmaf(d, q8m_chunk(q[u][i], xv), acc[i][j]);
                    }
                }
            }
        }
    }
    float mine = 0.0f;   // see mv_wrm: lane i*T + j keeps and stores the (row i, column j) sum
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_reduce_sum(acc[i][j]);
            if (lane == i*T + j) mine = v;
        }
    const int i = lane / T, j = lane - (lane / T)*T;
    if (lane < RW*T && row0 + i < n_out) {
        if (dst.np == 1) dst.y[0][(size_t) j*n_out + row0 + i] = mine;
        else             mv_store(dst, j, row0 + i, mine);
    }
}

// ------------------------------------------------------------------------------------------------- q8_0, staged
// q8_wrs: the T = 2..4 counterpart of the T = 1 kernel 215 (q8_wr STAGE, matvec_wr.cu). The f32
// activations of all T columns are staged once per block in shared memory (T x n_in x 4 B: 48 KB for the ssm_out shard,
// n_in 3072, at T = 4) and the block walks persistent row tiles; q8_wrm reads them through L1 (48 KB of x per 4-column
// sweep does not fit the 24 KB L1, so every warp re-reads them from L2: 70.9 us vs 38.7 us at T = 1 on the P100).
// Layout: plane (j*4 + k) holds float4 k of every 16-value chunk of column j, plane stride PS float4 (a compile-time
// constant so every shared load is [one register + immediate]); lanes read consecutive float4: conflict free.
// Hot loop in inline PTX: ld.global.nc from per-row pointers bumped by constants (add.s64, opaque to NVVM), the 16 int8
// -> f32 conversions once per (row, chunk) for all columns (bfe.s32 + cvt.rn.f32.s32 = one I2F.F32.S8 with byte select),
// then per (row, column) the chunk's fma.rn.f32 chain and acc = fma.rn(d, chain, acc).
// Bit identity: per (row, column) these are q8m_chunk / q8_chunk's operations in the same order - s = fma(w0, x0, +0),
// s = fma(w1, x1, s), ..., s = fma(w15, x15, s); acc = fma(d, s, acc) - over the same lane-strided chunks c = lane,
// lane + 32, ... in order, closed by the same xor warp tree; the converted weights and f16 scale are exact. So column j
// equals q8_wr / q8_wrm / q8r_gemv on column j, bit for bit, at any T and geometry.
// Shapes: n_in % 1024 == 0 (two 32-chunk steps per pass, no lane predicates) and 2*nb <= PS; else false (q8_wrm runs).
// (the inline-PTX helpers q8s_ld4 / q8s_ldh / q8s_bump / q8s_cvt / q8s_h2f / q8s_lx / q8s_dot: matvec_q8s.cuh)

template <int NW, int RW, int T, int PS>
static __global__ void __launch_bounds__(WARP_SIZE*NW, 1)
q8_wrs(const char * __restrict__ w, const float * __restrict__ x, const mv_dst dst, const int nb, const int n_out,
       const int row_bytes) {
    extern __shared__ float4 q8s_sm[];
    constexpr int PSB = PS*16;   // plane stride, bytes
    const int lane = threadIdx.x;
    const int nch  = 2*nb;
    {
        const int tid = threadIdx.x + WARP_SIZE*threadIdx.y;
        const float4 * xg = (const float4 *) x;   // [T][nch][4] float4, columns contiguous
        const int per = 4*nch;
        for (int i = tid; i < T*per; i += WARP_SIZE*NW) {
            const int j = i / per, r = i - j*per;
            q8s_sm[(4*j + (r & 3))*PS + (r >> 2)] = __ldg(xg + i);
        }
        __syncthreads();
    }
    const int ntiles = (n_out + RW - 1)/RW;
    const int S2 = nch/64;   // double steps (2 x 32 chunks) per row
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(q8s_sm) + 16*lane;
    for (int tile = blockIdx.x*NW + threadIdx.y; tile < ntiles; tile += gridDim.x*NW) {
        const int row0 = tile*RW;
        const char * pq[RW];
        const char * pd[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const char * base = w + (size_t) min(row0 + i, n_out - 1)*row_bytes;
            pq[i] = wrm_pin(base + 16*lane);
            pd[i] = wrm_pin(base + 32*nb + 2*(lane >> 1));
        }
        uint32_t sa = sbase;
        float acc[RW][T];
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int j = 0; j < T; ++j) acc[i][j] = 0.0f;
        // one 32-chunk step of every row: weights converted once, then each column's chain per row
        auto step = [&](const uint4 (&q)[RW], const uint32_t (&dh)[RW], auto soff) {
            constexpr int SO = decltype(soff)::value;
            float f[RW][16], d[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) { q8s_cvt(q[i], f[i]); d[i] = q8s_h2f(dh[i]); }
            auto col = [&](auto jc) {   // column J (compile-time: the shared-load offsets are immediates)
                constexpr int J = decltype(jc)::value;
                if constexpr (J < T) {
                    float xv[16];
                    q8s_lx<4*J*PSB + SO, PSB>(sa, xv);
#pragma unroll
                    for (int i = 0; i < RW; ++i) acc[i][J] = q8s_dot(f[i], xv, d[i], acc[i][J]);
                }
            };
            col(wic<0>{}); col(wic<1>{}); col(wic<2>{}); col(wic<3>{});
        };
        uint4 qa[RW], qb[RW];
        uint32_t da[RW], db[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) { qa[i] = q8s_ld4<0>(pq[i]); da[i] = q8s_ldh<0>(pd[i]); }
#pragma unroll 1
        for (int s2 = 0; s2 < S2; ++s2) {   // not unrolled: the unrolled loop spills at RW 2 x T 4 (128 registers)
#pragma unroll
            for (int i = 0; i < RW; ++i) { qb[i] = q8s_ld4<512>(pq[i]); db[i] = q8s_ldh<32>(pd[i]); }
            step(qa, da, wic<0>{});
            if (s2 + 1 < S2) {
#pragma unroll
                for (int i = 0; i < RW; ++i) { qa[i] = q8s_ld4<1024>(pq[i]); da[i] = q8s_ldh<64>(pd[i]); }
            }
            step(qb, db, wic<512>{});
#pragma unroll
            for (int i = 0; i < RW; ++i) { q8s_bump<1024>(pq[i]); q8s_bump<64>(pd[i]); }
            sa += 1024;
        }
        float mine = 0.0f;   // as q8_wrm: lane i*T + j keeps and stores the (row i, column j) sum
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float v = warp_reduce_sum(acc[i][j]);
                if (lane == i*T + j) mine = v;
            }
        const int i = lane / T, j = lane - (lane / T)*T;
        if (lane < RW*T && row0 + i < n_out) {
            if (dst.np == 1) dst.y[0][(size_t) j*n_out + row0 + i] = mine;
            else             mv_store(dst, j, row0 + i, mine);
        }
    }
}

// q8_wrs geometry ids (mv_tune.q8_geo): id -> (NW, RW, PS)
#define Q8S_GEOS(X) X(51, 16, 2, 192) X(52, 8, 2, 192) X(53, 16, 1, 192) X(54, 12, 2, 192)

template <int NW, int RW, int PS>
static bool q8s_launch(const char * w, const float * x, const mv_dst & d, int T, int nb, int n_out, int rb, cudaStream_t s) {
    const int nch = 2*nb;
    const size_t smem = (size_t) T*4*PS*16;
    if (T < 2 || T > 4 || nch > PS || nch % 64 != 0 || rb % 16 != 0 || smem > 48*1024) return false;
    struct entry { int dev, T, nblk; };   // persistent grid: resident blocks, cached per (device, T)
    static entry cache[16];
    static int ncache = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    int nblk = 0;
    for (int i = 0; i < ncache; ++i) if (cache[i].dev == dev && cache[i].T == T) { nblk = cache[i].nblk; break; }
    if (nblk == 0) {
        int per_sm = 0, nsm = 0;
        switch (T) {
            case 2: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8_wrs<NW, RW, 2, PS>, WARP_SIZE*NW, smem); break;
            case 3: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8_wrs<NW, RW, 3, PS>, WARP_SIZE*NW, smem); break;
            default: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8_wrs<NW, RW, 4, PS>, WARP_SIZE*NW, smem); break;
        }
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        nblk = std::max(1, per_sm)*nsm;
        if (ncache < 16) cache[ncache++] = entry{dev, T, nblk};
    }
    const int ntiles = (n_out + RW - 1)/RW;
    const int grid = std::max(1, std::min(nblk, (ntiles + NW - 1)/NW));
    const dim3 blk(WARP_SIZE, NW);
    switch (T) {
        case 2: q8_wrs<NW, RW, 2, PS><<<grid, blk, smem, s>>>(w, x, d, nb, n_out, rb); return true;
        case 3: q8_wrs<NW, RW, 3, PS><<<grid, blk, smem, s>>>(w, x, d, nb, n_out, rb); return true;
        case 4: q8_wrs<NW, RW, 4, PS><<<grid, blk, smem, s>>>(w, x, d, nb, n_out, rb); return true;
        default: return false;
    }
}

// q8 geometry ids (mv_tune.q8_geo): id -> (NW, RW, U)
#define Q8M_GEOS(X) \
    X(31, 4, 2, 1) X(32, 4, 2, 2) X(33, 4, 2, 4) X(34, 4, 1, 2) X(35, 4, 1, 4) X(36, 8, 1, 2) X(37, 2, 2, 2) \
    X(38, 1, 1, 2) X(39, 1, 1, 4) X(40, 2, 1, 4) X(41, 8, 2, 2) X(42, 1, 1, 8) X(43, 2, 4, 1) X(44, 2, 4, 2)     X(45, 4, 4, 1) X(46, 1, 4, 2) X(47, 2, 3, 2)

const char * q8m_geo_name(int g) {
    static char buf[48];
    switch (g) {
#define X(ID, NW, RW, U) case ID: snprintf(buf, sizeof buf, "q8wrm nw%d rw%d u%d", NW, RW, U); return buf;
        Q8M_GEOS(X)
#undef X
#define X(ID, NW, RW, PS) case ID: snprintf(buf, sizeof buf, "q8wrs nw%d rw%d ps%d", NW, RW, PS); return buf;
        Q8S_GEOS(X)
#undef X
        default: return "?";
    }
}

template <int NW, int RW, int U>
static bool q8m_launch(const char * w, const float * x, const mv_dst & d, int T, int nb, int n_in, int n_out, int rb,
                       cudaStream_t s) {
    const dim3 grid((n_out + NW*RW - 1)/(NW*RW)), blk(WARP_SIZE, NW);
    switch (T) {
        case 1: q8_wrm<NW, RW, 1, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;   // P100E_MV_Q8_T1
        case 2: q8_wrm<NW, RW, 2, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        case 3: q8_wrm<NW, RW, 3, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        case 4: q8_wrm<NW, RW, 4, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        // 5..8: the batched multi-session step (two MTP chats x 4 rows) in one weight pass; lane i*T + j keeps the
        // (row, column) sum, so RW*T <= 32 (every Q8M geometry has RW <= 4)
        case 5: q8_wrm<NW, RW, 5, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        case 6: q8_wrm<NW, RW, 6, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        case 7: q8_wrm<NW, RW, 7, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        case 8: q8_wrm<NW, RW, 8, U><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb); return true;
        default: return false;
    }
}

// default q8 geometry (P100 sweep)
static int q8m_default_geo(int64_t n_in, int64_t n_out, int T) {
    if (mv_tune.q8_hc != 0 && mv_tune.q8_hc_geo > 0 && n_in >= 8192 && n_out <= 512 && T <= 8) return mv_tune.q8_hc_geo;   // P100E_MV_Q8_HC (same bits)
    // the f32 activation reads (through L1/L2) dominate, more rows per warp share them
    // (512-row attn_k at T = 2 / 3 / 4: q8_wrt 25.7 / 34.0 / 40.3 us, nw2 rw3 u2 18.1 / 21.8 / 28.4 us);
    // tiny shards: one warp per row, 4 chunk steps of loads in flight
    if (n_out <= 64) return 39;
    // T = 5..8 (two batched MTP chats): the 512-row attn_k / attn_v shards want 4 rows per warp, one warp per block
    // (T = 8: nw1 rw4 u2 36.0 us vs nw2 rw3 u2 43.0)
    if (T > 4) return 46;
    // nw2 rw4 u1 (43): +3.06 % MTP over 47 on a Q6_K model; the same bits (every q8_wrm geometry sums a row the same way)
    return mv_tune.q8_geo_def;   // 43 (P100E_MV_Q8_GEO_DEF=47: the Flash-Next default of before the main merge)
}

static bool q8m_run(int g, const char * w, const float * x, const mv_dst & d, int T, int nb, int n_in, int no, int rb,
                    cudaStream_t s) {
    switch (g) {
#define X(ID, NW, RW, U) case ID: return q8m_launch<NW, RW, U>(w, x, d, T, nb, n_in, no, rb, s);
        Q8M_GEOS(X)
#undef X
#define X(ID, NW, RW, PS) case ID: return q8s_launch<NW, RW, PS>(w, x, d, T, nb, no, rb, s);
        Q8S_GEOS(X)
#undef X
        default: return launch_q8_wrk(g, w, x, d, T, nb, no, rb, s);   // 61..63 (matvec_q8wrk.cu), else false
    }
}

bool launch_q8_wrm(const char * w, const float * x, const mv_dst & d, int T, int64_t n_in, int64_t n_out, size_t row_bytes,
                   cudaStream_t s) {
    const int nb = (int) (n_in/32), no = (int) n_out, rb = (int) row_bytes;
    // T = 1 comes here only from the Flash-Next q8_t1 / hc-down paths (matvec.cu); the staged q8_wrs / q8_wrk
    // branches below stay T = 2..4 as on the 27B line
    if (T < 1 || T > 8 || n_in % 256 != 0 || row_bytes % 16 != 0 || ((uintptr_t) x) % 16 != 0) return false;
    // the staged kernel (mv_tune.q8_wrs, P100E_MV_Q8_WRS: a q8_wrs id, 0 = off) wherever the T columns fit in shared
    // memory, also when P100E_MV_Q8_GEO names a q8_wrm geometry (for example 43): the same bits, so the q8_wrm
    // geometry stays the choice for the shapes q8_wrs does not take; P100E_MV_Q8_GEO = a q8_wrs id forces that one
    const int g = mv_tune.q8_geo > 0 ? mv_tune.q8_geo : q8m_default_geo(n_in, n_out, T);
    if (g < 51 && mv_tune.q8_wrs > 0 && T >= 2 && T <= 4 && n_out > 64 &&
        q8m_run(mv_tune.q8_wrs, w, x, d, T, nb, (int) n_in, no, rb, s)) return true;
    // the big shards q8_wrs does not take (the T columns do not fit in 48 KB): the K-phased q8_wrk (matvec_q8wrk.cu;
    // P100E_MV_Q8_WRK, per T, default 61; 0 = off). Only above 2048 rows (the T = 1 "big" rule, default_t1_variant): persistent blocks of
    // 16 warps x 2 rows would leave most SMs idle on the 512-row attn_k / attn_v shards, which keep q8_wrm (geo 43)
    if (g < 51 && mv_tune.q8_wrs > 0 && T >= 2 && T <= 8 && n_out > 2048 && q8_wrk_geo(T) > 0 &&
        launch_q8_wrk(q8_wrk_geo(T), w, x, d, T, nb, no, rb, s)) return true;
    return q8m_run(g, w, x, d, T, nb, (int) n_in, no, rb, s);
}

// ------------------------------------------------------------------------------------------------- q8_hcs
// The hc-down shape (Q8_0, n_in 10240, n_out 320) at T = 1..4: q8_wrm reads every column's activations per row warp
// (T = 4: 320 x 160 KB = 51 MB of L1 / L2 traffic for 3.4 MB of weights; 89 GB/s on the P100). Here a block of NW x RW
// rows stages x[T][phase] in shared memory, one K phase of P chunks (16 values each) at a time; P is a multiple of 32, so
// lane l still takes its chunks l, l + 32, ... in increasing order across the phases, with the same acc = fma(d, chunk
// FMA chain, acc) per (row, column) and the same xor tree and lane store as q8_wrm: the same bits as q8_wrm / q8_wr.
// Shared layout: [T][4 float4 planes][P], chunk-major within a plane (as q8_wr's staging, conflict free).
template <int NW, int RW, int T, int P>
static __global__ void __launch_bounds__(WARP_SIZE*NW)
q8_hcs(const char * __restrict__ w, const float * __restrict__ x, const mv_dst dst, const int nb, const int n_in,
       const int n_out, const int row_bytes) {
    __shared__ float4 xs[T][4][P];
    const int lane = threadIdx.x, tid = threadIdx.x + WARP_SIZE*threadIdx.y;
    const int nch  = 2*nb;
    const int row0 = (blockIdx.x*NW + threadIdx.y)*RW;
    const char * xr[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) xr[i] = wrm_pin(w + (size_t) min(row0 + i, n_out - 1)*row_bytes);
    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) acc[i][j] = 0.0f;
    for (int p0 = 0; p0 < nch; p0 += P) {
        const int np = min(P, nch - p0);
        __syncthreads();
        // e = (j, chunk, k): float4 k of chunk p0 + c of column j; constant P (a power of two) keeps the index math to
        // shifts (a runtime divisor cost ~150 XMAD per phase on sm_60); chunks past the row's end are skipped
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 * xj = (const float4 *) (x + (size_t) j*n_in) + 4*p0;
            for (int e = tid; e < 4*P; e += WARP_SIZE*NW) {
                const int c = e >> 2, k = e & 3;
                if (c < np) xs[j][k][c] = __ldg(xj + e);
            }
        }
        __syncthreads();
        for (int c = p0 + lane; c < p0 + np; c += WARP_SIZE) {
            uint4 q[RW];
            unsigned short db[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                q[i]  = __ldg((const uint4 *) (xr[i] + 16*c));
                db[i] = __ldg((const unsigned short *) (xr[i] + 32*nb + 2*(c >> 1)));
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                float4 xv[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) xv[k] = xs[j][k][c - p0];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    const float d = __half2float(*((const half *) &db[i]));
                    acc[i][j] = fmaf(d, q8m_chunk(q[i], xv), acc[i][j]);
                }
            }
        }
    }
    float mine = 0.0f;   // as q8_wrm: lane i*T + j keeps and stores the (row i, column j) sum
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_reduce_sum(acc[i][j]);
            if (lane == i*T + j) mine = v;
        }
    const int i = lane / T, j = lane - (lane / T)*T;
    if (lane < RW*T && row0 + i < n_out) {
        if (dst.np == 1) dst.y[0][(size_t) j*n_out + row0 + i] = mine;
        else             mv_store(dst, j, row0 + i, mine);
    }
}
// geometry ids (P100E_MV_Q8_HCS): id -> (NW, RW, P chunks per phase)
#define Q8HCS_GEOS(X) \
    X(1, 4, 1, 128) X(2, 8, 1, 128) X(3, 4, 2, 128) X(4, 2, 1, 128) X(5, 2, 2, 128) X(6, 4, 1, 64) X(7, 8, 1, 64) \
    X(8, 8, 2, 64) X(9, 4, 2, 64) X(10, 2, 1, 64) X(11, 1, 1, 128) X(12, 16, 1, 64) X(13, 8, 2, 128) X(14, 4, 4, 64)
// Clean-room Pascal sm_60 HFMA2 hc-down (P100E_MV_Q8_HCS_HFMA2=1): stages x as half2 (2x less smem, fits 2 blocks/SM
// at T=6 P=128), decodes 16 int8 weights once via 1024-bias half2 subtraction (zero I2F/F2F), runs 8x __hfma2 per
// column, and accumulates per-chunk scale d in FP32.
template <int NW, int RW, int T, int P>
static __global__ void __launch_bounds__(WARP_SIZE*NW)
q8_hcs_hfma2(const char * __restrict__ w, const float * __restrict__ x, const mv_dst dst, const int nb, const int n_in,
             const int n_out, const int row_bytes) {
    __shared__ half2 xs[T][8][P];
    const int lane = threadIdx.x, tid = threadIdx.x + WARP_SIZE*threadIdx.y;
    const int nch  = 2*nb;
    const int row0 = (blockIdx.x*NW + threadIdx.y)*RW;
    const char * xr[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) xr[i] = wrm_pin(w + (size_t) min(row0 + i, n_out - 1)*row_bytes);
    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) acc[i][j] = 0.0f;
    const half2 bias = __float2half2_rn(1152.0f);
    for (int p0 = 0; p0 < nch; p0 += P) {
        const int np = min(P, nch - p0);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 * xj = (const float4 *) (x + (size_t) j*n_in) + 4*p0;
            for (int e = tid; e < 4*P; e += WARP_SIZE*NW) {
                const int c = e >> 2, k = e & 3;
                if (c < np) {
                    const float4 v = __ldg(xj + e);
                    xs[j][2*k + 0][c] = __floats2half2_rn(v.x, v.y);
                    xs[j][2*k + 1][c] = __floats2half2_rn(v.z, v.w);
                }
            }
        }
        __syncthreads();
        for (int c = p0 + lane; c < p0 + np; c += WARP_SIZE) {
            half2 wh[RW][8];
            float df[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const uint4 q = __ldg((const uint4 *) (xr[i] + 16*c));
                const unsigned short db = __ldg((const unsigned short *) (xr[i] + 32*nb + 2*(c >> 1)));
                df[i] = __half2float(*((const half *) &db));
                const uint32_t qw[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo = __byte_perm(qw[k], 0x64646464u, 0x4140);
                    const uint32_t hi = __byte_perm(qw[k], 0x64646464u, 0x4342);
                    wh[i][2*k + 0] = __hsub2(*((const half2 *) &lo), bias);
                    wh[i][2*k + 1] = __hsub2(*((const half2 *) &hi), bias);
                }
            }
            const int co = c - p0;
#pragma unroll
            for (int j = 0; j < T; ++j) {
                half2 xv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) xv[k] = xs[j][k][co];
#pragma unroll
                for (int i = 0; i < RW; ++i) {
                    half2 sh = __hmul2(wh[i][0], xv[0]);
#pragma unroll
                    for (int k = 1; k < 8; ++k) sh = __hfma2(wh[i][k], xv[k], sh);
                    const float2 f = __half22float2(sh);
                    acc[i][j] = fmaf(df[i], f.x + f.y, acc[i][j]);
                }
            }
        }
    }
    float mine = 0.0f;
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_reduce_sum(acc[i][j]);
            if (lane == i*T + j) mine = v;
        }
    const int i = lane / T, j = lane - (lane / T)*T;
    if (lane < RW*T && row0 + i < n_out) {
        if (dst.np == 1) dst.y[0][(size_t) j*n_out + row0 + i] = mine;
        else             mv_store(dst, j, row0 + i, mine);
    }
}
template <int NW, int RW, int T, int P>
static bool q8hcs_call(const char * w, const float * x, const mv_dst & d, int nb, int n_in, int n_out, int rb, cudaStream_t s) {
    static const bool hfma2 = getenv("P100E_MV_Q8_HCS_HFMA2") && atoi(getenv("P100E_MV_Q8_HCS_HFMA2")) != 0;
    if (hfma2) {
        if constexpr (RW*T <= 32 && (size_t) T*8*P*4 <= 48*1024) {
            const dim3 grid((n_out + NW*RW - 1)/(NW*RW)), blk(WARP_SIZE, NW);
            q8_hcs_hfma2<NW, RW, T, P><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb);
            return true;
        } else {
            return false;
        }
    }
    if constexpr (RW*T <= 32 && (size_t) T*4*P*16 <= 48*1024) {
        const dim3 grid((n_out + NW*RW - 1)/(NW*RW)), blk(WARP_SIZE, NW);
        q8_hcs<NW, RW, T, P><<<grid, blk, 0, s>>>(w, x, d, nb, n_in, n_out, rb);
        return true;
    } else {
        (void) w; (void) x; (void) d; (void) nb; (void) n_in; (void) n_out; (void) rb; (void) s;
        return false;
    }
}
template <int NW, int RW, int P>
static bool q8hcs_launch(const char * w, const float * x, const mv_dst & d, int T, int nb, int n_in, int n_out, int rb, cudaStream_t s) {
    switch (T) {
        case 1: return q8hcs_call<NW, RW, 1, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 2: return q8hcs_call<NW, RW, 2, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 3: return q8hcs_call<NW, RW, 3, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 4: return q8hcs_call<NW, RW, 4, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 5: return q8hcs_call<NW, RW, 5, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 6: return q8hcs_call<NW, RW, 6, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 7: return q8hcs_call<NW, RW, 7, P>(w, x, d, nb, n_in, n_out, rb, s);
        case 8: return q8hcs_call<NW, RW, 8, P>(w, x, d, nb, n_in, n_out, rb, s);
        default: return false;
    }
}
bool launch_q8_hcs(const char * w, const float * x, const mv_dst & d, int T, int64_t n_in, int64_t n_out, size_t row_bytes,
                   int geo, cudaStream_t s) {
    const int nb = (int) (n_in/32), no = (int) n_out, rb = (int) row_bytes;
    if (T < 1 || T > 8 || n_in % 256 != 0 || row_bytes % 16 != 0 || ((uintptr_t) x) % 16 != 0) return false;
    switch (geo) {
#define X(ID, NW, RW, P) case ID: return q8hcs_launch<NW, RW, P>(w, x, d, T, nb, (int) n_in, no, rb, s);
        Q8HCS_GEOS(X)
#undef X
        default: return false;
    }
}

} // namespace p100e::fast
