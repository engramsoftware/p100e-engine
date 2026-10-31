// p100e fast: q8_wrk - the staged q8_0 GEMV for T = 2..4 on the shapes whose T f32 activation
// columns do not fit in shared memory at once, i.e. every per-GPU shard of a Q8_0 model file except ssm_out
// (n_in 5120 in-projections / FFN gate|up / the 124,160-row output head, n_in 8704 ffn_down, n_in 10240 eh_proj).
//
// Why: q8_wrm (matvec_wrm.cu) reads the f32 activations through L1 per warp: per 4 rows x 16-value chunk step a warp
// loads T x 2 KB of x for 2 KB of weights, and the T columns of a 5120-wide row (T x 20 KB) do not stay in the 24 KB
// L1, so x comes from L2 about T times the weight bytes (P100: ~1.8x the T = 1 time at T = 4). q8_wrs (the staged
// kernel) stages all T columns once per block in shared memory, so it only takes n_in <= 3072 (T x n_in x 4 B <= 48 KB).
// Here the columns are staged in K phases of kph 16-value chunks (a multiple of 32, so a lane's chunk order c = lane,
// lane + 32, ... is unchanged across phase boundaries): per round of persistent row tiles the block stages phase p of
// the T columns (2 syncs), every warp runs its RW rows over that phase's chunks, the accumulators carry over. A shape
// that fits in one phase stages once, before the tile loop (= q8_wrs with an odd 32-chunk step allowed).
// x traffic per tile round: T x n_in x 4 B from L2 into shared memory for NW x RW rows, i.e. 1/(NW x RW) of q8_wrm's
// per-row-group reads (n_in 5120, T = 4, 16 warps x 2 rows: 80 KB of x per 174 KB of weights instead of 4 x 174 KB).
//
// Hot loop: q8_wrs's inline PTX unchanged (matvec_q8s.cuh): ld.global.nc.v4 weights + u16 scale from per-row pointers
// bumped by constants, the 16 int8 -> f32 conversions once per (row, chunk) for all columns, per (row, column) four
// ld.shared.v4 of x with immediate offsets, the fma.rn chain and acc = fma.rn(d, chain, acc).
// Bit identity: per (row, column) the operations of q8m_chunk / q8_chunk in the same order over the same lane-strided
// chunks, closed by the same xor warp tree, so column j equals q8_wr / q8_wrm / q8_wrs / q8r_gemv on column j, bit for
// bit, at any T, geometry or phase split.
#include "matvec_wrm.cuh"
#include "matvec_q8s.cuh"

namespace p100e::fast {

// PS(T, SB) = chunks per phase that fit SB bytes of shared memory at T columns (a multiple of 32)
template <int T, int SB> struct q8k_ps { static constexpr int v = SB/(T*64)/32*32; };

template <int NW, int RW, int T, int SB, int MINB>
static __global__ void __launch_bounds__(WARP_SIZE*NW, MINB)
q8_wrk(const char * __restrict__ w, const float * __restrict__ x, const mv_dst dst, const int nb, const int n_out,
       const int row_bytes, const int kph) {
    constexpr int PS  = q8k_ps<T, SB>::v;   // plane stride (chunks)
    constexpr int PSB = PS*16;
    extern __shared__ float4 q8k_sm[];
    const int lane = threadIdx.x;
    const int tid  = threadIdx.x + WARP_SIZE*threadIdx.y;
    const int nch  = 2*nb;
    const float4 * xg = (const float4 *) x;   // [T][nch][4] float4, columns contiguous
    // phase [c0, c0 + cn) of the T columns -> planes (4j + k), chunk index relative to c0
    auto stage = [&](const int c0, const int cn) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 * xj = xg + (size_t) j*4*nch + 4*c0;
            for (int r = tid; r < 4*cn; r += WARP_SIZE*NW) q8k_sm[(4*j + (r & 3))*PS + (r >> 2)] = __ldg(xj + r);
        }
    };
    const bool one = nch <= kph;   // block-uniform
    if (one) {
        stage(0, nch);
        __syncthreads();
    }
    const int ntiles = (n_out + RW - 1)/RW;
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(q8k_sm) + 16*lane;
    for (int bt = blockIdx.x; bt*NW < ntiles; bt += gridDim.x) {   // block-uniform (the phases sync inside)
        const int tile = bt*NW + threadIdx.y;
        const bool active = tile < ntiles;
        const int row0 = tile*RW;
        const char * base[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) base[i] = w + (size_t) min(row0 + i, n_out - 1)*row_bytes;
        float acc[RW][T];
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
            for (int j = 0; j < T; ++j) acc[i][j] = 0.0f;
        // one 32-chunk step of every row (as q8_wrs): weights converted once, then each column's chain per row
        auto step = [&](const uint32_t sa, const uint4 (&q)[RW], const uint32_t (&dh)[RW], auto soff) {
            constexpr int SO = decltype(soff)::value;
            float f[RW][16], d[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) { q8s_cvt(q[i], f[i]); d[i] = q8s_h2f(dh[i]); }
            auto col = [&](auto jc) {
                constexpr int J = decltype(jc)::value;
                if constexpr (J < T) {
                    float xv[16];
                    q8s_lx<4*J*PSB + SO, PSB>(sa, xv);
#pragma unroll
                    for (int i = 0; i < RW; ++i) acc[i][J] = q8s_dot(f[i], xv, d[i], acc[i][J]);
                }
            };
            col(wic<0>{}); col(wic<1>{}); col(wic<2>{}); col(wic<3>{});
            col(wic<4>{}); col(wic<5>{}); col(wic<6>{}); col(wic<7>{});
        };
        for (int c0 = 0; c0 < nch; c0 += kph) {
            const int cn = min(kph, nch - c0);
            if (!one) {
                __syncthreads();
                stage(c0, cn);
                __syncthreads();
            }
            if (!active) continue;
            const char * pq[RW];
            const char * pd[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                pq[i] = wrm_pin(base[i] + 16*(c0 + lane));
                pd[i] = wrm_pin(base[i] + 32*nb + 2*((c0 + lane) >> 1));
            }
            uint32_t sa = sbase;
            const int S = cn/32;   // 32-chunk steps in this phase
            uint4 qa[RW], qb[RW];
            uint32_t da[RW], db[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) { qa[i] = q8s_ld4<0>(pq[i]); da[i] = q8s_ldh<0>(pd[i]); }
#pragma unroll 1
            for (int s2 = 0; s2 < S/2; ++s2) {   // two steps per pass, the next one's loads in flight (q8_wrs)
#pragma unroll
                for (int i = 0; i < RW; ++i) { qb[i] = q8s_ld4<512>(pq[i]); db[i] = q8s_ldh<32>(pd[i]); }
                step(sa, qa, da, wic<0>{});
                if (2*s2 + 2 < S) {
#pragma unroll
                    for (int i = 0; i < RW; ++i) { qa[i] = q8s_ld4<1024>(pq[i]); da[i] = q8s_ldh<64>(pd[i]); }
                }
                step(sa, qb, db, wic<512>{});
#pragma unroll
                for (int i = 0; i < RW; ++i) { q8s_bump<1024>(pq[i]); q8s_bump<64>(pd[i]); }
                sa += 1024;
            }
            if (S & 1) step(sa, qa, da, wic<0>{});   // odd step count (n_in 8704: 17 steps)
        }
        if (!active) continue;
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

// q8_wrk geometry ids: id -> (NW, RW, shared bytes per block, min blocks per SM for __launch_bounds__)
//   61: 16 warps x 2 rows, 48 KB (one block per P100 SM: the q8_wrs geometry);
//   62: 8 warps x 2 rows, 24 KB, two blocks per SM (one block's phase staging overlaps the other's weight stream);
//   63: 8 warps x 2 rows, 32 KB, two blocks per SM (all 64 KB of a P100 SM, fewer phases than 62)
//   64: 24 warps x 2 rows, 48 KB, one block per SM, T = 1 only (more loads in flight per SM than 61)
//   65: 32 warps x 1 row, 48 KB, one block per SM, T = 1 only (64 registers per thread at most)
// the last column = the largest T the geometry takes (64 / 65 spill 16-36 B at some T >= 2 on sm_60: false there, so
// launch_q8_wrm keeps q8_wrm)
// T = 1: one column of x is 4 B x n_in, so 48 KB stage n_in <= 12288 in ONE phase (every shard of
// the 27B model: 3072 / 5120 / 8704 / 10240): staged once per block, then a plain persistent row stream
#define Q8K_GEOS(X) X(61, 16, 2, 48*1024, 1, 8) X(62, 8, 2, 24*1024, 2, 8) X(63, 8, 2, 32*1024, 2, 8) \
                    X(64, 24, 2, 48*1024, 1, 1) X(65, 32, 1, 48*1024, 1, 1)

const char * q8k_geo_name(int g) {
    static char buf[48];
    switch (g) {
#define X(ID, NW, RW, SB, MINB, MAXT) case ID: snprintf(buf, sizeof buf, "q8wrk nw%d rw%d sm%dk", NW, RW, SB/1024); return buf;
        Q8K_GEOS(X)
#undef X
        default: return "?";
    }
}

template <int NW, int RW, int T, int SB, int MINB>
static bool q8k_launch_t(const char * w, const float * x, const mv_dst & d, int nb, int n_out, int rb, cudaStream_t s) {
    constexpr int PS = q8k_ps<T, SB>::v;
    const int nch = 2*nb;
    // balanced phases: as few as fit, the same size up to the last (a multiple of 32 chunks)
    const int nph = (nch + PS - 1)/PS;
    const int kph = ((nch + nph - 1)/nph + 31)/32*32;
    if (kph > PS) return false;
    const size_t smem = (size_t) T*4*PS*16;   // planes of PS chunks (<= SB)
    struct entry { int dev, t, nblk; };   // persistent grid: resident blocks, cached per (device, T)
    static entry cache[32];
    static int ncache = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    int nblk = 0;
    for (int i = 0; i < ncache; ++i) if (cache[i].dev == dev && cache[i].t == T) { nblk = cache[i].nblk; break; }
    if (nblk == 0) {
        int per_sm = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8_wrk<NW, RW, T, SB, MINB>, WARP_SIZE*NW, smem);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        nblk = std::max(1, per_sm)*nsm;
        if (ncache < 32) cache[ncache++] = entry{dev, T, nblk};
    }
    const int ntiles = (n_out + RW - 1)/RW;
    const int grid = std::max(1, std::min(nblk, (ntiles + NW - 1)/NW));
    q8_wrk<NW, RW, T, SB, MINB><<<grid, dim3(WARP_SIZE, NW), smem, s>>>(w, x, d, nb, n_out, rb, kph);
    return true;
}

template <int NW, int RW, int SB, int MINB, int MAXT>
static bool q8k_launch(const char * w, const float * x, const mv_dst & d, int T, int nb, int n_out, int rb, cudaStream_t s) {
    if constexpr (MAXT == 1) {
        if (T != 1) return false;
        return q8k_launch_t<NW, RW, 1, SB, MINB>(w, x, d, nb, n_out, rb, s);
    } else {
        switch (T) {
            case 1: return q8k_launch_t<NW, RW, 1, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 2: return q8k_launch_t<NW, RW, 2, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 3: return q8k_launch_t<NW, RW, 3, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 4: return q8k_launch_t<NW, RW, 4, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 5: return q8k_launch_t<NW, RW, 5, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 6: return q8k_launch_t<NW, RW, 6, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 7: return q8k_launch_t<NW, RW, 7, SB, MINB>(w, x, d, nb, n_out, rb, s);
            case 8: return q8k_launch_t<NW, RW, 8, SB, MINB>(w, x, d, nb, n_out, rb, s);
            default: return false;
        }
    }
}

// per-T geometry (index T = 1..4; [0] unused). Defaults: 61 at every T (T = 1: P100E_MV_Q8_T1K).
// P100E_MV_Q8_WRK = G (every T = 2..4) or G2,G3,G4 (per T); P100E_MV_Q8_T1K = G (T = 1); G = 0 (off: q8_wrm / q8_wr)
// or 61..65. Read once.
static bool q8k_geo_ok(long g) { return g == 0 || (g >= 61 && g <= 65); }
int & q8_wrk_geo(int T) {
    static int v[9] = {0, 61, 61, 61, 61, 61, 61, 61, 61};
    static const bool init = [] {
        if (const char * e = getenv("P100E_MV_Q8_WRK")) {
            long g[3] = {0, 0, 0};
            int n = 0;
            const char * p = e;
            bool ok = false;   // true once the whole string is G or G,G,G
            while (n < 3) {
                char * end = nullptr;
                g[n] = strtol(p, &end, 10);
                if (end == p || !q8k_geo_ok(g[n])) break;
                ++n;
                if (*end == '\0') { ok = n == 1 || n == 3; break; }
                if (*end != ',') break;
                p = end + 1;
            }
            if (ok) {
                for (int t = 2; t <= 8; ++t) v[t] = (int) (n == 1 ? g[0] : g[std::min(t - 2, 2)]);
            } else {
                fprintf(stderr, "p100e: P100E_MV_Q8_WRK=%s ignored (G or G2,G3,G4; G = 0 or 61..65), keeping 61\n", e);
            }
        }
        if (const char * e = getenv("P100E_MV_Q8_T1K")) {
            char * end = nullptr;
            const long g = strtol(e, &end, 10);
            if (end != e && *end == '\0' && q8k_geo_ok(g)) v[1] = (int) g;
            else fprintf(stderr, "p100e: P100E_MV_Q8_T1K=%s ignored (0 or 61..65), keeping 61\n", e);
        }
        return true;
    }();
    (void) init;
    return v[T >= 1 && T <= 8 ? T : 0];
}

bool launch_q8_wrk(int geo, const char * w, const float * x, const mv_dst & d, int T, int nb, int n_out, int rb, cudaStream_t s) {
    // n_in % 512 == 0: whole 32-chunk steps (no lane predicates); 16-byte rows and x for the vector loads
    if (T < 1 || T > 8 || (2*nb) % 32 != 0 || rb % 16 != 0 || ((uintptr_t) x) % 16 != 0 || n_out < 1) return false;
    switch (geo) {
#define X(ID, NW, RW, SB, MINB, MAXT) case ID: return q8k_launch<NW, RW, SB, MINB, MAXT>(w, x, d, T, nb, n_out, rb, s);
        Q8K_GEOS(X)
#undef X
        default: return false;
    }
}

} // namespace p100e::fast
