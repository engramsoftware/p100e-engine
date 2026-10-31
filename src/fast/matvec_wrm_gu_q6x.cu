// p100e fast: fused ffn_gate|ffn_up -> SiLU(gate)*up -> a16 quantize for q6x-repacked Q6_K weights.
//
// Each persistent block (NW = 16 warps, 512 threads) processes one 32-channel a16 group g (channels c0..c0+31) per
// iteration in two 16-channel halves (h = 0, 1): warp w computes (gate[c0 + 16*h + w], up[c0 + 16*h + w]) using the
// exact dec_q6x HFMA2 chains and warp_reduce_sum of mv_wrm, evaluates silu_f(gate) * up (exact fused.cu formula),
// stages the 32 results per column in shared memory (NC * 128 B), and warp 0 quantizes them into qbuf_out using
// fast::a16_quant8 (exact a16q.cuh bit-identical quantizer).
//
// Eliminates:
//   - All FP32 DRAM writes/reads of fg and fu (2 * T * FFl * 4 B per layer)
//   - All 64 ew_quant(EW_SILU_MUL) kernel launches per decode/verify step
// Bit identity: every gate[c], up[c], silu_f(gate)*up, and a16_quant8 output is bitwise identical to
// matvec_prequantized_parts(gate|up) + ew_quant(EW_SILU_MUL).
#include "matvec_wrm.cuh"
#include "matvec_dec_q6x.cuh"
#include "a16q.cuh"

namespace p100e::fast {
namespace {

static __device__ __forceinline__ float gu_silu(float v) { return v / (1.0f + expf(-v)); }

template <class D, int NC, int NST>
static __global__ void __launch_bounds__(WARP_SIZE * 16, 1)
mv_wrm_gu_a16(const char * __restrict__ vx, const half2 * __restrict__ aq, const half2 * __restrict__ ads,
              void * __restrict__ qbuf_out, const int ngroups, const int FFl, const int row_bytes) {
    constexpr int NW = 16;
    constexpr int S  = wrm_rec<NST>::S;
    extern __shared__ uint4 wm_sm[];
    float * sm_y = reinterpret_cast<float *>(wm_sm + (size_t) ngroups * S);   // [NC][32] floats
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = lane + WARP_SIZE * wid;
    const int nb   = ngroups / 8;
    const int ng_ff = FFl / 32;
    D dec(lane);
    dec.pin();

    // Stage the first NST input columns once per persistent block (zero K-phasing, zero restaging)
#pragma unroll
    for (int j = 0; j < NST; ++j) {
        const uint4 * ag = (const uint4 *) (aq + (size_t) j * ngroups * 16);
        for (int i = tid; i < 4 * ngroups; i += WARP_SIZE * NW) wm_sm[(i >> 2) * S + 4 * j + (i & 3)] = ag[i];
        const half2 * dg = ads + (size_t) j * ngroups;
        for (int i = tid; i < ngroups; i += WARP_SIZE * NW) ((float2 *) (wm_sm + i * S + 4 * NST))[j] = __half22float2(dg[i]);
    }
    __syncthreads();

    auto group = [&](const typename D::raw (&r)[2], const int t, float (&acc)[NC][2]) {
        typename D::sc sc[2];
        sc[0] = dec.prep(r[0]);
        sc[1] = dec.prep(r[1]);
        half2 se[NC][2], so[NC][2];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            se[j][0] = make_half2(0.0f, 0.0f); so[j][0] = make_half2(0.0f, 0.0f);
            se[j][1] = make_half2(0.0f, 0.0f); so[j][1] = make_half2(0.0f, 0.0f);
        }
        const uint4 * rec = wm_sm + t * S;
        auto step = [&](auto kc) {
            constexpr int K = decltype(kc)::value;
            half2 w0[4], w1[4];
            D::template chunk<K>(r[0], w0);
            D::template chunk<K>(r[1], w1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                uint4 v;
                if (j < NST) v = rec[4 * j + K];
                else         v = __ldg((const uint4 *) (aq + ((size_t) j * ngroups + t) * 16) + K);
                const half2 a0 = as_h2(v.x), a1 = as_h2(v.y), a2 = as_h2(v.z), a3 = as_h2(v.w);
                se[j][0] = __hfma2(w0[0], a0, se[j][0]);
                so[j][0] = __hfma2(w0[1], a1, so[j][0]);
                se[j][0] = __hfma2(w0[2], a2, se[j][0]);
                so[j][0] = __hfma2(w0[3], a3, so[j][0]);
                se[j][1] = __hfma2(w1[0], a0, se[j][1]);
                so[j][1] = __hfma2(w1[1], a1, so[j][1]);
                se[j][1] = __hfma2(w1[2], a2, se[j][1]);
                so[j][1] = __hfma2(w1[3], a3, so[j][1]);
            }
        };
        step(wic<0>{}); step(wic<1>{}); step(wic<2>{}); step(wic<3>{});
        float2 ds[NC];
#pragma unroll
        for (int j = 0; j < NST; j += 2) {
            const float4 v = *((const float4 *) (rec + 4 * NST + j / 2));
            ds[j] = make_float2(v.x, v.y);
            if (j + 1 < NST) ds[j + 1] = make_float2(v.z, v.w);
        }
#pragma unroll
        for (int j = NST; j < NC; ++j) ds[j] = __half22float2(__ldg(ads + (size_t) j * ngroups + t));
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            acc[j][0] = D::fin_acc(acc[j][0], se[j][0], so[j][0], sc[0], ds[j].x, ds[j].y);
            acc[j][1] = D::fin_acc(acc[j][1], se[j][1], so[j][1], sc[1], ds[j].x, ds[j].y);
        }
    };

    for (int g = blockIdx.x; g < ng_ff; g += gridDim.x) {
        const int c0 = g * 32;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int ch = c0 + h * 16 + wid;
            const char * xr0 = wrm_pin(vx + (size_t) ch * row_bytes);
            const char * xr1 = wrm_pin(vx + (size_t) (FFl + ch) * row_bytes);
            float acc[NC][2];
#pragma unroll
            for (int j = 0; j < NC; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
            for (int t = lane; t < ngroups; t += WARP_SIZE) {
                typename D::raw r[2];
                dec.load(r[0], xr0, t, nb);
                dec.load(r[1], xr1, t, nb);
                group(r, t, acc);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float gv = warp_reduce_sum(acc[j][0]);
                const float uv = warp_reduce_sum(acc[j][1]);
                if (lane == 0) sm_y[j * 32 + h * 16 + wid] = gu_silu(gv) * uv;
            }
        }
        __syncthreads();
        if (wid == 0) {
            // Warp 0 quantizes 4 columns in parallel (8 lanes per column = 32 channels via float4)
#pragma unroll
            for (int cbase = 0; cbase < NC; cbase += 4) {
                const int col = cbase + (lane >> 3);
                const int l   = lane & 7;
                const bool act = col < NC;
                const float4 v4 = act ? reinterpret_cast<const float4 *>(sm_y + col * 32)[l] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                a16_quant8(v4, act ? a16_qs(qbuf_out, col, g, ng_ff) : nullptr,
                           act ? a16_ads(qbuf_out, col, g, ng_ff, NC) : nullptr, act);
            }
        }
        __syncthreads();
    }
}

template <class D, int NC, int NST>
static bool launch_gu_one(const char * vx, const half2 * aq, const half2 * ads, void * qbuf_out,
                          int ngroups, int FFl, int row_bytes, cudaStream_t s) {
    constexpr int NW = 16;
    constexpr int S  = wrm_rec<NST>::S;
    const size_t smem = (size_t) ngroups * S * 16 + (size_t) NC * 32 * sizeof(float);
    if (smem > 48 * 1024) return false;
    const int ng_ff = FFl / 32;
    struct entry { int dev; size_t smem; int nblk; };
    static entry cache[16];
    static int ncache = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    int nblk = 0;
    for (int i = 0; i < ncache; ++i) if (cache[i].dev == dev && cache[i].smem == smem) { nblk = cache[i].nblk; break; }
    if (nblk == 0) {
        int per_sm = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mv_wrm_gu_a16<D, NC, NST>, WARP_SIZE * NW, smem);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        nblk = std::max(1, per_sm) * nsm;
        if (ncache < 16) cache[ncache++] = entry{dev, smem, nblk};
    }
    const int grid = std::max(1, std::min(nblk, ng_ff));
    mv_wrm_gu_a16<D, NC, NST><<<grid, dim3(WARP_SIZE, NW), smem, s>>>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes);
    return true;
}

template <int VA>
static bool launch_gu_va(const char * vx, const half2 * aq, const half2 * ads, void * qbuf_out,
                         int ngroups, int FFl, int row_bytes, int T, cudaStream_t s) {
    switch (T) {
        case 1: return launch_gu_one<dec_q6x<0, VA>, 1, 1>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 2: return launch_gu_one<dec_q6x<0, VA>, 2, 2>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 3: return launch_gu_one<dec_q6x<0, VA>, 3, 3>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 4: return launch_gu_one<dec_q6x<0, VA>, 4, 4>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 5: return launch_gu_one<dec_q6x<1, VA>, 5, 3>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 6: return launch_gu_one<dec_q6x<1, VA>, 6, 3>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 7: return launch_gu_one<dec_q6x<1, VA>, 7, 3>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        case 8: return launch_gu_one<dec_q6x<1, VA>, 8, 3>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, s);
        default: return false;
    }
}

} // namespace

bool wrm_run_gu_q6x(const char * vx, const half2 * aq, const half2 * ads, void * qbuf_out,
                    int ngroups, int FFl, int row_bytes, int T, cudaStream_t s) {
    if (FFl <= 0 || (FFl % 32) != 0 || ngroups <= 0 || (ngroups % 8) != 0) return false;
    if (row_bytes % 16 == 0) return launch_gu_va<16>(vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, T, s);
    if (row_bytes % 8 == 0)  return launch_gu_va<8> (vx, aq, ads, qbuf_out, ngroups, FFl, row_bytes, T, s);
    return false;
}

} // namespace p100e::fast
