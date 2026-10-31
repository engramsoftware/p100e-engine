// Gemma 4 trainer GEMMs on the f16 rate of sm_60 (speed S7;).
// The frozen fp16 weights go straight into fast::fold_gemm (half2 HFMA2 products in 256-value f16 chains, folded into
// f32; activations prescaled per row by a power of two into [8, 16)), instead of being widened to f32 for SGEMM.
//
//   fwd: y_s [T][rows_s] = x [T][K] W_s^T for up to 4 weights that share x (q / k / v, or gate / up): one prescale of
//        x, one launch. Writes y (no accumulate).
//   bwd: xb [T][I] (+)= sum_j a_j [T][k_j] W_j, W_j [k_j][I] in its stored layout (fp16, or f32 for a LoRA A scaled
//        by the term's factor). The weights are transposed into one K-concatenated f16 matrix wt [I][Kp] (K padded
//        to 64 with zeros), the a_j prescaled jointly per row into x16 [T][Kp], then one fold launch over K = sum k_j.
//        So q / k / v dX (and their LoRA dX terms s (yb B) A) are one GEMM, gate / up the same.
// All rows 16-byte aligned; k_j % 4 == 0 for f16 parts, rows % 4 == 0, T >= 1.
#pragma once

#include "fast/gemm.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace p100e {
namespace g4g {

struct scratch {
    half * x16 = nullptr;   // [T][Kmax]
    float * cs = nullptr;   // [T]
    half * wt = nullptr;    // transposed weights [wt_elems]
    float * y32 = nullptr;  // [T][Imax] (bwd with add)
    size_t x16_n = 0, wt_n = 0, y32_n = 0;
    int t_max = 0;
    int sass = 1;           // fold_opts::sass (bank-fixed sm_60 cubin, same bits; 0 = compiled kernel)
    int chain = 256;        // values of K per f16 chain: 256 = fast::fold_gemm; 64 / 32 / 16 / 8 = g4g's own kernel
                            // (less f16 accumulation error, more f32 folds)
    bool fwd_on = true, bwd_on = true;   // for the trainer: which products use the fold (y = x W^T / dX = dY W)
};
// sizes: kmax = the widest K of any call (fwd: n_in; bwd: sum of the concatenated k_j padded to 64), wtmax = the
// largest I * Kp of a bwd call, imax = the widest bwd output that uses add
void alloc(scratch & s, int t_max, int64_t kmax, int64_t wtmax, int64_t imax);
void release(scratch & s);
size_t bytes(int t_max, int64_t kmax, int64_t wtmax, int64_t imax);

struct fseg {
    const half * w = nullptr;  // [rows][K]
    int rows = 0;
    float * y = nullptr;
    int64_t ldy = 0;
};
void fwd(const fseg * segs, int nseg, const float * x, int64_t ldx, int T, int K, scratch & s, cudaStream_t st);

struct bseg {
    const half * w16 = nullptr;   // [k][I] fp16 (a frozen weight, n_out = k rows of n_in = I) ...
    const float * w32 = nullptr;  // ... or f32 (a LoRA A [r][I]); exactly one of the two
    int k = 0;
    const float * a = nullptr;    // [T][k], row stride lda
    int64_t lda = 0;
    float scale = 1.0f;           // the term's factor (a_j is used as scale * a_j); a power of two keeps it exact
};
// at most 6 segments; I % 4 == 0
void bwd(const bseg * segs, int nseg, float * xb, int64_t ldxb, int T, int I, bool add, scratch & s, cudaStream_t st);
// the transposed weight matrix of a bwd call as bwd builds it (for callers that cache it across calls), and the bwd
// with a prebuilt wt (same segment list: only k / a / lda / scale are read)
int64_t kpad(const bseg * segs, int nseg);
void build_wt(const bseg * segs, int nseg, int I, half * wt, cudaStream_t st);
void bwd_wt(const bseg * segs, int nseg, const half * wt, float * xb, int64_t ldxb, int T, int I, bool add, scratch & s,
            cudaStream_t st);

} // namespace g4g
} // namespace p100e
