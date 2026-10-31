// Gemma 4 training attention (S7): causal softmax attention with an optional
// sliding window, forward and backward, in f32, without the [H][T][T] score matrix.
//
// How: the query rows are cut into chunks of C positions. A chunk only meets the keys it can see: [0, c0 + C) on a
// full layer, [c0 - win + 1, c0 + C) on a sliding one (the 512-wide band plus the chunk). The 4 query heads that share
// a KV head are stacked into the rows of one GEMM (M = 4 C), both KV heads go in one strided-batched cuBLAS call, and
// the scores of one chunk live in a small scratch buffer ([HKV][4 C][keys]). The forward keeps only the row
// log-sum-exp (lse); the backward recomputes the chunk's scores from it (flash-attention style: P = exp(s - lse)) and
// reverses the chunk with the cuBLAS calls. Sliding layers pad K / V with win - 1 zero rows in front so every chunk
// has the same key span and each product is one batched call over all chunks; their dK / dV go in phases of chunks
// whose key spans do not overlap. Full layers loop over the chunks and let dK / dV accumulate by stream order.
// No atomics: results are deterministic.
//
// Layouts (row-major, f32):
//   q, o, dout, dq : [T][H][hd]       (the g4_train q / ob / dob / qb buffers, ld H hd)
//   k, v, dk, dv   : [T][HKV][hd]     (ld HKV hd; head h reads KV head h / (H / HKV))
//   lse            : [T][H]           (saved by the forward for the backward)
// Scores s = scale q.k (Gemma 4: scale 1.0). Row t sees keys max(0, t - win + 1) .. t (win <= 0: 0 .. t).
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace p100e {

struct g4_attn_shape {
    int T = 0, H = 8, HKV = 2, hd = 256;
    int win = 0;          // sliding window (512 on Gemma 4 sliding layers), <= 0: plain causal
    float scale = 1.0f;
    int chunk = 0;        // query positions per chunk, 0: auto (tuned on the P100)
};

// workspace the calls need, in floats (the same buffer serves forward and backward)
size_t g4_attn_ws_floats(const g4_attn_shape & sh);

// o = softmax(scale q k^T, causal / window) v; lse[t][h] = the row's log-sum-exp. cb is set to stream s
void g4_attn_fwd(cublasHandle_t cb, cudaStream_t s, const g4_attn_shape & sh, const float * q, const float * k,
                 const float * v, float * o, float * lse, float * ws);

// From the forward's q, k, v, o, lse and the cotangent dout of o: dq is written, dk and dv are ADDED to (zero them
// first for a layer that owns its KV; KV-shared layers add into the source layer's hub gradients)
void g4_attn_bwd(cublasHandle_t cb, cudaStream_t s, const g4_attn_shape & sh, const float * q, const float * k,
                 const float * v, const float * o, const float * dout, const float * lse, float * dq, float * dk,
                 float * dv, float * ws);

} // namespace p100e
