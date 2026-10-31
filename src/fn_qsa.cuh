// Flash-Next QSA (Qwen sparse attention): the lightning indexer picks, per query, a budget of whole blocks of `ratio`
// tokens (plus the incomplete tail, always visible); attention then runs over just those cells. Mirrors the llama.cpp
// reference (the fork's src/models/qwen4exp.cpp build_qsa_top_k / build_attn_qsa, gather path):
//  - raw indexer keys k_proj(x) [D] per token (cached as f16 there -> rounded to f16 here); a block's key is the mean of
//    its `ratio` raw keys, rms-normed (indexer k_norm), roped at the block's first position
//  - query: q_proj(x) [H][D], rms-normed per head, roped at the token position; score(block) = sum_h relu(q_h . k_b)
//  - visibility for query position q: blocks fully before tail_start = (q+1)/ratio*ratio score; the tail cells
//    [tail_start, q] are always in; width = top_k + ratio - 1 cells; ties: lower block first; the last selected block
//    may be partial (its lowest cells)
//  - attention over the selected cells with the usual softmax / scale (the gathered mask is 0 for every selected cell)
// All in f32, single stream, contiguous positions (cell index == position).
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace p100e::qsa {

// round in place to f16 precision (the reference caches the raw keys as f16)
void round_f16(float * x, int64_t n, cudaStream_t s);

// block keys for blocks [b0, b1): mean over the ratio raw keys of each block. The key of position p comes from
// ring[p % ring_n] when p < n_past (carried over from earlier chunks) else chunk[p - n_past]. out: [b1 - b0][D]
void pool_blocks(const float * ring, const float * chunk, int n_past, int b0, int b1, int ratio, int ring_n, int D, float * out, cudaStream_t s);

// keep the raw keys of the last ring_n positions of [n_past, n_past + T) in ring[p % ring_n]
void save_tail(const float * chunk, int n_past, int T, int ring_n, int D, float * ring, cudaStream_t s);

// combine the per-head block scores: S [m * H][NB] (row t*H + h) -> c [m][NB]: sum_h relu(S) for blocks fully before
// the tail of query pos[t], -inf otherwise
void combine(const float * S, float * c, const int32_t * pos, int m, int H, int NB, int ratio, cudaStream_t s);

// per row t: select the top blocks of c[t][0..NB) and write the visible cell list sel[t][0..n_t) (tail cells, then the
// chosen blocks' cells, the last chosen block possibly partial), n_t -> seln[t]; W = top_k + ratio - 1 (sel row stride)
void select(const float * c, int NB, const int32_t * pos, int m, int ratio, int W, int32_t * sel, int32_t * seln, cudaStream_t s);

// attention over the gathered cells: q [T][Hq][D], caches [n_ctx][Hkv][D] (f32 or f16: kv_f16), sel/seln as above,
// out [T][Hq][D]. D == 256; heads processed 4 per block (share one K/V read; 4 must divide Hq / Hkv)
void attention(const float * q, const void * kc, const void * vc, int kv_mode, const int32_t * sel, const int32_t * seln, float * out,
               int T, int Hq, int Hkv, int D, int W, float scale, cudaStream_t s);
// KV streaming (P100E_FN_KV_VRAM_CELLS): attention over a two-tier cache. rsel [T][W] holds each
// selected cell's resolved row: r >= 0 = cache cell r of kc / vc (VRAM), r < 0 = cell ~r of kh / vh (pinned host RAM,
// read in place over PCIe: mapped memory). Same bytes as the all-in-VRAM cache, same arithmetic: the same output bits.
void attention_stream(const float * q, const void * kc, const void * vc, const void * kh, const void * vh, int kv_mode, const int32_t * rsel,
                      const int32_t * seln, float * out, int T, int Hq, int Hkv, int D, int W, float scale, cudaStream_t s);
// KV storage modes: 0 f32, 1 f16, 2 q8 (blocks of 32: half scale + 2 pad + 32 int8 = 36 B; 1.125 B per value)
size_t kv_row_bytes(int kv_mode, int D);   // bytes per (cell, kv head) row
void kv_store(int kv_mode, const float * k, const float * v, void * kc, void * vc, int T, int p0, int Hkv, int D, cudaStream_t s);
void kv_window_f32(int kv_mode, const void * kc, const void * vc, float * kf, float * vf, int N, int Hkv, int D, cudaStream_t s);

// f16 KV cache: store the batch's f32 K/V rows at positions p0..p0+T-1; read rows [0, N) back as f32 (dense paths)
void kv_store_f16(const float * k, const float * v, void * kc, void * vc, int T, int p0, int row, cudaStream_t s);
void kv_window_f32(const void * kc, const void * vc, float * kf, float * vf, int N, int row, cudaStream_t s);

// ---- KV streaming ----
// Every cell's K / V row (cell_bytes = Hkv * kv_row_bytes) lives in pinned mapped host RAM kh / vh [n_ctx][cell_bytes];
// a VRAM cache kc / vc holds NC cells as NC / ratio cache blocks of `ratio` cells; bslot[block] = the cache block holding
// it (row = bslot * ratio + cell % ratio), -1 = host only.
struct kv_fill_job { int32_t blk, slot, old, copy; };   // block -> cache block `slot`; `old` = its previous holder (-1 none) loses it; copy = 1: copy the block's rows from host
constexpr int KV_FILL_MAX = 64;
struct kv_fill_list { int n = 0; kv_fill_job j[KV_FILL_MAX]; };
// apply the jobs in order to bslot (one thread) and copy the copy = 1 blocks' rows host -> cache (distinct slots per list)
void kv_fill(const kv_fill_list & L, const void * kh, const void * vh, void * kc, void * vc, int32_t * bslot, int ratio, size_t cell_bytes, cudaStream_t s);
// the batch's rows (staging sk / sv [T][cell_bytes]) -> host rows p0.. and, for cells whose block is cached, the cache rows
void kv_scatter(const void * sk, const void * sv, int T, int p0, const int32_t * bslot, int ratio, size_t cell_bytes, void * kc, void * vc,
                void * kh, void * vh, cudaStream_t s);
// per selected cell: cache hit / miss counts (hm[0] += hits, hm[1] += misses), cnt[block] += 1 per selected block (its
// cell % ratio == 0), and (rsel != nullptr) the resolved rows for attention_stream: a miss -> ~cell (host row), or with
// miss_rows -> ~(t * W + j), the row kv_gather_miss copies it to
// own / epoch (P100E_FN_KV_DEDUP, with miss_rows): each missed cell's lowest (t, j) is recorded in
// own[cell] (kv_dedup_table), so kv_gather_miss copies each missed cell once per call
void kv_stats(const int32_t * sel, const int32_t * seln, int T, int W, int ratio, const int32_t * bslot, uint32_t * cnt, unsigned long long * hm,
              int32_t * rsel, bool miss_rows, cudaStream_t s, unsigned long long * own = nullptr, unsigned long long epoch = 0);
// decode: every missed cell's host row -> miss buffer row t * W + j (mk / mv [T][W][cell_bytes], VRAM), wide and parallel
// over PCIe, so attention_stream (given mk / mv as its "host" rows) reads only VRAM
// own (dedup, the table kv_stats filled): only a cell's owner copies it; the other reads of the cell get rsel = ~owner row
void kv_gather_miss(const int32_t * sel, const int32_t * seln, int32_t * rsel, int T, int W, const void * kh, const void * vh,
                    void * mk, void * mv, size_t cell_bytes, cudaStream_t s, const unsigned long long * own = nullptr);
// P100E_FN_QSA_SPLIT / P100E_FN_KV_DEDUP: read from the environment at first use; the setters
// override them (test A/B arms in one load)
bool split_enabled(); bool dedup_enabled(); void set_split(bool on); void set_dedup(bool on);
// the per-device dedup table (n_cells >= every cell index; grown on demand) and this call's epoch
unsigned long long * kv_dedup_table(int n_cells, unsigned long long & epoch);

// test (P100E_FN_QSA_SEL_SUM): acc += sum over rows t and selected cells c of mix(pos[t], c) (order-independent)
void sel_checksum(const int32_t * sel, const int32_t * seln, const int32_t * pos, int T, int W, unsigned long long * acc, cudaStream_t s);

// block positions b * ratio for rope, filled once: pos [NB]
void block_positions(int32_t * pos, int NB, int ratio, cudaStream_t s);

} // namespace p100e::qsa
