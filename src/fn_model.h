// Qwen3.8-Flash-Next (GGUF arch "qwen4exp") on 2 x P100: hyper-connection residual (4 streams), PLE n-gram embedding
// (one layer), gated delta-net layers (sigmoid output gate), gated full attention (QSA budget: dense below it), MoE FFN
// (512 experts top-10 + shared expert) from a hot/cold expert-split file .
//
// v0: correctness first, batched over T rows from the start
// (T = 1 decode, T <= FN_MAX_T prefill chunk: prompt processing matters as much as decode):
//  - dense weights replicated on every GPU (fast::pack_weight + matvec for T <= 8, the fold GEMM above), f32 glue kernels
//  - hot experts split by expert id across the GPUs (rank r owns hot local ids [r*HOTR, (r+1)*HOTR) on its GPU), every
//    other expert of the rank pre-packed in pinned host RAM and staged per use; the rows routed to one expert are gathered
//    and run as one T_e-row call; the FFN partials are summed with one allreduce per layer
//  - attention: dense GQA over an f32 KV cache (exact while n_kv <= indexer top-k + ratio - 1, i.e. the QSA budget
//    selects every cell); the indexer / top-k / gather path comes later
//  - routing on the host (router logits read back per layer)
// The qwen35 engine (tp_model) is untouched.
#pragma once

#include "gguf.h"
#include "fn_host_arena.h"
#include "fast/matvec.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <functional>
#include <chrono>
#include <string>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <set>
#include <string>
#include <vector>
#include <memory>

namespace p100e {

class net_transport;   // src/pdl/pdl_link.h
class fn_dflash2;      // src/fn_dflash2.h (clean-room DFlash2 parallel block-diffusion drafter)

constexpr int FN_MAX_T = 64;        // default rows per forward (prefill chunk); opts::max_t raises it
constexpr int FN_MAX_LOGITS = 16;   // logits rows per forward (n_logits is clamped to this)
constexpr int MTP_ROWS_DEFAULT = 4;   // = fn_model::MTP_ROWS (opts default of rexp_max_t)

class fn_model {
public:
    struct opts {
        int n_ctx = 4096;
        int max_t = FN_MAX_T;       // max rows per forward_n (prefill chunk): host-staged experts are fetched once per
                                    // chunk per layer, so prefill throughput scales with it (activation buffers ~T * 1 MB)
        int hot_per_rank = -1;      // GPU-resident hot experts per layer per rank (-1: the file's hot set split evenly)
        bool verbose = false;
        int layer_limit = -1;
        int stage_mb = 64;          // expert staging arena (2 sets) in MiB (P100E_FN_STAGE_MB); a batch = the experts that fit one set
        int prefetch_min_t = 256;   // chunks of at least this many rows prefetch EVERY host expert of the next layer while the
                                    // current layer computes (two full-layer arenas; P100E_FN_PREFETCH_T, 0 = off)
        bool tp = true;             // dense attention / delta-net blocks split by heads across the ranks (P100E_FN_TP=0: replicated)
        // adaptive resident experts (files with a low-bit copy of EVERY expert, exporter --cold-all): hit counts per expert,
        // between tokens the least-used resident expert gives its slot to the most-used non-resident one (its Q4 bytes
        // are read from the GGUF). P100E_FN_ADAPT=0 off, _EVERY tokens between adapt steps, _MAX swaps per layer per step
        bool adapt = true;
        bool fixed_after_sizing = false;   // resolve auto slots before loading fixed unsplit experts
        int adapt_every = 8, adapt_max = 8, adapt_max_prefill = 32;   // swaps per layer per step (decode / after a prefill chunk)
        float adapt_min = 2.0f;                                        // routed rows since the last decay an expert needs to be promoted
        bool pin_host = true;       // host experts in pinned RAM (P100E_FN_PIN=0: pageable, for boxes short on RAM)       // debug: run only the first N layers (smoke tests on small GPUs; logits are meaningless)
        int64_t ram_reserve_mb = -1;   // host RAM left free after load (ram_guard.h): -1 = P100E_RAM_RESERVE_MB or 12288 (Windows) / 6144 MiB, 0 = off
        bool mtp = true;            // load the nextn draft block (blk.<L>) for MTP speculative decoding (P100E_FN_MTP=0 off)
        // per-rank resident expert slots: empty = hot_per_rank on every rank (unchanged default); one
        // value per local rank (uneven GPUs, e.g. 3070 + 1660); a value -1 = auto: what fits that rank's GPU after
        // everything else of the byte plan (see plan_rank)
        std::vector<int> rank_slots;
        // hybrid pipeline over two machines (see the pipe section below): net_nodes = "host:port" of node 0
        // and node 1; node 0 runs layers [0, pipe_layers) + the token embedding (+ the PLE layer) and is a WORKER
        // (pipe_serve()), node 1 runs layers [pipe_layers, L) + output head + the MTP draft block and DRIVES (forward_n,
        // rollback, reset send commands to node 0). 0 = off; -1 = auto (both nodes' free VRAM / RAM exchanged at connect).
        std::vector<std::string> net_nodes;
        int net_node = 0;
        int pipe_layers = 0;
        int pipe_total = 0;          // --pipe-split a,b: a + b must equal the model's layer count (0 = not given)
        uint64_t net_args_hash = 0;  // the caller's run arguments that must agree across the nodes
        int net_connect_s = 600, net_timeout_s = 120;
        bool plan_only = false;      // parse the hyperparameters only (no GPU work): print_plan() for an offline byte plan
        bool mtp_with_limit = false; // debug: keep the draft block (file blk.<L>) under a layer_limit (pipe / rollback tests)
        // remote expert tier (src/fn_rexp.h): node 0 listens on rexp_listen ("host:port", host may be
        // empty / 0.0.0.0) for p100e-fn-expert-server, which holds Q4 experts this node has not resident and computes
        // them per layer per forward (one round trip). Forwards of more than rexp_max_t rows (prefill chunks) stay local.
        // rexp_sum: node 1 returns one weighted sum per row (fewer bytes, not bit-equal to the local path). Empty = off.
        std::string rexp_listen;
        int rexp_max_t = MTP_ROWS_DEFAULT;
        bool rexp_sum = false;
        // rows of the longest verify batch that can be rolled back (prompt-lookup drafts verify up to
        // 7 drafts at once). MTP_ROWS..VERIFY_ROWS_MAX; each row past MTP_ROWS costs one more delta-net state snapshot per
        // layer (VRAM). Forced to MTP_ROWS in pipe mode (node 0 sizes its snapshots for MTP_ROWS).
        int verify_rows = MTP_ROWS_DEFAULT;
        int rexp_connect_s = 1800, rexp_timeout_s = 120;
        // VRAM lock: prompt_rows > 0 = the most rows one layer-major prompt call gets (engine_fn: its
        // prompt piece, max_t * 8). With P100E_FN_LAYER_MAJOR on, the prompt's activations (and with P100E_FN_LM_FFN its
        // grouped-expert buffers and stream slots) are allocated ONCE at load at that size, kept for the run and counted
        // in the byte plan, instead of per prompt (cudaMalloc / cudaFree around every prompt, a free-VRAM check, host
        // fallback). 0 = per-prompt buffers.
        int prompt_rows = 0;
        // extra VRAM the byte plan leaves free per rank (MiB; e.g. the vision encoder that loads after the model on one
        // GPU) and, for auto slots (-1), the free VRAM wanted after everything (MiB; -1 = none beyond the plan's margin)
        std::vector<double> reserve_mb;
        double free_target_mb = -1;
        // docs/FN_MULTICHAT.md piece 2 (test only): sequence slots. 1 = today's single sequence (nothing extra allocated);
        // n > 1 allocates n - 1 extra full-size copies of the per-sequence device state after load (outside the byte plan)
        int n_seq = 1;
    };
    // ---- VRAM lock ----
    // bytes of one more resident expert slot per adaptive layer on rank r (0: none), for slot advice from measured free
    double slot_bytes(int r) const { return r < (int) slot_b_.size() ? slot_b_[r] : 0.0; }
    int rank_slots(int r) const { return r < (int) slots_.size() ? slots_[r] : -1; }
    int n_ranks() const { return (int) rk_.size(); }
    int rank_device(int r) const { return rk_[(size_t) r].dev; }
    // warm-up only (engine_fn::warmup): pretend n rows were fed (their KV / block keys are whatever the cells hold) so one
    // step runs at that depth; the caller resets the model afterwards
    void warm_set_past(int n);
    // adaptive residency on / off at run time (engine_fn::warmup keeps the warm-up tokens from moving experts)
    void set_adapt(bool on) { o_.adapt = on && adapt_load_; }
    // warm-up only: keep the routing counts (adaptive residency, lending, the profile), the per-prompt list index of the
    // A/B comma lists and the adapt step counter as they are before the warm-up, and put them back after it
    void warm_snapshot();
    void warm_restore();
    void vram_trace(const char * tag, int il = -1);   // P100E_FN_VRAM_TRACE=1 (debug): free-VRAM drops by step
    // ---- hybrid pipeline ----
    // Driver / worker instead of SPMD: node 1 (the driver: head + draft block, where sampling and MTP decisions happen)
    // calls the ordinary API; every forward_n sends one command (op, rows, n_past, step, the pending rollback, the
    // tokens) to node 0, which embeds the tokens, runs its layers and returns the wide residual rows [T][HC][E] f32
    // (exact: the same bits a one-process run hands from layer k-1 to layer k). rollback() / reset() are queued and ride
    // on the next command (no extra round trip per MTP step). Node 0 keeps its own copy of the token history (PLE
    // n-grams) and its own delta-net / PLE snapshots, so a rollback is exact on both sides.
    bool pipe() const { return (bool) pnet_; }
    bool pipe_worker() const { return pnet_ && le_ < L_; }
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    void pipe_serve();          // node 0: run commands until the driver quits (returns) or the link fails (throws)
    void pipe_quit();           // node 1: tell node 0 to return from pipe_serve (also done by the destructor)
    // the byte plan of one node: layers [l0, l1) (+ head + draft block when l1 == L), R ranks with the given free VRAM
    // per rank (bytes; ranks sharing a GPU pass their share), host RAM free; slots per rank (-1 = auto) resolved into
    // `slots_out`. Fits = every rank's total <= its free VRAM and the pinned host RAM + `reserve` <= host_free (reserve
    // < 0: this machine's P100E_RAM_RESERVE_MB / opts::ram_reserve_mb, default 12288 MiB on Windows, 6144 on Linux).
    struct rank_plan { double dense = 0, slots_b = 0, kv = 0, state = 0, head = 0, buf = 0, total = 0, free = 0; int slots = 0, max_slots = 0;
                       double per_slot = 0, lock_b = 0, keep_free = 0; };   // one slot's bytes, the load-time prompt buffers, the reserve + target left free
    struct node_plan { std::vector<rank_plan> rk; double host = 0, host_free = 0, reserve = 0; bool fits = false; double resident = 0; };
    node_plan plan_node(int l0, int l1, bool embed, const std::vector<double> & gpu_free, const std::vector<int> & slots_req,
                        double host_free, bool pipe_mode = false, double reserve = -1) const;
    double ram_reserve_bytes() const;   // RAM left to the OS and other programs (P100E_RAM_RESERVE_MB, opts::ram_reserve_mb)
    void print_plan(const char * tag, int l0, int l1, const node_plan & p) const;
    // offline plan (plan_only instances): best k for the given nodes, both nodes' plans printed; returns k (-1: none)
    int plan_split(const std::vector<double> & free0, double host0, const std::vector<int> & slots0,
                   const std::vector<double> & free1, double host1, const std::vector<int> & slots1, int k_req, bool print,
                   double res0 = -1, double res1 = -1) const;
    // MTP (generate_mtp): the draft block = one full-attention + MoE block fed by (token at p, the trunk's wide residual
    // at p-1) through eh_proj(concat(enorm(embed), hnorm(h))); chained drafts feed the block's own residual. Verification
    // runs [last token + k drafts] through the trunk in one batch (T <= MTP_ROWS), keeps the longest matching prefix and
    // rolls the recurrent state back (delta-net per-row snapshots, PLE history snapshot; attention KV is positional).
    static constexpr int MTP_ROWS = 4;       // the default verify batch cap (P100E_FN_MTP_ROWS / opts::verify_rows change it)
    static constexpr int MTP_ROWS_MAX = 8;   // the largest P100E_FN_MTP_ROWS (matvec T <= 8)
    // verify batches above MTP_ROWS (opts::verify_rows) stay on the T <= 8 GEMV kernels, so each row's bits match T = 1
    static constexpr int VERIFY_ROWS_MAX = MTP_ROWS_MAX;
    // verify rows per batch (lookup draft opts::verify_rows 4..8, draft free P100E_FN_MTP_ROWS 2..8; the
    // larger wins): drafts per step <= verify_rows() - 1; the delta-net rollback snapshots hold verify_rows() - 1 rows
    // (48 heads x 128 x 128 f32 = 3 MiB per layer per row). mtp_rows() is the same number.
    int verify_rows() const { return vr_; }
    int snap_shared_cap() const { return snap_shared_cap_; }
    int mtp_rows() const { return vr_; }
    // P100E_FN_QSA_PROF=1: GPU time of the attention layers' sub-phases on rank 0 for decode / verify
    // forwards (events between them, read after each forward); qsa_prof_report prints the per-forward averages since
    // the last report (and clears them)
    void qsa_prof_report(const char * tag);
    // adaptive draft length (P100E_FN_MTP_TAU; 0 = always k): after the first draft, a draft is
    // kept only while the product of the draft head's top-1 probabilities (softmax over the draft head's rows) is >= tau
    float mtp_tau() const { return mtp_tau_; }
    void set_mtp_tau(float t) { mtp_tau_ = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t; }
    float last_draft_p() const { return seq().draft_p; }   // the last mtp_run's top-1 probability (computed when tau > 0)
    struct mtp_stats { int steps = 0, drafted = 0, accepted = 0, n_draft = 0, n_dropped = 0; double t_prompt = 0, t_catchup = 0, t_draft = 0, t_verify = 0; };
    bool has_mtp() const { return mtp_il_ >= 0; }
    bool has_dflash2() const { return df2_enabled_; }
    void df2_reset();
    void df2_commit(int pos0, int n);
    void df2_draft(int32_t anchor_tok, int pos0, int32_t out_tok[7], float out_prob[7]);
    float df2_conf() const { return df2_conf_; }
    // greedy generation with MTP drafts (k drafts per step, 1..MTP_ROWS-1): the prompt in `chunk`-row forwards, then
    // n_gen tokens; bit-equal to plain greedy decoding by construction (the trunk verifies every emitted token)
    std::vector<int32_t> generate_mtp(const std::vector<int32_t> & prompt, int n_gen, int chunk, int k, mtp_stats & st);
    // keep the first n_keep rows of the last T-row forward (1 <= n_keep <= T): states rolled back, n_past reduced
    void rollback(int T, int n_keep);
    enum { MTP_H_MAIN = 0, MTP_H_SELF = 1, MTP_H_READY = 2 };
    // run the draft block on tokens at positions p0..; h rows: MAIN = the last trunk forward's hn rows 0..T-1, SELF = row 0
    // from the block's own last residual, READY = row 0 from the carry. Returns the last row's greedy token.
    int32_t mtp_run(const std::vector<int32_t> & tokens, int p0, int hsrc);
    // prompt catch-up right after forward_n(tokens) at p0: entry p0+i = (tokens[i], h_{p0+i-1}), row 0 from the carry
    void mtp_catchup(const std::vector<int32_t> & tokens, int p0);
    void mtp_h_zero();   // carry = 0 (a fresh context)
    // Multimodal rows (images from the vision encoder: [nx * ny][E] f32 host rows, raster order) between text pieces, as
    // tp_model::forward_mm: Qwen3-VL interleaved M-RoPE (rope.dimension_sections) with image token i of an nx x ny grid
    // placed at P at (t, h, w) = (P, P + i / nx, P + i % nx), the text after it continuing at P + max(nx, ny); the PLE
    // n-gram sees ple.image_token_id for image rows (as the reference's KV cell tokens). Runs max_t-row chunks through
    // forward_n with the chunk's rows staged; after_chunk(p0, chunk tokens) runs after each chunk with the rows still
    // staged (the MTP catch-up reads the image embeddings through it). Returns the last row's logits.
    // lm_chunk > 0 and layer_major() on and more than lm_chunk rows: the call runs as ONE layer-major
    // prompt (prefill_layer_major in lm_chunk-row chunks, every row of the call staged), as engine_fn's text prompts do;
    // after_chunk is then not called, the draft block's catch-up runs inside when lm_catchup is set. Same chunk grid
    // (lm_chunk-row chunks from the call's first row) as the chunk-major loop with max_t == lm_chunk, so the same bits
    // (with P100E_FN_ADAPT=0, as prefill_layer_major).
    struct mm_in { const int32_t * tokens = nullptr; int n_tok = 0; const float * embd = nullptr; int nx = 0, ny = 0; int n_embd = 0; };
    std::vector<float> forward_mm(const std::vector<mm_in> & pieces, const std::function<void(int, const std::vector<int32_t> &)> & after_chunk = {},
                                  int lm_chunk = 0, bool lm_catchup = false);
    int rope_pos() const { return seq().n_past - seq().rope_delta; }   // rotary position of the next text token
    int32_t image_token() const { return img_tok_; }          // the PLE n-gram's token for an image row (ple.image_token_id)
    // PLE table prefetch: the per-layer-embedding rows of `tokens` (the rows about to be fed at n_past_..) are asked from
    // the OS on a background thread (PrefetchVirtualMemory batches), so a prompt's disk reads overlap the GPU work of
    // the earlier chunks instead of stalling ple() row by row (2.7 s per 2048 first-seen rows on a SATA disk). Pure
    // scheduling: the bytes read are the same, the output is bit-identical. Called by forward_mm / generate_mtp /
    // engine_fn::prefill with the whole prompt; harmless when the rows are already cached.
    void ple_prefetch(const std::vector<int32_t> & tokens);
    // ---- layer-major prompt (P100E_FN_LAYER_MAJOR=1, off by default) ----
    // The chunk-major prompt runs each chunk through every layer, so a layer's host experts cross PCIe once per CHUNK.
    // Layer-major runs every chunk of the prompt through layer 0 (in order: causal state, KV, PLE history and indexer
    // keys advance exactly as chunk-major), then layer 1, ...: a layer's host experts cross PCIe once per PROMPT (one
    // prefetch per layer, kept for all chunks). The prompt's wide residual rows [N][HC][E] f32 are carried from layer to
    // layer in VRAM when they fit (else pinned host RAM; P100E_FN_LAYER_MAJOR=2 forces host). Every chunk is computed by
    // the same kernels on the same rows as chunk-major, so the logits are the same bits (with P100E_FN_ADAPT=0: adaptive
    // residency swaps between chunks change which copy of an expert a chunk uses). Refused (chunk-major instead, one
    // message) in pipe mode (fn-pipe), with the remote expert tier (fn-rexp) and with the activation dump.
    bool layer_major();
    // the prompt at n_past().. in `chunk`-row pieces, layer-major; returns the last row's logits; chunk_logits (optional)
    // gets every chunk's last-row logits in order (= forward_n(chunk, 1) of each chunk); catchup: the draft block's
    // catch-up per chunk afterwards (generate_mtp / engine_fn), its seconds added to *t_catchup
    std::vector<float> prefill_layer_major(const std::vector<int32_t> & prompt, int chunk, bool catchup,
                                           std::vector<std::vector<float>> * chunk_logits = nullptr, double * t_catchup = nullptr);
    int64_t expert_h2d_bytes() const { return h2d_exp_; }   // host-expert bytes copied to the GPUs (prefetch + staging), all ranks
    static void set_cache_policy(const std::string & arm);   // test (p100e-fn-run P100E_FN_AB): M / S / P / R<n>, see lend_take
    // test (p100e-fn-run P100E_FN_AB_CPU / P100E_FN_CPU_ARMS): the CPU pool's kernel mode, arm =
    // i16 | fast | k16 | q8 | q8k, optionally +pf<bytes>; false without a pool or for an unknown arm
    bool set_cpu_mode(const std::string & arm);
private:
    int layer_major_ = 0;     // P100E_FN_LAYER_MAJOR: 0 off, 1 activations in VRAM if they fit (else pinned host), 2 pinned host
    int64_t h2d_exp_ = 0;
    // P100E_FN_PRED_STATS=1 (diagnostic): how well a router applied early predicts a layer's
    // missed (non-resident) experts. v 0 = layer il+1's router on layer il's FFN input, v 1 = layer il's router on its
    // own attention input; scored against the real routing of that layer, printed at exit
    void pred_capture(int v, int il, int T);
    void pred_score(int il, int T, const std::vector<int> & ids);
    void pred_print();
    // P100E_FN_DECODE_PREFETCH=1 (off by default): in a forward of at most MTP_ROWS rows, route()
    // also applies layer il+1's router to layer il's FFN input (top dpf_k_ per row, same sync); after layer il's FFN is
    // queued, dpf_issue copies the predicted experts of il+1 that are not resident; ffn_grouped uses those copies instead
    // of staging them again (same bytes, same kernels: same bits)
    int dpf_k_ = 0;                  // predictions per row (0 = off; P100E_FN_DECODE_PREFETCH_K, default expert_used_count)
    int dpf_max_ = 0;                // records copied per layer and rank at most (P100E_FN_DECODE_PREFETCH_MAX, default dpf_k_; 0 = T x K)
    std::vector<char> dpf_skip_;     // [L] layers never prefetched (P100E_FN_DECODE_PREFETCH_SKIP=a,b,...)
    bool dpf_pred_ = false;          // route() queued a prediction for the next layer
    int64_t dpf_bytes_ = 0, dpf_used_ = 0, dpf_n_ = 0, dpf_hit_ = 0;   // bytes / records copied ahead, used
    void dpf_issue(int il, int T);
    int32_t mtp_block(const std::vector<int32_t> & tokens, int p0, bool want_logits);
    // draft head over a frequent-token subset (FR-Spec; P100E_FN_DRAFT_VOCAB=<file>, P100E_FN_DRAFT_VOCAB_N rows, default
    // 65536): dh_ids_ = the subset's token ids ascending (row j of the subset head = output.weight row dh_ids_[j]), read by
    // the constructor; the rows are uploaded to rank 0 by load(). Empty: the draft uses the full head. The verify always
    // uses the full head, so greedy output is unchanged; only the draft acceptance can change.
    std::vector<int32_t> dh_ids_;
    // P100E_FN_MTP_STATS=1 (debug): each draft also runs the full head; its logits land here (host)
    std::vector<float> mtp_dbg_logits_;
    float mtp_tau_ = 0.5f;   // default tau 0.5 (P100E_FN_MTP_TAU=0: always k drafts); draft_p: fn_seq
    float * am_p_ = nullptr, * am_ph_ = nullptr;   // the draft's top-1 probability (rank 0 device / pinned host)
    fast::packed_weight dh_pk_; bool dh_raw_ = false;   // the subset head on rank 0 (owned by rank 0's dense list)
    void draft_vocab_init();
    // P100E_FN_GPU_ARGMAX=1: greedy picks of logit rows on rank 0's GPU, only the ids copied back (am_h_, pinned).
    // Off with P100E_FN_RUN_HASH (the logits are wanted) and with the activation dump.
    float * am_pm_ = nullptr; int32_t * am_pi_ = nullptr, * am_out_ = nullptr, * am_h_ = nullptr;
    bool gpu_argmax_on() const;
    void argmax_alloc();
    void argmax_launch(const float * l, int rows, int n);   // rank 0's stream: -> am_h_[0..rows) once it syncs
public:
    fn_model(const std::string & path, const std::vector<int> & devices, const opts & o);
    ~fn_model();

    // T tokens at positions n_past().. ; returns the logits of the last n_logits rows [n][vocab] (host)
    // greedy (optional): the greedy token of each of those rows (ties: lower index); with P100E_FN_GPU_ARGMAX=1 picked
    // on the GPU and the logits are NOT returned (empty), else picked on the host from the returned logits
    std::vector<float> forward_n(const std::vector<int32_t> & tokens, int n_logits, std::vector<int32_t> * greedy = nullptr);
    std::vector<float> forward1(int32_t token);
    int32_t forward1_argmax(int32_t token);   // greedy token (ties: lower index)
    void reset();                             // empty context
    // docs/FN_MULTICHAT.md piece 2: time-sliced sequence slots (opts::n_seq). Every per-sequence call (forward_n, reset,
    // rollback, mtp_*, state_* / rows_*, history_set, n_past, prefill_layer_major, ...) works on the current slot. Switch
    // only between calls, on the forward thread. Segment graphs are keyed by slot (one graph set per slot).
    void use_slot(int s);
    int slot() const { return cur_; }
    int n_slots() const { return (int) sq_.size(); }
    // ---- docs/FN_MULTICHAT.md pieces 4 + 6: batched multi-sequence forwards (graphs off for them) ----
    // forward_batch: several slots' decode / verify rows in ONE pass. Sequence i = b[i] (distinct slots, 1..verify_rows()
    // rows each, at most MC_ROWS_MAX rows in all and at most max_t); rows are stacked in b's order. Shared weight work
    // (dense projections, hc mixers, router, MoE, shared expert, allreduces, LM head) runs once over all rows, as 8-row
    // GEMV slabs above 8 rows (each row keeps the bits of its solo forward_n: the T <= 8 GEMV kernels are row-exact);
    // the per-sequence parts (rope, attention core with the slot's KV / indexer keys, delta-net state and snapshots,
    // PLE history and its snapshot, hn rows) run per sequence with that slot's buffers and the launches of its solo run.
    // Returns per sequence the logits of its last n_logits rows (as forward_n); greedy (optional): per sequence the
    // greedy ids of those rows (P100E_FN_GPU_ARGMAX: picked on the GPU, logits empty). One sequence = forward_n on that
    // slot. The current slot is left unchanged. Afterwards each slot can be rolled back on its own (use_slot + rollback).
    static constexpr int MC_ROWS_MAX = 48;   // rows of one batched forward (6 sequences x 8 verify rows)
    struct batch_in { int slot = 0; std::vector<int32_t> tokens; int n_logits = 1; };
    std::vector<std::vector<float>> forward_batch(const std::vector<batch_in> & b, std::vector<std::vector<int32_t>> * greedy = nullptr);
    // why forward_batch would refuse b (empty = it runs): pipe mode, remote experts, dump, bad slot / rows / cap, staged images
    std::string batch_refusal(const std::vector<batch_in> & b) const;
    // mtp_batch: the draft block for several slots in one pass (mtp_run of each item on its slot, same bits): item i =
    // tokens at p0.. of slot `slot`, h rows from hsrc (MTP_H_*). Returns each item's greedy draft; slot_draft_p(slot)
    // its top-1 probability (when mtp_tau() > 0). eh_proj and the attention core run per item, the rest once.
    struct mtp_in { int slot = 0; std::vector<int32_t> tokens; int p0 = 0; int hsrc = 0; };
    std::vector<int32_t> mtp_batch(const std::vector<mtp_in> & b);
    float slot_draft_p(int s) const { return sq_[(size_t) s].draft_p; }
    int slot_n_past(int s) const { return sq_[(size_t) s].n_past; }
    // prefetch arena 0 of every rank lent between forwards (the native vision encoder's activations,
    // server/engine_fn.cpp lend_scratch). Lent expert slots leave both arenas (as at a prompt start), every rank's device
    // is synchronised, and the arenas hold no prefetched layer afterwards. Empty when a rank has no arenas. Call on the
    // forward thread between forwards; the borrower must be done (host-synchronised) before the next forward.
    struct borrow_mem { int dev = -1; char * p = nullptr; size_t bytes = 0; };
    bool can_borrow_arenas() const;
    std::vector<borrow_mem> borrow_arenas();
    // one point of the recurrent state (delta-net, PLE history, indexer tail, draft carry) in host RAM. Attention KV is
    // positional, so state_restore(c) returns to c.n_past as long as the rows before it were not fed differently.
    // an image span = the rows of one image fed by forward_mm (first cell c0, n = nx * ny rows, grid
    // width nx, rotary t of its rows t0, and the text's rotary delta after it). A checkpoint keeps the spans before its
    // n_past, so state_restore rebuilds the per-cell rotary records (rp_) of [0, n_past) that history_set reset to the
    // text rule (cell = position): the QSA block keys of a block that straddles the resume point read them.
    struct mm_span { int c0 = 0, n = 0, nx = 1, t0 = 0, delta_after = 0; };
    struct state_ck { int n_past = 0, rope_delta = 0; bool mm_seen = false; std::vector<blk_buf> rk; size_t bytes = 0; std::vector<mm_span> spans; };
    void state_save(state_ck & c);
    void state_restore(const state_ck & c);
    // the positional rows of a conversation: attention KV cells [r0, r1) of every attention layer
    // (the draft block's too) and the QSA block keys [r0 / ratio, r1 / ratio), in host RAM. With a state_ck this parks
    // a conversation whose rows another one is about to overwrite; rows_restore puts [c.r0, min(r1, c.r1)) back.
    struct rows_ck { int r0 = 0, r1 = 0; std::vector<blk_buf> rk; size_t bytes = 0; };
    void rows_save(int r0, int r1, rows_ck & c);
    void rows_restore(const rows_ck & c, int r1);
    double row_bytes() const;   // host bytes per parked row (all ranks)
    // the per-rank host vector sizes a rows_save(r0, r1) / state_save would allocate (arena fit check)
    std::vector<size_t> rows_sizes(int r0, int r1) const;
    std::vector<size_t> state_sizes();
    // history [0, n) of a conversation about to be restored: the PLE n-gram tokens (image rows: image_token()) and the
    // rotary positions by the text rule (cell = position; a following state_restore puts the image spans' back)
    void history_set(const std::vector<int32_t> & toks);
    void profile_save() const;                // P100E_FN_PROFILE: this run's expert order, for the next load
    int n_past() const { return seq().n_past; }
    int vocab() const { return VOCAB_; }
    int n_embd() const { return E_; }
    int n_layer() const { return L_; }

    // debug dump of named activations of the LAST forward (rank 0; set_dump before the call). Names follow the llama.cpp
    // reference's cb() names: model.input_embed, ple_embd, ple_gate-<il>, hc_mixed-<il> (attention-side mixer),
    // hc_mixed_ffn-<il> (FFN-side), attn_output-<il> ([T][HV][DV] delta-net core output on linear layers, [T][E] on
    // attention layers), linear_attn_out-<il>, ffn_moe_out-<il> (rank 0's partial), ffn_out-<il>, l_last-<il>
    // ([T][HC][E]), result_norm, result_output
    void set_dump(bool on) { dump_ = on; }
    const std::map<std::string, std::vector<float>> & dump() const { return dumped_; }
    const gguf_file & gguf() const { return g_; }

private:
    struct dw {   // a GPU weight
        fast::packed_weight pk;
        void * d = nullptr;
        size_t bytes = 0;
        bool owns = true;
        bool raw = false;   // no GEMV kernel for this type / shape: dequantized to f32 per use + cuBLAS (correctness fallback)
    };
    struct expert_set {   // one projection of a set of experts of a layer
        uint32_t type = 0;
        int64_t n_in = 0, n_out = 0;
        size_t row_bytes = 0, bytes = 0;   // per expert
        int n = 0;                           // experts in the set
        char * base = nullptr;               // resident: device [n][bytes]; host: pinned (or pageable) [n][stride] of packed bytes
        size_t stride = 0;                   // bytes between experts: resident = bytes; host = the gate|up|down record of the expert
        bool pinned = false, owner = true;   // host triples share one buffer (the gate set owns it)
        int layout = 0;                      // fast layout of every expert slice
        bool raw = false;                    // see dw::raw
        std::vector<fast::packed_weight> pk; // resident: per local expert (views into base)
    };
    struct layer_w {
        bool attn = false;
        const float *hc_attn_norm = nullptr, *hc_attn_inject = nullptr, *hc_ffn_norm = nullptr, *hc_ffn_inject = nullptr;
        dw hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
        dw attn_q, attn_k, attn_v, attn_kv, attn_output;
        const float *attn_q_norm = nullptr, *attn_k_norm = nullptr;
        dw attn_qkv, attn_gate, gdn_qkvg, ssm_beta, ssm_alpha, gdn_ba, ssm_out;
        const float *ssm_conv1d = nullptr, *ssm_dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
        dw router;                                   // ffn_gate_inp F32 [n_expert][E]
        const float * shexp_gate = nullptr;          // ffn_gate_inp_shexp [E]
        dw shexp_gate_w, shexp_up_w, shexp_down_w;   // shared expert
        expert_set hot_gate, hot_up, hot_down;       // this rank's resident hot experts
        expert_set hhot_gate, hhot_up, hhot_down;    // this rank's hot experts without a resident slot (host)
        expert_set cold_gate, cold_up, cold_down;    // this rank's cold experts (host)
        size_t host_bytes = 0, pf_hh_off = 0;        // bytes of this rank's host records (cold + hhot); hhot offset in a prefetch arena
        std::vector<int> hot_map, cold_map;          // router id -> local id in THIS rank's set, -1 = not here
        bool adaptive = false;                       // cold copies of every own expert exist: resident slots can be swapped
        bool adapt_q4 = false;                       // adaptive with P100E_FN_ADAPT_Q4: the host keeps the hot (Q4) copy of every own expert (hhot), no cold copy
        bool own(int e) const { return (adapt_q4 ? hhot_map(e) : cold_map[e]) >= 0; }   // adaptive layer: expert e is this rank's
        std::vector<int> slot_expert;                // resident slot -> router id
        std::vector<float> cnt;                      // [NEXP] routed rows since the last adapt step (decayed)
        int64_t hits = 0, rows = 0, swaps = 0;       // resident rows / all rows / swaps done (stats)
        std::vector<char> slot_busy;                 // a promotion is in flight for this slot
        std::vector<char> inflight;                  // [NEXP] P100E_FN_ADAPT_ASYNC: queued or landing, not resident yet
        std::map<int, int> hhot_idx;                 // router id -> host-hot local id
        int hhot_map(int e) const { auto it = hhot_idx.find(e); return it == hhot_idx.end() ? -1 : it->second; }
        void hhot_map_set(int e, int j) { hhot_idx[e] = j; }
        dw ple_key, ple_value;
        const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv1d = nullptr;
        dw idx_q, idx_k;                                             // QSA indexer projections [E -> IDX_H*IDX_D], [E -> IDX_D]
        const float *idx_q_norm = nullptr, *idx_k_norm = nullptr;
        dw eh_proj, hc_head_down, hc_head_up;                        // nextn (draft block only)
        const float *enorm = nullptr, *hnorm = nullptr, *hc_head_norm = nullptr;
    };
    // docs/FN_MULTICHAT.md 2.1, piece 1: the device state of ONE sequence on one rank. rank_state
    // holds one per slot (sq; one slot today, cur_ = 0); every field keeps the meaning and the allocation it had in
    // rank_state. The shared activations, scratch and arenas stay in rank_state.
    struct kvs_layer {
        std::vector<int32_t> bslot, owner;    // host mirrors: block -> cache block, cache block -> block
        std::vector<float> score;             // decayed selection counts per block
        int ring_next = 0, since = 0, ncnt = 0;   // next ring cache block, decode forwards since the last counts copy, blocks in it
        bool pending = false, want = false, big = false;   // counts copy in flight / refresh wanted / uncapped (after a prompt)
        int64_t swaps = 0, refreshes = 0;
    };
    struct fn_seq_dev {
        std::vector<void *> kc, vc;              // attention layers: KV [n_ctx][HKV][HD] (KV streaming: a cache of cells)
        std::vector<char *> kh, vh;              // KV streaming: every cell in pinned mapped host RAM
        std::vector<int32_t *> kvs_bslot;
        std::vector<uint32_t *> kvs_cnt, kvs_cnt_h;
        std::vector<cudaEvent_t> kvs_ev;
        std::vector<kvs_layer> kvs;              // host mirrors
        int kvs_win_il = -1, kvs_win_n = 0;      // P100E_FN_KV_WIN_DELTA: the window's layer and valid rows (layer-major prompt only)
        std::vector<float *> conv_state, ssm_state;   // delta-net layers
        float * ple_hist = nullptr;              // PLE conv history [PLE_HIST + FN_MAX_T][HC*E]
        std::vector<float *> kblk, ktail;        // QSA block keys / raw tail keys per attention layer
        int kblk_cap = 0;                        // allocated blocks in each kblk[il] (extra slots grow on demand in 16K-cell steps)
        int32_t * blk_rpos = nullptr;            // [3][NB] rotary positions of each block's first cell (indexer key rope)
        float *hn = nullptr, *mhin = nullptr, *mcarry = nullptr, *mself = nullptr, *ple_snap = nullptr;   // MTP rows / carry, PLE snapshot
        int kv_cells = 0;                   // KV streaming: this slot's kc / vc VRAM cache cells (0 = off); the extra
                                            // slots may hold fewer (P100E_FN_MC_EXTRA_KV_CELLS); kvs_cells_ is slot 0's
        std::vector<float *> conv_snap, ssm_snap;   // delta-net rollback snapshots
    };
    struct rank_state {
        int dev = 0;
        bool has_tc = false;   // cc >= 7.0 (Ampere/Turing Tensor Cores for prefill GEMM; false on Pascal sm_60)
        int Hr = 0, HKVr = 0, HKr = 0, HVr = 0, CONVr = 0, h0 = 0, hkv0 = 0, hk0 = 0, hv0 = 0;   // this rank's head counts / first heads (tp)
        cudaStream_t s = nullptr;
        cublasHandle_t cb = nullptr;
        cudaEvent_t ev = nullptr, ev2 = nullptr;
        cudaStream_t cs = nullptr;                      // expert staging copies (host -> qstage), overlapped with compute
        cudaStream_t ps = nullptr; cudaEvent_t ps_ev = nullptr;   // P100E_FN_ADAPT_ASYNC: promotion copies + packs (lowest priority); also P100E_FN_ADAPT_Q4's copies
        std::vector<cudaEvent_t> q4_pool;               // P100E_FN_ADAPT_Q4: spare landing events
        cudaEvent_t st_ready[2] = {}, st_free[2] = {};  // staging set k: copies landed / compute done with it
        int32_t * hidx_pin = nullptr; float * hw_pin = nullptr;   // pinned [max_t * NEXPU] gather rows / weights per layer
        std::map<std::string, float *> f;     // small f32 tensors
        std::vector<dw> dense;                // owners
        std::vector<layer_w> lw;
        dw output, output_hc_down, output_hc_up;
        const float * output_hc_norm = nullptr;
        float *res = nullptr;      // hyper-connection residual [T][HC][E]
        float *cur = nullptr;      // mixed stream [T][E]
        float *xn = nullptr;       // hc norm [T][HC*E]
        float *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr, *e = nullptr, *g = nullptr;   // wide scratch [T][...]
        float *part = nullptr;     // block output / FFN partial [T][E]
        float *peer = nullptr;     // the other rank's partial [T][E]
        float *inject = nullptr;   // [T][HC]
        float *router_out = nullptr;   // [T][n_expert]
        float *logits = nullptr;   // [T][VOCAB]
        float *gath = nullptr, *gout = nullptr, *gw = nullptr;   // MoE: gathered rows [T][E], expert outputs [T][E], weights [T]
        int32_t *gidx = nullptr;   // MoE: token row of each gathered row
        void * gtab = nullptr;     // MoE grouped path: device mv_group tables, 2 sets x 3 projections x [max_t * NEXPU]
        void * tab_pin[2] = {};    // pinned host copies of the two table sets
        void * stab = nullptr, * stab_pin = nullptr;   // P100E_FN_SPLIT_LAUNCH: device / pinned tables of the no-copy batch (3 x VERIFY_ROWS_MAX x NEXPU)
        cudaEvent_t stab_free = nullptr;                // ... recorded after their upload (the host may rewrite stab_pin)
        void * q2 = nullptr;       // MoE grouped path: a16 of a batch's silu outputs (down-projection input columns)
        void * qa = nullptr;       // MoE grouped path: a16 of the gathered rows [max_t * NEXPU] (gate / up input columns)
        int32_t * rowof = nullptr; int32_t * rowof_pin = nullptr;   // [max_t][NEXPU] gathered-row index per (token, slot), -1 = other rank
        char * pf[2] = {};                       // full-layer prefetch arenas: this rank's cold records then its hhot records
        size_t pf_bytes = 0;                     // arena size = the largest layer's host set
        cudaEvent_t pf_ready[2] = {}, pf_free[2] = {};
        int pf_layer[2] = {-1, -1};              // layer held by each arena (-1 = none)
        std::vector<int> pf_idx[2];              // P100E_FN_ADAPT_Q4 layers: expert -> record index in arena k (only the non-resident ones are copied)
        struct stage_stat { int64_t fetches = 0; std::set<int> seen; };
        std::map<int, stage_stat> stage_stats;                                // verbose: host-expert use per layer
        int32_t * route_ids = nullptr; float * route_wts = nullptr;           // GPU router output [max_t][NEXPU]
        int32_t * route_ids_pin = nullptr; float * route_wts_pin = nullptr;   // pinned host copies
        // P100E_FN_DECODE_PREFETCH (fn_model::dpf_k_): the next layer's predicted non-resident experts, copied (copy stream)
        // into arena dpf[il & 1] while this layer's FFN and the next layer's mixer run; dpf_at = router id -> record there
        // (fn-speed-int: always two own buffers of cap-many records, never pf[], so P100E_FN_LEND keeps its lent slots)
        char * dpf[2] = {}; size_t dpf_cap = 0; bool dpf_own = false;   // own buffers (dpf_own = allocated here)
        cudaEvent_t dpf_ready[2] = {}, dpf_free[2] = {};
        int dpf_layer = -1;                                               // layer whose predicted records sit in dpf[layer & 1]
        std::map<int, const char *> dpf_at;
        float * dpf_logits = nullptr; int32_t * dpf_ids = nullptr; float * dpf_wts = nullptr; int32_t * dpf_ids_pin = nullptr;   // rank 0: prediction
        void * mv_scratch = nullptr;
        unsigned int * gdn_fuse_cnt = nullptr;   // P100E_GDN_FUSE: self-resetting per-k-head counters for gdn_step1_k (T == 1)
        void * gemm_scratch = nullptr; size_t gemm_bytes = 0;
        void * qstage = nullptr;   // raw weight staging (host expert rows, embeddings, small tensors)
        char * hbounce = nullptr;  // pinned host bounce for expert loads read with gguf_file::read_at (one expert slice)
        char * ple_pin = nullptr; size_t ple_pin_bytes = 0;   // opts::n_seq > 1 only: ple_batch's PLE row gather (no stream sync)
        // batched multi-sequence GDN descriptor (fast::gdn_layer_multi, piece 5): contiguous device + pinned host block
        // layout: [0] int32_t nseq, [16] int32_t seqs[GDN_NSEQ_CAP*4], then 4x [NL_*GDN_NSEQ_CAP] float* tables (cptr/sptr/csnp/ssnp)
        char * gdn_desc_d = nullptr; char * gdn_desc_h = nullptr;
        size_t gdn_desc_bytes = 0, gdn_off_seqs = 0, gdn_off_cptr = 0, gdn_off_sptr = 0, gdn_off_csnp = 0, gdn_off_ssnp = 0;
        size_t qstage_bytes = 0;
        float * w_scratch = nullptr; size_t w_scratch_bytes = 0;
        // per-sequence device state: sq[cur_] (fn_seq_dev); kc / vc = attention layers' KV [n_ctx][HKV][HD], f32 or f16 (kv_f16_)
        std::vector<fn_seq_dev> sq = std::vector<fn_seq_dev>(1);
        float *kf = nullptr, *vf = nullptr;      // f16 cache: f32 window of rows [0, N) for the dense paths (N <= QSA_W + max_t)
        // (delta-net conv_state / ssm_state and the PLE history ple_hist [PLE_HIST + FN_MAX_T][HC*E]: sq[cur_])
        float * ple_emb = nullptr;               // [T][E]
        int32_t * pos = nullptr;                 // [T] cell index (QSA visibility)
        int32_t * rpos = nullptr;                // [3][max_t] rotary positions (t, h, w) of the rows (text: all = cell - rope_delta)
        // QSA (fn_qsa.cuh): per attention layer the block keys [n_ctx / ratio][IDX_D] and the raw keys of the incomplete
        // tail [ratio][IDX_D]; scratch: raw keys of the chunk [T][IDX_D], indexer queries [T][IDX_H][IDX_D], per-slab
        // head scores [QSA_SL * IDX_H][NB] and combined scores [QSA_SL][NB], selected cells [T][W] + counts [T]
        // (kblk, ktail, blk_rpos [3][NB] rotary positions of each block's first cell: sq[cur_])
        float *qk_raw = nullptr, *qq = nullptr, *qsa_s = nullptr, *qsa_c = nullptr;
        int32_t *sel = nullptr, *seln = nullptr;
        // KV streaming (P100E_FN_KV_VRAM_CELLS; fn_qsa.cuh): per attention layer kc / vc hold only
        // kvs_cells_ cells (a cache of blocks), kh / vh every cell in pinned mapped host RAM; kvs_bslot [NB] block -> cache
        // block (-1 = host only), kvs_cnt [NB] selections per block since the last refresh (+ a pinned copy for the host);
        // shared: the batch's K / V rows before the scatter kvs_sk / kvs_sv [max_t], the prompt window kvs_wk / kvs_wv
        // [n_ctx] (sparse prompt chunks attend over a copy of all host rows, one layer at a time), resolved rows kvs_rsel
        // [max_t][W], hit / miss counters kvs_hm [4] (decode hit, miss, prompt hit, miss)
        // (kh, vh, kvs_bslot, kvs_cnt, kvs_cnt_h, kvs_ev, kvs: sq[cur_]; kvs_layer is fn_model::kvs_layer)
        char *kvs_sk = nullptr, *kvs_sv = nullptr, *kvs_wk = nullptr, *kvs_wv = nullptr;
        int kvs_win_owner = -1;   // the slot whose rows kvs_wk / kvs_wv hold (the window delta reuses them only for that slot)
        int32_t * kvs_rsel = nullptr;
        char *kvs_mk = nullptr, *kvs_mv = nullptr;   // decode miss rows [MTP_ROWS][W] (P100E_FN_KV_GATHER, default on)
        unsigned long long * kvs_hm = nullptr;
        unsigned long long * sel_sum = nullptr; int64_t sel_n = 0;   // P100E_FN_QSA_SEL_SUM (test)
        int64_t kvs_fill_blocks = 0, kvs_win_bytes = 0;
        // (kvs_win_il, kvs_win_n: sq[cur_])
        // MTP: hn [max_t][HC*E] = the wide residual after the last trunk layer of the last forward; mhin [max_t][HC*E] the
        // draft block's h input rows; mcarry / mself [HC*E]; mcat [max_t*HC][2E] concat scratch; per delta-net layer
        // MTP_ROWS-1 state snapshots (after row t); ple_snap [PLE_HIST][HC*E]. All but mcat: sq[cur_]
        float *mcat = nullptr;
        // P100E_FN_COMBINE0: this layer's FFN rows for rank 0's merged combine: c0_e [T][NEXPU]
        // = the expert of rowof slot (t, k) (-1 = none), c0_nr = rows in S.gout (GPU + CPU), cur / out of layer_ffn
        std::vector<int> c0_e; int c0_nr = 0;
        const float * c0_cur = nullptr; float * c0_out = nullptr;
        int st_n = 0, st_rows = 0, st_res = 0;   // last ffn_grouped: experts staged over PCIe, routed rows, resident rows
    };
    void load(const std::vector<int> & devices);
    dw upload_weight(rank_state & S, const gguf_tensor * t, const char * what, int64_t expert = -1, int64_t rows0 = 0, int64_t nrows = -1);
    dw merge_pair(rank_state & S, dw & a, dw & b);
    dw upload_raw(rank_state & S, uint32_t type, const uint8_t * src, int64_t n_in, int64_t n_out, const char * what);
    // host -> device copy; a source inside the file mapping is read with ReadFile through the bounce buffer (no faults)
    void h2d(rank_state & S, void * dst, const uint8_t * src, size_t n);
    // concatenated row ranges / a block-aligned column range of a 2-D tensor (tensor-parallel slices)
    dw upload_rows(rank_state & S, const gguf_tensor * t, const char * what, const std::vector<std::pair<int64_t, int64_t>> & ranges);
    dw upload_cols(rank_state & S, const gguf_tensor * t, const char * what, const std::vector<std::pair<int64_t, int64_t>> & cols);
    const float * small_f32(rank_state & S, const std::string & key, const std::vector<float> & v);   // device copy of host f32 data
    const float * small(rank_state & S, const std::string & name, bool required = true);
    void load_experts(rank_state & S, int r, int il);
    void mv(rank_state & S, const dw & w, const float * x, float * y, int T);
    static bool can_preq(const dw & w, int T);
    void mv_preq(rank_state & S, const dw & w, const float * x, const void * qbuf, float * y, int T);
    void gemm_pk(rank_state & S, const fast::packed_weight & pk, bool raw, const float * x, float * y, int T);
    static bool needs_raw(uint32_t type, int64_t n_in);
    void hc_mix(rank_state & S, const float * norm_w, const dw & down, const dw & up, const float * inject_w, float * out, float * inject, int T);
    void hc_combine(rank_state & S, const float * block_out, const float * inject, int T);
    void ple(rank_state & S, int il, const std::vector<int32_t> & tokens);
    // part (P100E_FN_GRAPHS): 0 = all, 1 = projections + rope (position-free), 2 = KV store + attention (reads n_past_),
    // 3 = output gate + projection (position-free); 1, 2, 3 in a row = 0
    void layer_attn(rank_state & S, int il, const float * cur, float * out, int T, int part = 0);
    // one block (hc mixers, attention / delta-net, MoE FFN, allreduces) over the rows in S.res; the trunk and the draft block
    void run_layer(int il, int T, const std::vector<int32_t> & tokens, bool prefetch, std::vector<int> & ids, std::vector<float> & wts);
    void layer_gdn(rank_state & S, int il, const float * cur, float * out, int T);
    using expert_groups = std::map<int, std::vector<std::pair<int, float>>>;
    void dispatch_ffn(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts);
    void layer_ffn(rank_state & S, int r, int il, const float * cur, float * out, int T, const std::vector<int> & ids, const std::vector<float> & wts, const std::vector<expert_groups> & groups);
    void route_launch(int T, const float * logits, int32_t * ids, float * wts, int K, float scale, cudaStream_t s) const;
    void route(int il, int T, std::vector<int> & ids, std::vector<float> & wts, bool queued = false);   // queued: router + route_k + id copies already on rank 0's stream (segment graph)
    // any T: this rank's (expert, token) pairs as grouped launches (one group per pair, batched by a staging arena);
    // returns false when a used expert set's layout has no grouped kernel (the caller then runs per-expert calls)
    // cpu_e (P100E_FN_CPU, [NEXP] flags): those experts' rows are numbered after the GPU rows and not computed; the
    // combine is left to the caller (nr = {GPU rows, all rows}). nullptr: none. cpu2: a second such set (the CPU
    // pool beside the remote tier), numbered after cpu_e's rows; nr2 = all rows.
    bool ffn_grouped(rank_state & S, int il, const float * cur, float * out, int T, const std::map<int, std::vector<std::pair<int, float>>> & by_e,
                     const std::vector<char> * cpu_e = nullptr, int * nr = nullptr, const std::vector<char> * cpu2 = nullptr, int * nr2 = nullptr);
    std::vector<std::pair<float *, size_t>> state_bufs(rank_state & S);   // the recurrent state's buffers: (pointer, bytes)
    void prefetch_layer(rank_state & S, int il);   // copy the layer's whole host set into arena il & 1 (copy stream)
    void adapt(bool big);                           // swap resident experts by hit counts (between forwards)
    // asynchronous promotions: a worker thread reads the expert's Q4 slices from the GGUF into a pinned ring entry; the
    // next adapt() copies landed entries to their slots on the copy stream and packs them (the GPU does it before the
    // next forward's work on the same streams), then updates the maps
    struct promo { int rank, il, slot, e, ring; size_t off[3] = {0, 0, 0}; cudaEvent_t ev = nullptr; int64_t w = 0; };   // w: lag_win_ at issue (P100E_FN_ADAPT_LAG)   // off: each slice's byte offset in the ring entry; ev: P100E_FN_ADAPT_Q4 landing (ring -1)
    struct ring_entry {
        char * buf = nullptr; cudaEvent_t done[2] = {nullptr, nullptr}; std::atomic<bool> used{false}; bool landed = false; int landed_rank = 0;
        ring_entry() = default;
        ring_entry(const ring_entry & o) : buf(o.buf), used(o.used.load()), landed(o.landed), landed_rank(o.landed_rank) { done[0] = o.done[0]; done[1] = o.done[1]; }
        ring_entry & operator=(const ring_entry & o) { buf = o.buf; done[0] = o.done[0]; done[1] = o.done[1]; used.store(o.used.load()); landed = o.landed; landed_rank = o.landed_rank; return *this; }
    };
    std::vector<ring_entry> ring_;
    std::deque<promo> promo_todo_, promo_ready_;
    std::mutex promo_mu_; std::condition_variable promo_cv_;
    std::thread promo_thread_; bool promo_stop_ = false;
    size_t promo_bytes_ = 0;                        // bytes of one expert's three slices (gate | up | down, each 256-aligned)
    void promo_worker();
    // P100E_FN_PROMO_THREADS=N (unset / 0 = the one buffered-prefetch worker above): N reader threads,
    // each with its own unbuffered handle (FILE_FLAG_NO_BUFFERING / O_DIRECT), read each slice's page-aligned span straight
    // into the pinned ring entry (no PrefetchVirtualMemory through the mapping, so the page cache - the PLE table - stays)
    int promo_nthreads_ = 0;
    std::vector<std::thread> promo_threads_;
    void promo_worker_direct(int id);
    std::atomic<int64_t> promo_n_{0}, promo_rd_bytes_{0}, promo_rd_ns_{0};   // promotion reads: experts, bytes, reader ns
    void promo_start();
    void promo_land(const promo & p);
    // P100E_FN_ADAPT_ASYNC=1 (off by default): promo_land queues the copy + pack on the rank's promotion stream after
    // the compute already queued (the old expert leaves the maps at once, the new one joins them only when its copy is
    // done, polled by promo_finalize at each forward / adapt step), so the compute stream never waits for PCIe copies
    bool adapt_async_ = false;
    std::vector<promo> lands_;                      // landing promotions (async mode)
    void promo_finalize(bool force = false);   // force: land every queued promotion now (waits for its copy)
    // P100E_FN_ADAPT_LAG=N (0 = off: a promotion joins the maps at the first forward / adapt step that
    // sees its copy done, so which forward first runs it from its slot - and with P100E_FN_CPU whether a row runs on the
    // GPU or the CPU, which round differently - depends on PCIe timing). N >= 1: a promotion issued in window w joins the
    // maps at the start of window w + N, never earlier, waiting for its copy if it is still in flight (rare at N = 2);
    // the copies still run without stalling the compute stream. A window = one forward() / forward_prompt() call or one
    // layer step of a layer-major prompt (mtp_block does not count). Lent-slot copy groups (P100E_FN_LEND) follow the
    // same rule: group i of a fill joins at w + N + i / P100E_FN_ADAPT_LAG_LEND_G. The result then depends on the window
    // count only. Needs P100E_FN_ADAPT_Q4 or P100E_FN_ADAPT_ASYNC (the reader-thread path lands by timing).
    int adapt_lag_ = 0, lag_lend_g_ = 2;
    int64_t lag_win_ = 0, lag_lands_ = 0, lag_waits_ = 0, lag_lend_lands_ = 0, lag_lend_waits_ = 0;
    double lag_wait_ms_ = 0;
    bool lag_due(int64_t w, int extra = 0) const { return lag_win_ - w >= (int64_t) adapt_lag_ + extra; }
    void lag_sync(cudaEvent_t ev, int64_t & waits);
    void lag_window();                              // a window starts: ++lag_win_ (and the P100E_FN_AB arm's lag)   // host wait for a due copy that has not completed (counted)
    void promote(rank_state & S, int il, int slot, int e);   // expert e's Q4 bytes (GGUF) -> resident slot
    // P100E_FN_ADAPT_Q4 (default on when the 4-bit host set fits the RAM reserve; one-process loads): adaptive layers keep
    // the Q4 (hot) copy of every own expert pinned in host RAM instead of the 2-bit cold copy, so a miss is staged and
    // computed at 4 bits and a promotion is one host -> slot copy of the already packed record on the promotion stream
    // (no GGUF read, no ring, no pack); the old expert leaves the maps at once, the new one joins when its copy is done
    // (promo_finalize). Every expert that runs is then Q4: the logits are those of P100E_FN_ADAPT=0 whatever is resident.
    int adapt_q4_req_ = -1;                         // P100E_FN_ADAPT_Q4: -1 auto, 0 off (2-bit cold copies), 1 on (required)
    bool adapt_q4_ = false;                         // resolved before the byte plan (constructor)
    // an unsplit expert file (every expert in ffn_*_exps, no cold copies: a 3-bit export) runs the
    // adaptive residency with its only copy as the host record (the P100E_FN_ADAPT_Q4 path), rank order = expert id
    // order when the file has none (needs P100E_FN_ADAPT=1 and P100E_FN_ADAPT_Q4 not 0). P100E_FN_UNSPLIT_ADAPT=0: off (all
    // experts resident or the --slots id ranges)
    bool unsplit_adapt_ = false;
    bool adapt_layer(bool cold_all) const { return (cold_all || (unsplit_adapt_ && adapt_q4_)) && o_.adapt && !rank_order_.empty(); }
    int64_t q4_promos_ = 0, q4_promo_bytes_ = 0;    // promotions landed from pinned Q4 host records
    static constexpr int Q4_PF_SPARE = 8;          // P100E_FN_ADAPT_Q4: extra arena records beyond the non-resident ones
    int64_t cold_rows_ = 0;                         // routed rows computed from a 2-bit cold copy (printed at exit; 0 in Q4 mode)
    void promo_land_q4(int rank, int il, int slot, int e);
    // ---- VRAM lending (P100E_FN_LEND=1, off by default, Avalon's compute-buffer borrowing) ----
    // The two prefetch arenas (S.pf) only serve prompt chunks of >= prefetch_min_t rows. Between those, they hold
    // decode-only expert slots: copies of the HOST records (the very bytes ffn_grouped would stage: hhot Q4 or the cold
    // low-bit copy) of the hottest non-resident experts, so a lent expert is computed in place instead of staged (same
    // bytes, same kernels: same bits). Filled on a low-priority stream at the first decode / verify forward after a
    // prompt (a slot joins the maps only when its copy has landed), handed back (reclaimed) by prefetch_layer before any
    // prefetch writes an arena; lent slots are re-ranked by routed-row counts at each adapt step (P100E_FN_ADAPT=0:
    // every adapt_every decode forwards, from lending's own decode counts).
    struct lend_state;
    std::unique_ptr<lend_state> lend_;
    void lend_init();                                        // load(): slots per rank (P100E_FN_LEND, arenas present)
    void lend_fill();                                        // forward_n (T <= MTP_ROWS, no prefetch): fill / poll
    void lend_reclaim(rank_state & S);                       // prefetch_layer: the arenas back to the prefetch
    void lend_refresh();                                     // adapt() / lend_fill(): lent slots swapped by counts
    const char * lend_ptr(const rank_state & S, int il, int e) const;   // the lent record of expert e, nullptr = none
    char * lend_slot_addr(const rank_state & S, int s) const;          // slot -> address (arenas, then extra regions)
    void lend_add_lock();                                    // the VRAM-lock prompt buffers become lent slots too
    void lend_reclaim_all();                                 // every rank's lent slots back, synchronised (a prompt start)
    void allreduce(int T, bool add = true);   // add = false: the final add is left to the caller (a segment graph)
    // P100E_FN_AR_FLAG=1 (fn_ar.cuh, off by default): in the graph path (seg_on(T), two ranks)
    // the two exchanges per layer become peer stores + a flag spin: the publish is the last kernel of the mixer's
    // segment graph (0 delta net / 1 attention) and one eager launch after the FFN; the wait + add replaces k::add at
    // the head of segments 2 / 3. No event hops, no cudaMemcpyPeerAsync, ~10 fewer host calls per exchange. Same add
    // (part + other): same bits. A timed-out wait (P100E_FN_AR_TIMEOUT_MS, default 2000) turns it off for the run and
    // throws. p100e-fn-run P100E_FN_AB arm letter F switches it per arm (set_cache_policy).
    std::shared_ptr<void> arx_;   // p100e::fnar::exchange (type-erased: fn_ar.cuh stays out of this header)
    bool ar_req_ = false, ar_dead_ = false, ar_fl_ = false;   // ar_fl_: this layer's exchanges use it (seg_run's key)
    // P100E_FN_AR_HOST (default 1): GPUs without peer access get the same exchange through
    // pinned mapped host memory, on by default (P100E_FN_AR_FLAG=0 or P100E_FN_AR_HOST=0: the old staged copy), and
    // the eager allreduce (T <= 8) uses it too (ar_eager_on)
    bool ar_host_ = false;
    int ar_max_t_ = 8;
    bool ar_eager_on(int T);
    void ar_init();
    bool ar_flag_on(int il, int T);   // P100E_FN_AR_CTL=<file> (A/B): 0 / 1 from the file at each forward's first layer
    void ar_pub(rank_state & S, int r, int T);
    void ar_wait(rank_state & S, int r, int T);
    // P100E_FN_GRAPHS=1 (off by default): the fixed-shape dense segments of a decode / verify forward
    // (T <= vr_) as CUDA graphs per (layer, segment, T, rank), captured on the third run of each (two eager runs warm
    // lazy loads), replayed after. Segments: 0 = hc_mix + delta net (or attention projections), 1 = attention output
    // gate + projection, 2 = mixer allreduce add + hc_combine + FFN hc_mix (+ router, route_k and the id copies on
    // rank 0), 3 = FFN allreduce add + hc_combine. Same kernels, same order on each stream (bit-identical); the
    // attention core (n_past_ in its arguments), PLE, the FFN, the allreduce copies and all host work stay eager.
    struct seg_graph { cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr; int seen = 0; bool bad = false; size_t nodes = 0; };
    std::map<uint64_t, seg_graph> gseg_;
    bool graphs_ = false, graphs_failed_ = false;
    int64_t g_replays_ = 0, g_captures_ = 0;
    double g_capture_ms_ = 0;
    bool seg_on(int T) const;
    bool seg_batch_on(int T) const;
    void seg_run(rank_state & S, int il, int seg, int T, const std::function<void()> & body);
    void seg_run_batch(rank_state & S, int il, int seg, int T, int extra, const std::function<void()> & body);
    void drop_seg_graphs();
    bool gpu_route() const;
    // P100E_FN_LEND_MISS=1: a decode / verify miss is copied into a lent slot
    // (free, else the least-counted landed one, if counted below the miss) instead of the staging arena: the same bytes
    // on the same stream, so a re-routed expert is a hit next time. With it the post-prompt refill is capped at
    // P100E_FN_LEND_REFILL slots per rank (default 0: slots fill from the misses). P100E_FN_LEND_PQ=1 (#7): refills by a
    // priority queue over (layer, next candidate's count x record bytes) instead of round-robin; P100E_FN_LEND_PCOUNT=1:
    // prompt rows count too. P100E_FN_SPLIT_LAUNCH=1 (#5): ffn_grouped launches the resident / lent experts of a decode layer before
    // waiting for its staged copies.
    char * lend_take(rank_state & S, int il, int e, size_t need, const std::map<int, std::vector<std::pair<int, float>>> & by_e);
    float lend_val(const rank_state & S, int il, int e) const;   // a slot occupant's value: routed rows x record bytes
    void grab(const char * name, int il, int r, const float * x, int64_t n);
    void sync_all();

    gguf_file g_;
    opts o_;
    int E_, L_, VOCAB_, HC_, HCDIM_, HCLR_, H_, HKV_, HD_, NROT_, HK_, HV_, DK_, DV_, CONV_C_, NEXP_, NEXPU_, FFE_, FFS_;
    int PLE_HEADS_ = 0, PLE_DIM_ = 0, PLE_NGRAM_ = 3, PLE_PER_ = 8, PLE_KERN_ = 4, PLE_HIST_ = 0, PLE_LAYER_ = -1;
    int64_t ple_eos_ = 0;
    std::vector<uint64_t> ple_mult_;
    std::vector<int64_t> ple_off_, ple_vocab_;
    float eps_, rope_base_, exp_scale_;
    int full_attn_interval_;
    // QSA: indexer heads / head dim / top-k cells, block ratio (0 = dense), W = top_k + ratio - 1 cells per query,
    // SL = query rows per scoring slab (bounds the [SL * IDX_H][NB] score scratch); P100E_FN_QSA=0 forces dense
    int IDX_H_ = 0, IDX_D_ = 0, IDX_TOPK_ = 0, RATIO_ = 0, QSA_W_ = 0;
    static constexpr int QSA_SL_ = 32;
    static constexpr int QSA_RING_ = 16;   // raw indexer keys kept per layer (>= ratio + MTP_ROWS: a rollback re-pools its block)
    int qring_ = QSA_RING_;                // the ring used: max(QSA_RING_, ratio + vr_) (longer verify batches)
    int vr_ = 4;                           // opts::verify_rows, clamped to MTP_ROWS..VERIFY_ROWS_MAX
    static constexpr size_t HBOUNCE_ = 8u << 20;   // bytes of the per-rank pinned bounce buffer for expert loads
    bool qsa_ = false;
    // KV streaming (P100E_FN_KV_VRAM_CELLS=N; 0 / unset = every cell in VRAM): N cells per QSA layer
    // in VRAM (a multiple of the ratio; blocks of `ratio` cells), every cell in pinned host RAM. Cache blocks [0, NCB):
    // block b < NCB lives in cache block b (so a dense forward, N_all <= W < N, reads rows [0, N_all)); later
    // blocks take the recent ring (the last kvs_ring_ cache blocks); the rest hold the most-selected blocks (decayed
    // counts, refreshed every kvs_every_ decode forwards, at most kvs_cap_ swaps, uncapped right after a prompt).
    // Decode / verify reads a miss in place over PCIe (mapped host memory); prompt chunks attend over a copy of all rows.
    int kvs_cells_ = 0, kvs_ring_ = 0, kvs_every_ = 16, kvs_cap_ = 128;
    int mc_extra_kv_ = -1;   // P100E_FN_MC_EXTRA_KV_CELLS: KV streaming VRAM cache cells of slots 1.. (seq_alloc_extra);
                             // unset = min(kvs_cells_, 2048); any value <= 0 = kvs_cells_ (every slot the same size)
    bool kvs_win_ = true, kvs_gather_ = true;
    size_t kvs_cell_bytes(int HKVr) const;
    // the VRAM KV cache cells of slot s (n_seq == 1 or slot 0: kvs_cells_; slots 1..: the extra-slot size). The recent
    // ring must fit (kvs_ring_ = NCB / 4 at least): at least four cache blocks, rounded down to whole blocks
    int kvs_cells(int s) const {
        if (o_.n_seq <= 1 || s < 1 || kvs_cells_ <= 0 || RATIO_ <= 0) return kvs_cells_;
        const int n = mc_extra_kv_ > 0 ? std::min(mc_extra_kv_, kvs_cells_) : kvs_cells_;
        return std::max(8 * RATIO_, n / RATIO_ * RATIO_);   // whole blocks; >= eight (the recent ring is NCB / 4)
    }
    void kvs_begin(rank_state & S, int il, int T, bool sparse);    // layer_attn: cache blocks for the batch's cells, refresh
    void kvs_place(rank_state & S, int il, void * list, int b, int slot, bool copy);   // block b -> cache block slot
    void kvs_refresh(rank_state & S, int il, void * list);         // the hot set from the landed counts
    void kvs_flush(rank_state & S, int il, void * list);           // launch the pending fill jobs (qsa::kv_fill_list *)
    int kv_mode_ = 1;       // KV cache storage: 0 f32, 1 f16, 2 q8 (P100E_FN_KV=f32|f16|q8; default q8 when n_ctx > 32768 else
                            // f16); the gathered attention reads it directly, the dense paths read an f32 copy of the window
    int mtp_il_ = -1;       // the draft block's layer index (L_) when loaded, else -1
    int NL_ = 0;            // layers with per-layer state: L_ (+ 1 with the draft block)
    // ---- clean-room DFlash2 parallel block-diffusion drafter (P100E_FN_DFLASH2=<dir>) ----
    bool df2_enabled_ = false;
    bool df2_q4_ = false;
    float df2_conf_ = 0.0f;
    std::string df2_dir_;
    std::unique_ptr<fn_dflash2> df2_;
    float * df2_taps_[8] = {};
    int df2_tap_slot_[64] = {};
    float * df2_emb_d_ = nullptr;
    bool df2_lm_cap_ = false;
    int df2_lm_row0_ = 0, df2_lm_win0_ = 0;
    std::vector<float> df2_lm_taps_[8];
    bool has_spec_rollback() const { return mtp_il_ >= 0 || df2_enabled_; }
    void df2_init();
    void df2_tap_capture(rank_state & S, int il, int T);
    void df2_lm_push(int p_base, int N);
    std::string profile_path_;   // P100E_FN_PROFILE
    // multimodal state: the staged chunk's rows (forward_mm), per-cell rotary positions, the rotary delta of the text
    // after the images fed so far (cell - rope_delta_), rope sections (pairs) and the PLE image token
    struct mm_row { int32_t tok; const float * embd; int t, h, w; };
    // docs/FN_MULTICHAT.md 2.1, piece 1: the host state of ONE sequence; sq_ has one slot today
    // (cur_ = 0) and every read / write goes through seq()
    struct fn_seq {
        int n_past = 0;
        std::vector<int32_t> toks;               // PLE n-gram history
        const mm_row * mm = nullptr;             // forward_mm: the staged chunk's rows
        int mm_p0 = 0, mm_n = 0;
        bool mm_seen = false;
        int rope_delta = 0;
        std::vector<int32_t> rp[3];              // per-cell rotary positions
        std::vector<mm_span> spans;              // the images fed so far (state_save / state_restore)
        bool lm_win = false;                     // inside prefill_layer_major's trunk loop (P100E_FN_KV_WIN_DELTA)
        float draft_p = 1.0f;                    // the last mtp_run's top-1 probability
        int pend_rb_T = 0, pend_rb_keep = 0;     // pipe driver: a rollback not yet sent to node 0
        bool pend_reset = false;                 // pipe driver: a reset not yet sent to node 0
        int snap0 = 0;                           // shared rollback snapshot pool: first snapshot row of this slot's last batch
        int df2_row0 = 0;                        // DFlash2: first tap row of this slot's last forward / forward_batch
    };
    std::vector<fn_seq> sq_ = std::vector<fn_seq>(1);
    int cur_ = 0;
    fn_seq & seq() { return sq_[(size_t) cur_]; }
    const fn_seq & seq() const { return sq_[(size_t) cur_]; }
    void rp_rebuild(int n);        // seq().rp of cells [0, n) from seq().spans (text: cell - the delta of the images before it)
    int32_t img_tok_ = 0;
    int msec_[3] = {11, 11, 10}, msect_ = 32;
    int rot(int cell, int s) const;
    void ple_rowids(const std::vector<int32_t> & tokens, int p0, std::vector<int64_t> & rowid) const;   // n-gram hash rows of tokens at p0..
    std::thread ple_th_;
    // P100E_FN_TIME=1: per-phase wall time of a forward (every rank synchronized at each phase boundary, so only for
    // profiling): printed after each forward_n as 'fn time T=..: phase ms ...'
    bool time_on_ = false;
    std::map<std::string, double> tm_;
    std::chrono::steady_clock::time_point tm_t0_;
    void tm_mark(const char * phase);
    // P100E_FN_TIME=2: no device-wide sync per phase; an event is recorded on rank 0's stream at each mark and the
    // phases are the GPU-timeline gaps between them (host waits show up in the phase that waited), read at the end
    int time_mode_ = 0;
    std::vector<std::pair<std::string, cudaEvent_t>> tm_ev_;
    std::vector<cudaEvent_t> tm_pool_;
    void tm_start();
    void tm_flush();
    // P100E_FN_PROMPT_TIME=1: the layer-major prompt's phases (sync per phase, as TIME=1) summed
    // over the whole prompt, plus each rank's grouped-expert GPU time (events), printed once per prompt
    bool ptime_ = false;
    std::vector<cudaEvent_t> pt_ev_;   // [rank][2]: before / after the grouped expert launches of one FFN
    double pt_ffn_r_[8] = {};
    // P100E_FN_PROMPT_NC: grouped-expert columns per weight pass in prompt forwards; a comma list
    // cycles, one entry per layer-major prompt (pnc_i_ counts them)
    int prompt_nc(bool kr) const;   // kr: P100E_FN_PROMPT_NC_KR (q4kr layouts), else P100E_FN_PROMPT_NC (q4r)
    int pnc_i_ = 0;
    bool pt_rec_ = false;
    // P100E_FN_LM_FFN=rows: in a layer-major prompt the routed experts of a layer run once over
    // groups of chunks (up to `rows` rows), one cuBLAS f16 GEMM per expert and projection, instead of per 512-row chunk
    // through the grouped GEMV kernels. Not bit-identical (f16 GEMM rounding, scatter order).
    struct lmf_buf { float *x = nullptr, *out = nullptr, *inj = nullptr, *gx = nullptr, *ga = nullptr, *gb = nullptr, *gd = nullptr, *gw = nullptr;
                     int32_t *gidx = nullptr, *hidx = nullptr; float *hw = nullptr; void * scr = nullptr; size_t scr_b = 0; int cap = 0;
                     cudaEvent_t cp = nullptr; bool cp_rec = false;
                     // P100E_FN_LM_FFN_STREAMS=K: K compute slots (own stream, cuBLAS handle, gather / gate / up
                     // / down rows, dequant scratch); expert j's gate | up | down run on slot j % K, its scatter-add stays
                     // on the rank's stream in expert order (same bits)
                     struct slot { float *gx = nullptr, *ga = nullptr, *gb = nullptr, *gd = nullptr; void * scr = nullptr;
                                   cudaStream_t s = nullptr; cublasHandle_t cb = nullptr; cudaEvent_t done = nullptr, fr = nullptr; bool fr_rec = false; };
                     std::vector<slot> sl; };
    std::vector<lmf_buf> lmf_;
    bool lmf_keep_ = false;              // lmf_ allocated at load (opts::prompt_rows), never freed per prompt
    std::vector<float *> lm_act_;        // layer-major activations per rank at load ([lm_act_rows_][HCDIM])
    int lm_act_rows_ = 0;
    std::vector<double> slot_b_;         // plan: bytes of one more slot per adaptive layer per rank
    bool adapt_load_ = true;             // o_.adapt as loaded (set_adapt cannot turn on what the load left off)
    std::shared_ptr<void> warm_snap_;    // warm_snapshot()
    void vram_prealloc();                // load(): the buffers above, the combine scratch
    void c0_alloc();
    bool lm_ffn_active_ = false;   // inside a big-FFN layer-major prompt: prefetch_layer leaves nothing to the CPU share
    bool lmf_alloc(int cap);
    int lmf_cap_for(int rows) const;   // LM_FFN group rows a prompt of `rows` needs at most (0: LM_FFN off)
    void lmf_free();
    static const std::vector<int> & lmf_streams_list();   // P100E_FN_LM_FFN_STREAMS (a comma list cycles per prompt)
    static void lmf_slots_free(lmf_buf & B);
    void lm_mix(int il, int T, const std::vector<int32_t> & tokens, bool prefetch, std::vector<int> & ids, std::vector<float> & wts);
    void lm_ffn(int il, int n, const std::vector<int> & ids, const std::vector<float> & wts, int chunk);
    std::vector<cudaEvent_t> pt_aev_;   // rank 0's attention split points 0..5 (P100E_FN_PROMPT_TIME)
    double pt_attn_[6] = {};
    bool pt_aset_[6] = {};
    int pt_alast_ = 0;
    void pt_attn_mark(rank_state & S, int pt);
    void pt_ffn_mark(int r, int which);
    // P100E_FN_PROF_HC=1: GPU time of each hc_mix kernel on rank 0 (events between them, read after each forward,
    // averages printed at exit): rmsnorm, down matvec, silu_scale, up matvec, mixed, inject dot
    bool prof_hc_ = false;
    std::vector<std::vector<cudaEvent_t>> hc_ev_;
    size_t hc_used_ = 0;
    double hc_sum_[6] = {}; int64_t hc_n_ = 0;
    void hc_prof_flush();
    // P100E_FN_QSA_PROF: phase ids of qp_mark (0 = start of an attention layer's middle part)
    bool qprof_ = false;
    std::vector<std::pair<int, cudaEvent_t>> qp_ev_;
    std::vector<cudaEvent_t> qp_pool_;
    double qp_sum_[16] = {};
    double qp_host_ms_ = 0;
    int64_t qp_fw_ = 0, qp_layers_ = 0;
    void qp_mark(const rank_state & S, int T, int phase);
    void qp_flush();
    int adapt_cap_ = 8;   // P100E_FN_ADAPT_CAP: promotions per rank per adapt step, best gain first (0 = only the per-layer limit; default 8)
    void stage_pos(rank_state & S, int p0, int T, int row0 = 0);   // row0: the rows' place in a batch (forward_batch)
    void stage_embed(rank_state & S, const std::vector<int32_t> & tokens, int p0);
    void rope_rows(rank_state & S, float * x, int T, int H, int D);
    void rope_blocks(rank_state & S, float * kb, int b0, int n);
    std::vector<rank_state> rk_;
    bool dump_ = false;
    std::map<std::string, std::vector<float>> dumped_;
    std::vector<int32_t> hot_count_;
    std::vector<int32_t> rank_order_;   // [L][NEXP] experts best first (expert_split.rank_order), empty if absent
    int since_adapt_ = 0;   // per layer (file)
    // ---- expert ownership between the GPUs (all off by default) ----
    // P100E_FN_OWNER=heat: experts are dealt to the ranks by heat (rank_order_, i.e. the file's expert_split.rank_order
    // or the P100E_FN_PROFILE order) instead of by id parity: a snake deal (0,1,1,0,0,1,...) over the order, so each
    // GPU gets about the same routed-row share among its residents and among its host experts. Non-adaptive layers
    // (P100E_FN_ADAPT=0; every expert must have a hot copy): the hottest experts fill the resident slots of the ranks
    // (snake, a full rank is skipped), the rest are dealt to the host sets. Adaptive layers: the owner of every expert
    // (residents = the owner's best). Off in the two-machine modes and with the remote expert tier.
    bool owner_heat_ = false;
    bool heat_layer(int fil) const { return owner_heat_ && (size_t) (fil + 1) * NEXP_ <= rank_order_.size(); }
    // owner[e] = the rank that holds expert e (resident or host record); res[e] = the rank where it is resident, -1 =
    // host (non-adaptive deal: cap[q] resident slots of rank q). Adaptive (cap empty): owner only, res all -1
    void heat_split(int fil, int R, const std::vector<int> & cap, std::vector<int8_t> & owner, std::vector<int8_t> & res) const;
    // P100E_FN_MISS_BALANCE=1 (two GPUs, decode / verify forwards of <= vr_ rows): after routing (and after the CPU
    // pool's pick), each staged miss goes to the GPU with fewer staged bytes this layer (ties: the owner). Both GPUs
    // can copy either rank's pinned host records (UVA: cudaMallocHost memory is portable). mb_to_[e] = the rank that
    // computes moved expert e this layer (-1 = its owner), mb_from_[e] = its owner; valid for layer mb_il_
    bool mb_on_ = false;
    int mb_il_ = -1;
    std::vector<int8_t> mb_to_, mb_from_;
    void mb_plan(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts);
    // P100E_FN_COMBINE0=1 (decode / verify forwards) or 2 (every forward, test): the FFN's expert rows of rank 1 are
    // copied to rank 0, which combines all of a token's rows in ascending expert id (one combine_rows_k) and adds the
    // shared expert; rank 1 then gets the sum by one copy instead of the two-way allreduce. The FFN output then does
    // not depend on which GPU ran which expert (ownership, miss balancing): the same bits for any placement.
    int combine0_ = 0;
    bool c0_layer_ = false;                                      // this layer's FFN combines on rank 0
    int32_t * c0_rowof_pin_ = nullptr, * c0_rowof_ = nullptr;    // merged [max_t][NEXPU] (pinned host / rank 0 device)
    float * c0_w_pin_ = nullptr, * c0_w_ = nullptr;              // merged row weights [max_t * NEXPU]
    cudaEvent_t c0_ev_ = nullptr;                                // the merged tables' uploads were queued (rank 0)
    bool grouped_layer_ok(int il) const;                         // every rank's expert sets of il have grouped kernels
    void c0_finish(int il, int T);                               // last rank's layer_ffn: merge + combine on rank 0
    void c0_bcast(int T);                                        // instead of the FFN allreduce: rank 0's sum -> rank 1
    // decode / verify stats (P100E_FN_OWNER_STATS=1 or a switch above on): forwards x layers, sum over layers of the
    // larger rank's staged experts, all staged experts, routed rows, resident rows, moved experts
    int64_t os_layers_ = 0, os_max_ = 0, os_sum_ = 0, os_rows_ = 0, os_res_ = 0, mb_moved_ = 0, mb_layers_ = 0, mb_max0_ = 0, mb_max1_ = 0;
    // ---- CPU expert pool (P100E_FN_CPU=1; fn_cpu_pool.h): this layer's non-resident experts are
    // computed in host RAM by the CPU pool while the GPUs run the resident ones; the CPU rows join the GPU's combine
    struct cpu_moe;
    std::unique_ptr<cpu_moe> cpu_;
    double cpu_pf_wait_ms() const;   // P100E_FN_PROMPT_TIME: host wait for the pool in prompt jobs so far
    // ---- remote expert tier: node 1's experts join ffn_grouped's combine like the CPU pool's rows
    struct rexp_moe;
    std::unique_ptr<rexp_moe> rexp_;
    void rexp_connect(int R);                  // constructor, before load(): accept node 1, agree, send its expert set
    void rexp_ready();                         // after load(): wait until node 1 has loaded, report the coverage
    std::vector<char> rexp_resident0(int il, int R) const;   // the experts load_experts() makes resident on any of R ranks (same rules)
    void rexp_begin(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts);   // layer_ffn, rank 0: pick + send
    void rexp_finish(int il, int T);                                                                // layer_ffn, last rank: receive + combine
    bool rexp_held(int il, int e) const;       // node 1 holds expert e of layer il
    bool rexp_covered(int il, int e) const;    // ... or a swap to it is in flight (adapt(): not promoted here)
    void rexp_adapt();                         // adapt(): node 1's set follows this node's routing counts (SWAP)
    void cpu_init();
    void ram_reserve_check(int R);   // ram_guard.h: refuse a load whose host experts would leave less than the reserve
    void cpu_stage_x(rank_state & S, int T);   // route(): rank 0's FFN input rows -> pinned host (D2H on S.s)
    void cpu_begin(int il, int T, const std::vector<int> & ids, const std::vector<float> & wts, const std::vector<expert_groups> & groups);   // layer_ffn, rank 0: pick + submit
    void cpu_finish(int il, int T);                                                                // layer_ffn, last rank: wait + combine
    void cpu_calibrate();                      // P100E_FN_CPU_PREFILL: the pool's seconds per expert and per row
    void cpu_pf_plan(rank_state & S, int il);  // prefetch_layer: the host experts of il the pool takes (cpu_moe::rank::pf_skip)
    void cpu_pf_set(int chunk, int rows, int jobs);
    bool cpu_pf_layer(int il) const;           // some rank's arena holds il with experts left to the pool   // forward_n / prefill_layer_major: what the next arena fills serve
    void ffn_by_e(rank_state & S, int il, int T, const std::vector<int> & ids, const std::vector<float> & wts,
                  std::map<int, std::vector<std::pair<int, float>>> & by_e);   // (token, weight) per expert (+ P100E_FN_TAIL_SKIP)
    void ffn_shared(rank_state & S, int r, int il, const float * cur, float * out, int T);   // rank 0: + shared expert
    void ffn_shared_pre(rank_state & S, int il, const float * cur, int T);   // rank 0, remote tier: its matvecs early
    void ffn_shared_post(rank_state & S, int il, float * out, int T);        // ... and its add after the combine
    // ---- hybrid pipeline ----
    int lb_ = 0, le_ = 0;                       // trunk layers of this node [lb_, le_) (one process: [0, L_))
    int pipe_k_ = 0;                            // the agreed split (pipe mode)
    std::unique_ptr<net_transport> pnet_;
    char * pipe_h_ = nullptr;                   // pinned staging: [hdr][max_t][HC*E] f32 rows / a command
    size_t pipe_cap_ = 0;
    uint64_t pipe_step_ = 0;
    bool quit_sent_ = false;
    std::vector<int> slots_;                    // resolved resident slots per local rank (adaptive files)
    std::vector<double> plan_tot_, plan_free_;  // one process: the byte plan's total / free VRAM per rank (load() reports the real use)
    bool has_head() const { return le_ == L_; }                 // output head + draft block on this node
    bool has_embed() const { return lb_ == 0; }                 // token embedding on this node
    bool owns(int il) const { return (il >= lb_ && il < le_) || (il == mtp_il_ && has_head()); }
    int mtp_file_il_ = -1;                      // the draft block's blk index in the file (debug layer limit + MTP)
    int file_layer(int il) const { return il == mtp_il_ && mtp_file_il_ >= 0 ? mtp_file_il_ : il; }
    void pipe_init(const std::vector<int> & devices);           // connect, agree, plan, layer range (before load)
    void pipe_cmd(int op, const std::vector<int32_t> & tokens); // driver: one command (+ the pending rollback / reset)
    void pipe_recv_rows(int T);                                 // driver: node 0's residual rows -> S.res of every rank
    void pipe_send_rows(int T);                                 // worker: rank 0's S.res rows -> node 1
    void local_rollback(int T, int n_keep);
    void local_reset();
    // ---- batched forwards (docs/FN_MULTICHAT.md pieces 4 + 6) ----
    // bat_: inside forward_batch / mtp_batch (segment graphs off; dec() true: the decode-type choices of a verify batch for
    // any row count); slab_: gemm_pk runs T > 8 rows as 8-row GEMV slabs (cleared around per-sequence calls that must
    // keep their solo shapes, e.g. the draft block's eh_proj); brow0_: the current sequence's first row in the batch
    // (layer_attn's middle part, rope_rows); bs_: the batch's sequences
    bool bat_ = false, slab_ = false, bany_mm_ = false;
    int brow0_ = 0, bmaxT_ = 0, snap_shared_cap_ = 0;
    struct brow { int slot = 0, row0 = 0, T = 0; };
    std::vector<brow> bs_;
    bool dec(int T) const { return T <= vr_ || bat_; }
    // P100E_FN_MC_EXACT=1: batch rows bit-equal to solo (all GEMVs in 8-row slabs); default 0 = fold GEMM over all rows
    static bool mc_exact() { static const bool v = getenv("P100E_FN_MC_EXACT") && atoi(getenv("P100E_FN_MC_EXACT")) != 0; return v; }
    void run_layer_batch(int il, int T, const std::vector<int32_t> & tokens, std::vector<int> & ids, std::vector<float> & wts);
    void ple_batch(rank_state & S, int il, const std::vector<int32_t> & tokens);
    void attn_batch(rank_state & S, int il, int T);
    void attn_batch_part1(rank_state & S, int il, int T);
    void attn_batch_part2(rank_state & S, int il);
    void gdn_core(rank_state & S, int il, int T, int r0, void * qbuf = nullptr);   // layer_gdn's middle (conv + recurrence + gated norm) on rows r0..
    void gdn_core_batch(rank_state & S, int il, int T, void * qbuf = nullptr);     // fast::gdn_layer_multi over all sequences in bs_ (graph-capturable)
    void stage_gdn_desc();                                  // stage per-rank gdn_multi descriptor + pointer tables before layer 0
    void batch_alloc();                          // rank 0's batch argmax / probability buffers (bam_*), seq_alloc_extra
    float * bam_pm_ = nullptr, * bam_p_ = nullptr, * bam_ph_ = nullptr; int32_t * bam_pi_ = nullptr, * bam_out_ = nullptr, * bam_h_ = nullptr;
    void seq_alloc_extra();                     // opts::n_seq > 1: slots 1.. of every rank (piece 2, test only)
    void seq_dev_free(fn_seq_dev & D);          // the destructor: an extra slot's device / pinned buffers
    int kblk_init_blocks() const;               // initial kblk block capacity for extra slots (P100E_FN_MC_KBLK_STEP, default 16384 cells)
    void ensure_kblk(rank_state & S, int slot, int need_blocks);   // grow extra slot's kblk in 16K-cell steps on demand
    void shrink_kblk(rank_state & S, int slot);                    // shrink extra slot's kblk back to initial step on reset
    static double host_free_bytes();                            // available RAM (P100E_FN_HOST_FREE_MB overrides)
    static std::vector<double> gpu_free_per_rank(const std::vector<int> & devices);   // free VRAM (P100E_FN_GPU_FREE_MB caps)
};

} // namespace p100e
