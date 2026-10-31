// Inkling 2 Mini (GGUF arch inkling2 / inkling2_loop) on one GPU: the p100e port
//. Correctness build. layer_limit > 0: embedding + the first
// layer_limit physical layers, no loop, no head. layer_limit <= 0: the whole model, i.e. prelude 0..5, the
// 3-pass loop over the core 6..17 (36 visits, own KV and conv state per cache slot, loop messages + controllers), coda
// 18..23 and the output head (logits of the last token). Every op can be dumped (raw f32, llama eval-callback layout,
// named by llama's cache slot) for the gate against llama.cpp b12600 on CPU. Reference: llama.cpp b12600
// src/models/inkling2.cpp + inkling2-loop.cpp. Expert weights may live in mapped pinned host memory (expert_host) so the
// 19 GB model runs on an 8 GB card (slow: experts are read over PCIe).
#pragma once

#include "gguf.h"
#include "fast/matvec.cuh"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace p100e {

struct ink_hparams {
    int n_layer = 0;            // physical layers in the file (24)
    int n_embd = 2304, n_head = 24, n_head_kv = 8, head_dim = 128;
    int n_expert = 128, n_expert_used = 8, n_ff_exp = 1152;
    int n_vocab = 0;            // padded rows of token_embd
    int n_rel = 16, rel_extent = 1024, n_swa = 1024, n_conv = 4, block_size = 6;
    float eps = 1e-6f, qk_clip = 22.627417f, rel_clip = 8.0f, log_floor = 8192.0f, log_alpha = 0.1f;
    float situ_beta = 4.0f, situ_lin = 25.0f, w_scale = 8.0f;
    std::vector<bool> is_swa;
    // loop (inkling2_loop): core [loop_start, loop_end) runs n_pass times; slots n_layer.. hold passes 1..n_pass-1
    int loop_start = 0, loop_end = 0, n_pass = 1, gate_rank = 0;
    int n_vocab_unpadded = 0;   // logits beyond this are vocabulary padding
    float softcap = 0.0f;
    int n_slot() const { return n_layer + (n_pass - 1) * (loop_end - loop_start); }
};

// loop controller weights of one core layer: q, k, v, ffn
struct ink_loop_layer {
    float * msg_query = nullptr;   // [4][2304]
    fast::packed_weight down[4], gain[4], forget[4];   // 4608 -> rank, rank -> 2304
};

// per cache slot (visit) state
struct ink_slot {
    float *kc = nullptr, *vc = nullptr;   // [rows][1024]: position j in row j % rows
    int rows = 0;                         // SWA visits: ring of min(n_ctx, n_swa + 8); global visits: n_ctx
    float *conv_state = nullptr;          // [6656][3], channels K | V | attn_out | ffn_out
};

struct ink_layer {
    bool swa = true;
    fast::packed_weight wq, wk, wv, wo, wgate, wrel, sink, kconv_proj, vconv_proj, router;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr, *ffn_norm = nullptr;
    float *q_clip = nullptr, *rel_clip = nullptr, *rel_bias = nullptr;   // [24][128], [24][16], [extent][16]
    float *k_conv = nullptr, *v_conv = nullptr, *post_conv = nullptr, *ffn_post_conv = nullptr;   // [C][4]
    float *attn_res_q = nullptr; int n_attn_q = 0;   // [n_attn_q][2304] (null on layer 0)
    float *ffn_res_q = nullptr, *exp_b = nullptr;
    std::vector<fast::packed_weight> gate_up, down;   // per expert
    void *gate_up_raw = nullptr, *down_raw = nullptr;   // device (or mapped host) pointers to the raw tensors
    void *gate_up_raw1 = nullptr, *down_raw1 = nullptr; // 2-GPU split: GPU 1's half, biased by -split experts
    bool gu_perm = false;                               // gate_up in the q5kp layout (gmv_q5kp_k)
    void *gate_up_old = nullptr;                        // INK_GU_CHECK: the raw layout (1 GPU only)
    bool dn_perm = false;                               // down qh words in q51_perm_qh order (gmv_q512_k)
    void *down_old = nullptr, *down_old1 = nullptr;     // INK_OP_CHECK with dn_perm: the raw down layout (as raw / raw1)
    size_t gu_eb = 0, dn_eb = 0;                          // bytes per expert
    ink_loop_layer * loop = nullptr;   // core layers of a loop model
};

class ink_model {
public:
    // layer_limit <= 0: the whole model with the loop and the head. expert_host: 1 = experts in mapped pinned host memory,
    // 0 = on the device, -1 = host when the device does not have room.
    // n_gpu 2: experts split by id over GPUs 0 and 1, everything else on GPU 0.
    ink_model(const std::string & path, int layer_limit, int n_ctx, int max_t, int expert_host = -1, int n_gpu = 1);
    ~ink_model();

    // run tokens at positions pos0.. ; returns the last visit's output [T][2304] on host. With the head loaded, logits()
    // then holds the last token's n_vocab_unpadded logits (softcapped).
    // embd (optional, host [T][n_embd]): input embedding rows instead of token ids (image rows from src/ink_vision.h); they
    // skip tok_norm like llama's raw-embedding ubatches. tokens.size() then only gives T.
    std::vector<float> forward(const std::vector<int32_t> & tokens, int pos0, const float * embd = nullptr, bool copy_out = true);
    const std::vector<float> & logits() const { return logits_; }
    bool has_head() const { return head_.data != nullptr; }

    // sequence state between forward() calls (p100e-ink-server): every visit's conv_state, and the attention KV rows.
    // Global visits keep position j in row j, so their rows below a cut point are never overwritten by later tokens and
    // need no copy; SWA ring visits (rows < n_ctx) reuse rows, so a snapshot copies the whole ring.
    // reset_state(): zero the conv states (required before a new sequence starts at position 0; KV rows are written
    //   before they are read, so they need no reset).
    // save_state(): host copy (synchronous) of what a later load_state() needs to continue at the position the model
    //   was at when it was taken; load_state() puts it back (the caller then runs forward() from that position).
    void reset_state();
    size_t state_floats() const;
    void save_state_to(float * dst) const;
    void load_state_from(const float * src);
    void save_state(std::vector<float> & out) const;
    void load_state(const std::vector<float> & in);
    // global visits' KV rows [a, b) <-> host (the server's conversation store). Host block for global visit
    // g (slot order) K is at host + (2g) * ld * KD, V at host + (2g + 1) * ld * KD; row r at (r - row0) * KD inside it.
    // global_rows_floats(ld) = floats of a host buffer for ld rows. Synchronous.
    size_t global_rows_floats(int ld) const;
    void global_rows_copy(int a, int b, float * host, int row0, int ld, bool to_host);

    // dump hook: name, device pointer, ggml ne[4] (ne0 fastest). Set before forward(); null = no dumps.
    std::function<void(const std::string &, const float *, const int64_t *)> dump;
    // MTP taps (src/ink_mtp.h): (cache slot, residual stream, T) at each visit start, (-1, final-norm output, T) at the head
    std::function<void(int, const float *, int)> tap;
    friend class ink_mtp;
    friend class ink_spec;

    // MTP verify hooks (src/ink_spec.h). all_logits: forward() with T <= LOGITS_ROWS keeps every row's logits on the
    // device (logits() is still the last row); logits_row(t) copies row t of the last forward (n_vocab_unpadded floats).
    // conv_tap(slot, part, x, C, T): the input rows [T][C] of a visit's short conv (part 0 K, 1 V, 2 attn_out,
    // 3 ffn_out) just before the conv updates conv_state, on the unfused paths (every T > 1 forward; a T = 1 forward
    // calls it for some parts only, so a rollback needs T > 1).
    static constexpr int LOGITS_ROWS = 8;
    bool all_logits = false;
    void logits_row(int t, float * dst) const;
    std::function<void(int, int, const float *, int, int)> conv_tap;

    const ink_hparams & hp() const { return hp_; }
    int n_layers_loaded() const { return (int) L_.size(); }

private:
    void load_layer(int il, ink_layer & l);
    float * upload_f32(const std::string & name, int64_t expect = -1);
    fast::packed_weight upload_mat(const std::string & name, int64_t n_in, int64_t n_out);
    void mv(const fast::packed_weight & w, const float * x, float * y, int T);
    bool mv_gemm(const fast::packed_weight & w, const float * x, float * y, int T);
    float * dg_part_ = nullptr; size_t dg_part_n_ = 0;   // dgemm_k split-K partials (floats)
    void dmp(const char * name, int il, int idx, const float * d, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1);
    void dmp_norm(int il, int idx, const float * x, int T);   // llama's "norm" = rms_norm before the gamma multiply
    void body(int T, int pos0);   // layers + head on the device (graph-capturable for T = 1)
    void visit(int slot, int ip, int T, int pos0, const float * msgs);   // one layer visit on cur_ (msgs [4][T][E] or null)
    void control(const float * x, const float * m, int ctrl, const ink_loop_layer & lp, float * out, int T);
    void mix(const std::vector<const float *> & states, const float * query, int nq, float * out, int T);

    gguf_file g_;
    ink_hparams hp_;
    std::vector<ink_layer> L_;
    std::vector<ink_loop_layer> LL_;
    std::vector<ink_slot> S_;
    fast::packed_weight head_;
    float *out_norm_ = nullptr, *out_res_q_ = nullptr, *hl_ = nullptr, *head_x_ = nullptr;
    std::vector<float> logits_;
    int last_rows_ = 0;   // logits rows of the last forward (all_logits)
    bool expert_host_ = false;
    bool grouped_ = false;      // device-side expert dispatch (env INK_MOE_OLD=1: the host loop)
    bool graph_on_ = true, capturing_ = false;   // decode graph (INK_GRAPH=0: eager)
    cudaGraphExec_t graph_exec_ = nullptr;
    int32_t * grp_ = nullptr;   // group_k output: unique experts and their (token, k) pairs
    // 2-GPU split (ngpu_ 2): GPU 1 stream, events of the per-layer exchange, GPU 1 MoE buffers, dnr_ on GPU 0
    int ngpu_ = 1, split_ = 0;
    bool gu_perm_ = false, gu_check_ = false;
    void * gu_chk_[2] = {};
public:
    long gu_checks_ = 0, gu_mismatch_ = 0;   // INK_GU_CHECK counters
private:
    cudaStream_t s1_ = nullptr;
    cudaEvent_t ev0_ = nullptr, ev1_ = nullptr;
    float *h1_ = nullptr, *gu1_ = nullptr, *act1_ = nullptr, *dn1_ = nullptr, *dnr_ = nullptr;
    int32_t *sel1_ = nullptr, *grp1_ = nullptr;
public:
    bool router_check_ = false; long router_checks_ = 0, router_mismatch_ = 0;   // INK_ROUTER_CHECK debug counters
private:
    std::vector<void *> host_allocs_;
    int n_ctx_ = 0, max_t_ = 0;
    cudaStream_t s_ = nullptr;
    void * mv_scratch_ = nullptr;
    std::vector<void *> allocs_;
    const gguf_tensor * tok_embd_ = nullptr;
    float * tok_norm_ = nullptr;
    // activations [max_t][...]
    float *x_ = nullptr, *cur_ = nullptr, *inp_[3] = {}, *mixed_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr,
          *r_ = nullptr, *sk_ = nullptr, *kdyn_ = nullptr, *vdyn_ = nullptr, *att_ = nullptr, *gate_ = nullptr,
          *o_ = nullptr, *ffn_in_ = nullptr, *h_ = nullptr, *logit_ = nullptr, *wsel_ = nullptr, *gu_ = nullptr,
          *act_ = nullptr, *dn_ = nullptr, *moe_ = nullptr, *probs_ = nullptr, *ctl_in_[3] = {}, *msg_ = nullptr,
          *cat_ = nullptr, *hd_ = nullptr, *cg_ = nullptr, *cf_ = nullptr, *prelude_ = nullptr, *bank_out_ = nullptr,
          *ffn_ctl_ = nullptr, *tmp_ = nullptr;
    int32_t *pos_ = nullptr, *sel_ = nullptr;
    std::vector<float *> blocks_;   // block residual stream starts, [max_t][2304] each
    std::vector<float *> bank_;     // the previous pass's blocks after the first core block (copies)
    int n_blocks_ = 0, n_bank_ = 0;
    void pmark(int id);   // INK_PROF section marks
    double prof_[11] = {}, prof_t_ = 0; int prof_last_ = -1;
    cudaEvent_t pev_[2] = {}; double prof_gu_ = 0; long prof_gun_ = 0;
    // kernels (INK_Q8X=0 etc. switch one off); INK_OP_CHECK=1 compares each against the unfused kernel (debug, syncs)
    bool q8x_ = true; int q8x_geo_ = 0;
    bool mix2_ = true, attn2_ = true, ctl2_ = true;
    bool ex1_ = true;   // T = 1 expert kernels gmv_q5k1_k / gmv_q511_k (INK_EX1=0: gmv_q5kp_k / gmv_q51_k)
    // INK_GU2=0 -> gmv_q5k1_k + situ_k instead of gmv_q5k2_k (gate+up rows per warp, SITU fused);
    // INK_DN2=0 -> raw down layout and gmv_q511_k instead of the qh-permuted layout and gmv_q512_k
    bool gu2_ = true, dn2_ = true;
    bool gu2_xg_ = true; int gu2_minb_ = 4;   // gmv_q5k2_k variants (INK_GU2_XG=0: x staged in shared memory; INK_GU2_MINB=1)
    int dn2_rw_ = 2;   // gmv_q512_k rows per warp (INK_DN2_RW = 1, 2, 4)
    bool gu2_situ_ = true;   // INK_GU2_SITU=0: gmv_q5k2_k without the fused SITU (situ_k launched)
    // T = 1 fusions (INK_CTLF / INK_POSTF / INK_RESF / INK_TAILF = 0 switch one off): control in 2 launches,
    // conv/clip/rms after the projections in 1, post_conv + residual in 1, combine + ffn_post_conv + residual in 1
    bool ctlf_ = true, postf_ = true, resf_ = true, tailf_ = true;
    float * hd3_ = nullptr;   // control_n's down outputs [3][gate_rank]
    bool control_n(const float * const * x, const float * const * m, int ctrl0, const ink_loop_layer & lp, float * const * out, int nc,
                   int T = 1);
    bool rms3f_ = true, rtrf_ = true;   // INK_RMS3=0: three rmsnorm launches; INK_RTRF=0: rmsnorm + router matvec + router_w_k
    int rtr_nwb_ = 4;                  // rtr_k warps per block (INK_RTR_NWB = 1, 2, 4, 8)
    unsigned * ticket_ = nullptr;
    bool postsink_ = true;             // INK_POSTSINK=0: the sink matvec in its own launch instead of post_k blocks
    bool rgrpf_ = true;                // INK_RGRP=0: group2_k launches and two exchange copies instead of rtr_k's groups
    float * xb_ = nullptr, * xb1_ = nullptr;   // T = 1 exchange buffer [E h][K ids][GPU 1 groups] on GPU 0 / GPU 1      // rtr_k's last-block ticket (back to 0 after every launch)
    bool op_old_ = false;   // INK_OP_CHECK: running the unfused path of a fused op as the reference
    float * ock_ = nullptr; float * ock(size_t off, size_t n);
    void op_cmp_rows(int id, const float * a, const float * b, int rowlen, const int32_t * sel, int npair, int lo, int hi,
                     cudaStream_t ss);
    float * mixsc_ = nullptr, * mixri_ = nullptr;   // mixa_k -> mixb_k: dots [max_t][4][24], rms inverses [max_t][24]
    float * chk_ = nullptr; size_t chk_n_ = 0;
    float * chk_buf(size_t n);
    void op_cmp(int id, const float * a, const float * b, size_t n, cudaStream_t ss);
    bool mv_q8x(const fast::packed_weight & w, const float * x, float * y);
    bool mv_q8x_multi(const fast::packed_weight * const * ws, const float * const * xs, float * const * ys, int n);
    bool grp2_ = true;   // group2_k (INK_GRP2=0: group_k)
    void group(cudaStream_t ss, const int32_t * sel, int npair, int32_t * grp, int lo, int hi);
    bool q8f_ = true;   // T = 1: wq, wk, wv, wrel, wgate in one q8x launch (INK_Q8F=0: one launch each)
    float * kraw_ = nullptr, * vraw_ = nullptr;   // the fused launch's K / V projections (o_ is reused otherwise)
    // long context (inkling2-longctx): a batch reaching past lc_thr_ positions runs in long mode (split-K decode for
    // T <= LC_TSPLIT, tiled prefill otherwise; own decode graph graph_long_); below it the kernels and graph
    // run unchanged (INK_LC_THR, default 1024, <= the SWA ring and the 12K shared-memory limit of attn2_k)
    static constexpr int LC_TSPLIT = 8;
    int lc_thr_ = 1024, g_swa_ = 8, g_glob_ = 32;   // split-K blocks per KV head (INK_LC_G sets g_glob_)
    bool lmode_ = false;
    cudaGraphExec_t graph_long_ = nullptr;
    float * part_ = nullptr;   // split-K partials [LC_TSPLIT][H][max G][130]
    int * cnt_ = nullptr;      // split-K merge tickets [LC_TSPLIT][Hkv] (zero between launches)
public:
    size_t kv_bytes_ = 0;      // all slots' K + V
    long lc_checks_ = 0; double lc_maxerr_ = 0;   // INK_OP_CHECK: long-mode attention vs attn_k, max |diff| / max |ref|
    // 0 q8x, 1 mix, 2 attn, 3 ctl_cat, 4 gate_up T1, 5 down T1, 6 group, 7 fused situ (act rows), 8.. fusions
    static constexpr int N_OPCHK = 26;
    bool op_check_ = false; long op_checks_[N_OPCHK] = {}, op_mismatch_[N_OPCHK] = {};
    bool prof_on_ = false;
    void prof_print() const;
    // prefill experts: T > 8 batches run the batched GEMM path (INK_PF_OLD=1 or false here: the 8-token grouped chunks)
    bool pf_ = true;
    bool pfd_ = true;     // dense projections as dgemm_k too (INK_PF_DENSE=0: off)
    int pf_min_t_ = 24;   // batches of at least this many rows (> GMAX) take the batched paths (INK_PF_MIN)
    // logits of every row of a final-norm output on the device (the tap at slot -1), rows of n_vocab_unpadded
    void head_rows(const float * hdev, int T, std::vector<float> & out);
private:
    int pf_maxt_ = 0;
    FILE * sel_f_ = nullptr;                       // INK_SEL_LOG: per visit slot, pos0, T, T x K expert ids (int32)
public:
    // the T = 2..8 verify path (INK_VT=0: off, the unfused T > 1 launches). vt_cur_: this
    // forward takes it. Its own decode graphs per (mode, T) (INK_VT_GRAPH=0: eager). conv_win_: rollback window of the
    // conv inputs, [slot][8][2 KD + 2 E] (part K | V | attn_out | ffn_out at 0, 8 KD, 16 KD, 16 KD + 8 E; row t at t * C),
    // written by the fused T > 1 kernels when set (src/ink_spec.h)
    bool vt_ = true, vt_graph_ = true, vt_cur_ = false;
    int vt_rw_ = 1, vt_tc_ = 2, vt_pb_ = 1, vt_dpb_ = 1, vt_drw_ = 2, vt_nr_ = 0, vt_gy_ = 8, vt_gminb_ = 3;   // INK_VT_RW / _TC / _PB / _DPB / _DRW / _NR / _GY / _GMINB kernel geometry
    float * conv_win_ = nullptr;
    bool vt_hyb_ = false;   // INK_VT_HYB=1: single-pair experts at 1 pair per block, multi-pair experts at 2
private:
    cudaGraphExec_t graphT_[2][9][2] = {};   // [long mode][T][all_logits]
    bool mv_q8xT(const fast::packed_weight * const * ws, const float * const * xs, float * const * ys, int n, int T);
    int32_t * pft_ = nullptr, * pft1_ = nullptr;   // pf_route_k tile tables (GPU 0 / GPU 1)
    float * wsel1_ = nullptr;                      // 2-GPU prefill: the routing weights on GPU 1 (pcomb_k)
public:
};

} // namespace p100e
