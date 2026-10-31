// p100e-server options that llama-server's argument parser does not know (--p100e-* flags, server_main.cpp)
#pragma once

#include <string>
#include <vector>

struct p100e_server_opts {
    bool np_explicit = false;          // -np / --parallel was given (else engine-specific default slot count)
    std::vector<int> devices{0, 1};   // --p100e-devices 0,1
    std::vector<double> split;        // --p100e-split a,b,..: relative tensor-parallel share per GPU (empty: equal /
                                      //   P100E_SPLIT; tp_model::opts::split)
    bool mtp_explicit = false;
    int mtp_k = 3;                    // --p100e-mtp K (0: off; max drafts per step)
    float mtp_tau = 0.5f;             // --p100e-mtp-tau t (adaptive draft length; 0: always K)
    std::string kv_type;              // --p100e-kv f16|q8_0|q4_0 (default: -ctk when not f16, else q8_0)
    std::string engine;               // --p100e-engine tp|fn (default: fn for general.architecture qwen4exp, else tp)
    int fn_hot = 72;                  // --p100e-fn-hot N: Flash-Next GPU-resident experts per layer per GPU
    int fn_max_t = 512;               // --p100e-fn-max-t N: Flash-Next prefill chunk rows (0: -ub)
    int fn_lookup_max = 0;            // --p100e-fn-lookup-max N: Flash-Next prompt-lookup drafts per step (0: off)
    std::vector<std::string> fn_pipe_nodes;   // --p100e-fn-pipe-nodes host:port,host:port (this server = node 1)
    int fn_pipe_layers = -1;                  // --p100e-fn-pipe-layers k|auto
    std::vector<int> fn_slots;                // --p100e-fn-slots a,b|auto: resident experts per layer per GPU (auto: fill)
    std::string fn_rexp_listen;               // --p100e-fn-rexp-listen host:port (this server = node 0)
    int fn_rexp_max_t = -1;                   // --p100e-fn-rexp-max-t N: forwards of at most N rows use node 1
    int fn_rexp_connect_s = -1;               // --p100e-fn-rexp-connect-s S: how long to wait for node 1
    bool fn_rexp_sum = false;                 // --p100e-fn-rexp-sum: per-row sums back (not bit-equal)
    bool no_engine = false;           // --p100e-no-engine: text endpoints only (tokenizer / templates), no GPU
    bool print_ids = false;           // --p100e-print-ids: log the prompt + generated token ids of every task
    bool greedy_gpu = true;           // --p100e-no-greedy-gpu: always copy logits (host argmax) even for greedy
    bool refcheck = false;            // --p100e-refcheck: rerun every greedy task as plain greedy decoding, compare ids
                                      //   (debug only: runs synchronously in release() and blocks the loop)
    std::string selftest;             // --p100e-selftest [builtin|file.json]: serve a scripted request set, then exit
    std::string parse_test;           // --p100e-parse-test cases.json: parser goldens (no engine), then exit
    int vision_device = -1;           // --p100e-vision-device N: image encoder GPU (-1: the last engine device)
    bool no_remote_images = false;    // --p100e-no-remote-images: refuse http(s) image / media URLs (the server would
                                      //   fetch them: SSRF from the LAN); data: URIs still work. Default off
    int max_requests = 0;             // --p100e-max-requests N: exit after N completed completion tasks (0: never)
    int mtp_multi = -1;               // --p100e-mtp-multi K: max drafts per slot while several slots are busy (-1: no cap)
    int draft_rows = 4;               // --p100e-draft-rows N: several slots generating: rows per step max(slots, N), drafts
                                      //   shared (sched::draft_rows; 0: no budget, k per slot + 8-row cap)
    bool cache = true;                // --p100e-cache 0|1: prompt cache (idle sequences + checkpoints reused by prefix)
    int cache_resident = 4;           // --p100e-cache-resident N: idle cache entries kept on the GPU (state slots)
    size_t host_budget_mb = 20480;    // --p100e-host-budget-mb N: pinned host RAM for offloaded entries + checkpoints
    size_t ckpt_budget_mb = 8192;     // --p100e-ckpt-budget-mb N: of which checkpoints at most
    long long fn_conv_cache_mb = -1;  // --p100e-fn-conv-cache-mib N: fn conversation cache budget (-1 auto, 0 off)
    int fn_conv_cache_n = 0;          // --p100e-fn-conv-cache-n N: fn conversations kept, the active one included (0: 4)
    int ckpt_tail = 2;                // --p100e-ckpt-tail N: checkpoints at the last N message starts of a prompt (the flag
                                      //   exports env P100E_CKPT_TAIL, which engine_tp reads; 2 saves ~0.35-0.5s/prompt)
    int disk_pf_tps = 400;            // --p100e-disk-pf-tps N: prefill rows/s the disk tier assumes when it decides whether a
                                      //   read-back beats re-reading the rows (exports env P100E_DISK_PF_TPS)
    std::string cache_dir;            // --p100e-cache-dir DIR: disk tier of the prompt cache (spill instead of drop,
                                      //   survives restarts); empty = off
    size_t cache_disk_mb = 65536;     // --p100e-cache-disk-mb N: its size cap (LRU files deleted past it)
    long long pool_tokens = 0;
    long long margin_mb = -1;         // --p100e-margin-mb N: VRAM per GPU the KV pool leaves free (-1: tp_model's 512)
    // --p100e-decode-share x (env P100E_DECODE_SHARE overrides): while a slot prefills and others generate, the
    //   generating slots get this share of the wall time (after a prompt chunk of t s, decode steps for t*x/(1-x) s
    //   before the next chunk; sched::decode_share). 0 = one decode step per chunk. Clamped to [0, 0.95].
    double decode_share = 0.5;        // --p100e-pool-tokens N: KV pool positions (0: all free VRAM after the reserves)
    // twochat (server/prompt_pick.h; env P100E_ADAPT_CHUNK, _ADAPT_CHUNK_ROWS, _CHUNK_RECENT_S, P100E_SHORT_BYPASS, _ROWS, _MAX
    // override; P100E_TWOCHAT_FILE = live-tuning file)
    bool adapt_chunk = true;          // --p100e-adapt-chunk 0|1: smaller prompt calls while another slot is busy
    int chunk_rows = 512;             // --p100e-chunk-rows N: rows of such a call (rounded down to a multiple of -ub, min -ub)
    double chunk_recent_s = 0.0;      // --p100e-chunk-recent-s S: keep the small calls S seconds after two slots were last busy
    bool short_bypass = true;         // --p100e-short-bypass 0|1: a short waiting prompt skips the owed decode time
    int bypass_rows = 2048;           // --p100e-bypass-rows N: "short" = at most N rows left
    int bypass_max = 4;               // --p100e-bypass-max N: consecutive bypass chunks before the debt rule applies again
};

// set by main() before server_context::load_model()
extern p100e_server_opts g_p100e_opts;
