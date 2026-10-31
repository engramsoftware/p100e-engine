# Flags and environment variables

This page lists every command-line flag and environment variable of `p100e-server` and `p100e-run`. It was written from the source code.

How to read it:

- "Default" is the value used when you do not set the option.
- Switches written as `0|1` are read as numbers: `0` means off, anything else means on.
- Environment variables are read at start-up unless the table says otherwise. In PowerShell use `$env:NAME = "value"`. In `cmd` use `set NAME=value`.
- Most `P100E_*` variables are tuning or debug switches. You normally do not need them. Part 3 groups them so you can find the ones that matter.

Contents:

1. [p100e-server flags](#1-p100e-server-flags)
2. [p100e-run flags](#2-p100e-run-flags)
3. [Environment variables](#3-environment-variables)
4. [Exit codes](#4-exit-codes)
5. [Not confirmed](#5-not-confirmed)

---

## 1. p100e-server flags

`p100e-server` first removes every flag that starts with `--p100e-`. The rest of the command line goes to the llama-server argument parser. So all usual llama-server flags keep working. An unknown `--p100e-*` flag stops the program with `error: unknown p100e flag <name>`. A flag that needs a value but has none stops with `error: <flag> needs a value`.

### 1.1 Standard llama-server flags that matter

| flag | default | meaning |
|---|---|---|
| `-m <file>` | none, required | Model GGUF file. |
| `--host <addr>` | llama-server default (`127.0.0.1`) | Address to listen on. Use `0.0.0.0` to accept other machines. |
| `--port <n>` | llama-server default (`8080`) | Port to listen on. |
| `-c <n>` | llama-server default | Total context in tokens, shared by all slots. Per-slot limit is `-c / -np`. |
| `-np <n>`, `--parallel <n>` | **3** | Number of slots (chats at once). If you do not give `-np`, p100e uses 3 (not the llama.cpp default). |
| `-ub <n>`, `-b <n>` | llama-server default | Largest chunk of prompt tokens in one forward pass. A smaller value leaves more VRAM for the KV pool. |
| `--jinja` | off | Use the model's Jinja chat template. Needed for tools and reasoning. |
| `--chat-template-file <file>` | model's template | Use this chat template file. |
| `--alias <name>` | model file name | Model name reported by the API. |
| `-ctk <type>` | none | KV type. If `--p100e-kv` is not given, `q8_0` or `q4_0` here is used. Anything else gives `q8_0`. |
| `--mmproj <file>` | none | Vision projector GGUF. Turns on image input. |
| `--image-min-tokens <n>` | 1024 | Fewest tokens per image. Also the size used for `detail: "low"`. |
| `--image-max-tokens <n>` | 2048 | Largest tokens per image for `detail` `high`, `auto` or unset. |
| `--no-mmproj-offload` | off | Run the image encoder on the CPU. |
| `--log-file <file>`, `--log-timestamps`, `--log-prefix` | off | Server log options. |

Flags for llama.cpp backends (`--split-mode`, `-ngl`, `--flash-attn`, `--spec-*`, `--cache-type-v`, and similar) are accepted and ignored. The engine is set up by the `--p100e-*` flags below. The server also forces `sleep_idle_seconds` off, because the weights stay in VRAM.

### 1.2 `--p100e-*` flags

| flag | default | meaning | example |
|---|---|---|---|
| `--p100e-devices a,b,..` | `0,1` | GPU indices to use for tensor parallel. Give 1 to 4 indices. 2 and 4 split the 27B evenly; 3 gets uneven shares of whole heads and 256-row blocks (printed at load). With 3 or 4 GPUs the native vision encoder uses the first two. | `--p100e-devices 0` |
| `--p100e-split a,b,..` | equal | Relative share of each `--p100e-devices` GPU, for GPUs of different size or speed. One positive weight per GPU. A split that leaves a GPU with no KV head, head group or block is refused at load. Overrides `P100E_SPLIT`. | `--p100e-split 2,1,1` |
| `--p100e-kv f16\|q8_0\|q4_0` | `q8_0` (or `-ctk` when that is `q8_0`/`q4_0`) | KV cache type. `q8_0` costs about 17 KiB per token per GPU. `q4_0` is smaller. `f16` is the most exact. | `--p100e-kv q4_0` |
| `--p100e-mtp K` | 7 for local fn, 3 otherwise | Maximum drafts per step. Set to zero to disable. The local fn engine accepts up to seven with MTP or DFlash2. | `--p100e-mtp 2` |
| `--p100e-mtp-tau t` | `0.5` | Adaptive draft length. A draft is checked only while the product of the draft head's probabilities is at least `t`. `0` always drafts the full `K`. | `--p100e-mtp-tau 0.7` |
| `--p100e-no-remote-images` | off | Refuse http(s) `image_url` / `input_audio` / `input_video` URLs with a 400 error (no server-side downloads); `data:` URIs still work. For servers reachable from untrusted pages or hosts. | `--p100e-no-remote-images` |
| `--p100e-mtp-multi K` | `-1` (no cap) | Maximum drafts per slot while several slots are busy. `0` stops drafting while more than one chat runs. | `--p100e-mtp-multi 0` |
| `--p100e-draft-rows N` | `4` | When several slots generate, the rows per step are `max(slots, N)` and the drafts are shared. `0` removes the row budget. | `--p100e-draft-rows 6` |
| `--p100e-decode-share x` | `0.5` | While one slot reads a prompt and others generate, the generating slots get this share of the wall time. `0` gives one decode step per prompt chunk. Clamped to 0..0.95. Env `P100E_DECODE_SHARE` overrides it. | `--p100e-decode-share 0.7` |
| `--p100e-adapt-chunk 0\|1` | `1` | Two chats: while another slot generates or has a prompt waiting, a prompt call is `--p100e-chunk-rows` rows instead of the full call (`P100E_PF_GEMM_ROWS`, 2048). A lone reader keeps the full call. Env `P100E_ADAPT_CHUNK`. Output is identical. | `--p100e-adapt-chunk 0` |
| `--p100e-chunk-rows N` | `512` | Rows of the small call. Rounded down to a multiple of `-ub`, never below `-ub`. Env `P100E_ADAPT_CHUNK_ROWS`. | `--p100e-chunk-rows 1024` |
| `--p100e-chunk-recent-s S` | `0` (off) | Keep the small calls for S seconds after two slots were last busy together (so a request arriving at a lone reader waits for a short call, not 2048 rows). Costs 5-6 % prompt speed for those S seconds. Env `P100E_CHUNK_RECENT_S`. | `--p100e-chunk-recent-s 30` |
| `--p100e-short-bypass 0\|1` | `1` | A short waiting prompt (<= `--p100e-bypass-rows` left) runs at once instead of waiting for the owed decode time. Its debt is added to what the long read owes. Env `P100E_SHORT_BYPASS`. | `--p100e-short-bypass 0` |
| `--p100e-bypass-rows N` | `2048` | What counts as short for the bypass. Env `P100E_SHORT_BYPASS_ROWS`. | `--p100e-bypass-rows 1024` |
| `--p100e-bypass-max N` | `4` | Most bypass chunks in a row; then the normal debt rule applies until a normal chunk ran. Env `P100E_SHORT_BYPASS_MAX`. | `--p100e-bypass-max 2` |
| `--p100e-cache 0\|1` | `1` | Prompt cache. Idle chats are kept and reused by prefix. Per request, `cache_prompt` also applies. Env `P100E_CACHE` is read by the scheduler. | `--p100e-cache 0` |
| `--p100e-cache-resident N` | `4` | Idle cache entries kept on the GPU (extra state slots). | `--p100e-cache-resident 2` |
| `--p100e-host-budget-mb N` | `20480` | Pinned host RAM for offloaded cache entries and checkpoints, in MiB. Env `P100E_HOST_BUDGET_MB` wins over this flag. | `--p100e-host-budget-mb 8192` |
| `--p100e-ckpt-budget-mb N` | `8192` | Part of the host budget that checkpoints may use, in MiB. | `--p100e-ckpt-budget-mb 4096` |
| `--p100e-ckpt-tail N` | `4` | Checkpoints taken at the last `N` message starts of a prompt (0..64). Each one costs a separate forward cut (about 0.2 s). Sets env `P100E_CKPT_TAIL`; `p100e-run` / tests read the env or the `ckpt_tail` parameter. `0` keeps only the system-prompt, every-N and shared-prefix checkpoints. | `--p100e-ckpt-tail 2` |
| `--p100e-disk-pf-tps N` | `400` | Disk tier only. The prefill speed in rows per second that the read-back rule assumes (a disk entry is read back only when its read time is shorter than re-reading the extra rows at this speed). Was fixed at 800; measured prefill is 360-450. Sets env `P100E_DISK_PF_TPS`. | `--p100e-disk-pf-tps 450` |
| `--p100e-pool-tokens N` | `0` (all free VRAM after reserves) | Size of the shared KV pool in tokens. | `--p100e-pool-tokens 200000` |
| `--p100e-margin-mb N` | `-1` (engine default, 512) | VRAM per GPU that the KV pool leaves free for temporary buffers. | `--p100e-margin-mb 768` |
| `--p100e-vision-device N` | last engine GPU | GPU for the image encoder when `--mmproj` is given. | `--p100e-vision-device 0` |
| `--p100e-engine tp\|fn` | `tp`; `fn` if the model's `general.architecture` is `qwen4exp` | Pick the engine. `tp` is the 27B tensor-parallel engine. `fn` is the experimental Flash-Next engine (mixture of experts, one slot). | `--p100e-engine tp` |
| `--p100e-fn-hot N` | `72` | `fn` only. GPU-resident experts per layer per GPU. | `--p100e-fn-hot 64` |
| `--p100e-fn-max-t N` | `512` | `fn` only. Prefill chunk rows. `0` uses `-ub`. | `--p100e-fn-max-t 256` |
| `--p100e-fn-conv-cache-mib N` | `-1` (auto) | `fn` only. Conversation cache in host RAM: the checkpoints of several conversations plus the attention rows of the parked ones, so switching back to a conversation resumes it instead of re-reading the prompt. Auto: env `P100E_FN_CONV_CACHE_MIB`, else half the RAM free after the load above the RAM reserve (`--p100e-ram-reserve-mb`), at most 8192. `0` turns the checkpoints off (as `--p100e-ckpt-budget-mb 0`). | `--p100e-fn-conv-cache-mib 4096` |
| `--p100e-fn-conv-cache-n N` | `4` | `fn` only. Conversations the cache keeps, the active one included (least recently used evicted first). `1` = only the last conversation. Env `P100E_FN_CONV_CACHE_N` when the flag is not given. | `--p100e-fn-conv-cache-n 6` |
| `--p100e-fn-lookup-max N` | `0` (off) | `fn` only, needs `--p100e-mtp` >= 1. Prompt-lookup drafts: when the text being written repeats earlier context (a file rewrite, a CSV transform, a quote), up to `N` (1..7) tokens that followed the earlier copy are the step's drafts instead of the MTP chain, when they promise more tokens per second (learned per step, `server/fn_lookup.h`). The trunk verifies them in one batch of up to `N + 1` rows, so greedy output is unchanged. Costs `N + 1 - 4` more delta-net state snapshots per layer in VRAM when `N > 3`. Env `P100E_FN_LOOKUP=1` turns it on with `N` = `P100E_FN_LOOKUP_MAX` (default 7); `P100E_FN_LOOKUP=0` forces it off. Off in pipe mode beyond 3. Notes: | `--p100e-fn-lookup-max 7` |
| `--p100e-fn-rexp-listen host:port` | off | `fn` only. Remote expert tier: the server is node 0 and waits at load for `p100e-fn-expert-server --connect` (see `docs/FN_REMOTE_EXPERTS.md`). Cannot run with `--p100e-fn-pipe-nodes`. | `--p100e-fn-rexp-listen 0.0.0.0:29500` |
| `--p100e-fn-rexp-max-t N` | `4` | `fn` only. Forwards of at most `N` rows use node 1. Prompt chunks above that stay local. | `--p100e-fn-rexp-max-t 4` |
| `--p100e-fn-rexp-sum` | off | `fn` only. Node 1 returns one weighted sum per row: fewer bytes, not bit-equal. | `--p100e-fn-rexp-sum` |
| `--p100e-fn-rexp-connect-s S` | `1800` | `fn` only. How long the load waits for node 1. | `--p100e-fn-rexp-connect-s 600` |
| `--p100e-max-requests N` | `0` (never) | Exit after `N` finished completion requests. Useful for scripted tests. | `--p100e-max-requests 5` |

### 1.3 Debug and test flags (not for production)

| flag | default | meaning |
|---|---|---|
| `--p100e-no-engine` | off | No GPU. Only the text endpoints work (tokenize, templates, token counts, props). With `--mmproj` the image encoder runs on the CPU. |
| `--p100e-print-ids` | off | Log the prompt and generated token ids of every task. Puts prompt content in the log, so do not use it in production. |
| `--p100e-refcheck` | off | Re-run every greedy task as plain greedy decoding and log `IDENTICAL` or `MISMATCH`. The replay blocks the whole server loop. Debug only. |
| `--p100e-no-greedy-gpu` | greedy argmax on the GPU | Copy the logits and take the argmax on the host, even for greedy requests. For A/B checks. |
| `--p100e-selftest [builtin\|file.json]` | off | Serve a scripted request set to itself, print the answers, and exit. Without a value, `builtin` is used. The exit code is the test result. |
| `--p100e-parse-test cases.json` | off | Run the tool-call and reasoning parser tests (request plus raw model output to parsed message). Needs `-m`, `--jinja` and a template. No engine is loaded. Exits when done. |

---

## 2. p100e-run flags

Usage: `p100e-run <model.gguf> [options]`. The model file is always the first argument. Options are matched by name.

Three special modes are picked from the arguments before the normal parsing:

- `p100e-run --seq <args> ::: [VAR=v ...] <args> ::: ...` runs this program once per group, one after the other, with optional environment variables for each group.
- Groups separated by `++`, each starting with optional `--env A=1,B=2`, run as a batch on Windows. Each group is a separate run and the summary lists the exit codes.
- If `--mmproj` appears anywhere after the model, the image mode (section 2.9) is used.

### 2.1 Prompt and generation

| flag | default | meaning | example |
|---|---|---|---|
| `--tokens a,b,c` | none | Prompt as token ids. Several prompts are separated by `;`. | `--tokens 1,2,3;4,5,6` |
| `--tokens-file f` | none | Prompt ids from a file (comma or space separated). | `--tokens-file doc.txt` |
| `--tokens-max N` | all | Cut the ids from `--tokens-file` to `N`. | `--tokens-max 4096` |
| `--tokens-files f1,f2` | none | Several prompts, one file each. | `--tokens-files a.txt,b.txt` |
| `--prompts-file f` | none | Several prompts, one per line. | `--prompts-file prompts.txt` |
| `--gen N` | `0` | Number of tokens to generate greedily. (Test modes use 32 when this is 0.) | `--gen 128` |
| `--force a,b,c` | none | Teacher forcing. Feed these ids as the generated tokens, instead of the argmax. `--gen` is their count. | `--force 10,20,30` |
| `--ctx N` | `4096` (image mode: `8192`) | Context size to allocate. | `--ctx 32768` |
| `--debug` | off | Print per-layer sums, to compare with a reference. | `--debug` |
| `--logits file` | none | Write the logits to a file of 32-bit floats. | `--logits out.f32` |
| `--devices a,b,..` | none (single-GPU reference path) | GPUs for tensor parallel with resident weights. 1 to 4 indices (3: uneven shares). Needed for MTP, benches, caches and sessions. `0,0` runs two virtual ranks on one GPU, for tests. | `--devices 0,1` |
| `--split a,b,..` | equal | Relative tensor-parallel share per `--devices` GPU (sets `P100E_SPLIT` for the run). | `--split 2,1,1` |
| `--net-nodes h:p,h:p,..` | none | Network tensor parallel: the machines of the run in global rank order (node 0's `--devices` are ranks 0.., then node 1's ...). Every node runs the same command; node i listens on its own port for the later nodes and connects to the earlier ones. With it `--split` lists every node's GPUs. Plain prompt + `--gen` and `--bench pp tg` only. Env `P100E_NET_NODES`. | `--net-nodes 192.0.2.10:29500,192.0.2.11:29501` |
| `--net-node i` | `0` | Which entry of `--net-nodes` this machine is. Env `P100E_NET_NODE`. | `--net-node 1` |
| `--net-logits` | off | Network mode: every decode step gathers the full logits on every node (for `P100E_PRINT_LOGITS` hashes). Default: only the greedy id's argmax pairs cross the network. | `--net-logits` |
| `--pipe-layers k\|auto` | off | Hybrid pipeline over the 2 machines of `--net-nodes` (instead of tensor parallel over them): node 0 runs layers 0..k-1 split over ITS `--devices` (its own `--split`, local P2P allreduce, graphs, prefill pipeline), node 1 runs layers k..L-1 + the LM head over its `--devices`. Per step one residual row (E x 4 bytes, 20 KB on the 27B) goes 0 -> 1 and the greedy id (or the logits: `--net-logits`, the prompt) comes back. `auto` = the most layers node 1 holds. Both nodes print the byte plan at load; a node that does not fit is refused. Both nodes pass the same value. | `--pipe-layers 49` |
| `--pipe-split a,b` | off | Same as `--pipe-layers a`, and checks a + b = the model's layer count. | `--pipe-split 49,15` |
| `--kv f16\|q8_0\|q4_0` | `q8_0` | KV cache type. A comma list is allowed with `--kld-base` (one run per type). | `--kv q4_0` |
| `--ubatch U` | whole prompt | Largest tokens per forward pass. Longer prompts run as chunks. | `--ubatch 2048` |

### 2.2 MTP drafting

| flag | default | meaning | example |
|---|---|---|---|
| `--mtp K[,K2..]` | off | MTP speculative greedy decoding. Runs the plain greedy baseline, then each `K`. Prints speed, acceptance and `IDENTICAL` or `MISMATCH` against the baseline. Needs `--devices`. | `--mtp 1,2,3` |
| `--mtp-adaptive tau[,tau2..]` | `0` (fixed `K`) | Draft up to `K`. Check draft `j` only while the product of draft probabilities is at least `tau`. A list runs one sweep per value. | `--mtp 3 --mtp-adaptive 0.5` |
| `--mtp-kmin m` | `1` | Smallest number of drafts per step in adaptive mode. `0` allows a plain one-token step when the first draft is weak. | `--mtp-kmin 0` |
| `--mtp-tau1 t` | `0` | Sets `kmin` to 0 and requires the first draft to have probability at least `t`. | `--mtp-tau1 0.8` |
| `--draft-vocab N[,N2..]` | built-in 32768 | Draft head scores only the `N` most frequent tokens. `0` is the full head. A list runs one pass per value. | `--draft-vocab 0,32768` |
| `--load-mtp` | off | Load the MTP block and draft buffers, but do not use MTP. For memory checks. | `--load-mtp` |

The library default mode (what the server uses) is `--mtp 3 --mtp-adaptive 0.5`. In `p100e-run`, `--mtp K` is fixed `K` unless you add `--mtp-adaptive`.

### 2.3 Benchmarks

| flag | default | meaning | example |
|---|---|---|---|
| `--bench PP TG` | off | Time a `PP`-token prefill and `TG` decode steps (synthetic tokens, or the first prompt). | `--bench 2048 64` |
| `--bench-depth D1,D2,..` | `0` | With `--bench`: for each depth, fill the context first (not timed), then time prefill and decode. | `--bench-depth 0,8192,32768` |
| `--bench-real-max N` | all | Fill depths with real forward passes up to `N` tokens. Deeper rows are synthetic. | `--bench-real-max 32768` |
| `--ab "VAR=v,VAR=v/VAR=v"` | off | In-process A/B of environment switches. Arms are separated by `/`, pairs by `,`. An empty arm means defaults. Works with `--bench`, or with a prompt plus `--gen`. | `--ab "P100E_PF_WIRE16=0/P100E_PF_WIRE16=1"` |
| `--ab-reps N` | `3` | Repetitions per arm. | `--ab-reps 5` |

### 2.4 Quality check (KL divergence)

| flag | default | meaning |
|---|---|---|
| `--kld-base file` | off | Compare against a llama.cpp `--kl-divergence-base` file. Reproduces the perplexity tool's evaluation. Needs `--devices`. |
| `--kld-chunks N` | all | Number of chunks to score. |
| `--kld-dump file.bin` | off | Write per-token (KLD, p_diff) float pairs. With a `--kv` list, one file per type (`file.q8_0.bin`). |
| `--kld-threads N` | auto | Host threads for the statistics. |
| `--kl-pair` | off | Paired KL mode over the given prompts. |
| `--wire-scan` | off | Scan prompts for the largest prefill exchange value and its margin to the f16 limit. Use with `--prompts-file` or `--tokens`. |

### 2.5 Sessions (several chats in one engine)

| flag | default | meaning |
|---|---|---|
| `--sessions n1[,n2..]` | off | Run each prompt alone, then `n` concurrent sessions per count. Prints per-session and total speed and `IDENTICAL`/`MISMATCH`. |
| `--sessions-sync` | off | Synchronise session steps. |
| `--sessions-pool N\|auto` | `0` (default pool) | KV pool size in tokens, or `auto`. |
| `--reserve-mb a,b` | `0,1024` | VRAM reserved per GPU, in MiB. |
| `--max-active N` | `0` | Maximum active sessions. |
| `--offload-test N` | off | Offload and restore test with `N` sessions. |
| `--draft-rows N` | `4` | Row budget for shared drafts. |
| `--decode-per-chunk N` | `1` | Decode steps per prompt chunk. |
| `--decode-share x` | `0.5` | Share of time for decoding while a prompt is read. |

### 2.6 Prompt cache tests

| flag | default | meaning |
|---|---|---|
| `--cache-test` | off | Run the prompt cache tests on `--tokens-file`: A, A+B, multi-turn replay and a disk round trip. Compares each cached run with its cold run. |
| `--cache-a N`, `--cache-b N` | test defaults | Sizes of the two prompts. |
| `--cache-turn0 N`, `--cache-step N`, `--cache-turns K` | test defaults | Multi-turn replay start, step and number of turns. |
| `--cache-gen N` | test default | Tokens generated per turn. |
| `--cache-dturns K`, `--cache-dgen N` | test defaults | Decoded-token reuse replay. |
| `--cache-no-disk` | disk on | Skip the disk round trip. |
| `--cache-no-variant` | variant on | Turn off the split variant. |
| `--cache-no-offload` | on | Skip offloading turns. |
| `--cache-save-ckpts N` | test default | Checkpoints to save to disk. |
| `--cache-dir dir` | temp | Folder for session files. |
| `--cache-only name` | all | Run only one named test. |
| `--cache-inexact` | off | Allow reuse at checkpoints with different chunk boundaries. |
| `--ckpt-every N` | test default | Checkpoint every `N` rows. |
| `--min-split N` | test default | Smallest split for a checkpoint. |
| `--cache-child sess expect` | internal | Used by the test to start the second process of the disk round trip. |
| `--sched-test` | off | Scheduler regression tests. |
| `--sched-pool N` | `0` | Pool size in tokens for `--sched-test`. |
| `--fair-test N` | off | Decode speed of one session while an `N`-token prompt is read. |
| `--fair-shares 0,0.5` | test default | Decode shares to compare in `--fair-test`. |

### 2.7 Image mode

Starts when `--mmproj` is present.

```
p100e-run model.gguf --devices 0,1 --mmproj mmproj.gguf --image photo.png --chat "What is in this picture?" --gen 128
```

| flag | default | meaning |
|---|---|---|
| `--mmproj f` | none | Vision projector GGUF. |
| `--image f` | none | Image file. Repeat for several images. |
| `--chat text` | none | One user turn, with thinking off. Images are placed before the text. |
| `--chat-file f` | none | Same as `--chat`, text from a file. |
| `--prompt-file f` | none | A fully rendered prompt with one `<__media__>` marker per image. |
| `--gen N` | `64` | Tokens to generate. |
| `--ctx N` | `8192` | Context size. |
| `--ubatch U` | `2048` | Chunk size. |
| `--kv type` | `q8_0` | KV type. |
| `--vision-dev N` | last of `--devices` | GPU for the encoder (mtmd path). |
| `--vision-dlls dir` | auto | Folder with the llama.cpp fork DLLs (also env `P100E_VISION_DLLS`). |
| `--vision-model f` | the model | Vocab-only GGUF used for tokenizing. |
| `--image-min-tokens N` | `1024` | Fewest tokens per image. |
| `--image-max-tokens N` | `2048` | Most tokens per image. |
| `--detail low\|high` | high | Per-image cap. `low` uses the minimum. |
| `--image-cap N` | `0` (off) | Hard cap on image tokens. |
| `--repeat-penalty r` | `1.0` | Repeat penalty. |
| `--repeat-last-n n` | `64` | Window for the repeat penalty. |
| `--top K` | `0` | Print the top `K` log-probabilities for each generated step. |
| `--runs N` | `1` | Repeat the whole request `N` times (images come from the cache after run 1). |
| `--vision-cache-mb N` | `2048` | Encoder output cache in MiB. `0` turns it off. |
| `--encode-only` | off | Run only the encoder. |
| `--encode-bench N` | `0` | Encode every image `N` more times with the cache cleared. |
| `--overlap-bench n` | `0` | Decode `n` text tokens while the encoder runs on another thread. |
| `--vision-verbose` | off | More encoder logging. |
| `--no-fold` | fold GEMM on | Use cuBLAS fp16 matmuls for the mtmd encoder instead of the fold GEMM. |
| `--model-first` | off | Load the model before the encoder, like the server does. |
| `--mtp K[,K..]`, `--mtp-adaptive tau` | off | MTP greedy run after the plain run, ids compared. |
| `--turn2 text` | none | A second text-only user turn on the same context. |
| `--depth D` | `0` | Timing at context depth `D` (output is meaningless). |

### 2.8 Other programs

| program | usage |
|---|---|
| `p100e-info model.gguf [--tensors\|--vocab]` | Print metadata and the quant histogram. `--tensors` lists every tensor. `--vocab` dumps the tokenizer in hex. |
| `p100e-dequant model.gguf outdir [rows]` | GPU-dequantise one tensor per quant type (default 64 rows) for comparison with a reference. |
| `p100e-reinit-test model.gguf --devices 0,1 [--loads 3] [--prompt 2048] [--gen 8]` | Load the model several times in one process and check the results are identical. Exit 0 means `REINIT PASS`. |
| `p100e-tp-ntp-test model --configs "0\|0,0\|0,0,0\|0,0,0@2,1,1\|0,0,0,0"` | Check tensor parallel over 1 to 4 ranks; `@a,b,..` sets the split weights (virtual ranks need `P100E_P2P_SAME_DEV=1`). |

---

## 3. Environment variables

All names start with `P100E_`. The "who reads it" column says where the variable has an effect: **server**, **run** (`p100e-run`), or **engine** (both, because the engine is shared).

### 3.1 Server, memory and cache

| variable | default | who | meaning |
|---|---|---|---|
| `CUDA_MODULE_LOADING` | CUDA's default (`LAZY`) | server, run | CUDA's own switch: `LAZY` loads a kernel's code into the GPU on its first launch, `EAGER` loads every kernel when the CUDA context starts. Left at CUDA's default: on the 27B server `EAGER` took 318 MiB more per GPU than `LAZY` plus the startup warm-up (`P100E_WARMUP`), which loads the kernels that are really used. |
| `P100E_EAGER` | `0` | server, run | `1`: set `CUDA_MODULE_LOADING=EAGER` at the top of `main` (before the first CUDA call) unless `CUDA_MODULE_LOADING` is already set. |
| `P100E_WARMUP` | `1` | server | Startup warm-up and VRAM lock: before `/health` turns ok, the engine runs every path once at its largest size (the longest prefill call, MTP verify with 1-4 rows and rollback, drafts, checkpoint save and restore, offload to host RAM and restore, an image on every state slot, batched steps with `-np` > 1), then drops everything it cached, resets its state to the load-time zeros (first outputs bit-identical to a server without warm-up) and locks VRAM. Prints `VRAM budget: GPU n: ...` lines (each big buffer, the rest, free after the warm-up). Takes about a minute. `0` (or `--no-warmup`): off, no lock. |
| `P100E_WARMUP_IMAGE` | `1` | server | `0`: the warm-up skips the image (when `--mmproj` is given). |
| `P100E_WARMUP_DEEP` | `1` | server | `0`: the warm-up skips its deep-context step (a sequence filled with random KV rows to near the context limit, then a prefill call and decode steps there, about 10 s). |
| `P100E_ALLOC_GUARD` | `1` | server | After the VRAM lock: `1` logs a `VRAM GUARD:` line for every engine device allocation and every drop of free VRAM (checked after each prefill call, each closed request and every 256 decode steps; graphs captured late are logged too). `2` makes them fatal (abort: for tests). `0` off. |
| `P100E_ALLOC_GUARD_MB` | `16` | server | The free-VRAM drop (MiB per GPU) the guard tolerates before it logs (normal long prompts drop 4-8 MiB: driver bookkeeping). |
| `P100E_RB_ROWS` | `n_seq x k` | server | Rollback snapshot rows (one verify step of all sequences needs `sum(T_i - 1)` = `n_seq x k`, at most 7). Each row is 75 MiB per GPU on the 27B. Test override only. |
| `P100E_MTP_CARRY_POOL` | `256` | engine | Draft-head carry vectors (one per cached sequence, 20 KiB per GPU each on the 27B) allocated in one block at load and recycled; beyond it, single allocations (logged after the lock). |
| `P100E_DECODE_SHARE` | `0.5` | server, run | Decode share while a prompt is read. Overrides `--p100e-decode-share`. |
| `P100E_TWOCHAT_FILE` | unset | server | Path of a live-tuning file, re-read at most once a second (a log line `twochat: live file ...` shows what is in force). Lines `key=value`, `#` comments. Keys: `decode_share`, `decode_share_hi`, `decode_share_lo`, `chunk_rows`, `adapt`, `recent_s`, `bypass`, `bypass_rows`, `bypass_max`. A removed key goes back to its startup value. Lets the decode share be tried at 0.3 / 0.5 / 0.7 without a restart. |
| `P100E_ADAPT_CHUNK`, `P100E_ADAPT_CHUNK_ROWS`, `P100E_CHUNK_RECENT_S`, `P100E_SHORT_BYPASS`, `P100E_SHORT_BYPASS_ROWS`, `P100E_SHORT_BYPASS_MAX` | `1`, `512`, `0`, `1`, `2048`, `4` | server | Env forms of the `--p100e-adapt-chunk` ... `--p100e-bypass-max` flags above (env wins). |
| `P100E_SPLIT` | equal | engine | Tensor-parallel weight per GPU, e.g. `2,1,1`. Used when `--p100e-split` / `--split` is not given. |
| `P100E_NET_CONNECT_S` | `600` | engine | Network tensor parallel: seconds to wait for every node to come up at start. |
| `P100E_NET_TIMEOUT_S` | `60` | engine | Network tensor parallel: a collective with no progress this long fails (peer hung or unreachable). A peer process that exits is reported at once. |
| `P100E_NET_PREADD` | `1` | engine | Network mode: node 0 sends one pre-added block `(x + p0) + p1 ..` instead of one per rank (decode; prefill on the f32 wire only). Bit-exact. Must be the same on every node (checked). |
| `P100E_NET_GRAPH` | `1` | engine | Network mode: T = 1 decode steps run as CUDA graphs, one per segment between network exchanges. Bit-exact; per node. |
| `P100E_NET_SPIN` | `1` | engine | Network mode: busy-poll the sockets while waiting for a peer (`P100E_NET_SPIN_US`, default 5000 µs after the last progress, then sleep in poll). Per node. |
| `P100E_NET_KEY_FILE` | unset | engine, fn | Path of a file holding a pre-shared key (at least 16 bytes; trailing newlines ignored; never printed). Set: every TCP node link (`net_link`) and the remote expert tier (`--rexp-listen` / `p100e-fn-expert-server`) run a mutual HMAC-SHA256 challenge after connecting (src/net_auth.h); a peer without the key is dropped and the listener keeps waiting. Authenticates the peer, does not encrypt. Must be the same file on every node. Unset: no handshake, plus one warning line. |
| `P100E_NET` | `tcp` | engine | Network mode transport: `tcp` (net_link) or `pdl` (our user-space USB 2.5GbE link, docs/PDL.md). Must be the same on every node (checked). |
| `P100E_NET_GPULINK` | `0` | engine | Network mode over `P100E_NET=pdl`: the all-reduces of up to `P100E_NET_GPULINK_MAXT` rows (decode) skip the host. The GPU writes each partial into a CUDA-mapped send ring, the pdl spin thread sends it, and each rank's GPU waits on a mapped flag word and copies the received partials into the same buffers the host path fills. No D2H / H2D / stream sync per all-reduce; with `P100E_NET_GRAPH` the whole decode step is one CUDA graph. Bit-exact (the same bytes in the same buffers before the same add kernels). Agreed by every node; ignored (with a note) under `tcp`. |
| `P100E_NET_GPULINK_MAXT` | `8` | engine | Largest all-reduce (rows) the GPU link carries; bigger ones (prefill) use the host path on the same link. Sets the ring slot size (rows x E x 4 bytes, 8 slots per rank). Agreed. |
| `P100E_NET_GPULINK_TIMEOUT_MS` | `10000` | engine | GPU link: how long a GPU wait for a peer's partial spins before it gives up (the step then fails loudly). Capped at 750 ms on a GPU with a display watchdog. |
| `P100E_PDL_CPU` | unset | engine | GPU link: pin the pdl spin thread (it never sleeps) to this logical core at time-critical priority, so it does not share a core with the thread that launches the GPU work. Unset: not pinned. Per node. |
| `P100E_PDL_DEV` | none | engine | `P100E_NET=pdl`: the adapter (`usbfs:serial=...`, `winusb:serial=...`, or `fake:udp:<port>:<peer>` for tests). Per node. |
| `P100E_PDL_FULL_INIT` | `0` | engine | `1`: full adapter bring-up even when the link is already up at 2.5G (PHY reset + renegotiation; RSTP switch ports then discard frames for ~30 s). Last resort for an adapter that sends but receives nothing (the hello wait prints a hint after 15 s with nothing received). Default: keep the PHY link, reset and re-initialise only the MAC / USB side. Per node. |
| `P100E_PDL_PIPE_RESET` | `1` | engine | `0`: skip the clear-halt of the adapter's two bulk endpoints at bring-up (it resynchronises them after a session that died with transfers in flight). Per node. |
| `P100E_PDL_STAGING_MB` | `256` | engine | pdl: bound on early frames held for messages this node has not posted yet. Lockstep keeps the real amount near one message per stream; exceeding it is an error that names the staged messages. |
| `P100E_PROMPT_ORDER` | `srf` | server | `srf`: the slot with the fewest prompt rows left runs next. `first`: first come, first served. |
| `P100E_CACHE` | `1` | engine | `0` turns the prompt cache off in the scheduler. |
| `P100E_CACHE_EXACT` | scheduler default | engine | `1` requires exact reuse; `0` allows reuse with different chunk boundaries. |
| `P100E_HOST_BUDGET_MB` | `20480` | engine | Pinned host RAM for offloaded entries, in MiB. Wins over `--p100e-host-budget-mb`. |
| `P100E_CKPT_BUDGET_MB` | `8192` | engine | Checkpoint budget in MiB. |
| `P100E_FN_CONV_CACHE_MIB` | auto | engine (fn) | Conversation cache budget in MiB when `--p100e-fn-conv-cache-mib` is not given. `0` is off. |
| `P100E_FN_CONV_CACHE_N` | `4` | engine (fn) | Conversations kept when `--p100e-fn-conv-cache-n` is not given. |
| (no switch) image chats in the conversation cache | on | engine (fn) | Prompts with images use the conversation cache like text prompts (image rows keyed by vision `mm_row_keys`). Checkpoints are planned only at image boundaries, never between two image rows; `prefill_mm` cuts its forwards at the planned checkpoints and, with `P100E_FN_LAYER_MAJOR`, runs each segment layer-major as text prompts do. A restore also puts back the rows' M-RoPE positions (`state_ck::spans`). Test: `p100e-engine-fn-ckpt-test <gguf> <dev> 8 600 4096 8 2400 mm` (bit-equal to a plain read with the same cuts; run with `P100E_FN_QSA_SORT=1`, the QSA selection is otherwise not deterministic above ~2K cells). |
| `P100E_FN_VRAM_LOCK` | `1` | engine (fn) | The layer-major prompt buffers (activations of `max_t * 8` rows, `P100E_FN_LM_FFN` groups and `P100E_FN_LM_FFN_STREAMS` slots) are allocated once at load, counted in the byte plan and kept. `0` = the per-prompt buffers (A/B tests; same output bits). |
| `P100E_WARMUP` | `1` | server (fn and 27B) | Startup warm-up before `/health` (also `--no-warmup`): every engine path at its largest size, the vision encoder at the image token cap, then everything it cached is dropped and VRAM is locked. fn: one `max_t * 8` prompt piece, tails of 1..8 rows, decode / verify of every row count and keep count (3 times, the segment graphs), an image and the same steps after it, a checkpoint save / park / restore, one piece and steps near `n_ctx`; adaptive residency is paused meanwhile. Prints `GPU d locked: used X MiB, free Y MiB` per GPU. `P100E_WARMUP_IMAGE=0` skips the image. |
| `P100E_ALLOC_GUARD` | `1` | engine | After the lock: `1` logs engine allocations and graph captures (`VRAM GUARD:` lines), `2` aborts on them (tests), `0` off. fn also compares free VRAM per GPU with the lock after every prompt piece, closed request and 256 decode steps. |
| `P100E_FN_VRAM_TOL_MB` | `32` | engine (fn) | Free VRAM may drop this much below the lock before a `VRAM GUARD:` line is logged (again at every new low; never fatal). |
| `P100E_FN_FREE_MB` | `300` with auto slots, else unset | server (fn) | With `--p100e-fn-slots auto` (or a `-1` entry): the free VRAM per GPU the byte plan leaves after everything, including the vision reserve. The lock line prints how many slots more or fewer would reach it from the MEASURED free VRAM, for pinning explicit slots. |
| `P100E_FN_VISION_RESERVE_MB` | mmproj file size + 448 | server (fn) | VRAM the byte plan leaves on the vision GPU for mtmd (weights + compute buffers for the largest image). The native encoder (nvit) supports only the Qwen3.8-27B mmproj, so the Flash-Next mmproj always runs on mtmd. |
| `P100E_FN_TEST_THROW` | unset | engine (fn), test only | `<site>:<n>` (site `open`, `prefill` or `decode`): the n-th call at that site throws once, to test that a failed request leaves the server usable (the engine sequence is released, conversation-cache entries on the model's rows are dropped, the model is reset; the next request runs). Notes: |
| `P100E_FN_SHORT_READ` | unset (`0`, off) | engine (fn) | `1` = 64 tokens, `N` > 1 = N tokens: a prompt piece of at most N tokens (a chat turn, an assistant header, a short tool result after a conversation-cache resume) runs as forwards of the verify rows (4 with `--p100e-mtp 3`) with the draft block's catch-up after each, instead of one prompt-sized forward. Those forwards take the decode path: decode attention and the KV-streaming gather instead of the prompt KV window (which copies every cached row of each QSA layer), segment graphs, lent-slot fills. Prompt pieces of 256 rows or more (`P100E_FN_PREFETCH_T`) never take it, so the arena prefetch and the lend reclaim are unchanged. Checkpoint segments (conversation cache) are kept. Short-read logits are bit-identical to token-by-token reading on the 3070 (n <= 30); the prompt path differs from both by its own chunk rounding. P100 live config, 18K context: no gain at 18 new rows (440 vs 451-462 ms to first token), 25 % slower at 30 rows (537 vs 665-676 ms); a 4-row forward costs ~88 ms, so the break-even is ~20 rows. Keep off. Notes: |
| `P100E_FN_SHORT_READ_ROWS` | unset (the verify rows) | engine (fn), test only | Rows per short-read forward, at most the verify rows; `1` = token by token (the decode reference in the gate test). |
| `P100E_FN_SHORT_READ_CTL=<file>` | unset | engine (fn), test only | The file holds `N [rows]` and is read at every prefill, overriding the two above, so A/B arms run in one server process (`tests/engine_fn_ckpt_test.cpp` mode `short`, the P100 hold). A missing file means the env values. |
| `P100E_FN_TEST_THROW_ROWS_SAVE` | unset | fn_model, test only | `n`: the n-th `rows_save` (a conversation-cache park) throws once: the path live failure. |
| `P100E_FN_CONV_CACHE_RESERVE` | `1` (on) | engine (fn) | The conversation cache reserves its WHOLE byte budget once at startup (one pinned `cudaHostAlloc` arena, every page touched, logged as `conversation cache reserved N MiB pinned ...`), and every checkpoint / parked-row copy is carved out of it (4 KiB granules, one contiguous run per object; freed runs go back to the arena, never to the OS). The server's RAM use is flat from the load on; before, it grew from 0 to the budget as chats were parked. When no run is free the cache evicts first (same order) or skips the checkpoint / drops the entry; nothing else allocates on the save path. The reservation must fit above the RAM reserve (`--p100e-ram-reserve-mb`), else it is shrunk and the log says why (the load does not fail); if the driver refuses, the cache falls back to the lazy growth. With it on, the low-RAM eviction is off (the cache's RAM is already locked, evicting would free nothing for others). `0` = the lazy growth. `P100E_FN_CONV_CACHE_LOG=1` prints the per-request cache / process-memory line also with the reservation off. Notes: |
| `P100E_LCP_CKPT` | `1024` | server | Make a checkpoint at the longest prefix the prompt shares with any cache entry, when it is at least this many rows past the reuse point. `0` is off. |
| `P100E_CKPT_EVERY` | `8192` | server | Checkpoint every `N` prefilled rows. `0` is off. |
| `P100E_CKPT_ROOM` | `1` | server | A checkpoint that finds no room recycles the least recently used one instead of being skipped. |
| `P100E_TAKEOVER_TAIL` | `8192` | server | Cut an idle entry in place when the rows past the shared prefix are at most this many. `0` always copies. |
| `P100E_CKPT_TAIL` | `4` | server | Same as `--p100e-ckpt-tail N` (the flag sets this variable; a value set here wins over the engine parameter). Checkpoints at the last `N` message starts. |
| `P100E_CKPT_KEEP_LOWEST` | `1` | server | `1` (default): when the checkpoint or host budget is full, each cache entry's lowest checkpoint (normally the end of the system prompt) is evicted last: periodic and old tail checkpoints go first, then a lowest one that another entry also holds, then a sole one. `0`: plain oldest-first. Outputs do not change; only how far back a later request re-reads. Log: `checkpoint evicted: entry N ... = its LOWEST (first) checkpoint` should become rare. |
| `P100E_FORK_OPEN` | `0` | server | `1`: a new chat may copy its prefix from a BUSY (open) entry at that entry's checkpoint, instead of re-reading rows that another running chat already holds. Only checkpoints strictly inside the busy entry, never its end; entries with images are skipped; the busy entry is not changed. Log: `forked N rows from BUSY entry`. Default off until tried on a real model. |
| `P100E_DISK_PF_TPS` | `400` | server | Disk tier: prefill rows per second assumed by the read-back rule (`--p100e-disk-pf-tps`). |
| `P100E_SYS_CKPT` | `1` | server | `1` (default): also plan a checkpoint at the second message start (end of the system message, tools included), so a new chat or a compacted chat with the same system + tools prefix resumes there. `0`: off. |
| `P100E_TAKEOVER_ANY` | `1` | server | `1` (default): any entry within the tail can be cut in place. `0`: only an entry the prompt still agrees with past its last message start (the same conversation), so two chats that only share a long system / tools prefix are copied and stop cutting each other's tails (more host RAM for the copies). |
| `P100E_PF_CKPT_SPARE` | `2` | server | Spare checkpoint slots kept during prefill. |
| `P100E_PF_CKPT_ASYNC` | `1` | server | Take prefill checkpoints asynchronously. |
| `P100E_PF_CKPT_CHECK` | `0` | server | Verify checkpoints (debug). |
| `P100E_PF_CUT_FUSE` | `0` | server | `1`: a text prompt call with planned checkpoints inside runs as one call instead of one per segment; the checkpoint state is copied out inside the forward. Same logits and checkpoint bytes. Saves a whole prefill forward per cut only together with `P100E_PF_GROUP_MIN=9` (and `P100E_PF_GEMM_ROWS`). Not measured on the P100 yet. |
| `P100E_DRAFT_BATCH` | `1` | engine | Draft for all finished slots in one batched pass. `0` drafts per slot. |
| `P100E_DRAFT_TRIM` | unset | server | `conf`: when too many drafts are queued, cut the one with the lowest draft probability first. Default cuts the longest list first. |
| `P100E_METRICS_LOG` | unset | server | Path of a CSV file. One row at start, one per minute while a slot is busy, and one when the last slot finishes. Keeps counters across restarts. |
| `P100E_NGRAM_DRAFT` | `0` (off) | server | Experimental n-gram drafting from the chat history. A number sets the minimum suffix-match length (8, 12 or 24). |
| `P100E_NGRAM_SHADOW` | `1` | server | Telemetry only: measure what an n-gram drafter would have proposed. Never changes output. `0` turns it off. |
| `P100E_PAGED` | `1` | engine | `0` uses contiguous KV caches (one sequence only, no batching). |
| `P100E_PAGE_SHIFT` | `8` | engine | KV page size is `2^N` positions. Allowed 5..12. |
| `P100E_PF_RING_MB` | `640` | engine | Size of the f16 weight ring used by the prefill pipeline, in MiB. |

### 3.2 Vision

| variable | default | who | meaning |
|---|---|---|---|
| `P100E_NVIT` | native on | server, run | `0` uses the llama.cpp mtmd encoder instead of the native encoder. Unset or `1` uses the native encoder when the projector is supported. |
| `P100E_NVIT_DEVICES` | `0,1` | server, run | GPUs for the native encoder. |
| `P100E_NVIT_BORROW` | `1` | server, run | `0` stops the encoder from borrowing scratch memory from the prefill ring. |
| `P100E_NVIT_SCRATCH_WAIT_S` | `600` | engine | Seconds an image waits for the prefill ring when its own scratch could fit in free VRAM but the ring is busy. |
| `P100E_NVIT_SCRATCH_WAIT_NOFIT_S` | `3600` | engine | Same wait when the own scratch can never fit (free VRAM < scratch + 64 MiB, the normal case with the VRAM lock): the image waits on the ring without any cudaMalloc until the prefill ends. `0` = no limit. |
| `P100E_NVIT_PACE` | `1` | engine | Pace the encoder so it does not stall decoding. |
| `P100E_VISION_DLLS` | auto | server, run | Folder with the llama.cpp fork DLLs for the mtmd path. |
| `P100E_VISION_GGML_ENV` | clean | engine | `keep` keeps inherited `GGML_*` variables (except `GGML_CUDA_P2P`). |
| `P100E_MM_PACK` | `1` | run | `0` runs one forward per piece instead of one forward over the whole text-and-image prompt. |
| `P100E_MROPE_SEQ` | `0` | engine | `1` puts image rows at 1-D positions (debug). |
| `P100E_MEM_POLL_MS` | off | run | Poll free VRAM every `N` ms in image mode and print `MEM` lines. |

### 3.3 MTP and drafting

| variable | default | who | meaning |
|---|---|---|---|
| `P100E_DRAFT_VOCAB` | `32768` | engine | Draft head scores this many top tokens. `0` is the full head. |
| `P100E_DRAFT_FUSE` | `1` | engine | `0` runs the draft block per operation instead of fused. |
| `P100E_DRAFT_GRAPH` | `1` | engine | `0` runs the draft block without CUDA graphs. |
| `P100E_MTP_KV_ONLY` | `1` | engine | `0` uses the full prompt catch-up for the draft head. |
| `P100E_MTP_CARRY_ZERO` | `0` | engine | `1` zeroes the draft carry at each turn. |
| `P100E_RB_KERNEL` | `1` | engine | `0` rolls back with plain copies instead of one gather kernel. |
| `P100E_RB_ASYNC` | `1` | engine | `0` makes the rollback run in the main stream. |
| `P100E_FUSE_VERIFY` | `1` | engine | `0` verifies drafts through the per-operation path. |
| `P100E_GDN_BATCH` | `1` | engine | `0` runs the delta net one token at a time with snapshot copies. |
| `P100E_MTP_CHECK` | off | run | Compare the logits of every verify row with plain greedy decoding. Prints mismatch counts. |
| `P100E_MTP_PROF` | off | run | Print prompt and catch-up times. |
| `P100E_MTP_CALIB` | off | run | Print the draft probability calibration tables. |
| `P100E_SESS_ORACLE` | `0` | run | Test mode: drafts are the expected tokens. |

### 3.4 Engine switches (tuning and debug)

These select between kernels or code paths. Defaults are the tested, fastest choice. Change them only to compare speed or to find a bug. Several can be compared in one process with `p100e-run --ab`.

| variable | default | meaning |
|---|---|---|
| `P100E_FAST` | `1` | `0` turns off the fast matvec path (reference kernels). |
| `P100E_FUSE` | `1` | `0` runs one-token decode through the per-operation path. |
| `P100E_CONCAT` | `1` | `0` uses one launch per weight instead of concatenated weights. |
| `P100E_CONCAT_T` | `1` | `0` uses one in-projection launch per weight for batched (T above 1) steps. |
| `P100E_VERIFY_CAT` | `1` | Same effect as `P100E_CONCAT_T=0` when `0`. |
| `P100E_MERGE_INPROJ` | `0` | `1` merges the mixed-type one-token in-projections into one launch. |
| `P100E_GDN_FUSE` | `0` | `1` fuses the one-token delta-net prep and scan. |
| `P100E_Q8_FORK` | `0` | `1` runs the small q8 in-projection on a side stream. |
| `P100E_GRAPH` | `8` | Steps with at most this many rows replay a CUDA graph. `0` is eager. |
| `P100E_GRAPH_QUIET` | off | Set to hide CUDA-graph log lines. |
| `P100E_STREAM_PRIO` | `1` | `0` turns off high priority for the main streams. |
| `P100E_P2P_AR` | `1` | `0` uses an event-based allreduce in the fused decode. |
| `P100E_AR_SAFE` | `0` | `1` uses the older, slower allreduce handshake. |
| `P100E_AR_SIG_FUSE` | `0` | `1` fuses the allreduce signal (2 GPUs only). |
| `P100E_AR_FENCE` | `0` | `1` adds a system-wide fence before the signal (costs about 1.3 percent decode). |
| `P100E_AR_SPIN_TIMEOUT_MS` | `2000` (`500` on a GPU with a kernel watchdog) | Wait limit for the GPU allreduce. On timeout the server exits with code 3. |
| `P100E_AR_TEST_DROP` | `0` | Fault injection: stop one GPU's signals from its N-th on. |
| `P100E_AR_TEST_DROP_RANK` | `1` | The rank used by `P100E_AR_TEST_DROP`. |
| `P100E_P2P_SAME_DEV` | `0` | Allow virtual ranks on one physical GPU (tests). |
| `P100E_FAST_MAXT` | `8` | Largest row count that uses the decode (matvec) kernels. Larger uses the prefill GEMM path. |
| `P100E_GEMM` | `1` | `0` disables the GEMM path. |
| `P100E_PF` | `1` | `0` turns off the prefill pipeline. |
| `P100E_PF_ATTN` | `1` | `0` turns off the prefill attention path. |
| `P100E_PF_CHUNKS` | `4` | Number of prefill pipeline chunks. |
| `P100E_PF_GEMM_ROWS` | off | Big-batch prefill. `N` (more than the ubatch) runs up to `N` prompt rows per prefill forward: the weight GEMMs and the per-forward f16 weight unpack run over all of them, while attention and the delta-net scan still step one ubatch at a time, so logits, KV and state stay bit-identical to the plain ubatch run. Read per forward (`p100e-run --ab` can compare it), clamped to the rows the buffers were sized for at load. The server then feeds prompt calls of `N` rows (whole ubatches) and runs the MTP catch-up per ubatch. Measured on Qwen3.8-27B Q6_K, 2x P100: prompt speed +7.3 % at 4K, +6.8 % at 16K, +6.3 % at 40K with `2048` (+4.8 % / +4.5 % with `1024`). Costs activation memory: about 506 MiB per GPU at 2048 (480 MiB measured at load, plus 26 MiB computed for the prefill input buffer), about 170 MiB at 1024 (computed). Off in net and pipe mode, with images, and for ubatch chunks under 64 rows. |
| `P100E_PF_GEMM_CAP` | off | Size the activation buffers for this many rows at load without turning `P100E_PF_GEMM_ROWS` on (for in-process A/B). |
| `P100E_PF_PRIO` | `1` | `0` uses default priority for the prefill streams. |
| `P100E_PF_FOLD` | `1` | `0` uses fp32 prefill attention only. |
| `P100E_PF_FOLD_MIN` | `0` | Fold-GEMM attention starts when a chunk sees at least this many keys. |
| `P100E_PF_FOLD_TMIN` | `64` | Short chunks at depth use the simple attention below this size (64 means off). |
| `P100E_PF_FOLD_TMIN_DEPTH` | `0` | Depth from which `P100E_PF_FOLD_TMIN` applies. |
| `P100E_PF_FUSEDQ` | `2` | Fused dequant in the fold GEMM: `0` off, `1` always, `2` only for short prompts. |
| `P100E_PF_FUSEDQ_TMAX` | `32` | Longest prompt for `P100E_PF_FUSEDQ=2`. |
| `P100E_PF_FUSEDQ4R` | `0` | The same fused dequant for Q4_0 weights (q4r layout), so a short prefill forward does not write and read an f16 copy of them: `0` off, `1` always, `2` only for forwards of at most `P100E_PF_FUSEDQ4R_TMAX` rows. Same bits as the unpack. Not measured on the P100 yet. |
| `P100E_PF_FUSEDQ4R_TMAX` | `32` | Longest forward for `P100E_PF_FUSEDQ4R=2`. |
| `P100E_PF_GROUP_MIN` | `64` | With `P100E_PF_GEMM_ROWS`: the smallest prompt chunk that may share a prefill forward with its neighbours. Any value of 9 or more (more than `P100E_FAST_MAXT`) keeps logits bit-identical; 8 or less also lets tiny chunks join (not identical). `9` saves one forward when a call ends in a 9..63-row chunk, and is needed for `P100E_PF_CUT_FUSE` to save anything. |
| `P100E_PF_SHORT_DECODE` | `0` | `N`: prompt chunks of 9..`N` rows run as fused decode-path forwards of at most 4 rows instead of one prefill forward (no f16 weight unpack). Not bit-identical (decode numerics). Untested on the P100; try `16`. |
| `P100E_PF_TINY_ATTN` | `1` | `0` turns off the small-prompt attention shortcut. |
| `P100E_PF_RASTER` | `4` | Block order of the fold GEMM. |
| `P100E_PF_PRESCALE_V` | `1` | One-read prescale kernel for V. |
| `P100E_UNPACK` | direct | Weight unpack mode for prefill. |
| `P100E_PF_WIRE16` | `1` | `0` sends f32 partials between GPUs during prefill (exact, slower). |
| `P100E_PF_HOST_XCHG` | `0` | `1` stages the prefill exchange through host memory. |
| `P100E_PF_SASS` | `1` when built with Python | Use the hand-patched register-allocation kernel. `0` off, `3` unpatched. |
| `P100E_PF_SASS_DEFAULT` | build time | Build-time default of the previous switch. |
| `P100E_PF_SASS16` | `1` | `0` keeps the f16-output prefill GEMMs (attention output, ssm_out, ffn_down) on the compiled kernel instead of their hand-patched copy (`src/fast/gemm_sass_fold8o16.h`). Same results either way. Only acts when `P100E_PF_SASS` picks a patched kernel. Read once per process. |
| `P100E_PF_TEST_SAT` | `0` | Inject N f16 saturation events (tests the redo path). |
| `P100E_PF_WIRE_STATS` | `0` | Print the largest exchanged value per prefill. |
| `P100E_PF_DEBUG` | off | Print prefill pipeline debug lines. |
| `P100E_PREFILL_PROF` | `0` | Profile prefill phases. |
| `P100E_GDN_CHUNKED` | `0` | `1` uses the chunked delta-net kernel for prefill. |
| `P100E_ATTN_DEC` | `2` | Decode attention: `1` selects the older split kernels. |
| `P100E_ATTN_PF` | `4` (auto) | Prefill attention row tiling variant. |
| `P100E_ATTN_OPT`, `P100E_ATTN_2S` | `1` | `0` turns off the optimised or two-stage fold attention. |
| `P100E_DEC2_LEAN`, `P100E_DEC2_SPLIT` | auto | Decode attention v2 tuning. |
| `P100E_DEC2_H16` | `0` | Decode attention in half precision, q8_0 KV cache only. `1` = QK in half, `2` = QK and PV in half. Changes the output slightly (about 0.4 % of max \|out\| in the test). `0` is bit-identical to before. `P100E_DEC2_H16_PF=0` turns off mode 2's K prefetch (same bits). |
| `P100E_EW_THR` | `128` | Element-wise kernel thread count. |
| `P100E_MV_FLOAT` | `1` | `0` sends F32, F16 and BF16 weights to the generic matvec. |
| `P100E_MV_Q41` | `1` | `0` sends Q4_1 weights to the generic matvec. |
| `P100E_MV_Q41_WRM` | `0` | Q4_1 GEMV (the 8 `ffn_down` tensors of a Q4_1 model file, 8704 -> 5120 per GPU): `1` = the warp-rows multi-column kernel `mv_wrm` with the `dec_q41` decoder on the raw rows (`src/fast/matvec_dec_q41.cuh`): every T = 1..8, each weight decoded once for all columns, activations staged in shared memory (K-phased at 3-4 columns of n_in 8704). `0` = the fork kernel `q41-a16` (`matvec_q41.cu`) (default until a P100 A/B: on the RTX 3070 both are memory-bound and within 3 %); `P100E_MV_VARIANT=-1` also selects it. Rows are T-invariant either way; the two kernels sum in a different order, so results agree within float tolerance (3070 test: max difference 9.1e-04 of the largest output, both within the 4e-3 limit against fp64), not bit for bit. P100 speed not measured yet. Follows `P100E_MV_WRM_GEO` / `_KPG` / `_PH` / `_NC`. Read once. |
| `P100E_MV_Q2KR`, `P100E_MV_IQ1SR`, `P100E_MV_IQ1MR`, `P100E_MV_IQ2XXSR`, `P100E_MV_IQ2XSR`, `P100E_MV_IQ2SR`, `P100E_MV_IQ3XXSR`, `P100E_MV_IQ3SR`, `P100E_MV_Q10`, `P100E_MV_Q20` | `1` | `0` sends that quant type to the generic matvec. |
| `P100E_MV_WRM` | `1` | `0` uses the older multi-column matvec. |
| `P100E_MV_WRM_GEO`, `P100E_MV_WRM_KPG`, `P100E_MV_WRM_PH`, `P100E_MV_WRM_NC`, `P100E_MV_WRM_WGEO`, `P100E_MV_WRM_WROWS`, `P100E_MV_VARIANT`, `P100E_MV_WRC` | auto | Geometry and variant overrides for the matvec kernels. Same results, different speed. |
| `P100E_MV_Q8_WRS` | `51` | q8_0 GEMV at T = 2..4 where the T activation columns fit in shared memory (n_in a multiple of 1024 and at most 3072: the Q6_K's `ssm_out`, 3072 -> 5120 per GPU): the staged multi-column kernel `q8_wrs` (`src/fast/matvec_wrm.cu`). `51` = 16 warps x 2 rows (default), `52` = 8 x 2, `53` = 16 x 1, `54` = 12 x 2; `0` = off (the `q8_wrm` geometry below runs). It is taken even when `P100E_MV_Q8_GEO` names a `q8_wrm` geometry (for example `43`); `P100E_MV_Q8_GEO=51..54` forces one. Same results bit for bit (every q8_0 kernel sums a row the same way). P100, ssm_out T = 2 / 3 / 4: 44.8 / 70.7 / 70.9 us (geo 43) -> 35.7 / 36.9 / 40.0 us. Read once. |
| `P100E_MV_Q8_WRK` | `61` | `q8_wrk` at T = 2, 3 and 4 by default. Takes one id for T = 2..4 (`61`) or three ids for T = 2, 3, 4 (`61,62,63`); each id `0` (off: `q8_wrm`) or `61`..`63`; `64` / `65` are T = 1 only and mean off at T >= 2. Anything else is ignored with a warning (keeps `61`). |
| `P100E_MV_Q8_T1K` | `61` | q8_0 GEMV at T = 1 on shards of more than 2048 rows, n_in a multiple of 512 (in-proj, FFN gate/up and down, ssm_out, output head, eh_proj): the persistent staged `q8_wrk` at one column; the activation column is staged once per block (one K phase up to n_in 12288), then the block streams its rows. `61` = 16 warps x 2 rows 48 KB, `62` = 8 x 2 24 KB (two blocks per SM; two K phases at n_in 8704 / 10240), `63` = 8 x 2 32 KB (two per SM; two phases above 8192), `64` = 24 x 2 48 KB, `65` = 32 x 1 48 KB; `0` = off (`P100E_MV_Q8_BIG` and `q8r_gemv`). Same results bit for bit. Only with `P100E_MV_VARIANT` unset / `0`. Not measured on a P100 yet. Read once. |
| `P100E_MV_Q8_WRK` | `0` | q8_0 GEMV at T = 2..4 on shards of more than 2048 rows whose T activation columns do NOT fit in shared memory (n_in a multiple of 512 above 3072, or any n_in `q8_wrs` refuses: the 5120-wide in-projections, FFN gate/up and output head, the 8704-wide `ffn_down`, 10240-wide `eh_proj` of a Q8_0 model file): the K-phased staged kernel `q8_wrk` (`src/fast/matvec_q8wrk.cu`), which stages the columns phase by phase. `61` = 16 warps x 2 rows, 48 KB (the one to try first), `62` = 8 x 2 with 24 KB, `63` = 8 x 2 with 32 KB (two blocks per P100 SM); `0` = off (the `q8_wrm` geometry runs; default until a P100 A/B: on the RTX 3070, whose large L1 already holds the activations, it is not faster). It is part of the staged path: `P100E_MV_Q8_WRS=0` turns it off too, and `P100E_MV_Q8_GEO=61..63` forces one. Same results bit for bit as every other q8_0 kernel. Shards up to 2048 rows (attn_k/v, ssm_alpha/beta) are not affected. P100 speed not measured yet. Read once. |
| `P100E_MV_Q8_GEO` | `0` (= `43`) | q8_0 GEMV at T = 2..8 for the shapes `q8_wrs` does not take: `0` = the default geometry `43` (nw2 rw4 u1), > 0 a `q8_wrm` geometry id (31..47), `-1` = `q8_wrt`. Same results, different speed. Read once. |
| `P100E_MV_Q8_BIG` | `215` | q8_0 GEMV at T=1 on shards with more than 2048 rows and at most 5120 inputs (ssm_out on Q6_K): `215` = q8wr nw4 rw2 staged (default), `0` = the legacy kernel, `211`..`218` = other q8wr shapes. Same results, different speed. Only used where `P100E_MV_Q8_T1K` does not run (`P100E_MV_Q8_T1K=0`, or n_in not a multiple of 512). |
| `P100E_MV_OLD_LAYOUTS` | `0` | `1` uses older weight layouts. |
| `P100E_Q6_PAD` | `1` | Q6_K weights whose rows are 4- but not 8-byte aligned (the 2-GPU `ffn_down` shard of Qwen3.8-27B: n_in 8704, 7140 bytes per row) get each row padded to an 8-byte multiple (7144 bytes, +4 bytes per row, about 20 KB per layer per GPU) so they use the faster q6r3 layout and the warp-rows matvec kernels instead of the legacy q6r2 kernel. The pad bytes are zero and never read as weights. `0` keeps the layout (output bit-identical to builds before this switch). `16` pads to 16 bytes instead (same output bits as `1`). With the padding on, the output is not bit-identical to `0` (a different summation order, as when the warp-rows kernels were adopted). Ignored with `P100E_MV_OLD_LAYOUTS=1`. A value that is not a number is ignored with a warning (the default stays). Read once. |
| `P100E_MV_Q4R_WRM` | `1` | Q4_0 (q4r) weights with `n_in % 256 == 0` on the warp-rows family (`src/fast/matvec_dec_q4r.cuh`): the activation columns staged once in shared memory and each weight decoded once for all columns (`mv_wrm`), one launch over concatenated weights (gate\|up). `1`: T = 1 on the fused-quantize wrp / wrq kernels (q4kr's geometries, not swept on the P100), T >= 2 on `mv_wrm`. `2`: every T on `mv_wrm`. `0`: the legacy q4r kernel (then `P100E_MV_Q4R_TINV` applies). `1` and `2` give the same bits, and column j of a T-column call equals the T = 1 call (T-invariant at every T); the sums differ from `0` in the low bits (summation order). The MoE grouped expert launches are not affected. P100 speed not measured yet. Read once. |
| `P100E_MV_IQ4XS_WRM` | `1` | IQ4_XS GEMV (raw GGUF rows, no repack) on the warp-rows multi-column kernel `mv_wrm` with the `dec_iq4xs` decoder (`src/fast/matvec_dec_iq4xs.cuh`): every T = 1..8, activations staged once in shared memory, each weight decoded once for all columns through a 16-entry register table (prmt), no shared-memory LUT. `0` = the legacy `kq-iq4xs` kernel (`matvec_kq.cu`); `P100E_MV_VARIANT=-1` also selects it. With `1` a row is bit-identical at every T and geometry; the sums differ from `0` in the low bits (3070 test: max 7.9e-04 of the largest output, both within 4e-3 of fp64). sm_60 hot loop: 193 vs 274 instructions per (row, group) at 4 columns, 125.5 vs 118 at 1 column. P100 speed not measured yet (T = 1 may not gain). Follows `P100E_MV_WRM_GEO` / `_KPG` / `_PH` / `_NC`. Read once. |
| `P100E_MV_Q4R_TINV` | `0` | Q4_0 (q4r) warp count. `0`: 4 warps at T = 1, 2 for T >= 2. `1`: 4 warps up to T = 4, so MTP verify columns equal the T = 1 result bit for bit (same speed). `2`: 4 warps at every T (T-invariant batched decode; 12-25% slower at T = 8). Read once. |
| `P100E_MV_Q4R_PTX` | `4` | Q4_0 (q4r) matvec inner loop, plain and grouped (MoE expert) launches. Every value gives the same output bits. `0`: the C++ loop. `1`: PTX loop (ld.global.nc from bumped per-row pointers, the next step's weights loaded ahead, PTX unpack and HFMA2 chain). `2`: the PTX loop with an L2 prefetch of the next step instead. `3`: the C++ loop with the weight and scale reads as ld.global.nc (the grouped kernel otherwise reads its weights with generic loads). `4`: `3` plus a transposed 4-row warp reduction (same addition trees, 6 instead of 20 shuffles per column). RTX 3070: `1` and `2` are slower (Flash-Next 8 layers decode 55.9 -> 51.2 t/s with `1`), `3` equals `0`, `4` is 7-10% faster on the expert kernel at NC = 4 (no change at the 8-layer model level). P100 expert kernel at G = 10, mode 0 -> 4: NC = 1 gate/up 22.15 -> 21.72 us, down 28.16 -> 25.18; NC = 4 44.24 -> 39.30, 52.48 -> 46.46 (default `4`; `0` gives the code, same bits). Details: Read once. |
| `P100E_MV_Q4KR_PTX` | `6` | Q4_K (q4kr) matvec inner loop, plain and grouped (the Flash-Next expert gate/up). Same bits for every value. `0` C++, `1` PTX loop (slower), `3` C++ with ld.global.nc reads, `4` = 3 + q4r mode 4's transposed 4-row warp reduction, `5` = 0's plain loads + that reduction, `6` = 5 at NC = 1, 4 at NC >= 2. P100 G = 10 vs 0: NC 1 23.17 -> 23.13, NC 2 -4 %, NC 3 -8 %, NC 4 -9 % (49.6 vs 54.3 us). |
| `P100E_MV_Q4R_IW` | `1` | q4r grouped one-warp shapes (the Flash-Next expert down, n_in 640): `2` / `4` independent warps per block, each on its own 4 rows (same per-row work, same bits). 3070 -3 to -4 %, P100 no gain (sm_60 allows 32 blocks per SM). |
| `P100E_MV_Q8_HC`, `P100E_MV_Q8_HC_T1`, `P100E_MV_Q8_HC_GEO` | off, `218`, `0` | The hc-down shape (Q8_0, n_in >= 8192, n_out <= 512: Flash-Next hc down 10240 -> 320): `P100E_MV_Q8_HC=1` runs T = 1 on q8_wr variant `_T1` (211..218; 218 = one warp per row: P100 21.6 -> 17.3 us) and, if `_GEO` > 0, T = 2..4 on that q8_wrm geometry. Speed only (every q8_wr / q8_wrm geometry sums a row the same way). |
| `P100E_MV_Q8_HCS`, `P100E_MV_Q8_HCS_T1`, `P100E_MV_Q8_HCS_TMIN` | `0`, `0`, `2` | The hc-down shape at T = 2..4 (T = 1 too with `_T1=1`) on q8_hcs: x staged in shared memory per K phase of 64 / 128 chunks (a multiple of 32, so each lane's chunk order, fma chain and xor tree are q8_wrm's: same bits). Geometry ids 1..14 (matvec_wrm.cu Q8HCS_GEOS). 3070 T = 4 27.8 -> 21.1 us (geo 2); P100: only T = 4 gains (geo 1: 37.2 -> 31.4 us), so `_TMIN=4` there. |
| `P100E_MV_Q8_T1` | `0` | Debug / sweep: Q8_0 T = 1 calls of the hc-down shape (`1`) or every Q8R call (`2`) on q8_wrm at T = 1 (`P100E_MV_Q8_GEO` picks the geometry). Same bits. |
| `P100E_MV_KQ_MINB` | `0` | kq kernels (Q6_K q6r2 = the Flash-Next LM head, Q5_K, IQ4_XS) at 3-4 columns with 2-warp blocks: min blocks per SM for the launch bound (2..6) instead of 8, i.e. a higher register cap. The 4-column Q6_K kernel spills 128 B at the default 128 registers; `6` = 168 registers, no spill. Same output bits (head hashes at 0 / 4 / 6 equal on the 3070 and the P100). P100 LM head T = 4 (every MTP verify) 3729 -> 2429 us, T = 3 2146 -> 1984. Not measured on the 27B. |
| `P100E_MV_Q6_H16` | `2` | Q6_K (q6r3) HFMA2 dot tail (`src/fast/matvec_dec_q6h.cuh`). The Q6_K path multiplies in fp16 (HFMA2 chains of 8 products per half lane); `0` changes to fp32 per 16 weights (the dec_q6r3 tail; the dec_q6r3 bits). `1`: the two half lanes are added in fp16 first (2 conversions instead of 4). `2` (default): the int8 sub-block scales are applied in fp16 too (sc/4, exact), one conversion per 32 weights, no int-to-float conversions. `1` and `2` change the numerics vs `0` and run every Q6_K matvec, T = 1 included, on the multi-column kernel, so MTP verify columns stay bit-identical to T = 1. P100 gate for `2`: MTP 73.53 -> 76.36 tok/s (+3.85%), plain decode flat, decode-path KLD vs the Q8_0 reference 0.006516 (`0`: 0.006757), top-1 about 97.9%. Prefill (T > 8, the GEMM) is not affected. No fp16 overflow below |activation| of about 130000 (bound in the header; the largest seen live is 467). While `1` or `2` is on, `P100E_MV_WRM=0`, positive `P100E_MV_VARIANT` ids and `P100E_MVWRP_Q6` have no effect on Q6_K (q6r3); `P100E_MV_VARIANT=-1` still selects the legacy kernels with the `0` tail. Any other value is ignored with a warning (the default stays). Read once. |
| `P100E_Q6_REPACK` | `0` | `1` re-orders the bits of every Q6_K (q6r3) weight once at load, in place (same bytes, same VRAM), so the matvec decodes each weight with fewer instructions (`src/fast/matvec_dec_q6x.cuh`, q6-repack). Output bit-identical to `0` (same dequantized values, same fp16 chains). Needs `P100E_MV_Q6_H16=2` (else ignored). Prefill reads the new order too. Read once at start. |
| `P100E_MV_Q4K_H16` | `0` | Q4_K (q4kr) matvec with the shorter-tail decoder `dec_q4kh` (`src/fast/matvec_dec_kqh.cuh`): one fp16 multiply-add chain per row and column instead of two, the lane add and the one conversion to fp32 fused, 4 instead of 10 instructions per row, column and 32 weights after the fp16 chain (sm_60 hot loop at 4 columns 359 -> 308 instructions, 1 column 189 -> 174; same loads). `1`: every Q4_K matvec, T = 1 included, runs the multi-column kernel `mv_wrm` with it (T = 1 then pays a separate activation quantize instead of the fused-quantize wrp kernel), so MTP verify columns stay bit-identical to T = 1. Results differ from `0` in the low bits (summation order; 3070 test max difference). `0` =. P100 speed not measured yet. Read once. |
| `P100E_MV_Q5K_H16` | `0` | Q5_K (q5kr) the same as `P100E_MV_Q4K_H16` with `dec_q5kh` (4 columns 426 -> 371, 1 column 256 -> 237). `2`: also re-orders the bits of every Q5_K weight once at load, in place (q5x, `src/fast/matvec_dec_q5x.cuh`: same bytes, same VRAM, same loads), so each 32-weight group decodes with 41 instead of 63 instructions (4 columns -> 332, 1 column -> 197); output bit-identical to `1`; prefill reads the new order too; `P100E_MV_VARIANT=-1` turns `2` into `1`. P100 speed not measured yet. Read once at start. |
| `P100E_MV_Q3_H16` | `0` | Q3_K (q3r) the same with `dec_q3h`: the bit merge in two inline-PTX LOP3 per pair (the C++ form compiled to three), the 6-bit scales into fp16 without int-to-float conversions, and the Q6_K-style fp16 scale fold (4 columns 454 -> 359, 1 column 283 -> 216). `2`: plus the q3x load-time repack (`src/fast/matvec_dec_q3x.cuh`, in place, same size and loads: 39 instead of 53 decode instructions per group; 4 columns -> 334, 1 column -> 192); output bit-identical to `1`; prefill reads the new order too; `P100E_MV_VARIANT=-1` turns `2` into `1`. P100 speed not measured yet. Read once at start. |
| `P100E_MV_Q4K_GEO`, `P100E_MV_Q5K_GEO`, `P100E_MV_Q3_GEO` | `0` | `mv_wrm` geometry id (the `P100E_MV_WRM_GEO` ids) for that format's `*_H16` path only, every T; `0` = by shape. `P100E_MV_WRM_GEO`, when set, wins. Same results, different speed. Read once. |
| `P100E_Q8_TN` | `1` | `0` turns off an alternative q8 matvec kernel variant (name guessed from the source; effect not confirmed). |
| `P100E_IQ1_BLOCKS_PER_SM`, `P100E_Q10_BLOCKS_PER_SM`, `P100E_Q20_BLOCKS_PER_SM` | `2` | Blocks per SM for those kernels. |
| `P100E_IQ1_R`, `P100E_Q10_R`, `P100E_Q20_R` | `0` (auto) | Rows per warp (2, 4 or 8). |
| `P100E_WPAD` | `0` | Extra bytes of weight padding (tests). |


### 3.5 Diagnostics and test hooks

| variable | default | who | meaning |
|---|---|---|---|
| `P100E_TOPK` | `0` | run | Print the top `N` logits of the prompt and each generated step. |
| `P100E_PRINT_LOGITS` | `0` | run | Print logits. |
| `P100E_LOGITS_DUMP` | unset | run | File: every step's logits (prompt, then each `--gen` step) appended as raw f32, for max \|diff\| / top-1 comparisons between runs. |
| `P100E_LOGITS_HASH` | off | engine | Print a hash of the logits of each step (for bit-exact comparisons). |
| `P100E_TRACE_LAYERS` | unset | engine | File: for the last row of every forward, the hidden vector after each layer's mixer and FFN (plus input and output norm), about 2 L x n_embd x 4 bytes per forward. Turns CUDA graphs off (eager steps, same numbers). Not over the network. Format: `tp_model.cu` at `trace_begin`, reader `tools/trace_layers_read.py`. |
| `P100E_DEBUG_NAN` | off | engine | Check for NaN values after steps. |
| `P100E_FAST_CHECK` | `0` | engine | Check fast-path results against the reference. |
| `P100E_WHASH` | `0` | engine | Print a hash of the loaded weights. |
| `P100E_BENCH_WARMUP` | `3` | run | Seconds of untimed warm-up before the first timed bench. `0` is off. |
| `P100E_KLD_HEAD` | decode GEMV | run | `gemm` scores KLD rows through the prefill GEMM. |
| `P100E_NVIT_TEST_OOM` | `0` | engine | Test hook: pretend the encoder is out of memory. |
| `P100E_FAKE_SEQS`, `P100E_FAKE_FATAL_AT` | unset | fake server | Used only by `p100e-server-fake` tests. |

### 3.6 Flash-Next engine (`--p100e-engine fn`, experimental)

The table describes the underlying engine. For local Qwen4, both launch paths use up to seven drafts, eight verify rows and a draft threshold of 0.7. To enable DFlash2, point `P100E_FN_DFLASH2` at a local draft model directory. The server uses Q4 drafts by default. Set `P100E_FN_DFLASH2_Q4=0` for Q8. The local server and `p100e.py start` use GPU prompt processing
(`P100E_FN_CPU_PREFILL=0`), keep CPU decode pipelining on and disable VRAM lending (`P100E_FN_LEND=0`).
With explicit slot counts the server disables adaptive placement at load. With automatic slots it sizes
the resident set first, then holds placement fixed through warm-up and generation. This reduces variation
between requests and can cost throughput. The pipeline across machines and remote experts retain their own placement policies.

To restore the previous local tuning, set `P100E_FN_ADAPT=1`, `P100E_FN_LEND=1` and `P100E_FN_CPU_PREFILL=1`
before launch. With automatic slots, leave `P100E_FN_ADAPT` unset to keep automatic sizing and fixed placement.
Forcing it to zero can require enough VRAM for all experts.

To compare greedy output, run `python tests/server/replay_test.py --port 8080` against an idle local server.
It compares token IDs and text for three interleaved prompts over three passes with `cache_prompt=false`.
Keep cache settings, model, batch shape and hardware constant. Changing them can still change responses.


| variable | default | meaning |
|---|---|---|
| `P100E_FN_KV` | `f16`, or `q8` when the context is over 32768 | KV type: `f32`, `f16` or `q8`. |
| `P100E_FN_TP` | `1` | `0` replicates dense attention and delta-net blocks instead of splitting by heads. |
| `P100E_FN_MTP` | `1` | `0` does not load the draft block. |
| `P100E_FN_MTP_FILE=<gguf>` | off | A model file without a draft block borrows the draft block of another quant of the same model: the donor's `blk.<B-1>.*` tensors join as `blk.<L>.*`. E.g. the 4-bit split-og file. Greedy output stays the trunk's. The donor must be a single (non-split) file whose draft layer holds all experts. |
| `P100E_FN_UNSPLIT_ADAPT` | on (with `P100E_FN_ADAPT=1`, `P100E_FN_ADAPT_Q4` not 0) | (fn-q3) An unsplit expert file (no `ffn_exp_map`, no cold copies) runs the adaptive residency with its only copy as the host record; rank order = expert id order when the file has none. `0`: every expert resident, or the `--slots` id ranges. |
| `P100E_FN_LM_FFN_STREAMS=K[,K..]` | `0` (off) | (fn-q3) With `P100E_FN_LM_FFN`: the big experts of a layer-major group run K at a time on K slot streams (own cuBLAS handle and buffers each; one expert's 640 x m x 2560 GEMMs fill only ~10 thread blocks); the scatter-adds stay on the rank stream in expert order, so the output bits are unchanged. Slot buffers (~4 x cap rows x (2 E + 2 FF) x 4 B + dequant scratch each) are allocated with the LM_FFN buffers per prompt; no VRAM = off with one message. P100, 3-bit file, 9.3K-token prompt, chunk 2048: K=3 28.3 -> 22.9 s (330 -> 407 tok/s), same ids. A comma list cycles per layer-major prompt (test). |
| `P100E_MV_IQ4NL` | unset = n_in % 256 != 0 only | (fn-q3) IQ4_NL rows on the iq4nl a16 kernel (raw 18-byte blocks, `matvec_iq4nl.cu`, grouped for MoE): unset = only shapes that had no fast kernel (the 3-bit file's ffn_down experts, n_in 640), `1` = every n_in % 32 == 0, `0` = never (generic GEMV / raw expert path). |
| `P100E_FN_LOOKUP`, `P100E_FN_LOOKUP_MAX` | off, `7` | Server prompt-lookup drafts (see `--p100e-fn-lookup-max`): `1` on, `0` forces off; `_MAX` = drafts per step (1..7). |
| `P100E_FN_VERIFY_ROWS` | `4` (lookup on, or `--p100e-mtp` above 3: 1 + the larger of the two) | Rows of the longest verify batch fn_model can roll back (4..8). With `P100E_FN_MTP_ROWS` (2..8) the larger of the two wins. Each row above 4 adds one delta-net state and conv snapshot per layer in VRAM. Verify batches of 5..8 rows run attention on the decode kernel and stay on the T <= 8 GEMV kernels, so their rows have the T = 1 bits. |
| `P100E_FN_LAYERS=N` | unset | Server test only: load the first `N` layers plus the draft block (as `p100e-fn-run --layers N --layers-mtp`). The output is not a usable model. |
| `P100E_FN_DRAFT_VOCAB=<file>` | the shipped list, found next to the program | Unset: `qwen38_fr65k.txt` is looked up in `<exe dir>/draft_vocab/`, `<exe dir>/../tools/draft_vocab/` and `<exe dir>/../../tools/draft_vocab/`; not found = full head, no error. `0` = full head. The MTP draft's LM head scores only a frequent-token subset (FR-Spec): the first `P100E_FN_DRAFT_VOCAB_N` ids of the file (one id per line, most frequent first; `#` header lines with `vocab_hash` / `vocab_tokens` are checked against the GGUF, a mismatch keeps the full head). The rows are a copy of `output.weight`'s rows on rank 0 (65536 rows: about 0.13 GiB with this model's head). The verify still runs the full head, so greedy output is unchanged; only draft acceptance can drop. Shipped list: `tools/draft_vocab/qwen38_fr65k.txt` (counted locally, `tools/draft_vocab_count.py`). Notes: |
| `P100E_FN_DRAFT_VOCAB_N` | `65536` | Rows of the subset head (rounded down to a multiple of 64). |
| `P100E_FN_DRAFT_VOCAB_CHECK=1` | off | Debug: every subset draft also runs the full head; `generate_mtp` prints how many picks matched. Slower. |
| `P100E_FN_GPU_ARGMAX` | `1` | `0` turns it off. On: takes greedy picks on the GPU and copies back only the token ids: every MTP draft, every `generate_mtp` verify row and `forward1_argmax` (plain greedy decode), instead of copying the logit rows (1 MB each) to the host. Same ids (same rule: first index of the largest value). Off when `P100E_FN_RUN_HASH=1` or with `--ref` dumps (logits wanted); server sampling and logprobs use their own full-logits path and are not changed. |
| `P100E_FN_QSA` | `1` | `0` forces dense attention instead of the sparse (indexer) path. |
| `P100E_FN_QSA_FORCE` | `0` | `1` forces the sparse path. |
| `P100E_FN_KV_VRAM_CELLS=N` | unset (`0`: every cell in VRAM) | KV streaming (QSA models only). Each QSA attention layer keeps only `N` cells of K/V in VRAM (rounded up to the block ratio, at least the QSA window + `--max-t` + 2 blocks; `N` >= the context = off); the K/V of every cell lives in pinned host RAM. The VRAM cells are a cache of 4-cell blocks: the first `N` cells in place (so short contexts run the dense code on the same rows), then a ring of the most recent blocks (`P100E_FN_KV_RECENT` cells, default `N/4`), the rest the most-selected blocks (decayed indexer selection counts, refreshed every `P100E_FN_KV_REFRESH`=16 decode forwards, at most `P100E_FN_KV_REFRESH_CAP`=128 blocks per refresh, uncapped right after a prompt; the counts come back without a sync). Decode / MTP verify first copies the selected cells that are not cached from host RAM into a small VRAM buffer in one wide pass over PCIe (`P100E_FN_KV_GATHER=0`: read them in place through mapped memory instead, latency bound and slower); prompt chunks (more than 4 rows) copy all of the layer's rows into one shared prompt window (`n_ctx` cells, one layer at a time; `P100E_FN_KV_STREAM_WIN=0` drops the window and reads over PCIe instead). Same K/V bytes and the same arithmetic as the all-in-VRAM cache, so the same logits bits (checked with `P100E_FN_QSA_SORT=1`, see below). The byte plan counts it (VRAM: cache + window; pinned RAM: all cells), so `--slots auto` gives the freed VRAM to experts. Hit rates printed at exit. Notes: |
| `P100E_FN_MC_EXTRA_KV_CELLS=N` | unset (`min(P100E_FN_KV_VRAM_CELLS, 2048)`) | n_seq > 1 only (docs/FN_MULTICHAT.md section 13): the VRAM KV cache cells of slots 1.. (slot 0 keeps `P100E_FN_KV_VRAM_CELLS`; `<= 0` = same as slot 0). The extra slots' pinned host kh / vh stay full size; a smaller cache only refreshes its own hot set more often. |
| `P100E_FN_QSA_SORT` | `0` | `1` puts the chosen QSA blocks in block order. Default: the order the selection kernel's atomic counter hands out, which changes from run to run (same cells, different summation order: the known QSA nondeterminism above about 300 cells). With `1` runs are bit-reproducible. |
| `P100E_FN_QSA_SEL_SUM` | `0` | Test: prints at exit an order-independent checksum of every (query position, selected cell) pair. |
| `P100E_FN_QSA_SPLIT` | `0` | `1`: decode / verify rows (T <= 8) of the sparse QSA attention run split over the selected cells (`attn_split_k`: blocks of 128 cells, warp per cell for K and V, online-softmax merge in `attn_split_combine_k`) instead of one block per (4 heads, row) walking all 2051 V rows serially. Same cells, other summation order: not bit-identical (3070 forced-sparse gate: logits max abs diff 0.009, same argmax and ids; the no-SORT run-to-run drift is 0.046). P100: the attention kernel 1.3 ms -> 0.085 ms per layer per verify, ~20 -> ~1 ms GPU per verify step past 2K context. Notes: |
| `P100E_FN_KV_DEDUP` | `0` | `1` (KV streaming with the miss gather): a cell missed by several rows of a verify batch crosses PCIe once (per-device owner table, 8 B per context cell). Bit-identical. P100 microbench: miss gather 286 -> 85 us per layer at 63% hits. |
| `P100E_FN_QSA_PROF` | `0` | `1`: rank-0 GPU time of the attention layers' sub-phases per decode / verify forward (events, one sync per forward), the host time of `kvs_begin` and the KV hit rate; printed by `p100e-fn-run` ladder runs (`P100E_FN_RUN_LADDER=1024,8192,..`, `P100E_FN_RUN_ARMS=0,S,D,SD`, `P100E_FN_RUN_ARMS_ROTATE=0`). |
| `P100E_FN_ADAPT` | `1` | `0` turns off adaptive expert swapping. `P100E_FN_ADAPT_EVERY`, `_MAX`, `_MIN` tune it. |
| `P100E_FN_PIN` | `1` | `0` uses pageable host memory (for PCs short on RAM). |
| `P100E_FN_STAGE_MB` | engine default | Staging buffer size in MiB. |
| `P100E_FN_PREFETCH_T` | engine default | Prefetch threshold in rows. `0` is off. |
| `P100E_FN_DECODE_PREFETCH` | `0` | `1` prefetches predicted experts during decode and MTP verify (forwards of at most 4 rows, where `P100E_FN_PREFETCH_T` never applies). When layer L routes, layer L+1's router is also applied to layer L's FFN input (same sync). The predicted experts of L+1 that are not resident are copied over PCIe on the copy stream, behind layer L's own copies, while L's FFN and L+1's mixer and attention / DeltaNet run. Layer L+1's FFN uses those copies and stages only the rest. Same expert bytes and kernels, so the output bits are the same as `0`. Copies into two small buffers of its own (double-buffered by layer parity, each `_MAX` records of the largest host record, else 4 x K; about 2 x 26 MiB on the 3070 test), never the prompt prefetch arenas, so it works together with `P100E_FN_LEND`; a predicted expert already in a lent slot is not copied. Not used with `P100E_FN_CPU` or the remote expert tier (fn-rexp). Prints copied vs used records at exit. Notes: |
| `P100E_FN_DECODE_PREFETCH_K` | `expert_used_count` (10) | Predictions per row (1..32). More finds more of the misses but copies more experts that are not used. |
| `P100E_FN_DECODE_PREFETCH_MAX` | same as `_K` | Most records copied ahead per layer (per GPU). Taken best-first across the forward's rows, so an MTP verify batch (2-4 rows) copies each row's best few, not rows x K. `0` = no cap (measured slower for verify). |
| `P100E_FN_DECODE_PREFETCH_SKIP` | none | Comma list of layers never prefetched (layers where prediction is poor). |
| `P100E_FN_PRED_STATS` | `0` | Diagnostic. `1` measures, per layer, how well an early router predicts the experts that miss (not resident): layer L+1's router on layer L's FFN input, and a layer's own router on its attention input. Recall at top 10 / 20 / 30, wasted copies per token, split into decode/verify forwards and prompt rows. Printed at exit. Adds a sync per layer (slower; output unchanged). |
| `P100E_FN_LAYER_MAJOR` | `0` | `1` runs a prompt of more than one chunk layer by layer: every chunk (in order) through layer 0, then layer 1, and so on, so each layer's host experts cross PCIe once per prompt instead of once per chunk (one prefetch per layer kept for all chunks). Used by `p100e-fn-run`, `generate_mtp` and the server's Flash-Next prefill (text; images stay chunk-major). The prompt's wide residual rows (40 KiB per token per GPU) live in VRAM when they fit with 256 MiB to spare, else in pinned host RAM; `2` forces pinned host. Same logits bits as `0` for the same chunk size (with `P100E_FN_ADAPT=0`; adaptive swaps between chunks change which copy of an expert a chunk uses). Refused, with one message, in pipe mode (fn-pipe), with the remote expert tier (fn-rexp) and with `--ref` dumps. Notes: |
| `P100E_FN_LEND` | on, except with `--p100e-fn-pipe-nodes` / fn-pipe and the remote expert tier (fn-rexp), where it stays off unless `=1` | `0` turns it off. P100 (140 GB Q4, MTP 3, with the draft head, GPU argmax and adapt cap 8): 26.7 tok/s vs about 20.4 off (warm page cache). On: lends the two prefetch arenas (prompt-only VRAM) to the expert cache during decode: between prompts they hold copies of the host records of the hottest non-resident experts (per layer, round-robin over the layers; adaptive layers rank by routed-row counts, others by the file's rank order), so those experts are computed in place instead of staged over PCIe. Filled on a lowest-priority stream at the first decode / MTP-verify forward after a prompt (a slot is used only once its copy has landed); handed back (reclaimed) before the next prefetch writes an arena (a prompt chunk of `P100E_FN_PREFETCH_T` rows or more, chunk- or layer-major); lent slots are re-ranked by routed-row counts at each adapt step (with `P100E_FN_ADAPT=0`: every `P100E_FN_ADAPT_EVERY` decode forwards, from lending's own decode counts). The same record bytes as staging, so the same logits bits as `0`. Needs the arenas: nothing to lend with `P100E_FN_PREFETCH_T=0` or `--max-t` below it. No extra VRAM. Stats at exit (slots, fills, reclaims, share of non-resident decode rows served). Works with `P100E_FN_DECODE_PREFETCH` (which has its own buffers since fn-speed-int and skips lent experts). Notes:, |
| `P100E_FN_LEND_MISS` | `0` | `1` (needs `P100E_FN_LEND`): a decode / MTP-verify miss is copied into a lent slot instead of the staging arena (same bytes, same copy stream), so the expert is a hit the next time it is routed. Victim: a free slot, else the landed slot with the lowest decayed routed-row count x record bytes, never one this layer's forward reads, and only if it is worth less than the miss (LFU with decay). With it the post-prompt refill is capped by `P100E_FN_LEND_REFILL` (default `0`: free slots fill from the misses). Same logits bits as `0` (3070 hashes). Stats at exit ("misses cached in a slot"). P100 (1,151-token CSV prompt, 128 tokens): +6.4 % with ADAPT=0 (42.0 -> 44.7 tok/s), +7.1 % in live config (62.9 -> 67.4). Notes: |
| `P100E_FN_LEND_REFILL=N` | all slots; `0` with `P100E_FN_LEND_MISS=1` | Lent slots refilled from host RAM after a reclaim (the first decode after a prompt of `P100E_FN_PREFETCH_T` rows or more). `9999` = all together with `LEND_MISS`. |
| `P100E_FN_LEND_TRICKLE=K` | `0` | after the post-prompt fill, every decode / verify forward copies up to `K` more of the best not-yet-lent experts into slots that are still free (same copy stream and landing rules as the fill). With `P100E_FN_LEND_MISS=1` and the CPU pool on, misses go to the pool and never reach the slots, so without this (or `LEND_REFILL`) the lent slots stay empty: 0 record copies in 47 h on a P100 pair. Copy cost then grows with the answer length instead of 1.7 GiB per card after every prompt. |
| `P100E_FN_LEND_HYST=X` | `1` | a refresh swap of a lent slot needs the candidate's routed-row count above the lent expert's count times `X` (a lent expert that became resident is always replaced). `1` = the plain rule (any more-routed candidate). P100 with `LEND_REFILL=9999`: 17,000-19,000 refresh swaps per card in a 90 s test (about 45 GiB over PCIe). |
| `P100E_FN_LEND_PQ` | `0` | `1`: the lent-slot fill takes slots from a priority queue over the layers keyed by the next candidate's routed-row count x record bytes (equal values pop in the round-robin order). Same bits. P100 CSV: +1.7 % (ADAPT=0), +3.6 % (live config); nothing on top of LEND_MISS. |
| `P100E_FN_LEND_PCOUNT` | `0` | `1`: prompt rows also count into lending's per-layer routed-row counts (non-adaptive layers; adaptive layers already count them), which rank the fill, the refresh and the miss victims. Same bits. P100 CSV with LEND_PQ: +5.6 % (ADAPT=0), +2.7 % (live); 3070 synthetic prompt -3.5 %. |
| `P100E_FN_SPLIT_LAUNCH` | `0` | `1`: a decode / verify layer's resident and lent experts run as their own batch (own small table buffer) queued right after the first staged batch's copies, so they compute while the copies land; the rows are renumbered but the combine keeps expert order (same bits). P100: no gain (-1.1 % ADAPT=0, +0.2 % live config); keep off. |
| `P100E_FN_PROMO_THREADS` | unset (`0`) | `N` (1..8) reads adaptive promotions with N reader threads, each with its own unbuffered handle (Windows `FILE_FLAG_NO_BUFFERING`, Linux `O_DIRECT`), each slice's page-aligned span straight into the pinned ring entry. Unset: one thread that first pages the slices in through the mapping (`PrefetchVirtualMemory`, which fills and churns the page cache - the PLE table lives there) and then reads them unbuffered. Same bytes either way. `P100E_FN_PROMO_STATS=1` prints the read totals at exit (always printed when `N` is set). 3070 test: an expert reads 2x faster (915 vs 465 MB/s), but 3x more promotions then land and decode drops (74 -> 41 tok/s); use it only with `P100E_FN_ADAPT_CAP` (cap 8: 77.7 vs 82.5 unset, same promotions). Notes: |
| `P100E_FN_FOLD_MIN`, `P100E_FN_FOLD_MAX` | `16`, `48` | Row range for the fold kernels. |
| `P100E_FN_ATTN_T` | `5` | Row threshold for attention kernels. |
| `P100E_FN_ATTN_FAST` | `0` | `1` runs dense decode / MTP-verify attention (fewer rows than `P100E_FN_ATTN_T`) on an online-softmax kernel with 16 warps over the keys instead of the serial reference kernel. Not bit-identical to `0` (fp32 rounding: max abs diff under 5e-7 in `tests/ref_attn_fast_test.cu`). About 10-40x faster per call at 0.5K-8K keys on a 3070. |
| `P100E_FN_GRAPHS` | `0` | `1` replays the fixed-shape dense parts of each decode / MTP-verify / draft-block forward (rows <= the verify rows) as CUDA graphs, one per layer, part, row count and GPU: hc_mix + delta net (or the attention projections), the attention output, the mixer allreduce add + hc_combine + FFN hc_mix + router + route_k + id copies, and the FFN allreduce add + hc_combine. Captured on the third use, then replayed. The attention core (it reads the position), PLE, the FFN, the allreduce copies and all host work stay eager. Same kernels in the same order on each stream: bit-identical (3070 hashes at 1, 3, 4 and 8 rows, KV streaming, MTP). A failed capture prints one line and runs eagerly from then on. Exit line: graphs captured and replays. P100 live config: +1.6 % CSV, +1.7 % story tok/s, same output text; 336 graphs, 29 ms to capture. notes |
| `P100E_FN_AR_FLAG` | `0` | `1` (two GPUs, needs `P100E_FN_GRAPHS=1`): the two exchanges per layer of a decode / verify / draft forward (rows <= 8) become peer stores + a flag spin inside the segment graphs: the publish ends the mixer's graph (and is one eager launch after the FFN), the wait + add opens segments 2 / 3. No event hops, no cudaMemcpyPeerAsync, ~10 fewer host calls per exchange. Same add: bit-identical (3070 hashes plain and MTP, P100 CSV ids). P100 live config, p100e-server, 6 ABBA pairs: time per decode step CSV -2.6 % (median -1.4 %), story -3.0 %, 18K chat +2.3 % (noise; no gain shown at long context). A timed-out wait turns it off for the run and fails that request. notes |
| `P100E_FN_AR_TIMEOUT_MS` | `2000` | Spin bound of a `P100E_FN_AR_FLAG` wait. |
| `P100E_FN_AR_CTL=<file>` | unset | A/B only: `P100E_FN_AR_FLAG` 0 / 1 read from the file at a forward's first layer when the file changes (one server load times both). p100e-fn-run `P100E_FN_AB` arms: letter `F`. |
| `P100E_FN_AR_TEST_DROP=N` | `0` | Fault injection (tests): rank 1 skips its N-th and later publishes, so the watchdog fires. |
| `P100E_FN_GEMM_T` | `0` (engine picks 64) | Minimum rows for GEMM. |
| `P100E_FN_GROUPED`, `P100E_FN_HOST_ROUTE`, `P100E_FN_GDN_REF`, `P100E_FN_LOAD_PREFETCH`, `P100E_FN_PLE_PREFETCH` | see source | Kernel and loading options. |
| `P100E_FN_CPU_PREFILL` | `0` (off) | CPU share of prompt chunks. `1` = chunks up to 3072 rows, `N` > 1 = chunks up to N rows. Works without `P100E_FN_CPU` (then only prompts use the pool; decode is untouched) and with it. In a prefetched prompt chunk (`P100E_FN_PREFETCH_T` rows or more, chunk- or layer-major) the rarest non-resident host experts of the next layer are left out of the arena copy; the pool computes their routed rows (all of them, no row cap) while the GPU runs the rest. Rarity: each layer's routed prompt rows, decayed over about 8K tokens (before the first prompt: the file's rank order). Share: `P100E_FN_CPU_PREFILL_SHARE=auto` (default) takes experts while the pool's predicted time (calibrated at load: seconds per expert + per row, scaled by measured / predicted) stays under the PCIe time of the records still copied (PCIe speed from a warmed-up probe, then from the timed arena copies); a number 0..1 takes that fixed share of the candidates. `P100E_FN_CPU_PREFILL_FEEDBACK=1` (off) also scales that budget down when a GPU finished its part before the pool and up when the compute waited for an arena copy (3070: it only ever scaled down and lost most of the chunk-major gain). Layer-major counts each chunk's job. A left-out expert the pool cannot run (layout) is staged. Pool threads: `P100E_FN_CPU_WORKERS`. Not bit-identical to `0` (CPU int16 activations): 3070 8-layer 2K, prompt-row max \|logit diff\| 0.018, the same size as changing the GPU chunk 512 -> 256. 2x P100 (live config, warm): layer-major 1K / 2K / 4K +36% / +3% / +0.5%, chunk-major 2K +144%; decode per MTP step unchanged. Ignored with fn-rexp and fn-pipe. Stats at exit. Notes: |
| `P100E_FN_CPU_PCIE=auto` | off | Starts at 0.25, then sets the share of missed experts sent over PCIe from a measured upload speed and the CPU pool's time per expert, between 0 and 0.6, at most 3 changes. A number keeps a fixed share. |
| `P100E_FN_CPU_Q8=1` / `=2` | `0` (int16) | CPU pool activations as int8: `1` = one scale per 32 values (ggml Q8_0 style, 32-wide vpmaddubsw + vpmaddwd) for q4kr / q4r gate-up and q4r down; `2` = gate / up (Q4_K) with one scale per 256 (Q8_K style, sub-block sums in int32, one FMA per 256 weights). Other layouts keep int16. Changes bits (int8 rounding); for the accuracy numbers. |
| `P100E_FN_CPU_K16=1` | off | CPU pool, with `Q8=0`: gate / up (Q4_K) activations stay int16 with one scale per 256 values; the 6-bit sub-scales are folded into the int16 weight codes, one FMA per 256 weights. Down unchanged. Not bit-equal to the default (activation rounding per 256 instead of per 32). |
| `P100E_FN_CPU_FAST=1` | off | CPU pool, with `Q8=0`, `K16=0`: the default int16 per-32 numerics (same integer block sums), float scaling batched over 8 blocks (vphaddd fold), signed Q4_0 codes. Equal to the default up to float summation order. |
| `P100E_FN_CPU_PF=B` | `0` | CPU pool software prefetch, `B` bytes ahead of each weight row (one prefetch per 64 B line). |
| `P100E_FN_CPU_SMT=1` | off | CPU pool worker list continues on the SMT siblings of the worker cores (with auto workers: two per core but the first). |
| `P100E_FN_AB_CPU=arm,arm` | off | Test (`p100e-fn-run`, `--mtp k`): like `P100E_FN_AB`, but the arms are CPU pool modes switched in one load: `i16`, `fast`, `k16`, `q8`, `q8k`, each with optional `+pf<B>`, `+spin<us>`, `+smt`. `P100E_FN_CPU_ARMS=...` (with `--mtp 0 --gen N --logits-out F`): the same arms in plain greedy, logits to `F.<arm>`. |
| `P100E_FN_PROFILE=path` | off | Loads the expert order from `path` when it fits the model, and saves the learned order there at exit and every 8 finished requests. |
| `P100E_FN_OWNER=heat` | off (id parity) | Two or more GPUs: deals the experts to the GPUs by heat (the file's `expert_split.rank_order`, or the `P100E_FN_PROFILE` order) in a snake order (0,1,1,0,...) instead of by expert id. With `P100E_FN_ADAPT=0` the hottest experts fill the resident slots of both GPUs and the rest are dealt to the host sets; with adaptive residency it picks each expert's owner. Every expert must have a hot copy (else that layer keeps parity). Changes which GPU sums which expert, so the last bits change (and `P100E_FN_TAIL_SKIP` drops fewer experts, since more are resident); with `P100E_FN_COMBINE0=2` the bits do not depend on it. Off in pipe / remote-expert modes. Notes: |
| `P100E_FN_MISS_BALANCE=1` | off | Two GPUs, decode / verify forwards: after routing (and after the CPU pool's pick) each staged miss goes to the GPU with fewer staged bytes this layer (ties: the owner); the other GPU copies it from the owner's pinned host record. Changes the last bits unless `P100E_FN_COMBINE0` is on (then exact). |
| `P100E_FN_COMBINE0=1\|2` | off | Two GPUs: rank 1's expert output rows go to rank 0, which combines every token's rows in ascending expert id (one combine) and adds the shared expert; rank 1 gets the sum by one copy instead of the FFN allreduce. The FFN output then does not depend on which GPU ran which expert. `1` = decode / verify forwards, `2` = every forward (test: prompt rows cost about 5x the allreduce bytes). Changes the last bits vs off. |
| `P100E_FN_OWNER_STATS=1` | off (on with the three above) | Prints at exit: staged experts per decode layer-step (and on the busier GPU), resident share of the routed rows, miss-balancing moves. |
| `P100E_FN_TIME`, `P100E_FN_LOAD_DEBUG`, `P100E_FN_ADAPT_DEBUG` | off | Timing and debug output. |
| `P100E_RAM_RESERVE_MB` | `12288` Windows, `6144` Linux | RAM the byte plan leaves to the OS and other programs. A load whose pinned host memory would cut into it is refused (needed vs available vs reserve). `p100e-fn-run --ram-reserve-mb N` sets it per run. |
| `P100E_FN_HOST_FREE_MB`, `P100E_FN_GPU_FREE_MB` | measured | Test overrides for the byte plan: available RAM, and a cap on free VRAM per rank (comma separated MiB). |
| `P100E_FN_MTP_TAU=t` | `0.5` | `0` = always k drafts. Adaptive MTP draft length. The first draft is always checked; draft j > 0 only while the product of the draft head's top-1 probabilities (softmax over the draft head's rows, a new GPU kernel after the argmax) stays >= t; the draft that falls below is dropped and the chain stops (the 27B's `--p100e-mtp-tau` rule). `p100e-fn-run` and the server (`engine_fn::draft()`, which also reports `draft_probs()`). Greedy output is unchanged (only fewer drafts are verified). P100 (live config, MTP 3): t = 0.5 gives free text +15 % (33.7 vs 29.4 tok/s, 3 chat prompts) and keeps CSV (43.6 vs 43.1). Notes: |
| `P100E_FN_MTP_ROWS=n` | `4` | Verify rows per batch, 2..8 (MTP drafts per step up to n - 1; the server's `--p100e-mtp k` needs n >= k + 1). Each extra row adds the delta-net rollback snapshots: 108 MiB on one GPU, 54 MiB per GPU on two. Verify forwards (T <= n) keep the decode attention kernel (rows bit-equal to T = 1). Worth it only with `P100E_FN_MTP_TAU` and on structured text (CSV, code). The verify row count is shared with the lookup drafts (opts::verify_rows). |
| `P100E_FN_MTP_STATS=1` | off | Debug: every MTP draft also runs the full LM head; `generate_mtp` prints one `mtpdbg` line per verify step (accepted count; per draft its full-head probability and whether the full head picks the same token; at the first miss the trunk token's rank and whether it is in the cut set). Summarize with `python tools/mtp_stats.py <log>`. Slower drafts; output unchanged. |
| `p100e-fn-run --prompt-files a,b --mtp-list 0,3,5 --tau-list 0,0.5` | - | One load, every (prompt, k, tau) on a fresh context; k = 0 is plain greedy and the reference for the printed `ids IDENTICAL / DIFFERENT`. |
| `P100E_FN_MTP_FORCE_ACC` | unset | Test hook: MTP accept counts cycle through this list (the output is then not greedy). |
| `P100E_FN_RUN_HASH` | `0` | `p100e-fn-run`: print a hash of every returned logit row (bitwise identity checks). |

**Flash-Next hybrid pipeline (`p100e-fn-run`).** `--net-nodes host0:port,host1:port --net-node 0\|1 --pipe-layers k\|auto` (or `--pipe-split a,b`): node 0 loads layers 0..k-1 + the embedding and serves them; node 1 loads layers k..47 + head + MTP draft block and runs the prompt and generation (`--mtp` works across the pipe). Per forward one command goes 0 <- 1 and the residual rows [T][4][2560] f32 come back. `--slots a,b\|auto` sets resident experts per layer per local GPU (`auto`: fill each GPU). `--pipe-plan "F0a,F0b:H0/F1a,F1b:H1"` prints the byte plan offline (MiB of free VRAM per GPU and available RAM per node). The server takes `--p100e-fn-pipe-nodes a,b`, `--p100e-fn-pipe-layers k\|auto`, `--p100e-fn-slots a,b\|auto` and is then node 1; node 0 is `p100e-fn-run --net-node 0`. Images are not supported over the pipe.

**Flash-Next remote expert tier.** Node 0 (`p100e-fn-run`) runs the whole model; node 1 (`p100e-fn-expert-server`) holds extra Q4 experts on its GPUs and computes them, one TCP round trip per layer per forward. Off unless `--rexp-listen` is given; off = bit-identical to the CPU expert path.

| Flag / variable | Default | What it does |
|---|---|---|
| `p100e-fn-run --rexp-listen host:port` | off | Node 0 listens there (host `0.0.0.0` = every interface) and waits for the expert server. |
| `--rexp-max-t N`, `P100E_FN_REXP_MAX_T` | `4` | Forwards of at most N rows use node 1 (decode, MTP drafts, MTP verify). Bigger prefill chunks stay local. |
| `--rexp-sum`, `P100E_FN_REXP_SUM=1` | off | Node 1 sends one weighted sum per row instead of one row per (row, expert) pair: ~4x fewer reply bytes on a verify step, output not bit-equal to the per-pair replies (summation order). |
| `--rexp-connect-s S` | `1800` | How long node 0 waits for node 1 to connect / finish loading. |
| `P100E_FN_REXP_ADAPT=0` | on with `P100E_FN_ADAPT` | Node 1's set follows node 0's routing counts (SWAP between forwards, landed swaps reported in replies). |
| `P100E_FN_REXP_ADAPT_MAX`, `_CAP` | `4`, `96` | Swaps per layer / per adapt step. |
| `p100e-fn-expert-server <gguf> --connect host:port` | required | Node 1: the same GGUF file (size + tensor table checked). |
| `--devices 0,1`, `--slots a,b\|auto` | `0`, auto | GPUs and experts per layer per GPU (auto: fill after buffers + margin). |
| `--swap-gpus 0\|0,1\|none` | `0` | Positions in `--devices` that take swaps; the others hold a fixed set loaded once (the 1660 sits on PCIe x4). |
| `--margin-mb N` | `384` | VRAM left free per GPU. |
| `--no-keepalive` | keep-alive on | Without the keep-alive kernel a GeForce card idles in P8 between requests (3070: 210 MHz core, 405 MHz memory; 2.1 ms instead of 0.24 ms of GPU time per request). |
| `--once`, `--verbose`, `--connect-s S` | | Exit after one session; per-GPU timing; connect retry window. |
| `p100e-fn-run --plan "F0,F1:H"` | | One-process byte plan offline for F0, F1 MiB free VRAM and H MiB available RAM (with `--slots`, `--ctx`, `--max-t`, `--ram-reserve-mb`). |
| `P100E_FN_LOAD_DEBUG=2` | off | VRAM after every dense upload (byte plan checks). |
| `P100E_FN_PLE_ASYNC=1` | off | PLE rows: Linux asks for every row's page at once (madvise WILLNEED) instead of one page fault at a time, the prompt prefetch thread does the same, and `generate_mtp` asks for each verify row's PLE rows as soon as its draft is known. Same output bits. |
| `P100E_FN_REXP_EARLY_SHARED=0` | on with the tier | Node 0 runs the shared expert's matvecs while it waits for node 1 (its add stays after the combine; same bits); 0 = after the reply. |
| `p100e-fn-expert-server --no-threads` | threads on | Without it each extra GPU is issued and drained by its own spinning worker thread, so both GPUs work at once (localhost: 0.82 -> 0.41 ms per request). |
| `P100E_FN_TIME=1` | off | Now also prints `fn time mtp T=..` per draft-block pass (mtp_in, the layer phases, mtp_head). |
| `P100E_FN_TIME=2` | off | The same phase report without the device-wide sync per phase: events on rank 0's stream, phases = gaps on its GPU timeline (a host wait lands in the phase whose work waited). |
| `P100E_FN_ADAPT_ASYNC=1` | off | Promotions copy + pack on a lowest-priority stream; the old expert leaves the maps at once, the new one joins when its copy is done. Removes the stall in the first pass after an adapt step but not the PCIe bytes (on the x4 1660 the stall moved into the next FFN's staging; untimed 27.8 vs 26.1 t/s). |
| `P100E_FN_ADAPT_LAG=N` | `0` (off) | delayed landing rule. A promotion issued in window w joins the maps at the start of window w + N, never earlier, and the host waits for its copy then only if it is still in flight; lent-slot copy groups follow it too (fill group i at w + N + i / `P100E_FN_ADAPT_LAG_LEND_G`, default 2). A window = one forward, one layer-major prompt call or one layer step of it. Off = join as soon as the copy is seen done (PCIe timing). The Q4 path never waited for copies, so there is no stall to remove: P100 live config, LAG=2 vs off equal once the resident set has converged (see notes), 0 copy waits in 4488 landings. With a fixed `P100E_FN_CPU_PREFILL_SHARE` the ids are reproducible across processes (3070); the auto CPU prompt share is a separate run-to-run source. `p100e-fn-run P100E_FN_AB` arm letter `L<n>`. Notes: |
| `P100E_REXP_SPIN_US=N` | `0` | Both remote-tier ends spin up to N us on non-blocking reads before sleeping in poll (localhost: node 0 waited 0.61 -> 0.24 ms per request, node 1 0.62 -> 0.37 ms). Costs a busy core on each side while waiting. |
| `P100E_FN_PROF_HC=1` | off | GPU time of each hc_mix kernel on rank 0 (events between them), averages printed at exit. |
| `P100E_FN_ADAPT_CAP=N` | `8` | Promotions per rank per adapt step, the biggest gains of all layers first (0 = only `P100E_FN_ADAPT_MAX` per layer). Bounds the PCIe bytes of each adapt step. |
| `P100E_FN_ADAPT_Q4` | auto: on when `P100E_FN_ADAPT=1` and the 4-bit host set fits the RAM reserve (one-process loads; fn-pipe stays 2-bit unless `=1`) | Adaptive residency in pure 4-bit (fn-adapt-q4). The host pins the Q4 copy of every own expert and loads no 2-bit cold copy. Misses are staged and computed at Q4. A promotion is one host -> slot copy of the already packed record on a low-priority stream (no GGUF read, no ring, no pack). Every expert that runs is Q4, so the logits match `P100E_FN_ADAPT=0` bit for bit. `=1` requires it (the load fails if RAM is short), `=0` = the 2-bit cold copies. Cost: all experts x the Q4 record in pinned RAM (the split Q4 file, 48 layers: about 63 GiB, vs about 35 GiB for 2-bit and 46.5 GiB for ADAPT=0 at slots 66,68) and bigger prefetch arenas. The exit line prints the 2-bit rows computed (0 in this mode). Notes: |
| `P100E_FN_REXP_HALF=1` | off | Sum mode only: node 1 sends its per-row sums as f16 (half the reply bytes; localhost max logit diff 0.275 vs 0.277 for f32 sums, same ids). |
| `p100e-fn-expert-server --no-one-copy` | one copy on | Without it each GPU's request inputs (x rows, gather index, tables) go up in one copy instead of three (localhost 0.48 -> 0.38 ms per request). |
| `p100e-fn-hc-bench <gguf> --dev N` | | The two hc_mix matvecs alone, T = 1..4 (3070: 19-30 us each; 1660: 30-53 us). |
| `P100E_FN_HC_TILE=1` | off | hc_mix's Q8_0 down matvec (10240 -> 320) as 8-row tiles x 8 K slices with the activations in shared memory, then one fixed-order reduce (src/fn_hc_kernels.cuh). Other summation order. 3070 at T = 4: 23.2 vs 29.9 us; 1660: slower (49 vs 43 us); P100 unmeasured (`p100e-fn-hc-bench --dev N` prints both). |
| `P100E_FN_HC_Q8N=1` | off | hc up (and other narrow Q8_0 rows, e.g. the shared-expert down 640 -> 2560) kept as Q8_0 in a [qs][d] plane layout instead of the f16 copy: 352 instead of 640 bytes per hc-up row, ~300 MB less VRAM per GPU (lent slots grow into it). The GEMV rounds each weight through f16 exactly as the copy (half-math dequant, `P100E_FN_HC_Q8N_DQ=0` the float path) and follows float_gemv's order: same bits (3070 and P100 memcmp, Flash-Next hashes). T > 8 dequantizes to the same f32 for cuBLAS. `P100E_FN_HC_Q8N_RPW` rows per warp (8), `P100E_FN_HC_Q8N_SILU` (1) folds silu_scale into it. P100 T = 4 up incl. silu 34.0 -> 27.5 us. |
| `P100E_FN_HC_F16S=1` | off | Narrow f16 rows (the hc-up f16 copy, PLE) at T <= 8 on fnhc::f16s: x staged once per block of 8 warps x `P100E_FN_HC_F16S_RPW` (4) rows instead of re-read per row; float_gemv's order, same bits. |
| `P100E_FN_HC_TAIL=1` | off | hc_mix's hc_mixed_k + dot_rows_k (inject) as one launch of 1024-thread blocks; same per-element / per-block code, same bits. |
| `p100e-fn-hc-bench <gguf> --head` | | The LM head (output.weight, all rows, T = 1..4) and the 65536-row draft head size (T = 1) through fast::matvec. Without `--head` the hc bench now also times q8n and f16s against the f16 path (BITS EQUAL / max diff). |
| `p100e-fn-expert-server --merge-gu` | off | Gate and up groups in one grouped launch per column width (2 launches instead of 4; same bits). |
| `p100e-fn-expert-server --spin-sync` | off | cudaDeviceScheduleSpin on node 1's GPUs: stream syncs spin instead of yielding. With --merge-gu: localhost 0.38 -> 0.34 ms per request. |
| `P100E_FN_REXP_MIN_PAIRS=N` | `0` | Layer passes with fewer than N remote pairs skip node 1 and use the host path (changes output: the host path computes the 2-bit cold copies in adaptive mode). |
| `P100E_FN_PROMPT_TIME=1` | off | One line per layer-major prompt, `fn prompt time N= nc= at= prompt#= NC= LM_FFN=: wall, phases ...` (a device sync per phase, summed over the pass: pf_issue, hc_mix, attn / gdn, allreduce, route, pf_wait, ffn_gpu, ffn, stage, adapt, ffn_big, mtp_catchup), the grouped-expert GPU ms per rank, rank 0's attention split (projections + store, indexer + select, window copy, attention, output projection), host expert / KV window bytes, CPU pool wait. engine_fn adds the conversation-cache restore time and each prompt segment's wall time. Profiling only (the syncs cost a little). Notes: |
| `P100E_FN_GROUP_REM=1` | off | An expert's rows left after its full groups of 4 (n mod 4) run as one grouped launch of 3 or 2 columns instead of single columns, in every forward (prompt, decode, verify). Same bits (a column's sums do not depend on the group width; `p100e-fast-moe-gemv-test --bench-nc` PASS for q4_k, q4_0, iq2_s). P100 per column: q4_k single 2.50 us, NC 3 1.38, NC 2 1.59. Prompt expert time -1.5 to -4%. |
| `P100E_FN_MTP_PF=1` | off | A layer-major prompt's draft-block catch-up prefetches the draft block's host experts once into an arena for all chunks (as a trunk layer) instead of staging them per chunk. P100: catch-up 0.72-0.86 -> 0.50-0.62 s per 4K pass. Changes only the drafts, never the verified output. |
| `P100E_FN_KV_WIN_DELTA=1` | off | KV streaming's prompt window: inside one layer-major prompt a layer's chunks copy only their new rows (the window already holds the earlier ones). Same bytes, same bits. P100 4K pass at 18K: 2.27 -> 0.46 GiB copied. |
| `P100E_FN_KV_PSTATS=N` | `0` (all rows) | KV streaming: a prompt chunk counts the QSA selections of its last N rows only (the counts choose which blocks stay in VRAM for decode; the contended atomics of 512 rows cost ~4.5 ms per layer and chunk). The attention reads the same bytes: same bits. 64 recommended. |
| `P100E_FN_LM_FFN=rows[,rows..]` | `0` (off) | In a layer-major prompt the routed experts of a layer run once over groups of chunks (up to `rows` rows; 4096 = the server's whole pass): the mixers run chunk by chunk, then each own expert once over all its rows of the group (gate / up / down through `fast::gemm_packed_cublas32`, from the resident slot or the prefetched arena record), the shared expert per chunk, then each chunk's allreduce and combine. Buffers for the prompt only (~230 MiB per GPU at 4096; given back when VRAM falls under 256 MiB free). The CPU prompt share is off in this mode. Not bit-identical: 4K real prompt, adapt off, vs default KL mean / max 2.4e-3 / 1.0e-2 (the CPU prompt share on vs off: 3.5e-3 / 1.5e-2; fp32 add order alone: 1.7e-3 / 8.7e-3). P100 4K pass 14.7-15.4 -> 12.2 s. A comma list cycles per layer-major prompt (test). |
| `P100E_FN_LM_FFN_MIN=m[,m..]` | `0` | With LM_FFN: experts with fewer than m rows in the group run through the grouped GEMV kernels (batched over the group), the rest through cuBLAS (whose fixed ~40 us per call pays only from ~64 rows). 64: P100 4K pass 10.5 s (+40% vs default), but KL mean / max 4.4-5.3e-3 / 4.1-4.6e-2, above the CPU prompt share's. A comma list cycles per prompt (test). |
| `P100E_FN_CKPT_SHORT=M` | `0` (off) | A conversation turn with fewer than M new rows keeps only the system prompt's end, its last message start (the assistant header) and its last row as checkpoints; the other message starts (only used when an earlier message is edited) do not split the prompt into short, slow forwards. 193-token follow-up turn 2.08-2.10 -> 1.64-1.75 s (segments [163][23][6][1] -> [186][6][1]). Same output. 1024 recommended. |
| `P100E_FN_PROMPT_NC=n[,..]`, `P100E_FN_PROMPT_NC_KR=n[,..]` | `4` | test. Grouped-expert columns per weight pass in prompt forwards for q4r / q4kr (4, 6 or 8; same bits). The microbench gains at NC 8 (q4r 2x per column) did not show on the Flash-Next file (gate / up are q4kr): no gain, keep 4. |
| `P100E_MV_Q4KR_WIDE_MINB=n` | `4` | Launch bound of q4kr grouped launches at NC 6 / 8 (2..5); the default bound spilled (25 us per column at NC 8 vs 1.3); with 4 the spill is gone but no gain over NC 4. |
| `P100E_FN_FOLD_LIST=min:max,..` | unset | test. Prompt forwards cycle these fold-GEMM row ranges, one per layer-major prompt (instead of P100E_FN_FOLD_MIN / _MAX). |
| `P100E_FN_MTP_ARMS=k:tau,..` | unset | test (server). Request i uses MTP arm i mod n: at most k drafts per step (and at most --p100e-mtp), draft tau; one line per request. Used to A/B MTP settings on one cached conversation. |

---

## 4. Exit codes

| code | meaning |
|---|---|
| `0` | Normal exit. For `--p100e-selftest`, all checks passed. |
| `1` | Bad command line, missing `-m`, or failed to start (model load error, HTTP error). |
| `3` | Fatal engine error (for example a GPU allreduce timeout). The server logs `FATAL engine error` and exits so a supervisor can restart it. |
| `2` | For `p100e-run` batch mode: not every run exited 0. |

---

## 5. Not confirmed

These items could not be fully confirmed from the source and may be wrong:

- Default values of the server's standard llama-server flags (`--host`, `--port`, `-c`, `-ub`) come from the llama.cpp argument parser, which is in a separate source tree. The values here are the usual llama-server ones.
- Defaults for `--cache-*`, `--ckpt-every` and `--min-split` in `p100e-run` are set inside the test code and are listed as "test defaults".
- `P100E_PF_SASS` default depends on whether Python was available at build time.
- `P100E_UNPACK`, `P100E_ATTN_PF`, `P100E_DEC2_*` and the `P100E_MV_*` geometry values are internal numeric codes. Their meanings are in the source comments only.
- The Flash-Next (`fn`) engine is for a different model family. Its variables are listed from the source but were not run.
- `--p100e-parse-test` requirements (template flags) are taken from the code path in `main`.
