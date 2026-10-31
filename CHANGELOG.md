# Changelog

## Glimmer source preview

- Added an optional Linux build of p100e-server for Muse Glimmer 1.5 30B Q8 on two P100s. See [build and test instructions](server/glimmer/README.md).
- Added a fused Q8 gate and up projection with SiLU, alternating peer buffers, CUDA graph replay and a bounded host prompt cache.

## v0.2.0

- Added **Qwen4-35B-A3B** (`qwen4exp`) MoE support with hybrid GPU/CPU expert offload, grouped Q8/Q6/Q5/Q4 kernels, and adaptive expert lending.
- Added **multi-chat concurrent serving** (`-np 4`) with batched CUDA graphs, dynamic indexer-key growth, prompt-lookup + MTP speculative decoding, and multi-conversation prompt cache.
- Added **native `nvit` vision support** for Qwen4 (`projection_dim = 2048`, F16 and Q8_0 `mmproj`) with intact multimodal prompt caching and M-RoPE graph deduplication.
- Added **Inkling 2 Mini** (`p100e-ink-server`) optional server target.
- Added `--p100e-help` (and `--help` p100e option listing) to `p100e-server`.
- Upgraded `p100e.py start` to auto-detect `qwen4exp` models and apply fast MoE + vision defaults automatically.

## v0.1.0

- Initial public release of `p100e` for `qwen35` (Qwen3.8-27B) on NVIDIA Tesla P100 GPUs (`sm_60`), with tensor parallelism, MTP speculative decoding, paged KV cache, native `nvit` vision, `p100e.py` setup/start CLI, and Docker/Kubernetes deployment files.
