# Muse Glimmer 1.5 30B on two Tesla P100s

This optional Linux build of `p100e-server` uses the native p100e Q8 CUDA engine. It loads one text sequence across two 16 GiB cards with peer access. The model and KV cache use Q8. The 262144 positions include both prompt and completion. Use a separate build directory from the default server because the tokenizer and chat parser require a different llama.cpp revision.

## Build

From the p100e source root, set `L` to an absolute path to a clean ggml-org/llama.cpp `b13019` checkout. Use CUDA 12.9, GCC 14, CMake and Ninja. The CPU build supplies the vocabulary, Jinja template renderer, Muse tool parser and HTTP dependencies. CUDA computation stays in p100e.

```bash
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
cmake -S "$L" -B "$L/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=ON
cmake --build "$L/build" --target llama-common -j4
cmake -S . -B build-glimmer -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DP100E_GLIMMER_SERVER=ON \
  -DGLIMMER_LLAMA="$L" -DGLIMMER_CPU="$L/build"
cmake --build build-glimmer --target p100e-server -j4
export SERVER="$PWD/build-glimmer/server/glimmer/p100e-server"
```

Alternatively, use the existing p100e static libraries from a matching Release build. Set `P` to the absolute directory containing libp100e_core.a and its fast kernel libraries.

```bash
cmake -S server/glimmer -B build-glimmer-only -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGLIMMER_LLAMA="$L" -DGLIMMER_CPU="$L/build" -DGLIMMER_LIBS="$P"
cmake --build build-glimmer-only -j3
export SERVER="$PWD/build-glimmer-only/p100e-server"
```

## Serve

Set `MODEL` to the Muse-Glimmer-1.5-30B-Q8_0.gguf path and `KEY_FILE` to a private file containing one API key. The server binds to loopback by default. Use a trusted network or a TLS proxy for remote access.

```bash
echo '{"messages":[{"role":"user","content":"Write a greeting."}]}' | "$SERVER" -m "$MODEL" --check
GLIMMER_PUSH=1 "$SERVER" -m "$MODEL" --port 8080 --alias glimmer-q8 --api-key-file "$KEY_FILE"
```

Use an OpenAI-compatible client with base URL `http://127.0.0.1:8080/v1` and the same key. The server implements models and chat completions, including streaming, separate reasoning, tool calls, tool results and message history. It provides /health, /props, /apply-template and /tokenize for local clients. Tool execution belongs to the client.

- Greedy generation only. Sampling controls do not change token selection. No vision, multi-slot batching, speculative decoding or constrained grammar enforcement in this server build.
- One active generation at a time. The client should send the full chat history. Four host-memory snapshots keep exact prompt prefixes at complete 256-token batch boundaries up to 65536 tokens each. Two slots are reserved for warmups with at least 4096 prompt tokens and a one-token limit. Ordinary requests can reuse those prefixes but write only to the other two slots. Snapshots expire on eviction or process exit. Set `cache_prompt` to false to bypass lookup and storage.
- `GLIMMER_PUSH=1` enables alternating peer buffers for single-token decode. Unset it for direct peer reads. `GLIMMER_GU=0` restores separate gate, up and SiLU launches. Restart the server between comparisons.
- The template omits automatic date injection for reproducible prompts. Supply the date in your system message if needed.

With the server running, export `KEY_FILE` in a second terminal and run `python3 server/glimmer/smoke.py` from the repository root. This sends a sample tool request and a simulated result without executing any tools.
