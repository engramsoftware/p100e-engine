// Gemma 4 E4B text model for LoRA training (math in
//). A family of its own next to tp_model: nothing here touches the Qwen path.
//   st_file:  a safetensors file, mmapped; the JSON header parsed by a small reader (no library)
//   g4_cfg:   config.json text_config + the per-layer table (type, head dim, KV source, layer_scalar)
//   g4_model: the text weights of one GPU, bf16 -> fp16 on the GPU (norm weights f32); vision / audio towers and the
//             unused k / v / k_norm of the KV-shared layers are never read. The per-layer embedding table
//             (embed_tokens_per_layer, 5.6 GB bf16) stays in the host mapping: rows are gathered per token.
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace p100e {

struct st_tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, len = 0;      // byte range in the data section
    int64_t numel() const { int64_t n = 1; for (int64_t v : shape) n *= v; return n; }
};

class st_file {
public:
    explicit st_file(const std::string & path);
    ~st_file();
    st_file(const st_file &) = delete;
    st_file & operator=(const st_file &) = delete;
    const st_tensor * find(const std::string & name) const;
    const st_tensor & at(const std::string & name) const;     // throws when missing
    const uint8_t * data(const st_tensor & t) const { return base_ + data0_ + t.off; }
    std::map<std::string, st_tensor> t;
private:
    const uint8_t * base_ = nullptr;
    size_t size_ = 0;
    uint64_t data0_ = 0;
    void * fh_ = nullptr, * mh_ = nullptr;   // Windows handles
    int fd_ = -1;
};

struct g4_layer_cfg {
    bool sliding = true;
    int hd = 256;            // head dim: 256 sliding, 512 full
    int n_rot = 128;         // rotated pairs (d, d + hd / 2) for d < n_rot: 128 sliding, 64 full (proportional)
    float theta = 1e4f;
    int kv_src = -1;         // -1: own k / v; else the layer whose normed, roped K / V this one reuses
    float scalar = 1.0f;     // layer_scalar
};

struct g4_cfg {
    int E = 2560, L = 42, FF = 10240, H = 8, HKV = 2, P = 256, V = 262144, window = 512, kv_shared = 18;
    float eps = 1e-6f, softcap = 30.0f;
    std::vector<g4_layer_cfg> ly;
    int first_shared() const { return L - kv_shared; }
};
g4_cfg g4_read_cfg(const std::string & config_json);

// a resident fp16 matrix [n_out][n_in] (safetensors row-major = the GGUF row layout tp_deep uses)
struct g4_mat { half * d = nullptr; int64_t n_out = 0, n_in = 0; };

struct g4_layer_w {
    g4_mat q, k, v, o, gate, up, down, pl_gate, pl_proj;      // k / v empty on the KV-shared layers
    float * in_ln = nullptr, * post_attn = nullptr, * pre_ffn = nullptr, * post_ffn = nullptr, * post_pl = nullptr;
    float * q_norm = nullptr, * k_norm = nullptr;
};

class g4_model {
public:
    // f: an already-open mapping of dir/model.safetensors to share (data parallel: one host copy of the per-layer
    // embedding table for every card); nullptr opens its own
    g4_model(const std::string & dir, int dev, std::shared_ptr<st_file> f = nullptr);
    std::shared_ptr<st_file> file() const { return f_; }
    ~g4_model();
    g4_cfg c;
    std::vector<g4_layer_w> ly;
    g4_mat embed;            // tied embed / LM head [V][E]
    g4_mat plp;              // per_layer_model_projection [L * P][E]
    float * pln = nullptr;   // per_layer_projection_norm [P]
    float * final_norm = nullptr;
    const uint16_t * ple_host = nullptr;   // embed_tokens_per_layer bf16 [V][L * P], in the mapping
    int dev = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t cb = nullptr;
    size_t weight_bytes = 0;
    // the 64-bit FNV-1a of a tensor's fp16 (or f32) bytes as loaded on the GPU, for the loader gate
    uint64_t checksum(const std::string & name) const;
private:
    std::shared_ptr<st_file> f_;
    std::map<std::string, std::pair<const void *, size_t>> dev_;   // HF name -> device pointer, bytes
    std::vector<void *> allocs_;
    void * stage_ = nullptr;
    size_t stage_bytes_ = 0;
    g4_mat mat(const std::string & name);
    float * vec(const std::string & name);
};

} // namespace p100e
