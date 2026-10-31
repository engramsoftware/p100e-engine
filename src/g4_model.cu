// Gemma 4 E4B text weights, see g4_model.h.
#include "g4_model.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace p100e {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS error ") + std::to_string((int) e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace {

// ---- a small JSON reader: enough for a safetensors header and config.json
struct jv {
    enum kind { NUL, BOOL, NUM, STR, ARR, OBJ } k = NUL;
    double num = 0;
    bool b = false;
    std::string str;
    std::vector<jv> arr;
    std::vector<std::pair<std::string, jv>> obj;
    const jv * get(const std::string & key) const {
        for (auto & p : obj) if (p.first == key) return &p.second;
        return nullptr;
    }
    const jv & at(const std::string & key) const {
        const jv * v = get(key);
        if (!v) throw std::runtime_error("json: no key " + key);
        return *v;
    }
};

struct jparse {
    const char * p, * e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    [[noreturn]] void fail(const char * w) { throw std::runtime_error(std::string("json: ") + w); }
    std::string string() {
        if (*p != '"') fail("expected string");
        ++p;
        std::string s;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= e) fail("bad escape");
                switch (*p) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {   // kept as a '?' per code unit: no name the loader needs has one
                    if (e - p < 5) fail("bad \\u");
                    p += 4; s += '?'; break;
                }
                default: s += *p;
                }
                ++p;
            } else s += *p++;
        }
        if (p >= e) fail("unterminated string");
        ++p;
        return s;
    }
    jv value() {
        ws();
        if (p >= e) fail("unexpected end");
        jv v;
        if (*p == '{') {
            v.k = jv::OBJ; ++p; ws();
            if (*p == '}') { ++p; return v; }
            for (;;) {
                ws();
                std::string key = string();
                ws();
                if (*p != ':') fail("expected :");
                ++p;
                v.obj.emplace_back(std::move(key), value());
                ws();
                if (*p == ',') { ++p; continue; }
                if (*p == '}') { ++p; return v; }
                fail("expected , or }");
            }
        }
        if (*p == '[') {
            v.k = jv::ARR; ++p; ws();
            if (*p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (*p == ',') { ++p; continue; }
                if (*p == ']') { ++p; return v; }
                fail("expected , or ]");
            }
        }
        if (*p == '"') { v.k = jv::STR; v.str = string(); return v; }
        if (!strncmp(p, "true", 4)) { v.k = jv::BOOL; v.b = true; p += 4; return v; }
        if (!strncmp(p, "false", 5)) { v.k = jv::BOOL; p += 5; return v; }
        if (!strncmp(p, "null", 4)) { p += 4; return v; }
        char * q = nullptr;
        v.k = jv::NUM;
        v.num = strtod(p, &q);
        if (q == p) fail("bad value");
        p = q;
        return v;
    }
};

jv parse_json(const char * s, size_t n) {
    jparse j{s, s + n};
    return j.value();
}

__global__ void bf16_to_f16_k(const uint16_t * __restrict__ a, half * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(__uint_as_float((uint32_t) a[i] << 16));
}
__global__ void bf16_to_f32_k(const uint16_t * __restrict__ a, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __uint_as_float((uint32_t) a[i] << 16);
}

const std::string PFX = "model.language_model.";

} // namespace

st_file::st_file(const std::string & path) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    size_ = (size_t) sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); throw std::runtime_error("cannot map " + path); }
    base_ = (const uint8_t *) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    fh_ = f; mh_ = m;
    if (!base_) throw std::runtime_error("cannot map " + path);
#else
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd_, &st);
    size_ = (size_t) st.st_size;
    void * m = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("cannot mmap " + path);
    base_ = (const uint8_t *) m;
#endif
    if (size_ < 8) throw std::runtime_error("safetensors: short file " + path);
    uint64_t hn = 0;
    memcpy(&hn, base_, 8);
    if (hn + 8 > size_) throw std::runtime_error("safetensors: bad header length in " + path);
    data0_ = 8 + hn;
    const jv h = parse_json((const char *) base_ + 8, (size_t) hn);
    if (h.k != jv::OBJ) throw std::runtime_error("safetensors: header is not an object");
    for (auto & kv : h.obj) {
        if (kv.first == "__metadata__") continue;
        st_tensor x;
        x.dtype = kv.second.at("dtype").str;
        for (auto & d : kv.second.at("shape").arr) x.shape.push_back((int64_t) d.num);
        const jv & o = kv.second.at("data_offsets");
        x.off = (uint64_t) o.arr.at(0).num;
        x.len = (uint64_t) o.arr.at(1).num - x.off;
        if (data0_ + x.off + x.len > size_) throw std::runtime_error("safetensors: tensor past the end: " + kv.first);
        t.emplace(kv.first, std::move(x));
    }
}

st_file::~st_file() {
#ifdef _WIN32
    if (base_) UnmapViewOfFile(base_);
    if (mh_) CloseHandle((HANDLE) mh_);
    if (fh_) CloseHandle((HANDLE) fh_);
#else
    if (base_) munmap((void *) base_, size_);
    if (fd_ >= 0) close(fd_);
#endif
}

const st_tensor * st_file::find(const std::string & name) const {
    const auto it = t.find(name);
    return it == t.end() ? nullptr : &it->second;
}

const st_tensor & st_file::at(const std::string & name) const {
    const st_tensor * x = find(name);
    if (!x) throw std::runtime_error("safetensors: missing " + name);
    return *x;
}

g4_cfg g4_read_cfg(const std::string & config_json) {
    std::ifstream f(config_json, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + config_json);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    const jv root = parse_json(s.data(), s.size());
    const jv & t = root.get("text_config") ? root.at("text_config") : root;
    g4_cfg c;
    auto num = [&](const char * k) { return t.at(k).num; };
    c.E = (int) num("hidden_size"); c.L = (int) num("num_hidden_layers"); c.FF = (int) num("intermediate_size");
    c.H = (int) num("num_attention_heads"); c.HKV = (int) num("num_key_value_heads");
    c.P = (int) num("hidden_size_per_layer_input"); c.V = (int) num("vocab_size");
    c.window = (int) num("sliding_window"); c.kv_shared = (int) num("num_kv_shared_layers");
    c.eps = (float) num("rms_norm_eps"); c.softcap = (float) num("final_logit_softcapping");
    if (t.at("hidden_activation").str != "gelu_pytorch_tanh") throw std::runtime_error("g4: activation is not gelu_pytorch_tanh");
    if (t.get("use_double_wide_mlp") && t.at("use_double_wide_mlp").b) throw std::runtime_error("g4: double-wide MLP not supported");
    if (t.get("attention_k_eq_v") && t.at("attention_k_eq_v").b) throw std::runtime_error("g4: attention_k_eq_v not supported");
    if (t.get("enable_moe_block") && t.at("enable_moe_block").b) throw std::runtime_error("g4: MoE not supported");
    const int hd_s = (int) num("head_dim"), hd_f = (int) num("global_head_dim");
    const jv & rp = t.at("rope_parameters");
    const jv & rs = rp.at("sliding_attention"), & rf = rp.at("full_attention");
    if (rs.at("rope_type").str != "default" || rf.at("rope_type").str != "proportional") throw std::runtime_error("g4: unexpected rope types");
    const float th_s = (float) rs.at("rope_theta").num, th_f = (float) rf.at("rope_theta").num;
    const double prf = rf.at("partial_rotary_factor").num;
    const jv & lt = t.at("layer_types");
    if ((int) lt.arr.size() != c.L) throw std::runtime_error("g4: layer_types length");
    c.ly.resize(c.L);
    for (int i = 0; i < c.L; ++i) {
        g4_layer_cfg & l = c.ly[i];
        const std::string & ty = lt.arr[i].str;
        if (ty != "sliding_attention" && ty != "full_attention") throw std::runtime_error("g4: layer type " + ty);
        l.sliding = ty == "sliding_attention";
        l.hd = l.sliding ? hd_s : hd_f;
        // HF _compute_proportional_rope_parameters: rope_angles = int(factor * hd // 2), exponent over the whole hd
        l.n_rot = l.sliding ? hd_s / 2 : (int) (prf * hd_f / 2);
        l.theta = l.sliding ? th_s : th_f;
    }
    // KV sharing: a shared layer reuses the last non-shared layer of its own type
    const int fs = c.first_shared();
    for (int i = fs; i < c.L; ++i) {
        for (int j = fs - 1; j >= 0; --j) if (c.ly[j].sliding == c.ly[i].sliding) { c.ly[i].kv_src = j; break; }
        if (c.ly[i].kv_src < 0) throw std::runtime_error("g4: no KV source for layer " + std::to_string(i));
    }
    return c;
}

g4_mat g4_model::mat(const std::string & name) {
    const st_tensor & t = f_->at(PFX + name);
    if (t.dtype != "BF16" || t.shape.size() != 2) throw std::runtime_error("g4: expected a 2-D BF16 tensor: " + name);
    g4_mat m;
    m.n_out = t.shape[0]; m.n_in = t.shape[1];
    const int64_t n = t.numel();
    CK(cudaMalloc(&m.d, (size_t) n * 2));
    allocs_.push_back(m.d);
    const uint16_t * src = (const uint16_t *) f_->data(t);
    const int64_t chunk = (int64_t) (stage_bytes_ / 2);
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t k = std::min(chunk, n - i);
        CK(cudaMemcpyAsync(stage_, src + i, (size_t) k * 2, cudaMemcpyHostToDevice, s));
        bf16_to_f16_k<<<(unsigned) ((k + 255) / 256), 256, 0, s>>>((const uint16_t *) stage_, m.d + i, k);
        CK(cudaStreamSynchronize(s));
    }
    weight_bytes += (size_t) n * 2;
    dev_[name] = {m.d, (size_t) n * 2};
    return m;
}

float * g4_model::vec(const std::string & name) {
    const st_tensor & t = f_->at(PFX + name);
    if (t.dtype != "BF16") throw std::runtime_error("g4: expected BF16: " + name);
    const int64_t n = t.numel();
    float * d = nullptr;
    CK(cudaMalloc(&d, (size_t) n * 4));
    allocs_.push_back(d);
    CK(cudaMemcpyAsync(stage_, f_->data(t), (size_t) n * 2, cudaMemcpyHostToDevice, s));
    bf16_to_f32_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>((const uint16_t *) stage_, d, n);
    CK(cudaStreamSynchronize(s));
    weight_bytes += (size_t) n * 4;
    dev_[name] = {d, (size_t) n * 4};
    return d;
}

g4_model::g4_model(const std::string & dir, int dev_id, std::shared_ptr<st_file> f) : dev(dev_id) {
    c = g4_read_cfg(dir + "/config.json");
    f_ = f ? std::move(f) : std::make_shared<st_file>(dir + "/model.safetensors");
    CK(cudaSetDevice(dev));
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CB(cublasCreate(&cb));
    CB(cublasSetStream(cb, s));
    stage_bytes_ = (size_t) 64 << 20;
    CK(cudaMalloc(&stage_, stage_bytes_));
    // layer_scalar from the file (bf16 [1])
    for (int i = 0; i < c.L; ++i) {
        const st_tensor & t = f_->at(PFX + "layers." + std::to_string(i) + ".layer_scalar");
        uint16_t b;
        memcpy(&b, f_->data(t), 2);
        const uint32_t u = (uint32_t) b << 16;
        memcpy(&c.ly[i].scalar, &u, 4);
    }
    embed = mat("embed_tokens.weight");
    plp = mat("per_layer_model_projection.weight");
    pln = vec("per_layer_projection_norm.weight");
    final_norm = vec("norm.weight");
    const st_tensor & pt = f_->at(PFX + "embed_tokens_per_layer.weight");
    if (pt.dtype != "BF16" || pt.shape.size() != 2 || pt.shape[0] != c.V || pt.shape[1] != (int64_t) c.L * c.P)
        throw std::runtime_error("g4: embed_tokens_per_layer shape");
    ple_host = (const uint16_t *) f_->data(pt);
    if (embed.n_out != c.V || embed.n_in != c.E) throw std::runtime_error("g4: embed shape");
    if (plp.n_out != (int64_t) c.L * c.P || plp.n_in != c.E) throw std::runtime_error("g4: per_layer_model_projection shape");
    ly.resize(c.L);
    for (int i = 0; i < c.L; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        g4_layer_w & w = ly[i];
        const g4_layer_cfg & lc = c.ly[i];
        w.in_ln = vec(p + "input_layernorm.weight");
        w.post_attn = vec(p + "post_attention_layernorm.weight");
        w.pre_ffn = vec(p + "pre_feedforward_layernorm.weight");
        w.post_ffn = vec(p + "post_feedforward_layernorm.weight");
        w.post_pl = vec(p + "post_per_layer_input_norm.weight");
        w.q_norm = vec(p + "self_attn.q_norm.weight");
        w.q = mat(p + "self_attn.q_proj.weight");
        w.o = mat(p + "self_attn.o_proj.weight");
        if (lc.kv_src < 0) {
            w.k_norm = vec(p + "self_attn.k_norm.weight");
            w.k = mat(p + "self_attn.k_proj.weight");
            w.v = mat(p + "self_attn.v_proj.weight");
            if (w.k.n_out != (int64_t) c.HKV * lc.hd || w.v.n_out != (int64_t) c.HKV * lc.hd) throw std::runtime_error("g4: k/v shape at " + p);
        }
        w.gate = mat(p + "mlp.gate_proj.weight");
        w.up = mat(p + "mlp.up_proj.weight");
        w.down = mat(p + "mlp.down_proj.weight");
        w.pl_gate = mat(p + "per_layer_input_gate.weight");
        w.pl_proj = mat(p + "per_layer_projection.weight");
        if (w.q.n_out != (int64_t) c.H * lc.hd || w.o.n_in != (int64_t) c.H * lc.hd) throw std::runtime_error("g4: q/o shape at " + p);
        if (w.gate.n_out != c.FF || w.down.n_in != c.FF || w.pl_gate.n_out != c.P || w.pl_proj.n_in != c.P) throw std::runtime_error("g4: mlp shape at " + p);
    }
    CK(cudaFree(stage_));
    stage_ = nullptr;
    printf("g4_model: dev %d, %d layers (%d KV-shared), %.2f GiB of weights on the GPU\n", dev, c.L, c.kv_shared, weight_bytes / 1073741824.0);
}

g4_model::~g4_model() {
    if (dev_.empty() && allocs_.empty()) return;
    cudaSetDevice(dev);
    for (void * p : allocs_) cudaFree(p);
    if (stage_) cudaFree(stage_);
    if (cb) cublasDestroy(cb);
    if (s) cudaStreamDestroy(s);
}

uint64_t g4_model::checksum(const std::string & name) const {
    const auto it = dev_.find(name);
    if (it == dev_.end()) throw std::runtime_error("g4: not loaded: " + name);
    CK(cudaSetDevice(dev));
    const size_t n = it->second.second / 2;
    std::vector<uint16_t> h(n);
    CK(cudaMemcpy(h.data(), it->second.first, n * 2, cudaMemcpyDeviceToHost));
    // sum of 16-bit words times odd weights, mod 2^64 (tools/train/g4_checksums.py computes the same in numpy)
    uint64_t z = 0;
    for (size_t i = 0; i < n; ++i) z += (uint64_t) h[i] * (2 * (uint64_t) i + 1);
    return z;
}

} // namespace p100e
