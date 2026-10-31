// Clean-room DFlash2 parallel block-diffusion speculative drafter for Qwen4 (fn_model).
#include "fn_dflash2.h"
#include "kernels.cuh"
#include "../third_party/ggml/common.cuh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace p100e {

static inline void df2_ck(cudaError_t e, const char * file, int line) {
    if (e != cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "fn_dflash2 CUDA error %s:%d: %s", file, line, cudaGetErrorString(e));
        throw std::runtime_error(buf);
    }
}
#define DF2_CK(x) df2_ck((x), __FILE__, __LINE__)

static_assert(sizeof(block_q8_0) == 34, "unexpected block_q8_0 size");
static_assert(sizeof(block_q4_0) == 18, "unexpected block_q4_0 size");

// ---- Portable BF16 <-> FP32 and FP32 -> IEEE-754 FP16 helpers (host) ----

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xffu) == 0xffu && mant != 0) return (uint16_t) (sign | 0x7e00u);
        return (uint16_t) (sign | 0x7c00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x00001000u) >> 13));
}

static void quantize_bf16_to_q8_0(const uint16_t * src, int64_t n_rows, int64_t n_cols, std::vector<uint8_t> & dst) {
    const int64_t nb = n_cols / 32;
    dst.resize((size_t) n_rows * (size_t) nb * 34);
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint16_t * row = src + r * n_cols;
        uint8_t * out_row = dst.data() + (size_t) r * (size_t) nb * 34;
        for (int64_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(row[b * 32 + i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint16_t dh = f32_to_f16_bits(d);
            uint8_t * blk = out_row + (size_t) b * 34;
            std::memcpy(blk, &dh, 2);
            int8_t * qs = reinterpret_cast<int8_t *>(blk + 2);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(vals[i] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qs[i] = (int8_t) q;
            }
        }
    }
}

static void quantize_bf16_to_q4_0(const uint16_t * src, int64_t n_rows, int64_t n_cols, std::vector<uint8_t> & dst) {
    const int64_t nb = n_cols / 32;
    dst.resize((size_t) n_rows * (size_t) nb * 18);
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint16_t * row = src + r * n_cols;
        uint8_t * out_row = dst.data() + (size_t) r * (size_t) nb * 18;
        for (int64_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f, vmax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(row[b * 32 + i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) { amax = av; vmax = v; }
            }
            const float d = vmax / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint16_t dh = f32_to_f16_bits(d);
            uint8_t * blk = out_row + (size_t) b * 18;
            std::memcpy(blk, &dh, 2);
            uint8_t * qs = blk + 2;
            for (int i = 0; i < 16; ++i) {
                int q0 = (int) (vals[i] * id + 8.5f);
                int q1 = (int) (vals[i + 16] * id + 8.5f);
                q0 = std::max(0, std::min(15, q0));
                q1 = std::max(0, std::min(15, q1));
                qs[i] = (uint8_t) (q0 | (q1 << 4));
            }
        }
    }
}

// ---- Minimal zero-dependency JSON helpers for config.json & SafeTensors header ----

static bool json_find_key(const std::string & s, const std::string & key, size_t & val_pos, size_t start = 0, size_t end = std::string::npos) {
    const std::string pat = "\"" + key + "\"";
    if (end == std::string::npos) end = s.size();
    size_t p = start;
    while (p < end) {
        p = s.find(pat, p);
        if (p == std::string::npos || p >= end) return false;
        size_t q = p + pat.size();
        while (q < end && std::isspace((unsigned char) s[q])) ++q;
        if (q < end && s[q] == ':') {
            ++q;
            while (q < end && std::isspace((unsigned char) s[q])) ++q;
            val_pos = q;
            return true;
        }
        p += pat.size();
    }
    return false;
}

static bool json_get_int(const std::string & s, const std::string & key, int & out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = 0;
    if (!json_find_key(s, key, p, start, end)) return false;
    if (p >= s.size() || (s[p] != '-' && !std::isdigit((unsigned char) s[p]))) return false;
    out = std::atoi(s.c_str() + p);
    return true;
}

static bool json_get_float(const std::string & s, const std::string & key, float & out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = 0;
    if (!json_find_key(s, key, p, start, end)) return false;
    if (p >= s.size() || (s[p] != '-' && s[p] != '.' && !std::isdigit((unsigned char) s[p]))) return false;
    out = std::strtof(s.c_str() + p, nullptr);
    return true;
}

static bool json_get_bool(const std::string & s, const std::string & key, bool & out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = 0;
    if (!json_find_key(s, key, p, start, end)) return false;
    if (s.compare(p, 4, "true") == 0) { out = true; return true; }
    if (s.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool json_get_int_array(const std::string & s, const std::string & key, std::vector<int> & out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = 0;
    if (!json_find_key(s, key, p, start, end)) return false;
    if (p >= s.size() || s[p] != '[') return false;
    ++p;
    out.clear();
    while (p < s.size() && s[p] != ']') {
        while (p < s.size() && (std::isspace((unsigned char) s[p]) || s[p] == ',')) ++p;
        if (p < s.size() && s[p] == ']') break;
        char * ep = nullptr;
        long v = std::strtol(s.c_str() + p, &ep, 10);
        if (ep == s.c_str() + p) return false;
        out.push_back((int) v);
        p = (size_t) (ep - s.c_str());
    }
    return !out.empty();
}

struct st_tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
};

static std::map<std::string, st_tensor> parse_safetensors_header(const std::string & hdr) {
    std::map<std::string, st_tensor> out;
    size_t p = 0, n = hdr.size();
    while (p < n && hdr[p] != '{') ++p;
    if (p < n) ++p;
    while (p < n) {
        while (p < n && (std::isspace((unsigned char) hdr[p]) || hdr[p] == ',')) ++p;
        if (p >= n || hdr[p] == '}') break;
        if (hdr[p] != '"') break;
        size_t k0 = ++p;
        while (p < n && hdr[p] != '"') { if (hdr[p] == '\\') ++p; ++p; }
        std::string name = hdr.substr(k0, p - k0);
        if (p < n) ++p;
        while (p < n && (std::isspace((unsigned char) hdr[p]) || hdr[p] == ':')) ++p;
        if (p >= n || hdr[p] != '{') break;
        size_t o0 = p;
        int depth = 0;
        bool in_str = false;
        while (p < n) {
            char c = hdr[p++];
            if (in_str) { if (c == '\\') { if (p < n) ++p; } else if (c == '"') in_str = false; }
            else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') { if (--depth == 0) break; }
            }
        }
        size_t o1 = p;
        if (name == "__metadata__") continue;
        st_tensor t;
        size_t vp = 0;
        if (json_find_key(hdr, "dtype", vp, o0, o1) && vp < o1 && hdr[vp] == '"') {
            size_t d0 = vp + 1;
            size_t d1 = hdr.find('"', d0);
            if (d1 != std::string::npos && d1 < o1) t.dtype = hdr.substr(d0, d1 - d0);
        }
        std::vector<int> sh;
        if (json_get_int_array(hdr, "shape", sh, o0, o1)) {
            for (int v : sh) t.shape.push_back(v);
        }
        if (json_find_key(hdr, "data_offsets", vp, o0, o1) && vp < o1 && hdr[vp] == '[') {
            ++vp;
            char * ep = nullptr;
            t.off0 = std::strtoull(hdr.c_str() + vp, &ep, 10);
            while (ep < hdr.c_str() + o1 && (*ep == ',' || std::isspace((unsigned char) *ep))) ++ep;
            t.off1 = std::strtoull(ep, nullptr, 10);
        }
        out[name] = std::move(t);
    }
    return out;
}

static void file_seek64(FILE * f, uint64_t off) {
#ifdef _WIN32
    if (_fseeki64(f, (int64_t) off, SEEK_SET) != 0) throw std::runtime_error("fn_dflash2: fseek failed");
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) throw std::runtime_error("fn_dflash2: fseeko failed");
#endif
}

// ---- CUDA kernels ----

struct df2_planes_arg {
    const float * p[8];
    int n_taps;
};

__global__ void df2_concat_planes_k(df2_planes_arg arg, float * dst, int n, int H) {
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = arg.n_taps * H;
    if (row >= n || tid >= total) return;
    const int tap = tid / H;
    const int c = tid - tap * H;
    dst[(size_t) row * total + tid] = arg.p[tap][(size_t) row * H + c];
}

// Tap feature of a hyper-connection target: the mean of the HC residual streams of one row, res [T][HC][E] -> dst [T][E]
// (fixed left-to-right summation order, explicit rounding: the same bits at any T).
__global__ void df2_hc_mean_k(const float * res, float * dst, int T, int E, int HC) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= E) return;
    const float * r = res + (size_t) t * HC * E + c;
    float acc = r[0];
    for (int h = 1; h < HC; ++h) acc = __fadd_rn(acc, r[(size_t) h * E]);
    dst[(size_t) t * E + c] = __fmul_rn(acc, 1.0f / (float) HC);
}

void df2_hc_mean(const float * res, float * dst, int T, int E, int HC, cudaStream_t s) {
    df2_hc_mean_k<<<dim3((E + 255) / 256, T), 256, 0, s>>>(res, dst, T, E, HC);
}

__global__ void df2_fill_pos_k(int32_t * pos, int pos0, int n) {
    const int i = threadIdx.x;
    if (i < n) pos[i] = pos0 + i;
}

__global__ void df2_fill_pos_dev_k(int32_t * pos, const int32_t * d_pos0, int n) {
    const int i = threadIdx.x;
    if (i < n) pos[i] = (*d_pos0) + i;
}

__global__ void df2_ring_write_k(const float * k, const float * v,
                                 __half * kring, __half * vring, int32_t * ring_pos,
                                 int pos0, int n, int nkv_hd, int ring_cap) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || c >= nkv_hd) return;
    const int pos = pos0 + t;
    const int slot = pos % ring_cap;
    kring[(size_t) slot * nkv_hd + c] = __float2half(k[(size_t) t * nkv_hd + c]);
    vring[(size_t) slot * nkv_hd + c] = __float2half(v[(size_t) t * nkv_hd + c]);
    if (c == 0) ring_pos[slot] = pos;
}

__global__ void df2_conv2_prepare_k(const float * x, const float * dyn, const float * base,
                                    float * y, int M, int H, int G, int GS) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || c >= H) return;
    const int g = c / GS;
    const int nc = 4 * G; // 2 sides * 2 taps * G
    float acc = (base[c] + dyn[t * nc + g]) * x[t * H + c];
    if (t >= 1) {
        acc += (base[H + c] + dyn[t * nc + G + g]) * x[(t - 1) * H + c];
    }
    y[t * H + c] = acc;
}

__global__ void df2_conv2_finish_add_k(const float * x, const float * dyn, const float * base_side1,
                                       float * res, int M, int H, int G, int GS) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M || c >= H) return;
    const int g = c / GS;
    const int nc = 4 * G;
    float acc = (base_side1[c] + dyn[t * nc + 2 * G + g]) * x[t * H + c];
    if (t >= 1) {
        acc += (base_side1[H + c] + dyn[t * nc + 3 * G + g]) * x[(t - 1) * H + c];
    }
    res[t * H + c] += acc;
}

// GQA attention over committed FP16 ring + FP32 block keys (HD = 128, 128 threads = 4 warps per (row, qhead)).
__global__ void df2_attn_k(const float * q, const float * k_blk, const float * v_blk,
                           const __half * kring, const __half * vring, const int32_t * ring_pos,
                           float * out, const int32_t * d_pos0, int M, int NH, int NKV, int window,
                           int ring_cap, bool is_causal, float scale) {
    const int pos0 = *d_pos0;
    const int hq = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    const int hkv = hq / (NH / NKV);
    const int nkv_hd = NKV * 128;

    const float qv = q[((size_t) t * NH + hq) * 128 + d];
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc = 0.0f;

    __shared__ float sm[4];

    // 1. Committed ring keys within sliding window: [max(0, pos0 + t - (window - 1)), pos0)
    const int p_start = max(0, pos0 + t - (window - 1));
    for (int p = p_start; p < pos0; ++p) {
        const int slot = p % ring_cap;
        if (ring_pos[slot] != p) continue;
        const size_t off = (size_t) slot * nkv_hd + (size_t) hkv * 128 + d;
        const float kv = __half2float(kring[off]);
        const float vv = __half2float(vring[off]);
        float prod = qv * kv;
        for (int mask = 16; mask > 0; mask >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, mask);
        if (lane == 0) sm[warp] = prod;
        __syncthreads();
        const float score = (sm[0] + sm[1] + sm[2] + sm[3]) * scale;
        __syncthreads();
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
        acc = acc * alpha + beta * vv;
        m_val = m_new;
    }

    // 2. Block keys (causal: 0..t, non-causal: 0..M-1)
    const int j_end = is_causal ? (t + 1) : M;
    for (int j = 0; j < j_end; ++j) {
        const size_t off = (size_t) j * nkv_hd + (size_t) hkv * 128 + d;
        const float kv = k_blk[off];
        const float vv = v_blk[off];
        float prod = qv * kv;
        for (int mask = 16; mask > 0; mask >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, mask);
        if (lane == 0) sm[warp] = prod;
        __syncthreads();
        const float score = (sm[0] + sm[1] + sm[2] + sm[3]) * scale;
        __syncthreads();
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
        acc = acc * alpha + beta * vv;
        m_val = m_new;
    }

    out[((size_t) t * NH + hq) * 128 + d] = l_val > 0.0f ? (acc / l_val) : 0.0f;
}

// Top-K (K=16) over logits [rows, V]: Stage 1 reduces 1024-col chunks; Stage 2 merges chunks per row.
static constexpr int TK_CH = 1024;
static constexpr int TK_NT = 256;

__device__ inline bool tk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void df2_topk16_stage1_k(const float * logits, float * cv, int32_t * ci, int V, int n_chunks) {
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = chunk * TK_CH;
    const float * rptr = logits + (size_t) row * V;

    float v[4];
    int32_t id[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = base + tid + i * TK_NT;
        if (c < V) { v[i] = rptr[c]; id[i] = c; }
        else { v[i] = -1e30f; id[i] = 2147483647; }
    }

    __shared__ float sv[TK_NT];
    __shared__ int32_t si[TK_NT];

    const size_t out_off = ((size_t) row * n_chunks + chunk) * fn_dflash2::TOP_K;
    for (int k = 0; k < fn_dflash2::TOP_K; ++k) {
        float lv = v[0]; int32_t li = id[0]; int best_slot = 0;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (tk_better(v[i], id[i], lv, li)) { lv = v[i]; li = id[i]; best_slot = i; }
        }
        sv[tid] = lv;
        si[tid] = li;
        __syncthreads();
        for (int s = TK_NT / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (tk_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                }
            }
            __syncthreads();
        }
        const float win_v = sv[0];
        const int32_t win_i = si[0];
        if (tid == 0) {
            cv[out_off + k] = win_v;
            ci[out_off + k] = win_i;
        }
        if (li == win_i) v[best_slot] = -1e30f;
        __syncthreads();
    }
}

__global__ void df2_topk16_stage2_k(const float * cv, const int32_t * ci,
                                    float * out_v, int32_t * out_i, int n_cand) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * rcv = cv + (size_t) row * n_cand;
    const int32_t * rci = ci + (size_t) row * n_cand;

    __shared__ float sv[TK_NT];
    __shared__ int32_t si[TK_NT];
    __shared__ int32_t picked[fn_dflash2::TOP_K];

    for (int k = 0; k < fn_dflash2::TOP_K; ++k) {
        float lv = -1e30f;
        int32_t li = 2147483647;
        for (int idx = tid; idx < n_cand; idx += TK_NT) {
            const int32_t cid = rci[idx];
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (picked[p] == cid) { used = true; break; }
            }
            if (!used) {
                const float val = rcv[idx];
                if (tk_better(val, cid, lv, li)) { lv = val; li = cid; }
            }
        }
        sv[tid] = lv;
        si[tid] = li;
        __syncthreads();
        for (int s = TK_NT / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (tk_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked[k] = si[0];
            out_v[(size_t) row * fn_dflash2::TOP_K + k] = sv[0];
            out_i[(size_t) row * fn_dflash2::TOP_K + k] = si[0];
        }
        __syncthreads();
    }
}

// ---- fn_dflash2 lifecycle ----

fn_dflash2::~fn_dflash2() { free_all(); }

void fn_dflash2::free_all() {
    if (!loaded_) return;
    cudaSetDevice(dev_);
    auto fr = [](auto *& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto frh = [](auto *& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    auto frw = [&](qweight & w) { fr(w.d); w = {}; };

    frw(fc_);
    fr(hidden_norm_);
    fr(final_norm_);
    frw(sel_hidden_proj_);
    for (auto & l : lw_) {
        fr(l.input_ln); fr(l.post_ln);
        fr(l.attn_conv_base); frw(l.attn_conv_proj);
        frw(l.q_proj); frw(l.k_proj); frw(l.v_proj); frw(l.o_proj);
        fr(l.q_norm); fr(l.k_norm);
        fr(l.mlp_conv_base); frw(l.mlp_conv_proj);
        frw(l.gate_proj); frw(l.up_proj); frw(l.down_proj);
    }
    lw_.clear();
    for (auto & sr : slots_) {
        for (auto *& p : sr.kring) fr(p);
        for (auto *& p : sr.vring) fr(p);
        fr(sr.ring_pos);
        if (sr.graph) { cudaGraphExecDestroy(sr.graph); sr.graph = nullptr; }
    }
    slots_.clear();
    n_slots_ = 1;

    fr(d_taps_cat_); fr(d_fcy_); fr(d_kc_); fr(d_vc_);
    fr(d_h_); fr(d_xn_); fr(d_xc_); fr(d_dyn_);
    fr(d_q_); fr(d_k_); fr(d_v_); fr(d_ao_); fr(d_o_);
    fr(d_gate_); fr(d_up_); fr(d_down_); fr(d_hp_);
    graphs_failed_ = false;
    fr(d_pos_); fr(d_pos0_); frh(h_pos0_pin_); fr(d_mv_scr_);
    fr(d_tk_cv_); fr(d_tk_ci_); fr(d_tk_v_); fr(d_tk_i_);
    frh(h_hp_pin_); frh(h_tk_v_pin_); frh(h_tk_i_pin_);

    pred_cb_.clear();
    succ_cb_.clear();
    vram_bytes_ = 0;
    loaded_ = false;
}

void fn_dflash2::reset(int slot) {
    if (!loaded_ || slot < 0 || slot >= n_slots_) return;
    slot_ring & sr = slots_[(size_t) slot];
    sr.ring_hi = 0;
    DF2_CK(cudaSetDevice(dev_));
    DF2_CK(cudaMemset(sr.ring_pos, 0xff, (size_t) RING_CAP * sizeof(int32_t)));
}

void fn_dflash2::load(const std::string & dir, int dev, bool quant_q4, int n_slots) {
    free_all();
    dev_ = dev;
    n_slots_ = std::max(1, n_slots);
    DF2_CK(cudaSetDevice(dev_));

    // 1. Read config.json
    const std::string cfg_path = dir + "/config.json";
    std::ifstream cf(cfg_path);
    if (!cf) throw std::runtime_error("fn_dflash2: cannot open " + cfg_path);
    std::ostringstream ss;
    ss << cf.rdbuf();
    const std::string cfg = ss.str();

    json_get_int(cfg, "hidden_size", H_);
    json_get_int(cfg, "intermediate_size", FF_);
    json_get_int(cfg, "num_hidden_layers", L_);
    json_get_int(cfg, "num_attention_heads", NH_);
    json_get_int(cfg, "num_key_value_heads", NKV_);
    json_get_int(cfg, "head_dim", HD_);
    json_get_int(cfg, "vocab_size", V_);
    json_get_int(cfg, "sliding_window", window_);
    json_get_int(cfg, "block_size", block_size_);
    json_get_float(cfg, "rms_norm_eps", eps_);
    json_get_float(cfg, "rope_theta", rope_theta_);
    json_get_bool(cfg, "is_causal", is_causal_);
    json_get_int(cfg, "mask_token_id", mask_token_id_);
    json_get_int(cfg, "conv_kernel_size", conv_k_);
    json_get_int(cfg, "conv_group_size", conv_gs_);
    json_get_int(cfg, "selector_rank", sel_rank_);
    json_get_int(cfg, "selector_top_k", sel_topk_);
    json_get_float(cfg, "output_multiplier", out_mult_);
    json_get_int_array(cfg, "target_layer_ids", target_layer_ids_);

    if (block_size_ != BLOCK_SIZE || conv_k_ != 2 || HD_ != 128 || sel_topk_ != TOP_K || target_layer_ids_.empty()) {
        throw std::runtime_error("fn_dflash2: unsupported config geometry");
    }
    conv_g_ = H_ / conv_gs_;
    // Experiment switches: P100E_FN_DF2_CAUSAL=0|1 overrides config is_causal (the block's self-attention mask);
    // P100E_FN_DF2_TAP_OFF=<n> overrides the tap layer offset (default 1).
    if (const char * e = getenv("P100E_FN_DF2_CAUSAL"); e && *e) is_causal_ = atoi(e) != 0;
    int tap_off = 1;
    if (const char * e = getenv("P100E_FN_DF2_TAP_OFF"); e && *e) tap_off = atoi(e);
    // Qwen4 DFlash2 taps block-input of layer (target_layer_ids[k] + 1)
    tap_layers_.clear();
    for (int tid : target_layer_ids_) tap_layers_.push_back(tid + tap_off);

    // 2. Open model.safetensors & parse header
    const std::string st_path = dir + "/model.safetensors";
    FILE * f = std::fopen(st_path.c_str(), "rb");
    if (!f) throw std::runtime_error("fn_dflash2: cannot open " + st_path);
    uint64_t hdr_len = 0;
    if (std::fread(&hdr_len, 8, 1, f) != 1 || hdr_len > (64ull << 20)) {
        std::fclose(f);
        throw std::runtime_error("fn_dflash2: bad safetensors header length");
    }
    std::string hdr((size_t) hdr_len, '\0');
    if (std::fread(hdr.data(), 1, (size_t) hdr_len, f) != hdr_len) {
        std::fclose(f);
        throw std::runtime_error("fn_dflash2: truncated safetensors header");
    }
    const uint64_t data_base = 8 + hdr_len;
    const auto tensors = parse_safetensors_header(hdr);

    auto read_bf16 = [&](const std::string & name, std::vector<uint16_t> & out, std::vector<int64_t> * sh = nullptr) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            std::fclose(f);
            throw std::runtime_error("fn_dflash2: missing tensor " + name);
        }
        const st_tensor & t = it->second;
        if (t.dtype != "BF16") {
            std::fclose(f);
            throw std::runtime_error("fn_dflash2: expected BF16 for " + name + ", got " + t.dtype);
        }
        const uint64_t nbytes = t.off1 - t.off0;
        out.resize((size_t) (nbytes / 2));
        file_seek64(f, data_base + t.off0);
        if (std::fread(out.data(), 1, (size_t) nbytes, f) != nbytes) {
            std::fclose(f);
            throw std::runtime_error("fn_dflash2: short read on " + name);
        }
        if (sh) *sh = t.shape;
    };

    auto alloc_dev = [&](auto *& ptr, size_t n_elems) {
        const size_t bytes = n_elems * sizeof(*ptr);
        DF2_CK(cudaMalloc(&ptr, bytes));
        vram_bytes_ += bytes;
    };

    auto load_f32_vec = [&](const std::string & name, float *& d_ptr, int64_t expect_n) {
        std::vector<uint16_t> raw;
        read_bf16(name, raw);
        if ((int64_t) raw.size() != expect_n) {
            std::fclose(f);
            throw std::runtime_error("fn_dflash2: size mismatch for " + name);
        }
        std::vector<float> f32(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) f32[i] = bf16_to_f32(raw[i]);
        alloc_dev(d_ptr, f32.size());
        DF2_CK(cudaMemcpy(d_ptr, f32.data(), f32.size() * 4, cudaMemcpyHostToDevice));
    };

    const uint32_t qtype = quant_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    auto load_qmat = [&](const std::string & name, qweight & w, int64_t n_out, int64_t n_in) {
        std::vector<uint16_t> raw;
        std::vector<int64_t> sh;
        read_bf16(name, raw, &sh);
        if (sh.size() != 2 || sh[0] != n_out || sh[1] != n_in) {
            std::fclose(f);
            throw std::runtime_error("fn_dflash2: shape mismatch for " + name);
        }
        std::vector<uint8_t> qbuf;
        if (quant_q4) quantize_bf16_to_q4_0(raw.data(), n_out, n_in, qbuf);
        else          quantize_bf16_to_q8_0(raw.data(), n_out, n_in, qbuf);
        w.bytes = qbuf.size();
        DF2_CK(cudaMalloc(&w.d, w.bytes));
        vram_bytes_ += w.bytes;
        DF2_CK(cudaMemcpy(w.d, qbuf.data(), w.bytes, cudaMemcpyHostToDevice));
        w.pk = fast::pack_weight(qtype, w.d, n_in, n_out, nullptr);
    };

    // 3. Load weights
    load_qmat("fc.weight", fc_, H_, (int64_t) n_taps() * H_);
    load_f32_vec("hidden_norm.weight", hidden_norm_, H_);
    load_f32_vec("norm.weight", final_norm_, H_);
    load_qmat("candidate_selector.hidden_projection.weight", sel_hidden_proj_, sel_rank_, H_);

    // Selector codebooks stay in host RAM (0 MiB VRAM)
    read_bf16("candidate_selector.predecessor_codebook", pred_cb_);
    read_bf16("candidate_selector.successor_codebook", succ_cb_);
    if ((int64_t) pred_cb_.size() != (int64_t) V_ * sel_rank_ ||
        (int64_t) succ_cb_.size() != (int64_t) V_ * sel_rank_) {
        std::fclose(f);
        throw std::runtime_error("fn_dflash2: selector codebook size mismatch");
    }

    lw_.resize((size_t) L_);
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        layer_w & lw = lw_[(size_t) l];
        load_f32_vec(p + "input_layernorm.weight", lw.input_ln, H_);
        load_f32_vec(p + "post_attention_layernorm.weight", lw.post_ln, H_);
        load_f32_vec(p + "attention_conv.base_kernel", lw.attn_conv_base, (int64_t) 2 * conv_k_ * H_);
        load_qmat(p + "attention_conv.kernel_projection.weight", lw.attn_conv_proj, (int64_t) 2 * conv_k_ * conv_g_, H_);
        load_qmat(p + "self_attn.q_proj.weight", lw.q_proj, (int64_t) NH_ * HD_, H_);
        load_qmat(p + "self_attn.k_proj.weight", lw.k_proj, (int64_t) NKV_ * HD_, H_);
        load_qmat(p + "self_attn.v_proj.weight", lw.v_proj, (int64_t) NKV_ * HD_, H_);
        load_qmat(p + "self_attn.o_proj.weight", lw.o_proj, H_, (int64_t) NH_ * HD_);
        load_f32_vec(p + "self_attn.q_norm.weight", lw.q_norm, HD_);
        load_f32_vec(p + "self_attn.k_norm.weight", lw.k_norm, HD_);
        load_f32_vec(p + "mlp_conv.base_kernel", lw.mlp_conv_base, (int64_t) 2 * conv_k_ * H_);
        load_qmat(p + "mlp_conv.kernel_projection.weight", lw.mlp_conv_proj, (int64_t) 2 * conv_k_ * conv_g_, H_);
        load_qmat(p + "mlp.gate_proj.weight", lw.gate_proj, FF_, H_);
        load_qmat(p + "mlp.up_proj.weight", lw.up_proj, FF_, H_);
        load_qmat(p + "mlp.down_proj.weight", lw.down_proj, H_, FF_);
    }
    std::fclose(f);

    // 4. Allocate per-slot KV rings & scratch buffers
    slots_.resize((size_t) n_slots_);
    const size_t ring_elems = (size_t) RING_CAP * NKV_ * HD_;
    for (int sl = 0; sl < n_slots_; ++sl) {
        slot_ring & sr = slots_[(size_t) sl];
        sr.kring.resize((size_t) L_, nullptr);
        sr.vring.resize((size_t) L_, nullptr);
        for (int l = 0; l < L_; ++l) {
            alloc_dev(sr.kring[(size_t) l], ring_elems);
            alloc_dev(sr.vring[(size_t) l], ring_elems);
        }
        alloc_dev(sr.ring_pos, (size_t) RING_CAP);
    }

    alloc_dev(d_taps_cat_, (size_t) BLOCK_SIZE * n_taps() * H_);
    alloc_dev(d_fcy_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_kc_, (size_t) BLOCK_SIZE * NKV_ * HD_);
    alloc_dev(d_vc_, (size_t) BLOCK_SIZE * NKV_ * HD_);
    alloc_dev(d_h_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_xn_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_xc_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_dyn_, (size_t) BLOCK_SIZE * 2 * conv_k_ * conv_g_);
    alloc_dev(d_q_, (size_t) BLOCK_SIZE * NH_ * HD_);
    alloc_dev(d_k_, (size_t) BLOCK_SIZE * NKV_ * HD_);
    alloc_dev(d_v_, (size_t) BLOCK_SIZE * NKV_ * HD_);
    alloc_dev(d_ao_, (size_t) BLOCK_SIZE * NH_ * HD_);
    alloc_dev(d_o_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_gate_, (size_t) BLOCK_SIZE * FF_);
    alloc_dev(d_up_, (size_t) BLOCK_SIZE * FF_);
    alloc_dev(d_down_, (size_t) BLOCK_SIZE * H_);
    alloc_dev(d_hp_, (size_t) N_DRAFTS * sel_rank_);
    alloc_dev(d_pos_, (size_t) BLOCK_SIZE);
    alloc_dev(d_pos0_, 1);
    DF2_CK(cudaMallocHost(&h_pos0_pin_, sizeof(int32_t)));
    graphs_on_ = !(std::getenv("P100E_FN_DF2_GRAPHS") && std::atoi(std::getenv("P100E_FN_DF2_GRAPHS")) == 0);

    const int64_t max_in = std::max<int64_t>({(int64_t) n_taps() * H_, FF_, H_});
    const size_t mv_scr_b = fast::matvec_scratch_bytes(max_in, BLOCK_SIZE);
    DF2_CK(cudaMalloc(&d_mv_scr_, mv_scr_b));
    vram_bytes_ += mv_scr_b;

    tk_cap_chunks_ = (V_ + TK_CH - 1) / TK_CH;
    alloc_dev(d_tk_cv_, (size_t) N_DRAFTS * tk_cap_chunks_ * TOP_K);
    alloc_dev(d_tk_ci_, (size_t) N_DRAFTS * tk_cap_chunks_ * TOP_K);
    alloc_dev(d_tk_v_, (size_t) N_DRAFTS * TOP_K);
    alloc_dev(d_tk_i_, (size_t) N_DRAFTS * TOP_K);

    DF2_CK(cudaMallocHost(&h_hp_pin_, (size_t) N_DRAFTS * sel_rank_ * sizeof(float)));
    DF2_CK(cudaMallocHost(&h_tk_v_pin_, (size_t) N_DRAFTS * TOP_K * sizeof(float)));
    DF2_CK(cudaMallocHost(&h_tk_i_pin_, (size_t) N_DRAFTS * TOP_K * sizeof(int32_t)));

    loaded_ = true;
    for (int sl = 0; sl < n_slots_; ++sl) reset(sl);
    DF2_CK(cudaDeviceSynchronize());

    std::printf("fn_dflash2: loaded %s (%d layers, H=%d, FF=%d, %s, %d slots, %.1f MiB VRAM, host codebooks %.1f MiB, taps=[",
                dir.c_str(), L_, H_, FF_, quant_q4 ? "Q4_0" : "Q8_0", n_slots_,
                vram_bytes_ / (1024.0 * 1024.0),
                (pred_cb_.size() + succ_cb_.size()) * 2.0 / (1024.0 * 1024.0));
    for (size_t i = 0; i < tap_layers_.size(); ++i) std::printf("%s%d", i ? "," : "", tap_layers_[i]);
    std::printf("], is_causal=%d)\n", (int) is_causal_);
    std::fflush(stdout);
}

void fn_dflash2::push_context_concat(const float * taps_concat_d, int pos0, int n, cudaStream_t s, int slot) {
    if (!loaded_ || n <= 0 || slot < 0 || slot >= n_slots_) return;
    // P100E_FN_DF2_NOCTX=1 (experiment): feed no target context, the block sees only itself
    static const bool noctx = getenv("P100E_FN_DF2_NOCTX") && atoi(getenv("P100E_FN_DF2_NOCTX")) != 0;
    if (noctx) return;
    slot_ring & sr = slots_[(size_t) slot];
    const int tap_w = n_taps() * H_;
    const int nkv_hd = NKV_ * HD_;
    for (int r0 = 0; r0 < n; r0 += BLOCK_SIZE) {
        const int m = std::min(BLOCK_SIZE, n - r0);
        const int p0 = pos0 + r0;
        const float * src = taps_concat_d + (size_t) r0 * tap_w;
        fast::matvec(fc_.pk, src, d_fcy_, m, d_mv_scr_, s);
        k::rmsnorm(d_fcy_, hidden_norm_, d_fcy_, m, H_, eps_, s);
        df2_fill_pos_k<<<1, BLOCK_SIZE, 0, s>>>(d_pos_, p0, m);
        for (int l = 0; l < L_; ++l) {
            const layer_w & lw = lw_[(size_t) l];
            fast::matvec(lw.k_proj.pk, d_fcy_, d_kc_, m, d_mv_scr_, s);
            fast::matvec(lw.v_proj.pk, d_fcy_, d_vc_, m, d_mv_scr_, s);
            k::rmsnorm(d_kc_, lw.k_norm, d_kc_, (int64_t) m * NKV_, HD_, eps_, s);
            k::rope_neox(d_kc_, d_pos_, m, NKV_, HD_, HD_, rope_theta_, s);
            df2_ring_write_k<<<dim3((nkv_hd + 255) / 256, m), 256, 0, s>>>(
                d_kc_, d_vc_, sr.kring[(size_t) l], sr.vring[(size_t) l], sr.ring_pos,
                p0, m, nkv_hd, RING_CAP);
        }
    }
    sr.ring_hi = pos0 + n;
}

void fn_dflash2::push_context_planes(const float * const * tap_planes, int pos0, int n, cudaStream_t s, int slot) {
    if (!loaded_ || n <= 0 || slot < 0 || slot >= n_slots_) return;
    const int nt = n_taps();
    const int total = nt * H_;
    for (int r0 = 0; r0 < n; r0 += BLOCK_SIZE) {
        const int m = std::min(BLOCK_SIZE, n - r0);
        df2_planes_arg arg;
        arg.n_taps = nt;
        for (int k = 0; k < nt; ++k) arg.p[k] = tap_planes[k] + (size_t) r0 * H_;
        df2_concat_planes_k<<<dim3((total + 255) / 256, m), 256, 0, s>>>(arg, d_taps_cat_, m, H_);
        push_context_concat(d_taps_cat_, pos0 + r0, m, s, slot);
    }
}

void fn_dflash2::run_block_backbone(int pos0, const float * embed_blk_d, cudaStream_t s, int slot) {
    const slot_ring & sr = slots_[(size_t) slot];
    const int M = BLOCK_SIZE;
    const float scale = 1.0f / std::sqrt((float) HD_);
    DF2_CK(cudaMemcpyAsync(d_h_, embed_blk_d, (size_t) M * H_ * sizeof(float), cudaMemcpyDeviceToDevice, s));
    df2_fill_pos_dev_k<<<1, M, 0, s>>>(d_pos_, d_pos0_, M);

    for (int l = 0; l < L_; ++l) {
        const layer_w & lw = lw_[(size_t) l];

        // Attention sublayer
        k::rmsnorm(d_h_, lw.input_ln, d_xn_, M, H_, eps_, s);
        fast::matvec(lw.attn_conv_proj.pk, d_xn_, d_dyn_, M, d_mv_scr_, s);
        df2_conv2_prepare_k<<<dim3((H_ + 255) / 256, M), 256, 0, s>>>(
            d_xn_, d_dyn_, lw.attn_conv_base, d_xc_, M, H_, conv_g_, conv_gs_);

        fast::matvec(lw.q_proj.pk, d_xc_, d_q_, M, d_mv_scr_, s);
        fast::matvec(lw.k_proj.pk, d_xc_, d_k_, M, d_mv_scr_, s);
        fast::matvec(lw.v_proj.pk, d_xc_, d_v_, M, d_mv_scr_, s);

        k::rmsnorm(d_q_, lw.q_norm, d_q_, (int64_t) M * NH_, HD_, eps_, s);
        k::rmsnorm(d_k_, lw.k_norm, d_k_, (int64_t) M * NKV_, HD_, eps_, s);
        k::rope_neox(d_q_, d_pos_, M, NH_, HD_, HD_, rope_theta_, s);
        k::rope_neox(d_k_, d_pos_, M, NKV_, HD_, HD_, rope_theta_, s);

        df2_attn_k<<<dim3(NH_, M), 128, 0, s>>>(
            d_q_, d_k_, d_v_, sr.kring[(size_t) l], sr.vring[(size_t) l], sr.ring_pos,
            d_ao_, d_pos0_, M, NH_, NKV_, window_, RING_CAP, is_causal_, scale);

        fast::matvec(lw.o_proj.pk, d_ao_, d_o_, M, d_mv_scr_, s);
        df2_conv2_finish_add_k<<<dim3((H_ + 255) / 256, M), 256, 0, s>>>(
            d_o_, d_dyn_, lw.attn_conv_base + 2 * H_, d_h_, M, H_, conv_g_, conv_gs_);

        // MLP sublayer
        k::rmsnorm(d_h_, lw.post_ln, d_xn_, M, H_, eps_, s);
        fast::matvec(lw.mlp_conv_proj.pk, d_xn_, d_dyn_, M, d_mv_scr_, s);
        df2_conv2_prepare_k<<<dim3((H_ + 255) / 256, M), 256, 0, s>>>(
            d_xn_, d_dyn_, lw.mlp_conv_base, d_xc_, M, H_, conv_g_, conv_gs_);

        fast::matvec(lw.gate_proj.pk, d_xc_, d_gate_, M, d_mv_scr_, s);
        fast::matvec(lw.up_proj.pk, d_xc_, d_up_, M, d_mv_scr_, s);
        k::silu_mul(d_gate_, d_up_, (int64_t) M * FF_, s);
        fast::matvec(lw.down_proj.pk, d_gate_, d_down_, M, d_mv_scr_, s);

        df2_conv2_finish_add_k<<<dim3((H_ + 255) / 256, M), 256, 0, s>>>(
            d_down_, d_dyn_, lw.mlp_conv_base + 2 * H_, d_h_, M, H_, conv_g_, conv_gs_);
    }

    k::rmsnorm(d_h_, final_norm_, d_xn_, M, H_, eps_, s);
}

std::vector<float> fn_dflash2::debug_forward_block(int pos0, const float * embed_blk_d, cudaStream_t s, int slot) {
    *h_pos0_pin_ = pos0;
    DF2_CK(cudaMemcpyAsync(d_pos0_, h_pos0_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    run_block_backbone(pos0, embed_blk_d, s, slot);
    std::vector<float> out((size_t) BLOCK_SIZE * H_);
    DF2_CK(cudaMemcpyAsync(out.data(), d_xn_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    DF2_CK(cudaStreamSynchronize(s));
    return out;
}

void fn_dflash2::select_walk_host(int32_t anchor_tok, const float * hp_host,
                                  const int32_t * top_ids, const float * top_vals,
                                  int32_t out_tok[N_DRAFTS], float out_prob[N_DRAFTS]) const {
    std::vector<float> vp((size_t) sel_rank_);
    int32_t prev = anchor_tok;
    for (int e = 0; e < N_DRAFTS; ++e) {
        const float * hp = hp_host + (size_t) e * sel_rank_;
        const uint16_t * pred_row = pred_cb_.data() + (size_t) prev * sel_rank_;
        for (int r = 0; r < sel_rank_; ++r) vp[(size_t) r] = bf16_to_f32(pred_row[r]) * hp[r];

        float scores[TOP_K];
        int32_t toks[TOP_K];
        int best_c = 0;
        float best_s = -1e30f;
        for (int c = 0; c < TOP_K; ++c) {
            const int32_t tok = top_ids[e * TOP_K + c];
            toks[c] = tok;
            const float unary = top_vals[e * TOP_K + c] * out_mult_;
            const uint16_t * succ_row = succ_cb_.data() + (size_t) tok * sel_rank_;
            float dot = 0.0f;
            for (int r = 0; r < sel_rank_; ++r) dot += vp[(size_t) r] * bf16_to_f32(succ_row[r]);
            scores[c] = unary + dot;
            if (scores[c] > best_s) { best_s = scores[c]; best_c = c; }
        }
        float sum_exp = 0.0f;
        for (int c = 0; c < TOP_K; ++c) sum_exp += std::exp(scores[c] - best_s);
        out_tok[e] = toks[best_c];
        out_prob[e] = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
        prev = out_tok[e];
    }
}

void fn_dflash2::draft(int32_t anchor_tok, int pos0, const float * embed_blk_d,
                       const fast::packed_weight & lm_head, const int32_t * head_vocab,
                       float * logits_d, void * mv_scratch_d,
                       int32_t out_tok[N_DRAFTS], float out_prob[N_DRAFTS], cudaStream_t s, int slot) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("fn_dflash2: slot out of range");
    slot_ring & sr = slots_[(size_t) slot];
    *h_pos0_pin_ = pos0;
    DF2_CK(cudaMemcpyAsync(d_pos0_, h_pos0_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    auto enqueue_body = [&]() {
        run_block_backbone(pos0, embed_blk_d, s, slot);
        const float * h_draft = d_xn_ + H_;
        fast::matvec(sel_hidden_proj_.pk, h_draft, d_hp_, N_DRAFTS, d_mv_scr_, s);
        fast::matvec(lm_head, h_draft, logits_d, N_DRAFTS, mv_scratch_d, s);

        const int Vh = (int) lm_head.n_out;
        const int n_chunks = (Vh + TK_CH - 1) / TK_CH;
        df2_topk16_stage1_k<<<dim3(n_chunks, N_DRAFTS), TK_NT, 0, s>>>(logits_d, d_tk_cv_, d_tk_ci_, Vh, n_chunks);
        df2_topk16_stage2_k<<<dim3(N_DRAFTS), TK_NT, 0, s>>>(d_tk_cv_, d_tk_ci_, d_tk_v_, d_tk_i_, n_chunks * TOP_K);

        DF2_CK(cudaMemcpyAsync(h_hp_pin_, d_hp_, (size_t) N_DRAFTS * sel_rank_ * sizeof(float), cudaMemcpyDeviceToHost, s));
        DF2_CK(cudaMemcpyAsync(h_tk_v_pin_, d_tk_v_, (size_t) N_DRAFTS * TOP_K * sizeof(float), cudaMemcpyDeviceToHost, s));
        DF2_CK(cudaMemcpyAsync(h_tk_i_pin_, d_tk_i_, (size_t) N_DRAFTS * TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    };

    const draft_graph_key key{embed_blk_d, lm_head.data, lm_head.n_out, logits_d, mv_scratch_d};
    if (graphs_on_ && !graphs_failed_ && s != nullptr) {
        if (!sr.graph || !(sr.gkey == key)) {
            if (sr.graph) { cudaGraphExecDestroy(sr.graph); sr.graph = nullptr; }
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                enqueue_body();
                if (cudaStreamEndCapture(s, &g) == cudaSuccess && g != nullptr) {
                    cudaError_t ie = cudaGraphInstantiate(&sr.graph, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie == cudaSuccess) {
                        sr.gkey = key;
                    } else {
                        (void) cudaGetLastError();
                        sr.graph = nullptr;
                        graphs_failed_ = true;
                    }
                } else {
                    (void) cudaGetLastError();
                    if (g) cudaGraphDestroy(g);
                    graphs_failed_ = true;
                }
            } else {
                (void) cudaGetLastError();
                graphs_failed_ = true;
            }
        }
        if (sr.graph) {
            DF2_CK(cudaGraphLaunch(sr.graph, s));
        } else {
            enqueue_body();
        }
    } else {
        enqueue_body();
    }
    DF2_CK(cudaStreamSynchronize(s));

    int32_t mapped_ids[N_DRAFTS * TOP_K];
    for (int i = 0; i < N_DRAFTS * TOP_K; ++i) {
        mapped_ids[i] = head_vocab ? head_vocab[h_tk_i_pin_[i]] : h_tk_i_pin_[i];
    }
    select_walk_host(anchor_tok, h_hp_pin_, mapped_ids, h_tk_v_pin_, out_tok, out_prob);
}

} // namespace p100e
