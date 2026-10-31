// Inkling 2 Mini vision encoder (see ink_vision.h). Reference: llama.cpp b12600 tools/mtmd/mtmd-image.cpp
// (img_tool, mtmd_image_preprocessor_inkling2v), models/inkling2v.cpp, mtmd-graph.cpp (build_vit, build_rope_2d,
// resize_position_embeddings, build_patch_merge_permute), mtmd-subcontext.cpp (inp_raw layout, pos_w / pos_h).
#include "ink_vision.h"
#include "gguf.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "../third_party/stb/stb_image.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace p100e::inkv {

#define VK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("CUDA ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#define VB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error( \
    std::string("cuBLAS status ") + std::to_string((int) s_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

constexpr int kPatch = 20, kMerge = 2, kAlign = kPatch * kMerge;
constexpr int kE = 1024, kHeads = 16, kHd = 64, kFF = 4096, kLayers = 23, kOut = 2304, kGrid = 32;
constexpr float kEps = 9.999999747378752e-06f, kTheta = 10000.0f;

bool write_bin(const std::string & path, const float * data, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const int64_t ne[4] = {ne0, ne1, ne2, ne3};
    fwrite(ne, 8, 4, f);
    fwrite(data, 4, (size_t) (ne0 * ne1 * ne2 * ne3), f);
    fclose(f);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// preprocessing

bool load_rgb(const std::string & path, int & w, int & h, std::vector<uint8_t> & rgb, std::string * err) {
    int nc = 0;
    unsigned char * d = stbi_load(path.c_str(), &w, &h, &nc, 3);
    if (!d) {
        if (err) *err = std::string("stb_image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "decode failed");
        return false;
    }
    rgb.assign(d, d + (size_t) w * h * 3);
    stbi_image_free(d);
    return true;
}

bool load_rgb_mem(const uint8_t * data, size_t n, int & w, int & h, std::vector<uint8_t> & rgb, std::string * err) {
    int nc = 0;
    unsigned char * d = stbi_load_from_memory(data, (int) n, &w, &h, &nc, 3);
    if (!d) {
        if (err) *err = std::string("stb_image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "decode failed");
        return false;
    }
    rgb.assign(d, d + (size_t) w * h * 3);
    stbi_image_free(d);
    return true;
}

// img_tool::calc_size_preserved_ratio with align_size = 40, max_pixels set, min_pixels / longest_edge off
static void calc_size(int width, int height, int align, int max_pixels, int & ow, int & oh) {
    if (width <= 0 || height <= 0) { ow = oh = 0; return; }
    auto round_by_factor = [f = align](float x) { const float q = x / static_cast<float>(f); return static_cast<int>(std::round(q)) * f; };
    auto floor_by_factor = [f = align](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };
    int w_bar = std::max(align, round_by_factor((float) width));
    int h_bar = std::max(align, round_by_factor((float) height));
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const auto beta = std::sqrt(static_cast<float>(height) * width / max_pixels);
        h_bar = std::max(align, floor_by_factor(height / beta));
        w_bar = std::max(align, floor_by_factor(width / beta));
    }
    ow = w_bar; oh = h_bar;
}

// img_tool::resize_pillow, RESIZE_ALGO_BICUBIC (Pillow a = -0.5, 22-bit fixed point)
static void resize_bicubic(const uint8_t * src, int sw, int sh, std::vector<uint8_t> & dst, int tw, int th) {
    const int PRECISION_BITS = 32 - 8 - 2;
    const double filter_support = 2.0;
    auto resample_filter = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    auto clip8 = [](int v) -> uint8_t { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t) v; };
    auto precompute = [&](int inSize, int outSize, std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
        double support, scale, filterscale, center, ww, ss;
        int xx, x, ksize, xmin, xmax;
        filterscale = scale = static_cast<double>(inSize) / outSize;
        if (filterscale < 1.0) filterscale = 1.0;
        support = filter_support * filterscale;
        ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        std::vector<double> pre((size_t) outSize * ksize);
        bounds.resize((size_t) outSize * 2);
        for (xx = 0; xx < outSize; xx++) {
            center = (xx + 0.5) * scale;
            ww = 0.0;
            ss = 1.0 / filterscale;
            xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            xmax = static_cast<int>(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            for (x = 0; x < xmax; x++) {
                double w = resample_filter((x + xmin - center + 0.5) * ss);
                pre[(size_t) xx * ksize + x] = w;
                ww += w;
            }
            for (x = 0; x < xmax; x++) if (ww != 0.0) pre[(size_t) xx * ksize + x] /= ww;
            for (; x < ksize; x++) pre[(size_t) xx * ksize + x] = 0;
            bounds[xx * 2 + 0] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }
        weights.resize((size_t) outSize * ksize);
        const double fxp_scale = std::ldexp(1.0, PRECISION_BITS);
        for (size_t i = 0; i < (size_t) outSize * ksize; i++) {
            const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);
            weights[i] = static_cast<int32_t>(rounded);
        }
        return ksize;
    };
    auto horizontal = [&](const uint8_t * s, int in_nx, int in_ny, int out_nx, int ksize, const std::vector<int> & bounds,
                          const std::vector<int32_t> & weights) {
        std::vector<uint8_t> out((size_t) out_nx * in_ny * 3);
        for (int yy = 0; yy < in_ny; yy++) {
            const uint8_t * src_row = s + (size_t) yy * in_nx * 3;
            uint8_t * dst_row = out.data() + (size_t) yy * out_nx * 3;
            for (int xx = 0; xx < out_nx; xx++) {
                const int xmin = bounds[xx * 2 + 0], xcnt = bounds[xx * 2 + 1];
                const int32_t * k = &weights[(size_t) xx * ksize];
                const uint8_t * p = src_row + (size_t) xmin * 3;
                int32_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < xcnt; x++) { s0 += p[0] * k[x]; s1 += p[1] * k[x]; s2 += p[2] * k[x]; p += 3; }
                dst_row[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
                dst_row[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                dst_row[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
            }
        }
        return out;
    };
    auto vertical = [&](const uint8_t * s, int in_nx, int out_ny, int ksize, const std::vector<int> & bounds,
                        const std::vector<int32_t> & weight) {
        const size_t row = (size_t) in_nx * 3;
        std::vector<uint8_t> out(row * out_ny);
        std::vector<int32_t> acc(row);
        for (int yy = 0; yy < out_ny; yy++) {
            const int ymin = bounds[yy * 2 + 0], ycnt = bounds[yy * 2 + 1];
            const int32_t * k = &weight[(size_t) yy * ksize];
            std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));
            for (int y = 0; y < ycnt; y++) {
                const uint8_t * sr = s + (size_t) (ymin + y) * row;
                const int32_t w = k[y];
                for (size_t i = 0; i < row; i++) acc[i] += sr[i] * w;
            }
            uint8_t * dr = out.data() + (size_t) yy * row;
            for (size_t i = 0; i < row; i++) dr[i] = clip8(acc[i] >> PRECISION_BITS);
        }
        return out;
    };
    const bool nh = tw != sw, nv = th != sh;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = 0, kv = 0;
    if (nh) kh = precompute(sw, tw, bh, wh);
    if (nv) kv = precompute(sh, th, bv, wv);
    if (nh && nv) { auto t = horizontal(src, sw, sh, tw, kh, bh, wh); dst = vertical(t.data(), tw, th, kv, bv, wv); }
    else if (nh) dst = horizontal(src, sw, sh, tw, kh, bh, wh);
    else if (nv) dst = vertical(src, sw, th, kv, bv, wv);
    else dst.assign(src, src + (size_t) sw * sh * 3);
}

static int align_up(int x, int a) { return (x + a - 1) / a * a; }

image preprocess(const uint8_t * rgb, int w, int h, int max_tokens) {
    if (w <= 0 || h <= 0) throw std::runtime_error("inkv: empty image");
    const int64_t max_pixels = (int64_t) max_tokens * kAlign * kAlign;
    int sw = w, sh = h;
    std::vector<uint8_t> resized;
    const uint8_t * src = rgb;
    if ((int64_t) align_up(w, kAlign) * align_up(h, kAlign) > max_pixels) {
        calc_size(w, h, kAlign, (int) max_pixels, sw, sh);
        resize_bicubic(rgb, w, h, resized, sw, sh);
        src = resized.data();
    }
    image out;
    out.nx = align_up(sw, kAlign);
    out.ny = align_up(sh, kAlign);
    const size_t n = (size_t) out.nx * out.ny;
    // interleaved -1 padded raw values, normalized as mtmd_image_f32::normalize: (x - 127.5f) / 127.5f
    const float mean = 0.5f * 255.0f, sd = 0.5f * 255.0f;
    out.data.assign(n * 3, (-1.0f - mean) / sd);
    for (int y = 0; y < sh; y++)
        for (int x = 0; x < sw; x++)
            for (int c = 0; c < 3; c++)
                out.data[(size_t) c * n + (size_t) y * out.nx + x] = ((float) src[((size_t) y * sw + x) * 3 + c] - mean) / sd;
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// kernels

namespace k {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
template <bool MAX>
__device__ float block_red(float v, float * red) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wi] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : (MAX ? -INFINITY : 0.0f);
    return MAX ? warp_max(v) : warp_sum(v);
}

// layer norm over rows of kE (256 threads, 4 values each): y = ((x - mean) / sqrt(var + eps)) * w + b
__global__ void layernorm(const float * x, const float * w, const float * b, float * yf, __half * yh) {
    __shared__ float red[32];
    const float * xr = x + (size_t) blockIdx.x * kE;
    float v[4];
    float s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = xr[threadIdx.x + i * 256]; s += v[i]; }
    const float mean = block_red<false>(s, red) / kE;
    float s2 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] -= mean; s2 += v[i] * v[i]; }
    const float var = block_red<false>(s2, red) / kE;
    const float sc = 1.0f / sqrtf(var + kEps);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int c = threadIdx.x + i * 256;
        const float y = (v[i] * sc) * w[c] + b[c];
        if (yf) yf[(size_t) blockIdx.x * kE + c] = y;
        if (yh) yh[(size_t) blockIdx.x * kE + c] = __float2half_rn(y);
    }
}

__global__ void f2h(const float * x, __half * y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}
__global__ void add_inplace(float * y, const float * a, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] += a[i];
}
// y[r][c] += b[c]
__global__ void bias(float * y, const float * b, int64_t rows, int cols) {
    const int64_t n = rows * cols;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] += b[i % cols];
}
// res[r][c] = res + (y + b) * ls
__global__ void bias_scale_res(const float * y, const float * b, const float * ls, float * res, int64_t rows, int cols) {
    const int64_t n = rows * cols;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int c = (int) (i % cols);
        res[i] = res[i] + (y[i] + b[c]) * ls[c];
    }
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }
// out = f16(gelu(y + b)) (b may be null)
__global__ void bias_gelu_h(const float * y, const float * b, __half * out, int64_t rows, int cols) {
    const int64_t n = rows * cols;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __float2half_rn(gelu_erf(b ? y[i] + b[i % cols] : y[i]));
}
// 2D RoPE (ggml NORMAL mode, adjacent pairs): dims [0, 32) with the x position, [32, 64) with the y position.
// cs: [N][2][16][2] (cos, sin) per token for (x, y)
__global__ void rope2d(float * q, const float * cs, int N) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;   // (token, head, pair)
    if (i >= (int64_t) N * kHeads * 32) return;
    const int pr = (int) (i % 32), t = (int) (i / (32 * kHeads)), hh = (int) ((i / 32) % kHeads);
    const int half_ = pr / 16, j = pr % 16;
    const float c = cs[(((size_t) t * 2 + half_) * 16 + j) * 2 + 0];
    const float s = cs[(((size_t) t * 2 + half_) * 16 + j) * 2 + 1];
    float * p = q + (size_t) t * kE + hh * kHd + half_ * 32 + 2 * j;
    const float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}
// softmax(scale * row) in place, rows of n
__global__ void softmax(float * s, int n, float scale) {
    __shared__ float red[32];
    float * r = s + (size_t) blockIdx.x * n;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, r[i] * scale);
    mx = block_red<true>(mx, red);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float e = expf(r[i] * scale - mx); r[i] = e; sum += e; }
    sum = block_red<false>(sum, red);
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}
// 2x2 patch merge (CLS dropped): out[t = yp * tx + xp] = [p(2xp, 2yp), p(2xp+1, 2yp), p(2xp, 2yp+1), p(2xp+1, 2yp+1)]
__global__ void merge(const float * x, float * out, int pw, int tx, int ty) {
    const int64_t n = (int64_t) tx * ty * 4 * kE;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = (int) (i % kE), q = (int) ((i / kE) % 4);
        const int64_t t = i / (4 * kE);
        const int xp = (int) (t % tx), yp = (int) (t / tx);
        const int px = 2 * xp + (q & 1), py = 2 * yp + (q >> 1);
        out[i] = x[(size_t) (1 + py * pw + px) * kE + e];
    }
}

} // namespace k

static int nblk(int64_t n) { return (int) std::min<int64_t>((n + 255) / 256, 65535); }

// ---------------------------------------------------------------------------------------------------------------------
// encoder

struct layer_w {
    __half *wq, *wk, *wv, *wo, *wup, *wdown;
    float *bq, *bk, *bv, *bo, *bup, *bdown, *ln1w, *ln1b, *ln2w, *ln2b, *ls1, *ls2;
};

struct encoder::impl {
    gguf_file g;
    int dev = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<void *> allocs;
    __half *patch_w = nullptr, *mm1 = nullptr, *mm2 = nullptr;
    float *pre_w = nullptr, *pre_b = nullptr;
    std::vector<float> pos_embd, cls;   // host: [1024 positions][1024], class_embd + class_position_embd
    std::vector<layer_w> L;

    explicit impl(const std::string & path) : g(path) {}
    ~impl() {
        if (cb) cublasDestroy(cb);
        for (void * p : allocs) cudaFree(p);
        if (s) cudaStreamDestroy(s);
    }
    const gguf_tensor * T(const std::string & n, int64_t ne0, int64_t ne1 = 1) {
        const gguf_tensor * t = g.find(n);
        if (!t) throw std::runtime_error("inkv: missing tensor " + n);
        if (t->ne[0] != ne0 || t->ne[1] * t->ne[2] * t->ne[3] != ne1)
            throw std::runtime_error("inkv: unexpected shape of " + n);
        return t;
    }
    void * up(const void * src, size_t nb) {
        void * d = nullptr;
        VK(cudaMalloc(&d, nb));
        allocs.push_back(d);
        VK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
        return d;
    }
    float * f32(const std::string & n, int64_t ne0) {
        const gguf_tensor * t = T(n, ne0);
        if (t->type != 0) throw std::runtime_error("inkv: " + n + " is not F32");
        return (float *) up(t->data, (size_t) ne0 * 4);
    }
    __half * f16(const std::string & n, int64_t ne0, int64_t ne1) {
        const gguf_tensor * t = T(n, ne0, ne1);
        if (t->type != 1) throw std::runtime_error("inkv: " + n + " is not F16");
        return (__half *) up(t->data, (size_t) ne0 * ne1 * 2);
    }
    void gemm(const __half * W, const __half * X, float * Y, int N, int in, int out) {
        const float one = 1.0f, zero = 0.0f;
        VB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, out, N, in, &one, W, CUDA_R_16F, in, X, CUDA_R_16F, in, &zero, Y,
                        CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
};

encoder::encoder(const std::string & mmproj, int device) : p_(new impl(mmproj)) {
    auto & P = *p_;
    const auto & g = P.g;
    if (g.get_str("clip.vision.projector_type", "") != "inkling2v")
        throw std::runtime_error("inkv: " + mmproj + " is not an inkling2v mmproj");
    if (g.get_int("clip.vision.embedding_length", 0) != kE || g.get_int("clip.vision.block_count", 0) != kLayers ||
        g.get_int("clip.vision.patch_size", 0) != kPatch || g.get_int("clip.vision.projection_dim", 0) != kOut ||
        g.get_int("clip.vision.attention.head_count", 0) != kHeads || g.get_int("clip.vision.feed_forward_length", 0) != kFF ||
        g.get_int("clip.vision.spatial_merge_size", 0) != kMerge)
        throw std::runtime_error("inkv: unexpected mmproj hyperparameters");
    P.dev = device;
    VK(cudaSetDevice(device));
    VK(cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking));
    VB(cublasCreate(&P.cb));
    VB(cublasSetStream(P.cb, P.s));
    VB(cublasSetMathMode(P.cb, CUBLAS_DEFAULT_MATH));   // no TF32 for the f32 attention GEMMs
    P.patch_w = P.f16("v.patch_embd.weight", kPatch, (int64_t) kPatch * 3 * kE);
    {
        const gguf_tensor * t = P.T("v.position_embd.weight", kE, kGrid * kGrid);
        P.pos_embd.assign((const float *) t->data, (const float *) t->data + (size_t) kE * kGrid * kGrid);
        const gguf_tensor * c = P.T("v.class_embd", kE), * cp = P.T("v.class_position_embd.weight", kE);
        P.cls.resize(kE);
        for (int i = 0; i < kE; i++) P.cls[i] = ((const float *) c->data)[i] + ((const float *) cp->data)[i];
    }
    P.pre_w = P.f32("v.pre_ln.weight", kE);
    P.pre_b = P.f32("v.pre_ln.bias", kE);
    P.L.resize(kLayers);
    for (int il = 0; il < kLayers; il++) {
        auto n = [&](const char * s) { return "v.blk." + std::to_string(il) + "." + s; };
        auto & l = P.L[il];
        l.wq = P.f16(n("attn_q.weight"), kE, kE);     l.bq = P.f32(n("attn_q.bias"), kE);
        l.wk = P.f16(n("attn_k.weight"), kE, kE);     l.bk = P.f32(n("attn_k.bias"), kE);
        l.wv = P.f16(n("attn_v.weight"), kE, kE);     l.bv = P.f32(n("attn_v.bias"), kE);
        l.wo = P.f16(n("attn_out.weight"), kE, kE);   l.bo = P.f32(n("attn_out.bias"), kE);
        l.wup = P.f16(n("ffn_up.weight"), kE, kFF);   l.bup = P.f32(n("ffn_up.bias"), kFF);
        l.wdown = P.f16(n("ffn_down.weight"), kFF, kE); l.bdown = P.f32(n("ffn_down.bias"), kE);
        l.ln1w = P.f32(n("ln1.weight"), kE); l.ln1b = P.f32(n("ln1.bias"), kE);
        l.ln2w = P.f32(n("ln2.weight"), kE); l.ln2b = P.f32(n("ln2.bias"), kE);
        l.ls1 = P.f32(n("ls1.weight"), kE);  l.ls2 = P.f32(n("ls2.weight"), kE);
    }
    if (g.find("mm.1.bias") || g.find("mm.2.bias") || g.find("v.patch_embd.bias") || g.find("v.post_ln.weight"))
        throw std::runtime_error("inkv: mmproj has projector biases / patch bias / post_ln this port does not handle");
    P.mm1 = P.f16("mm.1.weight", 4 * kE, kFF);
    P.mm2 = P.f16("mm.2.weight", kFF, kOut);
}

encoder::~encoder() = default;
int encoder::n_embd() const { return kOut; }

// resize_position_embeddings(GGML_SCALE_MODE_BILINEAR): ggml-cpu upscale, half-pixel, edge-clamped
static void pos_resize(const std::vector<float> & pe, int W, int H, std::vector<float> & out) {
    out.resize((size_t) W * H * kE);
    if (W == kGrid && H == kGrid) { out = pe; return; }
    const float sf0 = (float) W / kGrid, sf1 = (float) H / kGrid, po = 0.5f;
    const int64_t ne00 = kGrid, ne01 = kGrid;
    for (int i1 = 0; i1 < H; i1++) {
        const float y = ((float) i1 + po) / sf1 - po;
        int64_t y0 = (int64_t) floorf(y), y1 = y0 + 1;
        y0 = std::max<int64_t>(0, std::min<int64_t>(y0, ne01 - 1));
        y1 = std::max<int64_t>(0, std::min<int64_t>(y1, ne01 - 1));
        float dy = y - (float) y0;
        dy = std::max(0.0f, std::min(dy, 1.0f));
        for (int i0 = 0; i0 < W; i0++) {
            const float x = ((float) i0 + po) / sf0 - po;
            int64_t x0 = (int64_t) floorf(x), x1 = x0 + 1;
            x0 = std::max<int64_t>(0, std::min<int64_t>(x0, ne00 - 1));
            x1 = std::max<int64_t>(0, std::min<int64_t>(x1, ne00 - 1));
            float dx = x - (float) x0;
            dx = std::max(0.0f, std::min(dx, 1.0f));
            const float * a = &pe[(size_t) (x0 + y0 * kGrid) * kE];
            const float * b = &pe[(size_t) (x1 + y0 * kGrid) * kE];
            const float * c = &pe[(size_t) (x0 + y1 * kGrid) * kE];
            const float * d = &pe[(size_t) (x1 + y1 * kGrid) * kE];
            float * o = &out[(size_t) (i0 + i1 * W) * kE];
            for (int e = 0; e < kE; e++)
                o[e] = a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
        }
    }
}

void encoder::encode(const image & img, std::vector<float> & out, timing * tm) {
    auto & P = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    if (img.nx % kAlign || img.ny % kAlign || img.nx <= 0 || img.ny <= 0) throw std::runtime_error("inkv: image not preprocessed");
    VK(cudaSetDevice(P.dev));
    cudaStream_t s = P.s;
    const int pw = img.nx / kPatch, ph = img.ny / kPatch, Np = pw * ph, N = Np + 1;
    const int tx = img.tx(), ty = img.ty(), Nt = tx * ty;

    // host: im2col (f16, order c, ky, kx like the [20][20][3][1024] kernel), position table, RoPE table
    std::vector<__half> col((size_t) Np * 1200);
    {
        const size_t plane = (size_t) img.nx * img.ny;
        for (int py = 0; py < ph; py++)
            for (int px = 0; px < pw; px++) {
                __half * c = &col[(size_t) (py * pw + px) * 1200];
                for (int ch = 0; ch < 3; ch++)
                    for (int ky = 0; ky < kPatch; ky++)
                        for (int kx = 0; kx < kPatch; kx++)
                            c[ch * 400 + ky * 20 + kx] = __float2half_rn(
                                img.data[ch * plane + (size_t) (py * kPatch + ky) * img.nx + px * kPatch + kx]);
            }
    }
    std::vector<float> pos;   // [N][1024]: row 0 = CLS (class + class_pos), rows 1.. = resized position embeddings
    {
        std::vector<float> pr;
        pos_resize(P.pos_embd, pw, ph, pr);
        pos.resize((size_t) N * kE);
        std::copy(P.cls.begin(), P.cls.end(), pos.begin());
        std::copy(pr.begin(), pr.end(), pos.begin() + kE);
    }
    std::vector<float> cs((size_t) N * 2 * 16 * 2);
    {
        const float theta_scale = powf(kTheta, -2.0f / 32);
        for (int t = 0; t < N; t++) {
            const int p[2] = {t == 0 ? 0 : (t - 1) % pw + 1, t == 0 ? 0 : (t - 1) / pw + 1};
            for (int hf = 0; hf < 2; hf++) {
                float theta = (float) p[hf];
                for (int j = 0; j < 16; j++) {
                    cs[(((size_t) t * 2 + hf) * 16 + j) * 2 + 0] = cosf(theta);
                    cs[(((size_t) t * 2 + hf) * 16 + j) * 2 + 1] = sinf(theta);
                    theta *= theta_scale;
                }
            }
        }
    }

    // device buffers
    const int qc = (int) std::max<int64_t>(1, std::min<int64_t>(N, ((int64_t) 512 << 20) / ((int64_t) kHeads * N * 4)));
    std::vector<void *> tmp;
    auto alloc = [&](size_t nb) { void * d = nullptr; VK(cudaMalloc(&d, nb)); tmp.push_back(d); return d; };
    struct freer { std::vector<void *> & v; ~freer() { for (void * p : v) cudaFree(p); } } fr{tmp};
    __half * dcol = (__half *) alloc(col.size() * 2);
    float * dpos = (float *) alloc(pos.size() * 4);
    float * dcs = (float *) alloc(cs.size() * 4);
    float * X = (float *) alloc((size_t) N * kE * 4);
    float * Q = (float *) alloc((size_t) N * kE * 4);
    float * K = (float *) alloc((size_t) N * kE * 4);
    float * V = (float *) alloc((size_t) N * kE * 4);
    float * O = (float *) alloc((size_t) N * kE * 4);
    float * F = (float *) alloc((size_t) std::max(N * kFF, Nt * 4 * kE) * 4);
    __half * H = (__half *) alloc((size_t) std::max(N * kFF, Nt * 4 * kE) * 2);
    float * S = (float *) alloc((size_t) kHeads * qc * N * 4);
    float * Y = (float *) alloc((size_t) Nt * kOut * 4);
    VK(cudaMemcpyAsync(dcol, col.data(), col.size() * 2, cudaMemcpyHostToDevice, s));
    VK(cudaMemcpyAsync(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, s));
    VK(cudaMemcpyAsync(dcs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, s));

    std::vector<float> hbuf;
    auto dmp = [&](const std::string & name, const float * d, int64_t ne0, int64_t ne1) {
        if (!dump) return;
        hbuf.resize((size_t) ne0 * ne1);
        VK(cudaMemcpyAsync(hbuf.data(), d, hbuf.size() * 4, cudaMemcpyDeviceToHost, s));
        VK(cudaStreamSynchronize(s));
        dump(name, hbuf.data(), ne0, ne1);
    };

    // embeddings: row 0 = 0 + CLS, rows 1.. = conv(patch) + pos
    VK(cudaMemsetAsync(X, 0, (size_t) kE * 4, s));
    P.gemm(P.patch_w, dcol, X + kE, Np, 1200, kE);
    k::add_inplace<<<nblk((int64_t) N * kE), 256, 0, s>>>(X, dpos, (int64_t) N * kE);
    dmp("embeddings", X, kE, N);
    k::layernorm<<<N, 256, 0, s>>>(X, P.pre_w, P.pre_b, X, nullptr);
    dmp("pre_ln", X, kE, N);

    const float kq_scale = 1.0f / sqrtf((float) kHd);
    for (int il = 0; il < kLayers; il++) {
        const auto & l = P.L[il];
        k::layernorm<<<N, 256, 0, s>>>(X, l.ln1w, l.ln1b, nullptr, H);
        P.gemm(l.wq, H, Q, N, kE, kE);
        P.gemm(l.wk, H, K, N, kE, kE);
        P.gemm(l.wv, H, V, N, kE, kE);
        k::bias<<<nblk((int64_t) N * kE), 256, 0, s>>>(Q, l.bq, N, kE);
        k::bias<<<nblk((int64_t) N * kE), 256, 0, s>>>(K, l.bk, N, kE);
        k::bias<<<nblk((int64_t) N * kE), 256, 0, s>>>(V, l.bv, N, kE);
        const int64_t nr = (int64_t) N * kHeads * 32;
        k::rope2d<<<(unsigned) ((nr + 255) / 256), 256, 0, s>>>(Q, dcs, N);
        k::rope2d<<<(unsigned) ((nr + 255) / 256), 256, 0, s>>>(K, dcs, N);
        const float one = 1.0f, zero = 0.0f;
        for (int q0 = 0; q0 < N; q0 += qc) {
            const int qn = std::min(qc, N - q0);
            // S[h][q][k] = K_h(k) . Q_h(q)
            VB(cublasSgemmStridedBatched(P.cb, CUBLAS_OP_T, CUBLAS_OP_N, N, qn, kHd, &one, K, kE, kHd,
                                         Q + (size_t) q0 * kE, kE, kHd, &zero, S, N, (long long) N * qc, kHeads));
            for (int h = 0; h < kHeads; h++)
                k::softmax<<<qn, 256, 0, s>>>(S + (size_t) h * N * qc, N, kq_scale);
            VB(cublasSgemmStridedBatched(P.cb, CUBLAS_OP_N, CUBLAS_OP_N, kHd, qn, N, &one, V, kE, kHd, S, N,
                                         (long long) N * qc, &zero, O + (size_t) q0 * kE, kE, kHd, kHeads));
        }
        k::f2h<<<nblk((int64_t) N * kE), 256, 0, s>>>(O, H, (int64_t) N * kE);
        P.gemm(l.wo, H, Q, N, kE, kE);
        k::bias_scale_res<<<nblk((int64_t) N * kE), 256, 0, s>>>(Q, l.bo, l.ls1, X, N, kE);
        if (il == 0) dmp("ffn_inp-0", X, kE, N);
        k::layernorm<<<N, 256, 0, s>>>(X, l.ln2w, l.ln2b, nullptr, H);
        P.gemm(l.wup, H, F, N, kE, kFF);
        k::bias_gelu_h<<<nblk((int64_t) N * kFF), 256, 0, s>>>(F, l.bup, H, N, kFF);
        P.gemm(l.wdown, H, Q, N, kFF, kE);
        k::bias_scale_res<<<nblk((int64_t) N * kE), 256, 0, s>>>(Q, l.bdown, l.ls2, X, N, kE);
        if (il == 0 || il == 11 || il == kLayers - 1) dmp("layer_out-" + std::to_string(il), X, kE, N);
    }

    // drop CLS, merge 2x2, projector
    k::merge<<<nblk((int64_t) Nt * 4 * kE), 256, 0, s>>>(X, F, pw, tx, ty);
    dmp("pixel_shuffle", F, 4 * kE, Nt);
    k::f2h<<<nblk((int64_t) Nt * 4 * kE), 256, 0, s>>>(F, H, (int64_t) Nt * 4 * kE);
    P.gemm(P.mm1, H, F, Nt, 4 * kE, kFF);
    k::bias_gelu_h<<<nblk((int64_t) Nt * kFF), 256, 0, s>>>(F, nullptr, H, Nt, kFF);
    P.gemm(P.mm2, H, Y, Nt, kFF, kOut);
    VK(cudaGetLastError());
    out.resize((size_t) Nt * kOut);
    VK(cudaMemcpyAsync(out.data(), Y, out.size() * 4, cudaMemcpyDeviceToHost, s));
    VK(cudaStreamSynchronize(s));
    if (dump) dump("projected", out.data(), kOut, Nt);
    if (tm) tm->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<float> encode_file(const std::string & mmproj, const std::string & path, int device, const std::string & dump_dir,
                               int max_tokens) {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    std::string err;
    if (!load_rgb(path, w, h, rgb, &err)) throw std::runtime_error("inkv: " + path + ": " + err);
    const auto t0 = std::chrono::steady_clock::now();
    image img = preprocess(rgb.data(), w, h, max_tokens);
    const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "inkv: %s %d x %d -> %d x %d px, %d x %d = %d tokens (preprocess %.1f ms)\n", path.c_str(), w, h, img.nx,
            img.ny, img.tx(), img.ty(), img.tx() * img.ty(), pre_ms);
    if (!dump_dir.empty() && !write_bin(dump_dir + "/inp_raw.bin", img.data.data(), img.nx, img.ny, 3))
        throw std::runtime_error("inkv: cannot write to " + dump_dir);
    std::vector<float> out;
    encoder enc(mmproj, device);
    if (!dump_dir.empty())
        enc.dump = [&](const std::string & name, const float * d, int64_t ne0, int64_t ne1) {
            if (name != "projected") write_bin(dump_dir + "/" + name + ".bin", d, ne0, ne1);
        };
    timing tm;
    enc.encode(img, out, &tm);
    if (enc.dump) {   // timing without the dump copies
        enc.dump = nullptr;
        enc.encode(img, out, &tm);
    }
    fprintf(stderr, "inkv: encode %.1f ms (device %d)\n", tm.total_ms, device);
    if (!dump_dir.empty()) write_bin(dump_dir + "/embd.bin", out.data(), kOut, (int64_t) out.size() / kOut);
    return out;
}

} // namespace p100e::inkv
