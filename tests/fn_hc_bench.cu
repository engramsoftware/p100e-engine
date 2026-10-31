// p100e-fn-hc-bench: GPU time of the Flash-Next hyper-connection mixer's two matvecs (blk.<il>.hc_attn_down: Q8_0
// [10240 -> 320], hc_attn_up: [320 -> 10240] dequantized to f16 like fn_model::upload_raw) for T = 1..4, back to back
// on one stream with the weights rotated over enough layers to miss L2.
//   p100e-fn-hc-bench <flash-next.gguf> [--dev 0] [--reps 200] [--layers 8]
#include "fast/matvec.cuh"
#include "fn_hc_kernels.cuh"
#include <cmath>
#include "gguf.h"
#include "convert.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
using namespace p100e;

__global__ void silu_scale_ref(float * x, float sc, int64_t n) {   // = fn_model.cu silu_scale_k
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = x[i] * sc; x[i] = v / (1.0f + expf(-v)); }
}
__global__ void f32_to_f16(const float * s, half * d, int64_t n) { const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = __float2half(s[i]); }

static fast::packed_weight upload(const gguf_file & g, const gguf_tensor * t, cudaStream_t s) {
    const int64_t n_in = t->ne[0], n_out = t->ne[1];
    void * d = nullptr;
    const bool fl = t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16;
    if (!fl && n_in % 256 != 0) {   // narrow rows: f16 copy (fn_model::upload_raw)
        void * raw = nullptr; float * f = nullptr;
        CK(cudaMalloc(&raw, t->nbytes)); CK(cudaMalloc(&f, n_in * n_out * 4)); CK(cudaMalloc(&d, n_in * n_out * 2));
        CK(cudaMemcpy(raw, t->data, t->nbytes, cudaMemcpyHostToDevice));
        to_fp32_cuda_t fn = ggml_get_to_fp32_cuda((ggml_type) t->type);
        if (!fn) { fprintf(stderr, "no dequant for type %u\n", t->type); exit(2); }
        fn(raw, f, n_in * n_out, s);
        f32_to_f16<<<(unsigned) ((n_in * n_out + 255) / 256), 256, 0, s>>>(f, (half *) d, n_in * n_out);
        CK(cudaStreamSynchronize(s));
        cudaFree(raw); cudaFree(f);
        return fast::pack_weight(GGML_TYPE_F16, d, n_in, n_out, s);
    }
    CK(cudaMalloc(&d, t->nbytes));
    CK(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
    return fast::pack_weight(t->type, d, n_in, n_out, s);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: p100e-fn-hc-bench model.gguf [--dev 0] [--reps 200] [--layers 8]\n"); return 2; }
    int dev = 0, reps = 200, nl = 8;
    bool head = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dev") dev = atoi(argv[++i]); else if (a == "--reps") reps = atoi(argv[++i]); else if (a == "--layers") nl = atoi(argv[++i]);
        else if (a == "--head") head = true;
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, dev));
    gguf_file g(argv[1]);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    if (head) {   // --head: the LM head (output.weight, every row) at T = 1..4 and the draft head's 65536-row size at T = 1
        const gguf_tensor * t = g.find("output.weight");
        const int64_t NI = t->ne[0], rows[2] = {t->ne[1], 65536};
        float * x = nullptr, * y = nullptr; void * scr = nullptr;
        CK(cudaMalloc(&x, 8 * NI * 4)); CK(cudaMalloc(&y, 8 * t->ne[1] * 4)); CK(cudaMalloc(&scr, fast::matvec_scratch_bytes(NI, 8)));
        std::vector<float> h(8 * NI); for (auto & v : h) v = (float) rand() / RAND_MAX - 0.5f;
        CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int k = 0; k < 2; ++k) {
            const size_t rb = t->nbytes / t->ne[1], bytes = rb * rows[k];
            void * d = nullptr; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, t->data, bytes, cudaMemcpyHostToDevice));
            const fast::packed_weight pk = fast::pack_weight(t->type, d, NI, rows[k], s);
            CK(cudaStreamSynchronize(s));
            for (int T = 1; T <= (k ? 1 : 4); ++T) {
                for (int i = 0; i < 3; ++i) fast::matvec(pk, x, y, T, scr, s);
                CK(cudaEventRecord(a, s));
                for (int i = 0; i < reps; ++i) fast::matvec(pk, x, y, T, scr, s);
                CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
                float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
                const double us = 1e3 * ms / reps;
                // FNV-1a of the output bits (compare across processes / switches)
                std::vector<float> o((size_t) T * rows[k]);
                CK(cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost));
                uint64_t hh = 1469598103934665603ull;
                for (float v : o) { uint32_t u; memcpy(&u, &v, 4); for (int q = 0; q < 4; ++q) { hh ^= (u >> (8 * q)) & 0xff; hh *= 1099511628211ull; } }
                printf("HEAD %s rows %lld T=%d %s: %9.1f us per call  %6.1f GB/s  hash %016llx\n", k ? "draft" : "full ", (long long) rows[k], T, fast::kernel_name(pk), us, bytes / us / 1e3, (unsigned long long) hh);
            }
            cudaFree(d);
        }
        return 0;
    }
    std::vector<fast::packed_weight> down, up;
    for (int il = 0; il < nl; ++il) {
        down.push_back(upload(g, g.find("blk." + std::to_string(il) + ".hc_attn_down.weight"), s));
        up.push_back(upload(g, g.find("blk." + std::to_string(il) + ".hc_attn_up.weight"), s));
    }
    const int64_t NI = down[0].n_in, NO = down[0].n_out;
    printf("%s: hc down type %u layout %d [%lld -> %lld] (%s), up type %u layout %d [%lld -> %lld] (%s)\n", p.name, down[0].type, down[0].layout,
           (long long) NI, (long long) NO, fast::kernel_name(down[0]), up[0].type, up[0].layout, (long long) up[0].n_in, (long long) up[0].n_out, fast::kernel_name(up[0]));
    float *x, *y, *x2, *y2; void * scr;
    CK(cudaMalloc(&x, 8 * NI * 4)); CK(cudaMalloc(&y, 8 * NO * 4)); CK(cudaMalloc(&x2, 8 * NO * 4)); CK(cudaMalloc(&y2, 8 * NI * 4));
    CK(cudaMalloc(&scr, fast::matvec_scratch_bytes(NI, 8)));
    std::vector<float> h(8 * NI); for (auto & v : h) v = (float) rand() / RAND_MAX - 0.5f;
    CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(x2, h.data(), 8 * NO * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float * yr; CK(cudaMalloc(&yr, 8 * NI * 4));
    float * part; CK(cudaMalloc(&part, fnhc::q8r_tile_scratch_bytes(NO)));
    std::vector<float> ha(8 * NI), hb(8 * NI);
    for (int T = 1; T <= 4; ++T) {
        for (int w = 0; w < 2; ++w) {
            for (int alt = 0; alt < 3; ++alt) {   // 0 = fast::matvec (the engine today), 1 = fn_hc_kernels.cuh (P100E_FN_HC_FAST)
                auto call = [&](int i, float * out) {
                    const fast::packed_weight & pk = w ? up[i % nl] : down[i % nl];
                    const float * in = w ? x2 : x;
                    if (alt == 0) fast::matvec(pk, in, out, T, scr, s);
                    else if (w) { if (alt == 1) fnhc::f16_narrow(pk.data, in, out, T, pk.n_in, pk.n_out, s); else fnhc::f16s_gemv(pk.data, in, out, T, pk.n_in, pk.n_out, s); }
                    else if (alt == 1) fnhc::q8r_splitk(pk.data, in, out, T, pk.n_in, pk.n_out, s);
                    else fnhc::q8r_tile(pk.data, in, out, part, T, pk.n_in, pk.n_out, s);
                };
                for (int i = 0; i < 10; ++i) call(i, w ? y2 : y);
                CK(cudaEventRecord(a, s));
                for (int i = 0; i < reps; ++i) call(i, w ? y2 : y);
                CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
                float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
                const double us = 1e3 * ms / reps, bytes = (double) (w ? up[0].bytes : down[0].bytes);
                // accuracy vs fast::matvec on layer 0
                const int64_t no = w ? up[0].n_out : down[0].n_out;
                call(0, yr);
                fast::matvec(w ? up[0] : down[0], w ? x2 : x, w ? y2 : y, T, scr, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(ha.data(), yr, (size_t) T * no * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb.data(), w ? y2 : y, (size_t) T * no * 4, cudaMemcpyDeviceToHost));
                double md = 0, mr = 0; for (int64_t i = 0; i < T * no; ++i) { md = std::max(md, (double) fabs(ha[i] - hb[i])); mr = std::max(mr, (double) fabs(hb[i])); }
                printf("T=%d %-4s %-12s %8.1f us per call  %6.1f GB/s   max|diff| vs fast %.3g (max|y| %.3g)\n", T, w ? "up" : "down", alt == 0 ? "fast::matvec" : alt == 1 ? (w ? "fn_hc narrow" : "fn_hc splitk") : (w ? "fn_hc f16s" : "fn_hc tile"), us, bytes / us / 1e3, md, mr);
            }
        }
    }
    // hc up as q8n (P100E_FN_HC_Q8N) vs the f16 copy: GPU time and exact equality, plain and with the
    // silu_scale fold (silu_scale_k + f16 GEMV vs one q8n launch)
    std::vector<void *> upn;
    for (int il = 0; il < nl; ++il) {
        const gguf_tensor * t = g.find("blk." + std::to_string(il) + ".hc_attn_up.weight");
        if (t->type != GGML_TYPE_Q8_0 || !fnhc::q8n_ok(t->ne[0])) { printf("q8n: up is not narrow Q8_0, skipped\n"); return 0; }
        void * raw = nullptr, * d = nullptr;
        CK(cudaMalloc(&raw, t->nbytes)); CK(cudaMalloc(&d, fnhc::q8n_row_bytes(t->ne[0]) * t->ne[1]));
        CK(cudaMemcpy(raw, t->data, t->nbytes, cudaMemcpyHostToDevice));
        fnhc::q8n_pack(raw, d, t->ne[0], t->ne[1], s); CK(cudaStreamSynchronize(s)); cudaFree(raw);
        upn.push_back(d);
    }
    const int64_t UI = up[0].n_in, UO = up[0].n_out;
    float * xs; CK(cudaMalloc(&xs, 8 * UI * 4));
    for (int T = 1; T <= 4; ++T) {
        for (int sil = 0; sil < 2; ++sil) {
            for (int alt = 0; alt < 2; ++alt) {   // 0 = (silu_scale_k +) fast::matvec on the f16 copy, 1 = q8n
                auto call = [&](int i, float * out, bool fresh) {
                    if (alt == 0) {
                        const float * in = x2;
                        if (sil) { if (fresh) CK(cudaMemcpyAsync(xs, x2, (size_t) T * UI * 4, cudaMemcpyDeviceToDevice, s)); silu_scale_ref<<<(unsigned) ((T * UI + 255) / 256), 256, 0, s>>>(xs, 0.25f, T * UI); in = xs; }
                        fast::matvec(up[i % nl], in, out, T, scr, s);
                    } else fnhc::q8n_gemv(upn[i % nl], x2, out, T, UI, UO, sil ? 0.25f : 0.0f, s);
                };
                CK(cudaMemcpy(xs, x2, (size_t) T * UI * 4, cudaMemcpyDeviceToDevice));
                for (int i = 0; i < 10; ++i) call(i, y2, false);
                CK(cudaEventRecord(a, s));
                for (int i = 0; i < reps; ++i) call(i, y2, false);   // timing: silu in place on xs (values drift; time only)
                CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
                float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
                call(0, alt ? yr : y2, true);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(alt ? hb.data() : ha.data(), alt ? yr : y2, (size_t) T * UO * 4, cudaMemcpyDeviceToHost));
                if (alt == 1) {
                    const bool same = memcmp(ha.data(), hb.data(), (size_t) T * UO * 4) == 0;
                    printf("T=%d up%s q8n %8.1f us per call (%s)\n", T, sil ? "+silu" : "     ", 1e3 * ms / reps, same ? "BITS EQUAL" : "BITS DIFFER");
                } else printf("T=%d up%s f16 %8.1f us per call%s\n", T, sil ? "+silu" : "     ", 1e3 * ms / reps, "");
            }
        }
    }
    return 0;
}
