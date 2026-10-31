// p100e-train-tmv-bench [n_in n_out T reps]
// Can a Q6_K weight do a transpose product at useful speed? g[T][n_in] = c[T][n_out] * W on a packed random Q6_K weight,
// row tiles unpacked with fast::packed_to_f16 (the prefill's dequant), then:
//   f32:     f16 tile widened to f32 + cublasSgemm
//   f16:     cublasGemmEx 16F x 16F -> 32F on c rounded to f16 (row prescale, c rows are small in training)
// Reference: the same product with one tile = the whole weight in f32 (one Sgemm), and the forward fold GEMM for scale.
// Memory-bound or issue-bound: the tile is re-read T times per row, so it lives or dies in L2; see the TFLOPS printed.
#include "fast/gemm.cuh"
#include "fast/unpack.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace p100e;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static __global__ void widen_k(const half * __restrict__ a, float * __restrict__ y, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(a[i]);
}
static __global__ void narrow_k(const float * __restrict__ a, half * __restrict__ y, const float s, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(a[i] * s);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int64_t n_in = argc > 1 ? atoll(argv[1]) : 5120, n_out = argc > 2 ? atoll(argv[2]) : 8704;
    const int T = argc > 3 ? atoi(argv[3]) : 512, reps = argc > 4 ? atoi(argv[4]) : 5;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d)  n_in %lld n_out %lld T %d\n", prop.name, prop.major, prop.minor, (long long) n_in, (long long) n_out, T);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cublasHandle_t cb;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) return 1;
    cublasSetStream(cb, s);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // random Q6_K rows, the bytes of tools/mk_tiny_qwen35.py: 256 values per 210-byte block, d at offset 208
    const int64_t nb = n_in / 256 * n_out;
    const size_t raw_bytes = (size_t) nb * 210;
    const size_t stride = fast::pack_row_stride(14, n_in, n_out);
    std::vector<uint8_t> h((size_t) stride * n_out, 0);
    std::mt19937 g(1);
    for (int64_t r = 0; r < n_out; ++r) {
        uint8_t * row = h.data() + (size_t) r * stride;
        for (int64_t b = 0; b < n_in / 256; ++b) {
            uint8_t * p = row + b * 210;
            for (int i = 0; i < 208; ++i) p[i] = (uint8_t) g();
            const uint16_t d = 0x1a00 + (uint16_t) (g() & 0xff);   // f16 about 2^-9 .. : a scale small enough to stay finite
            memcpy(p + 208, &d, 2);
        }
    }
    (void) raw_bytes;
    void * wd = nullptr;
    CK(cudaMalloc(&wd, h.size()));
    CK(cudaMemcpy(wd, h.data(), h.size(), cudaMemcpyHostToDevice));
    fast::packed_weight w = fast::pack_weight(14, wd, n_in, n_out, s, stride);
    CK(cudaStreamSynchronize(s));
    printf("layout %d stride %zu\n", w.layout, fast::row_stride(w));

    std::vector<float> ch((size_t) T * n_out), xh((size_t) T * n_in);
    std::normal_distribution<float> nd;
    for (auto & v : ch) v = 1e-5f * nd(g);    // cotangents are small
    for (auto & v : xh) v = nd(g);
    float * c, * x, * gr, * gref, * y, * w32;
    half * w16, * c16;
    const int64_t RT = 2048;                  // rows per tile (cuBLAS keeps its own blocking inside)
    CK(cudaMalloc((void **) &c, ch.size() * 4));
    CK(cudaMalloc((void **) &x, xh.size() * 4));
    CK(cudaMalloc((void **) &gr, xh.size() * 4));
    CK(cudaMalloc((void **) &gref, xh.size() * 4));
    CK(cudaMalloc((void **) &y, ch.size() * 4));
    CK(cudaMalloc((void **) &w16, (size_t) RT * n_in * 2));
    CK(cudaMalloc((void **) &w32, (size_t) RT * n_in * 4));
    CK(cudaMalloc((void **) &c16, (size_t) T * n_out * 2));
    CK(cudaMemcpy(c, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
    const float one = 1.0f, zero = 0.0f;

    auto wid = [&](int64_t n) { widen_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(w16, w32, n); };
    auto f32_tiles = [&](float * out) {
        float beta = 0.0f;
        for (int64_t r0 = 0; r0 < n_out; r0 += RT) {
            const int64_t nr = std::min(RT, n_out - r0);
            fast::packed_to_f16(w, r0, nr, w16, s);
            wid(nr * n_in);
            // out[T][n_in] += c[T][nr] W[nr][n_in]: column-major view of row-major rows, so W is A (ld n_in), not transposed
            if (cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, (int) n_in, T, (int) nr, &one, w32, (int) n_in, c + r0, (int) n_out,
                            &beta, out, (int) n_in) != CUBLAS_STATUS_SUCCESS) { puts("sgemm failed"); exit(1); }
            beta = 1.0f;
        }
    };
    const float cscale = 1e5f;
    auto f16_tiles = [&](float * out) {
        const int64_t n = (int64_t) T * n_out;
        narrow_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(c, c16, cscale, n);
        float beta = 0.0f, alpha = 1.0f / cscale;
        for (int64_t r0 = 0; r0 < n_out; r0 += RT) {
            const int64_t nr = std::min(RT, n_out - r0);
            fast::packed_to_f16(w, r0, nr, w16, s);
            if (cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, (int) n_in, T, (int) nr, &alpha, w16, CUDA_R_16F, (int) n_in, c16 + r0,
                             CUDA_R_16F, (int) n_out, &beta, out, CUDA_R_32F, (int) n_in, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) { puts("gemmex failed"); exit(1); }
            beta = 1.0f;
        }
    };
    auto timed = [&](const char * name, auto && fn) {
        std::vector<float> t;
        for (int i = 0; i < reps; ++i) {
            CK(cudaEventRecord(e0, s));
            fn();
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        const double ms = t[t.size() / 2], macs = (double) T * n_in * n_out;
        printf("%-22s median %9.2f ms (min %.2f, max %.2f)  %.3f TMAC/s  %.1f ms per 1000 rows\n", name, ms, t[0], t.back(), macs / ms * 1e-9, ms * 1000.0 / T);
        return ms;
    };
    timed("forward fold GEMM", [&] {
        static std::vector<char> dummy;
        static void * scr = nullptr; static size_t sb = 0;
        if (!scr) { sb = fast::gemm_scratch_min_bytes(n_in, T) + (size_t) RT * n_in * 2; CK(cudaMalloc(&scr, sb)); }
        fast::gemm_packed(w, x, y, T, scr, sb, s, cb);
    });
    timed("transpose f32 tiles", [&] { f32_tiles(gref); });
    timed("transpose f16 tiles", [&] { f16_tiles(gr); });
    CK(cudaStreamSynchronize(s));
    std::vector<float> a(xh.size()), b(xh.size());
    CK(cudaMemcpy(a.data(), gref, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), gr, b.size() * 4, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0, mx = 0, mr = 0, dot = 0, sb2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = (double) a[i] - b[i];
        se += e * e; sr += (double) a[i] * a[i]; sb2 += (double) b[i] * b[i]; dot += (double) a[i] * b[i];
        mx = std::max(mx, fabs(e)); mr = std::max(mr, fabs((double) a[i]));
    }
    printf("f16 vs f32: rel RMS %.3e  max %.3e  cosine %.9f\n", sqrt(se / sr), mx / mr, dot / sqrt(sr * sb2));
    // f32 tiles against the host: adjoint identity <x W^T, c> = <x, c W> (no reference matrix needed)
    std::vector<float> yh(ch.size());
    CK(cudaMemcpy(yh.data(), y, yh.size() * 4, cudaMemcpyDeviceToHost));
    double l = 0, r = 0;
    for (size_t i = 0; i < yh.size(); ++i) l += (double) yh[i] * ch[i];
    for (size_t i = 0; i < a.size(); ++i) r += (double) a[i] * xh[i];
    printf("adjoint check <y,c> %.9e  <x,g> %.9e  rel diff %.3e\n", l, r, fabs(l - r) / std::max(fabs(l), 1e-300));
    return 0;
}
