// p100e-fast-q8r-grouped-test: the grouped Q8R expert GEMV (launch_q8r_grouped_nc, matvec_q8r_grouped.cu) on the
// Qwen4-35B-A3B expert shapes (gate / up 2048 -> 512, down 512 -> 2048), random Q8_0 experts packed by pack_weight.
//   (a) identity: every column of an nc-group launch (nc 1..8, G groups with random col / out) is bitwise the nc = 1
//       launch of that column (one nc = 1 launch over the G*nc single-column groups)
//   (b) error: vs an fp64 reference (dequantized Q8_0 weights x the f32 activations before a16), next to
//       launch_q4r_grouped_nc on the same weights quantized to Q4_0 (the error class of the shipped expert path)
//   (c) both checks on device memory and on mapped host memory (cudaHostAllocMapped copies of the packed experts)
//   bench: GB/s of weight bytes at G = 8, 16 groups x nc 1, 2, 4, 8 (CUDA graph of launches, best of 5), device and
//          mapped; % of 700 GB/s and of the measured pinned H2D copy bandwidth
// usage: p100e-fast-q8r-grouped-test [--no-bench] [--reps N]
#include "fast/matvec.cuh"
#include "matvec_internal.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace p100e;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr uint32_t T_Q4_0 = 2, T_Q8_0 = 8;   // ggml_type ids

static uint16_t f2h(float f) { const half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static double h2d(uint16_t u) { half h; memcpy(&h, &u, 2); return (double) __half2float(h); }

// ggml reference quantizers (quantize_row_q8_0_ref / q4_0_ref); deq = the dequantized values the kernels see
static void quant_q8(const float * x, int n, uint8_t * out, double * deq) {
    for (int b = 0; b < n/32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(x[32*b + i]));
        const float d = amax/127.0f, id = d ? 1.0f/d : 0.0f;
        uint8_t * blk = out + 34*b;
        const uint16_t dh = f2h(d);
        memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) roundf(x[32*b + i]*id);
            blk[2 + i] = (uint8_t) q;
            deq[32*b + i] = h2d(dh)*q;
        }
    }
}
static void quant_q4(const float * x, int n, uint8_t * out, double * deq) {
    for (int b = 0; b < n/32; ++b) {
        float amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 32; ++i) { const float v = x[32*b + i]; if (fabsf(v) > amax) { amax = fabsf(v); mx = v; } }
        const float d = mx/-8.0f, id = d ? 1.0f/d : 0.0f;
        uint8_t * blk = out + 18*b;
        const uint16_t dh = f2h(d);
        memcpy(blk, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, (int) (int8_t) (x[32*b + j]*id + 8.5f));
            const int q1 = std::min(15, (int) (int8_t) (x[32*b + 16 + j]*id + 8.5f));
            blk[2 + j] = (uint8_t) (q0 | (q1 << 4));
            deq[32*b + j] = h2d(dh)*(q0 - 8);
            deq[32*b + 16 + j] = h2d(dh)*(q1 - 8);
        }
    }
}

struct expert_set {
    int E = 0; int64_t n_in = 0, n_out = 0; size_t rb = 0, bytes = 0;   // bytes = one expert
    char * dev = nullptr; char * host = nullptr; char * host_dp = nullptr;
    std::vector<double> deq;                                         // [E][n_out][n_in]
};

static expert_set make_set(uint32_t ty, const std::vector<float> & wf, int E, int64_t n_in, int64_t n_out, cudaStream_t s) {
    expert_set x; x.E = E; x.n_in = n_in; x.n_out = n_out;
    const size_t bs = ty == T_Q8_0 ? 34 : 18;
    x.rb = (size_t) n_in/32*bs; x.bytes = x.rb*n_out;
    std::vector<uint8_t> raw(x.bytes*E);
    x.deq.resize((size_t) E*n_out*n_in);
    for (size_t r = 0; r < (size_t) E*n_out; ++r) {
        if (ty == T_Q8_0) quant_q8(wf.data() + r*n_in, (int) n_in, raw.data() + r*x.rb, x.deq.data() + r*n_in);
        else              quant_q4(wf.data() + r*n_in, (int) n_in, raw.data() + r*x.rb, x.deq.data() + r*n_in);
    }
    CK(cudaMalloc(&x.dev, raw.size()));
    CK(cudaMemcpy(x.dev, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    const int want = ty == T_Q8_0 ? fast::LAYOUT_Q8R : fast::LAYOUT_Q4R;
    for (int e = 0; e < E; ++e) {
        const fast::packed_weight pw = fast::pack_weight(ty, x.dev + (size_t) e*x.bytes, n_in, n_out, s);
        if (!pw.data || pw.layout != want || pw.data != x.dev + (size_t) e*x.bytes) {
            printf("pack_weight: layout %d (wanted %d) for type %u expert %d\n", pw.layout, want, ty, e); exit(1);
        }
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaHostAlloc(&x.host, raw.size(), cudaHostAllocMapped));
    CK(cudaMemcpy(x.host, x.dev, raw.size(), cudaMemcpyDeviceToHost));   // the packed (q8r / q4r) bytes
    CK(cudaHostGetDevicePointer((void **) &x.host_dp, x.host, 0));
    return x;
}

static uint32_t fnv(const std::vector<float> & v) {
    uint32_t h = 2166136261u;
    for (const float f : v) { uint32_t u; memcpy(&u, &f, 4); for (int k = 0; k < 4; ++k) { h ^= (u >> (8*k)) & 0xff; h *= 16777619u; } }
    return h;
}

int main(int argc, char ** argv) {
    bool bench = true;
    int reps = 100;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-bench")) bench = false;
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    }
    int dev = 0; CK(cudaGetDevice(&dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("device %d: %s (sm_%d%d, %d SMs, PCI %02x:%02x)\n", dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.pciBusID, prop.pciDeviceID);
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int E = 16, TC = 64;   // experts per shape, a16 columns
    struct shape { const char * name; int64_t n_in, n_out; };
    const shape shapes[] = {{"gate|up 2048->512", 2048, 512}, {"down 512->2048", 512, 2048}};
    int fails = 0;

    // pinned H2D copy bandwidth: the PCIe reference for the mapped numbers
    double pcie = 0.0;
    {
        const size_t nbytes = 64u << 20;
        char * hp; char * dp;
        CK(cudaHostAlloc(&hp, nbytes, 0)); CK(cudaMalloc(&dp, nbytes));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaMemcpyAsync(dp, hp, nbytes, cudaMemcpyHostToDevice, s));
        float best = 1e30f;
        for (int r = 0; r < 5; ++r) {
            CK(cudaEventRecord(e0, s)); CK(cudaMemcpyAsync(dp, hp, nbytes, cudaMemcpyHostToDevice, s)); CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms);
        }
        pcie = nbytes/(best*1e-3)/1e9;
        printf("pinned H2D copy: %.2f GB/s\n", pcie);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFreeHost(hp); cudaFree(dp);
    }

    for (const shape & sh : shapes) {
        const int64_t n_in = sh.n_in, n_out = sh.n_out;
        const int ng = (int) (n_in/32);
        // weights: N(0, 1) rows with a few large outliers per row (the int8 range gets used)
        std::vector<float> wf((size_t) E*n_out*n_in);
        for (auto & v : wf) v = nd(rng)*0.02f;
        for (size_t r = 0; r < (size_t) E*n_out; ++r) for (int k = 0; k < 4; ++k) wf[r*n_in + rng() % n_in] *= 8.0f;
        expert_set q8 = make_set(T_Q8_0, wf, E, n_in, n_out, s);
        expert_set q4 = make_set(T_Q4_0, wf, E, n_in, n_out, s);
        // activations: TC columns, N(0, 1) with outliers, a16-quantized once
        std::vector<float> hx((size_t) TC*n_in);
        for (auto & v : hx) v = nd(rng);
        for (int c = 0; c < TC; ++c) for (int k = 0; k < 8; ++k) hx[(size_t) c*n_in + rng() % n_in] *= 10.0f;
        float * dx; half2 * qb;
        CK(cudaMalloc(&dx, hx.size()*4));
        CK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&qb, (size_t) TC*ng*17*sizeof(half2)));
        fast::a16_quantize(dx, qb, qb + (size_t) TC*ng*16, n_in, ng, TC, true, s);
        const int YC = 8*16;   // output columns
        float * dy; float * dy1;
        CK(cudaMalloc(&dy, (size_t) YC*n_out*4)); CK(cudaMalloc(&dy1, (size_t) YC*n_out*4));
        fast::a16_args a;
        a.aq = qb; a.ads = qb + (size_t) TC*ng*16; a.ngroups = ng; a.nrows = (int) n_out;
        printf("\n== %s: Q8R rows %zu B (q4r %zu B), %d experts\n", sh.name, q8.rb, q4.rb, E);

        for (int mem = 0; mem < 2; ++mem) {   // 0 = device, 1 = mapped host
            const char * mname = mem ? "mapped" : "device";
            const char * w8 = mem ? q8.host_dp : q8.dev;
            const char * w4 = mem ? q4.host_dp : q4.dev;
            // (a) identity, nc 1..8, G = 16 groups, random expert / col / out slot
            for (int nc = 1; nc <= 8; ++nc) {
                const int G = 16;
                std::vector<int> slot(YC/nc);
                for (int i = 0; i < (int) slot.size(); ++i) slot[i] = i;
                std::shuffle(slot.begin(), slot.end(), rng);
                std::vector<fast::mv_group> hg(G), h1((size_t) G*nc);
                for (int g = 0; g < G; ++g) {
                    hg[g].w = w8 + (size_t) (rng() % E)*q8.bytes;
                    hg[g].col = (int) (rng() % (TC - nc + 1));
                    hg[g].out = nc*slot[g];
                    for (int c = 0; c < nc; ++c) h1[(size_t) g*nc + c] = {hg[g].w, hg[g].col + c, hg[g].out + c};
                }
                fast::mv_group * dg; fast::mv_group * dg1;
                CK(cudaMalloc(&dg, hg.size()*sizeof(fast::mv_group))); CK(cudaMalloc(&dg1, h1.size()*sizeof(fast::mv_group)));
                CK(cudaMemcpy(dg, hg.data(), hg.size()*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dg1, h1.data(), h1.size()*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                CK(cudaMemsetAsync(dy, 0xff, (size_t) YC*n_out*4, s)); CK(cudaMemsetAsync(dy1, 0xff, (size_t) YC*n_out*4, s));
                a.row_bytes = (int) q8.rb;
                a.dst = dy;  fast::launch_q8r_grouped_nc(dg, G, a, nc, s);
                a.dst = dy1; fast::launch_q8r_grouped_nc(dg1, G*nc, a, 1, s);
                CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
                std::vector<float> y((size_t) YC*n_out), y1(y.size());
                CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
                long long diff = 0, cnt = 0, unwritten = 0;
                for (int g = 0; g < G; ++g)
                    for (int c = 0; c < nc; ++c)
                        for (int64_t r = 0; r < n_out; ++r) {
                            const size_t i = (size_t) (hg[g].out + c)*n_out + r;
                            diff += memcmp(&y[i], &y1[i], 4) != 0; ++cnt;
                            uint32_t u; memcpy(&u, &y[i], 4); unwritten += u == 0xffffffffu;
                        }
                printf("%-18s %s nc=%d: %lld of %lld outputs differ from nc=1, %lld unwritten  %s\n", sh.name, mname, nc, diff, cnt,
                       unwritten, diff == 0 && unwritten == 0 ? "PASS" : "FAIL");
                fails += diff != 0 || unwritten != 0;
                cudaFree(dg); cudaFree(dg1);
            }
            // (b) error vs fp64: every expert e on column (e*4 + k) % TC, k = 0..7 as one nc = 8 group per expert;
            // q8r and q4r on the same f32 weights. Metrics: max |y - ref| / sum_k |w_k x_k| (per output), and
            // ||y - ref|| / ||ref|| over all outputs.
            for (int ty = 0; ty < 2; ++ty) {
                const expert_set & es = ty == 0 ? q8 : q4;
                const char * wb = ty == 0 ? w8 : w4;
                for (const int nc : {1, 8}) {
                    const int G = E*8/nc;
                    std::vector<fast::mv_group> hg(G);
                    for (int g = 0; g < G; ++g) { const int e = g*nc/8; hg[g] = {wb + (size_t) e*es.bytes, (e*4 + (g*nc) % 8) % (TC - nc + 1), g*nc}; }
                    fast::mv_group * dg;
                    CK(cudaMalloc(&dg, G*sizeof(fast::mv_group)));
                    CK(cudaMemcpy(dg, hg.data(), G*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                    a.row_bytes = (int) es.rb; a.dst = dy;
                    CK(cudaMemsetAsync(dy, 0xff, (size_t) YC*n_out*4, s));
                    if (ty == 0) fast::launch_q8r_grouped_nc(dg, G, a, nc, s);
                    else         fast::launch_q4r_grouped_nc(dg, G, a, nc, s);
                    CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
                    std::vector<float> y((size_t) YC*n_out);
                    CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
                    double maxn = 0.0, se = 0.0, sr = 0.0, maxrel = 0.0;
                    for (int g = 0; g < G; ++g) {
                        const int e = g*nc/8;
                        for (int c = 0; c < nc; ++c) {
                            const float * xc = hx.data() + (size_t) (hg[g].col + c)*n_in;
                            for (int64_t r = 0; r < n_out; ++r) {
                                const double * wr = es.deq.data() + ((size_t) e*n_out + r)*n_in;
                                double ref = 0.0, mag = 0.0;
                                for (int64_t k = 0; k < n_in; ++k) { ref += wr[k]*xc[k]; mag += fabs(wr[k]*xc[k]); }
                                const double v = y[(size_t) (hg[g].out + c)*n_out + r], err = fabs(v - ref);
                                maxn = std::max(maxn, mag > 0 ? err/mag : 0.0);
                                if (fabs(ref) > 1e-3*mag) maxrel = std::max(maxrel, err/fabs(ref));
                                se += err*err; sr += ref*ref;
                            }
                        }
                    }
                    printf("%-18s %s %s nc=%d vs fp64: max |err|/sum|w x| %.3e, rms rel %.3e, max rel (|ref| > 1e-3 sum|w x|) %.3e, hash %08x\n",
                           sh.name, mname, ty == 0 ? "q8r" : "q4r", nc, maxn, sqrt(se/sr), maxrel, fnv(y));
                    cudaFree(dg);
                }
            }
        }

        if (bench) {
            // weights only in the byte count (activations are a few KB per column, served by L1 / L2)
            for (int mem = 0; mem < 2; ++mem) {
                const char * w8 = mem ? q8.host_dp : q8.dev;
                const int nrep = mem ? std::max(1, reps/10) : reps;
                for (const int G : {8, 16}) {
                    printf("%-18s %s G=%2d:", sh.name, mem ? "mapped" : "device", G);
                    for (const int nc : {1, 2, 4, 8}) {
                        std::vector<fast::mv_group> hg(G);
                        for (int g = 0; g < G; ++g) hg[g] = {w8 + (size_t) g*q8.bytes, (g*nc) % (TC - nc + 1), g*nc};   // G distinct experts
                        fast::mv_group * dg;
                        CK(cudaMalloc(&dg, G*sizeof(fast::mv_group)));
                        CK(cudaMemcpy(dg, hg.data(), G*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                        a.row_bytes = (int) q8.rb; a.dst = dy;
                        auto run = [&] { fast::launch_q8r_grouped_nc(dg, G, a, nc, s); };
                        run(); CK(cudaStreamSynchronize(s));
                        cudaGraph_t gph; cudaGraphExec_t gx;
                        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                        for (int i = 0; i < nrep; ++i) run();
                        CK(cudaStreamEndCapture(s, &gph));
                        CK(cudaGraphInstantiate(&gx, gph, 0));
                        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                        CK(cudaGraphLaunch(gx, s)); CK(cudaStreamSynchronize(s));
                        float best = 1e30f;
                        for (int r = 0; r < 5; ++r) {
                            CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(gx, s)); CK(cudaEventRecord(e1, s));
                            CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms);
                        }
                        const double us = 1e3*best/nrep, gbs = (double) G*q8.bytes/(us*1e3);
                        printf("  nc=%d %7.2f us %6.1f GB/s (%4.1f%% of %s)", nc, us, gbs, mem ? 100.0*gbs/pcie : 100.0*gbs/700.0, mem ? "H2D" : "700");
                        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaGraphExecDestroy(gx); cudaGraphDestroy(gph); cudaFree(dg);
                    }
                    printf("\n");
                }
            }
        }
        cudaFree(dx); cudaFree(qb); cudaFree(dy); cudaFree(dy1);
        cudaFree(q8.dev); cudaFree(q4.dev); cudaFreeHost(q8.host); cudaFreeHost(q4.host);
    }
    printf("\nQ8R GROUPED TEST: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
