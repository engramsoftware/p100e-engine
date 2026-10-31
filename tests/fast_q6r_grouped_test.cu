// p100e-fast-q6r-grouped-test: the grouped Q6_K expert GEMV (launch_q6r2_grouped_nc / launch_q6r3_grouped_nc,
// matvec_q6r_grouped.cu) on the Qwen4-35B-A3B expert shapes, random Q6_K experts packed by pack_weight:
//   gate / up 2048 -> 512 (rb 1680 -> q6r3), down 512 -> 2048 (rb 420 -> q6r2).
//   (a) identity: every column of an nc-group launch (nc 1..8, G = 16 groups, random expert / col / out) is bitwise the
//       nc = 1 launch of that column (one nc = 1 launch over the G*nc single-column groups)
//   (b) dense: every column of an nc = 8 launch over all experts is bitwise matvec_prequantized (T = 1) of that expert on
//       that column (the engine's dense GEMV: q6r3 -> mv_wrm + dec_q6h, q6r2 rb 420 -> the legacy kq kernel)
//   (c) error vs an fp64 reference (dequantized weights x the f32 activations before a16), next to the grouped q8r
//       (Q8_0) and q4r (Q4_0) kernels on the same f32 weights
//   (a) and (c) on device memory and on mapped host memory (cudaHostAllocMapped copies of the packed experts)
//   bench (not with --no-bench): GB/s of weight bytes at G = 8, 16 x nc 1, 2, 4, 8 (CUDA graph of launches, best of 5),
//          device and mapped (% of 700 GB/s / of the pinned H2D copy rate), and the dense per-expert fallback
//          (G x matvec_prequantized with T = nc) for comparison
// usage: p100e-fast-q6r-grouped-test [--no-bench] [--reps N]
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

static constexpr uint32_t T_Q4_0 = 2, T_Q8_0 = 8, T_Q6_K = 14;   // ggml_type ids

static uint16_t f2h(float f) { const half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static double h2d(uint16_t u) { half h; memcpy(&h, &u, 2); return (double) __half2float(h); }

// Q6_K (ggml block_q6_K: ql[128], qh[64], int8 scales[16], f16 d = 210 B per 256 values). Value v of the block:
// n = v / 128, l = v % 32, k = (v % 128) / 32: low4 in ql[64n + l + 32(k & 1)] (nibble k >> 1), hi2 at bits 2k of
// qh[32n + l], scale scales[v / 16]; w = d * scale * (q - 32). Signed sub-block scales (from the signed extreme value).
static void quant_q6(const float * x, int n, uint8_t * out, double * deq) {
    for (int b = 0; b < n/256; ++b) {
        const float * xb = x + 256*b;
        float sf[16], smax = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f, mx = 0.0f;
            for (int i = 0; i < 16; ++i) { const float v = xb[16*s + i]; if (fabsf(v) > amax) { amax = fabsf(v); mx = v; } }
            sf[s] = mx/-32.0f;
            smax = std::max(smax, fabsf(sf[s]));
        }
        uint8_t * blk = out + 210*b;
        memset(blk, 0, 210);
        const uint16_t dh = f2h(smax/127.0f);
        const double d = h2d(dh);
        memcpy(blk + 208, &dh, 2);
        for (int s = 0; s < 16; ++s) {
            const int sc = d > 0 ? std::max(-128, std::min(127, (int) lround(sf[s]/d))) : 0;
            blk[192 + s] = (uint8_t) (int8_t) sc;
            const double st = d*sc;
            for (int i = 0; i < 16; ++i) {
                const int v = 16*s + i;
                const int q = st != 0 ? std::max(-32, std::min(31, (int) lround(xb[v]/st))) + 32 : 32;
                const int nn = v/128, l = v % 32, k = (v % 128)/32;
                blk[64*nn + l + 32*(k & 1)] |= (uint8_t) ((q & 15) << (4*(k >> 1)));
                blk[128 + 32*nn + l] |= (uint8_t) ((q >> 4) << (2*k));
                deq[256*b + v] = st*(q - 32);
            }
        }
    }
}
// ggml reference quantizers (quantize_row_q8_0_ref / q4_0_ref), as tests/fast_q8r_grouped_test.cu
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
    uint32_t ty = 0; int layout = -1;
    int E = 0; int64_t n_in = 0, n_out = 0; size_t rb = 0, bytes = 0;   // bytes = one expert
    char * dev = nullptr; char * host = nullptr; char * host_dp = nullptr;
    std::vector<fast::packed_weight> pw;                             // device experts (the dense reference)
    std::vector<double> deq;                                         // [E][n_out][n_in]
};

static expert_set make_set(uint32_t ty, const std::vector<float> & wf, int E, int64_t n_in, int64_t n_out, cudaStream_t s) {
    expert_set x; x.ty = ty; x.E = E; x.n_in = n_in; x.n_out = n_out;
    const size_t bs = ty == T_Q8_0 ? 34 : ty == T_Q4_0 ? 18 : 210, be = ty == T_Q6_K ? 256 : 32;
    x.rb = (size_t) n_in/be*bs; x.bytes = x.rb*n_out;
    std::vector<uint8_t> raw(x.bytes*E);
    x.deq.resize((size_t) E*n_out*n_in);
    for (size_t r = 0; r < (size_t) E*n_out; ++r) {
        if (ty == T_Q8_0)      quant_q8(wf.data() + r*n_in, (int) n_in, raw.data() + r*x.rb, x.deq.data() + r*n_in);
        else if (ty == T_Q4_0) quant_q4(wf.data() + r*n_in, (int) n_in, raw.data() + r*x.rb, x.deq.data() + r*n_in);
        else                   quant_q6(wf.data() + r*n_in, (int) n_in, raw.data() + r*x.rb, x.deq.data() + r*n_in);
    }
    CK(cudaMalloc(&x.dev, raw.size()));
    CK(cudaMemcpy(x.dev, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    for (int e = 0; e < E; ++e) {
        const fast::packed_weight pw = fast::pack_weight(ty, x.dev + (size_t) e*x.bytes, n_in, n_out, s);
        if (!pw.data || pw.data != x.dev + (size_t) e*x.bytes || pw.bytes != x.bytes || (e > 0 && pw.layout != x.layout)) {
            printf("pack_weight: layout %d, bytes %zu for type %u expert %d\n", pw.layout, pw.bytes, ty, e); exit(1);
        }
        x.layout = pw.layout;
        x.pw.push_back(pw);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaHostAlloc(&x.host, raw.size(), cudaHostAllocMapped));
    CK(cudaMemcpy(x.host, x.dev, raw.size(), cudaMemcpyDeviceToHost));   // the packed bytes
    CK(cudaHostGetDevicePointer((void **) &x.host_dp, x.host, 0));
    return x;
}

static const char * lname(int layout) {
    return layout == fast::LAYOUT_Q6R2 ? "q6r2" : layout == fast::LAYOUT_Q6R3 ? "q6r3" : layout == fast::LAYOUT_Q8R ? "q8r" :
           layout == fast::LAYOUT_Q4R ? "q4r" : "?";
}
static void launch_any(int layout, const fast::mv_group * tab, int G, const fast::a16_args & a, int nc, cudaStream_t s) {
    switch (layout) {
        case fast::LAYOUT_Q6R2: fast::launch_q6r2_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q6R3: fast::launch_q6r3_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q8R:  fast::launch_q8r_grouped_nc(tab, G, a, nc, s); break;
        case fast::LAYOUT_Q4R:  fast::launch_q4r_grouped_nc(tab, G, a, nc, s); break;
        default: printf("no grouped kernel for layout %d\n", layout); exit(1);
    }
}

static uint32_t fnv(const std::vector<float> & v) {
    uint32_t h = 2166136261u;
    for (const float f : v) { uint32_t u; memcpy(&u, &f, 4); for (int k = 0; k < 4; ++k) { h ^= (u >> (8*k)) & 0xff; h *= 16777619u; } }
    return h;
}

template <class F>
static double time_graph(cudaStream_t s, int nrep, F && run) {   // us per run(), CUDA graph of nrep runs, best of 5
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
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaGraphExecDestroy(gx); cudaGraphDestroy(gph);
    return 1e3*best/nrep;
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
    struct shape { const char * name; int64_t n_in, n_out; int want; };
    const shape shapes[] = {{"gate|up 2048->512", 2048, 512, fast::LAYOUT_Q6R3}, {"down 512->2048", 512, 2048, fast::LAYOUT_Q6R2}};
    int fails = 0;

    double pcie = 0.0;
    if (bench) {   // pinned H2D copy bandwidth: the PCIe reference for the mapped numbers
        const size_t nbytes = 64u << 20;
        char * hp; char * dp;
        CK(cudaHostAlloc(&hp, nbytes, 0)); CK(cudaMalloc(&dp, nbytes));
        pcie = nbytes/(time_graph(s, 1, [&] { CK(cudaMemcpyAsync(dp, hp, nbytes, cudaMemcpyHostToDevice, s)); })*1e-6)/1e9;
        printf("pinned H2D copy: %.2f GB/s\n", pcie);
        cudaFreeHost(hp); cudaFree(dp);
    }

    for (const shape & sh : shapes) {
        const int64_t n_in = sh.n_in, n_out = sh.n_out;
        const int ng = (int) (n_in/32);
        // weights: N(0, 1) * 0.02 rows with a few large outliers per row
        std::vector<float> wf((size_t) E*n_out*n_in);
        for (auto & v : wf) v = nd(rng)*0.02f;
        for (size_t r = 0; r < (size_t) E*n_out; ++r) for (int k = 0; k < 4; ++k) wf[r*n_in + rng() % n_in] *= 8.0f;
        expert_set q6 = make_set(T_Q6_K, wf, E, n_in, n_out, s);
        expert_set q8 = make_set(T_Q8_0, wf, E, n_in, n_out, s);
        expert_set q4 = make_set(T_Q4_0, wf, E, n_in, n_out, s);
        printf("\n== %s: Q6_K rows %zu B -> pack_weight layout %s (rb %% 8 = %zu), %d experts\n", sh.name, q6.rb, lname(q6.layout),
               q6.rb % 8, E);
        if (q6.layout != sh.want || q8.layout != fast::LAYOUT_Q8R || q4.layout != fast::LAYOUT_Q4R) {
            printf("unexpected layouts %s / %s / %s  FAIL\n", lname(q6.layout), lname(q8.layout), lname(q4.layout)); return 1;
        }
        if (!fast::q6r_grouped_ok(q6.layout, (int) n_in, (int) q6.rb)) { printf("q6r_grouped_ok refused  FAIL\n"); return 1; }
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

        // (b) dense: column (e*4 + c) % (TC - 7) .. + 7 of expert e as one nc = 8 group, vs matvec_prequantized T = 1
        {
            const int G = E, nc = 8;
            std::vector<fast::mv_group> hg(G);
            for (int g = 0; g < G; ++g) hg[g] = {q6.dev + (size_t) g*q6.bytes, (g*4) % (TC - nc + 1), g*nc};
            fast::mv_group * dg;
            CK(cudaMalloc(&dg, G*sizeof(fast::mv_group)));
            CK(cudaMemcpy(dg, hg.data(), G*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
            a.row_bytes = (int) q6.rb; a.dst = dy;
            CK(cudaMemsetAsync(dy, 0xff, (size_t) YC*n_out*4, s));
            launch_any(q6.layout, dg, G, a, nc, s);
            half2 * q1; CK(cudaMalloc(&q1, (size_t) ng*17*sizeof(half2)));
            for (int g = 0; g < G; ++g)
                for (int c = 0; c < nc; ++c) {
                    const int col = hg[g].col + c;
                    CK(cudaMemcpyAsync(q1, qb + (size_t) col*ng*16, (size_t) ng*16*sizeof(half2), cudaMemcpyDeviceToDevice, s));
                    CK(cudaMemcpyAsync(q1 + (size_t) ng*16, a.ads + (size_t) col*ng, (size_t) ng*sizeof(half2), cudaMemcpyDeviceToDevice, s));
                    fast::matvec_prequantized(q6.pw[g], nullptr, q1, dy1 + (size_t) (g*nc + c)*n_out, 1, s);
                }
            CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
            std::vector<float> y((size_t) G*nc*n_out), y1(y.size());
            CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
            if (getenv("Q6RG_DEBUG")) {
                for (int i = 0; i < 4; ++i) {
                    const double * wr = q6.deq.data() + (size_t) i*n_in; const float * xc = hx.data() + (size_t) hg[0].col*n_in;
                    double ref = 0; for (int64_t k = 0; k < n_in; ++k) ref += wr[k]*xc[k];
                    printf("  dbg row %d: grouped %.6g dense %.6g ref %.6g\n", i, y[i], y1[i], ref);
                }
            }
            long long diff = 0; double maxd = 0.0;
            for (size_t i = 0; i < y.size(); ++i) {
                if (memcmp(&y[i], &y1[i], 4) != 0) { ++diff; maxd = std::max(maxd, (double) fabsf(y[i] - y1[i])/std::max(1e-30, (double) fabsf(y1[i]))); }
            }
            printf("%-18s device nc=8 vs dense matvec_prequantized (%s): %lld of %zu outputs differ (max rel %.2e)  %s\n", sh.name,
                   fast::kernel_name(q6.pw[0]), diff, y.size(), maxd, diff == 0 ? "PASS" : "FAIL");
            fails += diff != 0;
            cudaFree(q1); cudaFree(dg);
        }

        for (int mem = 0; mem < 2; ++mem) {   // 0 = device, 1 = mapped host
            const char * mname = mem ? "mapped" : "device";
            const char * w6 = mem ? q6.host_dp : q6.dev;
            // (a) identity, nc 1..8, G = 16 groups, random expert / col / out slot
            for (int nc = 1; nc <= 8; ++nc) {
                const int G = 16;
                std::vector<int> slot(YC/nc);
                for (int i = 0; i < (int) slot.size(); ++i) slot[i] = i;
                std::shuffle(slot.begin(), slot.end(), rng);
                std::vector<fast::mv_group> hg(G), h1((size_t) G*nc);
                for (int g = 0; g < G; ++g) {
                    hg[g].w = w6 + (size_t) (rng() % E)*q6.bytes;
                    hg[g].col = (int) (rng() % (TC - nc + 1));
                    hg[g].out = nc*slot[g];
                    for (int c = 0; c < nc; ++c) h1[(size_t) g*nc + c] = {hg[g].w, hg[g].col + c, hg[g].out + c};
                }
                fast::mv_group * dg; fast::mv_group * dg1;
                CK(cudaMalloc(&dg, hg.size()*sizeof(fast::mv_group))); CK(cudaMalloc(&dg1, h1.size()*sizeof(fast::mv_group)));
                CK(cudaMemcpy(dg, hg.data(), hg.size()*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dg1, h1.data(), h1.size()*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                CK(cudaMemsetAsync(dy, 0xff, (size_t) YC*n_out*4, s)); CK(cudaMemsetAsync(dy1, 0xff, (size_t) YC*n_out*4, s));
                a.row_bytes = (int) q6.rb;
                a.dst = dy;  launch_any(q6.layout, dg, G, a, nc, s);
                a.dst = dy1; launch_any(q6.layout, dg1, G*nc, a, 1, s);
                CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
                std::vector<float> y((size_t) YC*n_out), y1(y.size());
                CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
                long long diff = 0, cnt = 0, unwritten = 0, other = 0;
                std::vector<char> mine((size_t) YC*n_out, 0);
                for (int g = 0; g < G; ++g)
                    for (int c = 0; c < nc; ++c)
                        for (int64_t r = 0; r < n_out; ++r) {
                            const size_t i = (size_t) (hg[g].out + c)*n_out + r;
                            mine[i] = 1;
                            const bool dd = memcmp(&y[i], &y1[i], 4) != 0;
                            if (dd && diff < 6 && getenv("Q6RG_DEBUG"))
                                printf("  dbg g %d c %d row %lld: nc %.9g nc=1 %.9g\n", g, c, (long long) r, y[i], y1[i]);
                            diff += dd; ++cnt;
                            uint32_t u; memcpy(&u, &y[i], 4); unwritten += u == 0xffffffffu;
                        }
                for (size_t i = 0; i < y.size(); ++i) { uint32_t u; memcpy(&u, &y[i], 4); other += !mine[i] && u != 0xffffffffu; }
                printf("%-18s %s nc=%d: %lld of %lld outputs differ from nc=1, %lld unwritten, %lld stray writes  %s\n", sh.name, mname,
                       nc, diff, cnt, unwritten, other, diff == 0 && unwritten == 0 && other == 0 ? "PASS" : "FAIL");
                fails += diff != 0 || unwritten != 0 || other != 0;
                cudaFree(dg); cudaFree(dg1);
            }
            // (c) error vs fp64: every expert e on columns (e*4 + k) % TC, k = 0..7, as nc-groups; q6r, q8r, q4r on the same
            // f32 weights. Metrics: max |y - ref| / sum_k |w_k x_k| (per output), ||y - ref|| / ||ref||.
            for (const expert_set * es : {&q6, &q8, &q4}) {
                const char * wb = mem ? es->host_dp : es->dev;
                for (const int nc : {1, 8}) {
                    const int G = E*8/nc;
                    std::vector<fast::mv_group> hg(G);
                    for (int g = 0; g < G; ++g) { const int e = g*nc/8; hg[g] = {wb + (size_t) e*es->bytes, (e*4 + (g*nc) % 8) % (TC - nc + 1), g*nc}; }
                    fast::mv_group * dg;
                    CK(cudaMalloc(&dg, G*sizeof(fast::mv_group)));
                    CK(cudaMemcpy(dg, hg.data(), G*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                    a.row_bytes = (int) es->rb; a.dst = dy;
                    CK(cudaMemsetAsync(dy, 0xff, (size_t) YC*n_out*4, s));
                    launch_any(es->layout, dg, G, a, nc, s);
                    CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
                    std::vector<float> y((size_t) YC*n_out);
                    CK(cudaMemcpy(y.data(), dy, y.size()*4, cudaMemcpyDeviceToHost));
                    double maxn = 0.0, se = 0.0, sr = 0.0, maxrel = 0.0;
                    for (int g = 0; g < G; ++g) {
                        const int e = g*nc/8;
                        for (int c = 0; c < nc; ++c) {
                            const float * xc = hx.data() + (size_t) (hg[g].col + c)*n_in;
                            for (int64_t r = 0; r < n_out; ++r) {
                                const double * wr = es->deq.data() + ((size_t) e*n_out + r)*n_in;
                                double ref = 0.0, mag = 0.0;
                                for (int64_t k = 0; k < n_in; ++k) { ref += wr[k]*xc[k]; mag += fabs(wr[k]*xc[k]); }
                                const double v = y[(size_t) (hg[g].out + c)*n_out + r], err = fabs(v - ref);
                                maxn = std::max(maxn, mag > 0 ? err/mag : 0.0);
                                if (fabs(ref) > 1e-3*mag) maxrel = std::max(maxrel, err/fabs(ref));
                                se += err*err; sr += ref*ref;
                            }
                        }
                    }
                    printf("%-18s %s %-4s nc=%d vs fp64: max |err|/sum|w x| %.3e, rms rel %.3e, max rel (|ref| > 1e-3 sum|w x|) %.3e, hash %08x\n",
                           sh.name, mname, lname(es->layout), nc, maxn, sqrt(se/sr), maxrel, fnv(y));
                    cudaFree(dg);
                }
            }
        }

        if (bench) {
            // weights only in the byte count (activations are a few KB per column, served by L1 / L2)
            for (int mem = 0; mem < 2; ++mem) {
                const char * w6 = mem ? q6.host_dp : q6.dev;
                const int nrep = mem ? std::max(1, reps/10) : reps;
                for (const int G : {8, 16}) {
                    printf("%-18s %s %s G=%2d:", sh.name, lname(q6.layout), mem ? "mapped" : "device", G);
                    for (const int nc : {1, 2, 4, 8}) {
                        std::vector<fast::mv_group> hg(G);
                        for (int g = 0; g < G; ++g) hg[g] = {w6 + (size_t) g*q6.bytes, (g*nc) % (TC - nc + 1), g*nc};   // G distinct experts
                        fast::mv_group * dg;
                        CK(cudaMalloc(&dg, G*sizeof(fast::mv_group)));
                        CK(cudaMemcpy(dg, hg.data(), G*sizeof(fast::mv_group), cudaMemcpyHostToDevice));
                        a.row_bytes = (int) q6.rb; a.dst = dy;
                        const double us = time_graph(s, nrep, [&] { launch_any(q6.layout, dg, G, a, nc, s); });
                        const double gbs = (double) G*q6.bytes/(us*1e3);
                        printf("  nc=%d %7.2f us %6.1f GB/s (%4.1f%% of %s)", nc, us, gbs, mem ? 100.0*gbs/pcie : 100.0*gbs/700.0, mem ? "H2D" : "700");
                        cudaFree(dg);
                    }
                    printf("\n");
                }
            }
            // the dense per-expert fallback on device weights: G x matvec_prequantized (T = nc), the a16 columns of each
            // expert contiguous in a scratch qbuf (copied once, outside the timing)
            for (const int G : {8, 16}) {
                printf("%-18s dense %s G=%2d:", sh.name, fast::kernel_name(q6.pw[0]), G);
                for (const int nc : {1, 2, 4, 8}) {
                    half2 * qn; CK(cudaMalloc(&qn, (size_t) nc*ng*17*sizeof(half2)));
                    CK(cudaMemcpy(qn, qb, (size_t) nc*ng*16*sizeof(half2), cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(qn + (size_t) nc*ng*16, a.ads, (size_t) nc*ng*sizeof(half2), cudaMemcpyDeviceToDevice));
                    const double us = time_graph(s, std::max(1, reps/4), [&] {
                        for (int g = 0; g < G; ++g) fast::matvec_prequantized(q6.pw[g], nullptr, qn, dy + (size_t) g*nc*n_out, nc, s);
                    });
                    printf("  nc=%d %7.2f us %6.1f GB/s", nc, us, (double) G*q6.bytes/(us*1e3));
                    cudaFree(qn);
                }
                printf("\n");
            }
        }
        cudaFree(dx); cudaFree(qb); cudaFree(dy); cudaFree(dy1);
        for (expert_set * es : {&q6, &q8, &q4}) { cudaFree(es->dev); cudaFreeHost(es->host); }
    }
    printf("\nQ6R GROUPED TEST: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
