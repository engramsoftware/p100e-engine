// p100e-fn-cpu-pool-test: the CPU expert pool (src/fn_cpu_pool.cpp) on synthetic experts of the Flash-Next shapes
// (gate / up 2560 -> 640, down 640 -> 2560), in the layout pairs the expert-split files use: q4kr + q4r (Q4_K / Q4_0 hot
// experts), iq2sr + q20 (IQ2_S / Q2_0 cold experts), q4r + q4r. The raw GGUF rows are random; the GPU packs them
// (fast::pack_weight, the bytes fn_model keeps in host RAM), the pool computes from the packed bytes. Checks:
//  - CPU expert output vs an fp64 reference on the dequantized raw rows: max |err| / max |ref| <= 5e-3 (int16 activations)
//  - the same for the GPU path (fast::matvec gate, up, silu*up, down) and the CPU-vs-GPU max |diff| (reported)
//  - several tokens per expert and two experts per job; the result does not depend on the worker count (0 / 3 workers)
// + the 3-bit Flash-Next file's pairs (iq2xxsr / iq2xsr / iq3xxsr / iq3sr / iq2sr gate/up with iq4nl / q20 down).
// For those a host packer (the permutations of src/fast/matvec_iq2r.cu / matvec_pack_body.inc) must give the GPU's
// packed bytes exactly. --cpu-only: no CUDA call at all (the GPUs may be busy): the new pairs packed on the host, the CPU
// pool vs the fp64 reference only.
// Exit code 0 only if every check passes.
#include "fn_cpu_pool.h"
#include "fast/matvec.cuh"
#include "gguf.h"
#include "kernels.cuh"
#include "convert.cuh"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_fp16.h>

using namespace p100e;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static int fails = 0;
static std::mt19937 rng(1234);

static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }

static int block_bytes(uint32_t ty) {
    switch (ty) {
        case GGML_TYPE_Q4_K: return 144; case GGML_TYPE_IQ2_S: return 82; case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS: return 74; case GGML_TYPE_IQ3_XXS: return 98; case GGML_TYPE_IQ3_S: return 110;
        default: return 18;   // Q4_0, Q2_0, IQ4_NL
    }
}
static int block_vals(uint32_t ty) { return ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_IQ4_NL ? 32 : ty == GGML_TYPE_Q2_0 ? 64 : 256; }

// host copy of the GPU repack (raw GGUF row -> packed row, the same bytes permuted); false = no host packer here
// (Q4_0 / Q4_K: only the GPU path)
static bool host_pack_row(uint32_t ty, const uint8_t * raw, uint8_t * out, int n_in) {
    const int nb = n_in / 256, bb = block_bytes(ty);
    const int rb = nb * bb;
    if (ty == GGML_TYPE_IQ4_NL || ty == GGML_TYPE_Q2_0) { memcpy(out, raw, (size_t) (n_in / block_vals(ty)) * 18); return true; }
    for (int o = 0; o < rb; ++o) {
        uint8_t v;
        if (ty == GGML_TYPE_IQ2_XXS) {
            if (o < 64 * nb) v = raw[bb * (o >> 6) + 2 + (o & 63)];
            else { const int k = o - 64 * nb; v = raw[bb * (k >> 1) + (k & 1)]; }
        } else if (ty == GGML_TYPE_IQ2_XS) {
            if (o < 64 * nb) v = raw[bb * (o >> 6) + 2 + (o & 63)];
            else if (o < 72 * nb) { const int k = o - 64 * nb; v = raw[bb * (k >> 3) + 66 + (k & 7)]; }
            else { const int k = o - 72 * nb; v = raw[bb * (k >> 1) + (k & 1)]; }
        } else if (ty == GGML_TYPE_IQ2_S) {
            if (o < 64 * nb) { const int sb = o >> 6, g = (o >> 3) & 7, k = o & 7; v = raw[bb * sb + 2 + (k < 4 ? 4 * g + k : 32 + 4 * g + (k - 4))]; }
            else if (o < 72 * nb) { const int k = o - 64 * nb; v = raw[bb * (k >> 3) + 66 + (k & 7)]; }
            else if (o < 80 * nb) { const int k = o - 72 * nb; v = raw[bb * (k >> 3) + 74 + (k & 7)]; }
            else { const int k = o - 80 * nb; v = raw[bb * (k >> 1) + (k & 1)]; }
        } else if (ty == GGML_TYPE_IQ3_XXS) {
            if (o < 64 * nb) v = raw[98 * (o >> 6) + 2 + (o & 63)];
            else if (o < 96 * nb) { const int k = o - 64 * nb; v = raw[98 * (k >> 5) + 66 + (k & 31)]; }
            else { const int k = o - 96 * nb; v = raw[98 * (k >> 1) + (k & 1)]; }
        } else if (ty == GGML_TYPE_IQ3_S) {
            if (o < 64 * nb) v = raw[110 * (o >> 6) + 2 + (o & 63)];
            else if (o < 96 * nb)  { const int k = o - 64 * nb;  v = raw[110 * (k >> 5) + 74 + (k & 31)]; }
            else if (o < 104 * nb) { const int k = o - 96 * nb;  v = raw[110 * (k >> 3) + 66 + (k & 7)]; }
            else if (o < 108 * nb) { const int k = o - 104 * nb; v = raw[110 * (k >> 2) + 106 + (k & 3)]; }
            else { const int k = o - 108 * nb; v = raw[110 * (k >> 1) + (k & 1)]; }
        } else return false;
        out[o] = v;
    }
    return true;
}

// random raw row set [n_out][n_in] with sane fp16 scales
static std::vector<uint8_t> rand_rows(uint32_t ty, int n_in, int n_out) {
    const int bb = block_bytes(ty), nb = n_in / block_vals(ty);
    std::vector<uint8_t> v((size_t) n_out * nb * bb);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    for (auto & b : v) b = (uint8_t) byte(rng);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t * p = v.data() + ((size_t) r * nb + b) * bb;
            const float dv = ty == GGML_TYPE_Q4_K ? 0.05f * sc(rng) : sc(rng);   // Q4_K: 6-bit sub-scales on top
            const uint16_t d = f2h(dv); memcpy(p, &d, 2);
            if (ty == GGML_TYPE_Q4_K) { const uint16_t m = f2h(dv * 0.5f); memcpy(p + 2, &m, 2); }
        }
    return v;
}

// fp64-exact dequantization of one raw row (ggml's definitions)
static void deq_row(uint32_t ty, const uint8_t * row, int n_in, float * y) {
    const int nb = n_in / block_vals(ty), bb = block_bytes(ty);
    for (int b = 0; b < nb; ++b) {
        const uint8_t * p = row + (size_t) b * bb;
        float * o = y + (size_t) b * block_vals(ty);
        uint16_t dh; memcpy(&dh, p, 2); const float d = h2f(dh);
        if (ty == GGML_TYPE_Q4_0) {
            for (int j = 0; j < 16; ++j) { o[j] = ((p[2 + j] & 15) - 8) * d; o[j + 16] = ((p[2 + j] >> 4) - 8) * d; }
        } else if (ty == GGML_TYPE_Q2_0) {
            for (int i = 0; i < 64; ++i) o[i] = (((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1) * d;
        } else if (ty == GGML_TYPE_Q4_K) {
            uint16_t mh; memcpy(&mh, p + 2, 2); const float dmin = h2f(mh);
            const uint8_t * s = p + 4, * q = p + 16;
            auto gsm = [&](int j, int & sc, int & m) {
                if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
                else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
            };
            for (int j = 0; j < 4; ++j) {
                int sc1, m1, sc2, m2; gsm(2 * j, sc1, m1); gsm(2 * j + 1, sc2, m2);
                for (int l = 0; l < 32; ++l) o[64 * j + l] = d * sc1 * (q[32 * j + l] & 15) - dmin * m1;
                for (int l = 0; l < 32; ++l) o[64 * j + 32 + l] = d * sc2 * (q[32 * j + l] >> 4) - dmin * m2;
            }
        } else if (ty == GGML_TYPE_IQ4_NL) {
            for (int j = 0; j < 16; ++j) { o[j] = kvalues_iq4nl[p[2 + j] & 15] * d; o[j + 16] = kvalues_iq4nl[p[2 + j] >> 4] * d; }
        } else if (ty == GGML_TYPE_IQ2_XXS) {
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux[2]; memcpy(aux, p + 2 + 8 * ib, 8);
                const float db = d * (0.5f + (aux[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((aux[0] >> (8 * l)) & 255));
                    const uint8_t sg = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) o[32 * ib + 8 * l + j] = db * grid[j] * (sg & kmask_iq2xs[j] ? -1.0f : 1.0f);
                }
            }
        } else if (ty == GGML_TYPE_IQ2_XS) {
            const uint8_t * scales = p + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (scales[ib] & 15)) * 0.25f, db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint16_t q; memcpy(&q, p + 2 + 2 * (4 * ib + l), 2);
                    const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q & 511));
                    const uint8_t sg = ksigns_iq2xs[q >> 9];
                    for (int j = 0; j < 8; ++j) o[32 * ib + 8 * l + j] = (l < 2 ? db0 : db1) * grid[j] * (sg & kmask_iq2xs[j] ? -1.0f : 1.0f);
                }
            }
        } else if (ty == GGML_TYPE_IQ3_XXS) {
            const uint8_t * qs = p + 2, * ss = p + 2 + 64;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux; memcpy(&aux, ss + 4 * ib, 4);
                const float db = d * (0.5f + (aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                    const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[8 * ib + 2 * l]), * g2 = (const uint8_t *) (iq3xxs_grid + qs[8 * ib + 2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        o[32 * ib + 8 * l + j]     = db * g1[j] * (sg & kmask_iq2xs[j] ? -1.0f : 1.0f);
                        o[32 * ib + 8 * l + j + 4] = db * g2[j] * (sg & kmask_iq2xs[j + 4] ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (ty == GGML_TYPE_IQ3_S) {
            const uint8_t * qs = p + 2, * qh = p + 66, * signs = p + 74, * scales = p + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const float db = d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib & 1))) & 15));
                for (int l = 0; l < 4; ++l) {
                    const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)));
                    const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)));
                    const uint8_t sg = signs[4 * ib + l];
                    for (int j = 0; j < 4; ++j) {
                        o[32 * ib + 8 * l + j]     = db * g1[j] * (sg & kmask_iq2xs[j] ? -1.0f : 1.0f);
                        o[32 * ib + 8 * l + j + 4] = db * g2[j] * (sg & kmask_iq2xs[j + 4] ? -1.0f : 1.0f);
                    }
                }
            }
        } else {   // IQ2_S
            const uint8_t * qs = p + 2, * signs = p + 2 + 32, * qh = p + 66, * scales = p + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (scales[ib] & 15)) * 0.25f, db1 = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = l < 2 ? db0 : db1;
                    const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300)));
                    for (int j = 0; j < 8; ++j) o[32 * ib + 8 * l + j] = dl * grid[j] * ((signs[4 * ib + l] >> j) & 1 ? -1.0f : 1.0f);
                }
            }
        }
    }
}

struct wt { uint32_t ty; int n_in, n_out; std::vector<uint8_t> raw, packed; fast::packed_weight pk; void * d = nullptr; size_t rb; std::vector<float> deq; };

static bool cpu_only = false;
static int layout_of(uint32_t ty) {   // the fast:: layout pack_weight gives these shapes (Flash-Next experts)
    switch (ty) {
        case GGML_TYPE_IQ2_XXS: return fast::LAYOUT_IQ2XXSR; case GGML_TYPE_IQ2_XS: return fast::LAYOUT_IQ2XSR;
        case GGML_TYPE_IQ2_S: return fast::LAYOUT_IQ2SR; case GGML_TYPE_IQ3_XXS: return fast::LAYOUT_IQ3XXSR;
        case GGML_TYPE_IQ3_S: return fast::LAYOUT_IQ3SR; case GGML_TYPE_IQ4_NL: return fast::LAYOUT_IQ4NL;
        case GGML_TYPE_Q2_0: return fast::LAYOUT_Q20; default: return -1;
    }
}

static void make(wt & w, uint32_t ty, int n_in, int n_out, cudaStream_t s) {
    w.ty = ty; w.n_in = n_in; w.n_out = n_out;
    w.raw = rand_rows(ty, n_in, n_out);
    w.rb = w.raw.size() / n_out;
    w.deq.resize((size_t) n_in * n_out);
    for (int r = 0; r < n_out; ++r) deq_row(ty, w.raw.data() + (size_t) r * w.rb, n_in, w.deq.data() + (size_t) r * n_in);
    std::vector<uint8_t> hp(w.raw.size());
    bool have_hp = true;
    for (int r = 0; r < n_out && have_hp; ++r) have_hp = host_pack_row(ty, w.raw.data() + (size_t) r * w.rb, hp.data() + (size_t) r * w.rb, n_in);
    if (cpu_only) {
        if (!have_hp) { printf("  no host packer for type %u\n", ty); ++fails; return; }
        w.packed = hp; w.pk.type = ty; w.pk.n_in = n_in; w.pk.n_out = n_out; w.pk.layout = layout_of(ty);
        return;
    }
    CK(cudaMalloc(&w.d, w.raw.size()));
    CK(cudaMemcpy(w.d, w.raw.data(), w.raw.size(), cudaMemcpyHostToDevice));
    w.pk = fast::pack_weight(ty, w.d, n_in, n_out, s);
    CK(cudaStreamSynchronize(s));
    w.packed.resize(w.raw.size());
    CK(cudaMemcpy(w.packed.data(), w.d, w.raw.size(), cudaMemcpyDeviceToHost));
    if (have_hp) {   // the host packer (--cpu-only) must give the GPU's bytes and layout
        const bool same = hp == w.packed && w.pk.layout == layout_of(ty);
        printf("  host packer vs GPU pack_weight (type %u, layout %d): %s\n", ty, w.pk.layout, same ? "same bytes" : "DIFFERENT (FAIL)");
        if (!same) ++fails;
    }
}

static bool check(const char * what, const std::vector<float> & got, const std::vector<double> & ref, double tol) {
    double md = 0, mr = 0;
    for (size_t i = 0; i < ref.size(); ++i) { md = std::max(md, std::fabs(got[i] - ref[i])); mr = std::max(mr, std::fabs(ref[i])); }
    const bool ok = md <= tol * mr && std::isfinite(md);
    printf("  %-34s max|err| %.4g  max|ref| %.4g  (%.3f%%) %s\n", what, md, mr, 100.0 * md / mr, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
    return ok;
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--cpu-only")) cpu_only = true;
    if (!fn_cpu_pool::cpu_ok()) { printf("no AVX2/FMA/F16C: skipped\n"); return 0; }
    cudaStream_t s = nullptr;
    if (!cpu_only) CK(cudaStreamCreate(&s));
    // expert shapes: Flash-Next 2560 -> 640 -> 2560; the IQ3 pairs also at 4096 -> 2048 (DeepSeek-V4-Flash's expert width)
    const int EMAX = 4096, FMAX = 2048, T = 5;
    struct combo { const char * name; uint32_t gu, dn; int E = 2560, F = 640; };
    const combo combos[] = {{"q4kr gate/up + q4r down", GGML_TYPE_Q4_K, GGML_TYPE_Q4_0},
                            {"iq2sr gate/up + q20 down", GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0},
                            {"q4r gate/up + q4r down", GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
                            // the 3-bit Flash-Next file's pairs
                            {"iq2xxsr gate/up + iq4nl down", GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL},
                            {"iq2xsr gate/up + q20 down", GGML_TYPE_IQ2_XS, GGML_TYPE_Q2_0},
                            {"iq3xxsr gate/up + iq4nl down", GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL},
                            {"iq3sr gate/up + q20 down", GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0},
                            {"iq2sr gate/up + iq4nl down", GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL},
                            {"iq3sr gate/up + q20 down, 4096 x 2048", GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0, 4096, 2048},
                            {"iq3xxsr gate/up + q20 down, 4096 x 2048", GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0, 4096, 2048}};
    std::vector<float> x((size_t) T * EMAX);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(rng);
    fn_cpu_pool pool0(0), pool3(3);
    float *dx = nullptr, *dg = nullptr, *du = nullptr, *dy = nullptr; void * scr = nullptr;
    if (!cpu_only) {
        CK(cudaMalloc(&dx, (size_t) T * EMAX * 4)); CK(cudaMalloc(&dg, (size_t) T * FMAX * 4)); CK(cudaMalloc(&du, (size_t) T * FMAX * 4)); CK(cudaMalloc(&dy, (size_t) T * EMAX * 4));
        CK(cudaMalloc(&scr, fast::matvec_scratch_bytes(EMAX, 8)));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    }
    for (const combo & c : combos) {
        if (cpu_only && (layout_of(c.gu) < 0 || layout_of(c.dn) < 0)) { printf("%s: GPU packing only, skipped (--cpu-only)\n", c.name); continue; }
        printf("%s\n", c.name);
        const int E = c.E, F = c.F;
        wt g[2], u[2], d[2];   // two experts
        for (int k = 0; k < 2; ++k) { make(g[k], c.gu, E, F, s); make(u[k], c.gu, E, F, s); make(d[k], c.dn, F, E, s); }
        if (cpu_only) printf("  layouts (host packed): gate %d down %d\n", g[0].pk.layout, d[0].pk.layout);
        else printf("  layouts: gate %s down %s\n", fast::kernel_name(g[0].pk), fast::kernel_name(d[0].pk));
        if (!fn_cpu_pool::supports(g[0].pk.layout, d[0].pk.layout)) { printf("  layouts not supported by the pool: FAIL\n"); ++fails; continue; }
        // expert 0: tokens 0, 2, 3, 4; expert 1: tokens 1, 3
        const std::vector<int32_t> tok0 = {0, 2, 3, 4}, tok1 = {1, 3};
        const std::vector<int32_t> * toks[2] = {&tok0, &tok1};
        std::vector<double> ref[2];
        for (int k = 0; k < 2; ++k) {
            ref[k].assign(toks[k]->size() * E, 0.0);
            for (size_t i = 0; i < toks[k]->size(); ++i) {
                const float * xi = x.data() + (size_t) (*toks[k])[i] * E;
                std::vector<double> h(F);
                for (int f = 0; f < F; ++f) {
                    double a = 0, b = 0;
                    for (int e = 0; e < E; ++e) { a += (double) g[k].deq[(size_t) f * E + e] * xi[e]; b += (double) u[k].deq[(size_t) f * E + e] * xi[e]; }
                    h[f] = a / (1.0 + std::exp(-a)) * b;
                }
                for (int e = 0; e < E; ++e) { double y = 0; for (int f = 0; f < F; ++f) y += (double) d[k].deq[(size_t) e * F + f] * h[f]; ref[k][i * E + e] = y; }
            }
        }
        std::vector<float> y0[2], y3[2];
        for (int run = 0; run < 2; ++run) {
            fn_cpu_pool & P = run == 0 ? pool0 : pool3;
            std::vector<float> * ys = run == 0 ? y0 : y3;
            fn_cpu_job j[2];
            for (int k = 0; k < 2; ++k) {
                ys[k].assign(toks[k]->size() * E, 0.0f);
                j[k].gate = g[k].packed.data(); j[k].up = u[k].packed.data(); j[k].down = d[k].packed.data();
                j[k].rb_gu = g[k].rb; j[k].rb_d = d[k].rb; j[k].lay_gu = g[k].pk.layout; j[k].lay_d = d[k].pk.layout;
                j[k].n = (int) toks[k]->size(); j[k].tok = toks[k]->data(); j[k].y = ys[k].data();
            }
            P.submit(x.data(), T, E, F, j, 2);
            P.wait();
        }
        for (int k = 0; k < 2; ++k) {
            char nm[64]; snprintf(nm, sizeof nm, "CPU expert %d (%zu tokens)", k, toks[k]->size());
            check(nm, y0[k], ref[k], 5e-3);
            const bool same = y0[k] == y3[k];
            printf("  CPU expert %d, 0 vs 3 workers: %s\n", k, same ? "bit-identical" : "DIFFERENT (FAIL)");
            if (!same) ++fails;
        }
        // the other kernel modes on the same job (pool0, set_mode); FAST must match int16 to float
        // rounding, every mode is checked against the fp64 reference (int8 modes with a looser bound, reported)
        struct md { const char * name; int q8; bool k16, fast; double tol; };
        const md modes[] = {{"FAST", 0, false, true, 5e-3}, {"K16", 0, true, false, 5e-3}, {"Q8 (int8 per 32)", 1, false, false, 5e-2},
                            {"Q8K (int8 per 256)", 2, false, false, 1e-1}};
        for (const md & mo : modes) {
            pool0.set_mode(mo.q8, mo.k16, mo.fast, mo.name[0] == 'F' ? 2048 : 0);
            std::vector<float> ym[2];
            fn_cpu_job j[2];
            for (int k = 0; k < 2; ++k) {
                ym[k].assign(toks[k]->size() * E, 0.0f);
                j[k].gate = g[k].packed.data(); j[k].up = u[k].packed.data(); j[k].down = d[k].packed.data();
                j[k].rb_gu = g[k].rb; j[k].rb_d = d[k].rb; j[k].lay_gu = g[k].pk.layout; j[k].lay_d = d[k].pk.layout;
                j[k].n = (int) toks[k]->size(); j[k].tok = toks[k]->data(); j[k].y = ym[k].data();
            }
            pool0.submit(x.data(), T, E, F, j, 2);
            pool0.wait();
            for (int k = 0; k < 2; ++k) {
                char nm[64]; snprintf(nm, sizeof nm, "%s expert %d", mo.name, k);
                check(nm, ym[k], ref[k], mo.tol);
                double md16 = 0, mr = 0;
                for (size_t i = 0; i < ym[k].size(); ++i) { md16 = std::max(md16, (double) std::fabs(ym[k][i] - y0[k][i])); mr = std::max(mr, (double) std::fabs(y0[k][i])); }
                printf("  %s expert %d vs int16: max|diff| %.4g (%.4f%%)\n", mo.name, k, md16, 100.0 * md16 / mr);
                if (mo.fast && md16 > 1e-5 * mr) { printf("  FAST differs from int16 beyond float rounding: FAIL\n"); ++fails; }
            }
        }
        pool0.set_mode(0, false, false, 0);
        // GPU path on the same packed weights (T rows of every token), then the routed rows
        for (int k = 0; k < 2 && !cpu_only; ++k) {
            fast::packed_weight pg = g[k].pk, pu = u[k].pk, pd = d[k].pk;
            for (int t0 = 0; t0 < T; t0 += 1) {
                fast::matvec(pg, dx + (size_t) t0 * E, dg + (size_t) t0 * F, 1, scr, s);
                fast::matvec(pu, dx + (size_t) t0 * E, du + (size_t) t0 * F, 1, scr, s);
            }
            k::silu_mul(dg, du, (int64_t) T * F, s);
            for (int t0 = 0; t0 < T; ++t0) fast::matvec(pd, dg + (size_t) t0 * F, dy + (size_t) t0 * E, 1, scr, s);
            std::vector<float> yall((size_t) T * E);
            CK(cudaMemcpyAsync(yall.data(), dy, yall.size() * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            std::vector<float> yg(toks[k]->size() * E);
            for (size_t i = 0; i < toks[k]->size(); ++i) memcpy(yg.data() + i * E, yall.data() + (size_t) (*toks[k])[i] * E, (size_t) E * 4);
            char nm[64]; snprintf(nm, sizeof nm, "GPU expert %d", k);
            check(nm, yg, ref[k], 1e-2);
            double md = 0, mr = 0;
            for (size_t i = 0; i < yg.size(); ++i) { md = std::max(md, (double) std::fabs(yg[i] - y0[k][i])); mr = std::max(mr, (double) std::fabs(yg[i])); }
            printf("  CPU vs GPU expert %d: max|diff| %.4g of max %.4g (%.3f%%)\n", k, md, mr, 100.0 * md / mr);
        }
        if (!cpu_only) for (int k = 0; k < 2; ++k) { cudaFree(g[k].d); cudaFree(u[k].d); cudaFree(d[k].d); }
    }
    printf(fails ? "FAILED: %d check(s)\n" : "all checks passed\n", fails);
    return fails ? 1 : 0;
}
