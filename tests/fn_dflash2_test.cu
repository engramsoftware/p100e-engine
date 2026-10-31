// Standalone numerical parity + timing test for fn_dflash2 against an independent CPU FP32 reference.
#include "fn_dflash2.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace p100e;

static inline float bf16_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

// Independent CPU FP32 reference for DFlash2 (reads raw BF16 from safetensors)
struct cpu_st {
    FILE * f = nullptr;
    uint64_t base = 0;
    struct entry { uint64_t off0 = 0, off1 = 0; };
    std::map<std::string, entry> t;

    void open(const std::string & path) {
        f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        uint64_t hl = 0;
        if (std::fread(&hl, 8, 1, f) != 1) throw std::runtime_error("bad hdr");
        std::string hdr((size_t) hl, '\0');
        if (std::fread(hdr.data(), 1, (size_t) hl, f) != hl) throw std::runtime_error("short hdr");
        base = 8 + hl;
        size_t p = hdr.find('{');
        if (p != std::string::npos) ++p;
        while (p < hdr.size()) {
            while (p < hdr.size() && (std::isspace((unsigned char) hdr[p]) || hdr[p] == ',')) ++p;
            if (p >= hdr.size() || hdr[p] == '}') break;
            if (hdr[p] != '"') break;
            size_t k0 = ++p;
            while (p < hdr.size() && hdr[p] != '"') { if (hdr[p] == '\\') ++p; ++p; }
            std::string name = hdr.substr(k0, p - k0);
            p = hdr.find('{', p);
            if (p == std::string::npos) break;
            size_t o0 = p; int d = 0; bool ins = false;
            while (p < hdr.size()) {
                char c = hdr[p++];
                if (ins) { if (c == '\\') ++p; else if (c == '"') ins = false; }
                else { if (c == '"') ins = true; else if (c == '{') ++d; else if (c == '}') { if (--d == 0) break; } }
            }
            if (name == "__metadata__") continue;
            size_t dp = hdr.find("\"data_offsets\"", o0);
            if (dp != std::string::npos && dp < p) {
                size_t lb = hdr.find('[', dp);
                char * ep = nullptr;
                uint64_t a = std::strtoull(hdr.c_str() + lb + 1, &ep, 10);
                while (*ep == ',' || std::isspace((unsigned char) *ep)) ++ep;
                uint64_t b = std::strtoull(ep, nullptr, 10);
                t[name] = {a, b};
            }
        }
    }
    ~cpu_st() { if (f) std::fclose(f); }
    std::vector<float> get(const std::string & name) const {
        auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("missing " + name);
        uint64_t nb = it->second.off1 - it->second.off0;
        std::vector<uint16_t> raw((size_t) (nb / 2));
#ifdef _WIN32
        _fseeki64(f, (int64_t) (base + it->second.off0), SEEK_SET);
#else
        fseeko(f, (off_t) (base + it->second.off0), SEEK_SET);
#endif
        if (std::fread(raw.data(), 1, (size_t) nb, f) != nb) throw std::runtime_error("short read");
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) out[i] = bf16_f32(raw[i]);
        return out;
    }
};

static void cpu_rms(const float * x, const float * w, float * y, int nrows, int C, float eps) {
    for (int r = 0; r < nrows; ++r) {
        double s = 0;
        for (int c = 0; c < C; ++c) s += (double) x[r * C + c] * x[r * C + c];
        float inv = 1.0f / std::sqrt((float) (s / C) + eps);
        for (int c = 0; c < C; ++c) y[r * C + c] = x[r * C + c] * inv * w[c];
    }
}

static void cpu_gemm(const float * x, const float * w, float * y, int M, int N, int K) {
    // y[M, N] = x[M, K] * w[N, K]^T
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s = 0;
            const float * xr = x + (size_t) m * K;
            const float * wr = w + (size_t) n * K;
            for (int k = 0; k < K; ++k) s += (double) xr[k] * wr[k];
            y[(size_t) m * N + n] = (float) s;
        }
    }
}

static void cpu_rope(float * x, int pos0, int M, int H, int D, float theta) {
    const int half = D / 2;
    for (int m = 0; m < M; ++m) {
        float pos = (float) (pos0 + m);
        for (int h = 0; h < H; ++h) {
            float * xr = x + ((size_t) m * H + h) * D;
            for (int i = 0; i < half; ++i) {
                float ang = pos * std::pow(theta, -2.0f * i / D);
                float c = std::cos(ang), s = std::sin(ang);
                float a = xr[i], b = xr[i + half];
                xr[i] = a * c - b * s;
                xr[i + half] = a * s + b * c;
            }
        }
    }
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/models/qwen4-35b-a3b/dflash2";
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const bool q4 = argc > 3 ? (std::atoi(argv[3]) != 0) : false;

    fn_dflash2 df;
    df.load(dir, dev, q4);

    const int H = df.hidden_size();
    const int L = df.n_layers();
    const int NT = df.n_taps();
    const int M = fn_dflash2::BLOCK_SIZE;
    const int N_CTX = 4;

    // Deterministic synthetic context taps [N_CTX, NT*H] and block embeds [8, H]
    std::vector<float> h_ctx((size_t) N_CTX * NT * H);
    for (size_t i = 0; i < h_ctx.size(); ++i) h_ctx[i] = 0.05f * std::sin((float) (i * 0.013 + 0.7));
    std::vector<float> h_blk((size_t) M * H);
    for (size_t i = 0; i < h_blk.size(); ++i) h_blk[i] = 0.05f * std::cos((float) (i * 0.017 + 0.3));

    float * d_ctx = nullptr, * d_blk = nullptr;
    cudaMalloc(&d_ctx, h_ctx.size() * 4);
    cudaMalloc(&d_blk, h_blk.size() * 4);
    cudaMemcpy(d_ctx, h_ctx.data(), h_ctx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 4, cudaMemcpyHostToDevice);

    df.reset();
    df.push_context_concat(d_ctx, 0, N_CTX, nullptr);
    std::vector<float> gpu_out = df.debug_forward_block(N_CTX, d_blk, nullptr);

    // Benchmark 20 iterations of backbone
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) df.debug_forward_block(N_CTX, d_blk, nullptr);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    std::printf("GPU backbone (ctx=%d, %s): %.3f ms/call\n", N_CTX, q4 ? "Q4_0" : "Q8_0", ms);

    // CPU FP32 reference
    cpu_st st;
    st.open(dir + "/model.safetensors");
    const int NH = 16, NKV = 2, HD = 128, FF = 6144, G = 128, GS = 16;
    const float eps = 1e-6f, theta = 10000000.0f;

    auto fc = st.get("fc.weight");
    auto hnorm = st.get("hidden_norm.weight");
    auto fnorm = st.get("norm.weight");

    std::vector<float> fcy(N_CTX * H);
    cpu_gemm(h_ctx.data(), fc.data(), fcy.data(), N_CTX, H, NT * H);
    cpu_rms(fcy.data(), hnorm.data(), fcy.data(), N_CTX, H, eps);

    std::vector<float> h = h_blk;
    for (int l = 0; l < L; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto iln = st.get(p + "input_layernorm.weight");
        auto pln = st.get(p + "post_attention_layernorm.weight");
        auto acb = st.get(p + "attention_conv.base_kernel");
        auto acp = st.get(p + "attention_conv.kernel_projection.weight");
        auto qp = st.get(p + "self_attn.q_proj.weight");
        auto kp = st.get(p + "self_attn.k_proj.weight");
        auto vp = st.get(p + "self_attn.v_proj.weight");
        auto op = st.get(p + "self_attn.o_proj.weight");
        auto qn = st.get(p + "self_attn.q_norm.weight");
        auto kn = st.get(p + "self_attn.k_norm.weight");
        auto mcb = st.get(p + "mlp_conv.base_kernel");
        auto mcp = st.get(p + "mlp_conv.kernel_projection.weight");
        auto gp = st.get(p + "mlp.gate_proj.weight");
        auto up = st.get(p + "mlp.up_proj.weight");
        auto dp = st.get(p + "mlp.down_proj.weight");

        // Context KV
        std::vector<float> kc(N_CTX * NKV * HD), vc(N_CTX * NKV * HD);
        cpu_gemm(fcy.data(), kp.data(), kc.data(), N_CTX, NKV * HD, H);
        cpu_gemm(fcy.data(), vp.data(), vc.data(), N_CTX, NKV * HD, H);
        cpu_rms(kc.data(), kn.data(), kc.data(), N_CTX * NKV, HD, eps);
        cpu_rope(kc.data(), 0, N_CTX, NKV, HD, theta);

        // Attention sublayer
        std::vector<float> xn(M * H), dyn(M * 4 * G), xc(M * H);
        cpu_rms(h.data(), iln.data(), xn.data(), M, H, eps);
        cpu_gemm(xn.data(), acp.data(), dyn.data(), M, 4 * G, H);
        for (int t = 0; t < M; ++t) for (int c = 0; c < H; ++c) {
            int g = c / GS;
            float a = (acb[c] + dyn[t * 4 * G + g]) * xn[t * H + c];
            if (t >= 1) a += (acb[H + c] + dyn[t * 4 * G + G + g]) * xn[(t - 1) * H + c];
            xc[t * H + c] = a;
        }
        std::vector<float> q(M * NH * HD), k(M * NKV * HD), v(M * NKV * HD);
        cpu_gemm(xc.data(), qp.data(), q.data(), M, NH * HD, H);
        cpu_gemm(xc.data(), kp.data(), k.data(), M, NKV * HD, H);
        cpu_gemm(xc.data(), vp.data(), v.data(), M, NKV * HD, H);
        cpu_rms(q.data(), qn.data(), q.data(), M * NH, HD, eps);
        cpu_rms(k.data(), kn.data(), k.data(), M * NKV, HD, eps);
        cpu_rope(q.data(), N_CTX, M, NH, HD, theta);
        cpu_rope(k.data(), N_CTX, M, NKV, HD, theta);

        std::vector<float> ao(M * NH * HD, 0.0f);
        const float sc = 1.0f / std::sqrt((float) HD);
        for (int t = 0; t < M; ++t) {
            for (int hq = 0; hq < NH; ++hq) {
                int hkv = hq / (NH / NKV);
                const float * qr = &q[(t * NH + hq) * HD];
                std::vector<float> scores;
                for (int p_i = 0; p_i < N_CTX; ++p_i) {
                    double s = 0;
                    const float * kr = &kc[(p_i * NKV + hkv) * HD];
                    for (int d = 0; d < HD; ++d) s += qr[d] * kr[d];
                    scores.push_back((float) s * sc);
                }
                for (int j = 0; j <= t; ++j) {
                    double s = 0;
                    const float * kr = &k[(j * NKV + hkv) * HD];
                    for (int d = 0; d < HD; ++d) s += qr[d] * kr[d];
                    scores.push_back((float) s * sc);
                }
                float mx = -1e30f; for (float sv : scores) mx = std::max(mx, sv);
                double sum = 0; for (float & sv : scores) { sv = std::exp(sv - mx); sum += sv; }
                float * orow = &ao[(t * NH + hq) * HD];
                for (int p_i = 0; p_i < N_CTX; ++p_i) {
                    float w = (float) (scores[p_i] / sum);
                    const float * vr = &vc[(p_i * NKV + hkv) * HD];
                    for (int d = 0; d < HD; ++d) orow[d] += w * vr[d];
                }
                for (int j = 0; j <= t; ++j) {
                    float w = (float) (scores[N_CTX + j] / sum);
                    const float * vr = &v[(j * NKV + hkv) * HD];
                    for (int d = 0; d < HD; ++d) orow[d] += w * vr[d];
                }
            }
        }
        std::vector<float> o(M * H);
        cpu_gemm(ao.data(), op.data(), o.data(), M, H, NH * HD);
        for (int t = 0; t < M; ++t) for (int c = 0; c < H; ++c) {
            int g = c / GS;
            float a = (acb[2 * H + c] + dyn[t * 4 * G + 2 * G + g]) * o[t * H + c];
            if (t >= 1) a += (acb[3 * H + c] + dyn[t * 4 * G + 3 * G + g]) * o[(t - 1) * H + c];
            h[t * H + c] += a;
        }

        // MLP sublayer
        cpu_rms(h.data(), pln.data(), xn.data(), M, H, eps);
        cpu_gemm(xn.data(), mcp.data(), dyn.data(), M, 4 * G, H);
        for (int t = 0; t < M; ++t) for (int c = 0; c < H; ++c) {
            int g = c / GS;
            float a = (mcb[c] + dyn[t * 4 * G + g]) * xn[t * H + c];
            if (t >= 1) a += (mcb[H + c] + dyn[t * 4 * G + G + g]) * xn[(t - 1) * H + c];
            xc[t * H + c] = a;
        }
        std::vector<float> gate(M * FF), upv(M * FF), down(M * H);
        cpu_gemm(xc.data(), gp.data(), gate.data(), M, FF, H);
        cpu_gemm(xc.data(), up.data(), upv.data(), M, FF, H);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * upv[i];
        cpu_gemm(gate.data(), dp.data(), down.data(), M, H, FF);
        for (int t = 0; t < M; ++t) for (int c = 0; c < H; ++c) {
            int g = c / GS;
            float a = (mcb[2 * H + c] + dyn[t * 4 * G + 2 * G + g]) * down[t * H + c];
            if (t >= 1) a += (mcb[3 * H + c] + dyn[t * 4 * G + 3 * G + g]) * down[(t - 1) * H + c];
            h[t * H + c] += a;
        }
    }
    std::vector<float> cpu_out(M * H);
    cpu_rms(h.data(), fnorm.data(), cpu_out.data(), M, H, eps);

    double dot = 0, ng = 0, nc = 0, max_abs = 0;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        dot += (double) gpu_out[i] * cpu_out[i];
        ng += (double) gpu_out[i] * gpu_out[i];
        nc += (double) cpu_out[i] * cpu_out[i];
        max_abs = std::max(max_abs, (double) std::fabs(gpu_out[i] - cpu_out[i]));
    }
    for (int t = 0; t < M; ++t) {
        double rd = 0, rg = 0, rc = 0;
        for (int c = 0; c < H; ++c) {
            float g = gpu_out[t * H + c], r = cpu_out[t * H + c];
            rd += (double) g * r; rg += (double) g * g; rc += (double) r * r;
        }
        std::printf("  row %d: cos=%.6f  gpu[0..3]=%.4f %.4f %.4f %.4f  cpu[0..3]=%.4f %.4f %.4f %.4f\n",
                    t, rd / (std::sqrt(rg) * std::sqrt(rc)),
                    gpu_out[t*H+0], gpu_out[t*H+1], gpu_out[t*H+2], gpu_out[t*H+3],
                    cpu_out[t*H+0], cpu_out[t*H+1], cpu_out[t*H+2], cpu_out[t*H+3]);
    }
    double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nc));
    std::printf("Parity vs CPU FP32 reference: cosine=%.6f, max_abs=%.5f\n", cos_sim, max_abs);
    cudaFree(d_ctx); cudaFree(d_blk);
    if (cos_sim < (q4 ? 0.80 : 0.998)) {
        std::fprintf(stderr, "FAIL: cosine similarity %.6f too low!\n", cos_sim);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
