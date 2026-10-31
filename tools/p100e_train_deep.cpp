// p100e-train-deep: LoRA through the whole model (src/tp_deep.h).
//   p100e-train-deep -m model.gguf --devices 0,1 --data samples.bin --out adapter_dir [--steps N] [--accum 8] [--lr 2e-4]
//                    [--rank 16] [--alpha 16] [--max-t 2048] [--ubatch 64] [--save-every N] [--dump dir] [--bench N]
//                    [--val samples.bin]
// samples.bin as p100e-train (tools/train/prep_tokens.py). --dump: one rank; one optimizer step, then the second step's
// gradients and every tensor in dir for tools/train/compare_full.py. --bench N: N samples, tokens/s, no optimizer step.
// --first-layer N (default 0, every layer): train layers N.. only. Layers below stay frozen: --extract x0.bin runs them once
// through the prefill pipeline (use --ubatch 512), then --cached x0.bin trains with only the trained layers on the GPUs.
#include "tp_deep.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace p100e;

struct sample { std::vector<int32_t> tok, lab; };

static std::vector<sample> read_samples(const std::string & p, int max_t) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::vector<sample> v;
    int32_t n;
    while (f.read((char *) &n, 4)) {
        sample s;
        s.tok.resize(n); s.lab.resize(n);
        f.read((char *) s.tok.data(), (std::streamsize) n * 4);
        f.read((char *) s.lab.data(), (std::streamsize) n * 4);
        if (!f) throw std::runtime_error("short file " + p);
        if (n <= max_t) v.push_back(std::move(s));
    }
    return v;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model, data, out = "adapter", dump, val, extract, cached, val_x;
    double fd_h = 0.0;
    std::vector<int> devs = {0};
    int steps = 0, accum = 8, save_every = 0, ub = 64, bench = 0;
    tp_deep::opts to;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "-m") { model = v; ++i; }
        else if (a == "--data") { data = v; ++i; }
        else if (a == "--out") { out = v; ++i; }
        else if (a == "--dump") { dump = v; ++i; }
        else if (a == "--val") { val = v; ++i; }
        else if (a == "--fd") { fd_h = atof(v); ++i; }
        else if (a == "--no-mixer") to.mixer = false;
        else if (a == "--first-layer") { to.first_layer = atoi(v); ++i; }
        else if (a == "--extract") { extract = v; ++i; }
        else if (a == "--val-x") { val_x = v; ++i; }
        else if (a == "--cached") { cached = v; ++i; }
        else if (a == "--steps") { steps = atoi(v); ++i; }
        else if (a == "--accum") { accum = atoi(v); ++i; }
        else if (a == "--save-every") { save_every = atoi(v); ++i; }
        else if (a == "--ubatch") { ub = atoi(v); ++i; }
        else if (a == "--bench") { bench = atoi(v); ++i; }
        else if (a == "--lr") { to.lr = (float) atof(v); ++i; }
        else if (a == "--rank") { to.r = atoi(v); ++i; }
        else if (a == "--alpha") { to.alpha = (float) atof(v); ++i; }
        else if (a == "--max-t") { to.max_t = atoi(v); ++i; }
        else if (a == "--devices") { devs.clear(); std::stringstream ss(v); std::string d; while (std::getline(ss, d, ',')) devs.push_back(atoi(d.c_str())); ++i; }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    try {
        tp_model::opts mo;
        mo.n_ctx = extract.empty() ? 512 : to.max_t;     // the engine's KV pool is only used by the trunk pass
        mo.max_batch = ub;
        mo.first_layer = cached.empty() ? 0 : to.first_layer;
        to.no_tail = !extract.empty();
        if (to.first_layer > 0 && extract.empty() && cached.empty()) throw std::runtime_error("--first-layer needs --extract or --cached");
        tp_model m(model, devs, mo);
        tp_deep tr(m, to);
        const std::vector<sample> ds = read_samples(data, to.max_t);
        if (ds.empty()) throw std::runtime_error("no samples");
        printf("samples: %zu\n", ds.size());
        if (!extract.empty()) {
            std::ofstream f(extract, std::ios::binary);
            int64_t toks = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < ds.size(); ++i) {
                const std::vector<float> x0 = tr.trunk_x(ds[i].tok);
                f.write((const char *) x0.data(), (std::streamsize) x0.size() * 4);
                if (!f) throw std::runtime_error("write failed: " + extract);
                toks += (int64_t) ds[i].tok.size();
            }
            printf("EXTRACT_DONE %lld tokens, %.1f tokens/s\n", (long long) toks, toks / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return 0;
        }
        std::vector<int64_t> off(ds.size() + 1, 0);
        for (size_t i = 0; i < ds.size(); ++i) off[i + 1] = off[i] + (int64_t) ds[i].tok.size() * m.n_embd() * 4;
        std::ifstream xf;
        if (!cached.empty()) xf.open(cached, std::ios::binary);
        std::vector<float> xb;
        auto get_x = [&](size_t i) -> const float * {
            if (cached.empty()) return nullptr;
            xb.resize((off[i + 1] - off[i]) / 4);
            xf.seekg(off[i]);
            xf.read((char *) xb.data(), off[i + 1] - off[i]);
            if (!xf) throw std::runtime_error("short read: " + cached);
            return xb.data();
        };
        if (fd_h > 0.0) {
            const int L = m.n_layers();
            const double w = tr.fd_check(ds[0].tok, ds[0].lab, {0, L / 4, L / 2, 3 * L / 4, L - 2, L - 1}, fd_h, get_x(0));
            printf("FD CHECK: worst rel err %.3e, %s (limit 1e-2)\n", w, w < 1e-2 ? "PASS" : "FAIL");
            return w < 1e-2 ? 0 : 1;
        }
        if (!dump.empty()) {
            const sample & s = ds[0];
            tr.step(s.tok, s.lab, get_x(0));
            tr.opt_step(1e-3f, 1.0f);
            const double loss = tr.step(s.tok, s.lab, get_x(0));
            printf("loss %.9f T %zu\n", loss, s.tok.size());
            tr.dump(dump, s.lab, loss);
            return 0;
        }
        if (bench) {
            int64_t toks = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < bench; ++i) {
                const sample & s = ds[i % ds.size()];
                const double l = tr.step(s.tok, s.lab, get_x(i % ds.size()));
                toks += (int64_t) s.tok.size();
                printf("sample %d T %zu loss %.4f\n", i, s.tok.size(), l);
            }
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const tp_deep::times & t = tr.tm;
            printf("modules %d\n", tr.n_mods());
            printf("BENCH %lld tokens in %.1f s = %.1f tokens/s: forward %.1f, head %.1f, backward %.1f (exchange %.1f, host keep %.1f, delta net %.1f of those)\n",
                   (long long) toks, el, toks / el, t.fwd, t.head, t.bwd, t.sum, t.keep, t.gdn);
            return 0;
        }
        auto evaluate = [&](const char * tag) {
            if (val.empty()) return;
            const std::vector<sample> vs = read_samples(val, to.max_t);
            std::ifstream vf;
            if (!val_x.empty()) vf.open(val_x, std::ios::binary);
            std::vector<float> vb;
            auto vx = [&](const sample & s) -> const float * {
                vb.resize(s.tok.size() * m.n_embd());
                vf.read((char *) vb.data(), (std::streamsize) vb.size() * 4);
                if (!vf) throw std::runtime_error("short read: " + val_x);
                return vb.data();
            };
            double sum = 0.0;
            int64_t n = 0;
            for (const sample & s : vs) {
                int64_t k = 0;
                for (int32_t l : s.lab) k += l != -100;
                sum += tr.eval(s.tok, s.lab, val_x.empty() ? nullptr : vx(s)) * k;
                n += k;
            }
            printf("VAL %s: %zu samples, %lld labelled tokens, loss %.5f\n", tag, vs.size(), (long long) n, sum / n);
        };
        evaluate("before");
        const auto t0 = std::chrono::steady_clock::now();
        int64_t toks = 0;
        double run = 0.0;
        for (int st = 0; st < steps; ++st) {
            double l = 0.0;
            for (int k = 0; k < accum; ++k) {
                const sample & s = ds[((size_t) st * accum + k) % ds.size()];
                l += tr.step(s.tok, s.lab, get_x(((size_t) st * accum + k) % ds.size()));
                toks += (int64_t) s.tok.size();
            }
            l /= accum;
            const float lr = to.lr * 0.5f * (1.0f + cosf(3.14159265f * st / steps));
            tr.opt_step(lr, 1.0f / accum);
            run = st ? 0.9 * run + 0.1 * l : l;
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("step %d/%d loss %.4f avg %.4f lr %.2e | %.0f s, %.1f tokens/s\n", st + 1, steps, l, run, lr, el, toks / el);
            if (!std::isfinite(l)) throw std::runtime_error("loss is not finite");
            if (save_every && (st + 1) % save_every == 0) tr.save_adapter(out + "/step_" + std::to_string(st + 1));
        }
        tr.save_adapter(out);
        evaluate("after");
        printf("TRAIN_DONE %s\n", out.c_str());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
