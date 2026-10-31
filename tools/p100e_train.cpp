// p100e-train: LoRA on the last 1.5 blocks of a qwen35 GGUF (src/tp_train.h).
//   p100e-train -m model.gguf --devices 0,1 --data samples.bin --out adapter_dir [--steps N] [--accum 8] [--lr 2e-4]
//               [--rank 16] [--alpha 16] [--max-t 2048] [--ubatch 512] [--save-every N] [--dump dir] [--bench N]
//               [--extract x0.bin | --cached x0.bin] [--val samples.bin --val-x x0.bin]
// --check-forward: with LoRA B = 0 the tail on x0 must give the served engine's own logits: last row's cross entropy of
// several target tokens through forward_n and through the tail, printed side by side (full model loaded, no adapter).
// --val: held-out samples with cached x0, mean loss per labelled token before step 1 and after the last step.
// The frozen part never changes, so its output can be cached: --extract writes every sample's x0 [T][E] f32 (the whole
// model loaded), --cached reads them with only the last 2 layers + the head on the GPUs (room for full-length samples).
// samples.bin (tools/train/prep_tokens.py): repeated int32 T, T tokens, T labels (labels[t] = the token row t predicts,
// or -100). --dump: one sample, its gradients and every tensor in dir for tools/train/compare_dump.py, then exit.
// --bench N: N samples, tokens/s of trunk / tail / head / backward, no optimizer step.
#include "tp_train.h"

#include <algorithm>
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
    std::string model, data, out = "adapter", dump, extract, cached, val, val_x;
    std::vector<int> devs = {0};
    int steps = 0, accum = 8, save_every = 0, ub = 512, bench = 0;
    bool check_fwd = false, kv_f16 = false;
    tp_train::opts to;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "-m") { model = v; ++i; }
        else if (a == "--data") { data = v; ++i; }
        else if (a == "--out") { out = v; ++i; }
        else if (a == "--dump") { dump = v; ++i; }
        else if (a == "--extract") { extract = v; ++i; }
        else if (a == "--cached") { cached = v; ++i; }
        else if (a == "--check-forward") check_fwd = true;
        else if (a == "--kv-f16") kv_f16 = true;
        else if (a == "--val") { val = v; ++i; }
        else if (a == "--val-x") { val_x = v; ++i; }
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
        mo.n_ctx = to.max_t;
        mo.max_batch = ub;
        mo.tail_only = !cached.empty();
        if (kv_f16) mo.kv_type = fast::KV_F16;   // the engine's attention cache in f16 (--check-forward: how much of the gap is q8 rounding)
        to.no_tail = !extract.empty();
        tp_model m(model, devs, mo);
        tp_train tr(m, to);
        std::vector<sample> ds = read_samples(data, to.max_t);
        if (ds.empty()) throw std::runtime_error("no samples");
        printf("samples: %zu\n", ds.size());
        if (!extract.empty()) {
            std::ofstream f(extract, std::ios::binary);
            int64_t toks = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < ds.size(); ++i) {
                const std::vector<float> x0 = tr.tail_x(ds[i].tok);
                f.write((const char *) x0.data(), (std::streamsize) x0.size() * 4);
                if (!f) throw std::runtime_error("write failed: " + extract);
                toks += (int64_t) ds[i].tok.size();
                if (i % 50 == 49 || i + 1 == ds.size())
                    printf("extract %zu/%zu, %lld tokens, %.1f tokens/s (trunk only %.1f)\n", i + 1, ds.size(), (long long) toks,
                           toks / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), toks / tr.tm.trunk);
            }
            printf("EXTRACT_DONE %s\n", extract.c_str());
            return 0;
        }
        std::vector<int64_t> off(ds.size() + 1, 0);
        for (size_t i = 0; i < ds.size(); ++i) off[i + 1] = off[i] + (int64_t) ds[i].tok.size() * m.n_embd() * 4;
        std::ifstream xf;
        if (!cached.empty()) xf.open(cached, std::ios::binary);
        auto get_x = [&](size_t i) {
            if (cached.empty()) return tr.tail_x(ds[i].tok);
            std::vector<float> x((off[i + 1] - off[i]) / 4);
            xf.seekg(off[i]);
            xf.read((char *) x.data(), off[i + 1] - off[i]);
            if (!xf) throw std::runtime_error("short read: " + cached);
            return x;
        };
        if (check_fwd) {
            const sample & s = ds[0];
            const size_t T = s.tok.size();
            const std::vector<float> x0 = tr.tail_x(s.tok);
            m.reset();
            const std::vector<float> lg = m.forward_n(s.tok, 1);
            double mx = lg[0];
            for (float v : lg) mx = std::max(mx, (double) v);
            double z = 0.0;
            for (float v : lg) z += std::exp((double) v - mx);
            int best = 0;
            for (int i = 1; i < (int) lg.size(); ++i) if (lg[i] > lg[best]) best = i;
            double worst = 0.0;
            for (int y : {best, s.tok[T - 1], 13, 1000}) {
                if (y < 0 || y >= m.vocab()) continue;
                std::vector<int32_t> lab(T, -100);
                lab[T - 1] = y;
                const double ce = -((double) lg[y] - mx - std::log(z)), tl = tr.tail_step(x0, lab);
                tr.zero_grad();
                printf("token %6d: engine %.6f tail %.6f diff %.2e\n", y, ce, tl, tl - ce);
                worst = std::max(worst, std::fabs(tl - ce));
            }
            printf("FORWARD CHECK: worst %.3e, %s (limit 2e-3)\n", worst, worst < 2e-3 ? "PASS" : "FAIL");
            return worst < 2e-3 ? 0 : 1;
        }
        if (!dump.empty()) {
            const sample & s = ds[0];
            std::vector<float> x0 = get_x(0);
            // one optimizer step first: B starts at zero, and with B = 0 every dA is zero and proves nothing
            tr.tail_step(x0, s.lab);
            tr.opt_step(1e-3f, 1.0f);
            const double loss = tr.tail_step(x0, s.lab);
            printf("loss %.9f T %zu\n", loss, s.tok.size());
            tr.dump(dump, x0, s.lab, loss, true);
            return 0;
        }
        if (bench) {
            int64_t toks = 0;
            for (int i = 0; i < bench; ++i) {
                const sample & s = ds[i % ds.size()];
                std::vector<float> x0 = get_x(i % ds.size());
                const double loss = tr.tail_step(x0, s.lab);
                toks += (int64_t) s.tok.size();
                printf("sample %d T %zu loss %.4f\n", i, s.tok.size(), loss);
                tr.zero_grad();
            }
            const tp_train::times & t = tr.tm;
            const double all = t.trunk + t.tail + t.head + t.backward;
            printf("BENCH %lld tokens: trunk %.2f s (%.0f t/s; 0 with --cached), tail forward %.2f s, head %.2f s, backward %.2f s; total %.2f s = %.1f tokens/s; "
                   "tail only (trunk cached) %.1f tokens/s\n", (long long) toks, t.trunk, t.trunk > 0 ? toks / t.trunk : 0.0, t.tail, t.head, t.backward, all, toks / all,
                   toks / (all - t.trunk));
            return 0;
        }
        auto evaluate = [&](const char * tag) {
            if (val.empty()) return;
            const std::vector<sample> vs = read_samples(val, to.max_t);
            std::ifstream vf(val_x, std::ios::binary);
            double sum = 0.0;
            int64_t n = 0;
            for (const sample & s : vs) {
                std::vector<float> x(s.tok.size() * m.n_embd());
                vf.read((char *) x.data(), (std::streamsize) x.size() * 4);
                if (!vf) throw std::runtime_error("short read: " + val_x);
                int64_t k = 0;
                for (int32_t l : s.lab) k += l != -100;
                sum += tr.tail_step(x, s.lab) * k;
                n += k;
                tr.zero_grad();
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
                const size_t j = ((size_t) st * accum + k) % ds.size();
                const sample & s = ds[j];
                l += tr.tail_step(get_x(j), s.lab);
                toks += (int64_t) s.tok.size();
            }
            l /= accum;
            // cosine over the run, as the Unsloth trainer (no warmup: a short run)
            const float lr = to.lr * 0.5f * (1.0f + cosf(3.14159265f * st / steps));
            tr.opt_step(lr, 1.0f / accum);
            run = st ? 0.9 * run + 0.1 * l : l;
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("step %d/%d loss %.4f avg %.4f lr %.2e | %.0f s, %.1f tokens/s\n", st + 1, steps, l, run, lr, el, toks / el);
            if (!std::isfinite(l)) throw std::runtime_error("loss is not finite");
            if (save_every && (st + 1) % save_every == 0) tr.save_adapter(out);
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
