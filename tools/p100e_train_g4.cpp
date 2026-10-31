// p100e-train-g4: Gemma 4 E4B LoRA training (src/g4_train.h). S3 loader, S4 forward, S5 backward, S6 driver.
//   p100e-train-g4 -m /models/gemma-4-E4B-it [--device 0] [--max-t 2048]
//       --checksums        loader gate: checksums of a few tensors as the GPU holds them (tools/train/g4_checksums.py)
//       --ref dir          forward gate against a reference folder (tools/train/g4_ref_raw.py): every layer's output,
//                          the embeddings, per-layer inputs, final norm, logit rows and the masked loss
//       --ref-lora         the same run with the reference's LoRA modules loaded (hidden_lora, loss_lora)
//       --ref-grad         S5 gate: the reference's LoRA modules loaded, one backward, every gA / gB against PyTorch
//       --fd H             with --ref: central-difference check of the reference's LoRA modules (H: the target loss
//                          change per probe). With --data instead: one real row (--fd-row i), LoRA r --rank on every
//                          layer, B ~ N(0, 0.01), probes at layers 0 11 22 23 24 30 41 (--fd-mods q_proj,o_proj,...)
//       --bench-t N        forward + loss time at N tokens (pseudo-random ids, the last 64 rows labelled), --reps R
//       --window N         override the sliding window (0: plain causal), to show the long gate sees the window
//       --no-cut           step / eval on every row and layer (g4_train::opts::row_cut off), for A/B against the cut
//       --old-attn         the per-head [T][T] attention of S4 / S5 instead of g4_attn (opts::fast_attn off)
//   training (S6): data parallel, one host thread and one full model copy per GPU, the LoRA gradients summed on the host
//   at every optimizer step, AdamW on the host
//       --train --data DIR/g4_train [--val DIR/g4_val] --out OUT --run NAME --devices 0,1 [--accum 16] [--lr 1e-4]
//       [--rank 16] [--alpha 32] [--epochs 1] [--warmup 0.05] [--seed 12345] [--wd 0] [--clip 1]
//       [--eval-every 50] [--eval-rows 64] [--save-every 50] [--resume] [--max-rows N] [--max-steps N] [--no-final-eval]
//     data: PREFIX.bin = rows of (int32 T, int32 tokens[T], int32 labels[T]), PREFIX.idx = int64 (offset, T) per row.
//     Rows are shuffled with the seed; step k takes rows k*accum .. k*accum+accum-1 of the order, spread over the
//     devices longest first, each onto the device with the fewest tokens so far (LPT; the same rows per step, so the
//     same sums up to their order). lr: linear warmup over the first warmup*steps steps, then cosine to 0. Checkpoints (adapter +
//     optimizer state) in OUT/NAME/ckpt_<step>, OUT/NAME/latest.txt names the newest; --resume continues from it with
//     the same order. The final adapter (PEFT safetensors + adapter_config.json) in OUT/NAME.
#include "g4_train.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace p100e;
namespace fs = std::filesystem;

template <class T> static std::vector<T> read_raw(const std::string & p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p);
    const size_t n = (size_t) f.tellg();
    std::vector<T> v(n / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), (std::streamsize) n);
    return v;
}

static std::string meta(const std::string & dir, const std::string & key) {
    std::ifstream f(dir + "/meta.txt");
    std::string k, v;
    while (f >> k >> v) if (k == key) return v;
    throw std::runtime_error("meta.txt: no " + key);
}

struct err { double maxabs = 0, maxref = 0, d2 = 0, r2 = 0; double rel() const { return r2 > 0 ? sqrt(d2 / r2) : sqrt(d2); } };
static err compare(const float * a, const float * r, size_t n) {
    err e;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - r[i];
        e.maxabs = std::max(e.maxabs, fabs(d));
        e.maxref = std::max(e.maxref, (double) fabs(r[i]));
        e.d2 += d * d; e.r2 += (double) r[i] * r[i];
    }
    return e;
}
static void row(const char * name, const err & e) {
    printf("%-14s max abs %.3e  max|ref| %.3e  max abs/max|ref| %.3e  rel L2 %.3e\n", name, e.maxabs, e.maxref, e.maxabs / std::max(e.maxref, 1e-30), e.rel());
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- data
struct sample { std::vector<int32_t> tok, lab; int64_t n_lab = 0; };

static std::vector<sample> read_rows(const std::string & prefix) {
    const std::vector<int64_t> idx = read_raw<int64_t>(prefix + ".idx");
    std::ifstream f(prefix + ".bin", std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + prefix + ".bin");
    std::vector<sample> v(idx.size() / 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const int64_t off = idx[2 * i], T = idx[2 * i + 1];
        int32_t n = 0;
        f.seekg(off);
        f.read((char *) &n, 4);
        if (!f || n != T) throw std::runtime_error("row " + std::to_string(i) + ": length differs from the idx");
        sample & s = v[i];
        s.tok.resize(n); s.lab.resize(n);
        f.read((char *) s.tok.data(), (std::streamsize) n * 4);
        f.read((char *) s.lab.data(), (std::streamsize) n * 4);
        if (!f) throw std::runtime_error("short read in " + prefix + ".bin");
        for (int32_t l : s.lab) s.n_lab += l != -100;
    }
    return v;
}

// ---- adapter / checkpoint files
using params = std::vector<std::vector<float>>;     // [2 i] = A of module i, [2 i + 1] = B

static void save_adapter(const std::string & dir, const g4_train & tr, const params & p) {
    fs::create_directories(dir);
    const int r = tr.options().r;
    std::string j = "{\"__metadata__\":{\"format\":\"pt\"}";
    size_t off = 0;
    std::vector<std::pair<const float *, size_t>> parts;
    auto put = [&](const std::string & key, const std::vector<float> & d, int64_t a, int64_t b) {
        const size_t n = (size_t) a * b * 4;
        if (d.size() * 4 != n) throw std::runtime_error("save_adapter: size of " + key);
        j += ",\"" + key + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(a) + "," + std::to_string(b) + "],\"data_offsets\":[" +
             std::to_string(off) + "," + std::to_string(off + n) + "]}";
        off += n;
        parts.push_back({d.data(), n});
    };
    const auto & ms = tr.mods();
    for (size_t i = 0; i < ms.size(); ++i) {
        put("base_model.model." + ms[i].hf + ".lora_A.weight", p[2 * i], r, ms[i].n_in);
        put("base_model.model." + ms[i].hf + ".lora_B.weight", p[2 * i + 1], ms[i].n_out, r);
    }
    j += "}";
    while (j.size() % 8) j += ' ';
    {
        std::ofstream f(dir + "/adapter_model.safetensors", std::ios::binary);
        const uint64_t hl = j.size();
        f.write((const char *) &hl, 8);
        f.write(j.data(), (std::streamsize) j.size());
        for (auto & q : parts) f.write((const char *) q.first, (std::streamsize) q.second);
        if (!f) throw std::runtime_error("save_adapter: write failed in " + dir);
    }
    // target_modules as a regex: the plain name list would also match the vision / audio towers' q_proj etc.
    std::ofstream c(dir + "/adapter_config.json");
    c << "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": \"google/gemma-4-E4B-it\",\n"
      << "  \"r\": " << r << ",\n  \"lora_alpha\": " << tr.options().alpha << ",\n  \"lora_dropout\": 0.0,\n"
      << "  \"use_rslora\": false,\n  \"use_dora\": false,\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"inference_mode\": true,\n"
         "  \"init_lora_weights\": true,\n"
         "  \"target_modules\": \"model\\\\.language_model\\\\.layers\\\\.\\\\d+\\\\.(self_attn\\\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\\\.(gate_proj|up_proj|down_proj))\"\n}\n";
    if (!c) throw std::runtime_error("save_adapter: adapter_config.json in " + dir);
}

static params load_adapter(const std::string & dir, const g4_train & tr) {
    st_file f(dir + "/adapter_model.safetensors");
    const auto & ms = tr.mods();
    params p(2 * ms.size());
    for (size_t i = 0; i < ms.size(); ++i) {
        for (int k = 0; k < 2; ++k) {
            const std::string key = "base_model.model." + ms[i].hf + (k ? ".lora_B.weight" : ".lora_A.weight");
            const st_tensor & t = f.at(key);
            const size_t n = k ? ms[i].hB.size() : ms[i].hA.size();
            if (t.dtype != "F32" || t.len != n * 4) throw std::runtime_error("load_adapter: " + key);
            p[2 * i + k].resize(n);
            memcpy(p[2 * i + k].data(), f.data(t), n * 4);
        }
    }
    return p;
}

struct adam {
    params m, v;
    int64_t t = 0;
};

static void save_opt(const std::string & path, const adam & o) {
    std::ofstream f(path, std::ios::binary);
    const uint64_t magic = 0x3174706f3467ull, n = o.m.size();   // "g4opt1"
    f.write((const char *) &magic, 8); f.write((const char *) &o.t, 8); f.write((const char *) &n, 8);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t k = o.m[i].size();
        f.write((const char *) &k, 8);
        f.write((const char *) o.m[i].data(), (std::streamsize) k * 4);
        f.write((const char *) o.v[i].data(), (std::streamsize) k * 4);
    }
    if (!f) throw std::runtime_error("save_opt: write failed: " + path);
}

static void load_opt(const std::string & path, adam & o) {
    std::ifstream f(path, std::ios::binary);
    uint64_t magic = 0, n = 0;
    f.read((char *) &magic, 8); f.read((char *) &o.t, 8); f.read((char *) &n, 8);
    if (!f || magic != 0x3174706f3467ull || n != o.m.size()) throw std::runtime_error("load_opt: bad file " + path);
    for (size_t i = 0; i < n; ++i) {
        uint64_t k = 0;
        f.read((char *) &k, 8);
        if (k != o.m[i].size()) throw std::runtime_error("load_opt: size differs in " + path);
        f.read((char *) o.m[i].data(), (std::streamsize) k * 4);
        f.read((char *) o.v[i].data(), (std::streamsize) k * 4);
    }
    if (!f) throw std::runtime_error("load_opt: short file " + path);
}

static std::string kv_read(const std::string & path, const std::string & key) {
    std::ifstream f(path);
    std::string k, v;
    while (f >> k >> v) if (k == key) return v;
    throw std::runtime_error(path + ": no " + key);
}

// ---- one model + trainer per GPU
struct worker {
    int dev = 0;
    std::unique_ptr<g4_model> m;
    std::unique_ptr<g4_train> tr;
    params g;                         // this card's summed gradients of the current step
    double busy = 0, loss_sum = 0;    // this step: seconds, sum of the rows' mean losses
    int64_t toks = 0, rows = 0;
    double lsum = 0;                  // eval: sum of loss * labelled
    int64_t lcount = 0;
    std::string error;
};

template <class F> static void on_all(std::vector<worker> & ws, F f) {
    std::vector<std::thread> th;
    for (worker & w : ws) th.emplace_back([&w, &f] { try { f(w); } catch (const std::exception & e) { w.error = e.what(); } });
    for (std::thread & t : th) t.join();
    for (worker & w : ws) if (!w.error.empty()) throw std::runtime_error("device " + std::to_string(w.dev) + ": " + w.error);
}

static double mib(size_t b) { return b / 1048576.0; }

static int run_train(const std::string & model, const std::vector<int> & devs, g4_train::opts to, const std::string & data,
                     const std::string & val, const std::string & out, const std::string & run, int accum, float lr, int epochs,
                     double warmup, uint32_t seed, float wd, float clip, int eval_every, int eval_rows, int save_every, bool resume,
                     int max_rows, int max_steps, bool final_eval) {
    const double t_start = now();
    const std::string dir = out + "/" + run;
    fs::create_directories(dir);
    std::vector<sample> ds = read_rows(data);
    std::vector<sample> vs;
    if (!val.empty()) vs = read_rows(val);
    int max_len = 0;
    for (const sample & s : ds) max_len = std::max(max_len, (int) s.tok.size());
    for (const sample & s : vs) max_len = std::max(max_len, (int) s.tok.size());
    to.max_t = std::max(to.max_t, max_len);
    // the order: one shuffle per epoch
    std::vector<int> order;
    for (int e = 0; e < epochs; ++e) {
        std::vector<int> p(ds.size());
        std::iota(p.begin(), p.end(), 0);
        std::mt19937 rng(seed + (uint32_t) e);
        std::shuffle(p.begin(), p.end(), rng);
        if (max_rows > 0 && (size_t) max_rows < p.size()) p.resize(max_rows);
        order.insert(order.end(), p.begin(), p.end());
    }
    const int S = (int) ((order.size() + accum - 1) / accum);
    const int W = std::max(1, (int) std::lround(warmup * S));
    std::vector<int> vsub(vs.size());
    std::iota(vsub.begin(), vsub.end(), 0);
    { std::mt19937 rng(seed + 1000); std::shuffle(vsub.begin(), vsub.end(), rng); }
    if (eval_rows > 0 && (size_t) eval_rows < vsub.size()) vsub.resize(eval_rows);
    printf("TRAIN %zu rows (%zu in the order), %zu val rows (subset %zu), max T %d, %d steps of %d rows, warmup %d, lr %.2e, "
           "r %d alpha %.1f, devices %zu, seed %u\n", ds.size(), order.size(), vs.size(), vsub.size(), max_len, S, accum, W, lr,
           to.r, to.alpha, devs.size(), seed);
    // models: one mapping of the safetensors file for every card (the per-layer table is in host RAM once)
    auto file = std::make_shared<st_file>(model + "/model.safetensors");
    std::vector<worker> ws(devs.size());
    for (size_t i = 0; i < devs.size(); ++i) ws[i].dev = devs[i];
    on_all(ws, [&](worker & w) {
        w.m = std::make_unique<g4_model>(model, w.dev, file);
        w.tr = std::make_unique<g4_train>(*w.m, to);
    });
    printf("load %.1f s\n", now() - t_start);
    const auto & ms = ws[0].tr->mods();
    params p(2 * ms.size());
    for (size_t i = 0; i < ms.size(); ++i) { p[2 * i] = ms[i].hA; p[2 * i + 1] = ms[i].hB; }
    adam opt;
    opt.m.resize(p.size()); opt.v.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) { opt.m[i].assign(p[i].size(), 0.0f); opt.v[i].assign(p[i].size(), 0.0f); }
    int st0 = 0;
    if (resume && fs::exists(dir + "/latest.txt")) {
        std::string ck;
        { std::ifstream f(dir + "/latest.txt"); f >> ck; }
        const std::string cd = dir + "/" + ck;
        if ((uint32_t) std::stoul(kv_read(cd + "/state.txt", "seed")) != seed || std::stoi(kv_read(cd + "/state.txt", "accum")) != accum ||
            std::stoll(kv_read(cd + "/state.txt", "order")) != (long long) order.size())
            throw std::runtime_error("resume: " + cd + " was made with another seed / accum / row count");
        p = load_adapter(cd, *ws[0].tr);
        load_opt(cd + "/optimizer.bin", opt);
        st0 = std::stoi(kv_read(cd + "/state.txt", "step"));
        printf("RESUME from %s: step %d, adam t %lld\n", cd.c_str(), st0, (long long) opt.t);
    } else if (resume) printf("RESUME: no %s/latest.txt, starting fresh\n", dir.c_str());
    on_all(ws, [&](worker & w) { w.tr->set_params(p); w.tr->zero_grad(); });
    const size_t D = ws.size();

    auto evaluate = [&](const std::vector<int> & rows, const char * tag, int step) {
        if (rows.empty()) return;
        const double t0 = now();
        for (worker & w : ws) { w.lsum = 0; w.lcount = 0; }
        on_all(ws, [&](worker & w) {
            const size_t j = &w - ws.data();
            for (size_t i = j; i < rows.size(); i += D) {
                const sample & s = vs[rows[i]];
                w.lsum += w.tr->eval(s.tok, s.lab) * s.n_lab;
                w.lcount += s.n_lab;
            }
        });
        double sum = 0; int64_t n = 0;
        for (worker & w : ws) { sum += w.lsum; n += w.lcount; }
        printf("VAL %s step %d: %zu rows, %lld labelled tokens, loss %.5f (%.0f s)\n", tag, step, rows.size(), (long long) n, sum / n, now() - t0);
    };
    auto checkpoint = [&](int step) {
        const double t0 = now();
        const std::string name = "ckpt_" + std::to_string(step), cd = dir + "/" + name;
        save_adapter(cd, *ws[0].tr, p);
        save_opt(cd + "/optimizer.bin", opt);
        {
            std::ofstream f(cd + "/state.txt");
            f << "step " << step << "\nseed " << seed << "\naccum " << accum << "\norder " << order.size() << "\nlr " << lr << "\n";
        }
        std::string prev;
        if (fs::exists(dir + "/latest.txt")) { std::ifstream f(dir + "/latest.txt"); f >> prev; }
        { std::ofstream f(dir + "/latest.txt.tmp"); f << name << "\n"; }
        fs::rename(dir + "/latest.txt.tmp", dir + "/latest.txt");
        if (!prev.empty() && prev != name) fs::remove_all(dir + "/" + prev);
        printf("CHECKPOINT %s (%.1f s)\n", cd.c_str(), now() - t0);
    };

    if (eval_every > 0 && st0 == 0) evaluate(vsub, "subset", 0);
    const double t_train = now();
    int64_t toks_all = 0;
    const int st_end = max_steps > 0 ? std::min(S, st0 + max_steps) : S;
    for (int st = st0; st < st_end; ++st) {
        const double t0 = now();
        const size_t k0 = (size_t) st * accum, k1 = std::min(order.size(), k0 + accum);
        for (worker & w : ws) { w.busy = 0; w.loss_sum = 0; w.toks = 0; w.rows = 0; }
        // LPT: the step's rows longest first, each to the device with the fewest tokens so far (ties: the lower index)
        std::vector<std::vector<size_t>> asg(D);
        {
            std::vector<size_t> ks(k1 - k0);
            std::iota(ks.begin(), ks.end(), k0);
            std::stable_sort(ks.begin(), ks.end(), [&](size_t x, size_t y) { return ds[order[x]].tok.size() > ds[order[y]].tok.size(); });
            std::vector<int64_t> load(D, 0);
            for (size_t k : ks) {
                const size_t j = (size_t) (std::min_element(load.begin(), load.end()) - load.begin());
                asg[j].push_back(k);
                load[j] += (int64_t) ds[order[k]].tok.size();
            }
        }
        on_all(ws, [&](worker & w) {
            const size_t j = &w - ws.data();
            const double a = now();
            for (size_t k : asg[j]) {
                const sample & s = ds[order[k]];
                w.loss_sum += w.tr->step(s.tok, s.lab);
                w.toks += (int64_t) s.tok.size();
                ++w.rows;
            }
            w.tr->grads(w.g, false);
            w.busy = now() - a;
        });
        // the summed gradient of the step's mean loss, clipped by its global norm, then AdamW (torch semantics)
        const double t1 = now();
        const int n = (int) (k1 - k0);
        double loss = 0;
        int64_t toks = 0;
        for (worker & w : ws) { loss += w.loss_sum; toks += w.toks; }
        loss /= n;
        const float sc = 1.0f / n;
        double gn2 = 0;
        for (size_t i = 0; i < p.size(); ++i)
            for (size_t e = 0; e < p[i].size(); ++e) {
                float gv = 0;
                for (worker & w : ws) gv += w.g[i][e];
                gv *= sc;
                ws[0].g[i][e] = gv;
                gn2 += (double) gv * gv;
            }
        const double gn = sqrt(gn2);
        const float cf = clip > 0 && gn > clip ? (float) (clip / gn) : 1.0f;
        const float lr_t = st < W ? lr * (float) (st + 1) / W : lr * 0.5f * (1.0f + cosf(3.14159265f * (float) (st - W) / (float) std::max(1, S - W)));
        ++opt.t;
        const float b1p = 1.0f - powf(0.9f, (float) opt.t), b2p = 1.0f - powf(0.999f, (float) opt.t);
        for (size_t i = 0; i < p.size(); ++i) {
            float * pp = p[i].data(), * mm = opt.m[i].data(), * vv = opt.v[i].data();
            const float * gg = ws[0].g[i].data();
            for (size_t e = 0; e < p[i].size(); ++e) {
                const float d = gg[e] * cf;
                mm[e] = 0.9f * mm[e] + 0.1f * d;
                vv[e] = 0.999f * vv[e] + 0.001f * d * d;
                pp[e] = pp[e] * (1.0f - lr_t * wd) - lr_t * (mm[e] / b1p) / (sqrtf(vv[e] / b2p) + 1e-8f);
            }
        }
        on_all(ws, [&](worker & w) { w.tr->set_params(p); });
        const double t2 = now(), el = t2 - t0;
        toks_all += toks;
        if (!std::isfinite(loss)) throw std::runtime_error("loss is not finite at step " + std::to_string(st + 1));
        std::string per, vram;
        char b[96];
        for (worker & w : ws) {
            snprintf(b, sizeof b, "%s%d: %.0f", per.empty() ? "" : ", ", w.dev, w.toks / std::max(w.busy, 1e-9));
            per += b;
            snprintf(b, sizeof b, "%s%.0f", vram.empty() ? "" : "/", mib(w.tr->vram_used()));
            vram += b;
        }
        const double run_s = t2 - t_train, eta = run_s / (st + 1 - st0) * (S - st - 1);
        printf("step %d/%d loss %.4f lr %.3e gnorm %.3e%s | %.1f s (opt %.1f), %lld tok, %.0f tok/s (GPU %s) | VRAM MiB %s | %.0f s, eta %.2f h\n",
               st + 1, S, loss, lr_t, gn, cf < 1.0f ? " clipped" : "", el, t2 - t1, (long long) toks, toks / el, per.c_str(), vram.c_str(),
               run_s, eta / 3600.0);
        if (save_every > 0 && (st + 1) % save_every == 0 && st + 1 < S) checkpoint(st + 1);
        if (eval_every > 0 && ((st + 1) % eval_every == 0 || st + 1 == S)) evaluate(vsub, "subset", st + 1);
    }
    const double run_s = now() - t_train;
    printf("TRAIN_SPEED %lld tokens in %.1f s = %.1f tokens/s over %zu GPUs (%.1f per GPU)\n", (long long) toks_all, run_s,
           toks_all / run_s, D, toks_all / run_s / D);
    if (st_end < S) {
        checkpoint(st_end);
        printf("TRAIN_STOPPED at step %d of %d (--max-steps)\n", st_end, S);
        return 0;
    }
    save_adapter(dir, *ws[0].tr, p);
    printf("ADAPTER %s\n", dir.c_str());
    if (final_eval && !vs.empty()) {
        std::vector<int> all(vs.size());
        std::iota(all.begin(), all.end(), 0);
        evaluate(all, "full", S);
    }
    printf("TRAIN_DONE %s in %.2f h\n", dir.c_str(), (now() - t_start) / 3600.0);
    return 0;
}

// ---- S5 gates
static void load_ref_lora(const std::string & ref, g4_train::opts & to, std::vector<std::pair<int, std::string>> & ms) {
    to.r = atoi(meta(ref, "lora_r").c_str());
    to.alpha = (float) atof(meta(ref, "lora_alpha").c_str());
    std::ifstream f(ref + "/lora.txt");
    int il; std::string nm; long long ni, no;
    while (f >> il >> nm >> ni >> no) {
        ms.push_back({il, nm});
        if (std::find(to.lora_layers.begin(), to.lora_layers.end(), il) == to.lora_layers.end()) to.lora_layers.push_back(il);
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model, ref, data, val, out = "out", run = "run", fd_mods;
    int dev = 0, bench_t = 0, reps = 3, window = -1, fd_row = -1;
    int accum = 16, epochs = 1, eval_every = 50, eval_rows = 64, save_every = 50, max_rows = 0, max_steps = 0;
    float lr = 1e-4f, wd = 0.0f, clip = 1.0f;
    double fd_h = 0.0, warmup = 0.05;
    uint32_t seed = 12345;
    bool checksums = false, ref_lora = false, ref_grad = false, train = false, resume = false, final_eval = true;
    std::vector<int> devs = {0};
    g4_train::opts to;
    to.r = 16; to.alpha = 32.0f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "-m") { model = v; ++i; }
        else if (a == "--device") { dev = atoi(v); devs = {dev}; ++i; }
        else if (a == "--devices") { devs.clear(); std::stringstream ss(v); std::string d; while (std::getline(ss, d, ',')) devs.push_back(atoi(d.c_str())); dev = devs[0]; ++i; }
        else if (a == "--max-t") { to.max_t = atoi(v); ++i; }
        else if (a == "--ref") { ref = v; ++i; }
        else if (a == "--ref-lora") ref_lora = true;
        else if (a == "--ref-grad") ref_grad = true;
        else if (a == "--fd") { fd_h = atof(v); ++i; }
        else if (a == "--fd-row") { fd_row = atoi(v); ++i; }
        else if (a == "--fd-mods") { fd_mods = v; ++i; }
        else if (a == "--checksums") checksums = true;
        else if (a == "--bench-t") { bench_t = atoi(v); ++i; }
        else if (a == "--reps") { reps = atoi(v); ++i; }
        else if (a == "--window") { window = atoi(v); ++i; }
        else if (a == "--no-cut") to.row_cut = false;
        else if (a == "--old-attn") to.fast_attn = false;
        else if (a == "--train") train = true;
        else if (a == "--data") { data = v; ++i; }
        else if (a == "--val") { val = v; ++i; }
        else if (a == "--out") { out = v; ++i; }
        else if (a == "--run") { run = v; ++i; }
        else if (a == "--accum") { accum = atoi(v); ++i; }
        else if (a == "--lr") { lr = (float) atof(v); ++i; }
        else if (a == "--rank") { to.r = atoi(v); ++i; }
        else if (a == "--alpha") { to.alpha = (float) atof(v); ++i; }
        else if (a == "--epochs") { epochs = atoi(v); ++i; }
        else if (a == "--warmup") { warmup = atof(v); ++i; }
        else if (a == "--seed") { seed = (uint32_t) strtoul(v, nullptr, 10); ++i; }
        else if (a == "--wd") { wd = (float) atof(v); ++i; }
        else if (a == "--clip") { clip = (float) atof(v); ++i; }
        else if (a == "--eval-every") { eval_every = atoi(v); ++i; }
        else if (a == "--eval-rows") { eval_rows = atoi(v); ++i; }
        else if (a == "--save-every") { save_every = atoi(v); ++i; }
        else if (a == "--resume") resume = true;
        else if (a == "--max-rows") { max_rows = atoi(v); ++i; }
        else if (a == "--max-steps") { max_steps = atoi(v); ++i; }
        else if (a == "--no-final-eval") final_eval = false;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    try {
        if (train) {
            if (data.empty()) throw std::runtime_error("--train needs --data");
            to.seed = seed;
            return run_train(model, devs, to, data, val, out, run, accum, lr, epochs, warmup, seed, wd, clip, eval_every, eval_rows,
                             save_every, resume, max_rows, max_steps, final_eval);
        }
        const auto t0 = std::chrono::steady_clock::now();
        g4_model m(model, dev);
        if (window >= 0) { m.c.window = window; printf("sliding window forced to %d (0: plain causal)\n", window); }
        printf("load %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (checksums) {
            for (const char * n : {"embed_tokens.weight", "layers.0.self_attn.q_proj.weight", "layers.23.self_attn.k_proj.weight",
                                   "layers.41.mlp.down_proj.weight", "per_layer_model_projection.weight", "layers.0.input_layernorm.weight", "norm.weight"})
                printf("CHECKSUM %s %llu\n", n, (unsigned long long) m.checksum(n));
        }
        if (fd_h > 0.0 && ref.empty()) {
            // a real row, LoRA on every layer, B nonzero so dA is too
            if (data.empty()) throw std::runtime_error("--fd needs --ref or --data");
            const std::vector<sample> ds = read_rows(data);
            size_t ri = fd_row >= 0 ? (size_t) fd_row : 0;
            if (fd_row < 0) for (size_t i = 0; i < ds.size(); ++i) if (ds[i].tok.size() < ds[ri].tok.size()) ri = i;   // the shortest
            const sample & s = ds.at(ri);
            to.max_t = std::max(to.max_t, (int) s.tok.size());
            to.b_std = 0.01f;
            g4_train tr(m, to);
            std::vector<int> layers = {0, 11, 22, 23, 24, 30, 41};
            printf("FD real row %zu, T %zu, %lld labelled\n", ri, s.tok.size(), (long long) s.n_lab);
            const double w = tr.fd_check(s.tok, s.lab, layers, fd_h, fd_mods);
            printf("FD CHECK: worst rel err %.3e, %s (limit 1e-2)\n", w, w < 1e-2 ? "PASS" : "FAIL");
            return w < 1e-2 ? 0 : 1;
        }
        if (!ref.empty()) {
            const int T = atoi(meta(ref, "T").c_str());
            const std::vector<int32_t> ids = read_raw<int32_t>(ref + "/ids.i32"), lab = read_raw<int32_t>(ref + "/labels.i32");
            if ((int) ids.size() != T || (int) lab.size() != T) throw std::runtime_error("ref: ids / labels length");
            if (ref_lora || ref_grad || fd_h > 0.0) {
                std::vector<std::pair<int, std::string>> ms;
                load_ref_lora(ref, to, ms);
                to.max_t = std::max(to.max_t, T);
                g4_train tr(m, to);
                for (auto & p : ms) {
                    const std::string k = ref + "/lora_" + std::to_string(p.first) + "_" + p.second;
                    if (!tr.set_lora(p.first, p.second, read_raw<float>(k + "_A.f32"), read_raw<float>(k + "_B.f32")))
                        throw std::runtime_error("ref: no module " + k);
                }
                if ((int) ms.size() != tr.n_mods()) throw std::runtime_error("ref: module count differs");
                const double lr_ = atof(meta(ref, "loss_lora").c_str());
                if (fd_h > 0.0) {
                    std::vector<int> layers;
                    for (auto & p : ms) if (std::find(layers.begin(), layers.end(), p.first) == layers.end()) layers.push_back(p.first);
                    const double w = tr.fd_check(ids, lab, layers, fd_h, fd_mods);
                    printf("FD CHECK (ref LoRA, T %d): worst rel err %.3e, %s (limit 1e-2)\n", T, w, w < 1e-2 ? "PASS" : "FAIL");
                    return w < 1e-2 ? 0 : 1;
                }
                if (ref_grad) {
                    tr.zero_grad();
                    tr.tm = {};
                    const auto a = std::chrono::steady_clock::now();
                    const double loss = tr.step(ids, lab);
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
                    std::vector<std::vector<float>> gr;
                    tr.grads(gr, false);
                    double worst = 0;
                    printf("%-4s %-10s %-3s %12s %12s %12s\n", "lay", "module", "", "|g| ref", "rel L2", "maxabs/max");
                    for (int i = 0; i < tr.n_mods(); ++i) {
                        const g4_train::mod & md = tr.mods()[i];
                        const std::string k = ref + "/lora_" + std::to_string(md.il) + "_" + md.name;
                        for (int s2 = 0; s2 < 2; ++s2) {
                            const std::vector<float> r = read_raw<float>(k + (s2 ? "_gB.f32" : "_gA.f32"));
                            if (r.size() != gr[2 * i + s2].size()) throw std::runtime_error("ref: grad size of " + k);
                            const err e = compare(gr[2 * i + s2].data(), r.data(), r.size());
                            printf("%-4d %-10s %-3s %12.4e %12.3e %12.3e\n", md.il, md.name.c_str(), s2 ? "gB" : "gA", sqrt(e.r2), e.rel(),
                                   e.maxabs / std::max(e.maxref, 1e-30));
                            worst = std::max(worst, e.rel());
                        }
                    }
                    printf("GRAD_GATE T %d: loss %.7f ref %.7f diff %.3e | worst rel L2 %.3e over %d modules | step %.2f s (fwd %.2f head %.2f bwd %.2f) | %s\n",
                           T, loss, lr_, loss - lr_, worst, tr.n_mods(), el, tr.tm.fwd + tr.tm.embed, tr.tm.head, tr.tm.bwd,
                           worst < 1e-3 && fabs(loss - lr_) < 1e-3 ? "PASS" : "FAIL");
                    printf("VRAM used %.0f MiB\n", tr.vram_used() / 1048576.0);
                    // the same step in the other row mode: the cut must give the full path's loss and gradients
                    tr.set_row_cut(!to.row_cut);
                    const double loss2 = tr.step(ids, lab);
                    std::vector<std::vector<float>> g2;
                    tr.grads(g2, false);
                    double wc = 0, wm = 0;
                    for (size_t i = 0; i < gr.size(); ++i) {
                        const err e = compare(gr[i].data(), g2[i].data(), gr[i].size());
                        wc = std::max(wc, e.rel());
                        wm = std::max(wm, e.maxabs / std::max(e.maxref, 1e-30));
                    }
                    printf("CUT_VS_FULL T %d (this run row_cut %d): loss %.9f vs %.9f, rel diff %.3e | gA/gB worst rel L2 %.3e, worst max abs/max %.3e\n",
                           T, (int) to.row_cut, loss, loss2, fabs(loss - loss2) / fabs(loss2), wc, wm);
                    return 0;
                }
                tr.forward(ids);
                const double loss = tr.loss(lab);
                const std::vector<float> hr = read_raw<float>(ref + "/hidden_lora.f32");
                const size_t n = (size_t) T * m.c.E;
                double worst = 0;
                for (int l = 0; l < m.c.L; ++l) {
                    const err e = compare(tr.hidden(l).data(), hr.data() + (size_t) l * n, n);
                    char b[32]; snprintf(b, sizeof b, "lora hidden %d", l);
                    row(b, e);
                    worst = std::max(worst, e.rel());
                }
                printf("LORA_LOSS %.6f ref %.6f diff %.3e | worst hidden rel L2 %.3e | %d modules\n", loss, lr_, loss - lr_, worst, tr.n_mods());
                const double lc = tr.eval(ids, lab);
                printf("LORA_LOSS_EVAL (row_cut %d) %.9f vs forward %.9f, rel diff %.3e\n", (int) to.row_cut, lc, loss, fabs(lc - loss) / fabs(loss));
                return 0;
            }
            to.max_t = std::max(to.max_t, T);
            g4_train tr(m, to);
            tr.forward(ids);
            const double loss = tr.loss(lab);
            const size_t n = (size_t) T * m.c.E;
            row("embeds", compare(tr.embeds().data(), read_raw<float>(ref + "/embeds.f32").data(), n));
            row("ple_final", compare(tr.ple().data(), read_raw<float>(ref + "/ple_final.f32").data(), (size_t) T * m.c.L * m.c.P));
            const std::vector<float> hr = read_raw<float>(ref + "/hidden.f32");
            if (hr.size() != n * m.c.L) throw std::runtime_error("ref: hidden size");
            double worst = 0, worst_ma = 0;
            for (int l = 0; l < m.c.L; ++l) {
                const err e = compare(tr.hidden(l).data(), hr.data() + (size_t) l * n, n);
                char b[32]; snprintf(b, sizeof b, "hidden %d%s", l, m.c.ly[l].sliding ? "" : " F");
                row(b, e);
                worst = std::max(worst, e.rel());
                worst_ma = std::max(worst_ma, e.maxabs / e.maxref);
            }
            row("final_norm", compare(tr.final_normed().data(), read_raw<float>(ref + "/final_norm.f32").data(), n));
            const std::vector<int32_t> lp = read_raw<int32_t>(ref + "/logit_pos.i32");
            const std::vector<float> lr2 = read_raw<float>(ref + "/logits_rows.f32");
            for (size_t i = 0; i < lp.size(); ++i) {
                char b[32]; snprintf(b, sizeof b, "logits %d", lp[i]);
                row(b, compare(tr.logits_row(lp[i]).data(), lr2.data() + i * m.c.V, m.c.V));
            }
            const double lb = atof(meta(ref, "loss_base").c_str());
            printf("LOSS %.6f ref %.6f diff %.3e | worst hidden rel L2 %.3e, worst max abs/max|ref| %.3e | T %d\n", loss, lb, loss - lb, worst, worst_ma, T);
            printf("VRAM used %.0f MiB\n", tr.vram_used() / 1048576.0);
            printf("GATE %s\n", fabs(loss - lb) < 1e-3 && worst < 1e-3 ? "PASS" : "FAIL");
            const double lc = tr.eval(ids, lab);
            printf("LOSS_EVAL (row_cut %d) %.9f vs full forward %.9f, rel diff %.3e, vs ref diff %.3e\n", (int) to.row_cut, lc, loss,
                   fabs(lc - loss) / fabs(loss), lc - lb);
        }
        if (bench_t > 0) {
            to.max_t = std::max(to.max_t, bench_t);
            g4_train tr(m, to);
            std::vector<int32_t> ids(bench_t), lab(bench_t, -100);
            uint32_t z = 12345;
            for (int t = 0; t < bench_t; ++t) { z = z * 1664525u + 1013904223u; ids[t] = (int32_t) (z >> 8) % m.c.V; }
            ids[0] = 2;
            for (int t = std::max(0, bench_t - 65); t < bench_t - 1; ++t) lab[t] = ids[t + 1];
            for (int r = 0; r < reps; ++r) {
                tr.tm = {};
                const auto a = std::chrono::steady_clock::now();
                const double l = tr.step(ids, lab);
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
                printf("BENCH T %d: train step %.3f s (embed+PLE %.3f, layers %.3f, head %.3f, backward %.3f) = %.0f tokens/s, loss %.4f, VRAM %.0f MiB\n",
                       bench_t, el, tr.tm.embed, tr.tm.fwd, tr.tm.head, tr.tm.bwd, bench_t / el, l, tr.vram_used() / 1048576.0);
            }
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
