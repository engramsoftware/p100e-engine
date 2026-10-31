// p100e-ink-server: llama-server (b12600) compatible HTTP server for Inkling 2 Mini on the p100e engine (ink_model).
//
// The text layer is llama.cpp b12600's own code, compiled into this binary from source (cmake/ink_server.cmake):
//   - libllama loaded vocab-only (tokenizer + GGUF metadata; CPU-only ggml, no CUDA context)
//   - oaicompat_chat_params_parse (server-common.cpp): OpenAI body -> chat template (common_chat_session, the
//     Inkling format + PEG parser), images -> files + media markers, tools, thinking switches
//   - server_schema::eval_llama_cmpl_schema: sampling / stop / n_predict fields, exactly as llama-server reads them
//   - task_result_state + server_task_result_cmpl_partial / _final: tool-call / reasoning parsing, stream deltas,
//     usage, timings
//   - server_http_context (server-http.cpp): cpp-httplib, threads, API keys, 503 while loading
//   - common_sampler (server/ink_sampling.cpp: the same steps on a host logit row)
// What this file adds is the llama-server slot loop for ONE sequence on server/ink_engine.h: prompt tokenization
// (as process_mtmd_prompt / tokenize_input_prompts), the prompt cache (ink_engine::prepare), sampling, stop strings
// (process_token), partial / final results. One request runs at a time (the others wait in a FIFO).
//
// Endpoints: /health /v1/health /props /models /v1/models /chat/completions /v1/chat/completions /apply-template
// /tokenize /detokenize. Any requested "model" is accepted (llama-server's single-model behaviour); responses carry
// the server's name (the first of the sorted --alias set, as llama-server).
//
// Extra flags (removed before llama.cpp's own argument parser sees the rest):
//   --ink-gpus N (2)  --ink-vision-device N (1)  --ink-expert-host -1|0|1 (-1)  --ink-image-max-tokens N (4096)
//   --ink-print-ids (log every prompt's token ids; debug only)
//   --ink-mtp <mtp.safetensors> (off by default)  --ink-mtp-k N (3; 0 = auto per step)  --ink-mtp-pmin P (0.7; 0 = off;
//     verify drafts only up to the first with draft top-token probability < P)  --ink-mtp-device N (-1: GPU 1 with 2 GPUs):
//     MTP speculative decoding (src/ink_spec.h). Same tokens as without it at any temperature (each token is sampled
//     from the target's own row; drafts only decide how many rows are computed ahead). A request body field
//     "ink_mtp": false turns it off for that request.
#include "arg.h"
#include "common.h"
#include "chat.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "build-info.h"

#include "server-common.h"
#include "server-http.h"
#include "server-task.h"
#include "server-schema.h"

#include "ink_engine.h"
#include "ink_sampling.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct ink_opts {
    int gpus = 2, vision_device = 1, expert_host = -1, image_max_tokens = 4096;
    bool print_ids = false;
    std::string mtp_path;
    int mtp_k = 3, mtp_device = -1;
    float mtp_pmin = 0.7f;   // measured best
};

// one request: built on the HTTP thread, run on the worker, results back through `q`
struct job {
    int id = 0;
    std::vector<std::string> text;        // prompt text between media markers (text.size() == files.size() + 1)
    std::vector<raw_buffer> files;        // images, in marker order
    task_params params;
    std::string gen_prompt;               // the template's generation prompt (snapshot point)
    bool mtp = true;                      // body "ink_mtp" (MTP speculative decoding when the server has it)
    std::string prompt_str;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<server_task_result_ptr> q;
    std::atomic<bool> cancel{false};

    void send(server_task_result_ptr r) {
        { std::lock_guard<std::mutex> lk(mu); q.push_back(std::move(r)); }
        cv.notify_all();
    }
    // wait up to timeout_ms (< 0: forever); null on timeout
    server_task_result_ptr recv(int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu);
        if (timeout_ms < 0) cv.wait(lk, [&] { return !q.empty(); });
        else if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q.empty(); })) return nullptr;
        auto r = std::move(q.front());
        q.pop_front();
        return r;
    }
};

struct ink_srv {
    common_params params;
    ink_opts io;
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    server_chat_params chat_params;
    json chat_template_caps;
    std::string model_name;
    std::vector<llama_logit_bias> logit_bias_eog;
    std::unique_ptr<p100e::ink_engine> eng;
    int n_ctx = 0;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<job>> jobs;
    std::atomic<bool> stop{false};
    std::atomic<int> next_id{1};
};

ink_srv * g_srv = nullptr;
std::function<void(int)> g_shutdown;

void on_signal(int sig) {
    static std::atomic<bool> again{false};
    if (again.exchange(true)) {
        fprintf(stderr, "received second interrupt, terminating immediately.\n");
        exit(1);
    }
    if (g_shutdown) g_shutdown(sig);
}

uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h & ~(1ull << 63);
}

std::unique_ptr<server_http_res> json_res(const json & j, int status = 200) {
    auto r = std::make_unique<server_http_res>();
    r->status = status;
    r->data = safe_json_to_str(j);
    return r;
}

std::unique_ptr<server_http_res> error_res(const std::string & msg, error_type t) {
    json e = format_error_response(msg, t);
    return json_res({{"error", e}}, json_value(e, "code", 500));
}

// ---------------------------------------------------------------------------------------------------------------------
// worker: llama-server's slot loop for one sequence

struct gen_state {
    common_chat_input generated;
    size_t n_sent_text = 0;
    bool has_next_token = true, has_new_line = false, truncated = false;
    stop_type stop = STOP_TYPE_NONE;
    std::string stopping_word;
    server_slot_stats stats;
};

// server_slot::find_stopping_strings
size_t find_stop(gen_state & g, const task_params & tp, const std::string & text, size_t last_token_size, bool is_full_stop) {
    size_t stop_pos = std::string::npos;
    for (const std::string & word : tp.antiprompt) {
        if (word.empty()) continue;
        size_t pos;
        if (is_full_stop) {
            const size_t tmp = word.size() + last_token_size;
            const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
            pos = text.find(word, from_pos);
        } else {
            pos = string_find_partial_stop(text, word);
        }
        if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
            if (is_full_stop) {
                g.stop = STOP_TYPE_WORD;
                g.stopping_word = word;
                g.has_next_token = false;
            }
            stop_pos = pos;
        }
    }
    return stop_pos;
}

void fill_partial(server_task_result_cmpl_partial & r, const job & j, const gen_state & g, int n_prompt) {
    r.id = j.id;
    r.index = 0;
    r.n_decoded = (int32_t) g.stats.n_gen;
    r.n_prompt_tokens = n_prompt;
    r.n_prompt_tokens_cache = (int32_t) g.stats.n_prompt_cached;
    r.post_sampling_probs = j.params.post_sampling_probs;
    r.verbose = j.params.verbose;
    r.res_type = j.params.res_type;
    r.oaicompat_model = j.params.oaicompat_model;
    r.oaicompat_cmpl_id = j.params.oaicompat_cmpl_id;
}

void send_error(job & j, const std::string & msg, error_type t, int n_prompt = 0, int n_ctx = 0) {
    LOG_ERR("task %d: error: %s\n", j.id, msg.c_str());
    auto r = std::make_unique<server_task_result_error>();
    r->id = j.id;
    r->err_type = t;
    r->err_msg = msg;
    r->n_prompt_tokens = n_prompt;
    r->n_ctx = n_ctx;
    j.send(std::move(r));
}

void run_job(ink_srv & S, job & j) {
    const task_params & tp = j.params;
    gen_state g;
    g.stats.update_prompt_start();

    // tokenize as llama-server: text-only prompts through tokenize_input_prompts (add_special, parse_special), image
    // prompts through mtmd_tokenize (text chunks parse_special; each image = img_beg text "<|content_image|>" + rows)
    std::vector<p100e::ink_piece> pieces;
    std::vector<llama_token> prompt_tokens;   // LLAMA_TOKEN_NULL for image rows
    try {
        for (size_t i = 0; i < j.text.size(); i++) {
            if (!j.text[i].empty() || (i == 0 && llama_vocab_get_add_bos(S.vocab))) {
                p100e::ink_piece pc;
                pc.tokens = common_tokenize(S.vocab, j.text[i], i == 0, true);
                if (!pc.tokens.empty()) pieces.push_back(std::move(pc));
            }
            if (i < j.files.size()) {
                p100e::ink_piece beg;
                beg.tokens = common_tokenize(S.vocab, "<|content_image|>", false, true);
                pieces.push_back(std::move(beg));
                p100e::ink_piece img;
                int n_rows = 0; double ms = 0;
                img.embd = S.eng->encode_image(j.files[i].data(), j.files[i].size(), n_rows, ms);
                img.key = fnv1a(j.files[i].data(), j.files[i].size());
                pieces.push_back(std::move(img));
            }
        }
    } catch (const std::exception & e) {
        send_error(j, e.what(), ERROR_TYPE_INVALID_REQUEST);
        return;
    }
    for (const auto & pc : pieces) {
        if (pc.embd) prompt_tokens.insert(prompt_tokens.end(), (size_t) pc.n_rows(), LLAMA_TOKEN_NULL);
        else prompt_tokens.insert(prompt_tokens.end(), pc.tokens.begin(), pc.tokens.end());
    }
    const std::vector<uint64_t> keys = p100e::ink_engine::row_keys(pieces);
    const int n_prompt = (int) keys.size();
    if (S.io.print_ids) {
        std::string s;
        for (llama_token t : prompt_tokens) { if (!s.empty()) s += ","; s += std::to_string(t); }
        LOG_INF("task %d: prompt ids (%d): %s\n", j.id, n_prompt, s.c_str());
    }
    if (n_prompt == 0) { send_error(j, "empty prompt", ERROR_TYPE_INVALID_REQUEST); return; }
    if (n_prompt >= S.n_ctx) {
        send_error(j, "the request exceeds the available context size, try increasing it", ERROR_TYPE_EXCEED_CONTEXT_SIZE,
                   n_prompt, S.n_ctx);
        return;
    }

    // snapshot point: the start of the generation prompt (the end of the last message), when the prompt ends with it
    int snap_at = n_prompt;
    {
        const std::vector<llama_token> gp = common_tokenize(S.vocab, j.gen_prompt, false, true);
        if (!gp.empty() && gp.size() < prompt_tokens.size() &&
            std::equal(gp.begin(), gp.end(), prompt_tokens.end() - (long) gp.size()))
            snap_at = n_prompt - (int) gp.size();
    }

    // system checkpoint point: the first user message's start (the end of the system messages + tools), so a new chat
    // with the same system prompt reuses it (an agent client: ~22K rows shared by every chat)
    int sys_at = -1;
    {
        static const std::vector<llama_token> mu = common_tokenize(S.vocab, "<|message_user|>", false, true);
        if (mu.size() == 1) {
            auto it = std::find(prompt_tokens.begin(), prompt_tokens.end(), mu[0]);
            if (it != prompt_tokens.end() && it - prompt_tokens.begin() >= 512) sys_at = (int) (it - prompt_tokens.begin());
        }
    }

    // sampler: build BEFORE GPU prefill so bad grammars / sampling params fail fast (HTTP 400, 0 wasted GPU work)
    common_params_sampling sparams = tp.sampling;
    common_sampler * smpl = nullptr;
    try {
        smpl = common_sampler_init(S.model, sparams);
    } catch (const std::exception & e) {
        send_error(j, std::string("failed to create the sampler: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
        return;
    }
    if (!smpl) { send_error(j, "failed to create the sampler (bad sampling parameters or grammar)", ERROR_TYPE_INVALID_REQUEST); return; }
    std::unique_ptr<common_sampler, decltype(&common_sampler_free)> smpl_guard(smpl, common_sampler_free);

    if (tp.stream) {   // signal the HTTP layer to send the headers (llama-server: is_begin)
        auto r = std::make_unique<server_task_result_cmpl_partial>();
        fill_partial(*r, j, g, n_prompt);
        r->is_begin = true;
        j.send(std::move(r));
    }

    // prompt: cached prefix + the rest
    int n_cached = 0;
    try {
        S.eng->set_mtp(j.mtp);
        n_cached = S.eng->prepare(keys);
        g.stats.n_prompt_cached = (uint64_t) n_cached;
        LOG_INF("task %d: prompt %d rows, %d cached, %d to prefill (snapshot at %d)\n", j.id, n_prompt, n_cached,
                n_prompt - n_cached, snap_at);
        if (n_cached < n_prompt) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = S.eng->feed(pieces, keys, n_cached, snap_at, [&](int) { return !j.cancel.load() && !S.stop.load(); },
                                        sys_at);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            LOG_INF("task %d: prefill %d rows in %.2f s (%.1f t/s)%s\n", j.id, n_prompt - n_cached, s,
                    (n_prompt - n_cached) / std::max(s, 1e-9), ok ? "" : ", cancelled");
            if (!ok) return;
        }
    } catch (const std::exception & e) {
        send_error(j, std::string("prompt processing failed: ") + e.what(), ERROR_TYPE_SERVER);
        return;
    }
    g.stats.n_prompt_processed = (uint64_t) (n_prompt - n_cached);

    // feed only the active penalty / DRY tail window of prompt tokens (0 when both are off: bit-identical)
    {
        int tail = 0;
        const bool has_pen = (sparams.penalty_repeat != 1.0f || sparams.penalty_freq != 0.0f || sparams.penalty_present != 0.0f) &&
                             sparams.penalty_last_n != 0;
        const bool has_dry = sparams.dry_multiplier != 0.0f && sparams.dry_penalty_last_n != 0;
        if (has_pen) tail = std::max(tail, sparams.penalty_last_n < 0 ? S.n_ctx : sparams.penalty_last_n);
        if (has_dry) tail = std::max(tail, sparams.dry_penalty_last_n < 0 ? S.n_ctx : sparams.dry_penalty_last_n);
        if (tail > 0) {
            size_t start = prompt_tokens.size();
            int seen = 0;
            while (start > 0 && seen < tail) {
                --start;
                if (prompt_tokens[start] != LLAMA_TOKEN_NULL) ++seen;
            }
            for (size_t i = start; i < prompt_tokens.size(); ++i)
                if (prompt_tokens[i] != LLAMA_TOKEN_NULL) common_sampler_accept(smpl, prompt_tokens[i], false);
        }
    }

    const int n_vocab = S.eng->n_vocab();
    const p100e::ink_engine_stats st0 = S.eng->stats();
    const int32_t n_predict = tp.n_predict != -1 ? tp.n_predict : S.params.n_predict;
    std::vector<llama_token> gen_tokens;
    try {
        while (true) {
            const std::vector<float> & L = S.eng->last_logits();
            if ((int) L.size() < n_vocab) throw std::runtime_error("engine returned no logits");
            const llama_token id = ink_sampler_sample(smpl, L.data(), n_vocab);
            common_sampler_accept(smpl, id, true);
            g.stats.n_gen += 1;
            if (g.stats.n_gen == 1) g.stats.update_prompt_last();
            g.stats.update_gen_last();
            gen_tokens.push_back(id);

            const bool special = S.params.special ||
                                 tp.sampling.preserved_tokens.find(id) != tp.sampling.preserved_tokens.end();
            completion_token_output res;
            res.tok = id;
            res.prob = 1.0f;
            res.text_to_send = common_token_to_piece(S.vocab, id, special);

            // server_context_impl::process_token
            const std::string token_str = res.text_to_send;
            g.generated.append(token_str, id);
            g.has_next_token = true;
            const bool incomplete = validate_utf8(g.generated.text) < g.generated.text.size();
            if (!incomplete) {
                size_t pos = std::min(g.n_sent_text, g.generated.text.size());
                const std::string str_test = g.generated.text.substr(pos);
                bool send_text = true;
                size_t stop_pos = find_stop(g, tp, str_test, token_str.size(), true);
                if (stop_pos != std::string::npos) {
                    g.generated.truncate(pos + stop_pos);
                    pos = std::min(g.n_sent_text, g.generated.text.size());
                } else if (g.has_next_token && !llama_vocab_is_eog(S.vocab, id)) {
                    stop_pos = find_stop(g, tp, str_test, token_str.size(), false);
                    send_text = stop_pos == std::string::npos;
                }
                if (send_text) {
                    res.text_to_send = g.generated.text.substr(pos, std::string::npos);
                    g.n_sent_text += res.text_to_send.size();
                } else {
                    res.text_to_send = "";
                }
                if (tp.stream) {   // send_partial_response, before the limit / EOG checks (as upstream process_token)
                    auto r = std::make_unique<server_task_result_cmpl_partial>();
                    fill_partial(*r, j, g, n_prompt);
                    r->content = g.generated.substr(g.n_sent_text - res.text_to_send.size(), res.text_to_send.size());
                    r->tokens.assign(1, id);
                    if (g.stop != STOP_TYPE_NONE || tp.timings_per_token) r->stats = g.stats;
                    j.send(std::move(r));
                }
            }
            if (incomplete) g.has_next_token = true;
            if (S.eng->stats().n_fed + 1 >= S.n_ctx) {   // no context shift
                g.truncated = true;
                g.stop = STOP_TYPE_LIMIT;
                g.has_next_token = false;
            }
            if (g.stats.n_gen > 0 && g.has_next_token && n_predict != -1 && (int64_t) g.stats.n_gen >= n_predict) {
                g.stop = STOP_TYPE_LIMIT;
                g.has_next_token = false;
            }
            if (res.text_to_send.find('\n') != std::string::npos) g.has_new_line = true;
            if (llama_vocab_is_eog(S.vocab, id)) {
                g.stop = STOP_TYPE_EOS;
                g.has_next_token = false;
            }
            if (!g.has_next_token) break;
            if (j.cancel.load() || S.stop.load()) return;
            S.eng->decode(id);
        }
    } catch (const std::exception & e) {
        send_error(j, std::string("generation failed: ") + e.what(), ERROR_TYPE_SERVER);
        return;
    }
    smpl_guard.reset();

    const double t_p = g.stats.t_prompt_ms(), t_g = g.stats.t_gen_ms();
    LOG_INF("task %d: done, prompt %d (%d cached) %.0f ms, gen %d tokens %.0f ms (%.1f t/s), stop %d\n", j.id, n_prompt,
            n_cached, t_p, (int) g.stats.n_gen, t_g, g.stats.n_gen_tps(), (int) g.stop);
    if (S.eng->has_mtp() && j.mtp) {
        const p100e::ink_engine_stats st1 = S.eng->stats();
        const long dr = st1.mtp_drafted - st0.mtp_drafted, ac = st1.mtp_accepted - st0.mtp_accepted;
        std::string dep;
        for (int d = 1; d < 8; d++) {
            const long tr = st1.mtp_tried[d] - st0.mtp_tried[d], ht = st1.mtp_hit[d] - st0.mtp_hit[d];
            if (tr) dep += " " + std::to_string(d) + ":" + std::to_string(ht) + "/" + std::to_string(tr);
        }
        LOG_INF("task %d: mtp %ld verify steps, %ld drafted, %ld accepted (%.2f), depth%s\n", j.id,
                st1.mtp_steps - st0.mtp_steps, dr, ac, dr ? (double) ac / dr : 0.0, dep.c_str());
    }
    if (S.io.print_ids) {
        std::string s;
        for (llama_token t : gen_tokens) { if (!s.empty()) s += ","; s += std::to_string(t); }
        LOG_INF("task %d: generated ids: %s\n", j.id, s.c_str());
    }

    // server_context_impl::send_final_response
    auto r = std::make_unique<server_task_result_cmpl_final>();
    r->id = j.id;
    r->id_slot = 0;
    r->index = 0;
    if (tp.stream) {
        r->content = {};
        r->tokens = llama_tokens{};
    } else {
        r->content = std::move(g.generated);
        r->tokens = tp.return_tokens ? gen_tokens : llama_tokens{};
    }
    r->stats = g.stats;
    r->prompt = j.prompt_str;
    r->response_fields = tp.response_fields;
    r->truncated = g.truncated;
    r->n_decoded = (int32_t) g.stats.n_gen;
    r->n_prompt_tokens = n_prompt;
    r->n_prompt_tokens_cache = (int32_t) g.stats.n_prompt_cached;
    r->n_tokens_cached = (int32_t) S.eng->stats().n_fed;
    r->has_new_line = g.has_new_line;
    r->stopping_word = g.stopping_word;
    r->stop = g.stop;
    r->post_sampling_probs = tp.post_sampling_probs;
    r->verbose = tp.verbose;
    r->stream = tp.stream;
    r->include_usage = tp.include_usage;
    r->res_type = tp.res_type;
    r->oaicompat_model = tp.oaicompat_model;
    r->oaicompat_cmpl_id = tp.oaicompat_cmpl_id;
    r->generation_params = tp;
    j.send(std::move(r));
}

void worker_loop(ink_srv & S) {
    while (true) {
        std::shared_ptr<job> j;
        {
            std::unique_lock<std::mutex> lk(S.mu);
            S.cv.wait(lk, [&] { return S.stop.load() || !S.jobs.empty(); });
            if (S.stop.load()) {   // answer the queued requests so their HTTP threads end
                for (auto & q : S.jobs) send_error(*q, "the server is shutting down", ERROR_TYPE_UNAVAILABLE);
                S.jobs.clear();
                return;
            }
            j = S.jobs.front();
            S.jobs.pop_front();
        }
        if (j->cancel.load()) continue;
        try {
            run_job(S, *j);
        } catch (const std::exception & e) {
            send_error(*j, e.what(), ERROR_TYPE_SERVER);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// HTTP handlers

// a response that cancels its job when the client goes away
struct job_res : server_http_res {
    std::shared_ptr<job> j;
    std::shared_ptr<task_result_state> state;
    std::function<bool()> should_stop;
    bool done = false;
    ~job_res() override { if (j) j->cancel = true; }
};

// token text for /props; LLAMA_TOKEN_NULL (-1, e.g. Inkling has no BOS) gives "" instead of an out-of-range throw
static std::string tok_piece_or_empty(const llama_vocab * v, llama_token t) {
    return (t < 0 || t >= llama_vocab_n_tokens(v)) ? std::string() : common_token_to_piece(v, t, true);
}

json props_json(ink_srv & S) {
    task_params tparams;
    tparams.sampling = S.params.sampling;
    json p = {
        {"default_generation_settings", {{"params", tparams.to_json(true)}, {"n_ctx", S.n_ctx}}},
        {"total_slots", 1},
        {"model_alias", S.model_name},
        {"model_path", S.params.model.path},
        {"modalities", {{"vision", S.chat_params.allow_image}, {"video", false}, {"audio", false}}},
        {"media_marker", get_media_marker()},
        {"endpoint_slots", false},
        {"endpoint_props", false},
        {"endpoint_metrics", false},
        {"chat_template", common_chat_templates_source(S.chat_params.tmpls.get(), "")},
        {"chat_template_caps", S.chat_template_caps},
        {"bos_token", tok_piece_or_empty(S.vocab, llama_vocab_bos(S.vocab))},   // Inkling has no BOS (-1)
        {"eos_token", tok_piece_or_empty(S.vocab, llama_vocab_eos(S.vocab))},
        {"build_info", std::string("p100e-ink-server (llama.cpp ") + llama_build_info() + ")"},
        {"is_sleeping", false},
    };
    return p;
}

json model_info(ink_srv & S) {
    return {
        {"id", S.model_name},
        {"aliases", S.params.model_alias},
        {"object", "model"},
        {"created", std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta", {{"n_vocab", llama_vocab_n_tokens(S.vocab)}, {"n_ctx", S.n_ctx}, {"n_ctx_train", llama_model_n_ctx_train(S.model)},
                  {"n_embd", llama_model_n_embd(S.model)}}},
    };
}

// Inkling's template has no thinking on/off switch (it ignores enable_thinking; it only has reasoning_effort, and even
// "none" still thinks). "No thinking" = start the answer for the model: an assistant prefill of " " renders
// <|message_model|><|content_text|> after the prompt, so the model writes the answer text directly (tested
//: 0 thinking chars). Triggered by chat_template_kwargs.enable_thinking == false, or reasoning_effort
// "none" / 0 (top level or in chat_template_kwargs). A request whose last message is already an assistant prefill
// is left alone. Off switch: INK_NO_THINK_PREFILL=0 (then only the effort level is passed).
static void apply_no_think(json & body) {
    json & kw = body["chat_template_kwargs"];
    if (!kw.is_object()) kw = json::object();
    auto is_none = [](const json & v) {
        return (v.is_string() && (v.get<std::string>() == "none" || v.get<std::string>() == "0")) ||
               (v.is_number() && v.get<double>() <= 0.0);
    };
    bool off = (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean() && !kw["enable_thinking"].get<bool>());
    if (body.contains("reasoning_effort") && is_none(body["reasoning_effort"])) off = true;
    if (kw.contains("reasoning_effort") && is_none(kw["reasoning_effort"])) off = true;
    if (body.contains("reasoning_effort") && !kw.contains("reasoning_effort")) kw["reasoning_effort"] = body["reasoning_effort"];
    if (!off) return;
    kw["reasoning_effort"] = "none";
    const char * e = getenv("INK_NO_THINK_PREFILL");
    if (e && std::string(e) == "0") return;
    // with tools offered or a structured response_format (json_schema / json_object), forcing a " " text prefill
    // would block tool calls or fail strict JSON grammar prefill: effort "none" only
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) return;
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const std::string rf_type = body["response_format"].value("type", "");
        if (!rf_type.empty() && rf_type != "text") return;
    }
    json & msgs = body["messages"];
    if (!msgs.is_array() || msgs.empty()) return;
    const json & last = msgs.back();
    if (last.is_object() && last.value("role", "") == "assistant") return;
    msgs.push_back({{"role", "assistant"}, {"content", " "}});
}

server_http_res_ptr handle_chat(ink_srv & S, const server_http_req & req) {
    json body = json::parse(req.body);
    apply_no_think(body);
    std::vector<raw_buffer> files;
    common_chat_session session;
    json data = oaicompat_chat_params_parse(S.vocab, body, S.chat_params, files, session);

    auto j = std::make_shared<job>();
    j->id = S.next_id++;
    j->params = server_schema::eval_llama_cmpl_schema(S.vocab, S.params, S.logit_bias_eog, data);
    // server_task::apply_chat_session (message spans are only used for llama-server's checkpoints)
    if (session.has_template()) {
        session.apply_sampling(j->params.sampling);
        j->params.chat_format = session.format();
        j->params.antiprompt.insert(j->params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
    }
    j->mtp = json_value(body, "ink_mtp", true);
    j->params.res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
    j->params.oaicompat_cmpl_id = gen_chatcmplid();
    j->params.oaicompat_model = S.model_name;
    if (j->params.n_cmpl > 1) return error_res("n > 1 is not supported by this server", ERROR_TYPE_NOT_SUPPORTED);
    j->gen_prompt = session.generation_prompt();
    j->prompt_str = data.at("prompt").get<std::string>();
    {
        const std::string marker = get_media_marker();
        const std::string & p = j->prompt_str;
        size_t a = 0;
        while (true) {
            const size_t m = p.find(marker, a);
            if (m == std::string::npos) { j->text.push_back(p.substr(a)); break; }
            j->text.push_back(p.substr(a, m - a));
            a = m + marker.size();
        }
        if (j->text.size() != files.size() + 1)
            return error_res("number of images does not match the media markers in the prompt", ERROR_TYPE_INVALID_REQUEST);
        if (!files.empty() && !S.eng->has_vision())
            return error_res("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
                             ERROR_TYPE_NOT_SUPPORTED);
        j->files = std::move(files);
    }
    const bool stream = j->params.stream;
    auto state = std::make_shared<task_result_state>(session);
    {
        std::lock_guard<std::mutex> lk(S.mu);
        S.jobs.push_back(j);
    }
    S.cv.notify_all();

    auto res = std::make_unique<job_res>();
    res->j = j;
    res->state = state;
    res->should_stop = req.should_stop;

    if (!stream) {
        while (true) {
            auto r = j->recv(1000);
            if (!r) {
                if (res->should_stop && res->should_stop()) { j->cancel = true; return res; }
                continue;
            }
            if (r->is_error()) {
                json e = r->to_json();
                res->status = json_value(e, "code", 500);
                res->data = safe_json_to_str({{"error", e}});
                res->j.reset();
                return res;
            }
            r->update(*state);
            if (r->is_stop()) {
                res->status = 200;
                res->data = safe_json_to_str(r->to_json());
                res->j.reset();
                return res;
            }
        }
    }

    // stream: the first result decides between an error response and the SSE stream
    server_task_result_ptr first;
    while (!first) {
        first = j->recv(1000);
        if (!first && res->should_stop && res->should_stop()) { j->cancel = true; return res; }
    }
    if (first->is_error()) {
        json e = first->to_json();
        res->status = json_value(e, "code", 500);
        res->data = safe_json_to_str({{"error", e}});
        res->j.reset();
        return res;
    }
    first->update(*state);
    json fj = first->to_json();
    res->data = fj.is_null() ? std::string() : format_oai_sse(fj);
    if (first->is_stop()) res->done = true;
    res->status = 200;
    res->content_type = "text/event-stream";
    const int ping_s = j->params.sse_ping_interval;
    job_res * rp = res.get();
    res->next = [rp, ping_s](std::string & out) -> bool {
        try {
            if (rp->should_stop && rp->should_stop()) { if (rp->j) rp->j->cancel = true; return false; }
            if (!rp->data.empty()) { out = std::move(rp->data); rp->data.clear(); return true; }
            if (rp->done) { out = "data: [DONE]\n\n"; return false; }
            const auto t0 = std::chrono::steady_clock::now();
            server_task_result_ptr r;
            while (!r) {
                r = rp->j->recv(250);
                if (r) break;
                if (rp->should_stop && rp->should_stop()) { rp->j->cancel = true; return false; }
                if (ping_s > 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(ping_s)) { out = ":\n\n"; return true; }
            }
            if (r->is_error()) {
                out = format_oai_sse(json{{"error", r->to_json()}});
                return false;
            }
            r->update(*rp->state);
            json rj = r->to_json();
            out = rj.is_null() ? std::string() : format_oai_sse(rj);
            if (r->is_stop()) rp->done = true;
            return true;
        } catch (const std::exception & e) {
            out = format_oai_sse(json{{"error", format_error_response(e.what(), ERROR_TYPE_SERVER)}});
            return false;
        }
    };
    return res;
}

server_http_context::handler_t wrap(std::function<server_http_res_ptr(const server_http_req &)> f) {
    return [f = std::move(f)](const server_http_req & req) -> server_http_res_ptr {
        try {
            return f(req);
        } catch (const std::invalid_argument & e) {
            return error_res(e.what(), ERROR_TYPE_INVALID_REQUEST);
        } catch (const common_json_error & e) {
            return error_res(e.what(), ERROR_TYPE_INVALID_REQUEST);
        } catch (const std::exception & e) {
            return error_res(e.what(), ERROR_TYPE_SERVER);
        } catch (...) {
            return error_res("unknown error", ERROR_TYPE_SERVER);
        }
    };
}

} // namespace

int main(int argc, char ** argv) {
    // our own flags first; the rest goes to llama.cpp's parser (LLAMA_EXAMPLE_SERVER)
    ink_opts io;
    std::vector<char *> rest{argv[0]};
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> int {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return atoi(argv[++i]);
        };
        if (a == "--ink-gpus") io.gpus = val();
        else if (a == "--ink-vision-device") io.vision_device = val();
        else if (a == "--ink-expert-host") io.expert_host = val();
        else if (a == "--ink-image-max-tokens") io.image_max_tokens = val();
        else if (a == "--ink-print-ids") io.print_ids = true;
        else if (a == "--ink-mtp") {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            io.mtp_path = argv[++i];
        }
        else if (a == "--ink-mtp-k") io.mtp_k = val();
        else if (a == "--ink-mtp-pmin") { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } io.mtp_pmin = (float) atof(argv[++i]); }
        else if (a == "--ink-mtp-device") io.mtp_device = val();
        else rest.push_back(argv[i]);
    }

    auto S = std::make_unique<ink_srv>();
    g_srv = S.get();
    S->io = io;
    common_params & params = S->params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SERVER)) return 1;
    common_init();
    llama_backend_init();

    S->n_ctx = params.n_ctx > 0 ? params.n_ctx : 65536;
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) params.model_alias.insert(model_name);
    S->model_name = params.model_alias.empty() ? std::string("inkling2-mini") : *params.model_alias.begin();

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        LOG_ERR("%s: failed to initialize the HTTP server\n", __func__);
        return 1;
    }

    ink_srv & s = *S;
    ctx_http.get("/health", wrap([](const server_http_req &) { return json_res({{"status", "ok"}}); }));
    ctx_http.get("/v1/health", wrap([](const server_http_req &) { return json_res({{"status", "ok"}}); }));
    ctx_http.get("/props", wrap([&s](const server_http_req &) { return json_res(props_json(s)); }));
    auto models = [&s](const server_http_req &) {
        json caps = json::array();
        caps.push_back("completion");
        if (s.chat_params.allow_image) caps.push_back("multimodal");
        json m = json::object();
        m["name"] = s.model_name;
        m["model"] = s.model_name;
        m["type"] = "model";
        m["capabilities"] = caps;
        json out = json::object();
        out["object"] = "list";
        out["data"] = json::array();
        out["data"].push_back(model_info(s));
        out["models"] = json::array();
        out["models"].push_back(m);
        return json_res(out);
    };
    ctx_http.get("/models", wrap(models));
    ctx_http.get("/v1/models", wrap(models));
    auto chat = [&s](const server_http_req & req) { return handle_chat(s, req); };
    ctx_http.post("/chat/completions", wrap(chat));
    ctx_http.post("/v1/chat/completions", wrap(chat));
    ctx_http.post("/apply-template", wrap([&s](const server_http_req & req) {
        std::vector<raw_buffer> files;
        common_chat_session session;
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(s.vocab, body, s.chat_params, files, session);
        return json_res({{"prompt", data.at("prompt")}});
    }));
    ctx_http.post("/tokenize", wrap([&s](const server_http_req & req) {
        const json body = json::parse(req.body);
        json out = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            out = tokenize_mixed(s.vocab, body.at("content"), add_special, parse_special);
        }
        return json_res({{"tokens", out}});
    }));
    ctx_http.post("/detokenize", wrap([&s](const server_http_req & req) {
        const json body = json::parse(req.body);
        std::string content;
        if (body.count("tokens") != 0) content = tokens_to_str(s.vocab, body.at("tokens").get<llama_tokens>());
        return json_res({{"content", content}});
    }));

    // listen first (503 while loading, as llama-server), then load
    if (!ctx_http.start()) {
        LOG_ERR("%s: exiting due to HTTP server error\n", __func__);
        return 1;
    }
    for (const auto & a : ctx_http.listening_addresses) LOG_INF("listening on %s\n", a.c_str());

    g_shutdown = [&](int) {
        S->stop = true;
        S->cv.notify_all();
    };
#if defined(_WIN32)
    signal(SIGINT, on_signal);
#else
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
#endif

    try {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        S->model = llama_model_load_from_file(params.model.path.c_str(), mp);
        if (!S->model) throw std::runtime_error("failed to load the tokenizer from " + params.model.path);
        S->vocab = llama_model_get_vocab(S->model);
        for (llama_token i = 0; i < llama_vocab_n_tokens(S->vocab); i++)
            if (llama_vocab_is_eog(S->vocab, i)) S->logit_bias_eog.push_back({i, -INFINITY});

        common_chat_templates_ptr tmpls = common_chat_templates_init(S->model, params.chat_template);
        const bool thinking = params.use_jinja && params.enable_reasoning != 0 &&
                              common_chat_templates_support_enable_thinking(tmpls.get());
        S->chat_params = {
            /* use_jinja            */ params.use_jinja,
            /* prefill_assistant    */ params.prefill_assistant,
            /* reasoning_format     */ params.reasoning_format,
            /* chat_template_kwargs */ params.default_template_kwargs,
            /* tmpls                */ std::move(tmpls),
            /* allow_image          */ !params.mmproj.path.empty(),
            /* allow_audio          */ false,
            /* allow_video          */ false,
            /* enable_thinking      */ thinking,
            /* reasoning_budget     */ params.sampling.reasoning_budget_tokens,
            /* reasoning_budget_msg */ params.sampling.reasoning_budget_message,
            /* media_path           */ params.media_path,
            /* media_allow_private  */ params.media_allow_private_urls,
            /* force_pure_content   */ params.force_pure_content_parser,
        };
        S->chat_template_caps = common_chat_templates_get_caps(S->chat_params.tmpls.get());

        p100e::ink_engine_params ep;
        ep.model_path = params.model.path;
        ep.mmproj_path = params.mmproj.path;
        ep.n_ctx = S->n_ctx;
        ep.n_ubatch = params.n_ubatch > 0 ? params.n_ubatch : 512;
        ep.n_gpu = io.gpus;
        ep.expert_host = io.expert_host;
        ep.vision_device = io.vision_device;
        ep.image_max_tokens = io.image_max_tokens;
        ep.mtp_path = io.mtp_path;
        ep.mtp_k = io.mtp_k;
        ep.mtp_pmin = io.mtp_pmin;
        ep.mtp_device = io.mtp_device;
        const auto t0 = std::chrono::steady_clock::now();
        S->eng = std::make_unique<p100e::ink_engine>(ep);
        if (S->eng->n_vocab() != llama_vocab_n_tokens(S->vocab))
            throw std::runtime_error("engine logits " + std::to_string(S->eng->n_vocab()) + " != tokenizer vocab " +
                                     std::to_string(llama_vocab_n_tokens(S->vocab)));
        LOG_INF("model loaded in %.1f s: %s, ctx %d, ubatch %d, %d GPU(s), vision %s, name '%s' (any requested model name is accepted)\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), params.model.path.c_str(),
                S->n_ctx, ep.n_ubatch, ep.n_gpu, S->eng->has_vision() ? "on" : "off", S->model_name.c_str());
    } catch (const std::exception & e) {
        LOG_ERR("load failed: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        return 1;
    }

    ctx_http.is_ready.store(true);
    worker_loop(*S);   // until SIGINT / SIGTERM

    LOG_INF("%s", "shutting down\n");
    ctx_http.stop();
    ctx_http.join();
    S->eng.reset();
    llama_model_free(S->model);
    llama_backend_free();
    return 0;
}
