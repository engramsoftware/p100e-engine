// p100e-ink-server: llama.cpp b12600's common_sampler on a host logit row.
//
// common_sampler_sample() reads the logits from a llama_context, which this server does not have (the engine is
// ink_model). This file compiles b12600's common/sampling.cpp itself (so struct common_sampler is visible) and adds
// ink_sampler_sample(): the same steps as common_sampler_sample() (reasoning budget, sampler chain, grammar check and
// resample) with the candidates taken from a logit row. Because this object defines every symbol of sampling.cpp,
// the linker never pulls libllama-common's own sampling object (objects are resolved before archive members).
#include "sampling.cpp"

#include "ink_sampling.h"

llama_token ink_sampler_sample(struct common_sampler * gsmpl, const float * logits, int n_vocab) {
    auto & grmr    = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain   = gsmpl->chain;
    auto & cur     = gsmpl->cur;
    auto & cur_p   = gsmpl->cur_p;

    auto set_logits = [&]() {
        cur.resize(n_vocab);
        for (llama_token t = 0; t < n_vocab; t++) cur[t] = llama_token_data{t, logits[t], 0.0f};
        cur_p = { cur.data(), cur.size(), -1, false };
    };

    set_logits();
    llama_sampler_apply(rbudget, &cur_p);
    llama_sampler_apply(chain, &cur_p);
    llama_token id = cur_p.data[cur_p.selected].id;
    if (!grammar_should_apply(gsmpl)) return id;

    {
        llama_token_data       single       = { id, 1.0f, 0.0f };
        llama_token_data_array single_array = { &single, 1, -1, false };
        llama_sampler_apply(grmr, &single_array);
        if (single_array.data[0].logit != -INFINITY) return id;
    }

    set_logits();
    llama_sampler_apply(rbudget, &cur_p);
    if (grammar_should_apply(gsmpl)) llama_sampler_apply(grmr, &cur_p);
    llama_sampler_apply(chain, &cur_p);
    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");
    return cur_p.data[cur_p.selected].id;
}
