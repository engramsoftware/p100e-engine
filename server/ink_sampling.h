// p100e-ink-server: common_sampler_sample() on a host logit row (server/ink_sampling.cpp)
#pragma once

#include "llama.h"

struct common_sampler;

// the token common_sampler_sample() would pick if the context's logits were these n_vocab values; the caller then
// calls common_sampler_accept(gsmpl, id, true) as llama-server does
llama_token ink_sampler_sample(struct common_sampler * gsmpl, const float * logits, int n_vocab);
