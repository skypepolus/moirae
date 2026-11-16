#ifndef MOIRAE_SAMPLER_H
#define MOIRAE_SAMPLER_H

#include <stdint.h>
#include <stdio.h>

/*
 * Token sampling shared by the backends, configured at compile time. Each
 * engine defines its model's defaults with #ifndef before including this
 * header, so any of them can be overridden with -D:
 *
 *   MOIRAE_TEMPERATURE   0 = greedy GPU argmax, no sampling
 *   MOIRAE_TOP_P         in (0, 1], 1 = off
 *   MOIRAE_TOP_K         0 = off
 *   MOIRAE_REPETITION_PENALTY  1 = off; applied only when sampling, so greedy
 *                        builds keep matching the reference oracles
 *   MOIRAE_SEED          optional; undefined = new seed on every start
 */
typedef struct {
    float temperature;
    float top_p;
    uint32_t top_k;
    uint64_t state;
    float repetition_penalty;  /* 0 or 1 = off */
} MoiraeSampler;

void moirae_sampler_init(MoiraeSampler *sampler, float temperature, float top_p, uint32_t top_k,
                         uint64_t seed, const char *tag);
uint64_t moirae_sampler_fresh_seed(void);

/* Draws a token from FP16 logits: temperature, then top-k, then top-p (the
 * smallest set of most likely tokens whose probability reaches top_p). */
uint32_t moirae_sampler_pick(MoiraeSampler *sampler, const uint16_t *logits, uint32_t count);
/* The same after the sampler's repetition penalty: the logit of every token in
 * `history` (the context so far, prompt included) is divided by the penalty
 * if positive and multiplied by it otherwise, as in Hugging Face Transformers. */
uint32_t moirae_sampler_pick_penalized(MoiraeSampler *sampler, const uint16_t *logits, uint32_t count,
                                       const uint32_t *history, uint64_t history_count);

#ifdef MOIRAE_TEMPERATURE
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 1.0
#endif
#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K 0
#endif
#ifndef MOIRAE_REPETITION_PENALTY
#define MOIRAE_REPETITION_PENALTY 1.0
#endif
_Static_assert((MOIRAE_REPETITION_PENALTY) > 0, "MOIRAE_REPETITION_PENALTY must be > 0");
_Static_assert((MOIRAE_TEMPERATURE) >= 0, "MOIRAE_TEMPERATURE must be >= 0");
_Static_assert((MOIRAE_TOP_P) > 0 && (MOIRAE_TOP_P) <= 1, "MOIRAE_TOP_P must be in (0, 1]");
_Static_assert((MOIRAE_TOP_K) >= 0 && (MOIRAE_TOP_K) <= 0xFFFFFFFFll, "MOIRAE_TOP_K must fit in 32 bits");

/* A constant, so the compiler drops the sampling path from greedy builds. */
#define MOIRAE_SAMPLING ((MOIRAE_TEMPERATURE) > 0)

static inline void moirae_sampler_start(MoiraeSampler *sampler, const char *tag) {
#ifdef MOIRAE_SEED
    uint64_t seed = (uint64_t)(MOIRAE_SEED);
#else
    uint64_t seed = moirae_sampler_fresh_seed();
#endif
    moirae_sampler_init(sampler, (float)(MOIRAE_TEMPERATURE), (float)(MOIRAE_TOP_P),
                        (uint32_t)(MOIRAE_TOP_K), seed, tag);
    sampler->repetition_penalty = (float)(MOIRAE_REPETITION_PENALTY);
    if (sampler->repetition_penalty != 1.0f) printf("%s Repetition penalty: %.3g.\n", tag, sampler->repetition_penalty);
}
#endif

#endif
