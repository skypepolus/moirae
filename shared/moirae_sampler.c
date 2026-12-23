#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

#include "moirae_sampler.h"

/* Tokens more than this many nats below the best one are dropped before
 * sorting; their combined probability is below 2e-8 for any vocabulary here. */
#define LOGIT_WINDOW 30.0f
#define MAX_CANDIDATES 262144

typedef struct { float logit; uint32_t token; } Candidate;
static Candidate candidates[MAX_CANDIDATES];
static uint8_t penalized[MAX_CANDIDATES];  /* tokens in the history, during one pick */

uint64_t moirae_sampler_fresh_seed(void) {
    return ((uint64_t)time(NULL) << 20) ^ (uint64_t)getpid() ^ (uint64_t)clock();
}

void moirae_sampler_init(MoiraeSampler *s, float temperature, float top_p, uint32_t top_k,
                         uint64_t seed, const char *tag) {
    *s = (MoiraeSampler){.temperature = temperature, .top_p = top_p, .top_k = top_k, .state = seed};
    printf("%s Sampling: temperature %.3g, top-k %u, top-p %.3g, seed %llu.\n", tag,
           temperature, top_k, top_p, (unsigned long long)seed);
}

/* splitmix64; returns a double in [0, 1). */
static double next_uniform(MoiraeSampler *s) {
    uint64_t z = (s->state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static int by_logit(const void *a, const void *b) {
    const Candidate *x = a, *y = b;
    if (x->logit != y->logit) return x->logit > y->logit ? -1 : 1;
    return x->token < y->token ? -1 : x->token > y->token;
}

static inline float logit_of(const _Float16 *values, uint32_t i, float penalty) {
    float v = (float)values[i];
    if (penalized[i]) v = v > 0.0f ? v / penalty : v * penalty;
    return v;
}

uint32_t moirae_sampler_pick(MoiraeSampler *s, const uint16_t *logits, uint32_t count) {
    return moirae_sampler_pick_penalized(s, logits, count, NULL, 0);
}

static uint32_t pick(MoiraeSampler *s, const _Float16 *values, uint32_t count, float penalty);

uint32_t moirae_sampler_pick_penalized(MoiraeSampler *s, const uint16_t *logits, uint32_t count,
                                       const uint32_t *history, uint64_t history_count) {
    float penalty = s->repetition_penalty;
    int active = history && penalty > 0.0f && penalty != 1.0f && count <= MAX_CANDIDATES;
    if (active) for (uint64_t i = 0; i < history_count; ++i) if (history[i] < count) penalized[history[i]] = 1;
    uint32_t token = pick(s, (const _Float16 *)logits, count, penalty);
    if (active) for (uint64_t i = 0; i < history_count; ++i) if (history[i] < count) penalized[history[i]] = 0;
    return token;
}

static uint32_t pick(MoiraeSampler *s, const _Float16 *values, uint32_t count, float penalty) {
    float best = -INFINITY;
    uint32_t best_token = 0;
    uint32_t n = 0;
    if (s->temperature > 0.0f &&
        s->top_k && s->top_k < MAX_CANDIDATES) {
        /* The sorted top-k list also identifies the maximum. Pruning below the
         * logit window after the scan preserves the old candidate set without
         * a second pass over a 200K-token vocabulary. */
        for (uint32_t i = 0; i < count; ++i) {
            Candidate candidate = {logit_of(values, i, penalty), i};
            if (n == s->top_k &&
                by_logit(&candidate, &candidates[n - 1]) >= 0) continue;
            uint32_t at = n < s->top_k ? n++ : n - 1;
            for (; at > 0 && by_logit(
                    &candidate, &candidates[at - 1]) < 0; --at)
                candidates[at] = candidates[at - 1];
            candidates[at] = candidate;
        }
        if (!n) return 0;
        best = candidates[0].logit;
        best_token = candidates[0].token;
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            float value = logit_of(values, i, penalty);
            if (value > best) {
                best = value;
                best_token = i;
            }
        }
    }
    if (!(s->temperature > 0.0f) || !isfinite(best)) return best_token;

    float floor_logit = best - LOGIT_WINDOW * s->temperature;
    if (s->top_k && s->top_k < MAX_CANDIDATES) {
        while (n && candidates[n - 1].logit < floor_logit) --n;
    } else {
        n = 0;
        for (uint32_t i = 0; i < count && n < MAX_CANDIDATES; ++i) {
            float v = logit_of(values, i, penalty);
            if (v >= floor_logit) candidates[n++] = (Candidate){v, i};
        }
        qsort(candidates, n, sizeof(Candidate), by_logit);
    }

    double total = 0.0;
    for (uint32_t i = 0; i < n; ++i) total += exp((double)(candidates[i].logit - best) / s->temperature);
    if (s->top_p < 1.0f) {
        double cumulative = 0.0, kept = 0.0;
        uint32_t keep = 0;
        while (keep < n) {
            double p = exp((double)(candidates[keep].logit - best) / s->temperature);
            kept += p; cumulative += p / total; ++keep;
            if (cumulative >= s->top_p) break;
        }
        n = keep; total = kept;
    }
    double target = next_uniform(s) * total, cumulative = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        cumulative += exp((double)(candidates[i].logit - best) / s->temperature);
        if (target < cumulative) return candidates[i].token;
    }
    return candidates[n - 1].token;
}
