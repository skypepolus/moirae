#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define MOIRAE_TEMPERATURE 0.6
#define MOIRAE_TOP_K 20
#define MOIRAE_SEED 5
#include "moirae_sampler.h"

#define N 1000
static uint16_t logits[N];

static void set(uint32_t token, float value) { _Float16 h = (_Float16)value; memcpy(&logits[token], &h, 2); }

static MoiraeSampler make(float temperature, uint32_t top_k, float top_p, uint64_t seed) {
    return (MoiraeSampler){.temperature = temperature, .top_p = top_p, .top_k = top_k, .state = seed};
}

static void frequencies(MoiraeSampler *s, double *out, int draws) {
    int counts[N] = {0};
    for (int i = 0; i < draws; ++i) ++counts[moirae_sampler_pick(s, logits, N)];
    for (int i = 0; i < N; ++i) out[i] = (double)counts[i] / draws;
}

int main(void) {
    static double f[N];
    for (uint32_t i = 0; i < N; ++i) set(i, -40.0f);
    /* Probabilities 0.5, 0.3, 0.2 at temperature 1. */
    set(7, logf(0.5f)); set(400, logf(0.3f)); set(999, logf(0.2f));

    MoiraeSampler s = make(0.0f, 0, 1.0f, 1);
    assert(moirae_sampler_pick(&s, logits, N) == 7);           /* greedy */
    s = make(1.0f, 1, 1.0f, 1);
    for (int i = 0; i < 100; ++i) assert(moirae_sampler_pick(&s, logits, N) == 7);  /* top-k 1 */

    s = make(1.0f, 0, 1.0f, 42);
    frequencies(&s, f, 200000);
    assert(fabs(f[7] - 0.5) < 0.01 && fabs(f[400] - 0.3) < 0.01 && fabs(f[999] - 0.2) < 0.01);

    s = make(1.0f, 2, 1.0f, 42);                                /* top-k 2: 0.625 / 0.375 */
    frequencies(&s, f, 200000);
    assert(f[999] == 0.0 && fabs(f[7] - 0.625) < 0.01 && fabs(f[400] - 0.375) < 0.01);

    s = make(1.0f, 0, 0.6f, 42);                                /* top-p 0.6 keeps two tokens */
    frequencies(&s, f, 200000);
    assert(f[999] == 0.0 && fabs(f[7] - 0.625) < 0.01 && fabs(f[400] - 0.375) < 0.01);
    s = make(1.0f, 0, 0.45f, 42);                               /* top-p 0.45 keeps one */
    frequencies(&s, f, 1000);
    assert(f[7] == 1.0);

    s = make(0.5f, 0, 1.0f, 42);                                /* temperature 0.5 squares odds */
    frequencies(&s, f, 200000);
    assert(fabs(f[7] - 0.25 / 0.38) < 0.01 && fabs(f[400] - 0.09 / 0.38) < 0.01);

    MoiraeSampler a = make(0.8f, 20, 0.95f, 1234), b = make(0.8f, 20, 0.95f, 1234), c = make(0.8f, 20, 0.95f, 99);
    int differs = 0;
    for (int i = 0; i < 200; ++i) {
        uint32_t x = moirae_sampler_pick(&a, logits, N);
        assert(x == moirae_sampler_pick(&b, logits, N));       /* same seed, same stream */
        differs |= x != moirae_sampler_pick(&c, logits, N);
    }
    assert(differs);

    /* Repetition penalty 2 on token 7: its negative logit doubles, 0.5 -> 0.25 before renormalizing. */
    const uint32_t history[] = {7, 7, 5000};                    /* IDs beyond the vocabulary are ignored */
    int counts[N] = {0};
    s = make(1.0f, 0, 1.0f, 42); s.repetition_penalty = 2.0f;
    for (int i = 0; i < 200000; ++i) ++counts[moirae_sampler_pick_penalized(&s, logits, N, history, 3)];
    assert(fabs(counts[7] / 200000.0 - 0.25 / 0.75) < 0.01 && fabs(counts[400] / 200000.0 - 0.3 / 0.75) < 0.01);
    /* A positive logit is divided instead: 2 and 1 become equal. */
    set(7, 2.0f); set(400, 1.0f); set(999, -40.0f);
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < 200000; ++i) ++counts[moirae_sampler_pick_penalized(&s, logits, N, history, 3)];
    assert(fabs(counts[7] / 200000.0 - 0.5) < 0.01);
    /* No history, no penalty, and nothing is left over from the previous picks. */
    frequencies(&s, f, 200000);
    assert(fabs(f[7] - 0.731) < 0.01);

    /* The compiled-in settings reach the sampler; top-p is off unless defined. */
    moirae_sampler_start(&s, "[test]");
    assert(MOIRAE_SAMPLING && s.temperature == 0.6f && s.top_k == 20 && s.top_p == 1.0f && s.state == 5 &&
           s.repetition_penalty == 1.0f);
    printf("test_sampler: passed\n");
    return 0;
}
