#include "rwkv7_metal.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

static uint32_t argmax_finite(const float *logits, uint32_t count) {
    uint32_t result = 0;
    assert(isfinite(logits[0]));
    for (uint32_t index = 1; index < count; ++index) {
        assert(isfinite(logits[index]));
        if (logits[index] > logits[result]) result = index;
    }
    return result;
}

int main(int argc, char **argv) {
    assert(argc >= 4);
    Rwkv7Metal *metal = rwkv7_metal_init(argv[1]);
    assert(metal);
    Rwkv7Model *model = rwkv7_model_open(metal, argv[2]);
    assert(model);
    Rwkv7ModelState *state = rwkv7_model_state_create(model);
    assert(state);
    const Rwkv7ModelConfig *config = rwkv7_model_config(model);
    float *logits = malloc((size_t)config->vocab_size * sizeof(float));
    assert(logits);
    const uint64_t prefill_start = mach_absolute_time();
    rwkv7_metal_reset_metrics(metal);
    for (int argument = 3; argument < argc; ++argument) {
        char *end = NULL;
        unsigned long token = strtoul(argv[argument], &end, 10);
        assert(end && *end == 0 && token <= UINT32_MAX);
        assert(rwkv7_model_step(
            model, state, (uint32_t)token, logits
        ) == 0);
    }
    const uint64_t prefill_stop = mach_absolute_time();
    /* Opening the model reserved every buffer; the first token allocates none. */
    assert(rwkv7_metal_metrics(metal).allocated_buffers == 0);
    mach_timebase_info_data_t timebase = {0};
    mach_timebase_info(&timebase);
    const double prefill_seconds =
        (double)(prefill_stop - prefill_start) *
        (double)timebase.numer / (double)timebase.denom / 1.0e9;
    uint32_t argmax = argmax_finite(logits, config->vocab_size);
    int expected_fp16 =
        strstr(argv[2], "q8_0") == NULL && strstr(argv[2], "-q8") == NULL;
    if (expected_fp16 && argc == 4 &&
        strtoul(argv[3], NULL, 10) == 33155) {
        assert(argmax == 45);
        assert(fabsf(logits[0] + 4.752658843f) <= 2.0e-3f);
        assert(fabsf(logits[45] - 2.046083927f) <= 2.0e-3f);
    }
    if (expected_fp16 && argc == 5 &&
        strtoul(argv[3], NULL, 10) == 33155 &&
        strtoul(argv[4], NULL, 10) == 40213) {
        assert(argmax == 45);
    }
    if (expected_fp16 && argc == 6 &&
        strtoul(argv[3], NULL, 10) == 33155 &&
        strtoul(argv[4], NULL, 10) == 40213 &&
        strtoul(argv[5], NULL, 10) == 45) {
        assert(argmax == 40213);
        assert(fabsf(logits[0] + 4.851285934f) <= 2.0e-3f);
        assert(fabsf(logits[45] + 11.568166733f) <= 2.0e-3f);
    }
    const uint32_t expected[] = {45, 40213, 363, 11, 6884, 261, 24242,
                                 57260};
    const int benchmark_generation =
        argc == 5 && strtoul(argv[3], NULL, 10) == 33155 &&
        strtoul(argv[4], NULL, 10) == 40213;
    const size_t generation_count =
        benchmark_generation ? sizeof(expected) / sizeof(expected[0]) : 0;
    uint32_t generated[sizeof(expected) / sizeof(expected[0])] = {0};
    rwkv7_metal_reset_metrics(metal);
    const uint64_t start = mach_absolute_time();
    for (size_t index = 0; index < generation_count; ++index) {
        generated[index] = argmax_finite(logits, config->vocab_size);
        assert(rwkv7_model_step(
            model, state, generated[index], logits
        ) == 0);
    }
    const uint64_t stop = mach_absolute_time();
    for (size_t index = 0; index < generation_count; ++index)
        assert(        generated[index] == expected[index]);
    Rwkv7MetalMetrics metrics = rwkv7_metal_metrics(metal);
    double seconds = (double)(stop - start) * (double)timebase.numer /
                     (double)timebase.denom / 1.0e9;
    const size_t state_bytes =
        (size_t)config->num_layers * config->hidden_size *
            sizeof(float) * 2 +
        (size_t)config->num_layers * config->num_heads *
            config->head_dim * config->head_dim * sizeof(float);
    if (benchmark_generation) {
        assert(metrics.dispatches == 2872);
        assert(metrics.command_buffers == 968);
        assert(metrics.allocated_buffers == 0);
    }
    printf(
        "{\"argmax\":%u,\"logit0\":%.9g,\"logit45\":%.9g,"
        "\"seen_tokens\":%llu,\"state_bytes\":%zu,"
        "\"generation_tokens\":%zu,\"generation_seconds\":%.6f,"
        "\"generation_tokens_per_second\":%.6f,"
        "\"prefill_seconds\":%.6f,"
        "\"prefill_tokens_per_second\":%.6f,"
        "\"dispatches\":%llu,\"command_buffers\":%llu,"
        "\"allocated_buffers\":%llu}\n",
        argmax, logits[0], logits[45], (unsigned long long)state->seen_tokens,
        state_bytes, generation_count, seconds,
        generation_count ? (double)generation_count / seconds : 0.0,
        prefill_seconds,
        (double)(argc - 3) / prefill_seconds,
        (unsigned long long)metrics.dispatches,
        (unsigned long long)metrics.command_buffers,
        (unsigned long long)metrics.allocated_buffers
    );
    free(logits);
    rwkv7_model_state_release(state);
    rwkv7_model_close(model);
    rwkv7_metal_release(metal);
    return 0;
}
