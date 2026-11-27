/*
 * Measures RWKV-7 throughput: a prompt through batched prefill, then greedy decoding.
 *
 *   bench_rwkv7 <metallib> <aot> [prompt_tokens=512] [decode_tokens=64]
 */
#include "rwkv7_metal.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <mach/mach_time.h>

static double seconds_since(uint64_t start) {
    mach_timebase_info_data_t timebase = {0};
    mach_timebase_info(&timebase);
    return (double)(mach_absolute_time() - start) * (double)timebase.numer / (double)timebase.denom / 1.0e9;
}

static uint32_t argmax(const float *values, uint32_t count) {
    uint32_t best = 0;
    for (uint32_t index = 1; index < count; ++index)
        if (values[index] > values[best]) best = index;
    return best;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <metallib> <aot> [prompt_tokens] [decode_tokens]\n", argv[0]);
        return 2;
    }
    const size_t prompt_count = argc > 3 ? strtoul(argv[3], NULL, 10) : 512;
    const size_t decode_count = argc > 4 ? strtoul(argv[4], NULL, 10) : 64;
    Rwkv7Metal *metal = rwkv7_metal_init(argv[1]);
    Rwkv7Model *model = metal ? rwkv7_model_open(metal, argv[2]) : NULL;
    Rwkv7ModelState *state = model ? rwkv7_model_state_create(model) : NULL;
    if (!state) return 1;
    const Rwkv7ModelConfig *config = rwkv7_model_config(model);
    float *logits = malloc((size_t)config->vocab_size * sizeof(float));
    uint32_t *prompt = malloc(prompt_count * sizeof(uint32_t));
    assert(logits && prompt);
    for (size_t index = 0; index < prompt_count; ++index) prompt[index] = 100 + (uint32_t)(index * 37u % 5000u);

    /* One pass to bring the weights into memory. */
    assert(rwkv7_model_prefill(model, state, prompt, RWKV7_FORWARD_BATCH, logits) == 0);
    uint64_t start = mach_absolute_time();
    assert(rwkv7_model_prefill(model, state, prompt, prompt_count, logits) == 0);
    const double prefill = seconds_since(start);

    uint32_t next = argmax(logits, config->vocab_size);
    start = mach_absolute_time();
    for (size_t index = 0; index < decode_count; ++index) {
        assert(rwkv7_model_step(model, state, next, logits) == 0);
        next = argmax(logits, config->vocab_size);
    }
    const double decode = seconds_since(start);
    printf("{\"prompt_tokens\":%zu,\"prefill_tokens_per_second\":%.1f,"
           "\"decode_tokens\":%zu,\"decode_tokens_per_second\":%.1f,\"last_token\":%u}\n",
           prompt_count, prefill > 0 ? (double)prompt_count / prefill : 0.0, decode_count,
           decode > 0 ? (double)decode_count / decode : 0.0, next);
    free(prompt);
    free(logits);
    rwkv7_model_state_release(state);
    rwkv7_model_close(model);
    rwkv7_metal_release(metal);
    return 0;
}
