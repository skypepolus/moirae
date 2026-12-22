#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_config.h"
#include "qwen_precision.h"

typedef struct {
    uint32_t heads, kv_heads, head_dim, rotary, first_position, tokens;
    uint32_t window;
    float eps, theta;
} PrepParams;

typedef struct {
    uint32_t heads, kv_heads, head_dim, first_position, tokens;
    uint32_t splits, chunk, window;
} SplitParams;

typedef struct {
    uint32_t heads, kv_heads, head_dim, first_position, tokens;
    uint32_t window;
} FlashParams;

static uint16_t half_value(float value) {
    _Float16 converted = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &converted, sizeof bits);
    return bits;
}

static void custom(
    const char *name, const MetalBinding *bindings, uint32_t count,
    const void *params, uint32_t params_size,
    const uint32_t groups[3], const uint32_t threads[3]) {
    metal_dispatch_custom(
        name, bindings, count, params, params_size, groups, threads);
}

int main(void) {
    enum { TOKENS = 12 };
    if (metal_init() || metal_build_pipelines(qwen_metallib_path))
        return 1;
    void *q_raw = metal_allocate_buffer(
        TOKENS * MUSE_Q_WIDTH * sizeof(uint16_t));
    void *q = metal_allocate_buffer(
        TOKENS * MUSE_Q_WIDTH * sizeof(uint16_t));
    void *k_raw = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *k = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *value = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *gate = metal_allocate_buffer(
        TOKENS * MUSE_Q_WIDTH * sizeof(uint16_t));
    void *output = metal_allocate_buffer(
        TOKENS * MUSE_Q_WIDTH * sizeof(uint16_t));
    void *keys = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *values = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *q_norm = metal_allocate_buffer(MUSE_HEAD_DIM * sizeof(float));
    void *k_norm = metal_allocate_buffer(MUSE_HEAD_DIM * sizeof(float));
    void *partials = metal_allocate_buffer(
        TOKENS * MUSE_HEADS * 1 * (MUSE_HEAD_DIM + 2) * sizeof(float));
    if (!q_raw || !q || !k_raw || !k || !value || !gate || !output ||
        !keys || !values || !q_norm || !k_norm || !partials) return 1;

    uint16_t *q_host = metal_buffer_contents(q_raw);
    uint16_t *k_host = metal_buffer_contents(k_raw);
    uint16_t *v_host = metal_buffer_contents(value);
    uint16_t *g_host = metal_buffer_contents(gate);
    float *qn_host = metal_buffer_contents(q_norm);
    float *kn_host = metal_buffer_contents(k_norm);
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++)
        q_host[i] = half_value(0.01f * (float)(i % 11 - 5));
    for (size_t i = 0; i < TOKENS * MUSE_KV_WIDTH; i++) {
        k_host[i] = half_value(0.01f * (float)(i % 13 - 6));
        v_host[i] = half_value(0.01f * (float)(i % 17 - 8));
    }
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++)
        g_host[i] = half_value(0.1f * (float)(i % 7 - 3));
    for (size_t i = 0; i < MUSE_HEAD_DIM; i++) {
        qn_host[i] = 3.87f;
        kn_host[i] = 1.0f;
    }

    PrepParams prep = {
        MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, MUSE_HEAD_DIM,
        0, TOKENS, MUSE_SLIDING_WINDOW, MUSE_RMS_EPS, MUSE_ROPE_THETA
    };
    custom(
        "muse_attn_prep",
        (MetalBinding[]){
            {q, 0}, {q_raw, 0}, {k, 0}, {k_raw, 0},
            {q_norm, 0}, {k_norm, 0},
        },
        6, &prep, sizeof prep,
        (const uint32_t[3]){
            TOKENS, MUSE_HEADS + MUSE_KV_HEADS, 1},
        (const uint32_t[3]){32, 1, 1});
    SplitParams split = {
        MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, 0, TOKENS,
        1, TOKENS, MUSE_SLIDING_WINDOW
    };
    custom(
        "muse_attention_split_16_4",
        (MetalBinding[]){
            {partials, 0}, {q, 0}, {keys, 0}, {values, 0},
            {k, 0}, {value, 0},
        },
        6, &split, sizeof split,
        (const uint32_t[3]){1, MUSE_KV_HEADS, TOKENS},
        (const uint32_t[3]){256, 1, 1});
    custom(
        "muse_attention_merge",
        (MetalBinding[]){{output, 0}, {partials, 0}, {gate, 0}},
        3, &split, sizeof split,
        (const uint32_t[3]){TOKENS, MUSE_HEADS, 1},
        (const uint32_t[3]){256, 1, 1});
    FlashParams flash = {
        MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, 0, TOKENS,
        MUSE_SLIDING_WINDOW
    };
    custom(
        "muse_attention_flash_128",
        (MetalBinding[]){
            {output, 0}, {q, 0}, {keys, 0}, {values, 0}, {gate, 0},
            {k, 0}, {value, 0},
        },
        7, &flash, sizeof flash,
        (const uint32_t[3]){1, MUSE_HEADS, 1},
        (const uint32_t[3]){128, 1, 1});
    metal_commit_and_wait();
    uint16_t *result = metal_buffer_contents(output);
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++) {
        uint16_t exponent = result[i] & 0x7fffu;
        if (exponent == 0x7c00u) return 1;
    }
    puts("muse full-size split and flash kernels: passed");
    return 0;
}
