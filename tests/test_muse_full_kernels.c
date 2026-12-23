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

typedef struct {
    uint32_t k, n;
} GemvParams;

typedef struct {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} TestQ4Block;

static uint16_t half_value(float value) {
    _Float16 converted = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &converted, sizeof bits);
    return bits;
}

static float half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof value);
    return (float)value;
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
    void *split_output = metal_allocate_buffer(
        TOKENS * MUSE_Q_WIDTH * sizeof(uint16_t));
    void *keys = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *values = metal_allocate_buffer(
        TOKENS * MUSE_KV_WIDTH * sizeof(uint16_t));
    void *q_norm = metal_allocate_buffer(MUSE_HEAD_DIM * sizeof(float));
    void *k_norm = metal_allocate_buffer(MUSE_HEAD_DIM * sizeof(float));
    void *partials = metal_allocate_buffer(
        TOKENS * MUSE_HEADS * 1 * (MUSE_HEAD_DIM + 2) * sizeof(float));
    enum { GEMV_ROWS = 8 };
    void *gemv_in = metal_allocate_buffer(
        MUSE_HIDDEN * sizeof(uint16_t));
    void *gemv_out = metal_allocate_buffer(
        GEMV_ROWS * sizeof(uint16_t));
    void *gemv_reference = metal_allocate_buffer(
        GEMV_ROWS * sizeof(uint16_t));
    void *gemv_weights = metal_allocate_buffer(
        GEMV_ROWS * (MUSE_HIDDEN / 256) * 144);
    if (!q_raw || !q || !k_raw || !k || !value || !gate || !output || !split_output ||
        !keys || !values || !q_norm || !k_norm || !partials ||
        !gemv_in || !gemv_out || !gemv_reference ||
        !gemv_weights) return 1;

    uint16_t *q_host = metal_buffer_contents(q_raw);
    uint16_t *k_host = metal_buffer_contents(k_raw);
    uint16_t *v_host = metal_buffer_contents(value);
    uint16_t *g_host = metal_buffer_contents(gate);
    float *qn_host = metal_buffer_contents(q_norm);
    float *kn_host = metal_buffer_contents(k_norm);
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++)
        q_host[i] = half_value(0.01f * ((int)(i % 11) - 5));
    for (size_t i = 0; i < TOKENS * MUSE_KV_WIDTH; i++) {
        k_host[i] = half_value(0.01f * ((int)(i % 13) - 6));
        v_host[i] = half_value(0.01f * ((int)(i % 17) - 8));
    }
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++)
        g_host[i] = half_value(0.1f * ((int)(i % 7) - 3));
    for (size_t i = 0; i < MUSE_HEAD_DIM; i++) {
        qn_host[i] = 3.87f;
        kn_host[i] = 1.0f;
    }
    uint16_t *gemv_input = metal_buffer_contents(gemv_in);
    for (size_t i = 0; i < MUSE_HIDDEN; i++)
        gemv_input[i] = half_value(0.01f * ((int)(i % 13) - 6));
    TestQ4Block *gemv_blocks = metal_buffer_contents(gemv_weights);
    const uint64_t gemv_blocks_per_row = MUSE_HIDDEN / 256;
    memset(gemv_blocks, 0,
           GEMV_ROWS * gemv_blocks_per_row * sizeof(*gemv_blocks));
    for (size_t row = 0; row < GEMV_ROWS; row++) {
        for (uint64_t block = 0; block < gemv_blocks_per_row; block++) {
            TestQ4Block *current =
                &gemv_blocks[row * gemv_blocks_per_row + block];
            current->d = 0x3c00u;
            for (uint8_t group = 0; group < 4; group++)
                current->scales[group] = 1;
            for (uint8_t group = 8; group < 12; group++)
                current->scales[group] = 1;
            for (size_t i = 0; i < sizeof current->qs; i++)
                current->qs[i] =
                    (uint8_t)(((i + row) & 15) |
                              (((i + row + 3) & 15) << 4));
        }
    }

    GemvParams gemv = {MUSE_HIDDEN, GEMV_ROWS};
    custom(
        "muse_gemv_q4_k",
        (MetalBinding[]){
            {gemv_out, 0}, {gemv_in, 0}, {gemv_weights, 0},
        },
        3, &gemv, sizeof gemv,
        (const uint32_t[3]){(GEMV_ROWS + 3) / 4, 1, 1},
        (const uint32_t[3]){128, 1, 1});
    metal_dispatch_gemv_offset(
        gemv_reference, gemv_in, 0, gemv_weights, 0,
        MUSE_HIDDEN, GEMV_ROWS, 0, 0, 12);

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
        (MetalBinding[]){{split_output, 0}, {partials, 0}, {gate, 0}},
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
    uint16_t *split_result = metal_buffer_contents(split_output);
    for (size_t i = 0; i < TOKENS * MUSE_Q_WIDTH; i++) {
        float a = half_to_float(result[i]), b = half_to_float(split_result[i]);
        if (!isfinite(a) || !isfinite(b) || fabsf(a - b) > 1e-4f) {
            fprintf(stderr, "Muse attention[%zu]: flash=%g, split=%g\n", i, a, b);
            return 1;
        }
    }
    uint16_t *gemv_result = metal_buffer_contents(gemv_out);
    uint16_t *gemv_expected = metal_buffer_contents(gemv_reference);
    for (size_t i = 0; i < GEMV_ROWS; i++) {
        if (!isfinite(half_to_float(gemv_result[i])) || gemv_result[i] != gemv_expected[i]) {
            fprintf(stderr, "Muse GEMV[%zu]: got %g, expected %g\n", i,
                    half_to_float(gemv_result[i]), half_to_float(gemv_expected[i]));
            return 1;
        }
    }
    puts("muse full-size Q4_K, split and flash kernels: passed");
    return 0;
}
