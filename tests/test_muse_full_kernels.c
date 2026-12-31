#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_config.h"
#include "qwen_model_config.h"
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
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t first_position;
    uint32_t tokens;
    uint32_t cache_capacity;
} CacheAppendParams;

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
    const uint32_t groups[3], const uint32_t threads[3]);

static int check_long_ring_append(void) {
    enum { CAPACITY = MUSE_SLIDING_WINDOW, TOKENS = 2 * CAPACITY, FIRST = 17 };
    const size_t row = MUSE_KV_WIDTH * sizeof(uint16_t);
    void *keys = metal_allocate_buffer((size_t)CAPACITY * row);
    void *values = metal_allocate_buffer((size_t)CAPACITY * row);
    void *new_keys = metal_allocate_buffer((size_t)TOKENS * row);
    void *new_values = metal_allocate_buffer((size_t)TOKENS * row);
    if (!keys || !values || !new_keys || !new_values) return 1;
    uint16_t *k = metal_buffer_contents(new_keys);
    uint16_t *v = metal_buffer_contents(new_values);
    for (unsigned token = 0; token < TOKENS; ++token) {
        for (unsigned dimension = 0; dimension < MUSE_KV_WIDTH; ++dimension) {
            k[(size_t)token * MUSE_KV_WIDTH + dimension] =
                half_value(0.001f *
                           ((int)((token * 17 + dimension * 3) % 997) - 498));
            v[(size_t)token * MUSE_KV_WIDTH + dimension] =
                half_value(0.001f *
                           ((int)((token * 13 + dimension * 7) % 991) - 495));
        }
    }
    CacheAppendParams append = {
        MUSE_KV_HEADS, MUSE_HEAD_DIM, FIRST, TOKENS, CAPACITY
    };
    custom(
        "muse_cache_append",
        (MetalBinding[]){
            {keys, 0}, {values, 0}, {new_keys, 0}, {new_values, 0},
        },
        4, &append, sizeof append,
        (const uint32_t[3]){TOKENS, MUSE_KV_HEADS, 1},
        (const uint32_t[3]){32, 1, 1});
    metal_commit_and_wait();
    uint32_t last[CAPACITY] = {};
    for (uint32_t token = 0; token < TOKENS; ++token)
        last[(FIRST + token) % CAPACITY] = token;
    const uint16_t *actual_k = metal_buffer_contents(keys);
    const uint16_t *actual_v = metal_buffer_contents(values);
    for (uint32_t slot = 0; slot < CAPACITY; ++slot) {
        for (uint32_t dimension = 0; dimension < MUSE_KV_WIDTH; ++dimension) {
            const size_t at = (size_t)slot * MUSE_KV_WIDTH + dimension;
            const size_t expected = (size_t)last[slot] * MUSE_KV_WIDTH + dimension;
            if (actual_k[at] != k[expected] || actual_v[at] != v[expected]) {
                fprintf(stderr,
                        "Muse cache append with a multi-wrap chunk mismatch at slot %u dimension %u\n",
                        slot, dimension);
                return 1;
            }
        }
    }
    metal_release_buffer(keys);
    metal_release_buffer(values);
    metal_release_buffer(new_keys);
    metal_release_buffer(new_values);
    return 0;
}

static void custom(
    const char *name, const MetalBinding *bindings, uint32_t count,
    const void *params, uint32_t params_size,
    const uint32_t groups[3], const uint32_t threads[3]) {
    metal_dispatch_custom(
        name, bindings, count, params, params_size, groups, threads);
}

#ifdef MUSE_KIVI
/* Exactly representable extrema and non-integral codes, with occasional
 * constant groups. The reference needs neither the GPU layout nor its scales. */
static uint16_t sample(unsigned t, unsigned d, int value, int packed) {
    const unsigned i = (value ? d : t) % 128;
    const unsigned id = value ? t + d / 128 : d + t / 128;
    const float lo = -(float)(id % 15) / 16;
    const float step = id % 19 ? 1.0f / 128 : 0;
    const float code = i == 0 ? 0 : i == 127 ? 255 : (i * 37 + id * 13) % 254 + 0.75f;
    return half_value(lo + step * (packed ? roundf(code) : code));
}

static void append_packed(void *keys, void *values, MetalBinding k, MetalBinding v,
                          unsigned prior, unsigned count) {
    uint32_t append[] = {MUSE_KV_HEADS, MUSE_HEAD_DIM, prior, count, MOIRAE_ACTIVE_CONTEXT_LIMIT};
    const unsigned groups = (prior + count) / 128 - prior / 128;
    if (groups) {
        custom("muse_kivi_pack_keys", (MetalBinding[]){{keys, 0}, k},
               2, append, sizeof append, (uint32_t[]){MUSE_KV_WIDTH, groups, 1}, (uint32_t[]){32, 1, 1});
        metal_barrier();
    }
    custom("muse_kivi_append", (MetalBinding[]){{keys, 0}, {values, 0}, k, v}, 4, append, sizeof append,
           (uint32_t[]){count, MUSE_KV_HEADS, 1}, (uint32_t[]){32, 1, 1});
    metal_barrier();
}

static int check_kivi(void *q, void *gate, void *reference, void *actual) {
    enum { ROWS = 2305, CHECK = 12, WIDTH = MUSE_KV_WIDTH, ROW = WIDTH * 2 };
    const size_t packed_bytes = MUSE_KIVI_TAIL_BYTES +
        (MOIRAE_ACTIVE_CONTEXT_LIMIT / 128) * MUSE_KIVI_GROUP_BYTES;
    void *keys = metal_allocate_buffer(packed_bytes);
    void *values = metal_allocate_buffer(packed_bytes);
    void *raw_k = metal_allocate_buffer((ROWS + CHECK) * ROW);
    void *raw_v = metal_allocate_buffer((ROWS + CHECK) * ROW);
    void *dense_k = metal_allocate_buffer(ROWS * ROW);
    void *dense_v = metal_allocate_buffer(ROWS * ROW);
    const size_t partial_bytes =
        MUSE_KIVI_GLOBAL_DECODE_RANGES * MUSE_HEADS * (MUSE_HEAD_DIM + 2) * sizeof(float);
    void *partials = metal_allocate_buffer(partial_bytes);
    if (!keys || !values || !raw_k || !raw_v || !dense_k || !dense_v || !partials) return 1;
    uint16_t *k = metal_buffer_contents(raw_k), *v = metal_buffer_contents(raw_v);
    for (unsigned t = 0; t < ROWS + CHECK; ++t)
        for (unsigned d = 0; d < WIDTH; ++d) {
            k[t * WIDTH + d] = sample(t, d, 0, 0);
            v[t * WIDTH + d] = sample(t, d, 1, 0);
        }
    const unsigned ends[] = {127, 128, 129, 257, ROWS};
    unsigned prior = 0;
    for (unsigned i = 0; i < sizeof ends / sizeof *ends; ++i) {
        const unsigned end = ends[i];
        append_packed(keys, values, (MetalBinding){raw_k, prior * ROW},
                      (MetalBinding){raw_v, prior * ROW}, prior, end - prior);
        uint16_t *dk = metal_buffer_contents(dense_k), *dv = metal_buffer_contents(dense_v);
        for (unsigned t = 0; t < end; ++t)
            for (unsigned d = 0; d < WIDTH; ++d) {
                dk[t * WIDTH + d] = sample(t, d, 0, t / 128 < end / 128);
                dv[t * WIDTH + d] = sample(t, d, 1, t + 128 < end);
            }
        for (int split = 0; split <= 1; ++split) {
            const unsigned count = split ? 3 : CHECK;
            const unsigned ranges = (end + count + 255) / 256;
            SplitParams s = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, end, count, ranges, 256, 0};
            FlashParams f = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, end, count, 0};
            for (int packed = 0; packed <= 1; ++packed) {
                void *out = packed ? actual : reference;
                MetalBinding kb = {packed ? keys : dense_k, 0}, vb = {packed ? values : dense_v, 0};
                MetalBinding nk = {raw_k, end * ROW}, nv = {raw_v, end * ROW};
                if (split) {
                    custom(packed ? "muse_kivi_split" : "muse_attention_split_16_4",
                           (MetalBinding[]){{partials, 0}, {q, 0}, kb, vb, nk, nv}, 6, &s, sizeof s,
                           (uint32_t[]){ranges, MUSE_KV_HEADS, count}, (uint32_t[]){256, 1, 1});
                    metal_barrier();
                    custom("muse_attention_merge", (MetalBinding[]){{out, 0}, {partials, 0}, {gate, 0}},
                           3, &s, sizeof s, (uint32_t[]){count, MUSE_HEADS, 1}, (uint32_t[]){256, 1, 1});
                } else {
                    custom(packed ? "muse_kivi_flash" : "muse_attention_flash_128",
                           (MetalBinding[]){{out, 0}, {q, 0}, kb, vb, {gate, 0}, nk, nv}, 7, &f, sizeof f,
                           (uint32_t[]){1, MUSE_HEADS, 1}, (uint32_t[]){128, 1, 1});
                }
                metal_barrier();
            }
            metal_commit_and_wait();
            const uint16_t *a = metal_buffer_contents(actual), *b = metal_buffer_contents(reference);
            for (unsigned j = 0; j < count * MUSE_Q_WIDTH; ++j) {
                float diff = half_to_float(a[j]) - half_to_float(b[j]);
                if (!isfinite(diff) || fabsf(diff) > 0.001f) {
                    fprintf(stderr, "Muse KIVI prior=%u split=%d output[%u] difference %g\n",
                            end, split, j, diff);
                    return 1;
                }
            }
        }
        SplitParams decode = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, end, 1,
                              (end + 1 + 255) / 256, 256, 0};
        custom("muse_kivi_decode_mma",
               (MetalBinding[]){{partials, 0}, {q, 0}, {keys, 0}, {values, 0},
                                {raw_k, end * ROW}, {raw_v, end * ROW}},
               6, &decode, sizeof decode, (uint32_t[]){decode.splits, MUSE_KV_HEADS, 1},
               (uint32_t[]){128, 1, 1});
        metal_barrier();
        custom("muse_attention_merge", (MetalBinding[]){{actual, 0}, {partials, 0}, {gate, 0}},
               3, &decode, sizeof decode, (uint32_t[]){1, MUSE_HEADS, 1}, (uint32_t[]){256, 1, 1});
        metal_commit_and_wait();
        const uint16_t *matrix = metal_buffer_contents(actual), *dense = metal_buffer_contents(reference);
        for (unsigned j = 0; j < MUSE_Q_WIDTH; ++j) {
            float difference = half_to_float(matrix[j]) - half_to_float(dense[j]);
            if (!isfinite(difference) || fabsf(difference) > 0.001f) {
                fprintf(stderr, "Muse KIVI matrix prior=%u output[%u] difference %g\n", end, j, difference);
                return 1;
            }
        }
        prior = end;
    }

    SplitParams global = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, ROWS, 1,
                          (ROWS + 1 + 255) / 256, 256, 0};
    for (unsigned queries = 8; queries <= 16; queries *= 2) {
        void *out = queries == 8 ? actual : reference;
        memset(metal_buffer_contents(partials), 0xff, partial_bytes);
        custom(queries == 8 ? "muse_kivi_split_8" : "muse_kivi_split",
               (MetalBinding[]){{partials, 0}, {q, 0}, {keys, 0}, {values, 0},
                                {raw_k, ROWS * ROW}, {raw_v, ROWS * ROW}},
               6, &global, sizeof global, (uint32_t[]){global.splits, MUSE_HEADS / queries, 1},
               (uint32_t[]){256, 1, 1});
        metal_barrier();
        custom("muse_attention_merge", (MetalBinding[]){{out, 0}, {partials, 0}, {gate, 0}},
               3, &global, sizeof global, (uint32_t[]){1, MUSE_HEADS, 1}, (uint32_t[]){256, 1, 1});
        metal_commit_and_wait();
    }
    const uint16_t *packed_split = metal_buffer_contents(actual), *packed_full = metal_buffer_contents(reference);
    for (unsigned i = 0; i < MUSE_Q_WIDTH; ++i) {
        if (packed_split[i] != packed_full[i]) {
            fprintf(stderr, "Muse KIVI head split changed output[%u]\n", i);
            return 1;
        }
    }

    /* Both eight-head groups must read the same wrapped KV ring and
     * write different heads. Compare with the original 16-head dispatch. */
    SplitParams local = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, ROWS, 1,
                         16, MUSE_SLIDING_WINDOW / 16, MUSE_SLIDING_WINDOW};
    for (unsigned queries = 8; queries <= 16; queries *= 2) {
        void *out = queries == 8 ? actual : reference;
        memset(metal_buffer_contents(partials), 0xff, partial_bytes);
        custom(queries == 8 ? "muse_attention_split_8_4" : "muse_attention_split_16_4",
               (MetalBinding[]){{partials, 0}, {q, 0}, {dense_k, 0}, {dense_v, 0},
                                {raw_k, ROWS * ROW}, {raw_v, ROWS * ROW}},
               6, &local, sizeof local, (uint32_t[]){local.splits, MUSE_HEADS / queries, 1},
               (uint32_t[]){256, 1, 1});
        metal_barrier();
        custom("muse_attention_merge", (MetalBinding[]){{out, 0}, {partials, 0}, {gate, 0}},
               3, &local, sizeof local, (uint32_t[]){1, MUSE_HEADS, 1}, (uint32_t[]){256, 1, 1});
        metal_commit_and_wait();
    }
    const uint16_t *striped = metal_buffer_contents(actual), *full = metal_buffer_contents(reference);
    for (unsigned i = 0; i < MUSE_Q_WIDTH; ++i) {
        if (!isfinite(half_to_float(striped[i])) || striped[i] != full[i]) {
            fprintf(stderr, "Muse local decode mismatch at output %u\n", i);
            return 1;
        }
    }

    /* At the final position, only the penultimate group has nonzero K/V.
     * Its score is 2*sqrt(128); the output gate halves the weighted mean. */
    memset(metal_buffer_contents(keys), 0, packed_bytes);
    memset(metal_buffer_contents(values), 0, packed_bytes);
    memset(metal_buffer_contents(gate), 0, MUSE_Q_WIDTH * 2);
    uint16_t *query = metal_buffer_contents(q);
    for (unsigned i = 0; i < MUSE_Q_WIDTH; ++i) query[i] = half_value(1);
    for (unsigned i = 0; i < 256 * WIDTH; ++i) {
        k[i] = half_value(i < 128 * WIDTH ? 2 : 0);
        v[i] = half_value(i < 128 * WIDTH ? 1 : 0);
    }
    const unsigned limit = MOIRAE_ACTIVE_CONTEXT_LIMIT;
    append_packed(keys, values, (MetalBinding){raw_k, 0}, (MetalBinding){raw_v, 0}, limit - 256, 255);
    const unsigned ranges = MUSE_KIVI_GLOBAL_DECODE_RANGES;
    SplitParams s = {MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, limit - 1, 1, ranges, limit / ranges, 0};
    MetalBinding nk = {raw_k, 255 * ROW}, nv = {raw_v, 255 * ROW};
    for (int matrix = 0; matrix <= 1; ++matrix) {
        custom(matrix ? "muse_kivi_decode_mma" : "muse_kivi_split",
               (MetalBinding[]){{partials, 0}, {q, 0}, {keys, 0}, {values, 0}, nk, nv},
               6, &s, sizeof s, (uint32_t[]){ranges, MUSE_KV_HEADS, 1},
               (uint32_t[]){matrix ? 128u : 256u, 1, 1});
        metal_barrier();
        custom("muse_attention_merge", (MetalBinding[]){{actual, 0}, {partials, 0}, {gate, 0}},
               3, &s, sizeof s, (uint32_t[]){1, MUSE_HEADS, 1}, (uint32_t[]){256, 1, 1});
        metal_commit_and_wait();
        const uint16_t *last = metal_buffer_contents(actual);
        for (unsigned i = 0; i < MUSE_Q_WIDTH; ++i) {
            if (last[i] != half_value(0.5f)) {
                fprintf(stderr, "Muse KIVI final position matrix=%d output[%u] = %g\n",
                        matrix, i, half_to_float(last[i]));
                return 1;
            }
        }
    }
    append_packed(keys, values, nk, nv, limit - 1, 1);
    metal_commit_and_wait();
    puts("Muse KIVI G128: local decode, split, flash, group rollover and final context position passed");
    return 0;
}
#endif

int main(void) {
    enum { TOKENS = 12 };
    if (metal_init() || metal_build_pipelines(qwen_metallib_path))
        return 1;
    if (check_long_ring_append()) return 1;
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
            current->d = half_value((1 + block % 4) / 256.0f);
            current->dmin = half_value((row + 1) / 32.0f);
            /* Use both layouts of the 6-bit scales and minima, including their high bits. */
            for (size_t i = 0; i < sizeof current->scales; i++)
                current->scales[i] = (uint8_t)(151 + i * 53 + row * 31 + block * 17);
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
#ifdef MUSE_KIVI
    if (check_kivi(q, gate, output, split_output)) return 1;
#endif
    puts("muse full-size Q4_K, split and flash kernels: passed");
    return 0;
}
