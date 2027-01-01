#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "granite_kivi.h"
#include "metal_bridge.h"
#include "qwen_precision.h"

/* Known extrema at both ends of each group, non-integer codes and
 * constant groups. K groups across positions, V across channels. */
static _Float16 sample(unsigned t, unsigned d, int value, int rounded) {
    unsigned i = (value ? d : t) % 128;
    unsigned other = value ? t + d / 128 : d + t / 128;
    float minimum = ((int)(other % 17) - 12) / 16.0f;
    float step = other % 19 ? 1.0f / 128 : 0;
    float code = i == 0 ? 0 : i == 127 ? 255 : ((i * 37 + other * 13) % 254) + 0.75f;
    return (_Float16)(minimum + step * (rounded ? roundf(code) : code));
}

static void check_history(GraniteKivi *cache, unsigned n) {
    granite_kivi_expand(cache, 1, n);
    metal_commit_and_wait();
    const _Float16 *k = metal_buffer_contents(cache->prefill_k);
    const _Float16 *v = metal_buffer_contents(cache->prefill_v);
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned d = 0; d < GRANITE_KV_WIDTH; ++d) {
            size_t i = t * GRANITE_KV_WIDTH + d;
            assert(k[i] == sample(t, d, 0, t < n / 128 * 128));
            assert(v[i] == sample(t, d, 1, t + 128 < n));
        }
    }
}

static void append(GraniteKivi *cache, unsigned prior, unsigned count) {
    _Float16 *k = metal_buffer_contents(cache->prefill_k);
    _Float16 *v = metal_buffer_contents(cache->prefill_v);
    for (unsigned t = prior; t < prior + count; ++t) {
        for (unsigned d = 0; d < GRANITE_KV_WIDTH; ++d) {
            k[t * GRANITE_KV_WIDTH + d] = sample(t, d, 0, 0);
            v[t * GRANITE_KV_WIDTH + d] = sample(t, d, 1, 0);
        }
    }
    granite_kivi_pack(cache, 1, prior, count);
    metal_commit_and_wait();
    check_history(cache, prior + count);
}

static void check_attention(GraniteKivi *cache, unsigned prior, const _Float16 *query,
                            const _Float16 *key, const _Float16 *value, const _Float16 *actual) {
    const _Float16 *history_k = metal_buffer_contents(cache->prefill_k);
    const _Float16 *history_v = metal_buffer_contents(cache->prefill_v);
    double *scores = malloc((prior + 1) * sizeof(double));
    assert(scores);
    for (unsigned h = 0; h < GRANITE_HEADS; ++h) {
        unsigned d0 = h / GRANITE_GROUP * 128;
        double peak = -INFINITY;
        for (unsigned t = 0; t <= prior; ++t) {
            const _Float16 *row = t == prior ? key : history_k + t * GRANITE_KV_WIDTH;
            double dot = 0;
            for (unsigned i = 0; i < 128; ++i)
                dot += (double)query[h * 128 + i] * row[d0 + i];
            scores[t] = dot / 128;
            peak = fmax(peak, scores[t]);
        }
        double sum = 0, weighted[128] = {0};
        for (unsigned t = 0; t <= prior; ++t) {
            const _Float16 *row = t == prior ? value : history_v + t * GRANITE_KV_WIDTH;
            double w = exp(scores[t] - peak);
            sum += w;
            for (unsigned i = 0; i < 128; ++i) weighted[i] += w * row[d0 + i];
        }
        for (unsigned i = 0; i < 128; ++i)
            assert(fabs((double)actual[h * 128 + i] - weighted[i] / sum) < 0.0015);
    }
    free(scores);
}

static void decode(GraniteKivi *cache, unsigned prior, void *q, void *k, void *v, void *out) {
    _Float16 *key = metal_buffer_contents(k);
    _Float16 *value = metal_buffer_contents(v);
    for (unsigned d = 0; d < GRANITE_KV_WIDTH; ++d) {
        key[d] = sample(prior, d, 0, 0);
        value[d] = sample(prior, d, 1, 0);
    }
    granite_kivi_decode(cache, 1, prior, q, k, v, out);
    metal_commit_and_wait();
    check_attention(cache, prior, metal_buffer_contents(q), key, value, metal_buffer_contents(out));
    check_history(cache, prior + 1);
}

static void check_prefill(GraniteKivi *cache, unsigned prior, unsigned rows, void *q, void *out) {
    metal_dispatch_causal_gqa_batched_split(out, q, cache->prefill_k, cache->prefill_v,
                                             0, prior, prior + rows, rows);
    metal_commit_and_wait();
    const _Float16 *keys = metal_buffer_contents(cache->prefill_k);
    const _Float16 *values = metal_buffer_contents(cache->prefill_v);
    const _Float16 *queries = metal_buffer_contents(q);
    const _Float16 *actual = metal_buffer_contents(out);
    for (unsigned i = 0; i < rows; ++i) {
        unsigned offset = (prior + i) * GRANITE_KV_WIDTH;
        check_attention(cache, prior + i, queries + i * GRANITE_HIDDEN,
                        keys + offset, values + offset, actual + i * GRANITE_HIDDEN);
    }
}

/* The kernel that accumulates in registers reproduces the 32-query kernel bit for bit. */
static void check_prefill_kernels(GraniteKivi *cache, unsigned prior, unsigned rows,
                                  void *q, void *out, void *reference) {
    setenv("MOIRAE_GRANITE_ATTENTION_QUERY_TILE", "32", 1);
    metal_dispatch_causal_gqa_batched_split(reference, q, cache->prefill_k, cache->prefill_v,
                                             0, prior, prior + rows, rows);
    setenv("MOIRAE_GRANITE_ATTENTION_QUERY_TILE", "64", 1);
    metal_dispatch_causal_gqa_batched_split(out, q, cache->prefill_k, cache->prefill_v,
                                             0, prior, prior + rows, rows);
    metal_commit_and_wait();
    unsetenv("MOIRAE_GRANITE_ATTENTION_QUERY_TILE");
    assert(memcmp(metal_buffer_contents(out), metal_buffer_contents(reference),
                  rows * GRANITE_HIDDEN * sizeof(_Float16)) == 0);
}

int main(void) {
    const unsigned n = MOIRAE_ACTIVE_CONTEXT_LIMIT;
    const unsigned rows = 69;  /* Metal 4 prefill with partial query and key tiles. */
    const unsigned most = 325; /* Five 64-query tiles and a partial one. */
    assert(granite_kivi_live_bytes(127) == 127ull * 64 * 1024 * 4);
    assert(granite_kivi_live_bytes(128) == 64ull * (8 * 16896 + 128 * 2048));
    assert(2 * granite_kivi_plane_bytes(n) == 70900514816ull);
    assert(metal_init() == 0 && metal_build_pipelines(qwen_metallib_path) == 0);
    void *keys = metal_allocate_buffer(2 * granite_kivi_layer_bytes(n));
    void *values = metal_allocate_buffer(2 * granite_kivi_layer_bytes(n));
    void *q = metal_allocate_buffer(most * GRANITE_HIDDEN * sizeof(_Float16));
    void *k = metal_allocate_buffer(GRANITE_KV_WIDTH * sizeof(_Float16));
    void *v = metal_allocate_buffer(GRANITE_KV_WIDTH * sizeof(_Float16));
    void *out = metal_allocate_buffer(most * GRANITE_HIDDEN * sizeof(_Float16));
    void *reference = metal_allocate_buffer(most * GRANITE_HIDDEN * sizeof(_Float16));
    assert(keys && values && q && k && v && out && reference);
    GraniteKivi cache;
    assert(granite_kivi_init(&cache, keys, values, n) == 0);
    for (unsigned i = 0; i < most * GRANITE_HIDDEN; ++i)
        ((_Float16 *)metal_buffer_contents(q))[i] = (_Float16)(((int)(i * 19 % 43) - 21) * 0.75f);
    decode(&cache, 0, q, k, v, out);
    append(&cache, 1, 126);
    check_prefill(&cache, 127 - rows, rows, q, out);
    decode(&cache, 127, q, k, v, out);
    decode(&cache, 128, q, k, v, out);
    decode(&cache, 129, q, k, v, out);
    append(&cache, 130, 257);
    decode(&cache, 387, q, k, v, out);
    append(&cache, 388, n - 389);
    /* Full query tiles whose earlier keys take the unmasked tiles, from aligned and unaligned positions. */
    check_prefill(&cache, 1000, 133, q, out);
    check_prefill_kernels(&cache, 0, 64, q, out, reference);
    check_prefill_kernels(&cache, 58, rows, q, out, reference);
    check_prefill_kernels(&cache, 77, 100, q, out, reference);
    check_prefill_kernels(&cache, 1000, most, q, out, reference);
    check_prefill_kernels(&cache, 4096, 256, q, out, reference);
    decode(&cache, n - 1, q, k, v, out);
    puts("Granite KIVI-8 G128 packing, rollover and grouped attention passed");
}
