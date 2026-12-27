#include "granite_kivi.h"
#include "metal_bridge.h"

static void dispatch(const char *name, MetalBinding *bindings, uint32_t n,
                     const GraniteKiviParams *p, uint32_t x, uint32_t y, uint32_t threads) {
    const uint32_t grid[] = {x, y, 1}, group[] = {threads, 1, 1};
    metal_dispatch_custom(name, bindings, n, p, sizeof *p, grid, group);
}

int granite_kivi_init(GraniteKivi *cache, void *keys, void *values, uint32_t capacity) {
    const size_t bytes = (size_t)capacity * GRANITE_KV_WIDTH * sizeof(uint16_t);
    *cache = (GraniteKivi){
        .keys = keys, .values = values, .stride = granite_kivi_layer_bytes(capacity),
        .prefill_k = metal_allocate_buffer(bytes), .prefill_v = metal_allocate_buffer(bytes),
        .partials = metal_allocate_buffer(GRANITE_KV_HEADS * KIVI_SPLITS * KIVI_PARTIAL_BYTES),
    };
    return cache->prefill_k && cache->prefill_v && cache->partials ? 0 : -1;
}

void granite_kivi_expand(GraniteKivi *cache, uint32_t layer, uint32_t prior) {
    if (!prior) return;
    const uint64_t offset = layer * cache->stride;
    MetalBinding buffers[] = {
        {cache->prefill_k, 0}, {cache->prefill_v, 0}, {cache->keys, offset}, {cache->values, offset}
    };
    const GraniteKiviParams p = {.prior = prior};
    dispatch("granite_kivi_expand", buffers, 4, &p, prior, 1, GRANITE_KV_WIDTH / 4);
    metal_barrier();
}

static void pack_keys(GraniteKivi *cache, uint64_t offset, void *src, uint64_t src_offset,
                      const GraniteKiviParams *p, uint32_t groups) {
    MetalBinding buffers[] = {{cache->keys, offset}, {src, src_offset}};
    dispatch("granite_kivi_pack_keys", buffers, 2, p, GRANITE_KV_WIDTH / 4, groups, 128);
}

void granite_kivi_pack(GraniteKivi *cache, uint32_t layer, uint32_t prior, uint32_t count) {
    const uint64_t offset = layer * cache->stride;
    const GraniteKiviParams p = {.prior = prior, .count = count};
    const uint32_t total = prior + count;
    const uint32_t groups = total / KIVI_GROUP - prior / KIVI_GROUP;
    if (groups)
        pack_keys(cache, offset, cache->prefill_k, (uint64_t)(prior / KIVI_GROUP) * KIVI_TAIL_BYTES, &p, groups);
    if (total > KIVI_GROUP) {
        MetalBinding values[] = {{cache->values, offset}, {cache->prefill_v, 0}};
        const uint32_t rows = prior >= KIVI_GROUP ? count : total - KIVI_GROUP;
        dispatch("granite_kivi_pack_values", values, 2, &p, rows, 1, 32 * GRANITE_KV_HEADS);
    }
    MetalBinding tails[] = {
        {cache->keys, offset}, {cache->values, offset}, {cache->prefill_k, 0}, {cache->prefill_v, 0}
    };
    dispatch("granite_kivi_tails", tails, 4, &p, count < KIVI_GROUP ? count : KIVI_GROUP,
             1, GRANITE_KV_WIDTH / 4);
    metal_barrier();
}

void granite_kivi_decode(GraniteKivi *cache, uint32_t layer, uint32_t prior,
                         void *q, void *k, void *v, void *output) {
    const uint64_t offset = layer * cache->stride;
    const uint32_t groups = prior / KIVI_GROUP + 1;
    const GraniteKiviParams p = {.prior = prior, .count = 1,
                                 .splits = groups < KIVI_SPLITS ? groups : KIVI_SPLITS};
    MetalBinding split[] = {
        {cache->partials, 0}, {q, 0}, {cache->keys, offset}, {cache->values, offset}, {k, 0}, {v, 0}
    };
    dispatch("granite_kivi_split", split, 6, &p, p.splits, GRANITE_KV_HEADS, KIVI_GROUP);
    metal_barrier();
    MetalBinding merge[] = {{output, 0}, {cache->partials, 0}};
    dispatch("granite_kivi_merge", merge, 2, &p, GRANITE_KV_HEADS, 1, KIVI_MERGE_THREADS);

    /* The current query must see the oldest raw V before it is evicted. */
    MetalBinding push[] = {{cache->keys, offset}, {cache->values, offset}, {k, 0}, {v, 0}};
    dispatch("granite_kivi_push", push, 4, &p, GRANITE_KV_HEADS, 1, 32);
    metal_barrier();
    if ((prior + 1) % KIVI_GROUP == 0) {
        pack_keys(cache, offset, cache->keys, offset, &p, 1);
        metal_barrier();
    }
}

void granite_kivi_transfer(void *states, uint32_t offset, uint32_t tokens,
                           void *hidden, void *norm, int save) {
    const uint64_t row = (uint64_t)GRANITE_HIDDEN * sizeof(uint16_t);
    MetalBinding buffers[] = {
        {states, offset * 2 * row}, {states, (offset * 2 + tokens) * row}, {hidden, 0}, {norm, 0}
    };
    if (!save) {
        for (unsigned i = 0; i < 2; ++i) {
            MetalBinding tmp = buffers[i];
            buffers[i] = buffers[i + 2];
            buffers[i + 2] = tmp;
        }
    }
    const GraniteKiviParams p = {.count = tokens};
    dispatch("granite_kivi_copy_state", buffers, 4, &p, tokens * (GRANITE_HIDDEN / 8 / 256), 1, 256);
    metal_barrier();
}
