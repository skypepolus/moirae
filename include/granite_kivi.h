#ifndef GRANITE_KIVI_H
#define GRANITE_KIVI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif
#include "granite_config.h"

/* Each plane starts with an FP16 ring per layer. Each subsequent block has
 * 128 FP16 (step, minimum) pairs and 128 x 128 unsigned codes per KV head. */
#define KIVI_GROUP 128u
#define KIVI_SPLITS 40u
#define KIVI_MERGE_THREADS (4u * KIVI_GROUP)
#define KIVI_TAIL_BYTES (KIVI_GROUP * GRANITE_KV_WIDTH * 2u)
#define KIVI_BLOCK_BYTES (KIVI_GROUP * (KIVI_GROUP + 4u))
#define KIVI_PARTIAL_BYTES ((KIVI_GROUP + 2u) * GRANITE_GROUP * 4u)

typedef struct {
    uint32_t prior, count, splits;
} GraniteKiviParams;

static inline uint64_t granite_kivi_layer_bytes(uint32_t capacity) {
    uint64_t groups = (capacity + KIVI_GROUP - 1) / KIVI_GROUP;
    return KIVI_TAIL_BYTES + groups * GRANITE_KV_HEADS * KIVI_BLOCK_BYTES;
}

static inline uint64_t granite_kivi_plane_bytes(uint32_t capacity) {
    return GRANITE_LAYERS * granite_kivi_layer_bytes(capacity);
}

#ifndef __METAL_VERSION__
static inline uint64_t granite_kivi_live_bytes(uint32_t previous) {
    uint64_t tails = previous % KIVI_GROUP + (previous < KIVI_GROUP ? previous : KIVI_GROUP);
    uint64_t codes = (2ull * previous - tails) * GRANITE_KV_WIDTH;
    return GRANITE_LAYERS * (codes + (codes / KIVI_GROUP) * 4 + tails * GRANITE_KV_WIDTH * 2);
}

typedef struct {
    void *keys, *values;
    void *prefill_k, *prefill_v, *partials;
    uint64_t stride;
} GraniteKivi;

int granite_kivi_init(GraniteKivi *cache, void *keys, void *values, uint32_t capacity);
void granite_kivi_expand(GraniteKivi *cache, uint32_t layer, uint32_t prior);
void granite_kivi_pack(GraniteKivi *cache, uint32_t layer, uint32_t prior, uint32_t count);
void granite_kivi_decode(GraniteKivi *cache, uint32_t layer, uint32_t prior,
                         void *q, void *k, void *v, void *output);
void granite_kivi_transfer(void *states, uint32_t offset, uint32_t tokens,
                           void *hidden, void *norm, int save);
#endif

#endif
