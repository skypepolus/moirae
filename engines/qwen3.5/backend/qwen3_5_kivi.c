#include "qwen3_5_kivi.h"

#include <string.h>

size_t q35_kivi_snapshot_bytes(uint32_t rows) {
    const size_t tail = (rows < KIVI_GROUP ? rows : KIVI_GROUP) * (size_t)Q35_KV_WIDTH * 2u;
    const size_t partial = rows >= KIVI_GROUP && rows % KIVI_GROUP ? Q35_KIVI_GROUP_BYTES : 0;
    return Q35_ATTENTION_LAYERS * (2 * tail + partial);
}

void q35_kivi_snapshot(void *snapshot, const void *cache, uint32_t capacity, uint32_t rows) {
    if (!rows) return;
    uint8_t *out = snapshot;
    const uint8_t *source = cache;
    const size_t tail = (rows < KIVI_GROUP ? rows : KIVI_GROUP) * (size_t)Q35_KV_WIDTH * 2u;
    for (uint32_t layer = 0; layer < Q35_ATTENTION_LAYERS; ++layer) {
        for (uint32_t value = 0; value < 2; ++value) {
            if (tail) memcpy(out, source + q35_kivi_offset(layer, value, capacity), tail);
            out += tail;
        }
        if (rows >= KIVI_GROUP && rows % KIVI_GROUP) {
            const size_t at = q35_kivi_offset(layer, 1, capacity) + Q35_KIVI_TAIL_BYTES +
                (rows / KIVI_GROUP - 1) * Q35_KIVI_GROUP_BYTES;
            const size_t partial = rows % KIVI_GROUP;
            for (uint32_t block = 0; block < Q35_KV_WIDTH / KIVI_GROUP; ++block) {
                const uint8_t *from = source + at + block * KIVI_BLOCK_BYTES;
                memset(out, 0, KIVI_BLOCK_BYTES);
                memcpy(out, from, partial * 4);
                memcpy(out + KIVI_GROUP * 4, from + KIVI_GROUP * 4, partial * KIVI_GROUP);
                out += KIVI_BLOCK_BYTES;
            }
        }
    }
}

void q35_kivi_restore(void *cache, const void *snapshot, uint32_t capacity, uint32_t rows) {
    if (!rows) return;
    uint8_t *target = cache;
    const uint8_t *in = snapshot;
    const size_t tail = (rows < KIVI_GROUP ? rows : KIVI_GROUP) * (size_t)Q35_KV_WIDTH * 2u;
    for (uint32_t layer = 0; layer < Q35_ATTENTION_LAYERS; ++layer) {
        for (uint32_t value = 0; value < 2; ++value) {
            if (tail) memcpy(target + q35_kivi_offset(layer, value, capacity), in, tail);
            in += tail;
        }
        if (rows >= KIVI_GROUP && rows % KIVI_GROUP) {
            const size_t at = q35_kivi_offset(layer, 1, capacity) + Q35_KIVI_TAIL_BYTES +
                (rows / KIVI_GROUP - 1) * Q35_KIVI_GROUP_BYTES;
            memcpy(target + at, in, Q35_KIVI_GROUP_BYTES);
            in += Q35_KIVI_GROUP_BYTES;
        }
    }
}
