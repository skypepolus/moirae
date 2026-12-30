#ifndef QWEN3_5_KIVI_H
#define QWEN3_5_KIVI_H

#include <stddef.h>
#include <stdint.h>

#include "kivi_g128.h"
#include "qwen3_5_config.h"

#define Q35_KIVI_TAIL_BYTES ((size_t)KIVI_GROUP * Q35_KV_WIDTH * 2u)
#define Q35_KIVI_GROUP_BYTES ((size_t)(Q35_KV_WIDTH / KIVI_GROUP) * KIVI_BLOCK_BYTES)

static inline size_t q35_kivi_plane_bytes(uint32_t capacity) {
    return Q35_KIVI_TAIL_BYTES +
        ((size_t)capacity + KIVI_GROUP - 1) / KIVI_GROUP * Q35_KIVI_GROUP_BYTES;
}

static inline size_t q35_kivi_offset(uint32_t layer, uint32_t value, uint32_t capacity) {
    return (2u * layer + value) * q35_kivi_plane_bytes(capacity);
}

size_t q35_kivi_snapshot_bytes(uint32_t rows);
void q35_kivi_snapshot(void *snapshot, const void *cache, uint32_t capacity, uint32_t rows);
void q35_kivi_restore(void *cache, const void *snapshot, uint32_t capacity, uint32_t rows);

#endif
