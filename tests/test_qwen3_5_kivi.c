#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_kivi.h"

int main(void) {
    const uint32_t capacity = 1024;
    const size_t cache_bytes = Q35_ATTENTION_LAYERS * 2 * q35_kivi_plane_bytes(capacity);
    unsigned char *cache = malloc(cache_bytes), *original = malloc(cache_bytes);
    assert(cache && original);
    for (size_t i = 0; i < cache_bytes; ++i) original[i] = (unsigned char)(i ^ (i >> 8) ^ (i >> 16));
    const uint32_t lengths[] = {0, 1, 127, 128, 129, 255, 256, 257, 513};
    for (size_t n = 0; n < sizeof lengths / sizeof *lengths; ++n) {
        uint32_t rows = lengths[n];
        memcpy(cache, original, cache_bytes);
        const size_t bytes = q35_kivi_snapshot_bytes(rows);
        unsigned char *saved = malloc(bytes ? bytes : 1), *again = malloc(bytes ? bytes : 1);
        assert(saved && again);
        q35_kivi_snapshot(saved, cache, capacity, rows);
        for (uint32_t layer = 0; layer < Q35_ATTENTION_LAYERS; ++layer) {
            for (uint32_t value = 0; value < 2; ++value) {
                size_t at = q35_kivi_offset(layer, value, capacity);
                memset(cache + at, 0x89, Q35_KIVI_TAIL_BYTES);
                if (value && rows >= 128 && rows % 128)
                    memset(cache + at + Q35_KIVI_TAIL_BYTES + (rows / 128 - 1) * Q35_KIVI_GROUP_BYTES,
                           0x89, Q35_KIVI_GROUP_BYTES);
            }
        }
        q35_kivi_restore(cache, saved, capacity, rows);
        q35_kivi_snapshot(again, cache, capacity, rows);
        assert(!memcmp(saved, again, bytes));
        for (uint32_t layer = 0; layer < Q35_ATTENTION_LAYERS; ++layer) {
            for (uint32_t value = 0; value < 2; ++value) {
                size_t offset = q35_kivi_offset(layer, value, capacity) + Q35_KIVI_TAIL_BYTES;
                uint32_t groups = rows / KIVI_GROUP;
                if (value && groups) --groups;
                assert(!memcmp(cache + offset, original + offset, groups * Q35_KIVI_GROUP_BYTES));
            }
        }
        free(again);
        free(saved);
    }
    free(original);
    free(cache);
    puts("Qwen KIVI residual and partial-block snapshots passed.");
    return 0;
}
