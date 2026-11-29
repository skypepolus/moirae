/*
 * Prints the rotary positions Q35Cursor gives a sequence, one "time row column" line per token.
 *
 *   test_qwen3_5_positions KINDS GRIDS [CHUNK]
 *
 * KINDS is a comma-separated 0 (text) or 1 (image token) per token; GRIDS the merged grid of each image,
 * "rows x columns" separated by commas ("2x2,1x3"). The tokens are walked CHUNK at a time (all at once by
 * default), as a prefill does, and the image runs are found again from the kinds. tests/test_qwen3_5_positions.py
 * compares the output with ananke/tools/qwen35_export/reference.py's mrope_positions.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_positions.h"

#define PAD 7u

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    uint32_t tokens[4096], count = 0;
    for (char *p = argv[1]; *p;) {
        tokens[count++] = strtoul(p, &p, 10) ? PAD : 1u;
        if (*p == ',') p++;
    }
    Q35Image images[64];
    uint64_t starts[64], lengths[64];
    uint32_t grids = 0;
    for (char *p = argv[2]; *p;) {
        images[grids].rows = (uint32_t)strtoul(p, &p, 10);
        if (*p == 'x') p++;
        images[grids++].columns = (uint32_t)strtoul(p, &p, 10);
        if (*p == ',') p++;
    }
    uint32_t runs = q35_find_runs(tokens, 0, count, PAD, starts, lengths, 64);
    if (runs != grids) {
        fprintf(stderr, "%u runs of image tokens but %u grids\n", runs, grids);
        return 1;
    }
    for (uint32_t i = 0; i < runs; i++) {
        images[i].first = starts[i];
        if (lengths[i] != Q35_IMAGE_TOKENS(&images[i])) {
            fprintf(stderr, "run %u has %llu tokens, its grid %llu\n", i, (unsigned long long)lengths[i],
                    (unsigned long long)Q35_IMAGE_TOKENS(&images[i]));
            return 1;
        }
    }
    const uint32_t chunk = argc > 3 ? (uint32_t)atoi(argv[3]) : count;
    Q35Cursor cursor;
    q35_cursor_init(&cursor, images, grids);
    int32_t out[3 * 4096];
    for (uint32_t done = 0; done < count; done += chunk) {
        const uint32_t n = count - done < chunk ? count - done : chunk;
        q35_cursor_next(&cursor, n, out);
        for (uint32_t i = 0; i < n; i++) printf("%d %d %d\n", out[3 * i], out[3 * i + 1], out[3 * i + 2]);
    }
    return 0;
}
