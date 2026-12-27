/*
 * The image preprocessing of the Qwen3.8 input frontend, for tests/test_qwen3_5_image_prep.py.
 *
 *   test_qwen3_5_image_prep resize IN.rgb HEIGHT WIDTH OUT_HEIGHT OUT_WIDTH OUT.rgb
 *   test_qwen3_5_image_prep size HEIGHT WIDTH MIN_PIXELS MAX_PIXELS          (prints "height width")
 *   test_qwen3_5_image_prep prepare IN.rgb HEIGHT WIDTH MIN_PIXELS MAX_PIXELS OUT.f16   (prints "grid_h grid_w")
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_image_prep.h"

static uint8_t *read_file(const char *path, size_t bytes) {
    uint8_t *data = malloc(bytes);
    FILE *file = fopen(path, "rb");
    if (!data || !file || fread(data, 1, bytes, file) != bytes) exit(1);
    fclose(file);
    return data;
}

static void write_file(const char *path, const void *data, size_t bytes) {
    FILE *file = fopen(path, "wb");
    if (!file || fwrite(data, 1, bytes, file) != bytes) exit(1);
    fclose(file);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (!strcmp(argv[1], "size") && argc == 6) {
        uint32_t h, w;
        if (q35_smart_resize((uint32_t)atoi(argv[2]), (uint32_t)atoi(argv[3]), 32, strtoull(argv[4], NULL, 10),
                             strtoull(argv[5], NULL, 10), &h, &w) != 0) return 1;
        printf("%u %u\n", h, w);
        return 0;
    }
    if (!strcmp(argv[1], "resize") && argc == 8) {
        const uint32_t h = (uint32_t)atoi(argv[3]), w = (uint32_t)atoi(argv[4]);
        uint8_t *out = q35_resize_bicubic(read_file(argv[2], (size_t)h * w * 3), h, w, (uint32_t)atoi(argv[5]),
                                          (uint32_t)atoi(argv[6]));
        if (!out) return 1;
        write_file(argv[7], out, (size_t)atoi(argv[5]) * atoi(argv[6]) * 3);
        return 0;
    }
    if (!strcmp(argv[1], "prepare") && argc == 8) {
        const uint32_t h = (uint32_t)atoi(argv[3]), w = (uint32_t)atoi(argv[4]);
        uint32_t grid_h, grid_w;
        uint16_t *patches = q35_prepare_image(read_file(argv[2], (size_t)h * w * 3), h, w, strtoull(argv[5], NULL, 10),
                                              strtoull(argv[6], NULL, 10), &grid_h, &grid_w);
        if (!patches) return 1;
        write_file(argv[7], patches, (size_t)grid_h * grid_w * 1536 * sizeof(uint16_t));
        printf("%u %u\n", grid_h, grid_w);
        return 0;
    }
    return 2;
}
