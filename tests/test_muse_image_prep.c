#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "muse_image_prep.h"

static int bytes(
    const char *path, const void *data, size_t count,
    size_t width) {
    FILE *file = fopen(path, "wb");
    if (!file || fwrite(data, width, count, file) != count ||
        fclose(file)) {
        if (file) fclose(file);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "size")) {
        uint32_t height, width, max_tokens, out_h, out_w;
        if (sscanf(argv[2], "%u", &height) != 1 ||
            sscanf(argv[3], "%u", &width) != 1 ||
            sscanf(argv[4], "%u", &max_tokens) != 1 ||
            muse_smart_resize(
                height, width, max_tokens, &out_h, &out_w))
            return 1;
        printf("%u %u\n", out_h, out_w);
        return 0;
    }
    if (argc == 8 && !strcmp(argv[1], "resize")) {
        uint32_t height, width, out_h, out_w;
        sscanf(argv[3], "%u", &height);
        sscanf(argv[4], "%u", &width);
        sscanf(argv[5], "%u", &out_h);
        sscanf(argv[6], "%u", &out_w);
        FILE *file = fopen(argv[2], "rb");
        if (!file) return 1;
        uint8_t *input = malloc((size_t)height * width * 3);
        if (!input ||
            fread(input, 3, (size_t)height * width, file) !=
                (size_t)height * width) return 1;
        fclose(file);
        uint8_t *output = muse_resize_lanczos(
            input, height, width, out_h, out_w);
        free(input);
        if (!output) return 1;
        int result = bytes(
            argv[7], output, (size_t)out_h * out_w * 3, 1);
        free(output);
        return result;
    }
    if (argc == 7 && !strcmp(argv[1], "prepare")) {
        uint32_t height, width, max_tokens, grid_h, grid_w;
        sscanf(argv[3], "%u", &height);
        sscanf(argv[4], "%u", &width);
        sscanf(argv[5], "%u", &max_tokens);
        FILE *file = fopen(argv[2], "rb");
        if (!file) return 1;
        uint8_t *input = malloc((size_t)height * width * 3);
        if (!input ||
            fread(input, 3, (size_t)height * width, file) !=
                (size_t)height * width) return 1;
        fclose(file);
        uint16_t *patches = muse_prepare_image(
            input, height, width, max_tokens, &grid_h, &grid_w);
        free(input);
        if (!patches) return 1;
        printf("%u %u\n", grid_h, grid_w);
        int result = bytes(
            argv[6], patches,
            (size_t)grid_h * grid_w * 3 *
                MUSE_IMAGE_TEMPORAL * MUSE_IMAGE_PATCH * MUSE_IMAGE_PATCH,
            2);
        free(patches);
        return result;
    }
    return 2;
}
