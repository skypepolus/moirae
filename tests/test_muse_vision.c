#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_image.h"
#include "muse_vision.h"

static float half_to_float(uint16_t value) {
    _Float16 decoded;
    memcpy(&decoded, &value, sizeof decoded);
    return (float)decoded;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(
            stderr,
            "usage: %s LIB VISION PATCHES GRID_H GRID_W OUTPUT\n",
            argv[0]);
        return 2;
    }
    const uint32_t grid_h = (uint32_t)strtoul(argv[4], NULL, 10);
    const uint32_t grid_w = (uint32_t)strtoul(argv[5], NULL, 10);
    const uint64_t patches = (uint64_t)grid_h * grid_w;
    if (!grid_h || !grid_w || patches > MUSE_MAX_IMAGE_PATCHES) {
        fprintf(stderr, "invalid Muse vision grid\n");
        return 2;
    }
    if (metal_init() || metal_build_pipelines(argv[1])) return 1;
    MuseVision *vision = musev_create(argv[2], (uint32_t)patches);
    if (!vision) return 1;
    const size_t input_bytes =
        (size_t)patches * musev_patch_values(vision) * 2;
    const size_t feature_count =
        (size_t)patches /
        (2 * 2);
    uint16_t *input = malloc(input_bytes);
    uint16_t *output =
        malloc(feature_count * musev_output_width(vision) * 2);
    FILE *source = input ? fopen(argv[3], "rb") : NULL;
    int valid =
        input && output && source &&
        fread(input, 1, input_bytes, source) == input_bytes &&
        !musev_encode(
            vision, input, grid_h, grid_w, output);
    if (source) fclose(source);
    if (!valid) {
        fprintf(stderr, "cannot encode Muse vision input\n");
        free(input);
        free(output);
        return 1;
    }
    FILE *destination = fopen(argv[6], "wb");
    if (!destination) return 1;
    for (size_t index = 0;
         index < feature_count * musev_output_width(vision);
         index++) {
        const float value = half_to_float(output[index]);
        if (fwrite(&value, sizeof value, 1, destination) != 1) {
            fclose(destination);
            return 1;
        }
    }
    fclose(destination);
    free(input);
    free(output);
    return 0;
}
