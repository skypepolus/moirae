/*
 * Runs the Qwen3.5 vision tower on patches and writes the image features as float32.
 *
 *   test_qwen3_5_vision LIB.metallib VISION.aot PATCHES.bin OUT.bin FRAMES GRID_H GRID_W [HEADS PATCH TEMPORAL MERGE GRID]
 *
 * PATCHES.bin holds FP16 [frames * grid_h * grid_w][patch values]. The last five arguments are the tower's
 * configuration (Qwen3.8's by default). tests/test_qwen3_5_vision.py compares OUT.bin with the NumPy reference.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "metal_bridge.h"
#include "qwen3_5_vision.h"
#include "qwen_precision.h"

static float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    float value;
    if (exponent == 0) value = ldexpf((float)mantissa, -24);
    else if (exponent == 31) value = mantissa ? NAN : INFINITY;
    else value = ldexpf((float)(mantissa | 1024), (int)exponent - 25);
    return sign ? -value : value;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s LIB VISION PATCHES OUT FRAMES GRID_H GRID_W [HEADS PATCH TEMPORAL MERGE GRID]\n", argv[0]);
        return 2;
    }
    const uint32_t frames = (uint32_t)atoi(argv[5]), grid_h = (uint32_t)atoi(argv[6]), grid_w = (uint32_t)atoi(argv[7]);
    Q35VisionConfig config = Q35_VISION_27B;
    if (argc >= 13) {
        config.heads = (uint32_t)atoi(argv[8]);
        config.patch = (uint32_t)atoi(argv[9]);
        config.temporal = (uint32_t)atoi(argv[10]);
        config.merge = (uint32_t)atoi(argv[11]);
        config.grid = (uint32_t)atoi(argv[12]);
    }
    const uint32_t patches = frames * grid_h * grid_w;
    if (metal_init() < 0 || metal_build_pipelines(argv[1]) < 0) return 1;
    Q35Vision *v = q35v_create(argv[2], &config, patches);
    if (!v) return 1;
    const size_t in_bytes = (size_t)patches * q35v_patch_values(v) * 2;
    const uint32_t tokens = patches / (config.merge * config.merge), width = q35v_out_hidden(v);
    uint16_t *input = malloc(in_bytes), *features = malloc((size_t)tokens * width * 2);
    FILE *in = fopen(argv[3], "rb");
    if (!in || fread(input, 1, in_bytes, in) != in_bytes) {
        fprintf(stderr, "cannot read %zu bytes of patches from %s\n", in_bytes, argv[3]);
        return 1;
    }
    fclose(in);
    /* A first pass warms the pipelines; the second is timed. */
    if (q35v_encode(v, input, frames, grid_h, grid_w, features) != 0) return 1;
    const double start = now();
    if (q35v_encode(v, input, frames, grid_h, grid_w, features) != 0) return 1;
    fprintf(stderr, "encoded %u patches into %u tokens in %.1f ms\n", patches, tokens, (now() - start) * 1000.0);
    FILE *out = fopen(argv[4], "wb");
    if (!out) return 1;
    for (size_t i = 0; i < (size_t)tokens * width; i++) {
        float x = half_to_float(features[i]);
        fwrite(&x, sizeof x, 1, out);
    }
    fclose(out);
    return 0;
}
