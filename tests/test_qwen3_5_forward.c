/*
 * Runs the Qwen3.5 forward pass on a prompt and writes the logits of every position as float32.
 *
 *   test_qwen3_5_forward LIB.metallib WEIGHTS.aot OUT.bin TOKENS [SPLIT [POSITIONS.bin OVERRIDES.bin ROWS]]
 *
 * TOKENS is comma-separated. The first SPLIT tokens (all of them by default) go through one batched pass and
 * each later token through a pass of its own, which checks that the convolution and delta-rule state carry
 * from one pass to the next. POSITIONS.bin holds int32 [tokens][time, row, column] rotary positions (text
 * positions by default), and OVERRIDES.bin FP16 rows that replace the embeddings of the tokens listed in ROWS
 * (comma-separated token indices), as image features do. tests/test_qwen3_5_forward.py compares OUT.bin with
 * the NumPy reference.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "qwen3_5_forward.h"
#include "qwen_precision.h"

void *map_readonly_aot_file(const char *path, size_t *size);

static float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
    float value;
    if (exponent == 0) value = ldexpf((float)mantissa, -24);
    else if (exponent == 31) value = mantissa ? NAN : INFINITY;
    else value = ldexpf((float)(mantissa | 1024), (int)exponent - 25);
    return sign ? -value : value;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s LIB WEIGHTS OUT TOKENS [SPLIT]\n", argv[0]);
        return 2;
    }
    uint32_t tokens[Q35_MAX_TOKENS], count = 0;
    for (char *p = argv[4]; *p;) {
        tokens[count++] = (uint32_t)strtoul(p, &p, 10);
        if (*p == ',') p++;
    }
    uint32_t split = argc > 5 ? (uint32_t)atoi(argv[5]) : count;
    if (split == 0 || split > count) split = count;
    int32_t *positions = malloc((size_t)count * 3 * sizeof *positions);
    for (uint32_t i = 0; i < count; i++) positions[3 * i] = positions[3 * i + 1] = positions[3 * i + 2] = (int32_t)i;
    if (argc > 6) {
        FILE *file = fopen(argv[6], "rb");
        if (!file || fread(positions, sizeof *positions, (size_t)count * 3, file) != (size_t)count * 3) return 1;
        fclose(file);
    }
    uint32_t rows[Q35_MAX_TOKENS], row_count = 0;
    void *features = NULL;
    for (char *p = argc > 8 ? argv[8] : ""; *p;) {
        rows[row_count++] = (uint32_t)strtoul(p, &p, 10);
        if (*p == ',') p++;
    }

    size_t size = 0;
    void *map = map_readonly_aot_file(argv[2], &size);
    if (!map || metal_init() < 0 || metal_build_pipelines(argv[1]) < 0) return 1;
    if (row_count) {
        const size_t bytes = (size_t)row_count * Q35_HIDDEN * sizeof(uint16_t);
        features = metal_allocate_buffer(bytes);
        FILE *file = fopen(argv[7], "rb");
        if (!features || !file || fread(metal_buffer_contents(features), 1, bytes, file) != bytes) return 1;
        fclose(file);
    }
    void *weights_buffer = metal_bind_buffer_no_copy(map, size);
    Q35Weights *weights = malloc(sizeof *weights);
    if (!weights_buffer || q35_map_weights(map, size, weights) != 0) return 1;
    const uint32_t context = 256;
    void *kv = metal_allocate_buffer(q35_kv_bytes(context));
    Q35Forward *f = q35_create(weights, weights_buffer, kv, context);
    void *ids = metal_allocate_buffer(Q35_MAX_TOKENS * sizeof(uint32_t));
    void *logits = metal_allocate_buffer((size_t)Q35_VOCAB * sizeof(uint16_t));
    if (!f || !kv || !ids || !logits) return 1;

    FILE *out = fopen(argv[3], "wb");
    if (!out) return 1;
    uint32_t done = 0;
    while (done < count) {
        uint32_t chunk = done == 0 ? split : 1;
        memcpy(metal_buffer_contents(ids), tokens + done, chunk * sizeof(uint32_t));
        metal_dispatch_embed_batched(q35_hidden(f), weights_buffer, weights->token_embd.offset, ids, 0, chunk,
                                     Q35_HIDDEN, weights->token_embd.ggml_type);
        metal_barrier();
        for (uint32_t r = 0; r < row_count; r++)
            if (rows[r] >= done && rows[r] < done + chunk)
                q35_copy_rows(f, features, (uint64_t)r * Q35_HIDDEN * sizeof(uint16_t), rows[r] - done, 1);
        metal_barrier();
        q35_forward(f, chunk, done, positions + 3 * (size_t)done);
        for (uint32_t row = 0; row < chunk; row++) {
            metal_dispatch_gemv_offset(logits, q35_norm(f), (uint64_t)row * Q35_HIDDEN * sizeof(uint16_t),
                                       weights_buffer, weights->lm_head.offset, Q35_HIDDEN, Q35_VOCAB, 0, 0,
                                       weights->lm_head.ggml_type);
            metal_commit_and_wait();
            const uint16_t *values = metal_buffer_contents(logits);
            for (uint32_t v = 0; v < Q35_VOCAB; v++) {
                float x = half_to_float(values[v]);
                fwrite(&x, sizeof x, 1, out);
            }
        }
        done += chunk;
    }
    fclose(out);
    return 0;
}
