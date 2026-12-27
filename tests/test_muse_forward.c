#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "metal_bridge.h"
#include "muse_forward.h"
#include "muse_weights.h"
#include "qwen_precision.h"

void *map_readonly_aot_file(
    const char *filepath, size_t *out_size);

static int write_values(
    const char *path, const void *data, size_t values) {
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    int failed =
        fwrite(data, sizeof(uint16_t), values, file) != values ||
        fclose(file);
    return failed ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
                "usage: %s WEIGHTS NORM-OUTPUT LOGITS-OUTPUT TOKEN...\n",
                argv[0]);
        return 2;
    }
    uint32_t count = (uint32_t)(argc - 4);
    if (!count || count > MUSE_MAX_TOKENS) {
        fprintf(stderr, "invalid token count %u\n", count);
        return 2;
    }
    if (metal_init() || metal_build_pipelines(qwen_metallib_path)) {
        fprintf(stderr, "cannot initialize Metal\n");
        return 1;
    }
    size_t weights_size = 0;
    void *weights_map =
        map_readonly_aot_file(argv[1], &weights_size);
    if (!weights_map) return 1;
    MuseWeights weights;
    if (muse_map_weights(weights_map, weights_size, &weights)) return 1;
    void *weights_buffer =
        metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!weights_buffer) return 1;

    size_t kv_bytes = muse_kv_bytes(4096);
    void *kv_map = mmap(
        NULL, kv_bytes, PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANON, -1, 0);
    if (kv_map == MAP_FAILED) return 1;
    void *kv_buffer = metal_bind_buffer_no_copy(kv_map, kv_bytes);
    MuseForward *forward = kv_buffer
        ? muse_create(&weights, weights_buffer, kv_buffer, 4096)
        : NULL;
    void *tokens = metal_allocate_buffer(count * sizeof(uint32_t));
    void *logits = metal_allocate_buffer(MUSE_VOCAB * sizeof(uint16_t));
    if (!forward || !tokens || !logits) return 1;
    uint32_t chunk_limit = count;
    const char *configured_chunk = getenv("MUSE_TEST_CHUNK");
    if (configured_chunk && *configured_chunk) {
        char *end = NULL;
        unsigned long value = strtoul(configured_chunk, &end, 10);
        if (!end || *end || !value || value > count) return 2;
        chunk_limit = (uint32_t)value;
    }
    uint32_t *token_values = metal_buffer_contents(tokens);
    for (uint32_t index = 0; index < count; index++) {
        char *end = NULL;
        unsigned long value = strtoul(argv[index + 4], &end, 10);
        if (!end || *end || value >= MUSE_VOCAB) {
            fprintf(stderr, "invalid token %s\n", argv[index + 4]);
            return 2;
        }
        token_values[index] = (uint32_t)value;
    }
    uint16_t *all_norm = malloc(
        (size_t)count * MUSE_HIDDEN * sizeof *all_norm);
    if (!all_norm) return 1;
    uint32_t final_chunk = 0;
    for (uint32_t first = 0; first < count;) {
        const uint32_t chunk =
            count - first > chunk_limit ? chunk_limit : count - first;
        if (chunk == 1) {
            void *token = metal_allocate_buffer(sizeof(uint32_t));
            if (!token) return 1;
            *(uint32_t *)metal_buffer_contents(token) =
                token_values[first];
            metal_dispatch_embed(
                muse_hidden(forward), weights_buffer,
                weights.token_embd.offset, token, MUSE_HIDDEN,
                weights.token_embd.ggml_type);
        } else {
            metal_dispatch_embed_batched(
                muse_hidden(forward), weights_buffer,
                weights.token_embd.offset, tokens,
                (uint64_t)first * sizeof(uint32_t), chunk, MUSE_HIDDEN,
                weights.token_embd.ggml_type);
        }
        metal_barrier();
        muse_normalize_embeddings(forward, chunk);
        metal_barrier();
        muse_forward(forward, chunk, first);
        metal_commit_and_wait();
        memcpy(
            all_norm + (size_t)first * MUSE_HIDDEN,
            metal_buffer_contents(muse_norm(forward)),
            (size_t)chunk * MUSE_HIDDEN * sizeof *all_norm);
        first += chunk;
        final_chunk = chunk;
    }
    metal_dispatch_gemv_offset(
        logits, muse_norm(forward),
        (uint64_t)(final_chunk - 1) * MUSE_HIDDEN * sizeof(uint16_t),
        weights_buffer, weights.lm_head.offset, MUSE_HIDDEN, MUSE_VOCAB,
        0, 0, weights.lm_head.ggml_type);
    muse_softcap_logits(forward, logits);
    metal_commit_and_wait();
    if (write_values(
            argv[2], all_norm,
            (size_t)count * MUSE_HIDDEN) ||
        write_values(
            argv[3], metal_buffer_contents(logits), MUSE_VOCAB))
        return 1;
    return 0;
}
