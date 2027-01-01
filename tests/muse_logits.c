/*
 * Next-token logits of a Muse build along a fixed token history, for comparing builds on the same text.
 *
 *   muse_logits WEIGHTS TOKENS OUTPUT [STRIDE]
 *
 * TOKENS holds little-endian uint32 token IDs. The history goes through the prompt path in chunks of
 * MUSE_MAX_TOKENS (MUSE_TEST_CHUNK selects fewer), and OUTPUT receives the FP16 logits after every
 * STRIDE-th position, MUSE_VOCAB values each, as the engine would sample them.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

#include "metal_bridge.h"
#include "muse_forward.h"
#include "muse_weights.h"
#include "qwen_precision.h"

void *map_readonly_aot_file(const char *filepath, size_t *out_size);

int main(int argc, char **argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "usage: %s WEIGHTS TOKENS OUTPUT [STRIDE]\n", argv[0]);
        return 2;
    }
    const uint32_t stride = argc == 5 ? (uint32_t)strtoul(argv[4], NULL, 10) : 1;
    FILE *source = fopen(argv[2], "rb");
    if (!source || fseek(source, 0, SEEK_END)) return 2;
    const long bytes = ftell(source);
    rewind(source);
    const uint32_t count = (uint32_t)(bytes / 4);
    uint32_t *ids = malloc(bytes > 0 ? (size_t)bytes : 1);
    if (!stride || bytes <= 0 || bytes % 4 || !ids ||
        fread(ids, 4, count, source) != count) {
        fprintf(stderr, "cannot read tokens from %s\n", argv[2]);
        return 2;
    }
    fclose(source);
    for (uint32_t index = 0; index < count; index++) {
        if (ids[index] >= MUSE_VOCAB) {
            fprintf(stderr, "token %u at %u is outside the vocabulary\n", ids[index], index);
            return 2;
        }
    }
    uint32_t limit = MUSE_MAX_TOKENS;
    const char *configured = getenv("MUSE_TEST_CHUNK");
    if (configured && *configured) {
        char *end = NULL;
        const unsigned long value = strtoul(configured, &end, 10);
        if (!end || *end || !value || value > MUSE_MAX_TOKENS) return 2;
        limit = (uint32_t)value;
    }

    if (metal_init() || metal_build_pipelines(qwen_metallib_path)) {
        fprintf(stderr, "cannot initialize Metal\n");
        return 1;
    }
    size_t weights_size = 0;
    void *weights_map = map_readonly_aot_file(argv[1], &weights_size);
    MuseWeights weights;
    if (!weights_map || muse_map_weights(weights_map, weights_size, &weights)) return 1;
    void *weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    const size_t kv_bytes = muse_kv_bytes(count);
    void *kv_map = mmap(NULL, kv_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    void *kv_buffer = kv_map != MAP_FAILED ? metal_bind_buffer_no_copy(kv_map, kv_bytes) : NULL;
    MuseForward *forward = weights_buffer && kv_buffer
        ? muse_create(&weights, weights_buffer, kv_buffer, count) : NULL;
    void *tokens = metal_allocate_buffer(MUSE_MAX_TOKENS * sizeof(uint32_t));
    void *logits = metal_allocate_buffer(MUSE_VOCAB * sizeof(uint16_t));
    FILE *output = fopen(argv[3], "wb");
    if (!forward || !tokens || !logits || !output) {
        fprintf(stderr, "cannot prepare the Muse forward pass\n");
        return 1;
    }

    for (uint32_t first = 0; first < count;) {
        const uint32_t chunk = count - first > limit ? limit : count - first;
        uint32_t *staged = metal_buffer_contents(tokens);
        for (uint32_t index = 0; index < chunk; index++) staged[index] = ids[first + index];
        if (chunk == 1) {
            metal_dispatch_embed(
                muse_hidden(forward), weights_buffer, weights.token_embd.offset, tokens,
                MUSE_HIDDEN, weights.token_embd.ggml_type);
        } else {
            metal_dispatch_embed_batched(
                muse_hidden(forward), weights_buffer, weights.token_embd.offset, tokens, 0, chunk,
                MUSE_HIDDEN, weights.token_embd.ggml_type);
        }
        metal_barrier();
        muse_normalize_embeddings(forward, chunk);
        metal_barrier();
        muse_forward(forward, chunk, first);
        for (uint32_t row = 0; row < chunk; row++) {
            if ((first + row + 1) % stride) continue;
            muse_lm_head(forward, logits, row);
            muse_softcap_logits(forward, logits);
            metal_commit_and_wait();
            if (fwrite(metal_buffer_contents(logits), sizeof(uint16_t), MUSE_VOCAB, output) != MUSE_VOCAB)
                return 1;
        }
        /* The next chunk reuses the token buffer. */
        metal_commit_and_wait();
        first += chunk;
    }
    return fclose(output) ? 1 : 0;
}
