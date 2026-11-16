#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "bitnet_weights.h"
#include "shm_ipc_protocol.h"

enum { F32 = 0, F16 = 1, TERNARY = 100 };

static int valid(const AOTTensorEntry *entry, size_t size, uint32_t type, uint64_t bytes) {
    return entry->ggml_type == type && entry->offset % PAGE_SIZE_BYTES == 0 && entry->offset <= size &&
           entry->size_bytes <= size - entry->offset && entry->size_bytes == bytes;
}

static void copy_ref(BnTensor *dst, const AOTTensorEntry *entry, size_t size, uint32_t type, uint64_t bytes) {
    if (!valid(entry, size, type, bytes)) return;
    dst->offset = entry->offset;
    dst->bytes = entry->size_bytes;
}

int bn_map_weights(void *map, size_t size, BnWeights *w) {
    if (!map || !w || size < sizeof(AOTWeightHeader)) return -1;
    memset(w, 0, sizeof(*w));
    const AOTWeightHeader *header = map;
    if (memcmp(header->magic, "AOTW", 4) || header->version != 1 ||
        header->num_tensors != BN_TENSORS || header->total_size > size ||
        (uint64_t)sizeof(*header) + (uint64_t)header->num_tensors * sizeof(AOTTensorEntry) > size) {
        fprintf(stderr, "[BitNet] incompatible AOT header\n");
        return -1;
    }
    const AOTTensorEntry *entries = (const AOTTensorEntry *)((const uint8_t *)map + sizeof(*header));
    const struct { const char *name; size_t field; uint64_t elements; } norms[] = {
        {"attn_norm.weight", offsetof(BnWeights, attention_norm), BN_HIDDEN},
        {"ffn_norm.weight", offsetof(BnWeights, ffn_norm), BN_HIDDEN},
#if BN_SUB_NORMS
        {"attn_sub_norm.weight", offsetof(BnWeights, attention_sub_norm), BN_HIDDEN},
        {"ffn_sub_norm.weight", offsetof(BnWeights, ffn_sub_norm), BN_MLP},
#endif
    };
    const struct { const char *name; size_t field; uint64_t rows, cols; } linears[] = {
        {"attn.q", offsetof(BnWeights, q), BN_HIDDEN, BN_HIDDEN}, {"attn.k", offsetof(BnWeights, k), BN_KV_WIDTH, BN_HIDDEN},
        {"attn.v", offsetof(BnWeights, v), BN_KV_WIDTH, BN_HIDDEN}, {"attn.o", offsetof(BnWeights, o), BN_HIDDEN, BN_HIDDEN},
        {"mlp.gate", offsetof(BnWeights, gate), BN_MLP, BN_HIDDEN}, {"mlp.up", offsetof(BnWeights, up), BN_MLP, BN_HIDDEN},
        {"mlp.down", offsetof(BnWeights, down), BN_HIDDEN, BN_MLP},
    };
    for (uint32_t i = 0; i < header->num_tensors; ++i) {
        const AOTTensorEntry *e = &entries[i];
        if (!strcmp(e->name, "token_embd.weight"))
            copy_ref(&w->token_embedding, e, size, F16, (uint64_t)BN_VOCAB * BN_HIDDEN * sizeof(uint16_t));
        else if (!strcmp(e->name, "output.weight"))
            copy_ref(&w->output, e, size, F16, (uint64_t)BN_VOCAB * BN_HIDDEN * sizeof(uint16_t));
        else if (!strcmp(e->name, "output_norm.weight"))
            copy_ref(&w->output_norm, e, size, F32, BN_HIDDEN * sizeof(float));
        else if (!strncmp(e->name, "blk.", 4)) {
            char *end;
            unsigned long layer = strtoul(e->name + 4, &end, 10);
            if (end == e->name + 4 || *end != '.' || layer >= BN_LAYERS) continue;
            const char *suffix = end + 1;
            for (size_t n = 0; n < sizeof(norms) / sizeof(norms[0]); ++n)
                if (!strcmp(suffix, norms[n].name))
                    copy_ref(&((BnTensor *)((uint8_t *)w + norms[n].field))[layer], e, size, F32,
                             norms[n].elements * sizeof(float));
            for (size_t l = 0; l < sizeof(linears) / sizeof(linears[0]); ++l) {
                size_t length = strlen(linears[l].name);
                if (strncmp(suffix, linears[l].name, length)) continue;
                BnTernary *linear = &((BnTernary *)((uint8_t *)w + linears[l].field))[layer];
                if (!strcmp(suffix + length, ".weight"))
                    copy_ref(&linear->weights, e, size, TERNARY,
                             linears[l].rows * (linears[l].cols / BN_MASK_BITS) * 2 * sizeof(uint32_t));
                else if (!strcmp(suffix + length, ".scale") && valid(e, size, F32, sizeof(float)))
                    memcpy(&linear->scale, (const uint8_t *)map + e->offset, sizeof(float));
            }
        }
    }
    if (BN_TIED_OUTPUT) w->output = w->token_embedding;
    if (!w->token_embedding.offset || !w->output.offset || !w->output_norm.offset) return -1;
    for (unsigned l = 0; l < BN_LAYERS; ++l) {
        const BnTernary *all[] = {&w->q[l], &w->k[l], &w->v[l], &w->o[l], &w->gate[l], &w->up[l], &w->down[l]};
        for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
            if (!all[i]->weights.offset || !(all[i]->scale > 0.0f)) return -1;
        if (!w->attention_norm[l].offset || !w->ffn_norm[l].offset) return -1;
        if (BN_SUB_NORMS && (!w->attention_sub_norm[l].offset || !w->ffn_sub_norm[l].offset)) return -1;
    }
    return 0;
}
