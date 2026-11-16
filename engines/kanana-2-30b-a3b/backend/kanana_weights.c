#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "kanana_config.h"
#include "kanana_weights.h"
#include "shm_ipc_protocol.h"

static int copy_ref(KananaTensor *dst, const AOTTensorEntry *entry, size_t size) {
    /* FP16 (1), or GGML Q8_0 (8), Q4_K (12) or Q6_K (14). */
    uint32_t type = entry->ggml_type;
    if ((type != 1 && type != 8 && type != 12 && type != 14) || entry->offset % PAGE_SIZE_BYTES ||
        entry->offset > size || entry->size_bytes > size - entry->offset) {
        return -1;
    }
    dst->offset = entry->offset;
    dst->bytes = entry->size_bytes;
    dst->q8 = type == 8;
    dst->kq = type == 12 || type == 14 ? type : 0;
    return 0;
}

static int layer_suffix(const char *name, const char *suffix, unsigned *layer) {
    char *end;
    if (strncmp(name, "blk.", 4)) return 0;
    unsigned long value = strtoul(name + 4, &end, 10);
    if (end == name + 4 || *end != '.' || value >= KANANA_LAYERS) return 0;
    if (strcmp(end + 1, suffix)) return 0;
    *layer = (unsigned)value;
    return 1;
}

static int expert_suffix(const char *name, const char *suffix, unsigned *layer, unsigned *expert) {
    char *end;
    if (strncmp(name, "blk.", 4)) return 0;
    unsigned long l = strtoul(name + 4, &end, 10);
    if (end == name + 4 || strncmp(end, ".moe.e", 6)) return 0;
    unsigned long e = strtoul(end + 6, &end, 10);
    if (*end != '.' || l == 0 || l >= KANANA_LAYERS || e >= KANANA_ROUTED_EXPERTS ||
        strcmp(end + 1, suffix)) return 0;
    *layer = (unsigned)l;
    *expert = (unsigned)e;
    return 1;
}

int kanana_map_weights(void *map, size_t size, KananaWeights *w) {
    if (!map || !w || size < sizeof(AOTWeightHeader)) return -1;
    memset(w, 0, sizeof(*w));
    const AOTWeightHeader *header = map;
    if (memcmp(header->magic, "AOTW", 4) || header->version != 1 ||
        header->num_tensors != KANANA_TENSORS || header->total_size > size) {
        fprintf(stderr, "[Kanana-2] incompatible AOT header\n");
        return -1;
    }
    const AOTTensorEntry *entries =
        (const AOTTensorEntry *)((const uint8_t *)map + sizeof(*header));
    if ((uint64_t)sizeof(*header) + (uint64_t)header->num_tensors * sizeof(*entries) > size)
        return -1;
    for (uint32_t i = 0; i < header->num_tensors; ++i) {
        const AOTTensorEntry *e = &entries[i];
        unsigned layer, expert;
        if (!strcmp(e->name, "token_embd.weight")) copy_ref(&w->token_embedding, e, size);
        else if (!strcmp(e->name, "output_norm.weight")) copy_ref(&w->output_norm, e, size);
        else if (!strcmp(e->name, "output.weight")) copy_ref(&w->output, e, size);
        else if (layer_suffix(e->name, "attn_norm.weight", &layer))
            copy_ref(&w->attention_norm[layer], e, size);
        else if (layer_suffix(e->name, "ffn_norm.weight", &layer))
            copy_ref(&w->ffn_norm[layer], e, size);
        else if (layer_suffix(e->name, "attn.q.weight", &layer))
            copy_ref(&w->q[layer], e, size);
        else if (layer_suffix(e->name, "attn.kv_a.weight", &layer))
            copy_ref(&w->kv_a[layer], e, size);
        else if (layer_suffix(e->name, "attn.kv_norm.weight", &layer))
            copy_ref(&w->kv_norm[layer], e, size);
        else if (layer_suffix(e->name, "attn.kv_b.weight", &layer))
            copy_ref(&w->kv_b[layer], e, size);
        else if (layer_suffix(e->name, "attn.o.weight", &layer))
            copy_ref(&w->o[layer], e, size);
        else if (!strcmp(e->name, "blk.0.mlp.gate.weight")) copy_ref(&w->dense_gate, e, size);
        else if (!strcmp(e->name, "blk.0.mlp.up.weight")) copy_ref(&w->dense_up, e, size);
        else if (!strcmp(e->name, "blk.0.mlp.down.weight")) copy_ref(&w->dense_down, e, size);
        else if (layer_suffix(e->name, "moe.router.weight", &layer) && layer)
            copy_ref(&w->router[layer], e, size);
        else if (layer_suffix(e->name, "moe.router.bias", &layer) && layer)
            copy_ref(&w->router_bias[layer], e, size);
        else if (layer_suffix(e->name, "moe.shared.gate.weight", &layer) && layer)
            copy_ref(&w->shared_gate[layer], e, size);
        else if (layer_suffix(e->name, "moe.shared.up.weight", &layer) && layer)
            copy_ref(&w->shared_up[layer], e, size);
        else if (layer_suffix(e->name, "moe.shared.down.weight", &layer) && layer)
            copy_ref(&w->shared_down[layer], e, size);
        else if (expert_suffix(e->name, "gate.weight", &layer, &expert))
            copy_ref(&w->expert_gate[layer][expert], e, size);
        else if (expert_suffix(e->name, "up.weight", &layer, &expert))
            copy_ref(&w->expert_up[layer][expert], e, size);
        else if (expert_suffix(e->name, "down.weight", &layer, &expert))
            copy_ref(&w->expert_down[layer][expert], e, size);
    }
    if (!w->token_embedding.offset || !w->output_norm.offset || !w->output.offset ||
        !w->dense_gate.offset || !w->dense_up.offset || !w->dense_down.offset) return -1;
    /* The kernels read these as FP16 only. */
    if ((w->output_norm.q8 || w->output_norm.kq)) return -1;
    for (unsigned l = 0; l < sizeof(w->q) / sizeof(w->q[0]); ++l)
        if ((w->attention_norm[l].q8 || w->attention_norm[l].kq) || (w->ffn_norm[l].q8 || w->ffn_norm[l].kq) || (w->kv_norm[l].q8 || w->kv_norm[l].kq) || (w->kv_b[l].q8 || w->kv_b[l].kq) ||
            (w->router[l].q8 || w->router[l].kq) || (w->router_bias[l].q8 || w->router_bias[l].kq)) return -1;
    for (unsigned l = 0; l < KANANA_LAYERS; ++l) {
        if (!w->attention_norm[l].offset || !w->ffn_norm[l].offset || !w->q[l].offset ||
            !w->kv_a[l].offset || !w->kv_norm[l].offset || !w->kv_b[l].offset || !w->o[l].offset)
            return -1;
        if (l) for (unsigned e = 0; e < KANANA_ROUTED_EXPERTS; ++e)
            if (!w->router[l].offset || !w->router_bias[l].offset || !w->shared_gate[l].offset || !w->shared_up[l].offset ||
                !w->shared_down[l].offset || !w->expert_gate[l][e].offset ||
                !w->expert_up[l][e].offset || !w->expert_down[l][e].offset) return -1;
    }
    return 0;
}
