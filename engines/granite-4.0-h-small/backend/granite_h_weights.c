#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "granite_h_weights.h"
#include "shm_ipc_protocol.h"

/* GGML types, plus MATRIX for tensors that may be FP16 or quantized. */
enum { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q6_K = 14, MATRIX = 1000 };

static void copy_ref(GhTensor *dst, const AOTTensorEntry *entry, size_t size, uint32_t type, uint64_t elements) {
    uint32_t stored = entry->ggml_type;
    int k_quant = stored == Q4_K || stored == Q6_K;
    if (type == MATRIX ? stored != F16 && stored != Q8_0 && !k_quant : stored != type) return;
    uint64_t bytes = stored == Q8_0 ? elements / 32 * 34 : stored == Q4_K ? elements / 256 * 144 :
                     stored == Q6_K ? elements / 256 * 210 : elements * (stored == F16 ? sizeof(uint16_t) : sizeof(float));
    if (entry->offset % PAGE_SIZE_BYTES || entry->offset > size || entry->size_bytes > size - entry->offset ||
        entry->size_bytes != bytes) return;
    dst->offset = entry->offset;
    dst->bytes = entry->size_bytes;
    dst->q8 = stored == Q8_0;
    dst->kq = k_quant ? stored : 0;
}

int gh_map_weights(void *map, size_t size, GhWeights *w) {
    if (!map || !w || size < sizeof(AOTWeightHeader)) return -1;
    memset(w, 0, sizeof(*w));
    const AOTWeightHeader *header = map;
    if (memcmp(header->magic, "AOTW", 4) || header->version != 1 ||
        header->num_tensors != GH_TENSORS || header->total_size > size ||
        (uint64_t)sizeof(*header) + (uint64_t)header->num_tensors * sizeof(AOTTensorEntry) > size) {
        fprintf(stderr, GH_TAG " incompatible AOT header\n");
        return -1;
    }
    const AOTTensorEntry *entries = (const AOTTensorEntry *)((const uint8_t *)map + sizeof(*header));
    const uint64_t H = GH_HIDDEN, I = GH_MAMBA_INNER;
    /* Per-layer tensors: AOT suffix, field, element type, element count. */
    const struct { const char *suffix; size_t field; uint32_t type; uint64_t elements; } layer_tensors[] = {
#define T(name, field, type, elements) {name, offsetof(GhWeights, field), type, elements}
        T("attn_norm.weight", attention_norm, F16, H), T("ffn_norm.weight", ffn_norm, F16, H),
        T("moe.router.weight", router, F16, GH_EXPERTS * H),
        T("moe.in.weight", expert_in, MATRIX, (uint64_t)GH_EXPERTS * 2 * GH_EXPERT_WIDTH * H),
        T("moe.out.weight", expert_out, MATRIX, (uint64_t)GH_EXPERTS * H * GH_EXPERT_WIDTH),
        T("shared.in.weight", shared_in, MATRIX, 2 * GH_SHARED_WIDTH * H),
        T("shared.out.weight", shared_out, MATRIX, H * GH_SHARED_WIDTH),
        T("attn.q.weight", q, MATRIX, (uint64_t)GH_ATTENTION_WIDTH * GH_ATTENTION_INPUT),
        T("attn.k.weight", k, MATRIX, (uint64_t)GH_KV_WIDTH * GH_ATTENTION_INPUT),
        T("attn.v.weight", v, MATRIX, (uint64_t)GH_KV_WIDTH * GH_ATTENTION_INPUT),
        T("attn.o.weight", o, MATRIX, H * GH_ATTENTION_WIDTH),
        T("shared.norm.weight", shared_norm, F16, GH_ATTENTION_INPUT),
        T("shared.ffn_norm.weight", shared_ffn_norm, F16, H),
        T("linear.weight", linear, MATRIX, H * H),
        T("adapter.a.weight", adapter_a, MATRIX, GH_ADAPTER_RANK * H),
        T("adapter.b.weight", adapter_b, MATRIX, (uint64_t)2 * GH_SHARED_WIDTH * GH_ADAPTER_RANK),
        T("mamba.in.weight", mamba_in, MATRIX, GH_MAMBA_PROJ * H), T("mamba.out.weight", mamba_out, MATRIX, H * I),
#if GH_MAMBA1
        T("mamba.x.weight", mamba_x, MATRIX, GH_MAMBA_X_PROJ * I),
        T("mamba.dt.weight", mamba_dt, MATRIX, I * GH_MAMBA_DT_RANK),
        T("mamba.dt.bias", dt_bias, F32, I),
        T("mamba.dt_norm.weight", dt_norm, F16, GH_MAMBA_DT_RANK),
        T("mamba.b_norm.weight", b_norm, F16, GH_MAMBA_STATE),
        T("mamba.c_norm.weight", c_norm, F16, GH_MAMBA_STATE),
#else
        T("mamba.norm.weight", mamba_norm, F16, I),
        T("mamba.dt_bias", dt_bias, F32, GH_MAMBA_HEADS),
#endif
        T("mamba.conv.weight", conv_weight, F32, GH_MAMBA_CONV_DIM * GH_MAMBA_TAPS),
        T("mamba.conv.bias", conv_bias, F32, GH_MAMBA_CONV_DIM),
        T("mamba.a_log", a_log, F32, GH_MAMBA_A_VALUES), T("mamba.d", d, F32, GH_MAMBA_D_VALUES),
#undef T
    };
    const size_t layer_tensor_count = sizeof(layer_tensors) / sizeof(layer_tensors[0]);
    for (uint32_t i = 0; i < header->num_tensors; ++i) {
        const AOTTensorEntry *e = &entries[i];
        if (!strcmp(e->name, "token_embd.weight")) copy_ref(&w->token_embedding, e, size, MATRIX, GH_VOCAB * H);
        else if (!strcmp(e->name, "output_norm.weight")) copy_ref(&w->output_norm, e, size, F16, H);
        else if (!GH_TIED_OUTPUT && !strcmp(e->name, "output.weight")) copy_ref(&w->output, e, size, MATRIX, GH_VOCAB * H);
        else if (!strncmp(e->name, "blk.", 4)) {
            char *end;
            unsigned long layer = strtoul(e->name + 4, &end, 10);
            if (end == e->name + 4 || *end != '.' || layer >= GH_LAYERS) continue;
            for (size_t t = 0; t < layer_tensor_count; ++t)
                if (!strcmp(end + 1, layer_tensors[t].suffix)) {
                    GhTensor *field = (GhTensor *)((uint8_t *)w + layer_tensors[t].field);
                    copy_ref(&field[layer], e, size, layer_tensors[t].type, layer_tensors[t].elements);
                }
        }
    }
    if (GH_TIED_OUTPUT) w->output = w->token_embedding;
    if (!w->token_embedding.offset || !w->output_norm.offset || !w->output.offset) return -1;
    for (unsigned l = 0; l < GH_LAYERS; ++l) {
        if (!w->attention_norm[l].offset) return -1;
        if (GH_HAS_FFN && !w->ffn_norm[l].offset) return -1;
        if (GH_LAYER_HAS_MOE(l) && (!w->router[l].offset || !w->expert_in[l].offset || !w->expert_out[l].offset))
            return -1;
        if (GH_LAYER_HAS_MLP(l) && (!w->shared_in[l].offset || !w->shared_out[l].offset)) return -1;
        if (GH_IS_HYBRID(l)) {
            unsigned block = GH_BLOCK_LAYER(GH_HYBRID_SLOT(l));
            if (!w->linear[l].offset || !w->adapter_a[l].offset || !w->adapter_b[l].offset ||
                !w->q[block].offset || !w->k[block].offset || !w->v[block].offset || !w->o[block].offset ||
                !w->shared_norm[block].offset || !w->shared_ffn_norm[block].offset ||
                !w->shared_in[block].offset || !w->shared_out[block].offset) return -1;
        }
        if (GH_IS_ATTENTION(l)) {
            if (!w->q[l].offset || !w->k[l].offset || !w->v[l].offset || !w->o[l].offset) return -1;
        } else if (!w->mamba_in[l].offset || !w->mamba_out[l].offset ||
                   !w->conv_weight[l].offset || !w->conv_bias[l].offset || !w->a_log[l].offset ||
                   !w->d[l].offset || !w->dt_bias[l].offset) return -1;
        else if (GH_MAMBA1 ? !w->mamba_x[l].offset || !w->mamba_dt[l].offset || !w->dt_norm[l].offset ||
                             !w->b_norm[l].offset || !w->c_norm[l].offset
                           : !w->mamba_norm[l].offset) return -1;
    }
    return 0;
}
