#include "qwen3_5_weights.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shm_ipc_protocol.h"

#define PAGE 16384u

enum { GGML_F32 = 0, GGML_F16 = 1 };

static const struct {
    const char *name;
    size_t field;
    int attention, delta; /* which kinds of layer have it */
} LAYER_TENSORS[] = {
    {"attn_norm.weight", offsetof(Q35Layer, attn_norm), 1, 1}, {"ffn_norm.weight", offsetof(Q35Layer, ffn_norm), 1, 1},
    {"ffn_gate.weight", offsetof(Q35Layer, ffn_gate), 1, 1},   {"ffn_up.weight", offsetof(Q35Layer, ffn_up), 1, 1},
    {"ffn_down.weight", offsetof(Q35Layer, ffn_down), 1, 1},
    {"attn_q.weight", offsetof(Q35Layer, q), 1, 0},            {"attn_gate.weight", offsetof(Q35Layer, gate), 1, 0},
    {"attn_k.weight", offsetof(Q35Layer, k), 1, 0},            {"attn_v.weight", offsetof(Q35Layer, v), 1, 0},
    {"attn_output.weight", offsetof(Q35Layer, output), 1, 0}, {"attn_q_norm.weight", offsetof(Q35Layer, q_norm), 1, 0},
    {"attn_k_norm.weight", offsetof(Q35Layer, k_norm), 1, 0},
    {"ssm_qkv.weight", offsetof(Q35Layer, qkv), 0, 1},         {"ssm_z.weight", offsetof(Q35Layer, z), 0, 1},
    {"ssm_out.weight", offsetof(Q35Layer, out), 0, 1},         {"ssm_alpha.weight", offsetof(Q35Layer, alpha), 0, 1},
    {"ssm_beta.weight", offsetof(Q35Layer, beta), 0, 1},       {"ssm_conv1d.weight", offsetof(Q35Layer, conv), 0, 1},
    {"ssm_decay", offsetof(Q35Layer, decay), 0, 1},            {"ssm_dt_bias", offsetof(Q35Layer, dt_bias), 0, 1},
    {"ssm_norm.weight", offsetof(Q35Layer, norm), 0, 1},
};

/* Checks a vector's type and size. */
static int expect(const TensorRef *t, const char *what, size_t values, int type, int layer) {
    size_t width = type == GGML_F32 ? 4 : 2;
    if (t->ggml_type != (uint32_t)type || t->size_bytes != values * width) {
        fprintf(stderr, "[Weights] Fatal: %s of layer %d must be %zu %s values.\n", what, layer, values,
                type == GGML_F32 ? "FP32" : "FP16");
        return -1;
    }
    return 0;
}

int q35_map_weights(void *weights_map, size_t total_size, Q35Weights *model) {
    if (!weights_map || !model) return -1;
    memset(model, 0, sizeof *model);
    const AOTWeightHeader *header = weights_map;
    if (strncmp(header->magic, "AOTW", 4) != 0) {
        fprintf(stderr, "[Weights] Error: Magic 'AOTW' mismatch.\n");
        return -1;
    }
    if (header->total_size > total_size) {
        fprintf(stderr, "[Weights] Error: Header total_size (%llu) exceeds file size (%zu).\n", header->total_size,
                total_size);
        return -1;
    }
    const AOTTensorEntry *entries = (const AOTTensorEntry *)((const uint8_t *)weights_map + sizeof(AOTWeightHeader));
    uint32_t mapped = 0;
    for (uint32_t i = 0; i < header->num_tensors; i++) {
        const AOTTensorEntry *e = &entries[i];
        if (e->offset + e->size_bytes > total_size || e->offset % PAGE != 0) {
            fprintf(stderr, "[Weights] Fatal: Tensor %s is outside the file or not 16 KB aligned.\n", e->name);
            return -1;
        }
        TensorRef ref;
        memset(&ref, 0, sizeof ref);
        strncpy(ref.name, e->name, sizeof ref.name - 1);
        ref.offset = e->offset;
        ref.size_bytes = e->size_bytes;
        ref.ggml_type = e->ggml_type;
        ref.host_ptr = (uint8_t *)weights_map + e->offset;
        if (!strcmp(e->name, "token_embd.weight")) {
            model->token_embd = ref;
            mapped++;
        } else if (!strcmp(e->name, "output_norm.weight")) {
            model->output_norm = ref;
            mapped++;
        } else if (!strcmp(e->name, "output.weight")) {
            model->lm_head = ref;
            mapped++;
        } else if (!strncmp(e->name, "blk.", 4)) {
            int layer = -1, used = 0;
            if (sscanf(e->name, "blk.%d.%n", &layer, &used) < 1 || used == 0 || layer < 0 || layer >= Q35_LAYERS) {
                fprintf(stderr, "[Weights] Fatal: unexpected tensor %s.\n", e->name);
                return -1;
            }
            const char *sub = e->name + used;
            int found = 0;
            for (size_t t = 0; t < sizeof LAYER_TENSORS / sizeof *LAYER_TENSORS; t++) {
                if (strcmp(sub, LAYER_TENSORS[t].name) == 0) {
                    *(TensorRef *)((uint8_t *)&model->layers[layer] + LAYER_TENSORS[t].field) = ref;
                    mapped++;
                    found = 1;
                    break;
                }
            }
            if (!found) {
                fprintf(stderr, "[Weights] Fatal: unexpected tensor %s.\n", e->name);
                return -1;
            }
        } else {
            fprintf(stderr, "[Weights] Fatal: unexpected tensor %s.\n", e->name);
            return -1;
        }
    }

    if (!model->token_embd.size_bytes || !model->output_norm.size_bytes || !model->lm_head.size_bytes) {
        fprintf(stderr, "[Weights] Fatal: missing the embedding, the final norm or the output matrix.\n");
        return -1;
    }
    if (expect(&model->output_norm, "output_norm", Q35_HIDDEN, GGML_F32, -1) != 0) return -1;
    for (int l = 0; l < Q35_LAYERS; l++) {
        const Q35Layer *w = &model->layers[l];
        const int attention = Q35_IS_ATTENTION(l);
        for (size_t t = 0; t < sizeof LAYER_TENSORS / sizeof *LAYER_TENSORS; t++) {
            const TensorRef *ref = (const TensorRef *)((const uint8_t *)w + LAYER_TENSORS[t].field);
            int wanted = attention ? LAYER_TENSORS[t].attention : LAYER_TENSORS[t].delta;
            if (wanted && !ref->size_bytes) {
                fprintf(stderr, "[Weights] Fatal: layer %d is missing %s.\n", l, LAYER_TENSORS[t].name);
                return -1;
            }
            if (!wanted && ref->size_bytes) {
                fprintf(stderr, "[Weights] Fatal: layer %d has %s but is a %s layer.\n", l, LAYER_TENSORS[t].name,
                        attention ? "full attention" : "Gated DeltaNet");
                return -1;
            }
        }
        if (expect(&w->attn_norm, "attn_norm", Q35_HIDDEN, GGML_F32, l) ||
            expect(&w->ffn_norm, "ffn_norm", Q35_HIDDEN, GGML_F32, l))
            return -1;
        if (attention) {
            if (expect(&w->q_norm, "attn_q_norm", Q35_HEAD_DIM, GGML_F32, l) ||
                expect(&w->k_norm, "attn_k_norm", Q35_HEAD_DIM, GGML_F32, l))
                return -1;
        } else {
            if (expect(&w->conv, "ssm_conv1d", (size_t)Q35_CONV_CHANNELS * Q35_CONV_TAPS, GGML_F32, l) ||
                expect(&w->decay, "ssm_decay", Q35_V_HEADS, GGML_F32, l) ||
                expect(&w->dt_bias, "ssm_dt_bias", Q35_V_HEADS, GGML_F32, l) ||
                expect(&w->norm, "ssm_norm", Q35_V_DIM, GGML_F32, l) ||
                expect(&w->alpha, "ssm_alpha", (size_t)Q35_V_HEADS * Q35_HIDDEN, GGML_F16, l) ||
                expect(&w->beta, "ssm_beta", (size_t)Q35_V_HEADS * Q35_HIDDEN, GGML_F16, l))
                return -1;
        }
    }
    printf("[Weights] Mapped %u tensors across %d layers (%d Gated DeltaNet, %d full attention).\n", mapped,
           Q35_LAYERS, Q35_DELTA_LAYERS, Q35_ATTENTION_LAYERS);
    return 0;
}
