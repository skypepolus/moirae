#include "muse_weights.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "qwen_precision.h"
#include "shm_ipc_protocol.h"

#define PAGE 16384u

static const struct {
    const char *name;
    size_t field;
    uint64_t values;
    int norm;
} LAYER_TENSORS[] = {
    {"attn_norm.weight", offsetof(MuseLayer, attn_norm), MUSE_HIDDEN, 1},
    {"post_attention_norm.weight", offsetof(MuseLayer, post_attention_norm), MUSE_HIDDEN, 1},
    {"attn_q.weight", offsetof(MuseLayer, q), (uint64_t)MUSE_Q_WIDTH * MUSE_HIDDEN, 0},
    {"attn_gate.weight", offsetof(MuseLayer, gate), (uint64_t)MUSE_Q_WIDTH * MUSE_HIDDEN, 0},
    {"attn_k.weight", offsetof(MuseLayer, k), (uint64_t)MUSE_KV_WIDTH * MUSE_HIDDEN, 0},
    {"attn_v.weight", offsetof(MuseLayer, v), (uint64_t)MUSE_KV_WIDTH * MUSE_HIDDEN, 0},
    {"attn_output.weight", offsetof(MuseLayer, output), (uint64_t)MUSE_HIDDEN * MUSE_Q_WIDTH, 0},
    {"attn_q_norm.weight", offsetof(MuseLayer, q_norm), MUSE_HEAD_DIM, 1},
    {"attn_k_norm.weight", offsetof(MuseLayer, k_norm), MUSE_HEAD_DIM, 1},
    {"ffn_norm.weight", offsetof(MuseLayer, ffn_norm), MUSE_HIDDEN, 1},
    {"post_ffw_norm.weight", offsetof(MuseLayer, post_ffw_norm), MUSE_HIDDEN, 1},
    {"ffn_gate.weight", offsetof(MuseLayer, ffn_gate), (uint64_t)MUSE_MLP * MUSE_HIDDEN, 0},
    {"ffn_up.weight", offsetof(MuseLayer, ffn_up), (uint64_t)MUSE_MLP * MUSE_HIDDEN, 0},
    {"ffn_down.weight", offsetof(MuseLayer, ffn_down), (uint64_t)MUSE_HIDDEN * MUSE_MLP, 0},
};

static uint64_t stored_bytes(uint32_t type, uint64_t values) {
    if (type == 0) return values * 4;
    if (type == 1) return values * 2;
    if (type == 12) return values / 256 * 144;
    if (type == 14) return values / 256 * 210;
    return UINT64_MAX;
}

static int matrix_type(uint32_t type) {
    return type == qwen_weight_ggml_type ||
           (qwen_weight_ggml_type_alt && type == qwen_weight_ggml_type_alt);
}

static int expect(const TensorRef *tensor, const char *what, uint64_t values,
                  int norm, int layer) {
    int valid_type = norm ? tensor->ggml_type == 0 : matrix_type(tensor->ggml_type);
    if (!valid_type ||
        tensor->size_bytes != stored_bytes(tensor->ggml_type, values)) {
        fprintf(stderr,
                "[Weights] Fatal: %s of layer %d has invalid type %u or size %llu "
                "(expected %llu values).\n",
                what, layer, tensor->ggml_type,
                (unsigned long long)tensor->size_bytes,
                (unsigned long long)values);
        return -1;
    }
    return 0;
}

static TensorRef tensor_ref(
    const uint8_t *weights_map, const AOTTensorEntry *entry) {
    TensorRef result = {0};
    snprintf(result.name, sizeof result.name, "%s", entry->name);
    result.offset = entry->offset;
    result.size_bytes = entry->size_bytes;
    result.ggml_type = entry->ggml_type;
    result.host_ptr = (void *)(weights_map + entry->offset);
    return result;
}

int muse_map_weights(void *weights_map, size_t total_size, MuseWeights *model) {
    if (!weights_map || !model) return -1;
    memset(model, 0, sizeof *model);
    const AOTWeightHeader *header = weights_map;
    uint64_t table_size =
        sizeof(*header) + (uint64_t)header->num_tensors * sizeof(AOTTensorEntry);
    if (memcmp(header->magic, "AOTW", 4) ||
        header->version != 1 || header->total_size > total_size ||
        table_size > total_size || header->num_tensors != 3 + MUSE_LAYERS * 14) {
        fprintf(stderr, "[Weights] Muse AOT header or tensor count is invalid.\n");
        return -1;
    }

    const AOTTensorEntry *entries =
        (const AOTTensorEntry *)((const uint8_t *)weights_map + sizeof(*header));
    uint32_t mapped = 0;
    for (uint32_t index = 0; index < header->num_tensors; index++) {
        const AOTTensorEntry *entry = &entries[index];
        if (entry->offset % PAGE || entry->offset + entry->size_bytes > total_size) {
            fprintf(stderr, "[Weights] Tensor %s is unaligned or outside the AOT file.\n",
                    entry->name);
            return -1;
        }
        TensorRef ref = tensor_ref(weights_map, entry);
        if (!strcmp(entry->name, "token_embd.weight")) {
            model->token_embd = ref;
        } else if (!strcmp(entry->name, "output_norm.weight")) {
            model->output_norm = ref;
        } else if (!strcmp(entry->name, "output.weight")) {
            model->lm_head = ref;
        } else if (!strncmp(entry->name, "blk.", 4)) {
            int layer = -1, used = 0;
            if (sscanf(entry->name, "blk.%d.%n", &layer, &used) < 1 ||
                used == 0 || layer < 0 || layer >= MUSE_LAYERS) {
                fprintf(stderr, "[Weights] Unexpected tensor %s.\n", entry->name);
                return -1;
            }
            int found = 0;
            for (size_t which = 0; which < sizeof LAYER_TENSORS / sizeof *LAYER_TENSORS;
                 which++) {
                if (!strcmp(entry->name + used, LAYER_TENSORS[which].name)) {
                    *(TensorRef *)(
                        (uint8_t *)&model->layers[layer] + LAYER_TENSORS[which].field) = ref;
                    found = 1;
                    break;
                }
            }
            if (!found) {
                fprintf(stderr, "[Weights] Unexpected tensor %s.\n", entry->name);
                return -1;
            }
        } else {
            fprintf(stderr, "[Weights] Unexpected tensor %s.\n", entry->name);
            return -1;
        }
        mapped++;
    }

    if (expect(&model->token_embd, "token embedding",
               (uint64_t)MUSE_VOCAB * MUSE_HIDDEN, 0, -1) ||
        expect(&model->output_norm, "output norm", MUSE_HIDDEN, 1, -1) ||
        expect(&model->lm_head, "output",
               (uint64_t)MUSE_VOCAB * MUSE_HIDDEN, 0, -1)) return -1;
    for (int layer = 0; layer < MUSE_LAYERS; layer++) {
        for (size_t which = 0; which < sizeof LAYER_TENSORS / sizeof *LAYER_TENSORS;
             which++) {
            const TensorRef *tensor = (const TensorRef *)(
                (const uint8_t *)&model->layers[layer] + LAYER_TENSORS[which].field);
            if (!tensor->size_bytes) {
                fprintf(stderr, "[Weights] Layer %d is missing %s.\n",
                        layer, LAYER_TENSORS[which].name);
                return -1;
            }
            if (expect(tensor, LAYER_TENSORS[which].name,
                       LAYER_TENSORS[which].values,
                       LAYER_TENSORS[which].norm, layer)) return -1;
        }
    }
    printf("[Weights] Mapped %u Muse tensors across %d layers.\n",
           mapped, MUSE_LAYERS);
    return 0;
}
