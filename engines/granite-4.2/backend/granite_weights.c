#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "shm_ipc_protocol.h"
#include "qwen_weights.h"
#include "granite_config.h"
#include "qwen_precision.h"

_Static_assert(GRANITE_LAYERS <= QWEN_MAX_LAYERS, "QwenModelWeights has no room for every layer");

static int is_matrix_weight(const char* name) {
    static const char* const layer_weights[] = {
        "attn_q.weight",
#if GRANITE_TRANSMLA
        "attn_kv_a.weight",
        "attn_kv_b_k.weight",
        "attn_kv_b_v.weight",
#else
        "attn_k.weight",
        "attn_v.weight",
#endif
        "attn_output.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight"
    };

    if (strcmp(name, "token_embd.weight") == 0 || strcmp(name, "output.weight") == 0) {
        return 1;
    }

    if (strncmp(name, "blk.", 4) != 0) {
        return 0;
    }

    const char* layer_separator = strchr(name + 4, '.');
    if (!layer_separator) {
        return 0;
    }

    const char* tensor_name = layer_separator + 1;
    for (size_t i = 0; i < sizeof(layer_weights) / sizeof(layer_weights[0]); i++) {
        if (strcmp(tensor_name, layer_weights[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

int map_qwen_weights(void* weights_map, size_t total_size, QwenModelWeights* model) {
    if (!weights_map || !model) return -1;
    memset(model, 0, sizeof(QwenModelWeights));

    AOTWeightHeader* header = (AOTWeightHeader*)weights_map;
    if (strncmp(header->magic, "AOTW", 4) != 0) {
        fprintf(stderr, "[Weights] Error: Magic 'AOTW' mismatch.\n");
        return -1;
    }

    if (header->total_size > total_size) {
        fprintf(stderr, "[Weights] Error: Header total_size (%llu) exceeds file size (%zu).\n",
                header->total_size, total_size);
        return -1;
    }

    AOTTensorEntry* entries = (AOTTensorEntry*)((uint8_t*)weights_map + sizeof(AOTWeightHeader));
    uint32_t mapped_count = 0;

    for (uint32_t i = 0; i < header->num_tensors; i++) {
        AOTTensorEntry* e = &entries[i];

        if (is_matrix_weight(e->name) &&
            e->ggml_type != qwen_weight_ggml_type &&
            (!qwen_weight_ggml_type_alt || e->ggml_type != qwen_weight_ggml_type_alt)) {
            fprintf(stderr, "[Weights] Fatal: Tensor %s uses GGML type %u; this %s backend requires type %u.\n",
                    e->name, e->ggml_type, qwen_weight_format, qwen_weight_ggml_type);
            return -1;
        }

        // Bounds check
        if (e->offset + e->size_bytes > total_size) {
            fprintf(stderr, "[Weights] Fatal: Tensor %s exceeds mapped binary boundary!\n", e->name);
            return -1;
        }

        // 16 KB Page Alignment check
        if (e->offset % PAGE_SIZE_BYTES != 0) {
            fprintf(stderr, "[Weights] Fatal: Tensor %s offset 0x%llx is not 16 KB page-aligned!\n",
                    e->name, e->offset);
            return -1;
        }

        TensorRef ref;
        strncpy(ref.name, e->name, sizeof(ref.name) - 1);
        ref.name[sizeof(ref.name) - 1] = '\0';
        ref.offset     = e->offset;
        ref.size_bytes = e->size_bytes;
        ref.ggml_type  = e->ggml_type;
        ref.host_ptr   = (uint8_t*)weights_map + e->offset;

        // Global Tensors
        if (strcmp(e->name, "token_embd.weight") == 0) {
            model->token_embd = ref;
            mapped_count++;
            continue;
        }
        if (strcmp(e->name, "output_norm.weight") == 0) {
            model->output_norm = ref;
            mapped_count++;
            continue;
        }
        if (strcmp(e->name, "output.weight") == 0) {
            model->lm_head = ref;
            mapped_count++;
            continue;
        }

        // Transformer Layers: blk.{layer}.{subname}
        if (strncmp(e->name, "blk.", 4) == 0) {
            int layer_idx = -1;
            char sub_name[32] = {0};

            if (sscanf(e->name, "blk.%d.%31s", &layer_idx, sub_name) == 2) {
                if (layer_idx < 0 || layer_idx >= GRANITE_LAYERS) {
                    fprintf(stderr, "[Weights] Warning: Layer index out of range: %d\n", layer_idx);
                    continue;
                }

                QwenLayerWeights* lw = &model->layers[layer_idx];

                if (strcmp(sub_name, "attn_norm.weight") == 0)        { lw->attn_norm = ref; mapped_count++; }
                else if (strcmp(sub_name, "attn_q.weight") == 0)       { lw->wq = ref;        mapped_count++; }
#if GRANITE_TRANSMLA
                else if (strcmp(sub_name, "attn_kv_a.weight") == 0)    { lw->wk = ref;        mapped_count++; }
                else if (strcmp(sub_name, "attn_kv_b_k.weight") == 0)  { lw->wkv_b_k = ref;   mapped_count++; }
                else if (strcmp(sub_name, "attn_kv_b_v.weight") == 0)  { lw->wkv_b_v = ref;   mapped_count++; }
#else
                else if (strcmp(sub_name, "attn_k.weight") == 0)       { lw->wk = ref;        mapped_count++; }
                else if (strcmp(sub_name, "attn_v.weight") == 0)       { lw->wv = ref;        mapped_count++; }
#endif
                else if (strcmp(sub_name, "attn_output.weight") == 0)  { lw->wo = ref;        mapped_count++; }
				else if (strcmp(sub_name, "attn_q.bias") == 0)       { lw->bq = ref; mapped_count++; }
				else if (strcmp(sub_name, "attn_k.bias") == 0)       { lw->bk = ref; mapped_count++; }
				else if (strcmp(sub_name, "attn_v.bias") == 0)       { lw->bv = ref; mapped_count++; }
                else if (strcmp(sub_name, "ffn_norm.weight") == 0)     { lw->mlp_norm = ref;   mapped_count++; }
                else if (strcmp(sub_name, "ffn_gate.weight") == 0)     { lw->w_gate = ref;    mapped_count++; }
                else if (strcmp(sub_name, "ffn_up.weight") == 0)       { lw->w_up = ref;      mapped_count++; }
                else if (strcmp(sub_name, "ffn_down.weight") == 0)     { lw->w_down = ref;    mapped_count++; }
            }
        }
    }

    // Weight tying fallback
    if (model->lm_head.size_bytes == 0) {
        printf("[Weights] Note: Using tied weights (lm_head = token_embd).\n");
        model->lm_head = model->token_embd;
    }

    // Completeness validation across all 64 layers
    for (int l = 0; l < GRANITE_LAYERS; l++) {
        QwenLayerWeights* lw = &model->layers[l];
#if GRANITE_TRANSMLA
        if (!lw->attn_norm.offset || !lw->wq.offset || !lw->wk.offset ||
            !lw->wkv_b_k.offset || !lw->wkv_b_v.offset ||
#else
        if (!lw->attn_norm.offset || !lw->wq.offset || !lw->wk.offset || !lw->wv.offset ||
#endif
            !lw->wo.offset || !lw->mlp_norm.offset || !lw->w_gate.offset || !lw->w_up.offset || 
            !lw->w_down.offset) {
            fprintf(stderr, "[Weights] Fatal: Layer %d is missing required tensor weights!\n", l);
            return -1;
        }
    }

    if (!model->token_embd.offset || !model->output_norm.offset) {
        fprintf(stderr, "[Weights] Fatal: Missing global embedding or final norm weights!\n");
        return -1;
    }

    printf("[Weights] Successfully mapped %u tensors across %d layers (All 16 KB page-aligned).\n", mapped_count, GRANITE_LAYERS);
    return 0;
}
