#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemma4_config.h"
#include "gemma4_weights.h"
#include "shm_ipc_protocol.h"

#define GEMMA4_GGML_TYPE_F32 0u
#define GEMMA4_GGML_TYPE_F16 1u
#define GEMMA4_GGML_TYPE_Q8_0 8u
#define GEMMA4_GGML_TYPE_Q4_K 12u
#define GEMMA4_GGML_TYPE_Q6_K 14u
#define GEMMA4_Q8_0_BLOCK_BYTES 34u /* half scale + 32 int8 weights */
#define GEMMA4_Q4_K_BLOCK_BYTES 144u /* 256 values */
#define GEMMA4_Q6_K_BLOCK_BYTES 210u /* 256 values */
#define GEMMA4_EXPECTED_TENSORS 832u /* 2 + 50*14 + 10*13 */

typedef enum {
    GEMMA4_MATRIX_FP16,
    GEMMA4_MATRIX_Q8_0,
    GEMMA4_MATRIX_Q4_K_M
} Gemma4MatrixMode;

/* The Q4_K_M tensor-type policy, mirroring ananke's kquant.tensor_type
 * as applied to Gemma target names (has_output=False: the tied
 * embedding is Q6_K). "Wide" tensors in more-bits layers are Q6_K;
 * everything else is Q4_K. Norms and layer_scalar stay FP32. */
static int q4_k_m_more_bits(int layer) {
    return layer < GEMMA4_LAYERS / 8 ||
           layer >= (7 * GEMMA4_LAYERS) / 8 ||
           (layer - GEMMA4_LAYERS / 8) % 3 == 2;
}

int gemma4_q4_k_m_expected_type(const char *name, uint32_t *ggml_type) {
    if (!name || !ggml_type) return -1;
    if (strcmp(name, "token_embd.weight") == 0) {
        *ggml_type = GEMMA4_GGML_TYPE_Q6_K;
        return 0;
    }
    if (strncmp(name, "blk.", 4) != 0) return -1;
    int layer = -1;
    char sub[32] = {0};
    if (sscanf(name, "blk.%d.%31s", &layer, sub) != 2 ||
        layer < 0 || layer >= GEMMA4_LAYERS) return -1;
    static const char *const matrix_suffixes[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    };
    int is_matrix = 0;
    for (size_t i = 0; i < sizeof(matrix_suffixes) / sizeof(matrix_suffixes[0]); i++) {
        if (strcmp(sub, matrix_suffixes[i]) == 0) is_matrix = 1;
    }
    if (!is_matrix) return -1;
    if (GEMMA4_IS_FULL(layer) && strcmp(sub, "attn_v.weight") == 0) return -1;
    if (q4_k_m_more_bits(layer) &&
        (strcmp(sub, "attn_v.weight") == 0 || strcmp(sub, "ffn_down.weight") == 0)) {
        *ggml_type = GEMMA4_GGML_TYPE_Q6_K;
    } else {
        *ggml_type = GEMMA4_GGML_TYPE_Q4_K;
    }
    return 0;
}

/* Geometry for one matrix storage mode. All three modes share every
 * shape; only the matrix ggml_type differs. Norms and layer_scalar
 * are always FP32. */
static int geometry_for_mode(const char *name, Gemma4MatrixMode mode,
                             uint64_t *num_elements, uint32_t *ggml_type,
                             int *is_matrix) {
    if (!name || !num_elements || !ggml_type || !is_matrix) return -1;

    if (strcmp(name, "token_embd.weight") == 0) {
        *num_elements = (uint64_t)GEMMA4_VOCAB * GEMMA4_HIDDEN;
        if (mode == GEMMA4_MATRIX_Q4_K_M) {
            *ggml_type = GEMMA4_GGML_TYPE_Q6_K;
        } else {
            *ggml_type = (mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                                       : GEMMA4_GGML_TYPE_F16;
        }
        *is_matrix = 1;
        return 0;
    }
    if (strcmp(name, "output_norm.weight") == 0) {
        *num_elements = GEMMA4_HIDDEN;
        *ggml_type = GEMMA4_GGML_TYPE_F32;
        *is_matrix = 0;
        return 0;
    }

    if (strncmp(name, "blk.", 4) != 0) return -1;
    int layer = -1;
    char sub[32] = {0};
    if (sscanf(name, "blk.%d.%31s", &layer, sub) != 2) return -1;
    if (layer < 0 || layer >= GEMMA4_LAYERS) return -1;

    int head_dim = GEMMA4_HEAD_DIM(layer);
    int q_dim = GEMMA4_Q_DIM(layer);
    int k_dim = GEMMA4_K_DIM(layer);

    if (strcmp(sub, "attn_norm.weight") == 0 ||
        strcmp(sub, "post_attn_norm.weight") == 0 ||
        strcmp(sub, "pre_ffn_norm.weight") == 0 ||
        strcmp(sub, "post_ffn_norm.weight") == 0) {
        *num_elements = GEMMA4_HIDDEN;
        *ggml_type = GEMMA4_GGML_TYPE_F32;
        *is_matrix = 0;
    } else if (strcmp(sub, "layer_scalar") == 0) {
        *num_elements = 1;
        *ggml_type = GEMMA4_GGML_TYPE_F32;
        *is_matrix = 0;
    } else if (strcmp(sub, "attn_q.weight") == 0) {
        *num_elements = (uint64_t)q_dim * GEMMA4_HIDDEN;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else if (strcmp(sub, "attn_k.weight") == 0) {
        *num_elements = (uint64_t)k_dim * GEMMA4_HIDDEN;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else if (strcmp(sub, "attn_v.weight") == 0) {
        if (GEMMA4_IS_FULL(layer)) return -1; /* full layers have no v_proj */
        *num_elements = (uint64_t)k_dim * GEMMA4_HIDDEN;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else if (strcmp(sub, "attn_output.weight") == 0) {
        *num_elements = (uint64_t)GEMMA4_HIDDEN * q_dim;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else if (strcmp(sub, "q_norm.weight") == 0 ||
               strcmp(sub, "k_norm.weight") == 0) {
        *num_elements = (uint64_t)head_dim;
        *ggml_type = GEMMA4_GGML_TYPE_F32;
        *is_matrix = 0;
    } else if (strcmp(sub, "ffn_gate.weight") == 0 ||
               strcmp(sub, "ffn_up.weight") == 0) {
        *num_elements = (uint64_t)GEMMA4_MLP * GEMMA4_HIDDEN;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else if (strcmp(sub, "ffn_down.weight") == 0) {
        *num_elements = (uint64_t)GEMMA4_HIDDEN * GEMMA4_MLP;
        *ggml_type = (mode == GEMMA4_MATRIX_Q4_K_M)
            ? (uint32_t)0 /* resolved below */
            : ((mode == GEMMA4_MATRIX_Q8_0) ? GEMMA4_GGML_TYPE_Q8_0
                                           : GEMMA4_GGML_TYPE_F16);
        *is_matrix = 1;
    } else {
        return -1;
    }
    if (mode == GEMMA4_MATRIX_Q4_K_M && *is_matrix) {
        uint32_t policy_type = 0;
        if (gemma4_q4_k_m_expected_type(name, &policy_type) != 0) return -1;
        *ggml_type = policy_type;
    }
    return 0;
}

int gemma4_tensor_geometry(const char *name, uint64_t *num_elements,
                           uint32_t *ggml_type, int *is_matrix) {
    return geometry_for_mode(name, GEMMA4_MATRIX_FP16, num_elements, ggml_type, is_matrix);
}

static int tensor_is_set(const Gemma4Tensor *t) { return t->host_ptr != NULL; }

static void fill_tensor(Gemma4Tensor *dst, const AOTTensorEntry *e, void *weights_map) {
    strncpy(dst->name, e->name, sizeof(dst->name) - 1);
    dst->name[sizeof(dst->name) - 1] = '\0';
    dst->offset = e->offset;
    dst->size_bytes = e->size_bytes;
    dst->ggml_type = e->ggml_type;
    dst->host_ptr = (uint8_t *)weights_map + e->offset;
}

static int map_weights_impl(void *weights_map, size_t map_size, Gemma4ModelWeights *model,
                            Gemma4MatrixMode mode) {
    if (!weights_map || !model) return -1;
    memset(model, 0, sizeof(*model));

    AOTWeightHeader *header = (AOTWeightHeader *)weights_map;
    if (strncmp(header->magic, "AOTW", 4) != 0) {
        fprintf(stderr, "[Gemma4 Weights] Error: Magic 'AOTW' mismatch.\n");
        return -1;
    }
    if (header->version != 1) {
        fprintf(stderr, "[Gemma4 Weights] Error: Unsupported AOT version %u (expected 1).\n",
                header->version);
        return -1;
    }
    if (header->num_tensors != GEMMA4_EXPECTED_TENSORS) {
        fprintf(stderr, "[Gemma4 Weights] Error: Expected %u tensors, header declares %u.\n",
                GEMMA4_EXPECTED_TENSORS, header->num_tensors);
        return -1;
    }
    if (header->total_size > map_size) {
        fprintf(stderr, "[Gemma4 Weights] Error: Header total_size (%llu) exceeds map size (%zu).\n",
                (unsigned long long)header->total_size, map_size);
        return -1;
    }
    if (header->total_size < sizeof(AOTWeightHeader) +
                                  (uint64_t)header->num_tensors * sizeof(AOTTensorEntry)) {
        fprintf(stderr, "[Gemma4 Weights] Error: total_size too small for header and entries.\n");
        return -1;
    }

    AOTTensorEntry *entries =
        (AOTTensorEntry *)((uint8_t *)weights_map + sizeof(AOTWeightHeader));
    uint32_t mapped_count = 0;

    for (uint32_t i = 0; i < header->num_tensors; i++) {
        AOTTensorEntry *e = &entries[i];

        uint64_t num_elements = 0;
        uint32_t expected_type = 0;
        int is_matrix = 0;
        if (geometry_for_mode(e->name, mode, &num_elements, &expected_type, &is_matrix) != 0) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Unknown or misplaced tensor %s.\n", e->name);
            return -1;
        }
        if (e->ggml_type != expected_type) {
            fprintf(stderr,
                    "[Gemma4 Weights] Fatal: Tensor %s uses GGML type %u; this backend "
                    "requires type %u.\n",
                    e->name, e->ggml_type, expected_type);
            return -1;
        }
        uint64_t expected_bytes;
        if (expected_type == GEMMA4_GGML_TYPE_F32) {
            expected_bytes = num_elements * 4u;
        } else if (expected_type == GEMMA4_GGML_TYPE_Q8_0) {
            if (num_elements % 32u != 0) {
                fprintf(stderr, "[Gemma4 Weights] Fatal: Tensor %s has %llu elements, not a multiple of 32.\n",
                        e->name, (unsigned long long)num_elements);
                return -1;
            }
            expected_bytes = (num_elements / 32u) * GEMMA4_Q8_0_BLOCK_BYTES;
        } else if (expected_type == GEMMA4_GGML_TYPE_Q4_K ||
                   expected_type == GEMMA4_GGML_TYPE_Q6_K) {
            if (num_elements % 256u != 0) {
                fprintf(stderr, "[Gemma4 Weights] Fatal: Tensor %s has %llu elements, not a multiple of 256.\n",
                        e->name, (unsigned long long)num_elements);
                return -1;
            }
            expected_bytes = (num_elements / 256u) *
                (expected_type == GEMMA4_GGML_TYPE_Q4_K ? GEMMA4_Q4_K_BLOCK_BYTES
                                                         : GEMMA4_Q6_K_BLOCK_BYTES);
        } else {
            expected_bytes = num_elements * 2u;
        }
        if (e->size_bytes != expected_bytes) {
            fprintf(stderr,
                    "[Gemma4 Weights] Fatal: Tensor %s has %llu bytes, expected %llu (%llu elements).\n",
                    e->name, (unsigned long long)e->size_bytes,
                    (unsigned long long)expected_bytes,
                    (unsigned long long)num_elements);
            return -1;
        }
        if (e->offset % PAGE_SIZE_BYTES != 0) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Tensor %s offset 0x%llx is not 16 KB page-aligned.\n",
                    e->name, (unsigned long long)e->offset);
            return -1;
        }
        if (e->offset > map_size || e->size_bytes > map_size - e->offset) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Tensor %s exceeds the mapped binary boundary!\n",
                    e->name);
            return -1;
        }

        if (strcmp(e->name, "token_embd.weight") == 0) {
            if (tensor_is_set(&model->token_embd)) goto duplicate;
            fill_tensor(&model->token_embd, e, weights_map);
            mapped_count++;
            continue;
        }
        if (strcmp(e->name, "output_norm.weight") == 0) {
            if (tensor_is_set(&model->output_norm)) goto duplicate;
            fill_tensor(&model->output_norm, e, weights_map);
            mapped_count++;
            continue;
        }

        int layer = -1;
        char sub[32] = {0};
        if (sscanf(e->name, "blk.%d.%31s", &layer, sub) != 2 ||
            layer < 0 || layer >= GEMMA4_LAYERS) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Malformed tensor name %s.\n", e->name);
            return -1;
        }
        Gemma4LayerWeights *lw = &model->layers[layer];
        Gemma4Tensor *dst = NULL;
        if (strcmp(sub, "attn_norm.weight") == 0) dst = &lw->attn_norm;
        else if (strcmp(sub, "post_attn_norm.weight") == 0) dst = &lw->post_attn_norm;
        else if (strcmp(sub, "pre_ffn_norm.weight") == 0) dst = &lw->pre_ffn_norm;
        else if (strcmp(sub, "post_ffn_norm.weight") == 0) dst = &lw->post_ffn_norm;
        else if (strcmp(sub, "layer_scalar") == 0) dst = &lw->layer_scalar;
        else if (strcmp(sub, "attn_q.weight") == 0) dst = &lw->wq;
        else if (strcmp(sub, "attn_k.weight") == 0) dst = &lw->wk;
        else if (strcmp(sub, "attn_v.weight") == 0) dst = &lw->wv;
        else if (strcmp(sub, "attn_output.weight") == 0) dst = &lw->wo;
        else if (strcmp(sub, "q_norm.weight") == 0) dst = &lw->q_norm;
        else if (strcmp(sub, "k_norm.weight") == 0) dst = &lw->k_norm;
        else if (strcmp(sub, "ffn_gate.weight") == 0) dst = &lw->w_gate;
        else if (strcmp(sub, "ffn_up.weight") == 0) dst = &lw->w_up;
        else if (strcmp(sub, "ffn_down.weight") == 0) dst = &lw->w_down;
        if (!dst) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Unmapped tensor %s.\n", e->name);
            return -1;
        }
        if (tensor_is_set(dst)) goto duplicate;
        fill_tensor(dst, e, weights_map);
        mapped_count++;
        continue;

    duplicate:
        fprintf(stderr, "[Gemma4 Weights] Fatal: Duplicate tensor %s.\n", e->name);
        return -1;
    }

    /* Completeness: every required field set, wv present exactly on
     * sliding layers (guaranteed by geometry, re-checked for clarity). */
    if (mapped_count != GEMMA4_EXPECTED_TENSORS) {
        fprintf(stderr, "[Gemma4 Weights] Fatal: Mapped %u of %u tensors.\n",
                mapped_count, GEMMA4_EXPECTED_TENSORS);
        return -1;
    }
    if (!tensor_is_set(&model->token_embd) || !tensor_is_set(&model->output_norm)) {
        fprintf(stderr, "[Gemma4 Weights] Fatal: Missing global tensor.\n");
        return -1;
    }
    for (int l = 0; l < GEMMA4_LAYERS; l++) {
        Gemma4LayerWeights *lw = &model->layers[l];
        if (!tensor_is_set(&lw->attn_norm) || !tensor_is_set(&lw->post_attn_norm) ||
            !tensor_is_set(&lw->pre_ffn_norm) || !tensor_is_set(&lw->post_ffn_norm) ||
            !tensor_is_set(&lw->layer_scalar) || !tensor_is_set(&lw->wq) ||
            !tensor_is_set(&lw->wk) || !tensor_is_set(&lw->wo) ||
            !tensor_is_set(&lw->q_norm) || !tensor_is_set(&lw->k_norm) ||
            !tensor_is_set(&lw->w_gate) || !tensor_is_set(&lw->w_up) ||
            !tensor_is_set(&lw->w_down)) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Layer %d is missing a required tensor.\n", l);
            return -1;
        }
        if (GEMMA4_IS_FULL(l) && tensor_is_set(&lw->wv)) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Full layer %d unexpectedly has attn_v.\n", l);
            return -1;
        }
        if (!GEMMA4_IS_FULL(l) && !tensor_is_set(&lw->wv)) {
            fprintf(stderr, "[Gemma4 Weights] Fatal: Sliding layer %d is missing attn_v.\n", l);
            return -1;
        }
    }

    model->lm_head = model->token_embd; /* tied embeddings */
    printf("[Gemma4 Weights] Mapped %u tensors (mode %d) across %d layers (16 KB page-aligned).\n",
           mapped_count, (int)mode, GEMMA4_LAYERS);
    return 0;
}

int gemma4_map_weights(void *weights_map, size_t map_size, Gemma4ModelWeights *model) {
    return map_weights_impl(weights_map, map_size, model, GEMMA4_MATRIX_FP16);
}

int gemma4_map_weights_q8_0(void *weights_map, size_t map_size, Gemma4ModelWeights *model) {
    return map_weights_impl(weights_map, map_size, model, GEMMA4_MATRIX_Q8_0);
}

int gemma4_map_weights_q4_k_m(void *weights_map, size_t map_size, Gemma4ModelWeights *model) {
    return map_weights_impl(weights_map, map_size, model, GEMMA4_MATRIX_Q4_K_M);
}