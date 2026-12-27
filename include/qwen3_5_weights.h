#ifndef QWEN3_5_WEIGHTS_H
#define QWEN3_5_WEIGHTS_H

#include <stddef.h>

#include "qwen3_5_config.h"
#include "qwen_weights.h"

/* The tensors of one layer; those of the other kind of mixer stay empty (size_bytes == 0). */
typedef struct {
    TensorRef attn_norm, ffn_norm, ffn_gate, ffn_up, ffn_down;
    /* Full attention. */
    TensorRef q, gate, k, v, output, q_norm, k_norm;
    /* Gated DeltaNet. */
    TensorRef qkv, z, out, alpha, beta, conv, decay, dt_bias, norm;
} Q35Layer;

typedef struct {
    TensorRef token_embd, output_norm, lm_head;
    Q35Layer layers[Q35_LAYERS];
} Q35Weights;

/*
 * Finds every tensor of the model in an AOT file written by ananke/tools/qwen35_export/
 * convert_safetensors_aot.py and checks their sizes against the build's dimensions. Returns 0, or -1 with
 * a message on standard error.
 */
int q35_map_weights(void *weights_map, size_t total_size, Q35Weights *model);

#endif
