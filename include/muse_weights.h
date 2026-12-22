#ifndef MUSE_WEIGHTS_H
#define MUSE_WEIGHTS_H

#include <stddef.h>

#include "muse_config.h"
#include "qwen_weights.h"

typedef struct {
    TensorRef attn_norm;
    TensorRef post_attention_norm;
    TensorRef q;
    TensorRef gate;
    TensorRef k;
    TensorRef v;
    TensorRef output;
    TensorRef q_norm;
    TensorRef k_norm;
    TensorRef ffn_norm;
    TensorRef post_ffw_norm;
    TensorRef ffn_gate;
    TensorRef ffn_up;
    TensorRef ffn_down;
} MuseLayer;

typedef struct {
    TensorRef token_embd;
    TensorRef output_norm;
    TensorRef lm_head;
    MuseLayer layers[MUSE_LAYERS];
} MuseWeights;

int muse_map_weights(
    void *weights_map, size_t total_size, MuseWeights *model);

#endif
