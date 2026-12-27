#ifndef GEMMA4_LAYER_H
#define GEMMA4_LAYER_H

#include <math.h>

#include "gemma4_config.h"

/*
 * Per-layer geometry and KV-cache layout for the Gemma 4 31B text engine.
 * Skeleton: geometry helpers only. The forward pass, weight loader, and
 * Metal bridge land on top of these; nothing here allocates GPU memory.
 */

typedef struct {
    int layer;
    int is_full;
    int head_dim;
    int kv_heads;
    int q_dim; /* GEMMA4_HEADS * head_dim */
    int k_dim; /* kv_heads * head_dim */
    int has_v_proj;
    /* Cache rows: sliding layers keep at most GEMMA4_SLIDING_WINDOW
     * entries; full layers keep up to the engine context cap. */
    int max_cache_rows;
} gemma4_layer_desc;

static inline gemma4_layer_desc gemma4_layer_descriptor(int layer) {
    gemma4_layer_desc d;
    d.layer = layer;
    d.is_full = GEMMA4_IS_FULL(layer);
    d.head_dim = GEMMA4_HEAD_DIM(layer);
    d.kv_heads = GEMMA4_KV_HEADS(layer);
    d.q_dim = GEMMA4_Q_DIM(layer);
    d.k_dim = GEMMA4_K_DIM(layer);
    d.has_v_proj = GEMMA4_HAS_V_PROJ(layer);
    d.max_cache_rows = d.is_full ? GEMMA4_INITIAL_CONTEXT_CAP : GEMMA4_SLIDING_WINDOW;
    return d;
}

/* Per-layer RoPE inverse frequencies, fp32, length head_dim/2.
 * Sliding: inv_freq[i] = theta^(-2i / head_dim), i in [0, 128).
 * Full ("proportional", partial_rotary_factor 0.25): inv_freq[i] =
 * theta^(-2i / head_dim) for i in [0, 64), then 0.0 for i in [64, 256).
 * The zero tail makes the NoPE half pass through apply_rotary_pos_emb
 * unchanged (cos = 1, sin = 0). */
static inline int gemma4_rope_inv_freq_count(int layer) {
    return GEMMA4_HEAD_DIM(layer) / 2;
}

static inline float gemma4_rope_inv_freq(int layer, int pair) {
    if (GEMMA4_IS_FULL(layer)) {
        if (pair >= GEMMA4_FULL_ROTATED_PAIRS) {
            return 0.0f;
        }
        return (float)(1.0 / pow((double)GEMMA4_FULL_ROPE_THETA, (2.0 * pair) / GEMMA4_FULL_HEAD_DIM));
    }
    return (float)(1.0 / pow((double)GEMMA4_SLIDING_ROPE_THETA, (2.0 * pair) / GEMMA4_SLIDING_HEAD_DIM));
}

#endif /* GEMMA4_LAYER_H */