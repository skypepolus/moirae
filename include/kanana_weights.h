#ifndef KANANA_WEIGHTS_H
#define KANANA_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#include "kanana_config.h"

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    uint32_t q8;  /* nonzero when stored as GGML Q8_0 blocks instead of FP16 */
    uint32_t kq;  /* 12 (Q4_K) or 14 (Q6_K) when stored as GGML K-quant blocks, else 0 */
} KananaTensor;

typedef struct {
    KananaTensor token_embedding, output_norm, output;
    KananaTensor attention_norm[KANANA_LAYERS], ffn_norm[KANANA_LAYERS];
    KananaTensor q[KANANA_LAYERS], kv_a[KANANA_LAYERS], kv_norm[KANANA_LAYERS], kv_b[KANANA_LAYERS], o[KANANA_LAYERS];
    KananaTensor dense_gate, dense_up, dense_down;
    KananaTensor router[KANANA_LAYERS], router_bias[KANANA_LAYERS], shared_gate[KANANA_LAYERS], shared_up[KANANA_LAYERS], shared_down[KANANA_LAYERS];
    KananaTensor expert_gate[KANANA_LAYERS][KANANA_ROUTED_EXPERTS], expert_up[KANANA_LAYERS][KANANA_ROUTED_EXPERTS], expert_down[KANANA_LAYERS][KANANA_ROUTED_EXPERTS];
} KananaWeights;

int kanana_map_weights(void *map, size_t map_size, KananaWeights *weights);

#endif
