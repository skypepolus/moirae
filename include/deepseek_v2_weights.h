#ifndef DEEPSEEK_V2_WEIGHTS_H
#define DEEPSEEK_V2_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    uint32_t q8;  /* nonzero when stored as GGML Q8_0 blocks instead of FP16 */
    uint32_t kq;  /* 12 (Q4_K) or 14 (Q6_K) when stored as GGML K-quant blocks, else 0 */
} DeepseekV2Tensor;

typedef struct {
    DeepseekV2Tensor token_embedding, output_norm, output;
    DeepseekV2Tensor attention_norm[27], ffn_norm[27];
    DeepseekV2Tensor q[27], kv_a[27], kv_norm[27], kv_b[27], o[27];
    DeepseekV2Tensor dense_gate, dense_up, dense_down;
    DeepseekV2Tensor router[27], shared_gate[27], shared_up[27], shared_down[27];
    DeepseekV2Tensor expert_gate[27][64], expert_up[27][64], expert_down[27][64];
} DeepseekV2Weights;

int deepseek_v2_map_weights(void *map, size_t map_size, DeepseekV2Weights *weights);

#endif
