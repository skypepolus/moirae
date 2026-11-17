#ifndef GRANITE_H_WEIGHTS_H
#define GRANITE_H_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#include "granite_h_config.h"

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    uint32_t q8;  /* nonzero when stored as GGML Q8_0 blocks instead of FP16 */
    uint32_t kq;  /* 12 (Q4_K) or 14 (Q6_K) when stored as GGML K-quant blocks, else 0 */
} GhTensor;

/* Norm gains and the router are FP16; the small Mamba vectors and the
 * convolution are FP32. The other matrices are FP16, Q8_0, or Q4_K/Q6_K,
 * depending on the weight file. `output` is the embedding for models that tie
 * the two. `attention_norm` is the norm before each layer's mixer, Mamba or
 * attention; the feed-forward tensors exist only for models that have one. */
typedef struct {
    GhTensor token_embedding, output, output_norm;
    GhTensor attention_norm[GH_LAYERS], ffn_norm[GH_LAYERS];
    GhTensor router[GH_LAYERS], expert_in[GH_LAYERS], expert_out[GH_LAYERS];
    GhTensor shared_in[GH_LAYERS], shared_out[GH_LAYERS];
    /* Attention layers only. For Zamba2 these, shared_in/out and the two
     * shared norms are the weights of a shared block, held at the layers
     * GH_BLOCK_LAYER names; linear and the adapters belong to each hybrid layer. */
    GhTensor q[GH_LAYERS], k[GH_LAYERS], v[GH_LAYERS], o[GH_LAYERS];
    GhTensor shared_norm[GH_LAYERS], shared_ffn_norm[GH_LAYERS];
    GhTensor linear[GH_LAYERS], adapter_a[GH_LAYERS], adapter_b[GH_LAYERS];
    /* Mamba layers only. */
    GhTensor mamba_in[GH_LAYERS], mamba_out[GH_LAYERS], mamba_norm[GH_LAYERS];
    GhTensor conv_weight[GH_LAYERS], conv_bias[GH_LAYERS];
    GhTensor a_log[GH_LAYERS], d[GH_LAYERS], dt_bias[GH_LAYERS];
    /* Mamba 1 layers only: the second projection, the step-size map and their norms. */
    GhTensor mamba_x[GH_LAYERS], mamba_dt[GH_LAYERS];
    GhTensor dt_norm[GH_LAYERS], b_norm[GH_LAYERS], c_norm[GH_LAYERS];
} GhWeights;

int gh_map_weights(void *map, size_t map_size, GhWeights *weights);

#endif
