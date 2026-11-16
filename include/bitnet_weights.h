#ifndef BITNET_WEIGHTS_H
#define BITNET_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#include "bitnet_config.h"

typedef struct {
    uint64_t offset;
    uint64_t bytes;
} BnTensor;

/* A ternary matrix and the factor its integer products are multiplied by. */
typedef struct {
    BnTensor weights;
    float scale;
} BnTernary;

/* The embedding and the output projection are FP16; norm gains are FP32.
 * `output` is the embedding for models that tie the two, and the sub-norms
 * exist only for models built with BN_SUB_NORMS. */
typedef struct {
    BnTensor token_embedding, output, output_norm;
    BnTensor attention_norm[BN_LAYERS], attention_sub_norm[BN_LAYERS];
    BnTensor ffn_norm[BN_LAYERS], ffn_sub_norm[BN_LAYERS];
    BnTernary q[BN_LAYERS], k[BN_LAYERS], v[BN_LAYERS], o[BN_LAYERS];
    BnTernary gate[BN_LAYERS], up[BN_LAYERS], down[BN_LAYERS];
} BnWeights;

int bn_map_weights(void *map, size_t map_size, BnWeights *weights);

#endif
