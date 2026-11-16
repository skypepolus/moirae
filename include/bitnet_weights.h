#ifndef BITNET_WEIGHTS_H
#define BITNET_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#include "bitnet_config.h"

typedef struct {
    uint64_t offset;
    uint64_t bytes;
} BnTensor;

/* A ternary matrix and the scale its integer products are multiplied by. */
typedef struct {
    BnTensor weights;
    float scale;
} BnTernary;

/* The embedding (also the output projection) is FP16; norm gains are FP32. */
typedef struct {
    BnTensor token_embedding, output_norm;
    BnTensor attention_norm[BN_LAYERS], attention_sub_norm[BN_LAYERS];
    BnTensor ffn_norm[BN_LAYERS], ffn_sub_norm[BN_LAYERS];
    BnTernary q[BN_LAYERS], k[BN_LAYERS], v[BN_LAYERS], o[BN_LAYERS];
    BnTernary gate[BN_LAYERS], up[BN_LAYERS], down[BN_LAYERS];
} BnWeights;

int bn_map_weights(void *map, size_t map_size, BnWeights *weights);

#endif
