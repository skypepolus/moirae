#ifndef GRANITE_CONFIG_H
#define GRANITE_CONFIG_H

/*
 * Granite 4.2 (GraniteForCausalLM) dimensions, shared by the C backend and
 * the Metal kernels. Head width is 128 for every size and is not a parameter.
 */
#define GRANITE_LAYERS 40
#define GRANITE_HIDDEN 4096
#define GRANITE_MLP 12800
#define GRANITE_HEADS 32
#define GRANITE_KV_HEADS 8
#define GRANITE_GROUP (GRANITE_HEADS / GRANITE_KV_HEADS)
#define GRANITE_KV_WIDTH (GRANITE_KV_HEADS * 128)
#define GRANITE_VOCAB 100352
#define GRANITE_ROPE_THETA 10000000.0f
/* config.json attention_multiplier: scores are scaled by 1/128, not 1/sqrt(128). */
#define GRANITE_ATTENTION_SCALE 0.0078125f

#endif
