#ifndef GRANITE_CONFIG_H
#define GRANITE_CONFIG_H

/*
 * Granite 4.2 (GraniteForCausalLM) dimensions, shared by the C backend and
 * the Metal kernels. Build with -DGRANITE_8B or -DGRANITE_30B. Hidden size,
 * head counts, head width (128) and vocabulary are the same for both.
 */
#if defined(GRANITE_30B)
#define GRANITE_LAYERS 64
#define GRANITE_MLP 32768
#define GRANITE_ROPE_THETA 50000000.0f
#elif defined(GRANITE_8B)
#define GRANITE_LAYERS 40
#define GRANITE_MLP 12800
#define GRANITE_ROPE_THETA 10000000.0f
#else
#error "Define GRANITE_8B or GRANITE_30B"
#endif

#define GRANITE_HIDDEN 4096
#define GRANITE_HEADS 32
#define GRANITE_KV_HEADS 8
#define GRANITE_GROUP (GRANITE_HEADS / GRANITE_KV_HEADS)
#define GRANITE_KV_WIDTH (GRANITE_KV_HEADS * 128)
#define GRANITE_VOCAB 100352
/* config.json attention_multiplier: scores are scaled by 1/128, not 1/sqrt(128). */
#define GRANITE_ATTENTION_SCALE 0.0078125f

#endif
