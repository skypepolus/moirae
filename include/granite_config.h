#ifndef GRANITE_CONFIG_H
#define GRANITE_CONFIG_H

/*
 * Dimensions of the dense grouped-query-attention engine in
 * engines/granite-4.2, shared by the C backend and the Metal kernels. The
 * engine was written for Granite 4.2 and keeps its name; build it with one of
 *   -DGRANITE_8B, -DGRANITE_30B     ibm-granite/granite-4.2-{8b,30b}
 *   -DGRANITE_R1_LLAMA_70B          deepseek-ai/DeepSeek-R1-Distill-Llama-70B
 *   -DGRANITE_QWEN_72B              Qwen/Qwen2.5-72B-Instruct
 *   -DGRANITE_DEVSTRAL_123B         mistralai/Devstral-2-123B-Instruct-2512
 * Every model has 8 key/value heads of width 128, which the kernels assume.
 */
#if defined(GRANITE_30B) || defined(GRANITE_8B)
#if defined(GRANITE_30B)
#define GRANITE_LAYERS 64
#define GRANITE_MLP 32768
#define GRANITE_ROPE_THETA 50000000.0f
#else
#define GRANITE_LAYERS 40
#define GRANITE_MLP 12800
#define GRANITE_ROPE_THETA 10000000.0f
#endif
#define GRANITE_HIDDEN 4096
#define GRANITE_HEADS 32
#define GRANITE_VOCAB 100352
/* config.json attention_multiplier: scores are scaled by 1/128, not 1/sqrt(128). */
#define GRANITE_ATTENTION_SCALE 0.0078125f
#elif defined(GRANITE_R1_LLAMA_70B)
#define GRANITE_LAYERS 80
#define GRANITE_MLP 28672
#define GRANITE_ROPE_THETA 500000.0f
#define GRANITE_HIDDEN 8192
#define GRANITE_HEADS 64
#define GRANITE_VOCAB 128256
#define GRANITE_ATTENTION_SCALE 0.08838834764831845f  /* 1 / sqrt(128) */
/* Llama 3.1 RoPE scaling (rope_type "llama3"): factor 8, low/high frequency
 * factors 1 and 4, original context 8192. */
#define GRANITE_ROPE_LLAMA3 1
#elif defined(GRANITE_QWEN_72B)
#define GRANITE_LAYERS 80
/* The model's MLP width is 29568, which is not a whole number of 256-value
 * K-quant blocks. The converter pads it with 128 zero neurons. */
#define GRANITE_MLP 29696
#define GRANITE_ROPE_THETA 1000000.0f
#define GRANITE_HIDDEN 8192
#define GRANITE_HEADS 64
#define GRANITE_VOCAB 152064
#define GRANITE_ATTENTION_SCALE 0.08838834764831845f  /* 1 / sqrt(128) */
#elif defined(GRANITE_DEVSTRAL_123B)
#define GRANITE_LAYERS 88
#define GRANITE_MLP 28672
#define GRANITE_ROPE_THETA 1000000.0f
#define GRANITE_HIDDEN 12288
#define GRANITE_HEADS 96
#define GRANITE_VOCAB 131072
#define GRANITE_ATTENTION_SCALE 0.08838834764831845f  /* 1 / sqrt(128) */
/* YaRN (rope_type "yarn"): factor 64, original context 4096, beta_fast 4,
 * beta_slow 1. The pairs below LOW rotate at the original frequency, those
 * above HIGH at 1/64 of it, and those between are blended. LOW and HIGH are
 * floor and ceil of 128 * ln(4096 / (beta * 2 pi)) / (2 ln 1e6) for beta 4 and 1,
 * and MSCALE is 0.1 ln 64 + 1, applied to both cos and sin as Transformers does. */
#define GRANITE_ROPE_YARN 1
#define GRANITE_YARN_FACTOR 64.0f
#define GRANITE_YARN_LOW 23.0f
#define GRANITE_YARN_HIGH 31.0f
#define GRANITE_ROPE_MSCALE 1.4158883083359672f
#else
#error "Define GRANITE_8B, GRANITE_30B, GRANITE_R1_LLAMA_70B, GRANITE_QWEN_72B or GRANITE_DEVSTRAL_123B"
#endif

#ifndef GRANITE_ROPE_LLAMA3
#define GRANITE_ROPE_LLAMA3 0
#endif
#ifndef GRANITE_ROPE_YARN
#define GRANITE_ROPE_YARN 0
#define GRANITE_ROPE_MSCALE 1.0f
#endif
#define GRANITE_KV_HEADS 8
#define GRANITE_GROUP (GRANITE_HEADS / GRANITE_KV_HEADS)
#define GRANITE_KV_WIDTH (GRANITE_KV_HEADS * 128)

#endif
