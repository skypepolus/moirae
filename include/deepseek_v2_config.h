#ifndef DEEPSEEK_V2_CONFIG_H
#define DEEPSEEK_V2_CONFIG_H

#include <stdint.h>

enum {
    DEEPSEEK_V2_LAYERS = 27,
    DEEPSEEK_V2_HIDDEN = 2048,
    DEEPSEEK_V2_Q_HEADS = 16,
    DEEPSEEK_V2_QK_NOPE = 128,
    DEEPSEEK_V2_QK_ROPE = 64,
    DEEPSEEK_V2_Q_HEAD_DIM = 192,
    DEEPSEEK_V2_V_HEAD_DIM = 128,
    DEEPSEEK_V2_KV_LORA_RANK = 512,
    DEEPSEEK_V2_KV_CACHE_VALUES = 576,
    DEEPSEEK_V2_ROUTED_EXPERTS = 64,
    DEEPSEEK_V2_ACTIVE_EXPERTS = 6,
    DEEPSEEK_V2_SHARED_EXPERTS = 2,
    DEEPSEEK_V2_MOE_INTERMEDIATE = 1408,
    DEEPSEEK_V2_DENSE_INTERMEDIATE = 10944,
    DEEPSEEK_V2_VOCAB = 102400,
    DEEPSEEK_V2_CONTEXT = 131072,
    DEEPSEEK_V2_BOS = 100000,
    DEEPSEEK_V2_EOS = 100001,
};

#define DEEPSEEK_V2_RMS_EPS 1e-6f
#define DEEPSEEK_V2_YARN_FACTOR 40.0f
#define DEEPSEEK_V2_YARN_ORIGINAL_CONTEXT 4096u
#define DEEPSEEK_V2_YARN_BETA_FAST 32.0f
#define DEEPSEEK_V2_YARN_BETA_SLOW 1.0f
/*
 * The rotary cos/sin multiplier is one because mscale and mscale_all_dim
 * match.  Attention still multiplies its scale by mscale_all_dim squared.
 */
#define DEEPSEEK_V2_YARN_ATTENTION_SCALE \
    ((1.0f + 0.1f * 0.707f * 3.6888794541f) * \
     (1.0f + 0.1f * 0.707f * 3.6888794541f))

/* MLA cache layout: [layer][token][compressed-KV (512), RoPE-key (64)]. */
static inline uint64_t deepseek_v2_kv_index(
        uint32_t layer, uint64_t token, uint32_t value) {
    return (((uint64_t)layer * DEEPSEEK_V2_CONTEXT + token) *
            DEEPSEEK_V2_KV_CACHE_VALUES) + value;
}

static inline uint64_t deepseek_v2_kv_bytes(uint64_t tokens) {
    return (uint64_t)DEEPSEEK_V2_LAYERS * tokens *
           DEEPSEEK_V2_KV_CACHE_VALUES * sizeof(uint16_t);
}

#endif
