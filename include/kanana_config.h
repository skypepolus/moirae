#ifndef KANANA_CONFIG_H
#define KANANA_CONFIG_H

#include <stdint.h>

/* kakaocorp/kanana-2-30b-a3b-instruct-2601 (DeepseekV3ForCausalLM layout). */
enum {
    KANANA_LAYERS = 48,
    KANANA_HIDDEN = 2048,
    KANANA_Q_HEADS = 32,
    KANANA_QK_NOPE = 128,
    KANANA_QK_ROPE = 64,
    KANANA_Q_HEAD_DIM = 192,
    KANANA_V_HEAD_DIM = 128,
    KANANA_Q_DIM = 6144,          /* heads x query head size */
    KANANA_ATTENTION_DIM = 4096,  /* heads x value head size */
    KANANA_KV_LORA_RANK = 512,
    KANANA_KV_CACHE_VALUES = 576,
    KANANA_ROUTED_EXPERTS = 128,
    KANANA_ACTIVE_EXPERTS = 6,
    KANANA_SHARED_EXPERTS = 2,
    KANANA_MOE_INTERMEDIATE = 768,
    KANANA_SHARED_INTERMEDIATE = 1536,
    KANANA_DENSE_INTERMEDIATE = 6144,
    KANANA_VOCAB = 128256,
    KANANA_CONTEXT = 32768,
    KANANA_TENSORS = 18625,
    KANANA_BOS = 128000,
    KANANA_EOS = 128010,  /* <|im_end|> */
};

#define KANANA_RMS_EPS 1e-6f
/* Plain RoPE (no YaRN scaling) over the 64 rotary dimensions. */
#define KANANA_ROPE_THETA 1000000.0f
/* Selected sigmoid scores are normalized to sum to one, then multiplied by this. */
#define KANANA_ROUTED_SCALING 2.448f

/* MLA cache layout: [layer][token][compressed-KV (512), RoPE-key (64)]. */
static inline uint64_t kanana_kv_index(
        uint32_t layer, uint64_t token, uint32_t value) {
    return (((uint64_t)layer * KANANA_CONTEXT + token) *
            KANANA_KV_CACHE_VALUES) + value;
}

static inline uint64_t kanana_kv_bytes(uint64_t tokens) {
    return (uint64_t)KANANA_LAYERS * tokens *
           KANANA_KV_CACHE_VALUES * sizeof(uint16_t);
}

#endif
