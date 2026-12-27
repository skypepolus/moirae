#ifndef RWKV7_METAL_H
#define RWKV7_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Fixed limits. The backend reserves memory for them once; pages that a
 * smaller model never writes cost nothing. A model beyond a limit is
 * refused when it is opened.
 */
#define RWKV7_MAX_HIDDEN 16384u
#define RWKV7_MAX_INTERMEDIATE 65536u
#define RWKV7_MAX_RANK 1024u
#define RWKV7_MAX_VOCAB 262144u
#define RWKV7_MAX_LAYERS 128u
#define RWKV7_MAX_TENSORS 4096u
/* The most tokens one forward pass takes: prefill runs this many at a time. */
#define RWKV7_FORWARD_BATCH 16u
#define RWKV7_MAX_METADATA (2u << 20)

typedef struct Rwkv7Metal Rwkv7Metal;
typedef struct Rwkv7Model Rwkv7Model;

typedef struct Rwkv7MetalMetrics {
    uint64_t dispatches;
    uint64_t command_buffers;
    uint64_t allocated_buffers;
} Rwkv7MetalMetrics;

typedef struct Rwkv7ModelConfig {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_layers;
    uint32_t decay_rank;
    uint32_t a_rank;
    uint32_t gate_rank;
    uint32_t value_rank;
    uint32_t vocab_size;
    float norm_epsilon;
} Rwkv7ModelConfig;

typedef struct Rwkv7ModelState {
    float *channel;
    float *time;
    float *wkv;
    float *first_value;
    uint64_t seen_tokens;
    /* Tokens the state absorbed before history offset 0; see rwkv7_session.h. */
    uint64_t history_base;
    uint32_t history_epoch;
    /* Size of the single reservation that holds this struct and its arrays. */
    size_t reserved_bytes;
    /* The GPU's view of channel, time and wkv, which it updates in place; see rwkv7_metal_wrap_state. */
    void *gpu;
} Rwkv7ModelState;

typedef struct Rwkv7TimeMixWeights {
    const uint16_t *x_r;
    const uint16_t *x_w;
    const uint16_t *x_k;
    const uint16_t *x_v;
    const uint16_t *x_a;
    const uint16_t *x_g;
    const uint16_t *w0;
    const uint16_t *w1;
    const uint16_t *w2;
    const uint16_t *a0;
    const uint16_t *a1;
    const uint16_t *a2;
    const uint16_t *g1;
    const uint16_t *g2;
    const uint16_t *v0;
    const uint16_t *v1;
    const uint16_t *v2;
    const uint16_t *k_k;
    const uint16_t *k_a;
    const uint16_t *r_k;
    const void *receptance;
    const void *key;
    const void *value;
    const uint16_t *group_norm_weight;
    const uint16_t *group_norm_bias;
    const void *output;
    uint32_t receptance_type;
    uint32_t key_type;
    uint32_t value_type;
    uint32_t output_type;
} Rwkv7TimeMixWeights;

typedef struct Rwkv7BlockWeights {
    Rwkv7TimeMixWeights time_mix;
    const uint16_t *attention_norm_weight;
    const uint16_t *attention_norm_bias;
    const uint16_t *ffn_norm_weight;
    const uint16_t *ffn_norm_bias;
    const uint16_t *ffn_x_k;
    const void *ffn_key;
    const void *ffn_value;
    uint32_t ffn_key_type;
    uint32_t ffn_value_type;
} Rwkv7BlockWeights;

/* Everything the forward pass reads from the model; every pointer lies in the bound AOT file. */
typedef struct Rwkv7ForwardWeights {
    const Rwkv7ModelConfig *config;
    const uint16_t *embedding;
    const uint16_t *pre_norm_weight;
    const uint16_t *pre_norm_bias;
    const uint16_t *output_norm_weight;
    const uint16_t *output_norm_bias;
    const void *output;
    const Rwkv7BlockWeights *blocks;
} Rwkv7ForwardWeights;

Rwkv7Metal *rwkv7_metal_init(const char *metallib_path);
/* Creates the pipelines and scratch memory of the forward pass for a model. */
int rwkv7_metal_reserve_forward(Rwkv7Metal *context, const Rwkv7ModelConfig *config);
/*
 * Keeps a transposed copy of the first-stage low-rank matrices of every layer, for the forward pass.
 * Called once the layers' weights are known, before the first forward pass.
 */
int rwkv7_metal_prepare_lowrank(
    Rwkv7Metal *context, const Rwkv7ModelConfig *config, const Rwkv7BlockWeights *blocks
);
/*
 * Lets the GPU update a state in place. channel, time and wkv must start on a page and be padded
 * to whole pages. The handle is released with rwkv7_metal_unwrap_state.
 */
void *rwkv7_metal_wrap_state(
    Rwkv7Metal *context, Rwkv7ModelState *state, size_t shift_bytes, size_t wkv_bytes
);
void rwkv7_metal_unwrap_state(void *handle);
/*
 * Runs `count` tokens (at most RWKV7_FORWARD_BATCH) through the whole model in one command buffer and
 * advances the state. When logits is not NULL it receives those of the last token.
 */
int rwkv7_metal_forward(
    Rwkv7Metal *context, const Rwkv7ForwardWeights *weights, Rwkv7ModelState *state,
    const uint32_t *tokens, uint32_t count, float *logits
);
int rwkv7_metal_bind_file(
    Rwkv7Metal *context, void *mapping, size_t length
);
void rwkv7_metal_unbind_file(Rwkv7Metal *context, const void *mapping);
int rwkv7_metal_wkv_update(
    Rwkv7Metal *context,
    const float *state,
    const float *decay,
    const float *normalized_key,
    const float *gate_a,
    const float *value,
    const float *key,
    float *next_state,
    uint32_t heads,
    uint32_t head_size
);
int rwkv7_metal_fp16_gemv(
    Rwkv7Metal *context,
    const uint16_t *weights,
    const uint16_t *input,
    float *output,
    uint32_t rows,
    uint32_t columns
);
int rwkv7_metal_time_mix(
    Rwkv7Metal *context,
    const Rwkv7TimeMixWeights *weights,
    const float *x,
    const float *first_value,
    const float *previous,
    const float *state,
    float *attention_output,
    float *next_first_value,
    float *next_state,
    uint32_t hidden_size,
    uint32_t heads,
    uint32_t head_size,
    uint32_t decay_rank,
    uint32_t a_rank,
    uint32_t gate_rank,
    uint32_t value_rank,
    float norm_epsilon,
    int use_value_mix
);
int rwkv7_metal_block(
    Rwkv7Metal *context,
    const Rwkv7BlockWeights *weights,
    const float *residual,
    const float *first_value,
    const float *previous_time,
    const float *previous_channel,
    const float *state,
    float *next_residual,
    float *next_first_value,
    float *next_time,
    float *next_channel,
    float *next_state,
    uint32_t hidden_size,
    uint32_t heads,
    uint32_t head_size,
    uint32_t intermediate_size,
    uint32_t decay_rank,
    uint32_t a_rank,
    uint32_t gate_rank,
    uint32_t value_rank,
    float norm_epsilon,
    int use_value_mix
);
Rwkv7Model *rwkv7_model_open(Rwkv7Metal *metal, const char *aot_path);
void rwkv7_model_close(Rwkv7Model *model);
const Rwkv7ModelConfig *rwkv7_model_config(const Rwkv7Model *model);
const char *rwkv7_model_fingerprint(const Rwkv7Model *model);
Rwkv7ModelState *rwkv7_model_state_create(const Rwkv7Model *model);
void rwkv7_model_state_release(Rwkv7ModelState *state);
int rwkv7_model_step(
    Rwkv7Model *model,
    Rwkv7ModelState *state,
    uint32_t token_id,
    float *logits
);
/* Runs a prompt through the model, many tokens per pass; logits (optional) are those of the last token. */
int rwkv7_model_prefill(
    Rwkv7Model *model,
    Rwkv7ModelState *state,
    const uint32_t *tokens,
    size_t count,
    float *logits
);
/*
 * Creates the scratch buffers for the largest call the model makes, so
 * that decoding never allocates.
 */
int rwkv7_metal_reserve(
    Rwkv7Metal *context, uint32_t hidden_size, uint32_t intermediate_size,
    uint32_t heads, uint32_t head_size, uint32_t vocab_size
);
uint64_t rwkv7_metal_reserved_bytes(const Rwkv7Metal *context);
/* Worst-case memory of a model: its mapped weights and everything reserved. */
int rwkv7_model_budget(
    const Rwkv7Model *model, uint64_t *mapped_bytes, uint64_t *reserved_bytes
);
void rwkv7_metal_reset_metrics(Rwkv7Metal *context);
Rwkv7MetalMetrics rwkv7_metal_metrics(const Rwkv7Metal *context);
void rwkv7_metal_release(Rwkv7Metal *context);

#ifdef __cplusplus
}
#endif

#endif
