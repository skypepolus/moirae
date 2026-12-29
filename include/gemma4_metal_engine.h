#ifndef GEMMA4_METAL_ENGINE_H
#define GEMMA4_METAL_ENGINE_H

#include <stdint.h>

#include "gemma4_config.h"

/*
 * Gemma 4 31B text engine on Metal (Step 2b: Q8_0, Step 2c: Q4_K_M).
 *
 * Chunked prefill (chunks of at most GEMMA4_METAL_PREFILL_CHUNK tokens,
 * KV appended per chunk) plus single-token decode through the same
 * batched forward, with M = 1. KV caches are per layer: sliding layers
 * keep GEMMA4_SLIDING_WINDOW rows, full layers keep up to
 * GEMMA4_INITIAL_CONTEXT_CAP rows. The hidden-state dump layout
 * matches the Step 2a CPU oracle: (num_layers + 1) * n_tokens *
 * GEMMA4_HIDDEN fp32 values, slice 0 = scaled embeddings,
 * slice l + 1 = after layer l, pre-final-norm.
 */

#define GEMMA4_METAL_PREFILL_CHUNK 2048

typedef struct Gemma4MetalSession Gemma4MetalSession;

/* precision is "q8_0" or "q4_k_m"; the build must link the matching
 * gemma4_precision_*.c. */
Gemma4MetalSession *gemma4_metal_create(const char *aot_path, const char *metallib_path,
                                        uint32_t num_layers, const char *precision);
void gemma4_metal_free(Gemma4MetalSession *s);

/* Prefill from scratch (resets the sequence). When dump_hidden is set,
 * per-layer hidden states are recorded into the session dump. */
int gemma4_metal_prefill(Gemma4MetalSession *s, const int32_t *tokens, uint32_t n_tokens,
                         int dump_hidden);

/* One prefill chunk at an explicit base position (incremental prefill
 * for session backends): embed + forward_layers, seq_len becomes
 * base_pos + n. n must not exceed GEMMA4_METAL_PREFILL_CHUNK. */
int gemma4_metal_prefill_chunk(Gemma4MetalSession *s, const int32_t *tokens, uint32_t n,
                               uint64_t base_pos);

/* Ingest token_in at seq_len and compute raw (un-softcapped) logits in
 * the session logits buffer; seq_len advances by one. The returned
 * buffer is the Metal logits buffer (half values); callers read it via
 * gemma4_metal_buffer_contents after this returns. */
int gemma4_metal_step_logits(Gemma4MetalSession *s, int32_t token_in, void **logits_buffer);

/* Final norm + lm_head on the last hidden row of the most recent
 * prefill chunk; raw logits in the session buffer. */
int gemma4_metal_last_logits_raw(Gemma4MetalSession *s, void **logits_buffer);

/* Argmax of the current session logits buffer. */
int gemma4_metal_argmax_logits(Gemma4MetalSession *s, int32_t *token_out);

/* One greedy decode step: ingest token_in at the current position and
 * return the argmax of the resulting logits. seq_len advances by one. */
int gemma4_metal_decode_step(Gemma4MetalSession *s, int32_t token_in, int32_t *token_out);

/* Last-position logits after a prefill, final softcap applied. */
int gemma4_metal_last_logits(Gemma4MetalSession *s, float *out_logits);

uint32_t gemma4_metal_seq_len(const Gemma4MetalSession *s);
uint32_t gemma4_metal_num_layers(const Gemma4MetalSession *s);

/* Host hidden-state dump from the last dump_hidden prefill, or NULL. */
const float *gemma4_metal_hidden_dump(const Gemma4MetalSession *s);
uint32_t gemma4_metal_hidden_dump_tokens(const Gemma4MetalSession *s);

#endif /* GEMMA4_METAL_ENGINE_H */