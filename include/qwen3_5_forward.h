#ifndef QWEN3_5_FORWARD_H
#define QWEN3_5_FORWARD_H

#include <stddef.h>
#include <stdint.h>

#include "qwen3_5_weights.h"

/* The most tokens one forward pass takes (its activation buffers are this many rows). */
#define Q35_MAX_TOKENS 2048

typedef struct Q35Forward Q35Forward;

/* Bytes of KV cache for `context` positions: the key and value of each full-attention layer. */
size_t q35_kv_bytes(uint32_t context);

/*
 * Allocates the activation buffers and the Gated DeltaNet state (all of the conversation's recurrent
 * memory: it does not grow with the context). `weights_buffer` holds the AOT file and `kv_buffer`
 * q35_kv_bytes(context) bytes, both bound to Metal. Returns NULL on failure.
 */
Q35Forward *q35_create(const Q35Weights *weights, void *weights_buffer, void *kv_buffer, uint32_t context);

/* The row the embeddings of the next tokens go in (FP16 [Q35_MAX_TOKENS][hidden]). */
void *q35_hidden(const Q35Forward *f);
/* The final-norm output of the last pass (FP16 [tokens][hidden]); the logits are computed from a row of it. */
void *q35_norm(const Q35Forward *f);

/*
 * Runs the layers over `tokens` rows of the hidden buffer that hold the embeddings of the tokens at KV
 * positions kv_start...; `rope_base` is added to a position to give its rotary angle. The Gated DeltaNet
 * state carries over from the previous call, so the passes must follow one another in order.
 */
void q35_forward(Q35Forward *f, uint32_t tokens, uint32_t kv_start, uint64_t rope_base);

/* Zeroes the recurrent state, to start a new sequence. */
void q35_reset(Q35Forward *f);

#endif
