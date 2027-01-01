#ifndef QWEN3_5_FORWARD_H
#define QWEN3_5_FORWARD_H

#include <stddef.h>
#include <stdint.h>

#include "qwen3_5_weights.h"

/* The most tokens one forward pass takes (its activation buffers are this many rows). */
#define Q35_DEFAULT_PREFILL_TOKENS 2048u
#ifdef Q35_KIVI
#define Q35_MAX_TOKENS 8192
#else
#define Q35_MAX_TOKENS Q35_DEFAULT_PREFILL_TOKENS
#endif

typedef struct Q35Forward Q35Forward;

/* Bytes of KV cache for `context` positions: the key and value of each full-attention layer. */
size_t q35_kv_bytes(uint32_t context);

/*
 * Allocates the activation buffers and the Gated DeltaNet state (all of the conversation's recurrent
 * memory: it does not grow with the context). `weights_buffer` holds the AOT file and `kv_buffer`
 * q35_kv_bytes(context) bytes, both bound to Metal. Returns NULL on failure.
 */
Q35Forward *q35_create(const Q35Weights *weights, void *weights_buffer, void *kv_buffer, uint32_t context);

/*
 * Bytes q35_create mapped besides its Metal buffers, for the memory budget: in a KIVI build whose prefill
 * attention takes the Metal 4 tensor products, the file-backed dense copy of a layer's keys and values at
 * `context` positions. Only the positions a conversation has reached are bound to Metal and physical.
 */
size_t q35_mapped_bytes(const Q35Forward *f);
/* Gives that mapping up, for a machine without room for its worst case: batches then read the packed cache. */
void q35_release_mapped(Q35Forward *f);

/* The row the embeddings of the next tokens go in (FP16 [Q35_MAX_TOKENS][hidden]). */
void *q35_hidden(const Q35Forward *f);
/* The final-norm output of the last pass (FP16 [tokens][hidden]); the logits are computed from a row of it. */
void *q35_norm(const Q35Forward *f);

/*
 * Runs the layers over `tokens` rows of the hidden buffer that hold the embeddings of the tokens at KV
 * positions kv_start...; `positions` [tokens][time, row, column] are the tokens' rotary positions (the
 * multimodal rotary embedding: all three alike for text, see qwen3_5_positions.h). The Gated DeltaNet
 * state carries over from the previous call, so the passes must follow one another in order.
 */
void q35_forward(Q35Forward *f, uint32_t tokens, uint32_t kv_start, const int32_t *positions);
int q35_forward_with_progress(Q35Forward *f, uint32_t tokens, uint32_t kv_start,
                              const int32_t *positions, int (*completed)(void *, uint32_t), void *context);

/*
 * Replaces `rows` rows of the hidden buffer, from `dst_row`, with FP16 rows of the model's width read from
 * `source`, a Metal buffer, at byte `source_offset`: the features of an image where the tokens' embeddings
 * are. Encoded after the embedding dispatch and before q35_forward; the source must not change until the
 * pass has completed.
 */
void q35_copy_rows(Q35Forward *f, void *source, uint64_t source_offset, uint32_t dst_row, uint32_t rows);

/* Zeroes the recurrent state, to start a new sequence. */
void q35_reset(Q35Forward *f);

/*
 * The recurrent state of the Gated DeltaNet layers, which is all that a conversation keeps besides the KV cache of
 * the attention layers: FP32 convolution state [layer][channel][taps - 1] and delta-rule state [layer][v head]
 * [v dim][k dim]. The sizes are fixed (they do not grow with the context). The pointers are the CPU view of Metal
 * buffers: read or write them only after metal_commit_and_wait(), and write them only between sequences' passes.
 */
size_t q35_conv_state_bytes(void);
size_t q35_delta_state_bytes(void);
void *q35_conv_state(const Q35Forward *f);
void *q35_delta_state(const Q35Forward *f);

#endif
