#ifndef MUSE_FORWARD_H
#define MUSE_FORWARD_H

#include <stddef.h>
#include <stdint.h>

#include "muse_weights.h"

typedef struct MuseForward MuseForward;

size_t muse_kv_bytes(uint32_t context);
size_t muse_layer_key_offset(uint32_t layer, uint32_t context);
size_t muse_layer_value_offset(uint32_t layer, uint32_t context);
size_t muse_layer_cache_capacity(uint32_t layer, uint32_t context);

MuseForward *muse_create(
    const MuseWeights *weights, void *weights_buffer, void *kv_buffer,
    uint32_t context);

void *muse_hidden(const MuseForward *forward);
void *muse_norm(const MuseForward *forward);

void muse_normalize_embeddings(
    MuseForward *forward, uint32_t tokens);
void muse_copy_rows(
    MuseForward *forward, uint32_t destination,
    void *features, uint64_t source, uint32_t tokens);
void muse_lm_head(
    MuseForward *forward, void *logits, uint32_t row);
void muse_forward(
    MuseForward *forward, uint32_t tokens, uint32_t kv_start);
int muse_forward_with_progress(
    MuseForward *forward, uint32_t tokens, uint32_t kv_start,
    int (*completed)(void *, uint32_t), void *context);
void muse_softcap_logits(MuseForward *forward, void *logits);

#endif
