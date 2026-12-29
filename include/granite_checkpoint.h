#ifndef GRANITE_CHECKPOINT_H
#define GRANITE_CHECKPOINT_H

#include "moirae_sampler.h"
#include "qwen_session.h"

typedef struct {
    QwenSession *session;
    MoiraeSampler *sampler;
    const char *weights_path;
    void *kv;
    size_t kv_bytes;
} GraniteCheckpoint;

/* One-shot checkpoint after prefill, before the first token is emitted. */
int granite_checkpoint_save(const GraniteCheckpoint *cache, uint32_t next_token, uint32_t limit);
int granite_checkpoint_restore(const GraniteCheckpoint *cache, uint32_t *next_token, uint32_t *limit);
int granite_checkpoint_remove(uint64_t session_id);

/* Durable snapshot of a completed reply, reusable by APFS forks. Returns 1 when none exists. */
int granite_checkpoint_save_turn(const GraniteCheckpoint *cache);
int granite_checkpoint_restore_turn(const GraniteCheckpoint *cache);

#endif
