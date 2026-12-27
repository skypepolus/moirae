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

/* After the last prefill command buffer completes, before emitting the first token. */
int granite_checkpoint_save(const GraniteCheckpoint *cache, uint32_t next_token, uint32_t limit);
int granite_checkpoint_restore(const GraniteCheckpoint *cache, uint32_t *next_token, uint32_t *limit);
int granite_checkpoint_remove(uint64_t session_id);

#endif
