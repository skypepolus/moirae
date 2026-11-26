#ifndef RWKV7_SESSION_H
#define RWKV7_SESSION_H

#include "rwkv7_metal.h"
#include <stdint.h>

#define RWKV7_SESSION_STATE_VERSION 1u
#define RWKV7_FINGERPRINT_SIZE 64

typedef struct __attribute__((packed)) {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    uint64_t seen_tokens;
    uint32_t hidden_size;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_layers;
    uint32_t float_bytes;
    uint32_t reserved;
    char source_fingerprint[RWKV7_FINGERPRINT_SIZE];
    uint64_t channel_bytes;
    uint64_t time_bytes;
    uint64_t wkv_bytes;
    uint64_t first_value_bytes;
} Rwkv7StateHeader;

int rwkv7_session_state_path(
    uint64_t session_id, char *path, size_t path_size
);
int rwkv7_session_state_save(
    uint64_t session_id,
    const Rwkv7Model *model,
    const Rwkv7ModelState *state
);
int rwkv7_session_state_load(
    uint64_t session_id,
    const Rwkv7Model *model,
    Rwkv7ModelState *state
);
int rwkv7_session_state_remove(uint64_t session_id);

#endif
