#ifndef RWKV7_SESSION_H
#define RWKV7_SESSION_H

#include "rwkv7_metal.h"
#include <stdint.h>

#define RWKV7_SESSION_STATE_VERSION 3u
#define RWKV7_FINGERPRINT_SIZE 64
#define RWKV7_STATE_HEADER_V2_SIZE 144u

/*
 * The state file is written after every reply, so it always covers the whole
 * history. That is what lets the history be reset: once the state covers every
 * token in it, the tokens are only a transcript and a new history may start.
 *
 * seen_tokens counts every token the state absorbed. history_base is how many
 * of them precede history offset 0, so the next unprocessed history offset is
 * start_offset + seen_tokens - history_base. history_epoch counts resets and
 * matches the epoch in the session metadata; the two differ by one only while
 * a reset is being adopted.
 */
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
    uint32_t history_epoch; /* the "reserved" word of version 2, always zero there */
    char aot_fingerprint[RWKV7_FINGERPRINT_SIZE];
    uint64_t channel_bytes;
    uint64_t time_bytes;
    uint64_t wkv_bytes;
    uint64_t first_value_bytes;
    uint64_t history_base; /* version 3 and later */
} Rwkv7StateHeader;

int rwkv7_session_state_path(
    uint64_t session_id, char *path, size_t path_size
);
int rwkv7_session_state_save(
    uint64_t session_id,
    const Rwkv7Model *model,
    const Rwkv7ModelState *state
);
/* Returns 0, 1 when there is no state file, or -1. Reads version 2 and 3 files. */
int rwkv7_session_state_load(
    uint64_t session_id,
    const Rwkv7Model *model,
    Rwkv7ModelState *state
);
int rwkv7_session_state_remove(uint64_t session_id);

typedef enum {
    RWKV7_POSITION_OK,
    RWKV7_POSITION_RESET_ADOPTED, /* the history was reset since the state was saved */
    RWKV7_POSITION_INCONSISTENT
} Rwkv7PositionResult;

/*
 * Reconciles the saved state with the session metadata and returns the next
 * history offset to process. The metadata epoch is one ahead of the state's
 * after the input frontend reset the history and before the next reply saved
 * the state; then every token the state absorbed precedes the new history, so
 * the state's base moves up to its seen_tokens and processing restarts at the
 * history's beginning. `has_state` is 0 when no state file exists.
 */
Rwkv7PositionResult rwkv7_session_position(
    Rwkv7ModelState *state, int has_state,
    uint64_t start_offset, uint64_t end_offset, uint32_t metadata_epoch,
    uint64_t *processed
);

#endif
