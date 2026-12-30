#ifndef MAMBA_CHECKPOINT_H
#define MAMBA_CHECKPOINT_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "moirae_paths.h"
#include "qwen_session.h"

/*
 * A pure Mamba2 session (no attention layers, so no key/value cache) keeps only
 * a fixed-size recurrent state. Once that state is saved, the tokens it absorbed
 * are a transcript and the history may start over; compaction is for models
 * whose cache grows with the context.
 *
 * A hybrid (Mamba and attention layers), or a dense model with sliding attention
 * rings, also keeps a key/value cache that grows with the context, so the
 * history cannot start over: the cache is as large as the context window. What
 * a checkpoint can still give it is a fast restart. The backend writes linear
 * cache rows or sealed groups to <session>/attention.kv and only then writes
 * mamba.state with MAMBA_CHECKPOINT_HAS_KV set. Muse uses the state payload for
 * an immutable snapshot of its sliding rings and, for KIVI, the raw global
 * tails and partial V blocks. Later overwrites cannot invalidate the snapshot. A backend with a
 * matching pair resumes at covers_end instead of replaying the whole history.
 *
 * The backend writes <session>/mamba.state when the history is half full. The
 * input frontend starts the history over at offset 0 only while that file covers
 * the whole history, and increments history_epoch in the session metadata. The
 * header says which epoch and which history offset the state covers:
 *
 *   epoch == metadata epoch, covers_end <= end   the state covers that prefix
 *   epoch + 1 == metadata epoch                  the history was reset since, so
 *                                                the state covers none of it
 */
#define MAMBA_CHECKPOINT_VERSION 1u
#define MAMBA_CHECKPOINT_FINGERPRINT_SIZE 32
#define MAMBA_CHECKPOINT_HAS_KV 1u   /* flags: <session>/attention.kv holds the cache up to covers_end */

typedef struct __attribute__((packed)) {
    char magic[8];             /* "MAMBAST1" */
    uint32_t version;
    uint32_t header_size;
    uint32_t epoch;
    uint32_t flags;            /* MAMBA_CHECKPOINT_*; zero before hybrids were supported */
    uint64_t covers_end;       /* history offset the state has absorbed up to */
    uint64_t ssm_bytes;        /* recurrent state, or a Muse ring and tail snapshot */
    uint64_t conv_bytes;
    uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
} MambaCheckpointHeader;

static inline int mamba_checkpoint_path(uint64_t session_id, char *path, size_t size) {
    char root[4096];
    if (!path || moirae_path(root, sizeof root) != 0) return -1;
    int length = snprintf(path, size, "%s/session/%016llX/mamba.state",
                          root, (unsigned long long)session_id);
    return length >= 0 && (size_t)length < size ? 0 : -1;
}

static inline int mamba_checkpoint_kv_path(uint64_t session_id, char *path, size_t size) {
    char root[4096];
    if (!path || moirae_path(root, sizeof root) != 0) return -1;
    int length = snprintf(path, size, "%s/session/%016llX/" QWEN_SESSION_PERSISTENT_KV_NAME,
                          root, (unsigned long long)session_id);
    return length >= 0 && (size_t)length < size ? 0 : -1;
}

/* Returns 0 with a valid header, 1 when there is no checkpoint, -1 when it is unusable. */
static inline int mamba_checkpoint_read_header(uint64_t session_id, MambaCheckpointHeader *header) {
    char path[4096];
    if (mamba_checkpoint_path(session_id, path, sizeof(path)) != 0) return -1;
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) return errno == ENOENT ? 1 : -1;
    ssize_t received = read(descriptor, header, sizeof(*header));
    close(descriptor);
    if (received != (ssize_t)sizeof(*header) || memcmp(header->magic, "MAMBAST1", 8) != 0 ||
        header->version != MAMBA_CHECKPOINT_VERSION || header->header_size != sizeof(*header))
        return -1;
    return 0;
}

/* True when the checkpoint covers the whole history of `epoch`, which ends at `end`. */
static inline int mamba_checkpoint_covers(uint64_t session_id, uint32_t epoch, uint64_t end) {
    MambaCheckpointHeader header;
    return mamba_checkpoint_read_header(session_id, &header) == 0 &&
           header.epoch == epoch && header.covers_end == end;
}

#endif
