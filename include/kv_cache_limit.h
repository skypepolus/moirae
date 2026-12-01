#ifndef MOIRAE_KV_CACHE_LIMIT_H
#define MOIRAE_KV_CACHE_LIMIT_H

#include <stdint.h>

/*
 * The KV caches that backends keep in their session directories (<session>/attention.kv, with the state checkpoint
 * <session>/mamba.state beside it) save a restart from reading a conversation's history again, and a long conversation's
 * is gigabytes. They are only a backup of what the session's token history can rebuild, so when they take more disk
 * than a limit the least recently used ones go first, and never the session itself: a session whose cache is gone is
 * read again from its history when it next runs.
 */

/* The limit in bytes: $MOIRAE_KV_CACHE_LIMIT_BYTES (0 for none), else 32 GiB. */
uint64_t moirae_kv_cache_limit(void);

/*
 * Removes the caches (and checkpoints) of the least recently used sessions until what is left takes at most `limit`
 * bytes on disk. A session is as recently used as the newer of its checkpoint and its metadata. `keep_session_id`'s is
 * never removed, nor that of a session whose backend is running (it holds <session>/backend.lock). Returns how many it
 * removed, or -1 when the session directory cannot be read. `limit` 0 removes nothing.
 */
int moirae_trim_kv_caches(uint64_t limit, uint64_t keep_session_id);

#endif
