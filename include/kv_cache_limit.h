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

/*
 * Gives the disk back that a cache file holds beyond its valid rows. The file is laid out in `blocks` blocks of
 * `block_bytes`, each holding a row of `row_bytes` per position, and only the first `valid_rows` rows of each block are
 * worth keeping; the file is otherwise sparse, so a cache takes about valid_rows * row_bytes * blocks on disk. When it
 * takes more than that and `slack_bytes` (whatever allocated the rest), the unused tails are punched out. Returns the
 * bytes given back (0 when it is within the slack), or -1 on an error (the file is left as it was).
 */
int64_t moirae_kv_release_tail(const char* path, uint64_t valid_rows, uint64_t row_bytes, uint64_t block_bytes,
                               unsigned blocks, uint64_t slack_bytes);

#endif
