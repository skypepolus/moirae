#include "kv_cache_limit.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "moirae_paths.h"
#include "qwen_session.h"

#define DEFAULT_LIMIT (UINT64_C(32) << 30)

typedef struct {
    uint64_t id, bytes;
    time_t used;
    char dir[4096];
} Cache;

uint64_t moirae_kv_cache_limit(void) {
    const char* configured = getenv("MOIRAE_KV_CACHE_LIMIT_BYTES");
    char* rest = NULL;
    if (configured && *configured) {
        unsigned long long value = strtoull(configured, &rest, 10);
        if (rest != configured && !*rest) return value;
        fprintf(stderr, "[KV] Ignoring MOIRAE_KV_CACHE_LIMIT_BYTES=%s: not a number of bytes.\n", configured);
    }
    return DEFAULT_LIMIT;
}

static int by_use(const void* a, const void* b) {
    const Cache *x = a, *y = b;
    return x->used < y->used ? -1 : x->used > y->used;
}

static uint64_t allocated(const char* path, time_t* modified) {
    struct stat info;
    if (stat(path, &info) != 0 || !S_ISREG(info.st_mode)) return 0;
    if (modified && info.st_mtime > *modified) *modified = info.st_mtime;
    return (uint64_t)info.st_blocks * 512;
}

/* Whether a backend runs on this session: it holds the lock on <session>/backend.lock. */
static int backend_running(const char* directory) {
    char path[4200];
    snprintf(path, sizeof path, "%s/backend.lock", directory);
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) return 0;
    int held = flock(descriptor, LOCK_EX | LOCK_NB) != 0;
    if (!held) flock(descriptor, LOCK_UN);
    close(descriptor);
    return held;
}

int64_t moirae_kv_release_tail(const char* path, uint64_t valid_rows, uint64_t row_bytes, uint64_t block_bytes,
                               unsigned blocks, uint64_t slack_bytes) {
    int descriptor = open(path, O_RDWR);
    if (descriptor < 0) return -1;
    struct stat info;
    if (fstat(descriptor, &info) != 0) {
        close(descriptor);
        return -1;
    }
    const uint64_t before = (uint64_t)info.st_blocks * 512, kept = valid_rows * row_bytes * blocks;
    if (before <= kept + slack_bytes) {
        close(descriptor);
        return 0;
    }
    const uint64_t unit = info.st_blksize > 0 ? (uint64_t)info.st_blksize : 4096;
    const uint64_t from = (valid_rows * row_bytes + unit - 1) / unit * unit;    /* the first whole file block after the rows */
    int result = 0;
    if (from < block_bytes) {
        for (unsigned block = 0; block < blocks && result == 0; block++) {
            struct fpunchhole hole = {0, 0, (off_t)(block * block_bytes + from), (off_t)(block_bytes - from)};
            if (fcntl(descriptor, F_PUNCHHOLE, &hole) != 0) result = -1;
        }
    }
    if (result == 0) result = fsync(descriptor);
    int64_t given = -1;
    if (result == 0 && fstat(descriptor, &info) == 0) {
        const uint64_t after = (uint64_t)info.st_blocks * 512;
        given = (int64_t)(before > after ? before - after : 0);
    }
    close(descriptor);
    return given;
}

int moirae_trim_kv_caches(uint64_t limit, uint64_t keep_session_id) {
    if (limit == 0) return 0;
    char root[4096], sessions[4200];
    if (moirae_path(root, sizeof root) != 0) return -1;
    snprintf(sessions, sizeof sessions, "%s/session", root);
    DIR* directory = opendir(sessions);
    if (!directory) return errno == ENOENT ? 0 : -1;
    size_t count = 0, capacity = 64;
    Cache* caches = malloc(capacity * sizeof *caches);
    uint64_t total = 0;
    for (struct dirent* entry; caches && (entry = readdir(directory));) {
        if (strlen(entry->d_name) != 16 || strspn(entry->d_name, "0123456789ABCDEFabcdef") != 16) continue;
        Cache cache = {0};
        char path[4400];
        snprintf(cache.dir, sizeof cache.dir, "%s/%s", sessions, entry->d_name);
        snprintf(path, sizeof path, "%s/%s", cache.dir, QWEN_SESSION_PERSISTENT_KV_NAME);
        cache.bytes = allocated(path, NULL);
        snprintf(path, sizeof path, "%s/mamba.state", cache.dir);
        cache.bytes += allocated(path, &cache.used);
        snprintf(path, sizeof path, "%s/context.meta", cache.dir);
        allocated(path, &cache.used);
        if (cache.bytes == 0) continue;
        cache.id = strtoull(entry->d_name, NULL, 16);
        if (count == capacity) {
            Cache* grown = realloc(caches, (capacity *= 2) * sizeof *caches);
            if (!grown) break;
            caches = grown;
        }
        caches[count++] = cache;
        total += cache.bytes;
    }
    closedir(directory);
    int removed = 0;
    if (caches && total > limit) {
        qsort(caches, count, sizeof *caches, by_use);
        for (size_t i = 0; i < count && total > limit; i++) {
            if (caches[i].id == keep_session_id || backend_running(caches[i].dir)) continue;
            char path[4400];
            snprintf(path, sizeof path, "%s/%s", caches[i].dir, QWEN_SESSION_PERSISTENT_KV_NAME);
            unlink(path);
            snprintf(path, sizeof path, "%s/mamba.state", caches[i].dir);
            unlink(path);
            fprintf(stderr, "[KV] Removed the cache of session %016llX (%.0f MiB) to keep the caches under %.0f MiB.\n",
                    (unsigned long long)caches[i].id, (double)caches[i].bytes / (1 << 20), (double)limit / (1 << 20));
            total -= caches[i].bytes;
            removed++;
        }
    }
    free(caches);
    return removed;
}
