/* The least recently used KV caches go first when the caches take more disk than the limit. */
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "kv_cache_limit.h"

static char root[256];
static const uint64_t MIB = 1 << 20;

static void make_session(uint64_t id, int mib, long age_seconds) {
    char directory[512], path[600];
    snprintf(directory, sizeof directory, "%s/session/%016llX", root, (unsigned long long)id);
    mkdir(directory, 0700);
    const char* files[] = {"attention.kv", "mamba.state", "context.meta"};
    for (int f = 0; f < 3; f++) {
        snprintf(path, sizeof path, "%s/%s", directory, files[f]);
        int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        assert(fd >= 0);
        if (f == 0) {   /* real data, so that the blocks on disk are what the size says */
            char* block = malloc(MIB);
            memset(block, 'k', MIB);
            for (int i = 0; i < mib; i++) assert(write(fd, block, MIB) == (ssize_t)MIB);
            free(block);
        } else if (f == 1) {
            assert(write(fd, "state", 5) == 5);
        } else {
            assert(write(fd, "meta", 4) == 4);
        }
        close(fd);
        struct timeval times[2];
        gettimeofday(&times[0], NULL);
        times[0].tv_sec -= age_seconds;
        times[1] = times[0];
        utimes(path, times);
    }
}

static int has_cache(uint64_t id) {
    char path[600];
    snprintf(path, sizeof path, "%s/session/%016llX/attention.kv", root, (unsigned long long)id);
    return access(path, F_OK) == 0;
}

static int has_state(uint64_t id) {
    char path[600];
    snprintf(path, sizeof path, "%s/session/%016llX/mamba.state", root, (unsigned long long)id);
    return access(path, F_OK) == 0;
}

static int has_session(uint64_t id) {
    char path[600];
    snprintf(path, sizeof path, "%s/session/%016llX/context.meta", root, (unsigned long long)id);
    return access(path, F_OK) == 0;
}

int main(void) {
    snprintf(root, sizeof root, "/tmp/kvlimit-%d", (int)getpid());
    char path[600];
    snprintf(path, sizeof path, "%s", root);
    mkdir(path, 0700);
    snprintf(path, sizeof path, "%s/session", root);
    mkdir(path, 0700);
    setenv("MOIRAE_PATH", root, 1);

    /* Four sessions of 10 MiB, the oldest first: 1 is the least recently used, 4 the most. */
    for (int i = 1; i <= 4; i++) make_session((uint64_t)i, 10, 4000 - i * 1000);
    assert(moirae_trim_kv_caches(100 * MIB, 0) == 0);                     /* under the limit: nothing goes */
    assert(has_cache(1) && has_cache(2) && has_cache(3) && has_cache(4));
    assert(moirae_trim_kv_caches(0, 0) == 0);                              /* no limit: nothing goes */
    assert(moirae_trim_kv_caches(25 * MIB, 0) == 2);                       /* 40 MiB down to 25: the two oldest */
    assert(!has_cache(1) && !has_state(1) && !has_cache(2) && has_cache(3) && has_cache(4));
    assert(has_session(1) && has_session(2));                              /* the session itself is never removed */

    /* The session that is in use is kept though it is the oldest; a running backend's too. */
    make_session(5, 10, 9000);
    make_session(6, 10, 8000);
    assert(moirae_trim_kv_caches(35 * MIB, 5) == 1);                       /* 40 MiB down to 30: 5 is the oldest, kept; 6 goes */
    assert(has_cache(5) && !has_cache(6) && has_cache(3) && has_cache(4));
    char lock[600];
    snprintf(lock, sizeof lock, "%s/session/%016llX/backend.lock", root, 3ull);
    int fd = open(lock, O_CREAT | O_RDWR, 0600);
    assert(fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0);
    moirae_trim_kv_caches(1 * MIB, 5);
    assert(has_cache(3) && has_cache(5) && !has_cache(4));                 /* a held backend.lock protects 3, and 5 is the one in use */
    close(fd);

    setenv("MOIRAE_KV_CACHE_LIMIT_BYTES", "12345", 1);
    assert(moirae_kv_cache_limit() == 12345);
    setenv("MOIRAE_KV_CACHE_LIMIT_BYTES", "lots", 1);
    assert(moirae_kv_cache_limit() == (uint64_t)32 << 30);
    unsetenv("MOIRAE_KV_CACHE_LIMIT_BYTES");
    assert(moirae_kv_cache_limit() == (uint64_t)32 << 30);

    /* A cache file that took more disk than its rows need gives the rest back, and keeps the rows. */
    {
        const uint64_t row = 2048, block = 16 * MIB, rows = block / row;
        snprintf(path, sizeof path, "%s/tail.kv", root);
        fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        assert(fd >= 0 && ftruncate(fd, (off_t)(4 * block)) == 0);
        char* fill = malloc(MIB);
        memset(fill, 'z', MIB);
        for (uint64_t at = 0; at < 4 * block; at += MIB) assert(pwrite(fd, fill, MIB, (off_t)at) == (ssize_t)MIB);
        fsync(fd);
        struct stat info;
        assert(fstat(fd, &info) == 0 && (uint64_t)info.st_blocks * 512 >= 4 * block);       /* all of it is allocated */
        assert(moirae_kv_release_tail(path, rows, row, block, 4, 0) == 0);                  /* every row is valid: nothing to give */
        assert(moirae_kv_release_tail(path, 1000, row, block, 4, 64 * MIB) == 0);           /* within the slack: left alone */
        int64_t given = moirae_kv_release_tail(path, 1000, row, block, 4, 1 * MIB);
        assert(given > (int64_t)(4 * block - 4 * 1000 * row - 4 * MIB));                    /* all but the rows and a block's rounding */
        assert(fstat(fd, &info) == 0 && (uint64_t)info.st_blocks * 512 < 4 * 1000 * row + 4 * MIB);
        char head[4] = "";
        for (unsigned b = 0; b < 4; b++) {                                                    /* the rows are what they were */
            assert(pread(fd, head, 4, (off_t)(b * block + 999 * row)) == 4 && !memcmp(head, "zzzz", 4));
            assert(pread(fd, head, 4, (off_t)(b * block + 1000 * row + 8192)) == 4 && !memcmp(head, "\0\0\0\0", 4));
        }
        assert(moirae_kv_release_tail("/nonexistent/cache", 1, row, block, 4, 0) == -1);
        free(fill);
        close(fd);
    }

    char command[700];
    snprintf(command, sizeof command, "rm -rf %s", root);
    (void)!system(command);
    printf("test_kv_cache_limit: ok\n");
    return 0;
}
