#ifndef MOIRAE_PATHS_H
#define MOIRAE_PATHS_H

#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* The suite's own home, $MYTH_OF_ER_HOME: an absolute path that stands in for $HOME for the suite's trees (.moirae,
 * .moirai, .ananke), so that a whole installation can live in one directory, for a rehearsal or a test, without a second
 * account. Returns 1 with the path (no trailing slash) in buf, 0 when it is unset or empty, -1 with the reason on stderr
 * when it is not absolute or too long (never replaced by the real home). */
static inline int moirae_suite_home(char *buf, size_t size) {
    const char *set = getenv("MYTH_OF_ER_HOME");
    int n;
    if (!set || !*set) return 0;
    if (set[0] != '/') {
        fprintf(stderr, "MYTH_OF_ER_HOME must be an absolute path, not \"%s\".\n", set);
        return -1;
    }
    n = snprintf(buf, size, "%s", set);
    if (n < 0 || (size_t)n >= size) {
        fprintf(stderr, "The MYTH_OF_ER_HOME path is too long.\n");
        return -1;
    }
    while (n > 1 && buf[n - 1] == '/') buf[--n] = '\0';
    return 1;
}

/* Where Moirae keeps its binaries (bin/), models, weights and sessions (session/): $MOIRAE_PATH, an absolute
 * path that lets a debugging, sandboxed or test run keep clear of the real tree, else $MYTH_OF_ER_HOME/.moirae,
 * else $HOME/.moirae.
 * Returns 0, or -1 with the reason on stderr; a bad MOIRAE_PATH or MYTH_OF_ER_HOME is never replaced by the default. */
static inline int moirae_path(char *buf, size_t size) {
    const char *set = getenv("MOIRAE_PATH");
    char suite[PATH_MAX];
    int n, found;
    if (set && *set) {
        if (set[0] != '/') {
            fprintf(stderr, "MOIRAE_PATH must be an absolute path, not \"%s\".\n", set);
            return -1;
        }
        n = snprintf(buf, size, "%s", set);
        while (n > 1 && buf[n - 1] == '/') buf[--n] = '\0';
    } else if ((found = moirae_suite_home(suite, sizeof suite)) != 0) {
        if (found < 0) return -1;
        n = snprintf(buf, size, "%s/.moirae", suite);
    } else {
        const char *home = getenv("HOME");
        if (!home || !*home) {
            fprintf(stderr, "HOME environment variable is not set (nor is MOIRAE_PATH).\n");
            return -1;
        }
        n = snprintf(buf, size, "%s/.moirae", home);
    }
    if (n < 0 || (size_t)n >= size) {
        fprintf(stderr, "The Moirae directory path is too long.\n");
        return -1;
    }
    return 0;
}

/* Backends ship their Metal libraries next to the executable, so an installed
 * tree works from any directory. Returns the library of that name beside the
 * running binary when it exists, otherwise the compiled-in path unchanged. */
static inline const char *moirae_resource_path(const char *path, char *buf, size_t size) {
    char exe[PATH_MAX], real[PATH_MAX];
    uint32_t n = sizeof exe;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (_NSGetExecutablePath(exe, &n) != 0 || !realpath(exe, real)) return path;
    char *slash = strrchr(real, '/');
    if (!slash) return path;
    *slash = '\0';
    if (strlen(real) + strlen(base) + 2 > size) return path;
    strcpy(buf, real);
    strcat(buf, "/");
    strcat(buf, base);
    return access(buf, R_OK) == 0 ? buf : path;
}

/* `mkdir -p` with mode 0700: $MOIRAE_PATH and $MOIRAE_TMP may be anywhere, so their parents may be missing. */
static inline int moirae_make_tree(const char *path) {
    char partial[4096];
    size_t length = strlen(path);
    if (length == 0 || length >= sizeof partial) return -1;
    memcpy(partial, path, length + 1);
    for (size_t i = 1; i <= length; i++) {
        if (partial[i] != '/' && partial[i] != '\0') continue;
        char saved = partial[i];
        partial[i] = '\0';
        if (mkdir(partial, 0700) != 0 && errno != EEXIST) return -1;
        partial[i] = saved;
    }
    struct stat info;
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode) ? 0 : -1;
}

/* Where the backends keep their large scratch files (the mmap'd KV cache): $MOIRAE_TMP, an absolute path, else
 * /tmp. Like moirae_path(), a value that is not absolute is an error, never a quiet fall back. */
static inline int moirae_tmp_path(char *buf, size_t size) {
    const char *set = getenv("MOIRAE_TMP");
    int n;
    if (set && *set) {
        if (set[0] != '/') {
            fprintf(stderr, "MOIRAE_TMP must be an absolute path, not \"%s\".\n", set);
            return -1;
        }
        n = snprintf(buf, size, "%s", set);
        while (n > 1 && buf[n - 1] == '/') buf[--n] = '\0';
    } else {
        n = snprintf(buf, size, "/tmp");
    }
    if (n < 0 || (size_t)n >= size) {
        fprintf(stderr, "The Moirae temporary directory path is too long.\n");
        return -1;
    }
    return 0;
}

#endif
