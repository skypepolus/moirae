#ifndef MOIRAE_PATHS_H
#define MOIRAE_PATHS_H

#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

#endif
