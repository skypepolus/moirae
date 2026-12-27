#ifndef QWEN3_5_IMAGE_H
#define QWEN3_5_IMAGE_H

#include <stdint.h>
#include <stdio.h>

#include "moirae_paths.h"

/*
 * How an image reaches the backend of Qwen3.8. The input frontend decodes it, cuts it into patches (the image
 * processor's resize, normalization and patch order) and writes them to
 *
 *   <MOIRAE_PATH>/session/<session id>/images/<history index>.patches
 *
 * where the history index is that of the image's first token in the session history. The backend finds the
 * run of image tokens at that index, reads the file, and runs the vision tower on the patches. A new
 * submission of the same history index (an earlier one that failed) replaces the file.
 */

#define Q35_IMAGE_MAGIC "Q35IMG01"

typedef struct {
    char magic[8];
    uint32_t grid_t, grid_h, grid_w;  /* the grid of patches; one frame for an image */
    uint32_t patch_values;            /* FP16 values per patch, a multiple of 8 */
    uint32_t reserved[2];
} Q35ImageHeader;                      /* 32 bytes, then FP16 patches [t * h * w][patch_values] */

/* The patch grid's side limit, so that an image fits the vision tower's buffers (patches in all). */
#define Q35_MAX_IMAGE_PATCHES 16384u

/* The path of an image's patch file; 0, or -1 with a message on standard error. */
static inline int q35_image_path(uint64_t session_id, uint64_t history_index, char *path, size_t size, int directory) {
    char root[2048];
    if (moirae_path(root, sizeof root) != 0) return -1;
    int n = directory ? snprintf(path, size, "%s/session/%016llX/images", root, (unsigned long long)session_id)
                      : snprintf(path, size, "%s/session/%016llX/images/%llu.patches", root,
                                 (unsigned long long)session_id, (unsigned long long)history_index);
    if (n < 0 || (size_t)n >= size) {
        fprintf(stderr, "The image path is too long.\n");
        return -1;
    }
    return 0;
}

#endif
