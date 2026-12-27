#ifndef MUSE_IMAGE_H
#define MUSE_IMAGE_H

#include <stdint.h>
#include <stdio.h>

#include "moirae_paths.h"

#define MUSE_IMAGE_MAGIC "MUSEIM01"
#define MUSE_MAX_IMAGE_PATCHES 16384u
#define MUSE_IMAGE_PATCH_VALUES 1176u
#define MUSE_VIDEO_MAX_GROUPS 300u
#define MUSE_IMAGE_START_TOKEN 200080u
#define MUSE_IMAGE_END_TOKEN 200081u
#define MUSE_VIDEO_START_TOKEN 200082u
#define MUSE_VIDEO_END_TOKEN 200083u
#define MUSE_VIDEO_SEPARATOR_TOKEN 200087u
#define MUSE_IMAGE_PATCH_TOKEN 200092u
#define MUSE_VIDEO_PATCH_TOKEN 200091u

typedef struct {
    char magic[8];
    uint32_t grid_t;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t patch_values;
    uint32_t reserved[2];
} MuseImageHeader;

static inline int muse_image_path(
    uint64_t session_id, uint64_t history_index,
    char *path, size_t size, int directory) {
    char root[2048];
    if (moirae_path(root, sizeof root)) return -1;
    int length = directory
        ? snprintf(
            path, size, "%s/session/%016llX/images",
            root, (unsigned long long)session_id)
        : snprintf(
            path, size, "%s/session/%016llX/images/%llu.patches",
            root, (unsigned long long)session_id,
            (unsigned long long)history_index);
    if (length < 0 || (size_t)length >= size) {
        fprintf(stderr, "The Muse image path is too long.\n");
        return -1;
    }
    return 0;
}

#endif
