#ifndef MUSE_INPUT_IMAGES_H
#define MUSE_INPUT_IMAGES_H

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "muse_image.h"
#include "muse_image_prep.h"
#include "qwen3_5_image_decode.h"

#define MUSE_INPUT_MAX_FILE (16u * 1024 * 1024)
#define MUSE_INPUT_MAX_IMAGES 16u

typedef struct {
    uint32_t first;
    uint32_t grid_t, grid_h, grid_w;
    uint16_t *patches;
    char name[65];
} MusePendingImage;

static MusePendingImage muse_pending[MUSE_INPUT_MAX_IMAGES];
static uint32_t muse_pending_count;

static void muse_forget_images(const InputModel *model) {
    (void)model;
    for (uint32_t index = 0; index < muse_pending_count; index++)
        free(muse_pending[index].patches);
    muse_pending_count = 0;
}

static int muse_valid_name(const char *name, size_t length) {
    if (!length || length > 64 || name[0] == '.') return 0;
    for (size_t index = 0; index < length; index++) {
        const char value = name[index];
        if (!((value >= 'a' && value <= 'z') ||
              (value >= 'A' && value <= 'Z') ||
              (value >= '0' && value <= '9') ||
              value == '-' || value == '_' || value == '.'))
            return 0;
    }
    return 1;
}

static int muse_incoming_path(
    uint64_t session_id, const char *name,
    char *path, size_t size) {
    char directory[3072];
    if (muse_image_path(
            session_id, 0, directory, sizeof directory, 1))
        return -1;
    int length = snprintf(
        path, size, "%s/incoming/%s", directory, name);
    return length > 0 && (size_t)length < size ? 0 : -1;
}

static uint8_t *muse_read_incoming(
    const char *path, size_t *size, const char **reason) {
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW);
    struct stat information;
    if (descriptor < 0 || fstat(descriptor, &information) ||
        !S_ISREG(information.st_mode) || information.st_size <= 0 ||
        (uint64_t)information.st_size > MUSE_INPUT_MAX_FILE) {
        *reason = descriptor < 0
            ? "names a picture that is not there"
            : "names a picture file that is empty or too large";
        if (descriptor >= 0) close(descriptor);
        return NULL;
    }
    uint8_t *data = malloc((size_t)information.st_size);
    size_t complete = 0;
    while (data && complete < (size_t)information.st_size) {
        ssize_t received = read(
            descriptor, data + complete,
            (size_t)information.st_size - complete);
        if (received <= 0) {
            free(data);
            data = NULL;
        } else {
            complete += (size_t)received;
        }
    }
    close(descriptor);
    if (!data) *reason = "names a picture that could not be read";
    *size = complete;
    return data;
}

static int muse_input_image(
    const InputModel *model, uint64_t session_id,
    const char *name, size_t length, uint32_t first,
    uint32_t *out, size_t room, const char **reason) {
    (void)model;
    if (!muse_valid_name(name, length)) {
        *reason = "has a picture name with characters that are not allowed";
        return -1;
    }
    if (muse_pending_count >= MUSE_INPUT_MAX_IMAGES) {
        *reason = "has too many pictures";
        return -1;
    }
    char local[65], path[4096];
    memcpy(local, name, length);
    local[length] = 0;
    if (muse_incoming_path(
            session_id, local, path, sizeof path)) {
        *reason = "has a picture path that is too long";
        return -1;
    }
    size_t file_size = 0;
    uint8_t *encoded =
        muse_read_incoming(path, &file_size, reason);
    if (!encoded) return -1;
    uint32_t height = 0, width = 0;
    uint8_t *rgb = q35_decode_image(
        encoded, file_size, &height, &width, reason);
    free(encoded);
    if (!rgb) return -1;
    uint32_t grid_h, grid_w;
    uint16_t *patches = muse_prepare_image(
        rgb, height, width, MUSE_IMAGE_MAX_TOKENS,
        &grid_h, &grid_w);
    free(rgb);
    if (!patches) {
        *reason = "has a picture with an aspect ratio beyond the supported range";
        return -1;
    }
    const uint64_t tokens =
        (uint64_t)grid_h * grid_w /
        (MUSE_IMAGE_MERGE * MUSE_IMAGE_MERGE);
    if (!tokens || tokens > room) {
        free(patches);
        *reason = "has a picture that does not fit the context window";
        return -1;
    }
    for (uint64_t token = 0; token < tokens; token++)
        out[token] = MUSE_IMAGE_PATCH_TOKEN;
    MusePendingImage *pending =
        &muse_pending[muse_pending_count++];
    pending->first = first;
    pending->grid_t = 1;
    pending->grid_h = grid_h;
    pending->grid_w = grid_w;
    pending->patches = patches;
    snprintf(pending->name, sizeof pending->name, "%s", local);
    fprintf(
        stderr,
        "[Muse Input] Image %ux%u, %ux%u patches, %llu tokens.\n",
        width, height, grid_w, grid_h,
        (unsigned long long)tokens);
    return (int)tokens;
}

static int muse_commit_images(
    const InputModel *model, uint64_t session_id,
    uint64_t history_offset) {
    (void)model;
    if (!muse_pending_count) return 0;
    char directory[3072];
    if (muse_image_path(
            session_id, 0, directory, sizeof directory, 1) ||
        moirae_make_tree(directory)) {
        fprintf(
            stderr, "[Muse Input] Cannot make %s.\n", directory);
        return -1;
    }
    for (uint32_t index = 0;
         index < muse_pending_count; index++) {
        const MusePendingImage *pending = &muse_pending[index];
        char path[4096], temporary[4200];
        if (muse_image_path(
                session_id, history_offset + pending->first,
                path, sizeof path, 0))
            return -1;
        snprintf(temporary, sizeof temporary, "%s.tmp", path);
        MuseImageHeader header = {
            .grid_t = pending->grid_t,
            .grid_h = pending->grid_h,
            .grid_w = pending->grid_w,
            .patch_values = MUSE_IMAGE_PATCH_VALUES,
        };
        memcpy(header.magic, MUSE_IMAGE_MAGIC, 8);
        const size_t bytes =
            (size_t)pending->grid_t * pending->grid_h *
            pending->grid_w * header.patch_values * sizeof(uint16_t);
        FILE *file = fopen(temporary, "wb");
        int complete =
            file && fwrite(&header, sizeof header, 1, file) == 1 &&
            fwrite(pending->patches, 1, bytes, file) == bytes;
        if (file && fclose(file)) complete = 0;
        if (!complete || rename(temporary, path)) {
            fprintf(
                stderr, "[Muse Input] Cannot write image patches to %s.\n",
                path);
            unlink(temporary);
            return -1;
        }
    }
    for (uint32_t index = 0;
         index < muse_pending_count; index++) {
        char incoming[4096];
        if (!muse_incoming_path(
                session_id, muse_pending[index].name,
                incoming, sizeof incoming))
            unlink(incoming);
    }
    muse_forget_images(model);
    return 0;
}

#endif
