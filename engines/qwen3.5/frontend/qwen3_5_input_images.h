#ifndef QWEN3_5_INPUT_IMAGES_H
#define QWEN3_5_INPUT_IMAGES_H

/*
 * The pictures of Qwen3.8's input frontend, included by input_qwen.c after input_protocol.h. A raw message may
 * hold FS name SUB: a picture the gateway left in the session's images/incoming directory. It is decoded
 * (ImageIO), resized and cut into patches like the image processor does (qwen3_5_image_prep.c), and the
 * message gets the tokens <|vision_start|>, one <|image_pad|> for each merged patch, <|vision_end|>. The
 * patches are written for the backend to read (qwen3_5_image.h) once the history offset of the message is
 * known; the picture's file is removed then.
 */

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "qwen3_5_config.h"
#include "qwen3_5_image.h"
#include "qwen3_5_image_decode.h"
#include "qwen3_5_image_prep.h"

#define Q35_INPUT_MAX_FILE (64u * 1024 * 1024)
#define Q35_INPUT_MAX_IMAGES 64u
#define Q35_MIN_PIXELS 65536u        /* the processor's shortest_edge */
#define Q35_DEFAULT_MAX_PIXELS 1310720u /* 1280 tokens of 32 x 32 pixels */

typedef struct {
    uint32_t first;               /* the index of the picture's first token in the message */
    uint32_t grid_h, grid_w;
    uint16_t* patches;
    char name[65];
} Q35PendingImage;

static Q35PendingImage q35_pending[Q35_INPUT_MAX_IMAGES];
static uint32_t q35_pending_count;

static void q35_forget_images(const InputModel* model) {
    (void)model;
    for (uint32_t i = 0; i < q35_pending_count; i++) free(q35_pending[i].patches);
    q35_pending_count = 0;
}

/* The most pixels a picture is kept at: $MOIRAE_QWEN_IMAGE_MAX_PIXELS, within what the vision tower takes. */
static uint64_t q35_max_pixels(void) {
    uint64_t pixels = Q35_DEFAULT_MAX_PIXELS;
    const char* set = getenv("MOIRAE_QWEN_IMAGE_MAX_PIXELS");
    if (set && *set) {
        char* end = NULL;
        unsigned long long value = strtoull(set, &end, 10);
        if (end && !*end && value >= Q35_MIN_PIXELS) pixels = value;
    }
    const uint64_t tower = (uint64_t)Q35_MAX_IMAGE_PATCHES * 16 * 16;
    return pixels > tower ? tower : pixels;
}

static int q35_valid_name(const char* name, size_t n) {
    if (n == 0 || n > 64 || name[0] == '.') return 0;
    for (size_t i = 0; i < n; i++) {
        const char c = name[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'))
            return 0;
    }
    return 1;
}

static int q35_incoming_path(uint64_t session_id, const char* name, char* path, size_t size) {
    char directory[3072];
    if (q35_image_path(session_id, 0, directory, sizeof directory, 1) != 0) return -1;
    int n = snprintf(path, size, "%s/incoming/%s", directory, name);
    return n > 0 && (size_t)n < size ? 0 : -1;
}

static uint8_t* q35_read_incoming(const char* path, size_t* size, const char** why) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
        (uint64_t)info.st_size > Q35_INPUT_MAX_FILE) {
        *why = fd < 0 ? "names a picture that is not there" : "names a picture file that is empty or too large";
        if (fd >= 0) close(fd);
        return NULL;
    }
    uint8_t* data = malloc((size_t)info.st_size);
    size_t done = 0;
    while (data && done < (size_t)info.st_size) {
        ssize_t got = read(fd, data + done, (size_t)info.st_size - done);
        if (got <= 0) {
            free(data);
            data = NULL;
        } else {
            done += (size_t)got;
        }
    }
    close(fd);
    if (!data) *why = "names a picture that could not be read";
    *size = done;
    return data;
}

static int q35_input_image(const InputModel* model, uint64_t session_id, const char* name, size_t n, uint32_t first,
                           uint32_t* out, size_t room, const char** why) {
    (void)model;
    if (!q35_valid_name(name, n)) {
        *why = "has a picture name with characters that are not allowed";
        return -1;
    }
    if (q35_pending_count >= Q35_INPUT_MAX_IMAGES) {
        *why = "has too many pictures";
        return -1;
    }
    char file[4096], local[65];
    memcpy(local, name, n);
    local[n] = '\0';
    if (q35_incoming_path(session_id, local, file, sizeof file) != 0) {
        *why = "has a picture path that is too long";
        return -1;
    }
    size_t size = 0;
    uint8_t* data = q35_read_incoming(file, &size, why);
    if (!data) return -1;
    uint32_t height = 0, width = 0;
    uint8_t* rgb = q35_decode_image(data, size, &height, &width, why);
    free(data);
    if (!rgb) return -1;
    uint32_t grid_h = 0, grid_w = 0;
    uint16_t* patches = q35_prepare_image(rgb, height, width, Q35_MIN_PIXELS, q35_max_pixels(), &grid_h, &grid_w);
    free(rgb);
    if (!patches) {
        *why = "has a picture with an aspect ratio beyond 200";
        return -1;
    }
    const uint64_t tokens = (uint64_t)grid_h * grid_w / 4;  /* 2 x 2 patches to a token */
    if (tokens + 2 > room) {
        free(patches);
        *why = "has a picture that does not fit the context window";
        return -1;
    }
    out[0] = control_tokenize("<|vision_start|>", 16);
    for (uint64_t i = 0; i < tokens; i++) out[1 + i] = Q35_IMAGE_PAD_TOKEN;
    out[1 + tokens] = control_tokenize("<|vision_end|>", 14);
    if (!out[0] || !out[1 + tokens]) {
        free(patches);
        *why = "needs vision tokens this vocabulary does not have";
        return -1;
    }
    Q35PendingImage* image = &q35_pending[q35_pending_count++];
    image->first = first + 1;  /* the tokens after <|vision_start|> are the image's */
    image->grid_h = grid_h;
    image->grid_w = grid_w;
    image->patches = patches;
    snprintf(image->name, sizeof image->name, "%s", local);
    return (int)(tokens + 2);
}

/* Writes the patch files under the history offset the message lands at, then removes the pictures. */
static int q35_input_commit(const InputModel* model, uint64_t session_id, uint64_t history_offset) {
    (void)model;
    char directory[3072];
    if (q35_pending_count == 0) return 0;
    if (q35_image_path(session_id, 0, directory, sizeof directory, 1) != 0 || moirae_make_tree(directory) != 0) {
        fprintf(stderr, "[Input Frontend] Cannot make the pictures directory %s.\n", directory);
        return -1;
    }
    for (uint32_t i = 0; i < q35_pending_count; i++) {
        const Q35PendingImage* image = &q35_pending[i];
        char path[4096], temporary[4200];
        if (q35_image_path(session_id, history_offset + image->first, path, sizeof path, 0) != 0) return -1;
        snprintf(temporary, sizeof temporary, "%s.tmp", path);
        Q35ImageHeader header = {.grid_t = 1, .grid_h = image->grid_h, .grid_w = image->grid_w,
                                 .patch_values = 3 * 2 * 16 * 16};
        memcpy(header.magic, Q35_IMAGE_MAGIC, 8);
        const size_t bytes = (size_t)image->grid_h * image->grid_w * header.patch_values * sizeof(uint16_t);
        FILE* file = fopen(temporary, "wb");
        int ok = file && fwrite(&header, sizeof header, 1, file) == 1 && fwrite(image->patches, 1, bytes, file) == bytes;
        if (file && fclose(file) != 0) ok = 0;
        if (!ok || rename(temporary, path) != 0) {
            fprintf(stderr, "[Input Frontend] Cannot write the patches of a picture to %s.\n", path);
            unlink(temporary);
            return -1;
        }
    }
    for (uint32_t i = 0; i < q35_pending_count; i++) {
        char incoming[4096];
        if (q35_incoming_path(session_id, q35_pending[i].name, incoming, sizeof incoming) == 0) unlink(incoming);
    }
    q35_forget_images(model);
    return 0;
}

#endif
