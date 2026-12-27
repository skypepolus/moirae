#ifndef QWEN3_5_INPUT_IMAGES_H
#define QWEN3_5_INPUT_IMAGES_H

/*
 * The pictures and videos of Qwen3.8's input frontend, included by input_qwen.c after input_protocol.h. A raw
 * message may hold FS name SUB: a file the gateway left in the session's images/incoming directory.
 *
 * A picture is decoded (ImageIO), resized and cut into patches like the image processor does
 * (qwen3_5_image_prep.c), and the message gets the tokens <|vision_start|>, one <|image_pad|> for each merged
 * patch, <|vision_end|>.
 *
 * A video (MP4, MOV, ...) is read with AVFoundation, sampled and resized like the video processor does
 * (qwen3_5_video_prep.c), and every two frames become one group of patches. The message gets
 *
 *   <|vision_start|> <0.5 seconds> <|vision_start|> <|video_pad|>... <|vision_end|> <1.5 seconds> ... <|vision_end|>
 *
 * one group a time, as Hugging Face's Qwen3VLProcessor writes it.
 *
 * The patches are written for the backend to read (qwen3_5_image.h) once the history offset of the message is
 * known; the file is removed then. A video's groups share one patch file.
 */

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "qwen3_5_config.h"
#include "qwen3_5_image.h"
#include "qwen3_5_image_decode.h"
#include "qwen3_5_image_prep.h"
#include "qwen3_5_video_decode.h"
#include "qwen3_5_video_prep.h"

#define Q35_INPUT_MAX_FILE (64u * 1024 * 1024)
#define Q35_INPUT_MAX_IMAGES 64u
#define Q35_MIN_PIXELS 65536u        /* the processor's shortest_edge */
#define Q35_DEFAULT_MAX_PIXELS 1310720u /* 1280 tokens of 32 x 32 pixels */

typedef struct {
    uint32_t first;               /* the index of the picture's first token in the message */
    uint32_t grid_t, grid_h, grid_w;  /* one frame for a picture, a group for each two frames of a video */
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

/* True when the file begins like an MP4 or QuickTime movie (a size, then an atom name). A HEIC picture begins the
 * same way; q35_input_video tells them apart by asking AVFoundation for a video track. */
static int q35_looks_like_movie(const char* path) {
    uint8_t head[12];
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    struct stat info;
    int movie = 0;
    if (fd >= 0 && fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 12 &&
        (uint64_t)info.st_size <= Q35_INPUT_MAX_FILE && read(fd, head, sizeof head) == (ssize_t)sizeof head) {
        static const char* const atoms[] = {"ftyp", "moov", "mdat", "wide", "free", "skip"};
        for (size_t i = 0; i < sizeof atoms / sizeof *atoms; i++)
            if (!memcmp(head + 4, atoms[i], 4)) movie = 1;
    }
    if (fd >= 0) close(fd);
    return movie;
}

/* A number from the environment within [low, high], or the default. */
static double q35_video_setting(const char* name, double fallback, double low, double high) {
    const char* set = getenv(name);
    if (!set || !*set) return fallback;
    char* end = NULL;
    const double value = strtod(set, &end);
    return end && !*end && value >= low && value <= high ? value : fallback;
}

#define Q35_TIME_TOKENS 24u  /* room for the tokens of "<12345.6 seconds>" */

/*
 * A video: its tokens as the video processor writes them and one pending patch file of a group of patches for
 * every two sampled frames. Returns the number of tokens, -1 with a reason, or -2 when the file is not a video
 * (the caller then tries a picture).
 */
static int q35_input_video(const InputModel* model, const char* path, uint32_t first, uint32_t* out, size_t room,
                           const char* name, const char** why) {
    Q35VideoInfo info;
    const char* reason = "";
    if (q35_video_info(path, &info, &reason) != 0) {
        if (!strcmp(reason, "is not a video that can be read")) return -2;
        *why = reason;
        return -1;
    }
    const double fps = q35_video_setting("MOIRAE_QWEN_VIDEO_FPS", Q35_VIDEO_FPS, 0.01, 60.0);
    const uint32_t max_frames =
        (uint32_t)q35_video_setting("MOIRAE_QWEN_VIDEO_MAX_FRAMES", Q35_VIDEO_MAX_FRAMES, 2, Q35_VIDEO_MAX_FRAMES);
    const uint32_t max_tokens =
        (uint32_t)q35_video_setting("MOIRAE_QWEN_VIDEO_MAX_TOKENS", Q35_VIDEO_MAX_TOKENS, 16, 4096);
    uint32_t indices[Q35_VIDEO_MAX_FRAMES], height, width;
    const uint32_t frames = q35_video_sample(info.frames, info.fps, fps, max_frames, indices);
    if (!frames) {
        *why = "is a video of fewer than two frames";
        return -1;
    }
    if (q35_video_frame_size(frames, info.height, info.width, max_tokens, &height, &width) != 0) {
        *why = "is a video with an aspect ratio beyond 200";
        return -1;
    }
    const uint32_t groups = (frames + 1) / 2, patches_per_group = (height / 16) * (width / 16);
    const uint32_t pads = patches_per_group / 4;  /* 2 x 2 patches to a token */
    const uint32_t start = control_tokenize("<|vision_start|>", 16), end = control_tokenize("<|vision_end|>", 14);
    if (!start || !end) {
        *why = "needs vision tokens this vocabulary does not have";
        return -1;
    }

    /* The text before each group, and with it how many tokens the whole video takes, before any frame is decoded. */
    uint32_t(*times)[Q35_TIME_TOKENS] = malloc((size_t)groups * sizeof *times);
    uint8_t* counts = malloc(groups);
    uint16_t* patches = malloc((size_t)groups * patches_per_group * 1536 * sizeof *patches);
    uint64_t total = 2;
    int ok = times && counts && patches;
    for (uint32_t g = 0; ok && g < groups; g++) {
        char text[64];
        const int length = q35_video_time_text(indices, frames, g, info.fps, text, sizeof text);
        const int tokens = length > 0 ? model->tokenize(model, text, (size_t)length, times[g], Q35_TIME_TOKENS) : -1;
        if (tokens <= 0) ok = 0;
        else {
            counts[g] = (uint8_t)tokens;
            total += (uint64_t)tokens + pads + 2;
        }
    }
    if (!ok) {
        *why = "has a video that could not be prepared";
    } else if (total > room) {
        ok = 0;
        *why = "has a video that does not fit the context window";
    }
    uint8_t* rgb = NULL;
    if (ok) {
        const char* problem = "has a video that could not be prepared";
        rgb = q35_video_frames(
            path, &info, indices, frames, height, width,
            q35_resize_bicubic, &problem);
        if (!rgb) {
            ok = 0;
            *why = problem;
        }
    }
    for (uint32_t g = 0; ok && g < groups; g++) {
        const size_t frame_bytes = (size_t)height * width * 3;
        const uint32_t second = 2 * g + 1 < frames ? 2 * g + 1 : frames - 1;  /* an odd last frame is repeated */
        uint16_t* pair = q35_patchify_pair(rgb + frame_bytes * 2 * g, rgb + frame_bytes * second, height, width);
        if (!pair) {
            ok = 0;
            *why = "has a video that could not be prepared";
        } else {
            memcpy(patches + (size_t)g * patches_per_group * 1536, pair, (size_t)patches_per_group * 1536 * sizeof *pair);
        }
        free(pair);
    }
    free(rgb);
    if (!ok) {
        free(times);
        free(counts);
        free(patches);
        return -1;
    }

    size_t at = 0;
    uint32_t first_pad = 0;
    out[at++] = start;
    for (uint32_t g = 0; g < groups; g++) {
        for (uint8_t i = 0; i < counts[g]; i++) out[at++] = times[g][i];
        out[at++] = start;
        if (g == 0) first_pad = first + (uint32_t)at;
        for (uint32_t i = 0; i < pads; i++) out[at++] = Q35_VIDEO_PAD_TOKEN;
        out[at++] = end;
    }
    out[at++] = end;
    free(times);
    free(counts);

    Q35PendingImage* video = &q35_pending[q35_pending_count++];
    video->first = first_pad;
    video->grid_t = groups;
    video->grid_h = height / 16;
    video->grid_w = width / 16;
    video->patches = patches;
    snprintf(video->name, sizeof video->name, "%s", name);
    fprintf(stderr, "[Input Frontend] Video: %u of %llu frames at %.2f fps, %ux%u, %u groups, %zu tokens.\n", frames,
            (unsigned long long)info.frames, info.fps, width, height, groups, at);
    return (int)at;
}

static int q35_input_image(const InputModel* model, uint64_t session_id, const char* name, size_t n, uint32_t first,
                           uint32_t* out, size_t room, const char** why) {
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
    const int movie = q35_looks_like_movie(file);
    if (movie) {
        const int added = q35_input_video(model, file, first, out, room, local, why);
        if (added != -2) return added;
    }
    size_t size = 0;
    uint8_t* data = q35_read_incoming(file, &size, why);
    if (!data) return -1;
    uint32_t height = 0, width = 0;
    uint8_t* rgb = q35_decode_image(data, size, &height, &width, why);
    free(data);
    if (!rgb) {
        if (movie) *why = "is not a picture or a video that can be read";
        return -1;
    }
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
    image->grid_t = 1;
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
        Q35ImageHeader header = {.grid_t = image->grid_t, .grid_h = image->grid_h, .grid_w = image->grid_w,
                                 .patch_values = 3 * 2 * 16 * 16};
        memcpy(header.magic, Q35_IMAGE_MAGIC, 8);
        const size_t bytes = (size_t)image->grid_t * image->grid_h * image->grid_w * header.patch_values * sizeof(uint16_t);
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
