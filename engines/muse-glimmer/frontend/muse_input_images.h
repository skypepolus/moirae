#ifndef MUSE_INPUT_IMAGES_H
#define MUSE_INPUT_IMAGES_H

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "muse_image.h"
#include "muse_image_prep.h"
#include "muse_video_prep.h"
#include "qwen3_5_image_decode.h"
#include "qwen3_5_video_decode.h"

#define MUSE_INPUT_MAX_FILE (20u * 1024 * 1024)
#define MUSE_INPUT_MAX_IMAGES 16u
#define MUSE_INPUT_MAX_VIDEOS 2u

typedef struct {
    uint32_t first;  /* first vision token in the token message */
    uint32_t grid_t, grid_h, grid_w;
    uint16_t *patches;
    char name[65];
} MusePendingImage;

static MusePendingImage muse_pending[MUSE_INPUT_MAX_IMAGES];
static uint32_t muse_pending_count;
static uint32_t muse_pending_video_count;

static void muse_forget_images(const InputModel *model) {
    (void)model;
    for (uint32_t index = 0; index < muse_pending_count; index++)
        free(muse_pending[index].patches);
    muse_pending_count = 0;
    muse_pending_video_count = 0;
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
            ? "names a media file that is not there"
            : "names a media file that is empty or too large";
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

static double muse_video_fps(void) {
    const char *value = getenv("MOIRAE_MUSE_VIDEO_FPS");
    if (!value || !value[0]) return MUSE_VIDEO_FPS;
    char *end = NULL;
    const double result = strtod(value, &end);
    return end && !*end && result >= 0.01 && result <= 60.0
        ? result : MUSE_VIDEO_FPS;
}

static uint32_t muse_video_limit(
    const char *name, uint32_t fallback, uint32_t minimum,
    uint32_t maximum) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    const unsigned long long result = strtoull(value, &end, 10);
    return end && !*end && result >= minimum && result <= maximum
        ? (uint32_t)result : fallback;
}

static int muse_video_time(
    const uint32_t *indices, uint32_t group, double source_fps,
    char *output, size_t size) {
    const float seconds =
        (float)indices[group * MUSE_IMAGE_TEMPORAL] /
        (float)source_fps;
    int length = snprintf(
        output, size, "Time: %.1fs", seconds);
    return length > 0 && (size_t)length < size ? length : -1;
}

static int muse_input_video(
    const InputModel *model, const char *path, const char *name,
    uint32_t first, uint32_t *out, size_t room,
    const char **reason) {
    Q35VideoInfo information;
    const char *problem = "is not a video that can be read";
    if (q35_video_info(path, &information, &problem)) {
        *reason = problem;
        return -1;
    }
    uint32_t indices[MUSE_VIDEO_MAX_FRAMES];
    const double fps = muse_video_fps();
    const uint32_t max_frames = muse_video_limit(
        "MOIRAE_MUSE_VIDEO_MAX_FRAMES",
        MUSE_VIDEO_MAX_FRAMES, MUSE_IMAGE_TEMPORAL,
        MUSE_VIDEO_MAX_FRAMES);
    const uint32_t frames = muse_video_sample(
        information.frames, information.fps, fps,
        max_frames, indices);
    if (!frames) {
        *reason = "is a video of fewer than two frames";
        return -1;
    }
    const uint32_t max_tokens = muse_video_limit(
        "MOIRAE_MUSE_VIDEO_MAX_FRAME_TOKENS",
        MUSE_VIDEO_MAX_FRAME_TOKENS, 1,
        MUSE_VIDEO_MAX_FRAME_TOKENS);
    uint32_t height, width;
    if (muse_video_frame_size(
            information.height, information.width, max_tokens,
            &height, &width)) {
        *reason = "is a video with an unsupported aspect ratio";
        return -1;
    }
    const uint32_t grid_h = height / MUSE_IMAGE_PATCH;
    const uint32_t grid_w = width / MUSE_IMAGE_PATCH;
    const uint32_t tokens_each =
        grid_h * grid_w /
        (MUSE_IMAGE_MERGE * MUSE_IMAGE_MERGE);
    const uint32_t groups = frames / MUSE_IMAGE_TEMPORAL;
    if (!tokens_each || groups > MUSE_VIDEO_MAX_GROUPS) {
        *reason = "has a video that cannot be prepared";
        return -1;
    }

    size_t at = 0;
    if (at >= room) {
        *reason = "has a video that does not fit the context window";
        return -1;
    }
    out[at++] = MUSE_VIDEO_START_TOKEN;
    uint32_t patch_first = 0;
    for (uint32_t group = 0; group < groups; group++) {
        char time[64];
        int length = muse_video_time(
            indices, group, information.fps, time, sizeof time);
        uint32_t time_tokens[32];
        const int count = length > 0
            ? model->tokenize(
                model, time, (size_t)length,
                time_tokens, sizeof(time_tokens) / sizeof(time_tokens[0]))
            : -1;
        if (count <= 0 ||
            (uint64_t)at + (uint64_t)count + tokens_each +
                1 > room) {
            *reason = "has a video that does not fit the context window";
            return -1;
        }
        if (!group) patch_first = (uint32_t)at + (uint32_t)count;
        for (int token = 0; token < count; token++)
            out[at++] = time_tokens[token];
        for (uint32_t token = 0; token < tokens_each; token++)
            out[at++] = MUSE_VIDEO_PATCH_TOKEN;
        if (group + 1 < groups)
            out[at++] = MUSE_VIDEO_SEPARATOR_TOKEN;
    }
    if (at >= room) {
        *reason = "has a video that does not fit the context window";
        return -1;
    }
    out[at++] = MUSE_VIDEO_END_TOKEN;

    const size_t frame_bytes = (size_t)height * width * 3;
    uint8_t *frames_data = q35_video_frames(
        path, &information, indices, frames,
        height, width, muse_resize_lanczos, &problem);
    if (!frames_data) {
        *reason = problem;
        return -1;
    }
    const size_t patches_each =
        (size_t)grid_h * grid_w *
        MUSE_IMAGE_PATCH_VALUES;
    const size_t patch_values = patches_each * groups;
    uint16_t *patches = malloc(
        patch_values * sizeof(*patches));
    if (!patches) {
        free(frames_data);
        *reason = "needs more memory than there is for the video";
        return -1;
    }
    for (uint32_t group = 0; group < groups; group++) {
        const uint32_t second = group * MUSE_IMAGE_TEMPORAL + 1;
        uint16_t *pair = muse_patchify_pair(
            frames_data + (size_t)group * MUSE_IMAGE_TEMPORAL *
                frame_bytes,
            frames_data + (size_t)second * frame_bytes,
            height, width);
        if (!pair) {
            free(patches);
            free(frames_data);
            *reason = "has a video that could not be prepared";
            return -1;
        }
        memcpy(
            patches + (size_t)group * patches_each,
            pair, patches_each * sizeof(*pair));
        free(pair);
    }
    free(frames_data);

    MusePendingImage *pending =
        &muse_pending[muse_pending_count++];
    pending->first = first + patch_first;
    pending->grid_t = groups;
    pending->grid_h = grid_h;
    pending->grid_w = grid_w;
    pending->patches = patches;
    snprintf(pending->name, sizeof pending->name, "%s", name);
    muse_pending_video_count++;
    fprintf(
        stderr,
        "[Muse Input] Video %u/%llu frames at %.2f fps, %ux%u, "
        "%u groups, %zu tokens.\n",
        frames, (unsigned long long)information.frames,
        information.fps, width, height, groups, at);
    return (int)at;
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
        *reason = "has too many pictures or videos";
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
    if (local[0] == 'v') {
        if (muse_pending_video_count >= MUSE_INPUT_MAX_VIDEOS) {
            *reason = "has too many videos";
            return -1;
        }
        return muse_input_video(
            model, path, local, first, out, room, reason);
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
    if (!tokens || tokens + 2 > room) {
        free(patches);
        *reason = "has a picture that does not fit the context window";
        return -1;
    }
    out[0] = MUSE_IMAGE_START_TOKEN;
    for (uint64_t token = 0; token < tokens; token++)
        out[1 + token] = MUSE_IMAGE_PATCH_TOKEN;
    out[1 + tokens] = MUSE_IMAGE_END_TOKEN;
    MusePendingImage *pending =
        &muse_pending[muse_pending_count++];
    pending->first = first + 1;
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
    return (int)(tokens + 2);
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
