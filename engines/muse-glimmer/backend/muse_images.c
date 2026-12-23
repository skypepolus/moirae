#include "muse_images.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_image.h"
#include "muse_vision.h"
#include "qwen_model_config.h"

#define MAX_MEDIA 16u
#define MAX_MEDIA_RUNS \
    (MAX_MEDIA + 2u * MUSE_VIDEO_MAX_GROUPS)
#define MUSE_VISION_MERGE 2u

struct MuseImages {
    uint64_t session_id;
    MuseVision *vision;
    MuseImage images[MAX_MEDIA_RUNS];
    void *features[MAX_MEDIA_RUNS];
    uint32_t count;
};

MuseImages *muse_images_create(uint64_t session_id) {
    MuseImages *images = calloc(1, sizeof *images);
    if (images) images->session_id = session_id;
    return images;
}

void muse_images_reset(MuseImages *images) {
    if (!images->count) return;
    metal_commit_and_wait();
    for (uint32_t index = 0; index < images->count; index++) {
        metal_release_buffer(images->features[index]);
        images->features[index] = NULL;
        images->images[index] = (MuseImage){0};
    }
    images->count = 0;
}

size_t muse_images_weight_bytes(const MuseImages *images) {
    return images->vision ? musev_weight_bytes(images->vision) : 0;
}

static MuseVision *tower(MuseImages *images) {
    if (images->vision) return images->vision;
    char root[2048], path[4096];
    const char *override =
        getenv("MOIRAE_MUSE_VISION_WEIGHTS");
    if (override && override[0]) {
        snprintf(path, sizeof path, "%s", override);
    } else {
        if (moirae_path(root, sizeof root)) return NULL;
        int length = snprintf(
            path, sizeof path,
            "%s/bin/" MOIRAE_MODEL_AOT_ROOT
            "/muse_glimmer_vision_aot.bin",
            root);
        if (length < 0 || (size_t)length >= sizeof path)
            return NULL;
    }
    images->vision = musev_create(
        path, MUSE_MAX_IMAGE_PATCHES);
    if (images->vision &&
        musev_output_width(images->vision) != 6656) {
        fprintf(
            stderr,
            "[Muse Images] Vision output width is not 6656.\n");
        images->vision = NULL;
    }
    return images->vision;
}

static FILE *open_patches(
    MuseImages *images, uint64_t start,
    MuseImageHeader *header) {
    char path[4096];
    if (muse_image_path(
            images->session_id, start, path, sizeof path, 0))
        return NULL;
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(
            stderr,
            "[Muse Images] Media %llu has no patch file %s.\n",
            (unsigned long long)start, path);
        return NULL;
    }
    int valid =
        fread(header, sizeof *header, 1, file) == 1 &&
        !memcmp(header->magic, MUSE_IMAGE_MAGIC, 8) &&
        header->grid_t >= 1 &&
        header->grid_t <= MUSE_VIDEO_MAX_GROUPS &&
        header->grid_h && header->grid_w &&
        header->patch_values == MUSE_IMAGE_PATCH_VALUES &&
        (uint64_t)header->grid_h * header->grid_w <=
            MUSE_MAX_IMAGE_PATCHES;
    if (!valid) {
        fprintf(
            stderr,
            "[Muse Images] %s is not a valid Muse patch file.\n",
            path);
        fclose(file);
        return NULL;
    }
    return file;
}

const MuseImage *muse_images_list(
    const MuseImages *images, uint32_t *count) {
    *count = images->count;
    return images->images;
}

void *muse_images_features(
    const MuseImages *images, uint32_t index) {
    return images->features[index];
}

typedef struct {
    uint64_t first;
    uint64_t length;
    uint32_t token;
} Run;

static int find_runs(
    const uint32_t *tokens, uint64_t first, uint64_t end,
    Run *runs, uint32_t *count) {
    uint32_t found = 0;
    for (uint64_t at = first; at < end;) {
        const uint32_t token = tokens[at];
        if (token != MUSE_IMAGE_PATCH_TOKEN &&
            token != MUSE_VIDEO_PATCH_TOKEN) {
            at++;
            continue;
        }
        uint64_t last = at + 1;
        while (last < end && tokens[last] == token)
            last++;
        if (found >= MAX_MEDIA_RUNS) return -1;
        runs[found++] = (Run){at, last - at, token};
        at = last;
    }
    *count = found;
    return 0;
}

static int encode_file(
    MuseImages *images, MuseVision *vision, FILE *file,
    const MuseImageHeader *header, const Run *runs,
    uint32_t run, uint32_t count) {
    const int video = runs[run].token == MUSE_VIDEO_PATCH_TOKEN;
    const uint32_t tokens_each =
        (header->grid_h / MUSE_VISION_MERGE) *
        (header->grid_w / MUSE_VISION_MERGE);
    if ((!video && header->grid_t != 1) ||
        header->grid_h % MUSE_VISION_MERGE ||
        header->grid_w % MUSE_VISION_MERGE ||
        header->grid_t > count - run ||
        !tokens_each) {
        fprintf(
            stderr,
            "[Muse Images] The media at history index %llu "
            "does not match its patch runs.\n",
            (unsigned long long)runs[run].first);
        return -1;
    }
    for (uint32_t group = 0; group < header->grid_t; group++) {
        const Run *patch_run = &runs[run + group];
        if (patch_run->token != runs[run].token ||
            patch_run->length != tokens_each) {
            fprintf(
                stderr,
                "[Muse Images] Media at history index %llu needs "
                "%u tokens per group, but a run has %llu.\n",
                (unsigned long long)patch_run->first,
                tokens_each,
                (unsigned long long)patch_run->length);
            return -1;
        }
    }
    const size_t patch_bytes =
        (size_t)header->grid_h * header->grid_w *
        MUSE_IMAGE_PATCH_VALUES * sizeof(uint16_t);
    const size_t feature_bytes =
        (size_t)tokens_each * musev_output_width(vision) *
        sizeof(uint16_t);
    for (uint32_t group = 0; group < header->grid_t; group++) {
        uint16_t *patches = malloc(patch_bytes);
        uint16_t *features = malloc(feature_bytes);
        int valid =
            patches && features &&
            fread(patches, 1, patch_bytes, file) == patch_bytes &&
            !musev_encode(
                vision, patches, header->grid_h, header->grid_w,
                features);
        if (valid) {
            void *buffer = metal_allocate_buffer(feature_bytes);
            if (buffer) {
                memcpy(
                    metal_buffer_contents(buffer),
                    features, feature_bytes);
                images->images[images->count] = (MuseImage){
                    runs[run + group].first, tokens_each
                };
                images->features[images->count++] = buffer;
            } else {
                valid = 0;
            }
        }
        free(patches);
        free(features);
        if (!valid) {
            fprintf(
                stderr,
                "[Muse Images] Cannot encode media group %u at %llu.\n",
                group,
                (unsigned long long)runs[run + group].first);
            return -1;
        }
    }
    return 0;
}

int muse_images_scan(
    MuseImages *images, const uint32_t *tokens,
    uint64_t first, uint64_t end) {
    muse_images_reset(images);
    Run runs[MAX_MEDIA_RUNS];
    uint32_t count = 0;
    if (find_runs(tokens, first, end, runs, &count)) {
        fprintf(
            stderr,
            "[Muse Images] A prompt has too many temporal groups.\n");
        return -1;
    }
    uint32_t media = 0;
    for (uint32_t run = 0; run < count;) {
        if (media++ >= MAX_MEDIA) {
            fprintf(
                stderr,
                "[Muse Images] A prompt holds at most %u media items.\n",
                MAX_MEDIA);
            muse_images_reset(images);
            return -1;
        }
        MuseVision *vision = tower(images);
        if (!vision) {
            muse_images_reset(images);
            return -1;
        }
        MuseImageHeader header;
        FILE *file = open_patches(
            images, runs[run].first, &header);
        if (!file) {
            muse_images_reset(images);
            return -1;
        }
        int valid = !encode_file(
            images, vision, file, &header,
            runs, run, count);
        fclose(file);
        if (!valid) {
            muse_images_reset(images);
            return -1;
        }
        run += header.grid_t;
    }
    return 0;
}
