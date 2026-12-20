#include "qwen3_5_images.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "qwen3_5_config.h"
#include "qwen3_5_image.h"
#include "qwen3_5_vision.h"

#ifndef MOIRAE_MODEL_AOT_ROOT
#define MOIRAE_MODEL_AOT_ROOT "qwen3.8-27b"
#endif

#define MAX_IMAGES 2048u  /* pictures and groups of video frames in one conversation */

struct Q35Images {
    uint64_t session_id;
    Q35Vision *vision;
    Q35Image images[MAX_IMAGES];
    void *features[MAX_IMAGES];
    uint32_t count;
};

Q35Images *q35_images_create(uint64_t session_id) {
    Q35Images *images = calloc(1, sizeof *images);
    if (images) images->session_id = session_id;
    return images;
}

const Q35Image *q35_images_list(const Q35Images *images, uint32_t *count) {
    *count = images->count;
    return images->images;
}

void *q35_images_features(const Q35Images *images, uint32_t index) { return images->features[index]; }

uint32_t q35_images_count(const Q35Images *images) { return images->count; }

/* The tower, on the first image: its weights are mapped and its buffers made only when a conversation has one. */
static Q35Vision *tower(Q35Images *images) {
    if (images->vision) return images->vision;
    char path[4096];
    const char *override = getenv("MOIRAE_QWEN3_5_VISION_WEIGHTS");
    if (override && *override) {
        snprintf(path, sizeof path, "%s", override);
    } else {
        char root[2048];
        if (moirae_path(root, sizeof root) != 0) return NULL;
        snprintf(path, sizeof path, "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/qwen3_5_vision_aot.bin", root);
    }
    const Q35VisionConfig config = Q35_VISION_27B;
    images->vision = q35v_create(path, &config, Q35_MAX_IMAGE_PATCHES);
    if (images->vision && q35v_out_hidden(images->vision) != Q35_HIDDEN) {
        fprintf(stderr, "[Images] The vision tower's output (%u) is not the model's width (%u).\n",
                q35v_out_hidden(images->vision), (unsigned)Q35_HIDDEN);
        images->vision = NULL;
    }
    return images->vision;
}

/* Opens the patch file of the image or video starting at history index `start` and reads its header. */
static FILE *open_patches(Q35Images *images, uint64_t start, uint32_t patch_values, Q35ImageHeader *header) {
    char path[4096];
    if (q35_image_path(images->session_id, start, path, sizeof path, 0) != 0) return NULL;
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[Images] The image at history index %llu has no patch file %s.\n", (unsigned long long)start,
                path);
        return NULL;
    }
    int ok = fread(header, sizeof *header, 1, file) == 1 && !memcmp(header->magic, Q35_IMAGE_MAGIC, 8) &&
             header->patch_values == patch_values && header->grid_t >= 1 && header->grid_t <= MAX_IMAGES &&
             header->grid_h && header->grid_w && (uint64_t)header->grid_h * header->grid_w <= Q35_MAX_IMAGE_PATCHES;
    if (!ok) {
        fprintf(stderr, "[Images] %s is not a valid patch file.\n", path);
        fclose(file);
        return NULL;
    }
    return file;
}

typedef struct {
    uint64_t start, length;
    int video;
} Run;

/* The runs of image tokens and of video tokens among tokens[first, end), by their place in the history. */
static int find_runs(const uint32_t *tokens, uint64_t first, uint64_t end, Run *runs, uint32_t *count) {
    uint64_t image_starts[MAX_IMAGES], image_lengths[MAX_IMAGES], video_starts[MAX_IMAGES], video_lengths[MAX_IMAGES];
    const uint32_t images = q35_find_runs(tokens, first, end, Q35_IMAGE_PAD_TOKEN, image_starts, image_lengths, MAX_IMAGES);
    const uint32_t videos = q35_find_runs(tokens, first, end, Q35_VIDEO_PAD_TOKEN, video_starts, video_lengths, MAX_IMAGES);
    if (images > MAX_IMAGES || videos > MAX_IMAGES || images + videos > MAX_IMAGES) return -1;
    uint32_t i = 0, v = 0, n = 0;
    while (i < images || v < videos) {
        const int take_video = i >= images || (v < videos && video_starts[v] < image_starts[i]);
        runs[n].start = take_video ? video_starts[v] : image_starts[i];
        runs[n].length = take_video ? video_lengths[v] : image_lengths[i];
        runs[n++].video = take_video;
        if (take_video) v++;
        else i++;
    }
    *count = n;
    return 0;
}

/*
 * Runs the tower over the groups of one patch file and registers them as images, from run `at` of `runs`: one
 * for a picture, one per group for a video (the groups are the frames of the tower, each attending only to
 * itself). The groups go through in batches that fit the tower's buffers.
 */
static int encode_file(Q35Images *images, Q35Vision *vision, FILE *file, const Q35ImageHeader *header, const Run *runs,
                       uint32_t at, uint32_t available) {
    const uint32_t merge = Q35_VISION_MERGE, values = header->patch_values;
    const uint64_t per_group = (uint64_t)header->grid_h * header->grid_w, tokens_each = per_group / (merge * merge);
    if (header->grid_h % merge || header->grid_w % merge || header->grid_t > available - at) {
        fprintf(stderr, "[Images] The patch file at history index %llu does not match the %u runs left.\n",
                (unsigned long long)runs[at].start, available - at);
        return -1;
    }
    for (uint32_t g = 0; g < header->grid_t; g++) {
        if (runs[at + g].length != tokens_each || runs[at + g].video != runs[at].video) {
            fprintf(stderr, "[Images] The image at history index %llu has %llu tokens but its %ux%u patch grid makes "
                    "%llu.\n", (unsigned long long)runs[at + g].start, (unsigned long long)runs[at + g].length,
                    header->grid_h, header->grid_w, (unsigned long long)tokens_each);
            return -1;
        }
    }
    const uint32_t batch = (uint32_t)(Q35_MAX_IMAGE_PATCHES / per_group);
    for (uint32_t done = 0; done < header->grid_t; done += batch) {
        const uint32_t n = header->grid_t - done < batch ? header->grid_t - done : batch;
        const size_t patch_bytes = (size_t)n * per_group * values * sizeof(uint16_t);
        const size_t group_bytes = (size_t)tokens_each * Q35_HIDDEN * sizeof(uint16_t);
        uint16_t *patches = malloc(patch_bytes), *features = malloc(group_bytes * n);
        int rc = -1;
        if (patches && features && fread(patches, 1, patch_bytes, file) == patch_bytes &&
            q35v_encode(vision, patches, n, header->grid_h, header->grid_w, features) == 0) {
            rc = 0;
            for (uint32_t j = 0; j < n; j++) {
                void *buffer = metal_allocate_buffer(group_bytes);
                if (!buffer) {
                    rc = -1;
                    break;
                }
                memcpy(metal_buffer_contents(buffer), (uint8_t *)features + j * group_bytes, group_bytes);
                Q35Image *image = &images->images[images->count];
                image->first = runs[at + done + j].start;
                image->rows = header->grid_h / merge;
                image->columns = header->grid_w / merge;
                images->features[images->count++] = buffer;
            }
        }
        free(features);
        free(patches);
        if (rc != 0) {
            fprintf(stderr, "[Images] Cannot read or encode the patches at history index %llu.\n",
                    (unsigned long long)runs[at].start);
            return -1;
        }
    }
    return 0;
}

int q35_images_scan(Q35Images *images, const uint32_t *tokens, uint64_t first, uint64_t end) {
    Run runs[MAX_IMAGES];
    uint32_t count = 0;
    if (find_runs(tokens, first, end, runs, &count) != 0 || images->count + count > MAX_IMAGES) {
        fprintf(stderr, "[Images] A conversation holds at most %u images.\n", MAX_IMAGES);
        return -1;
    }
    for (uint32_t i = 0; i < count;) {
        Q35Vision *vision = tower(images);
        if (!vision) return -1;
        Q35ImageHeader header;
        FILE *file = open_patches(images, runs[i].start, q35v_patch_values(vision), &header);
        if (!file) return -1;
        /* A picture is one frame; a video's file holds one frame for each of the runs that follow. */
        const int ok = (runs[i].video || header.grid_t == 1) &&
                       encode_file(images, vision, file, &header, runs, i, count) == 0;
        fclose(file);
        if (!ok) return -1;
        i += header.grid_t;
    }
    return 0;
}
