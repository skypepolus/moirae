#include "muse_images.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_image.h"
#include "muse_vision.h"
#include "qwen_model_config.h"

#define MAX_IMAGES 16u
#define MUSE_VISION_MERGE 2u

struct MuseImages {
    uint64_t session_id;
    MuseVision *vision;
    MuseImage images[MAX_IMAGES];
    void *features[MAX_IMAGES];
    uint32_t count;
};

MuseImages *muse_images_create(uint64_t session_id) {
    MuseImages *images = calloc(1, sizeof *images);
    if (images) images->session_id = session_id;
    return images;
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
            "[Muse Images] Image %llu has no patch file %s.\n",
            (unsigned long long)start, path);
        return NULL;
    }
    int valid =
        fread(header, sizeof *header, 1, file) == 1 &&
        !memcmp(header->magic, MUSE_IMAGE_MAGIC, 8) &&
        header->grid_t == 1 &&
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

typedef struct {
    uint64_t first;
    uint64_t length;
} Run;

static int find_runs(
    const uint32_t *tokens, uint64_t first, uint64_t end,
    Run *runs, uint32_t *count) {
    uint32_t found = 0;
    for (uint64_t at = first; at < end;) {
        if (tokens[at] != MUSE_IMAGE_PATCH_TOKEN) {
            at++;
            continue;
        }
        uint64_t last = at;
        while (last < end &&
               tokens[last] == MUSE_IMAGE_PATCH_TOKEN)
            last++;
        if (found >= MAX_IMAGES) return -1;
        runs[found++] = (Run){at, last - at};
        at = last;
    }
    *count = found;
    return 0;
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

int muse_images_scan(
    MuseImages *images, const uint32_t *tokens,
    uint64_t first, uint64_t end) {
    Run runs[MAX_IMAGES];
    uint32_t count = 0;
    if (find_runs(tokens, first, end, runs, &count) ||
        images->count + count > MAX_IMAGES) {
        fprintf(
            stderr,
            "[Muse Images] A conversation holds at most %u images.\n",
            MAX_IMAGES);
        return -1;
    }
    for (uint32_t index = 0; index < count; index++) {
        MuseVision *vision = tower(images);
        if (!vision) return -1;
        MuseImageHeader header;
        FILE *file = open_patches(
            images, runs[index].first, &header);
        if (!file) return -1;
        const uint64_t patch_count =
            (uint64_t)header.grid_h * header.grid_w;
        const uint64_t feature_count =
            patch_count /
            (MUSE_VISION_MERGE * MUSE_VISION_MERGE);
        if (feature_count != runs[index].length ||
            header.grid_h % MUSE_VISION_MERGE ||
            header.grid_w % MUSE_VISION_MERGE) {
            fprintf(
                stderr,
                "[Muse Images] Image %llu has %llu patch tokens, "
                "but its grid produces %llu.\n",
                (unsigned long long)runs[index].first,
                (unsigned long long)runs[index].length,
                (unsigned long long)feature_count);
            fclose(file);
            return -1;
        }
        const size_t patch_bytes =
            (size_t)patch_count * MUSE_IMAGE_PATCH_VALUES *
            sizeof(uint16_t);
        const size_t feature_bytes =
            (size_t)feature_count * musev_output_width(vision) *
            sizeof(uint16_t);
        uint16_t *patches = malloc(patch_bytes);
        uint16_t *features = malloc(feature_bytes);
        int valid =
            patches && features &&
            fread(patches, 1, patch_bytes, file) == patch_bytes &&
            !musev_encode(
                vision, patches, header.grid_h, header.grid_w,
                features);
        fclose(file);
        if (valid) {
            void *buffer = metal_allocate_buffer(feature_bytes);
            if (buffer) {
                memcpy(
                    metal_buffer_contents(buffer),
                    features, feature_bytes);
                images->images[images->count] = (MuseImage){
                    runs[index].first, (uint32_t)feature_count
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
                "[Muse Images] Cannot encode image %llu.\n",
                (unsigned long long)runs[index].first);
            return -1;
        }
    }
    return 0;
}
