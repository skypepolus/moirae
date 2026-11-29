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

#define MAX_IMAGES 256u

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

/* Reads the patch file of the image starting at history index `start`; the caller frees *patches. */
static int read_patches(Q35Images *images, uint64_t start, uint32_t patch_values, Q35ImageHeader *header,
                        uint16_t **patches) {
    char path[4096];
    if (q35_image_path(images->session_id, start, path, sizeof path, 0) != 0) return -1;
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "[Images] The image at history index %llu has no patch file %s.\n", (unsigned long long)start,
                path);
        return -1;
    }
    int ok = fread(header, sizeof *header, 1, file) == 1 && !memcmp(header->magic, Q35_IMAGE_MAGIC, 8) &&
             header->patch_values == patch_values && header->grid_t == 1 && header->grid_h && header->grid_w &&
             (uint64_t)header->grid_h * header->grid_w <= Q35_MAX_IMAGE_PATCHES;
    size_t bytes = 0;
    if (ok) {
        bytes = (size_t)header->grid_h * header->grid_w * patch_values * sizeof(uint16_t);
        *patches = malloc(bytes);
        ok = *patches && fread(*patches, 1, bytes, file) == bytes;
    }
    fclose(file);
    if (!ok) {
        fprintf(stderr, "[Images] %s is not a valid patch file for one image.\n", path);
        free(*patches);
        *patches = NULL;
        return -1;
    }
    return 0;
}

int q35_images_scan(Q35Images *images, const uint32_t *tokens, uint64_t first, uint64_t end) {
    uint64_t starts[MAX_IMAGES], lengths[MAX_IMAGES];
    const uint32_t runs = q35_find_runs(tokens, first, end, Q35_IMAGE_PAD_TOKEN, starts, lengths, MAX_IMAGES);
    if (runs > MAX_IMAGES || images->count + runs > MAX_IMAGES) {
        fprintf(stderr, "[Images] A conversation holds at most %u images.\n", MAX_IMAGES);
        return -1;
    }
    for (uint32_t i = 0; i < runs; i++) {
        Q35Vision *vision = tower(images);
        if (!vision) return -1;
        Q35ImageHeader header;
        uint16_t *patches = NULL;
        if (read_patches(images, starts[i], q35v_patch_values(vision), &header, &patches) != 0) return -1;
        const uint32_t merge = Q35_VISION_MERGE;
        const uint64_t tokens_in_image = (uint64_t)header.grid_h * header.grid_w / (merge * merge);
        if (header.grid_h % merge || header.grid_w % merge || tokens_in_image != lengths[i]) {
            fprintf(stderr, "[Images] The image at history index %llu has %llu tokens but its %ux%u patch grid makes "
                    "%llu.\n", (unsigned long long)starts[i], (unsigned long long)lengths[i], header.grid_h,
                    header.grid_w, (unsigned long long)tokens_in_image);
            free(patches);
            return -1;
        }
        void *buffer = metal_allocate_buffer((size_t)tokens_in_image * Q35_HIDDEN * sizeof(uint16_t));
        uint16_t *features = malloc((size_t)tokens_in_image * Q35_HIDDEN * sizeof(uint16_t));
        int rc = -1;
        if (buffer && features &&
            q35v_encode(vision, patches, 1, header.grid_h, header.grid_w, features) == 0) {
            memcpy(metal_buffer_contents(buffer), features, (size_t)tokens_in_image * Q35_HIDDEN * sizeof(uint16_t));
            rc = 0;
        }
        free(features);
        free(patches);
        if (rc != 0) return -1;
        Q35Image *image = &images->images[images->count];
        image->first = starts[i];
        image->rows = header.grid_h / merge;
        image->columns = header.grid_w / merge;
        images->features[images->count++] = buffer;
    }
    return 0;
}
