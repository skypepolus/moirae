#ifndef QWEN3_5_VISION_H
#define QWEN3_5_VISION_H

#include <stddef.h>
#include <stdint.h>

/* How the vision tower reads its input; its tensor sizes come from the weights file. */
typedef struct {
    uint32_t heads;     /* attention heads (the head size, 72 for Qwen3.8, must have a kernel) */
    uint32_t patch;     /* pixels along a patch's side */
    uint32_t temporal;  /* frames in a patch */
    uint32_t merge;     /* patches along the side of the square merged into one token */
    uint32_t grid;      /* side of the learned position table */
    float rope_theta;
} Q35VisionConfig;

#define Q35_VISION_27B {16, 16, 2, 2, 48, 10000.0f}
#define Q35_VISION_MERGE 2u /* the merge of Q35_VISION_27B */

typedef struct Q35Vision Q35Vision;

/*
 * Maps the vision AOT file (written by ananke/tools/qwen35_export/convert_vision_aot.py), checks it against
 * the configuration, binds it to Metal and allocates the buffers for up to `max_patches` patches of one
 * image. metal_init and metal_build_pipelines come first, with a library that holds the vision kernels.
 * Returns NULL, with a message on standard error, on failure.
 */
Q35Vision *q35v_create(const char *aot_path, const Q35VisionConfig *config, uint32_t max_patches);

/* Values in a patch (channels * temporal * patch * patch) and in an image token (the language model's width). */
uint32_t q35v_patch_values(const Q35Vision *v);
uint32_t q35v_out_hidden(const Q35Vision *v);

/*
 * Encodes `frames` frames of a grid_h x grid_w grid of patches: FP16 [frames * grid_h * grid_w][patch_values],
 * patches in blocks of merge x merge neighbours as the image processor writes them. Writes FP16 features
 * [frames * grid_h * grid_w / merge^2][out_hidden] and returns 0, or -1 on failure.
 */
int q35v_encode(Q35Vision *v, const uint16_t *patches, uint32_t frames, uint32_t grid_h, uint32_t grid_w,
                uint16_t *features);

#endif
