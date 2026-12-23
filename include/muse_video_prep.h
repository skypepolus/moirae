#ifndef MUSE_VIDEO_PREP_H
#define MUSE_VIDEO_PREP_H

#include <stdint.h>

#include "muse_image.h"
#include "muse_image_prep.h"

#define MUSE_VIDEO_FPS 2.0
#define MUSE_VIDEO_MAX_FRAMES 600u
#define MUSE_VIDEO_MAX_FRAME_TOKENS 256u

uint32_t muse_video_sample(
    uint64_t total_frames, double source_fps, double fps,
    uint32_t max_frames, uint32_t *indices);

int muse_video_frame_size(
    uint32_t height, uint32_t width, uint32_t max_tokens,
    uint32_t *out_height, uint32_t *out_width);

uint16_t *muse_patchify_pair(
    const uint8_t *first, const uint8_t *second,
    uint32_t height, uint32_t width);

#endif
