#include "muse_video_prep.h"

#include <math.h>

uint32_t muse_video_sample(
    uint64_t total_frames, double source_fps, double fps,
    uint32_t max_frames, uint32_t *indices) {
    if (total_frames < MUSE_IMAGE_TEMPORAL ||
        !(source_fps > 0.0) || !(fps > 0.0) ||
        max_frames < MUSE_IMAGE_TEMPORAL)
        return 0;
    const double wanted =
        (double)total_frames * fps / source_fps;
    uint64_t count = wanted >= (double)max_frames
        ? max_frames : (uint64_t)wanted;
    if (count > total_frames) count = total_frames;
    count = count < MUSE_IMAGE_TEMPORAL
        ? MUSE_IMAGE_TEMPORAL : count;
    count = count / MUSE_IMAGE_TEMPORAL * MUSE_IMAGE_TEMPORAL;
    if (count > total_frames) count = total_frames;
    if (!count) return 0;
    if (count == total_frames) {
        for (uint32_t index = 0; index < count; index++)
            indices[index] = index;
        return (uint32_t)count;
    }
    const float last = (float)(total_frames - 1);
    const float step = last /
        (float)((uint32_t)count - 1);
    for (uint32_t index = 0; index < count; index++) {
        const float position = index < count / 2
            ? step * (float)index
            : last - step *
                (float)((uint32_t)count - 1 - index);
        indices[index] = (uint32_t)position;
    }
    return (uint32_t)count;
}

int muse_video_frame_size(
    uint32_t height, uint32_t width, uint32_t max_tokens,
    uint32_t *out_height, uint32_t *out_width) {
    return muse_smart_resize(
        height, width, max_tokens, out_height, out_width);
}

uint16_t *muse_patchify_pair(
    const uint8_t *first, const uint8_t *second,
    uint32_t height, uint32_t width) {
    const uint8_t *slots[MUSE_IMAGE_TEMPORAL] = {
        first, second
    };
    return muse_patchify_slots(slots, height, width);
}
