#include "qwen3_5_video_prep.h"

#include <math.h>
#include <stdio.h>

#include "qwen3_5_image_prep.h"

#define PATCH 16u
#define MERGE 2u
#define TEMPORAL 2u
#define FACTOR (PATCH * MERGE)

uint32_t q35_video_sample(uint64_t total_frames, double video_fps, double fps, uint32_t max_frames,
                          uint32_t *indices) {
    if (total_frames < TEMPORAL || !(video_fps > 0.0) || max_frames < TEMPORAL) return 0;
    double wanted = floor((double)total_frames / video_fps * fps);  /* int(): the value is not negative */
    if (wanted < Q35_VIDEO_MIN_FRAMES) wanted = Q35_VIDEO_MIN_FRAMES;
    if (wanted > max_frames) wanted = max_frames;
    if (wanted > (double)total_frames) wanted = (double)total_frames;
    const uint32_t n = (uint32_t)wanted;
    /* numpy.linspace(0, total - 1, n).round(): the step multiplied, the end exact, halves to even. */
    const double step = (double)(total_frames - 1) / (double)(n - 1);
    for (uint32_t i = 0; i < n; i++)
        indices[i] = i + 1 == n ? (uint32_t)(total_frames - 1) : (uint32_t)rint((double)i * step);
    return n;
}

int q35_video_frame_size(uint32_t num_frames, uint32_t height, uint32_t width, uint32_t max_tokens,
                         uint32_t *out_height, uint32_t *out_width) {
    if (num_frames < TEMPORAL || !height || !width) return -1;
    const uint64_t frame_cap = (uint64_t)max_tokens * FACTOR * FACTOR;
    uint64_t per_frame = Q35_VIDEO_LONGEST_EDGE / num_frames;
    if (per_frame > frame_cap) per_frame = frame_cap;
    const uint64_t least = (uint64_t)(Q35_VIDEO_SHORTEST_EDGE * 1.05);
    if (per_frame < least) per_frame = least;
    const uint64_t max_pixels = per_frame * num_frames, min_pixels = Q35_VIDEO_SHORTEST_EDGE;
    if (height < FACTOR || width < FACTOR) {
        const double a = (double)FACTOR / height, b = (double)FACTOR / width, scale = a > b ? a : b;
        height = (uint32_t)(height * scale);
        width = (uint32_t)(width * scale);
    }
    const double larger = height > width ? height : width, smaller = height > width ? width : height;
    if (larger / smaller > 200.0) return -1;
    /* Python's round() goes to the even neighbour at .5, as rint() does. */
    uint64_t h = (uint64_t)rint((double)height / FACTOR) * FACTOR, w = (uint64_t)rint((double)width / FACTOR) * FACTOR;
    const uint64_t padded = (uint64_t)rint((double)num_frames / TEMPORAL) * TEMPORAL;
    if (padded * h * w > max_pixels) {
        const double beta = sqrt((double)num_frames * height * width / (double)max_pixels);
        const double fh = floor(height / beta / FACTOR) * FACTOR, fw = floor(width / beta / FACTOR) * FACTOR;
        h = fh < FACTOR ? FACTOR : (uint64_t)fh;
        w = fw < FACTOR ? FACTOR : (uint64_t)fw;
    } else if (padded * h * w < min_pixels) {
        const double beta = sqrt((double)min_pixels / ((double)num_frames * height * width));
        h = (uint64_t)ceil(height * beta / FACTOR) * FACTOR;
        w = (uint64_t)ceil(width * beta / FACTOR) * FACTOR;
    }
    *out_height = (uint32_t)h;
    *out_width = (uint32_t)w;
    return 0;
}

int q35_video_time_text(const uint32_t *indices, uint32_t count, uint32_t group, double video_fps, char *out,
                        size_t size) {
    const uint32_t a = group * TEMPORAL, b = a + 1;
    if (a >= count) return -1;
    const double first = indices[a] / video_fps, second = (b < count ? indices[b] : indices[count - 1]) / video_fps;
    const int n = snprintf(out, size, "<%.1f seconds>", (first + second) / 2);
    return n > 0 && (size_t)n < size ? n : -1;
}

uint16_t *q35_patchify_pair(const uint8_t *first, const uint8_t *second, uint32_t height, uint32_t width) {
    const uint8_t *slots[TEMPORAL] = {first, second};
    return q35_patchify_slots(slots, height, width, PATCH, MERGE, TEMPORAL);
}
