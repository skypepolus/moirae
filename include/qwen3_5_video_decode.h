#ifndef QWEN3_5_VIDEO_DECODE_H
#define QWEN3_5_VIDEO_DECODE_H

#include <stdint.h>

/*
 * Reads a video with AVFoundation (MP4, MOV, M4V and what else the system decodes; the sound is ignored): its
 * size and frame rate, and chosen frames as 8-bit RGB. A video turned by its display transform (a phone held
 * upright) is turned back, so the frames are as a player shows them.
 */

/* The most pixels a frame may have, a guard against a small file that expands hugely. */
#define Q35_VIDEO_MAX_FRAME_PIXELS (100u * 1000u * 1000u)

typedef struct {
    uint32_t width, height;  /* of a displayed frame */
    uint64_t frames;         /* in the first video track */
    double fps;              /* frames / duration */
} Q35VideoInfo;

typedef uint8_t *(*Q35VideoResize)(
    const uint8_t *rgb, uint32_t height, uint32_t width,
    uint32_t out_height, uint32_t out_width);

/* Opens `path` and counts its frames. 0, or -1 with a reason in *why. */
int q35_video_info(const char *path, Q35VideoInfo *info, const char **why);

/*
 * Decodes the frames at `indices` (increasing, below info->frames) and resizes each to out_height x out_width
 * with `resize`. One buffer of count frames,
 * [count][out_height][out_width][3]; the caller frees it. NULL, with a reason
 * in *why, when the video cannot be read.
 */
uint8_t *q35_video_frames(const char *path, const Q35VideoInfo *info, const uint32_t *indices, uint32_t count,
                          uint32_t out_height, uint32_t out_width, Q35VideoResize resize, const char **why);

#endif
