#ifndef QWEN3_5_VIDEO_PREP_H
#define QWEN3_5_VIDEO_PREP_H

#include <stddef.h>
#include <stdint.h>

/*
 * How Qwen3.8 reads a video, in C: which frames are taken, what size they are resized to, how a pair of frames
 * becomes patches and what time is written before each group of patches. The same steps as
 * ananke/tools/qwen35_export/video_reference.py, which is checked against Hugging Face's video processor.
 */

#define Q35_VIDEO_FPS 2.0
#define Q35_VIDEO_MIN_FRAMES 4u
#define Q35_VIDEO_MAX_FRAMES 768u
#define Q35_VIDEO_MAX_TOKENS 768u         /* merged patches of one frame, at most */
#define Q35_VIDEO_SHORTEST_EDGE 4096u
#define Q35_VIDEO_LONGEST_EDGE 25165824u  /* pixels of all the frames together */

/* The indices of the frames taken from a video of `total_frames` at `video_fps`: `fps` of them a second, between
 * Q35_VIDEO_MIN_FRAMES and `max_frames`, spread evenly. `indices` has room for max_frames. Returns how many, or 0
 * when there are fewer than two frames. */
uint32_t q35_video_sample(uint64_t total_frames, double video_fps, double fps, uint32_t max_frames,
                          uint32_t *indices);

/* The size each of `num_frames` frames is resized to (multiples of 32), the frames sharing Q35_VIDEO_LONGEST_EDGE
 * pixels and none having more than `max_tokens` merged patches. 0, or -1 when the frames are fewer than two or
 * the aspect ratio is beyond 200. */
int q35_video_frame_size(uint32_t num_frames, uint32_t height, uint32_t width, uint32_t max_tokens,
                         uint32_t *out_height, uint32_t *out_width);

/* The time written before a group of two frames, "<1.5 seconds>": the average of the two frames' times (the last
 * frame stands in for a missing second one). Returns the length, or -1 when `size` is too small. */
int q35_video_time_text(const uint32_t *indices, uint32_t count, uint32_t group, double video_fps, char *out,
                        size_t size);

/* The patches of two resized RGB frames [height][width][3] (multiples of 32): FP16 [grid_h * grid_w][3 * 2 * 16
 * * 16], normalized, in blocks of 2 x 2 neighbouring patches; the first frame fills the first temporal slot of
 * every patch and the second the other. The caller frees the result. */
uint16_t *q35_patchify_pair(const uint8_t *first, const uint8_t *second, uint32_t height, uint32_t width);

#endif
