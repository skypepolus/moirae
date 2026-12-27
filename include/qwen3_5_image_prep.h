#ifndef QWEN3_5_IMAGE_PREP_H
#define QWEN3_5_IMAGE_PREP_H

#include <stdint.h>

/*
 * Qwen3.8's image processor, in C: resize an RGB picture like Pillow's BICUBIC (the same arithmetic, so the
 * pixels are the same bytes), normalize it and cut it into the patches the vision tower reads
 * (ananke/tools/qwen35_export/vision_reference.py has the same steps in NumPy).
 */

/* The size smart_resize of the image processor gives: multiples of `factor`, in [min_pixels, max_pixels]. Returns
 * 0, or -1 when the aspect ratio is beyond 200. */
int q35_smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels,
                     uint32_t *out_height, uint32_t *out_width);

/* Pillow's Image.resize((out_width, out_height), BICUBIC) of 8-bit RGB. The caller frees the result. */
uint8_t *q35_resize_bicubic(const uint8_t *rgb, uint32_t height, uint32_t width, uint32_t out_height,
                            uint32_t out_width);

/*
 * The patches of an RGB picture (resized to a multiple of patch * merge by q35_smart_resize and q35_resize_bicubic
 * first): FP16 [grid_h * grid_w][3 * temporal * patch * patch], normalized to [-1, 1], in blocks of merge x merge
 * neighbouring patches, the frame repeated over the temporal patch. The caller frees the result.
 */
uint16_t *q35_patchify(const uint8_t *rgb, uint32_t height, uint32_t width, uint32_t patch, uint32_t merge,
                       uint32_t temporal);

/* The same with a frame of its own for every slot of the temporal patch: `slots` holds `temporal` (at most 8)
 * pointers to RGB frames of the same size. */
uint16_t *q35_patchify_slots(const uint8_t *const *slots, uint32_t height, uint32_t width, uint32_t patch,
                             uint32_t merge, uint32_t temporal);

/* All of it: the picture as the model takes it. Returns the patches, with their grid in *grid_h, *grid_w, or NULL. */
uint16_t *q35_prepare_image(const uint8_t *rgb, uint32_t height, uint32_t width, uint64_t min_pixels,
                            uint64_t max_pixels, uint32_t *grid_h, uint32_t *grid_w);

#endif
