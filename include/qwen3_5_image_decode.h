#ifndef QWEN3_5_IMAGE_DECODE_H
#define QWEN3_5_IMAGE_DECODE_H

#include <stddef.h>
#include <stdint.h>

/* The most pixels a picture may have before it is decoded (a guard against a small file that expands hugely). */
#define Q35_MAX_DECODED_PIXELS (100u * 1000u * 1000u)

/*
 * Decodes a PNG, JPEG, GIF, WebP, TIFF or other picture of ImageIO into 8-bit RGB, [height][width][3]. A picture
 * with transparency is laid over white, and one with a colour profile is converted to sRGB; the first frame of
 * an animation is taken. The caller frees the result. NULL, with a reason in *why, when it cannot be read.
 */
uint8_t *q35_decode_image(const uint8_t *data, size_t size, uint32_t *height, uint32_t *width, const char **why);

#endif
