#ifndef MUSE_IMAGE_PREP_H
#define MUSE_IMAGE_PREP_H

#include <stddef.h>
#include <stdint.h>

#define MUSE_IMAGE_PATCH 14u
#define MUSE_IMAGE_MERGE 2u
#define MUSE_IMAGE_TEMPORAL 2u
#define MUSE_IMAGE_MAX_TOKENS 4096u

int muse_smart_resize(
    uint32_t height, uint32_t width, uint32_t max_tokens,
    uint32_t *out_height, uint32_t *out_width);

uint8_t *muse_resize_lanczos(
    const uint8_t *rgb, uint32_t height, uint32_t width,
    uint32_t out_height, uint32_t out_width);

uint16_t *muse_patchify_image(
    const uint8_t *rgb, uint32_t height, uint32_t width);

uint16_t *muse_patchify_slots(
    const uint8_t *const *slots,
    uint32_t height, uint32_t width);

uint16_t *muse_prepare_image(
    const uint8_t *rgb, uint32_t height, uint32_t width,
    uint32_t max_tokens, uint32_t *grid_h, uint32_t *grid_w);

#endif
