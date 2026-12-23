#ifndef MUSE_VISION_H
#define MUSE_VISION_H

#include <stddef.h>
#include <stdint.h>

typedef struct MuseVision MuseVision;

MuseVision *musev_create(
    const char *aot_path, uint32_t max_patches);
uint32_t musev_patch_values(const MuseVision *vision);
uint32_t musev_output_width(const MuseVision *vision);
size_t musev_weight_bytes(const MuseVision *vision);
int musev_encode(
    MuseVision *vision, const uint16_t *patches,
    uint32_t grid_h, uint32_t grid_w, uint16_t *features);

#endif
