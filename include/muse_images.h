#ifndef MUSE_IMAGES_H
#define MUSE_IMAGES_H

#include <stddef.h>
#include <stdint.h>

typedef struct MuseImages MuseImages;
typedef struct {
    uint64_t first;
    uint32_t length;
} MuseImage;

MuseImages *muse_images_create(uint64_t session_id);
int muse_images_scan(
    MuseImages *images, const uint32_t *tokens,
    uint64_t first, uint64_t end);
void muse_images_reset(MuseImages *images);
size_t muse_images_weight_bytes(const MuseImages *images);
const MuseImage *muse_images_list(
    const MuseImages *images, uint32_t *count);
void *muse_images_features(const MuseImages *images, uint32_t index);

#endif
