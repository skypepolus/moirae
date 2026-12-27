#ifndef QWEN3_5_IMAGES_H
#define QWEN3_5_IMAGES_H

#include <stdint.h>

#include "qwen3_5_positions.h"

typedef struct Q35Images Q35Images;

/* The images of one session, to be found in its history as runs of image tokens. */
Q35Images *q35_images_create(uint64_t session_id);

/*
 * Registers the images among tokens[first, end): each run of image tokens, whose patch file the input frontend
 * wrote, is run through the vision tower (which is mapped and bound on the first). Returns 0, or -1 with a
 * message on standard error (no file, a grid that does not match the run, too many images).
 */
int q35_images_scan(Q35Images *images, const uint32_t *tokens, uint64_t first, uint64_t end);

/* The images registered so far, in history order. */
const Q35Image *q35_images_list(const Q35Images *images, uint32_t *count);

/* The Metal buffer of image `index`'s features, FP16 [rows * columns][hidden]. */
void *q35_images_features(const Q35Images *images, uint32_t index);

uint32_t q35_images_count(const Q35Images *images);

#endif
