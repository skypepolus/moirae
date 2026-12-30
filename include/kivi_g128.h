#ifndef KIVI_G128_H
#define KIVI_G128_H

#define KIVI_GROUP 128u
#define KIVI_BLOCK_BYTES (KIVI_GROUP * (KIVI_GROUP + 4u))

#ifdef __METAL_VERSION__
/* K has one affine pair per channel over 128 positions. V has one per
 * position over 128 channels. Each engine tiles the codes for its readers. */
struct KiviBlock {
    half2 affine[KIVI_GROUP];
    uchar codes[KIVI_GROUP][KIVI_GROUP];
};
static_assert(sizeof(KiviBlock) == KIVI_BLOCK_BYTES);

static inline half2 kivi_range(float4 x) {
    float lo = simd_min(min(min(x.x, x.y), min(x.z, x.w)));
    float hi = simd_max(max(max(x.x, x.y), max(x.z, x.w)));
    return half2((hi - lo) / 255.0f, lo);
}

static inline uchar4 kivi_codes(float4 x, half2 range) {
    if (range.x == 0.0h) return uchar4(0);
    return uchar4(clamp(floor((x - float(range.y)) / float(range.x) + 0.5f), 0.0f, 255.0f));
}
#else
#include <stdint.h>

static inline uint64_t kivi_layer_live_bytes(uint32_t previous, uint32_t width) {
    uint64_t tails = previous % KIVI_GROUP + (previous < KIVI_GROUP ? previous : KIVI_GROUP);
    uint64_t codes = (2ull * previous - tails) * width;
    return codes + (codes / KIVI_GROUP) * 4 + tails * width * 2;
}
#endif

#endif
