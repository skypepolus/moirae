#include "qwen3_5_image_prep.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PATCH 16u
#define MERGE 2u
#define TEMPORAL 2u
#define PRECISION_BITS (32 - 8 - 2)

int q35_smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels,
                     uint32_t *out_height, uint32_t *out_width) {
    if (!height || !width) return -1;
    const double larger = height > width ? height : width, smaller = height > width ? width : height;
    if (larger / smaller > 200.0) return -1;
    /* Python's round() goes to the even neighbour at .5, as rint() does. */
    uint64_t h = (uint64_t)rint((double)height / factor) * factor, w = (uint64_t)rint((double)width / factor) * factor;
    if (h * w > max_pixels) {
        const double beta = sqrt((double)height * width / (double)max_pixels);
        double fh = floor(height / beta / factor) * factor, fw = floor(width / beta / factor) * factor;
        h = fh < factor ? factor : (uint64_t)fh;
        w = fw < factor ? factor : (uint64_t)fw;
    } else if (h * w < min_pixels) {
        const double beta = sqrt((double)min_pixels / ((double)height * width));
        h = (uint64_t)ceil(height * beta / factor) * factor;
        w = (uint64_t)ceil(width * beta / factor) * factor;
    }
    *out_height = (uint32_t)h;
    *out_width = (uint32_t)w;
    return 0;
}

/* ---- Pillow's resampling (Resample.c), 8-bit ----------------------------------------------------------- */

static double bicubic_filter(double x) {
    const double a = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/* Per output position: the first input and the number of inputs, and the weights, as 22-bit fixed point. */
static int coefficients(uint32_t in_size, uint32_t out_size, int *bounds, int32_t *weights, int ksize) {
    const double scale = (double)in_size / out_size, filter_scale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filter_scale, inverse = 1.0 / filter_scale;
    double *row = malloc((size_t)ksize * sizeof *row);
    if (!row) return -1;
    for (uint32_t xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > (int)in_size) xmax = (int)in_size;
        xmax -= xmin;
        double total = 0.0;
        for (int x = 0; x < xmax; x++) {
            row[x] = bicubic_filter((x + xmin - center + 0.5) * inverse);
            total += row[x];
        }
        int32_t *k = weights + (size_t)xx * ksize;
        for (int x = 0; x < ksize; x++) {
            double w = x < xmax ? (total != 0.0 ? row[x] / total : row[x]) : 0.0;
            k[x] = (int32_t)(w < 0 ? -0.5 + w * (1 << PRECISION_BITS) : 0.5 + w * (1 << PRECISION_BITS));
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    free(row);
    return 0;
}

static uint8_t clip8(int32_t value) {
    value >>= PRECISION_BITS;
    return value < 0 ? 0 : value > 255 ? 255 : (uint8_t)value;
}

/* One pass along x (a row of `width` pixels to `out_width`) or along y. A new buffer, or NULL. */
static uint8_t *resample(const uint8_t *in, uint32_t height, uint32_t width, uint32_t out_height, uint32_t out_width,
                         int vertical) {
    const uint32_t in_size = vertical ? height : width, out_size = vertical ? out_height : out_width;
    const int ksize = (int)ceil(2.0 * (in_size > out_size ? (double)in_size / out_size : 1.0)) * 2 + 1;
    int *bounds = malloc((size_t)out_size * 2 * sizeof *bounds);
    int32_t *weights = malloc((size_t)out_size * ksize * sizeof *weights);
    uint8_t *out = malloc((size_t)out_height * out_width * 3);
    if (!bounds || !weights || !out || coefficients(in_size, out_size, bounds, weights, ksize) != 0) {
        free(bounds);
        free(weights);
        free(out);
        return NULL;
    }
    for (uint32_t y = 0; y < out_height; y++)
        for (uint32_t x = 0; x < out_width; x++) {
            const uint32_t at = vertical ? y : x;
            const int32_t *k = weights + (size_t)at * ksize;
            const int first = bounds[at * 2], count = bounds[at * 2 + 1];
            for (int c = 0; c < 3; c++) {
                int32_t sum = 1 << (PRECISION_BITS - 1);
                for (int i = 0; i < count; i++) {
                    const size_t pixel = vertical ? ((size_t)(first + i) * width + x) : ((size_t)y * width + first + i);
                    sum += in[pixel * 3 + c] * k[i];
                }
                out[((size_t)y * out_width + x) * 3 + c] = clip8(sum);
            }
        }
    free(bounds);
    free(weights);
    return out;
}

uint8_t *q35_resize_bicubic(const uint8_t *rgb, uint32_t height, uint32_t width, uint32_t out_height,
                            uint32_t out_width) {
    if (height == out_height && width == out_width) {
        uint8_t *copy = malloc((size_t)height * width * 3);
        if (copy) memcpy(copy, rgb, (size_t)height * width * 3);
        return copy;
    }
    /* Each pass is rounded to 8 bits, so the order matters. Pillow (Resample.c) does the vertical pass first only
     * when the height shrinks by more than twice as many pixels as the width. */
    const int64_t shrink_y = (int64_t)height - out_height, shrink_x = (int64_t)width - out_width;
    const int vertical_first = shrink_y > 0 && shrink_y > shrink_x * 2;
    uint8_t *middle = NULL, *result = NULL;
    if (vertical_first) {
        middle = height == out_height ? NULL : resample(rgb, height, width, out_height, width, 1);
        if (height != out_height && !middle) return NULL;
        result = width == out_width ? middle : resample(middle ? middle : rgb, out_height, width, out_height, out_width, 0);
    } else {
        middle = width == out_width ? NULL : resample(rgb, height, width, height, out_width, 0);
        if (width != out_width && !middle) return NULL;
        result = height == out_height ? middle : resample(middle ? middle : rgb, height, out_width, out_height, out_width, 1);
    }
    if (result != middle) free(middle);
    return result;
}

/* ---- Patches ---------------------------------------------------------------------------------------- */

/* float32 to the nearest FP16 (ties to even), as numpy's astype does. */
static uint16_t half_from_float(float value) {
    union { float f; uint32_t u; } bits = {value};
    const uint32_t sign = (bits.u >> 16) & 0x8000u;
    int32_t exponent = (int32_t)((bits.u >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits.u & 0x7FFFFFu;
    if (exponent >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exponent <= 0) {
        if (exponent < -10) return (uint16_t)sign;
        mantissa |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exponent), round_bit = 1u << (shift - 1);
        uint32_t half = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1u << shift) - 1);
        if (remainder > round_bit || (remainder == round_bit && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t)exponent << 10) | (mantissa >> 13);
    const uint32_t remainder = mantissa & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half & 1))) half++;
    return (uint16_t)(sign | half);
}

uint16_t *q35_patchify_slots(const uint8_t *const *slots, uint32_t height, uint32_t width, uint32_t patch,
                             uint32_t merge, uint32_t temporal) {
    if (height % (patch * merge) || width % (patch * merge)) return NULL;
    const uint32_t grid_h = height / patch, grid_w = width / patch, values = 3 * temporal * patch * patch;
    uint16_t *out = malloc((size_t)grid_h * grid_w * values * sizeof *out);
    if (!out) return NULL;
    uint16_t lookup[256];
    /* The processor's arithmetic: x * (1 / 255) in double, kept as float32, then (x - mean) / std in float32. */
    for (int i = 0; i < 256; i++) lookup[i] = half_from_float(((float)((double)i * (1.0 / 255.0)) - 0.5f) / 0.5f);
    size_t at = 0;
    for (uint32_t by = 0; by < grid_h / merge; by++)
        for (uint32_t bx = 0; bx < grid_w / merge; bx++)
            for (uint32_t my = 0; my < merge; my++)
                for (uint32_t mx = 0; mx < merge; mx++) {
                    const uint32_t y0 = (by * merge + my) * patch, x0 = (bx * merge + mx) * patch;
                    for (uint32_t c = 0; c < 3; c++)
                        for (uint32_t t = 0; t < temporal; t++)
                            for (uint32_t y = 0; y < patch; y++)
                                for (uint32_t x = 0; x < patch; x++)
                                    out[at++] = lookup[slots[t][((size_t)(y0 + y) * width + x0 + x) * 3 + c]];
                }
    return out;
}

uint16_t *q35_patchify(const uint8_t *rgb, uint32_t height, uint32_t width, uint32_t patch, uint32_t merge,
                       uint32_t temporal) {
    const uint8_t *slots[8];
    if (temporal > 8) return NULL;
    for (uint32_t t = 0; t < temporal; t++) slots[t] = rgb;
    return q35_patchify_slots(slots, height, width, patch, merge, temporal);
}

uint16_t *q35_prepare_image(const uint8_t *rgb, uint32_t height, uint32_t width, uint64_t min_pixels,
                            uint64_t max_pixels, uint32_t *grid_h, uint32_t *grid_w) {
    uint32_t new_height, new_width;
    if (q35_smart_resize(height, width, PATCH * MERGE, min_pixels, max_pixels, &new_height, &new_width) != 0) return NULL;
    uint8_t *resized = q35_resize_bicubic(rgb, height, width, new_height, new_width);
    if (!resized) return NULL;
    uint16_t *patches = q35_patchify(resized, new_height, new_width, PATCH, MERGE, TEMPORAL);
    free(resized);
    *grid_h = new_height / PATCH;
    *grid_w = new_width / PATCH;
    return patches;
}
