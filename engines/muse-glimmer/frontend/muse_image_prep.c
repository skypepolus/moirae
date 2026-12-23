#include "muse_image_prep.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PATCH MUSE_IMAGE_PATCH
#define MERGE MUSE_IMAGE_MERGE
#define TEMPORAL MUSE_IMAGE_TEMPORAL
#define FACTOR (PATCH * MERGE)

int muse_smart_resize(
    uint32_t height, uint32_t width, uint32_t max_tokens,
    uint32_t *out_height, uint32_t *out_width) {
    if (!height || !width || !max_tokens) return -1;
    const double original_ratio = (double)height / (double)width;
    double ideal_h = (double)height / FACTOR;
    double ideal_w = (double)width / FACTOR;
    if (ideal_h * ideal_w > max_tokens) {
        const double scale = sqrt(
            (double)max_tokens / (ideal_h * ideal_w));
        ideal_h *= scale;
        ideal_w *= scale;
    }
    uint32_t heights[2] = {
        (uint32_t)floor(ideal_h), (uint32_t)ceil(ideal_h)
    };
    uint32_t widths[2] = {
        (uint32_t)floor(ideal_w), (uint32_t)ceil(ideal_w)
    };
    double best = INFINITY;
    uint32_t selected_h = 1, selected_w = 1;
    for (uint32_t hi = 0; hi < 2; hi++) {
        for (uint32_t wi = 0; wi < 2; wi++) {
            if (!heights[hi] || !widths[wi] ||
                (uint64_t)heights[hi] * widths[wi] > max_tokens)
                continue;
            const double difference = fabs(
                (double)heights[hi] / widths[wi] - original_ratio);
            if (difference < best ||
                (difference == best &&
                 heights[hi] > selected_h)) {
                best = difference;
                selected_h = heights[hi];
                selected_w = widths[wi];
            }
        }
    }
    if (!isfinite(best)) return -1;
    *out_height = selected_h * FACTOR;
    *out_width = selected_w * FACTOR;
    return 0;
}

static inline double lanczos(double value) {
    value = fabs(value);
    if (value < 1e-12) return 1.0;
    if (value >= 3.0) return 0.0;
    const double pi_value = M_PI * value;
    return sin(pi_value) / pi_value *
           sin(pi_value / 3.0) / (pi_value / 3.0);
}

static uint8_t clip8(double value) {
    if (value < 0.0) return 0;
    if (value > 255.0) return 255;
    return (uint8_t)lround(value);
}

static uint8_t *resample(
    const uint8_t *input, uint32_t height, uint32_t width,
    uint32_t out_height, uint32_t out_width, int vertical) {
    const uint32_t in_size = vertical ? height : width;
    const uint32_t out_size = vertical ? out_height : out_width;
    const double scale = (double)in_size / out_size;
    const double filter_scale = scale < 1.0 ? 1.0 : scale;
    const double inverse = 1.0 / filter_scale;
    const double support = 3.0 * filter_scale;
    const int first_width = (int)ceil(2.0 * support) + 2;
    int *bounds = malloc((size_t)out_size * 2 * sizeof(*bounds));
    double *weights =
        malloc((size_t)out_size * first_width * sizeof(*weights));
    uint8_t *output =
        malloc((size_t)out_height * out_width * 3);
    if (!bounds || !weights || !output) {
        free(bounds);
        free(weights);
        free(output);
        return NULL;
    }
    for (uint32_t destination = 0; destination < out_size;
         destination++) {
        const double center = (destination + 0.5) * scale;
        int begin = (int)floor(center - support + 0.5);
        if (begin < 0) begin = 0;
        int end = (int)ceil(center + support - 0.5);
        if (end > (int)in_size - 1) end = (int)in_size - 1;
        bounds[destination * 2] = begin;
        bounds[destination * 2 + 1] = end - begin + 1;
        double total = 0.0;
        for (int source = begin; source <= end; source++) {
            const double weight =
                lanczos((source + 0.5 - center) * inverse);
            weights[(size_t)destination * first_width +
                    source - begin] = weight;
            total += weight;
        }
        for (int source = begin; source <= end; source++)
            weights[(size_t)destination * first_width +
                    source - begin] /= total;
    }
    for (uint32_t y = 0; y < out_height; y++) {
        for (uint32_t x = 0; x < out_width; x++) {
            const uint32_t at = vertical ? y : x;
            const int first = bounds[at * 2];
            const int count = bounds[at * 2 + 1];
            for (uint32_t channel = 0; channel < 3; channel++) {
                double sum = 0.0;
                for (int index = 0; index < count; index++) {
                    const size_t pixel = vertical
                        ? ((size_t)(first + index) * width + x)
                        : ((size_t)y * width + first + index);
                    sum += input[pixel * 3 + channel] *
                           weights[(size_t)at * first_width + index];
                }
                output[((size_t)y * out_width + x) * 3 + channel] =
                    clip8(sum);
            }
        }
    }
    free(bounds);
    free(weights);
    return output;
}

uint8_t *muse_resize_lanczos(
    const uint8_t *rgb, uint32_t height, uint32_t width,
    uint32_t out_height, uint32_t out_width) {
    if (height == out_height && width == out_width) {
        uint8_t *copy = malloc((size_t)height * width * 3);
        if (copy) memcpy(copy, rgb, (size_t)height * width * 3);
        return copy;
    }
    const int64_t shrink_y = (int64_t)height - out_height;
    const int64_t shrink_x = (int64_t)width - out_width;
    const int vertical_first =
        shrink_y > 0 && shrink_y > shrink_x * 2;
    uint8_t *middle = NULL, *result = NULL;
    if (vertical_first) {
        middle = resample(
            rgb, height, width, out_height, width, 1);
        if (!middle) return NULL;
        result = resample(
            middle, out_height, width, out_height, out_width, 0);
        if (!result) free(middle);
    } else {
        middle = resample(
            rgb, height, width, height, out_width, 0);
        if (!middle) return NULL;
        result = resample(
            middle, height, out_width, out_height, out_width, 1);
        if (!result) free(middle);
    }
    if (result) free(middle);
    return result;
}

static uint16_t half_from_float(float value) {
    _Float16 converted = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &converted, sizeof bits);
    return bits;
}

uint16_t *muse_patchify_slots(
    const uint8_t *const *slots,
    uint32_t height, uint32_t width) {
    if (height % FACTOR || width % FACTOR) return NULL;
    const uint32_t grid_h = height / PATCH;
    const uint32_t grid_w = width / PATCH;
    const uint32_t values = 3 * TEMPORAL * PATCH * PATCH;
    uint16_t *output = malloc(
        (size_t)grid_h * grid_w * values * sizeof(*output));
    if (!output) return NULL;
    static const float mean[3] = {
        0.5f, 0.5f, 0.5f
    };
    static const float standard[3] = {
        0.5f, 0.5f, 0.5f
    };
    uint16_t lookup[3][256];
    for (uint32_t channel = 0; channel < 3; channel++)
        for (uint32_t value = 0; value < 256; value++)
            lookup[channel][value] = half_from_float(
                ((float)((double)value * (1.0 / 255.0)) -
                 mean[channel]) /
                standard[channel]);
    size_t at = 0;
    for (uint32_t by = 0; by < grid_h / MERGE; by++) {
        for (uint32_t bx = 0; bx < grid_w / MERGE; bx++) {
            for (uint32_t my = 0; my < MERGE; my++) {
                for (uint32_t mx = 0; mx < MERGE; mx++) {
                    const uint32_t y0 =
                        (by * MERGE + my) * PATCH;
                    const uint32_t x0 =
                        (bx * MERGE + mx) * PATCH;
                    for (uint32_t temporal = 0;
                         temporal < TEMPORAL; temporal++) {
                        for (uint32_t channel = 0;
                             channel < 3; channel++) {
                            for (uint32_t y = 0; y < PATCH; y++) {
                                for (uint32_t x = 0; x < PATCH; x++) {
                                    const uint8_t pixel =
                                        slots[temporal][
                                            ((size_t)(y0 + y) * width +
                                             x0 + x) * 3 + channel];
                                    output[at++] =
                                        lookup[channel][pixel];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return output;
}

uint16_t *muse_patchify_image(
    const uint8_t *rgb, uint32_t height, uint32_t width) {
    const uint8_t *slots[MUSE_IMAGE_TEMPORAL] = {
        rgb, rgb
    };
    return muse_patchify_slots(slots, height, width);
}

uint16_t *muse_prepare_image(
    const uint8_t *rgb, uint32_t height, uint32_t width,
    uint32_t max_tokens, uint32_t *grid_h, uint32_t *grid_w) {
    uint32_t resized_h, resized_w;
    if (muse_smart_resize(
            height, width, max_tokens, &resized_h, &resized_w))
        return NULL;
    uint8_t *resized = muse_resize_lanczos(
        rgb, height, width, resized_h, resized_w);
    if (!resized) return NULL;
    uint16_t *patches = muse_patchify_image(
        resized, resized_h, resized_w);
    free(resized);
    if (!patches) return NULL;
    *grid_h = resized_h / PATCH;
    *grid_w = resized_w / PATCH;
    return patches;
}
