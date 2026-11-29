#include "qwen3_5_image_decode.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <stdlib.h>
#include <string.h>

static int32_t property_number(CFDictionaryRef properties, CFStringRef key) {
    int32_t value = 0;
    CFNumberRef number = properties ? CFDictionaryGetValue(properties, key) : NULL;
    if (number) CFNumberGetValue(number, kCFNumberSInt32Type, &value);
    return value;
}

uint8_t *q35_decode_image(const uint8_t *data, size_t size, uint32_t *height, uint32_t *width, const char **why) {
    uint8_t *result = NULL;
    CFDataRef bytes = CFDataCreateWithBytesNoCopy(NULL, data, (CFIndex)size, kCFAllocatorNull);
    CGImageSourceRef source = bytes ? CGImageSourceCreateWithData(bytes, NULL) : NULL;
    CGImageRef image = NULL;
    CGColorSpaceRef space = NULL;
    CGContextRef context = NULL;
    *why = "is not a picture that can be read";
    if (!source || CGImageSourceGetCount(source) < 1) goto done;

    /* The size is known from the header, before anything is decoded. */
    CFDictionaryRef properties = CGImageSourceCopyPropertiesAtIndex(source, 0, NULL);
    const int32_t w = property_number(properties, kCGImagePropertyPixelWidth);
    const int32_t h = property_number(properties, kCGImagePropertyPixelHeight);
    if (properties) CFRelease(properties);
    if (w <= 0 || h <= 0) goto done;
    if ((uint64_t)w * (uint64_t)h > Q35_MAX_DECODED_PIXELS) {
        *why = "is a picture with too many pixels";
        goto done;
    }
    image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
    if (!image) goto done;

    uint8_t *rgba = calloc((size_t)w * h, 4);
    space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!rgba || !space) {
        free(rgba);
        goto done;
    }
    context = CGBitmapContextCreate(rgba, (size_t)w, (size_t)h, 8, (size_t)w * 4, space,
                                    (CGBitmapInfo)kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
    if (!context) {
        free(rgba);
        goto done;
    }
    CGContextSetRGBFillColor(context, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(context, CGRectMake(0, 0, w, h));
    CGContextSetInterpolationQuality(context, kCGInterpolationNone);  /* drawn at its own size */
    CGContextDrawImage(context, CGRectMake(0, 0, w, h), image);
    result = malloc((size_t)w * h * 3);
    if (result) {
        for (size_t i = 0; i < (size_t)w * h; i++) memcpy(result + i * 3, rgba + i * 4, 3);
        *height = (uint32_t)h;
        *width = (uint32_t)w;
    }
    free(rgba);
done:
    if (context) CGContextRelease(context);
    if (space) CGColorSpaceRelease(space);
    if (image) CGImageRelease(image);
    if (source) CFRelease(source);
    if (bytes) CFRelease(bytes);
    return result;
}
