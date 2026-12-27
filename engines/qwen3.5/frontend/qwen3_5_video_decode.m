#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_video_decode.h"

#pragma clang diagnostic ignored "-Wdeprecated-declarations"

typedef enum { TURN_NONE, TURN_90, TURN_180, TURN_270 } Turn;  /* clockwise, to display the frame */

static AVURLAsset *open_asset(const char *path) {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    /* The gateway's files carry no extension, so the container is named to AVFoundation. */
    NSDictionary *options = @{AVURLAssetOverrideMIMETypeKey: @"video/mp4"};
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:options];
    if ([asset tracksWithMediaType:AVMediaTypeVideo].count == 0) asset = [AVURLAsset URLAssetWithURL:url options:nil];
    return asset;
}

static Turn display_turn(CGAffineTransform t) {
    if (t.a == 0 && t.b == 1 && t.c == -1 && t.d == 0) return TURN_90;
    if (t.a == -1 && t.b == 0 && t.c == 0 && t.d == -1) return TURN_180;
    if (t.a == 0 && t.b == -1 && t.c == 1 && t.d == 0) return TURN_270;
    return TURN_NONE;
}

int q35_video_info(const char *path, Q35VideoInfo *info, const char **why) {
    @autoreleasepool {
        *why = "is not a video that can be read";
        AVURLAsset *asset = open_asset(path);
        AVAssetTrack *track = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        if (!track) return -1;
        CGSize size = track.naturalSize;
        const Turn turn = display_turn(track.preferredTransform);
        const uint32_t width = (uint32_t)(turn == TURN_90 || turn == TURN_270 ? size.height : size.width);
        const uint32_t height = (uint32_t)(turn == TURN_90 || turn == TURN_270 ? size.width : size.height);
        if (!width || !height) return -1;
        if ((uint64_t)width * height > Q35_VIDEO_MAX_FRAME_PIXELS) {
            *why = "is a video with too many pixels in a frame";
            return -1;
        }
        NSError *error = nil;
        AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&error];
        /* nil settings: the compressed samples, which can be counted without decoding them. */
        AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:nil];
        if (!reader || !output || ![reader canAddOutput:output]) return -1;
        [reader addOutput:output];
        if (![reader startReading]) return -1;
        uint64_t frames = 0;
        for (;;) {
            CMSampleBufferRef sample = [output copyNextSampleBuffer];
            if (!sample) break;
            frames += (uint64_t)CMSampleBufferGetNumSamples(sample);
            CFRelease(sample);
        }
        const double seconds = CMTimeGetSeconds(track.timeRange.duration);
        if (frames < 2 || !(seconds > 0.0)) {
            *why = "is a video of fewer than two frames";
            return -1;
        }
        info->width = width;
        info->height = height;
        info->frames = frames;
        info->fps = (double)frames / seconds;
        return 0;
    }
}

/* Turns an RGB frame of `width` x `height` into display orientation; returns a new buffer. */
static uint8_t *turned(const uint8_t *rgb, uint32_t width, uint32_t height, Turn turn) {
    const uint32_t out_width = turn == TURN_90 || turn == TURN_270 ? height : width;
    const uint32_t out_height = turn == TURN_90 || turn == TURN_270 ? width : height;
    uint8_t *out = malloc((size_t)out_width * out_height * 3);
    if (!out) return NULL;
    for (uint32_t y = 0; y < height; y++)
        for (uint32_t x = 0; x < width; x++) {
            uint32_t ox, oy;
            switch (turn) {
                case TURN_90: ox = height - 1 - y; oy = x; break;
                case TURN_180: ox = width - 1 - x; oy = height - 1 - y; break;
                default: ox = y; oy = width - 1 - x; break;
            }
            memcpy(out + ((size_t)oy * out_width + ox) * 3, rgb + ((size_t)y * width + x) * 3, 3);
        }
    return out;
}

uint8_t *q35_video_frames(const char *path, const Q35VideoInfo *info, const uint32_t *indices, uint32_t count,
                          uint32_t out_height, uint32_t out_width, Q35VideoResize resize, const char **why) {
    @autoreleasepool {
        *why = "is not a video that can be read";
        AVURLAsset *asset = open_asset(path);
        AVAssetTrack *track = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        if (!track || !count) return NULL;
        const Turn turn = display_turn(track.preferredTransform);
        NSError *error = nil;
        AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&error];
        NSDictionary *settings = @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)};
        AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:settings];
        if (!reader || !output || ![reader canAddOutput:output]) return NULL;
        output.alwaysCopiesSampleData = NO;
        [reader addOutput:output];
        if (![reader startReading]) return NULL;

        const size_t frame_bytes = (size_t)out_height * out_width * 3;
        uint8_t *result = malloc(frame_bytes * count);
        if (!result) {
            *why = "needs more memory than there is";
            return NULL;
        }
        uint32_t taken = 0;
        uint64_t position = 0;
        while (taken < count) {
            CMSampleBufferRef sample = [output copyNextSampleBuffer];
            if (!sample) break;
            CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample);
            if (image && indices[taken] == position) {
                CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
                const uint32_t width = (uint32_t)CVPixelBufferGetWidth(image), height = (uint32_t)CVPixelBufferGetHeight(image);
                const uint8_t *base = CVPixelBufferGetBaseAddress(image);
                const size_t stride = CVPixelBufferGetBytesPerRow(image);
                uint8_t *rgb = malloc((size_t)width * height * 3);
                if (rgb) {
                    for (uint32_t y = 0; y < height; y++)
                        for (uint32_t x = 0; x < width; x++) {
                            const uint8_t *p = base + y * stride + x * 4;  /* B, G, R, A */
                            uint8_t *q = rgb + ((size_t)y * width + x) * 3;
                            q[0] = p[2];
                            q[1] = p[1];
                            q[2] = p[0];
                        }
                }
                CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
                uint8_t *upright = rgb && turn != TURN_NONE ? turned(rgb, width, height, turn) : rgb;
                if (upright != rgb) free(rgb);
                const uint32_t shown_width = turn == TURN_90 || turn == TURN_270 ? height : width;
                const uint32_t shown_height = turn == TURN_90 || turn == TURN_270 ? width : height;
                uint8_t *resized = upright && resize
                    ? resize(upright, shown_height, shown_width, out_height, out_width)
                    : NULL;
                free(upright);
                if (!resized) {
                    CFRelease(sample);
                    free(result);
                    *why = "needs more memory than there is";
                    return NULL;
                }
                memcpy(result + frame_bytes * taken, resized, frame_bytes);
                free(resized);
                taken++;
                /* A repeated index takes the same frame again. */
                while (taken < count && indices[taken] == indices[taken - 1]) {
                    memcpy(result + frame_bytes * taken, result + frame_bytes * (taken - 1), frame_bytes);
                    taken++;
                }
            }
            position += (uint64_t)CMSampleBufferGetNumSamples(sample);
            CFRelease(sample);
        }
        (void)info;
        if (taken < count) {
            free(result);
            *why = "has fewer frames than it said";
            return NULL;
        }
        return result;
    }
}
