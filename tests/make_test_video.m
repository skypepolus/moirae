/*
 * Writes a small H.264 MP4 of synthetic frames, for tests/test_qwen3_5_video_decode.py.
 *
 *   make_test_video OUT.mp4 WIDTH HEIGHT FPS FRAMES [TURN_DEGREES]
 *
 * Frame i is a smooth gradient with a square whose colour and position depend on i, so frames can be told apart
 * after lossy compression. TURN_DEGREES (90, 180, 270) sets the display transform, as a phone does.
 */
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 6) return 2;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        const int width = atoi(argv[2]), height = atoi(argv[3]), fps = atoi(argv[4]), frames = atoi(argv[5]);
        const int turn = argc > 6 ? atoi(argv[6]) : 0;
        [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
        NSError *error = nil;
        AVAssetWriter *writer = [AVAssetWriter assetWriterWithURL:url fileType:AVFileTypeMPEG4 error:&error];
        NSDictionary *settings = @{AVVideoCodecKey: AVVideoCodecTypeH264, AVVideoWidthKey: @(width),
                                   AVVideoHeightKey: @(height),
                                   AVVideoCompressionPropertiesKey: @{AVVideoAverageBitRateKey: @(4000000),
                                                                      AVVideoMaxKeyFrameIntervalKey: @(8)}};
        AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
        if (turn == 90) input.transform = CGAffineTransformMake(0, 1, -1, 0, height, 0);
        if (turn == 180) input.transform = CGAffineTransformMake(-1, 0, 0, -1, width, height);
        if (turn == 270) input.transform = CGAffineTransformMake(0, -1, 1, 0, 0, width);
        AVAssetWriterInputPixelBufferAdaptor *adaptor = [AVAssetWriterInputPixelBufferAdaptor
            assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
            sourcePixelBufferAttributes:@{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                                          (id)kCVPixelBufferWidthKey: @(width), (id)kCVPixelBufferHeightKey: @(height)}];
        [writer addInput:input];
        if (!writer || ![writer startWriting]) {
            fprintf(stderr, "make_test_video: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        [writer startSessionAtSourceTime:kCMTimeZero];
        for (int i = 0; i < frames; i++) {
            while (!input.readyForMoreMediaData) [NSThread sleepForTimeInterval:0.002];
            CVPixelBufferRef buffer = NULL;
            CVPixelBufferPoolCreatePixelBuffer(NULL, adaptor.pixelBufferPool, &buffer);
            CVPixelBufferLockBaseAddress(buffer, 0);
            uint8_t *base = CVPixelBufferGetBaseAddress(buffer);
            const size_t stride = CVPixelBufferGetBytesPerRow(buffer);
            const int side = height / 4, left = (i * (width - side)) / (frames > 1 ? frames - 1 : 1), top = height / 3;
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++) {
                    uint8_t *p = base + y * stride + x * 4;
                    const int inside = x >= left && x < left + side && y >= top && y < top + side;
                    p[0] = inside ? (uint8_t)(255 - i * 255 / frames) : (uint8_t)(y * 200 / height);  /* B */
                    p[1] = inside ? (uint8_t)(i * 255 / frames) : (uint8_t)(x * 200 / width);         /* G */
                    p[2] = inside ? 230 : 40;                                                         /* R */
                    p[3] = 255;
                }
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            [adaptor appendPixelBuffer:buffer withPresentationTime:CMTimeMake(i, fps)];
            CVPixelBufferRelease(buffer);
        }
        [input markAsFinished];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(done); }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (writer.status != AVAssetWriterStatusCompleted) {
            fprintf(stderr, "make_test_video: %s\n", writer.error.localizedDescription.UTF8String);
            return 1;
        }
    }
    return 0;
}
