/*
 * Runs one Metal compute kernel on buffers read from files and writes chosen buffers back, so a kernel
 * can be checked from a script against a reference without a host program of its own.
 *
 *   metal_run LIB.metallib KERNEL --grid X,Y,Z --threads X,Y,Z
 *             [--buf INDEX:FILE[:BYTES]]...   buffer filled from FILE (zeros of BYTES when FILE is "-")
 *             [--const INDEX:HEXBYTES]...     small constant data (setBytes), little-endian bytes in hex
 *             [--tgmem INDEX:BYTES]...        threadgroup memory
 *             [--dump INDEX:FILE]...          buffer INDEX is written to FILE after the run
 *             [--repeat N]                    dispatches the kernel N times in one command buffer
 *
 * --grid counts threadgroups and --threads the threads of each.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSData *read_file(const char *path) {
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
    if (!data) {
        fprintf(stderr, "metal_run: cannot read %s\n", path);
        exit(2);
    }
    return data;
}

static MTLSize parse_size(const char *text) {
    unsigned x = 1, y = 1, z = 1;
    if (sscanf(text, "%u,%u,%u", &x, &y, &z) < 1) {
        fprintf(stderr, "metal_run: bad size %s\n", text);
        exit(2);
    }
    return MTLSizeMake(x, y, z);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "usage: metal_run LIB KERNEL --grid X,Y,Z --threads X,Y,Z [--buf ...]\n");
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
                                                     error:&error];
        if (!library) {
            fprintf(stderr, "metal_run: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:argv[2]]];
        if (!function) {
            fprintf(stderr, "metal_run: no kernel %s\n", argv[2]);
            return 1;
        }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            fprintf(stderr, "metal_run: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];

        MTLSize grid = MTLSizeMake(1, 1, 1), threads = MTLSizeMake(1, 1, 1);
        int repeat = 1;
        NSMutableDictionary<NSNumber *, id<MTLBuffer>> *buffers = [NSMutableDictionary dictionary];
        NSMutableArray<NSArray *> *dumps = [NSMutableArray array];
        for (int i = 3; i < argc; i += 2) {
            const char *flag = argv[i];
            const char *value = i + 1 < argc ? argv[i + 1] : "";
            if (!strcmp(flag, "--grid")) {
                grid = parse_size(value);
            } else if (!strcmp(flag, "--threads")) {
                threads = parse_size(value);
            } else if (!strcmp(flag, "--repeat")) {
                repeat = atoi(value);
            } else if (!strcmp(flag, "--buf")) {
                unsigned index;
                char path[4096];
                unsigned long bytes = 0;
                if (sscanf(value, "%u:%4095[^:]:%lu", &index, path, &bytes) < 2) {
                    fprintf(stderr, "metal_run: bad --buf %s\n", value);
                    return 2;
                }
                NSData *data = strcmp(path, "-") ? read_file(path) : nil;
                NSUInteger length = data ? MAX(data.length, (NSUInteger)bytes) : bytes;
                id<MTLBuffer> buffer = [device newBufferWithLength:MAX(length, (NSUInteger)16)
                                                           options:MTLResourceStorageModeShared];
                memset(buffer.contents, 0, buffer.length);
                if (data) memcpy(buffer.contents, data.bytes, data.length);
                buffers[@(index)] = buffer;
                [encoder setBuffer:buffer offset:0 atIndex:index];
            } else if (!strcmp(flag, "--const")) {
                unsigned index;
                char hex[4096];
                if (sscanf(value, "%u:%4095s", &index, hex) != 2 || strlen(hex) % 2) {
                    fprintf(stderr, "metal_run: bad --const %s\n", value);
                    return 2;
                }
                NSMutableData *bytes = [NSMutableData dataWithLength:strlen(hex) / 2];
                for (size_t k = 0; k < bytes.length; k++) {
                    unsigned byte;
                    sscanf(hex + 2 * k, "%2x", &byte);
                    ((uint8_t *)bytes.mutableBytes)[k] = (uint8_t)byte;
                }
                [encoder setBytes:bytes.bytes length:bytes.length atIndex:index];
            } else if (!strcmp(flag, "--tgmem")) {
                unsigned index, bytes;
                if (sscanf(value, "%u:%u", &index, &bytes) != 2) return 2;
                [encoder setThreadgroupMemoryLength:(bytes + 15) / 16 * 16 atIndex:index];
            } else if (!strcmp(flag, "--dump")) {
                unsigned index;
                char path[4096];
                if (sscanf(value, "%u:%4095s", &index, path) != 2) return 2;
                [dumps addObject:@[@(index), [NSString stringWithUTF8String:path]]];
            } else {
                fprintf(stderr, "metal_run: unknown option %s\n", flag);
                return 2;
            }
        }
        for (int i = 0; i < repeat; i++) {
            [encoder dispatchThreadgroups:grid threadsPerThreadgroup:threads];
            if (i + 1 < repeat) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "metal_run: %s\n", commands.error.localizedDescription.UTF8String);
            return 1;
        }
        if (getenv("METAL_RUN_TIME"))
            fprintf(stderr, "gpu_ms=%.4f\n", (commands.GPUEndTime - commands.GPUStartTime) * 1000.0 / repeat);
        for (NSArray *dump in dumps) {
            id<MTLBuffer> buffer = buffers[dump[0]];
            if (!buffer) {
                fprintf(stderr, "metal_run: --dump of unbound buffer %s\n", [dump[0] description].UTF8String);
                return 2;
            }
            [[NSData dataWithBytes:buffer.contents length:buffer.length] writeToFile:dump[1] atomically:YES];
        }
    }
    return 0;
}
