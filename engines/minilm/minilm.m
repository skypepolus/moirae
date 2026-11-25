#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { H = 384, F = 1536, LAYERS = 6, VOCAB = 30522, MAX_TOKENS = 256,
       MAX_BATCH = 16, MAX_PADDED_TOKENS = MAX_BATCH * MAX_TOKENS };
typedef struct { uint32_t tokens, input, output, residual, stride, batch; } Shape;
typedef struct {
    NSUInteger qw, qb, kw, kb, vw, vb, aw, ab, an, anb, iw, ib, ow, ob, on, onb;
} Layer;
typedef struct {
    NSUInteger word, position, type, norm, norm_bias;
    Layer layer[LAYERS];
} Offsets;

static BOOL offsets(NSData *data, Offsets *o) {
    if (data.length < 64 || memcmp(data.bytes, "MINILM01", 8) != 0) return NO;
    uint32_t version, reserved;
    memcpy(&version, (const char *)data.bytes + 8, 4);
    memcpy(&reserved, (const char *)data.bytes + 12, 4);
    if (version != 2 || reserved != 0) return NO;
    NSUInteger pos = 64;
#define TAKE(field, count) do { (field) = pos; pos += (NSUInteger)(count) * sizeof(float); } while (0)
    TAKE(o->word, VOCAB * H);
    TAKE(o->position, 512 * H);
    TAKE(o->type, 2 * H);
    TAKE(o->norm, H);
    TAKE(o->norm_bias, H);
    for (int i = 0; i < LAYERS; ++i) {
        Layer *p = &o->layer[i];
        TAKE(p->qw, H * H); TAKE(p->qb, H);
        TAKE(p->kw, H * H); TAKE(p->kb, H);
        TAKE(p->vw, H * H); TAKE(p->vb, H);
        TAKE(p->aw, H * H); TAKE(p->ab, H);
        TAKE(p->an, H); TAKE(p->anb, H);
        TAKE(p->iw, F * H); TAKE(p->ib, F);
        TAKE(p->ow, H * F); TAKE(p->ob, H);
        TAKE(p->on, H); TAKE(p->onb, H);
    }
#undef TAKE
    if (data.length != pos) return NO;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256((const char *)data.bytes + 64, (CC_LONG)(data.length - 64), digest);
    return memcmp((const char *)data.bytes + 48, digest, 16) == 0;
}

static int read_exact(int fd, void *buffer, size_t count) {
    size_t done = 0;
    while (done < count) {
        ssize_t n = read(fd, (char *)buffer + done, count - done);
        if (n == 0) return done == 0 ? 0 : -1;
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)n;
    }
    return 1;
}

static int write_exact(int fd, const void *buffer, size_t count) {
    size_t done = 0;
    while (done < count) {
        ssize_t n = write(fd, (const char *)buffer + done, count - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                             NSString *name) {
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        fprintf(stderr, "minilm: missing kernel %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> result = [device newComputePipelineStateWithFunction:function
                                                                                  error:&error];
    if (!result) fprintf(stderr, "minilm: pipeline %s: %s\n", name.UTF8String,
                         error.localizedDescription.UTF8String);
    return result;
}

static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                     NSUInteger count) {
    [encoder setComputePipelineState:state];
    NSUInteger width = MIN((NSUInteger)64, state.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void dense(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                  id<MTLBuffer> x, id<MTLBuffer> weights, NSUInteger w, NSUInteger b,
                  id<MTLBuffer> output, uint32_t tokens, uint32_t input, uint32_t out) {
    Shape shape = { tokens, input, out, 0, 0, 1 };
    [encoder setBuffer:x offset:0 atIndex:0];
    [encoder setBuffer:weights offset:w atIndex:1];
    [encoder setBuffer:weights offset:b atIndex:2];
    [encoder setBuffer:output offset:0 atIndex:3];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:4];
    dispatch(encoder, state, (NSUInteger)tokens * out);
}

static void norm(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                 id<MTLBuffer> x, id<MTLBuffer> residual, id<MTLBuffer> weights,
                 NSUInteger gain, NSUInteger bias, id<MTLBuffer> output, uint32_t n,
                 uint32_t use_residual) {
    Shape shape = { n, 0, 0, use_residual, 0, 1 };
    [encoder setBuffer:x offset:0 atIndex:0];
    [encoder setBuffer:residual offset:0 atIndex:1];
    [encoder setBuffer:weights offset:gain atIndex:2];
    [encoder setBuffer:weights offset:bias atIndex:3];
    [encoder setBuffer:output offset:0 atIndex:4];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:5];
    dispatch(encoder, state, n);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5 || strcmp(argv[1], "--weights") || strcmp(argv[3], "--library")) {
            fprintf(stderr, "usage: minilm --weights FILE --library FILE\n");
            return 2;
        }
        NSError *error = nil;
        NSData *data = [NSData dataWithContentsOfFile:@(argv[2])
                                             options:NSDataReadingMappedIfSafe error:&error];
        Offsets o;
        if (!data || !offsets(data, &o)) {
            fprintf(stderr, "minilm: invalid or unreadable weights: %s\n", argv[2]);
            return 1;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "minilm: Metal device unavailable\n"); return 1; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[4])]
                                                     error:&error];
        if (!queue || !library) {
            fprintf(stderr, "minilm: cannot initialize Metal library: %s\n",
                    error ? error.localizedDescription.UTF8String : "unknown error");
            return 1;
        }
        id<MTLComputePipelineState> embed = pipeline(device, library, @"embed");
        id<MTLComputePipelineState> dense_state = pipeline(device, library, @"dense");
        id<MTLComputePipelineState> norm_state = pipeline(device, library, @"norm");
        id<MTLComputePipelineState> attention = pipeline(device, library, @"attention");
        id<MTLComputePipelineState> gelu = pipeline(device, library, @"gelu");
        id<MTLComputePipelineState> pool = pipeline(device, library, @"mean_pool");
        if (!embed || !dense_state || !norm_state || !attention || !gelu || !pool) return 1;
        id<MTLBuffer> weights = [device newBufferWithBytes:data.bytes length:data.length
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> ids = [device newBufferWithLength:MAX_PADDED_TOKENS * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> lengths = [device newBufferWithLength:MAX_BATCH * sizeof(uint32_t)
                                                     options:MTLResourceStorageModeShared];
        NSUInteger hidden_size = MAX_PADDED_TOKENS * H * sizeof(float);
        id<MTLBuffer> x = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> tmp = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> y = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> q = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> k = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> v = [device newBufferWithLength:hidden_size options:MTLResourceStorageModeShared];
        id<MTLBuffer> ff = [device newBufferWithLength:MAX_PADDED_TOKENS * F * sizeof(float)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> pooled = [device newBufferWithLength:MAX_BATCH * H * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        if (!weights || !ids || !lengths || !x || !tmp || !y || !q || !k || !v || !ff || !pooled) {
            fprintf(stderr, "minilm: Metal buffer allocation failed\n"); return 1;
        }
        for (;;) {
            @autoreleasepool {
                uint32_t first, batch, stride = 0, n = 0;
                int status = read_exact(STDIN_FILENO, &first, sizeof(first));
                if (status == 0) return 0;
                if (status < 0) {
                    fprintf(stderr, "minilm: malformed token frame\n"); return 1;
                }
                if (first == 0) {
                    if (read_exact(STDIN_FILENO, &batch, sizeof(batch)) != 1 ||
                        batch < 1 || batch > MAX_BATCH) {
                        fprintf(stderr, "minilm: invalid batch size\n"); return 1;
                    }
                } else {
                    batch = 1;
                    ((uint32_t *)lengths.contents)[0] = first;
                }
                uint32_t *length_values = (uint32_t *)lengths.contents;
                uint32_t *id_values = (uint32_t *)ids.contents;
                for (uint32_t b = 0; b < batch; ++b) {
                    if (first == 0 &&
                        read_exact(STDIN_FILENO, &length_values[b],
                                   sizeof(length_values[b])) != 1) {
                        fprintf(stderr, "minilm: malformed batch lengths\n"); return 1;
                    }
                    uint32_t count = length_values[b];
                    if (count < 1 || count > MAX_TOKENS) {
                        fprintf(stderr, "minilm: invalid token count in batch\n"); return 1;
                    }
                    if (read_exact(STDIN_FILENO, &id_values[b * MAX_TOKENS],
                                   count * sizeof(uint32_t)) != 1) {
                        fprintf(stderr, "minilm: malformed token batch\n"); return 1;
                    }
                    if (count > stride) stride = count;
                    for (uint32_t i = 0; i < count; ++i)
                        if (id_values[b * MAX_TOKENS + i] >= VOCAB) {
                            fprintf(stderr, "minilm: token ID outside vocabulary\n"); return 1;
                        }
                }
                for (uint32_t b = 1; b < batch; ++b) {
                    memmove(id_values + b * stride, id_values + b * MAX_TOKENS,
                            length_values[b] * sizeof(uint32_t));
                }
                n = batch * stride;
                for (uint32_t b = 0; b < batch; ++b) {
                    for (uint32_t i = length_values[b]; i < stride; ++i)
                        id_values[b * stride + i] = 0;
                }
                uint32_t shape_stride = stride;
                Shape batch_shape = {n, 0, 0, 0, shape_stride, batch};
                for (uint32_t b = 0; b < batch; ++b) {
                    if (length_values[b] > stride) {
                        fprintf(stderr, "minilm: invalid batch stride\n"); return 1;
                    }
                }
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!command || !encoder) {
                    fprintf(stderr, "minilm: cannot create Metal command\n"); return 1;
                }
                [encoder setBuffer:ids offset:0 atIndex:0];
                [encoder setBuffer:weights offset:o.word atIndex:1];
                [encoder setBuffer:weights offset:o.position atIndex:2];
                [encoder setBuffer:weights offset:o.type atIndex:3];
                [encoder setBuffer:tmp offset:0 atIndex:4];
                [encoder setBytes:&n length:sizeof(n) atIndex:5];
                [encoder setBytes:&shape_stride length:sizeof(shape_stride) atIndex:6];
                dispatch(encoder, embed, (NSUInteger)n * H);
                norm(encoder, norm_state, tmp, tmp, weights, o.norm, o.norm_bias, x, n, 0);
                for (int i = 0; i < LAYERS; ++i) {
                    Layer p = o.layer[i];
                    dense(encoder, dense_state, x, weights, p.qw, p.qb, q, n, H, H);
                    dense(encoder, dense_state, x, weights, p.kw, p.kb, k, n, H, H);
                    dense(encoder, dense_state, x, weights, p.vw, p.vb, v, n, H, H);
                    [encoder setBuffer:q offset:0 atIndex:0];
                    [encoder setBuffer:k offset:0 atIndex:1];
                    [encoder setBuffer:v offset:0 atIndex:2];
                    [encoder setBuffer:tmp offset:0 atIndex:3];
                    [encoder setBuffer:lengths offset:0 atIndex:4];
                    [encoder setBytes:&batch_shape length:sizeof(batch_shape) atIndex:5];
                    dispatch(encoder, attention, (NSUInteger)n * 12);
                    dense(encoder, dense_state, tmp, weights, p.aw, p.ab, y, n, H, H);
                    norm(encoder, norm_state, y, x, weights, p.an, p.anb, tmp, n, 1);
                    dense(encoder, dense_state, tmp, weights, p.iw, p.ib, ff, n, H, F);
                    uint32_t count = n * F;
                    [encoder setBuffer:ff offset:0 atIndex:0];
                    [encoder setBytes:&count length:sizeof(count) atIndex:1];
                    dispatch(encoder, gelu, count);
                    dense(encoder, dense_state, ff, weights, p.ow, p.ob, y, n, F, H);
                    norm(encoder, norm_state, y, tmp, weights, p.on, p.onb, x, n, 1);
                }
                [encoder setBuffer:x offset:0 atIndex:0];
                [encoder setBuffer:pooled offset:0 atIndex:1];
                [encoder setBuffer:lengths offset:0 atIndex:2];
                [encoder setBytes:&batch_shape length:sizeof(batch_shape) atIndex:3];
                dispatch(encoder, pool, (NSUInteger)batch * H);
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "minilm: Metal execution failed: %s\n",
                            command.error ? command.error.localizedDescription.UTF8String : "unknown error");
                    return 1;
                }
                float *result = pooled.contents;
                for (uint32_t b = 0; b < batch; ++b) {
                    double length = 0;
                    for (int i = 0; i < H; ++i)
                        length += (double)result[b * H + i] * result[b * H + i];
                    if (!isfinite(length) || length <= 0) {
                        fprintf(stderr, "minilm: invalid embedding magnitude\n"); return 1;
                    }
                    length = sqrt(length);
                    for (int i = 0; i < H; ++i)
                        result[b * H + i] = (float)(result[b * H + i] / length);
                }
                if (write_exact(STDOUT_FILENO, result, batch * H * sizeof(float)) < 0) {
                    fprintf(stderr, "minilm: cannot write embedding\n"); return 1;
                }
            }
        }
    }
}
