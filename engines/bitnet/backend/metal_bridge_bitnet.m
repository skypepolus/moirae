#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "moirae_paths.h"
#include "bitnet_metal.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> command;
static id<MTLComputeCommandEncoder> encoder;
static id<MTLComputePipelineState> pso[BN_KERNELS];

/* Threads per threadgroup for kernels that reduce across a threadgroup;
 * 0 marks a kernel dispatched as independent threads. */
static const struct { const char *name; uint32_t group_width; } kernels[BN_KERNELS] = {
    [BN_K_EMBED] = {"bn_embed", 0}, [BN_K_RMSNORM] = {"bn_rmsnorm", 256}, [BN_K_QUANTIZE] = {"bn_quantize", 256},
    [BN_K_GEMV_TERNARY] = {"bn_gemv_ternary", 32}, [BN_K_GEMV_F16] = {"bn_gemv_f16", 256},
    [BN_K_ADD] = {"bn_add", 0}, [BN_K_ACTIVATION] = {"bn_activation", 0},
    [BN_K_ROPE] = {"bn_rope", 0}, [BN_K_KV_APPEND] = {"bn_kv_append", 0},
    [BN_K_ATTENTION_SCORES] = {"bn_attention_scores", 0}, [BN_K_ATTENTION_SOFTMAX] = {"bn_attention_softmax", 32},
    [BN_K_ATTENTION_VALUES] = {"bn_attention_values", 32}, [BN_K_ARGMAX] = {"bn_argmax", 256},
};

int bn_metal_init(const char *path) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) return -1;
    queue = [device newCommandQueue];
    NSError *error = nil;
    char resolved[PATH_MAX];
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:moirae_resource_path(path, resolved, sizeof resolved)]]
                                             error:&error];
    if (!lib) { NSLog(@"[BitNet] Cannot load Metal library: %@", error); return -1; }
    for (int k = 0; k < BN_KERNELS; ++k) {
        id<MTLFunction> function = [lib newFunctionWithName:[NSString stringWithUTF8String:kernels[k].name]];
        pso[k] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pso[k] || (kernels[k].group_width && pso[k].maxTotalThreadsPerThreadgroup < kernels[k].group_width)) {
            NSLog(@"[BitNet] Missing or unusable Metal kernel %s", kernels[k].name);
            return -1;
        }
    }
    NSLog(@"[BitNet] Metal device: %@", device.name);
    return 0;
}

void *bn_metal_bind(void *p, size_t n) {
    return (__bridge_retained void *)[device newBufferWithBytesNoCopy:p length:n
                                                              options:MTLResourceStorageModeShared deallocator:nil];
}
static uint64_t reserved_total;
uint64_t bn_metal_reserved_bytes(void) { return reserved_total; }
void *bn_metal_allocate(size_t n) {
    id<MTLBuffer> buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (buffer) reserved_total += buffer.allocatedSize;
    return (__bridge_retained void *)buffer;
}
void *bn_metal_contents(void *p) { return [(__bridge id<MTLBuffer>)p contents]; }

void bn_metal_wait(void) {
    if (encoder) { [encoder endEncoding]; encoder = nil; }
    if (command) {
        [command commit]; [command waitUntilCompleted];
        if (command.status == MTLCommandBufferStatusError) {
            NSLog(@"[BitNet] GPU command buffer failed: %@", command.error.localizedDescription);
            exit(1);
        }
        command = nil;
    }
}

void bn_run(BnKernel kernel, const BnBinding *bindings, uint32_t binding_count,
            const BnParams *parameters, uint64_t x, uint64_t y) {
    if (!command) command = [queue commandBuffer];
    if (!encoder) encoder = [command computeCommandEncoder];
    for (uint32_t i = 0; i < binding_count; ++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)bindings[i].buffer offset:bindings[i].offset atIndex:i];
    /* Copied at encode time, so callers may reuse the structure. */
    [encoder setBytes:parameters length:sizeof(*parameters) atIndex:8];
    [encoder setComputePipelineState:pso[kernel]];
    uint32_t width = kernels[kernel].group_width;
    if (width)
        [encoder dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    else
        [encoder dispatchThreads:MTLSizeMake(x, y, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, pso[kernel].maxTotalThreadsPerThreadgroup), 1, 1)];
}
