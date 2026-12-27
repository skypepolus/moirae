#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "moirae_paths.h"
#include "granite_h_config.h"
#include "granite_h_metal.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> command;
static id<MTLComputeCommandEncoder> encoder;
static id<MTLComputePipelineState> pso[GH_KERNELS];

/* Threads per threadgroup for kernels that reduce across a threadgroup;
 * 0 marks a kernel dispatched as independent threads. */
static const struct { const char *name; uint32_t group_width; } kernels[GH_KERNELS] = {
    [GH_EMBED] = {"gh_embed", 0}, [GH_GEMV] = {"gh_gemv", 256}, [GH_RMSNORM] = {"gh_rmsnorm", 256},
    [GH_AXPY] = {"gh_axpy", 0}, [GH_SCALE] = {"gh_scale", 0}, [GH_SWIGLU_SPLIT] = {"gh_swiglu_split", 0},
    [GH_MAMBA_CONV] = {"gh_mamba_conv", 0}, [GH_MAMBA_SSM] = {"gh_mamba_ssm", 32},
    [GH_MAMBA_NORM] = {"gh_mamba_norm", 256},
    [GH_KV_APPEND] = {"gh_kv_append", 0}, [GH_ATTENTION_SCORES] = {"gh_attention_scores", 0},
    [GH_ATTENTION_SOFTMAX] = {"gh_attention_softmax", 32}, [GH_ATTENTION_VALUES] = {"gh_attention_values", 32},
    [GH_ROUTE] = {"gh_route", 0}, [GH_MOE_IN] = {"gh_moe_in", 0}, [GH_MOE_OUT] = {"gh_moe_out", 256},
    [GH_ARGMAX] = {"gh_argmax", 256}, [GH_CONCAT] = {"gh_concat", 0}, [GH_ROPE] = {"gh_rope", 0},
    [GH_TO_HALF] = {"gh_to_half", 0}, [GH_MAMBA1_NORMS] = {"gh_mamba1_norms", 0},
    [GH_MAMBA1_DT] = {"gh_mamba1_dt", 0}, [GH_MAMBA1_SSM] = {"gh_mamba1_ssm", 0},
    [GH_EMBED_Q8] = {"gh_embed_q8", 0}, [GH_GEMV_Q8] = {"gh_gemv_q8", 256},
    [GH_MOE_IN_Q8] = {"gh_moe_in_q8", 0}, [GH_MOE_OUT_Q8] = {"gh_moe_out_q8", 256},
    [GH_EMBED_K] = {"gh_embed_k", 0}, [GH_GEMV_K] = {"gh_gemv_k", 256},
    [GH_MOE_IN_K] = {"gh_moe_in_k", 0}, [GH_MOE_OUT_K] = {"gh_moe_out_k", 256},
    [GH_EMBED_BATCHED] = {"gh_embed_batched", 0}, [GH_RMSNORM_BATCHED] = {"gh_rmsnorm_batched", 256},
    [GH_SWIGLU_SPLIT_BATCHED] = {"gh_swiglu_split_batched", 0},
    [GH_MAMBA_CONV_BATCHED] = {"gh_mamba_conv_batched", 0}, [GH_MAMBA_CONV_STATE] = {"gh_mamba_conv_state", 0},
    [GH_MAMBA_DT] = {"gh_mamba_dt", 0}, [GH_MAMBA_SSM_BATCHED] = {"gh_mamba_ssm_batched", 32},
    [GH_MAMBA_NORM_BATCHED] = {"gh_mamba_norm_batched", 256},
    [GH_KV_APPEND_BATCHED] = {"gh_kv_append_batched", 0}, [GH_ATTENTION_BATCHED] = {"gh_attention_batched", 32},
    [GH_ROUTE_BATCHED] = {"gh_route_batched", 0}, [GH_MOE_GATHER] = {"gh_moe_gather", 0},
    [GH_MOE_SCATTER] = {"gh_moe_scatter", 0}, [GH_GEMM] = {"gh_gemm", 128},
    [GH_EMBED_BATCHED_Q8] = {"gh_embed_batched_q8", 0}, [GH_DEQUANTIZE] = {"gh_dequantize", 0},
    [GH_EMBED_BATCHED_K] = {"gh_embed_batched_k", 0}, [GH_DEQUANTIZE_K] = {"gh_dequantize_k", 0},
};
static BOOL batched_available = NO;

static BOOL load_kernels(id<MTLLibrary> lib, int first, int last) {
    NSError *error = nil;
    for (int k = first; k < last; ++k) {
        id<MTLFunction> function = [lib newFunctionWithName:[NSString stringWithUTF8String:kernels[k].name]];
        pso[k] = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pso[k] || (kernels[k].group_width && pso[k].maxTotalThreadsPerThreadgroup < kernels[k].group_width)) {
            NSLog(@GH_TAG " Missing or unusable Metal kernel %s", kernels[k].name);
            return NO;
        }
    }
    return YES;
}

int gh_metal_init(const char *path) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) return -1;
    queue = [device newCommandQueue];
    NSError *error = nil;
    char resolved[PATH_MAX];
    NSString *base = [NSString stringWithUTF8String:moirae_resource_path(path, resolved, sizeof resolved)];
    id<MTLLibrary> lib = nil;
    /* The Metal 4 build of the same kernels adds the tensor GEMM used by batched prefill. */
    if ([device supportsFamily:(MTLGPUFamily)5002] && !getenv("MOIRAE_GRANITE_H_DISABLE_METAL4")) {
        NSString *metal4 = [[base stringByDeletingPathExtension] stringByAppendingString:@"_metal4.metallib"];
        lib = [device newLibraryWithURL:[NSURL fileURLWithPath:metal4] error:&error];
        if (lib) batched_available = load_kernels(lib, GH_FIRST_BATCHED, GH_KERNELS);
    }
    if (!lib) lib = [device newLibraryWithURL:[NSURL fileURLWithPath:base] error:&error];
    if (!lib) { NSLog(@GH_TAG " Cannot load Metal library: %@", error); return -1; }
    if (!load_kernels(lib, 0, GH_FIRST_BATCHED)) return -1;
    NSLog(@GH_TAG " Metal device: %@", device.name);
    return 0;
}

int gh_batched_available(void) { return batched_available; }
void gh_metal_release(void *p) { if (p) CFRelease(p); }

void *gh_metal_bind(void *p, size_t n) {
    return (__bridge_retained void *)[device newBufferWithBytesNoCopy:p length:n
                                                              options:MTLResourceStorageModeShared deallocator:nil];
}
static uint64_t reserved_total;
uint64_t gh_metal_reserved_bytes(void) { return reserved_total; }
void *gh_metal_allocate(size_t n) {
    id<MTLBuffer> buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (buffer) reserved_total += buffer.allocatedSize;
    return (__bridge_retained void *)buffer;
}
void *gh_metal_contents(void *p) { return [(__bridge id<MTLBuffer>)p contents]; }

void gh_metal_wait(void) {
    if (encoder) { [encoder endEncoding]; encoder = nil; }
    if (command) {
        [command commit]; [command waitUntilCompleted];
        /* A failed buffer would otherwise produce garbage tokens silently. */
        if (command.status == MTLCommandBufferStatusError) {
            NSLog(@GH_TAG " GPU command buffer failed: %@", command.error.localizedDescription);
            exit(1);
        }
        command = nil;
    }
}

void gh_run2(GhKernel kernel, const GhBinding *bindings, uint32_t binding_count,
             const GhParams *parameters, uint64_t x, uint64_t y) {
    if (!command) command = [queue commandBuffer];
    if (!encoder) encoder = [command computeCommandEncoder];
    for (uint32_t i = 0; i < binding_count; ++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)bindings[i].buffer offset:bindings[i].offset atIndex:i];
    /* Copied at encode time, so callers may reuse the structure. */
    [encoder setBytes:parameters length:sizeof(*parameters) atIndex:8];
    [encoder setComputePipelineState:pso[kernel]];
    uint32_t width = kernels[kernel].group_width;
    if (kernel == GH_GEMM) {
        /* Each threadgroup covers a 64 x 64 tile of (tokens, outputs). */
        [encoder setThreadgroupMemoryLength:64 * 64 * sizeof(float) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((x + 63) / 64, (y + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    } else if (width) {
        [encoder dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    } else {
        [encoder dispatchThreads:MTLSizeMake(x, y, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, pso[kernel].maxTotalThreadsPerThreadgroup), 1, 1)];
    }
}
