/* Gemma 4 31B Q8_0 Metal bridge (Step 2b).
 *
 * Self-contained and Q8_0-only (the legacy simdgroup GEMM path of the
 * generic Qwen/Granite kernels; no Metal 4 tensor API). All dispatch
 * functions share one command buffer/encoder, finished by
 * gemma4_metal_commit_and_wait(). Weight tensors are read through a
 * single no-copy MTLBuffer bound to the mmap'd AOT file, addressed by
 * byte offset. Norm weights and layer scalars are FP32 in the AOT and
 * are also read through the same buffer.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "gemma4_config.h"
#include "gemma4_precision.h"
#include "moirae_paths.h"

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> command_queue = nil;
static id<MTLCommandBuffer> active_cmd_buf = nil;
static id<MTLComputeCommandEncoder> active_encoder = nil;

static id<MTLComputePipelineState> pso_embed_batched = nil;
static id<MTLComputePipelineState> pso_gemm_batched = nil;
static id<MTLComputePipelineState> pso_rmsnorm_batched = nil;
static id<MTLComputePipelineState> pso_head_norm_batched = nil;
static id<MTLComputePipelineState> pso_rope_batched = nil;
static id<MTLComputePipelineState> pso_kv_append_batched = nil;
static id<MTLComputePipelineState> pso_causal_gqa_batched = nil;
static id<MTLComputePipelineState> pso_mlp_act = nil;
static id<MTLComputePipelineState> pso_residual_add_batched = nil;
static id<MTLComputePipelineState> pso_layer_scale = nil;
static id<MTLComputePipelineState> pso_softcap = nil;
static id<MTLComputePipelineState> pso_argmax = nil;

static void ensure_encoder(void) {
    if (!active_cmd_buf) active_cmd_buf = [command_queue commandBuffer];
    if (!active_encoder) active_encoder = [active_cmd_buf computeCommandEncoder];
}

static id<MTLCommandBuffer> finish_active_command_buffer(void) {
    if (active_encoder) {
        [active_encoder endEncoding];
        active_encoder = nil;
    }
    id<MTLCommandBuffer> command_buffer = active_cmd_buf;
    active_cmd_buf = nil;
    return command_buffer;
}

void gemma4_metal_barrier(void) {
    if (active_encoder) {
        [active_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

int gemma4_metal_init(void) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"[Gemma4 Metal] Failed to find a default Metal device.");
        return -1;
    }
    command_queue = [device newCommandQueue];
    NSLog(@"[Gemma4 Metal] Initialized device: %@", device.name);
    return 0;
}

static id<MTLComputePipelineState> load_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                 NSString *kernelName) {
    id<MTLFunction> fn = [lib newFunctionWithName:kernelName];
    if (!fn) {
        NSLog(@"[Gemma4 Metal] Missing kernel function '%@' in metallib.", kernelName);
        exit(1);
    }
    NSError *pError = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pError];
    if (!pso) {
        NSLog(@"[Gemma4 Metal] Failed to create pipeline for '%@': %@", kernelName,
              pError.localizedDescription);
        exit(1);
    }
    return pso;
}

int gemma4_metal_build_pipelines(const char *metallib_path) {
    if (!device) return -1;
    char resolved[PATH_MAX];
    metallib_path = moirae_resource_path(metallib_path, resolved, sizeof resolved);
    NSString *path = [NSString stringWithUTF8String:metallib_path];
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!lib) {
        NSLog(@"[Gemma4 Metal] Failed to load metallib at %s: %@", metallib_path,
              error.localizedDescription);
        return -1;
    }
    pso_embed_batched = load_pipeline(device, lib, [NSString stringWithUTF8String:gemma4_embed_kernel_name]);
    pso_gemm_batched = load_pipeline(device, lib, [NSString stringWithUTF8String:gemma4_gemm_kernel_name]);
    pso_rmsnorm_batched = load_pipeline(device, lib, @"gemma4_rmsnorm_batched");
    pso_head_norm_batched = load_pipeline(device, lib, @"gemma4_head_norm_batched");
    pso_rope_batched = load_pipeline(device, lib, @"gemma4_rope_batched");
    pso_kv_append_batched = load_pipeline(device, lib, @"gemma4_kv_append_batched");
    pso_causal_gqa_batched = load_pipeline(device, lib, @"gemma4_causal_gqa_batched");
    pso_mlp_act = load_pipeline(device, lib, @"gemma4_mlp_act");
    pso_residual_add_batched = load_pipeline(device, lib, @"gemma4_residual_add_batched");
    pso_layer_scale = load_pipeline(device, lib, @"gemma4_layer_scale");
    pso_softcap = load_pipeline(device, lib, @"gemma4_softcap");
    pso_argmax = load_pipeline(device, lib, @"gemma4_argmax");
    return 0;
}

// ==============================================================================
// Buffer helpers
// ==============================================================================

void *gemma4_metal_bind_buffer_no_copy(void *host_ptr, size_t length) {
    if (!device) return NULL;
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:host_ptr
                                                     length:length
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    return (__bridge_retained void *)buffer;
}

void *gemma4_metal_allocate_buffer(size_t length) {
    if (!device) return NULL;
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!buffer) {
        NSLog(@"[Gemma4 Metal] Failed to allocate %lu bytes.", (unsigned long)length);
        return NULL;
    }
    return (__bridge_retained void *)buffer;
}

void *gemma4_metal_buffer_contents(void *buffer) {
    if (!buffer) return NULL;
    return [(__bridge id<MTLBuffer>)buffer contents];
}

void gemma4_metal_commit_and_wait(void) {
    id<MTLCommandBuffer> command_buffer = finish_active_command_buffer();
    if (command_buffer) {
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status == MTLCommandBufferStatusError) {
            NSLog(@"[Gemma4 Metal] GPU command buffer failed: %@",
                  command_buffer.error.localizedDescription);
            exit(1);
        }
    }
}

// ==============================================================================
// Dispatches. Buffers bind at indices 0.. in kernel order; constants follow.
// ==============================================================================

void gemma4_metal_dispatch_embed_batched(void *dst, void *weights, uint64_t w_offset,
                                         void *prompt_ids, uint32_t M, uint32_t dim,
                                         uint32_t type) {
    ensure_encoder();
    float embed_scale = GEMMA4_EMBED_SCALE;
    [active_encoder setComputePipelineState:pso_embed_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights offset:w_offset atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)prompt_ids offset:0 atIndex:2];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:4];
    if (gemma4_weight_uses_type_arg) {
        [active_encoder setBytes:&type length:sizeof(uint32_t) atIndex:5];
        [active_encoder setBytes:&embed_scale length:sizeof(float) atIndex:6];
    } else {
        [active_encoder setBytes:&embed_scale length:sizeof(float) atIndex:5];
    }
    [active_encoder dispatchThreads:MTLSizeMake(dim, M, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_gemm_batched(void *C, void *A, void *weights, uint64_t w_offset,
                                        uint32_t M, uint32_t N, uint32_t K, uint32_t type) {
    ensure_encoder();
    uint32_t has_bias = 0;
    [active_encoder setComputePipelineState:pso_gemm_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)A offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights offset:w_offset atIndex:2];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:6];
    [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:7];
    if (gemma4_weight_uses_type_arg) {
        [active_encoder setBytes:&type length:sizeof(uint32_t) atIndex:8];
    }
    [active_encoder dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1)
                   threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void gemma4_metal_dispatch_rmsnorm_batched(void *out, void *in, void *weights,
                                           uint64_t w_offset, float eps, uint32_t dim, uint32_t M) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rmsnorm_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights offset:w_offset atIndex:2];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:3];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:5];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [active_encoder dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_head_norm_batched(void *out, void *in, void *weights,
                                             uint64_t w_offset, float eps, uint32_t heads,
                                             uint32_t head_dim, uint32_t M, uint32_t has_weight) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_head_norm_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in offset:0 atIndex:1];
    /* Weightless norms still bind a buffer; pass the input buffer itself. */
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights offset:w_offset atIndex:2];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:3];
    [active_encoder setBytes:&heads length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&head_dim length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&has_weight length:sizeof(uint32_t) atIndex:7];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [active_encoder dispatchThreadgroups:MTLSizeMake(heads, M, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_rope_batched(void *q, void *k, uint64_t base_pos,
                                        uint32_t H_q, uint32_t H_kv, uint32_t head_dim,
                                        float theta, uint32_t rotated_pairs, uint32_t M) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rope_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
    [active_encoder setBytes:&base_pos length:sizeof(uint64_t) atIndex:2];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&head_dim length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&theta length:sizeof(float) atIndex:6];
    [active_encoder setBytes:&rotated_pairs length:sizeof(uint32_t) atIndex:7];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:8];
    [active_encoder dispatchThreads:MTLSizeMake(H_q, head_dim / 2, M)
              threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void gemma4_metal_dispatch_kv_append_batched(void *keys, void *values, void *k_in,
                                             void *v_in, uint64_t base_pos,
                                             uint32_t H_kv, uint32_t head_dim, uint32_t M) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_kv_append_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)keys offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)values offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_in offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)v_in offset:0 atIndex:3];
    [active_encoder setBytes:&base_pos length:sizeof(uint64_t) atIndex:4];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:7];
    [active_encoder dispatchThreads:MTLSizeMake(H_kv, head_dim, M)
              threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

void gemma4_metal_dispatch_causal_gqa_batched(void *attn_out, void *q_heads, void *keys,
                                              void *values, uint64_t base_pos,
                                              uint32_t H_q, uint32_t H_kv, uint32_t head_dim,
                                              uint32_t window, uint32_t M) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_causal_gqa_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)attn_out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_heads offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)keys offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)values offset:0 atIndex:3];
    [active_encoder setBytes:&base_pos length:sizeof(uint64_t) atIndex:4];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&head_dim length:sizeof(uint32_t) atIndex:7];
    [active_encoder setBytes:&window length:sizeof(uint32_t) atIndex:8];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:9];
    [active_encoder dispatchThreadgroups:MTLSizeMake(H_q, M, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void gemma4_metal_dispatch_mlp_act(void *out, void *gate, void *up, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_mlp_act];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:2];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [active_encoder dispatchThreads:MTLSizeMake(dim, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_residual_add_batched(void *a, void *b, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_residual_add_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)b offset:0 atIndex:1];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:2];
    [active_encoder dispatchThreads:MTLSizeMake(dim, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_layer_scale(void *a, float scalar, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_layer_scale];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [active_encoder setBytes:&scalar length:sizeof(float) atIndex:1];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:2];
    [active_encoder dispatchThreads:MTLSizeMake(dim, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_softcap(void *logits, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_softcap];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)logits offset:0 atIndex:0];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:1];
    [active_encoder dispatchThreads:MTLSizeMake(dim, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void gemma4_metal_dispatch_argmax(void *out_token, void *logits, uint32_t vocab_size) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_argmax];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_token offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)logits offset:0 atIndex:1];
    [active_encoder setBytes:&vocab_size length:sizeof(uint32_t) atIndex:2];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(uint32_t) atIndex:1];
    [active_encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}