#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> command_queue = nil;
static id<MTLCommandBuffer> active_cmd_buf = nil;
static id<MTLComputeCommandEncoder> active_encoder = nil;

// Forward-declare ensure_encoder to prevent implicit declaration errors
static void ensure_encoder(void);

// Pipeline States (Single Token)
static id<MTLComputePipelineState> pso_embed_q8 = nil;
static id<MTLComputePipelineState> pso_embed_f16 = nil;
static id<MTLComputePipelineState> pso_rmsnorm = nil;
static id<MTLComputePipelineState> pso_rope = nil;
static id<MTLComputePipelineState> pso_kv_append = nil;
static id<MTLComputePipelineState> pso_gqa_decode = nil;
static id<MTLComputePipelineState> pso_gemv_q8 = nil;
static id<MTLComputePipelineState> pso_gemv_f16 = nil;
static id<MTLComputePipelineState> pso_swiglu = nil;
static id<MTLComputePipelineState> pso_residual_add = nil;
static id<MTLComputePipelineState> pso_argmax = nil;
static id<MTLComputePipelineState> pso_bias_add_f32 = nil;
static id<MTLComputePipelineState> pso_bias_add_f16 = nil;
static id<MTLComputePipelineState> pso_fused_res_rmsnorm = nil;

// Pipeline States (Batched Pre-fill)
static id<MTLComputePipelineState> pso_embed_batched_q8 = nil;
static id<MTLComputePipelineState> pso_embed_batched_f16 = nil;
static id<MTLComputePipelineState> pso_gemm_f16_batched = nil;
static id<MTLComputePipelineState> pso_gemm_q8_batched = nil;
static id<MTLComputePipelineState> pso_rmsnorm_batched = nil;
static id<MTLComputePipelineState> pso_rope_batched = nil;
static id<MTLComputePipelineState> pso_kv_append_batched = nil;
static id<MTLComputePipelineState> pso_causal_gqa_batched = nil;
static id<MTLComputePipelineState> pso_fused_res_rmsnorm_batched = nil;

static void ensure_encoder(void) {
    if (!active_cmd_buf) {
        active_cmd_buf = [command_queue commandBuffer];
    }
    if (!active_encoder) {
        active_encoder = [active_cmd_buf computeCommandEncoder];
    }
}

void metal_barrier(void) {
    if (active_encoder) {
        [active_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

int metal_init(void) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"[Metal Bridge] Failed to find a default Metal device.");
        return -1;
    }
    command_queue = [device newCommandQueue];
    NSLog(@"[Metal Bridge] Initialized device: %@", device.name);
    return 0;
}

int metal_build_pipelines(const char* metallib_path) {
    if (!device) return -1;

    NSError* error = nil;
    NSString* path = [NSString stringWithUTF8String:metallib_path];
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!lib) {
        NSLog(@"[Metal Bridge] Failed to load metallib at %s: %@", metallib_path, error.localizedDescription);
        return -1;
    }

    // Single-token pipelines
    pso_embed_q8          = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_embed_q8_0"] error:&error];
    pso_embed_f16         = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_embed_f16"] error:&error];
    pso_rmsnorm           = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_rmsnorm"] error:&error];
    pso_rope              = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_rope"] error:&error];
    pso_kv_append         = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_kv_cache_append"] error:&error];
    pso_gqa_decode        = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_linear_gqa_decode"] error:&error];
    pso_gemv_q8           = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_gemv_q8_0"] error:&error];
    pso_gemv_f16          = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_gemv_f16"] error:&error];
    pso_swiglu            = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_swiglu"] error:&error];
    pso_residual_add      = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_residual_add"] error:&error];
    pso_argmax            = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_argmax"] error:&error];
    pso_bias_add_f32      = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_bias_add_f32"] error:&error];
    pso_bias_add_f16      = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_bias_add_f16"] error:&error];
    pso_fused_res_rmsnorm = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_fused_residual_rmsnorm"] error:&error];

    // Batched pre-fill pipelines
    pso_embed_batched_q8          = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_embed_q8_0_batched"] error:&error];
    pso_embed_batched_f16         = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_embed_f16_batched"] error:&error];
    pso_gemm_f16_batched          = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_gemm_f16_batched"] error:&error];
    pso_gemm_q8_batched           = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_gemm_q8_0_batched"] error:&error];
    pso_rmsnorm_batched           = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_rmsnorm_batched"] error:&error];
    pso_rope_batched              = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_rope_batched"] error:&error];
    pso_kv_append_batched         = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_kv_cache_append_batched"] error:&error];
    pso_causal_gqa_batched        = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_causal_gqa_batched"] error:&error];
    pso_fused_res_rmsnorm_batched = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qwen_fused_residual_rmsnorm_batched"] error:&error];

    if (!pso_rmsnorm || !pso_rope || !pso_kv_append || !pso_gqa_decode || 
        !pso_gemv_q8 || !pso_gemv_f16 || !pso_swiglu || !pso_residual_add || !pso_argmax ||
        !pso_gemm_f16_batched || !pso_gemm_q8_batched || !pso_rmsnorm_batched ||
        !pso_rope_batched || !pso_kv_append_batched || !pso_causal_gqa_batched ||
        !pso_fused_res_rmsnorm_batched) {
        NSLog(@"[Metal Bridge] Pipeline compilation failed: %@", error.localizedDescription);
        return -1;
    }

    return 0;
}

// ==============================================================================
// Batched Dispatch Functions
// ==============================================================================

void metal_dispatch_embed_batched(
    void* dst_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    void* prompt_ids_buf, 
    uint32_t prompt_tokens, 
    uint32_t dim, 
    uint32_t ggml_type
) {
    ensure_encoder();
    id<MTLComputePipelineState> pso = (ggml_type == 8) ? pso_embed_batched_q8 : pso_embed_batched_f16;
    [active_encoder setComputePipelineState:pso];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)prompt_ids_buf offset:0 atIndex:2];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&prompt_tokens length:sizeof(uint32_t) atIndex:4];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((dim + 255) / 256 * 256, prompt_tokens, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_rmsnorm_batched(
    void* out_buf, 
    void* in_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    float eps, 
    uint32_t dim, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rmsnorm_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:2];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:3];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:5];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize tg_count = MTLSizeMake(M, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_fused_residual_rmsnorm_batched(
    void* residual, 
    void* out_norm, 
    void* in_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    float eps, 
    uint32_t dim, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_fused_res_rmsnorm_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)residual offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_norm offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:3];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:4];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:6];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize tg_count = MTLSizeMake(M, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_rope_batched(
    void* q_buf, 
    void* k_buf, 
    uint32_t pos, 
    uint32_t H_q, 
    uint32_t H_kv, 
    float theta_base, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rope_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBytes:&pos length:sizeof(uint32_t) atIndex:2];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&theta_base length:sizeof(float) atIndex:5];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:6];

    MTLSize tg = MTLSizeMake(1, 64, 1);
    MTLSize grid = MTLSizeMake(H_q, 64, M);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_kv_append_batched(
    void* kv_pool, 
    void* k_buf, 
    void* v_buf, 
    uint32_t layer_idx, 
    uint32_t seq_pos, 
    uint32_t max_seq_len, 
    uint32_t H_kv, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_kv_append_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)kv_pool offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)v_buf offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_pos length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:7];

    MTLSize tg = MTLSizeMake(1, 128, 1);
    MTLSize grid = MTLSizeMake(H_kv, 128, M);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_causal_gqa_batched(
    void* attn_out, 
    void* q_heads, 
    void* kv_pool, 
    uint32_t layer_idx, 
    uint32_t seq_len, 
    uint32_t max_seq_len, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_causal_gqa_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)attn_out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_heads offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)kv_pool offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:6];
    [active_encoder setThreadgroupMemoryLength:8 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake(40, M, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_gemm_batched(
    void* C,
    void* A,
    void* weights_metal_buf,
    uint64_t w_offset,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t bias_offset,
    uint32_t has_bias,
    uint32_t ggml_type
) {
    ensure_encoder();
    id<MTLComputePipelineState> pso = (ggml_type == 8) ? pso_gemm_q8_batched : pso_gemm_f16_batched;
    [active_encoder setComputePipelineState:pso];

    [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)A offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:2];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:5];

    if (has_bias) {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:bias_offset atIndex:6];
    } else {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:6];
    }
    [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:7];

    MTLSize tg = MTLSizeMake(32, 1, 1);
    MTLSize tg_count = MTLSizeMake((N + 7) / 8, (M + 7) / 8, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void* metal_bind_buffer_no_copy(void* host_ptr, size_t length) {
    if (!device) return NULL;
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:host_ptr
                                                     length:length
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    return (__bridge_retained void*)buffer;
}

void* metal_allocate_buffer(size_t length) {
    if (!device) return NULL;
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    return (__bridge_retained void*)buffer;
}

void* metal_buffer_contents(void* buffer) {
    if (!buffer) return NULL;
    return [(__bridge id<MTLBuffer>)buffer contents];
}

void metal_dispatch_embed(
    void* dst_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    void* token_id_buf, 
    uint32_t dim, 
    uint32_t ggml_type
) {
    ensure_encoder();
    id<MTLComputePipelineState> pso = (ggml_type == 8) ? pso_embed_q8 : pso_embed_f16;
    [active_encoder setComputePipelineState:pso];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:1];

	// Bind out_token_id buffer by reference directly to [[buffer(2)]]
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)token_id_buf offset:0 atIndex:2];

    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((dim + 255) / 256 * 256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_rmsnorm(void* out_buf, void* in_buf, void* weights_metal_buf, uint64_t w_offset, float eps, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rmsnorm];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:2];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:3];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:4];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake(256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_rope(void* q_buf, void* k_buf, uint32_t pos, uint32_t H_q, uint32_t H_kv, float theta_base) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rope];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBytes:&pos length:sizeof(uint32_t) atIndex:2];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&theta_base length:sizeof(float) atIndex:5];

    MTLSize tg = MTLSizeMake(1, 64, 1);
    MTLSize grid = MTLSizeMake(H_q, 64, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_kv_append(void* kv_pool, void* k_buf, void* v_buf, uint32_t layer_idx, uint32_t seq_pos, uint32_t max_seq_len, uint32_t H_kv) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_kv_append];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)kv_pool offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)v_buf offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_pos length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:6];

    MTLSize tg = MTLSizeMake(1, 128, 1);
    MTLSize grid = MTLSizeMake(H_kv, 128, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_linear_gqa(void* attn_out, void* q_heads, void* kv_pool, uint32_t layer_idx, uint32_t seq_len, uint32_t max_seq_len) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_gqa_decode];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)attn_out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_heads offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)kv_pool offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder setThreadgroupMemoryLength:8 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake(40, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_gemv(void* y, void* x, void* W, uint32_t K, uint32_t N) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_gemv_q8];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)W offset:0 atIndex:2];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake((N + 3) / 4, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

// Update dispatch routine:
void metal_dispatch_gemv_offset(
    void* y, 
    void* x, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    uint32_t K, 
    uint32_t N,
    uint64_t bias_offset,
    uint32_t has_bias,
    uint32_t ggml_type
) {
    ensure_encoder();
    id<MTLComputePipelineState> pso = (ggml_type == 8) ? pso_gemv_q8 : pso_gemv_f16;
    [active_encoder setComputePipelineState:pso];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:2];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
    
    if (has_bias) {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:bias_offset atIndex:5];
    } else {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:5];
    }
    [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:6];

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake((N + 3) / 4, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_swiglu(void* out, void* gate, void* up, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_swiglu];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:2];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((dim + 255) / 256 * 256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_residual_add(void* a, void* b, uint32_t dim) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_residual_add];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)b offset:0 atIndex:1];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:2];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((dim + 255) / 256 * 256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_argmax(void* out_token, void* logits, uint32_t vocab_size) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_argmax];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_token offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)logits offset:0 atIndex:1];
    [active_encoder setBytes:&vocab_size length:sizeof(uint32_t) atIndex:2];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(uint32_t) atIndex:1];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize tg_count = MTLSizeMake(1, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_bias_add(void* x, void* weights_metal_buf, uint64_t b_offset, uint32_t dim, uint32_t ggml_type) {
    ensure_encoder();
    id<MTLComputePipelineState> pso = (ggml_type == 0) ? pso_bias_add_f32 : pso_bias_add_f16;
    [active_encoder setComputePipelineState:pso];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:b_offset atIndex:1];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:2];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((dim + 255) / 256 * 256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_fused_residual_rmsnorm(
    void* residual, 
    void* out_norm, 
    void* in_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    float eps, 
    uint32_t dim
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_fused_res_rmsnorm];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)residual offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)out_norm offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)in_buf offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:3];
    [active_encoder setBytes:&eps length:sizeof(float) atIndex:4];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:5];
    [active_encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];

    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake(256, 1, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_commit_and_wait(void) {
    if (active_encoder) {
        [active_encoder endEncoding];
        active_encoder = nil;
    }
    if (active_cmd_buf) {
        [active_cmd_buf commit];
        [active_cmd_buf waitUntilCompleted];
        active_cmd_buf = nil;
    }
}
