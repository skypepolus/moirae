#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "moirae_paths.h"
#include "deepseek_v2_metal.h"
#include "deepseek_v2_config.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> command;
static id<MTLComputeCommandEncoder> encoder;
static id<MTLComputePipelineState> embed_q8, gemv_q8, moe_gate_up_q8, moe_down_q8;
static id<MTLComputePipelineState> embed_k, gemv_k, moe_gate_up_k, moe_down_k;
static id<MTLComputePipelineState> embed, gemv, rmsnorm, residual, swiglu, rope, cache_append, absorb, scores, softmax, latent_attention, value_project, route, moe_gate_up, moe_down, argmax;

static id<MTLComputePipelineState> batch_pso[DEEPSEEK_V2_BATCH_KERNELS];
static const char *const batch_names[DEEPSEEK_V2_BATCH_KERNELS] = {
    "deepseek_v2_embed_batched", "deepseek_v2_rmsnorm_batched", "deepseek_v2_yarn_rope_batched",
    "deepseek_v2_mla_cache_append_batched", "deepseek_v2_mla_absorb_batched",
    "deepseek_v2_mla_softmax_batched", "deepseek_v2_mla_latent_transpose",
    "deepseek_v2_mla_value_project_batched", "deepseek_v2_route_top6_batched",
    "deepseek_v2_moe_gather", "deepseek_v2_moe_scatter", "deepseek_v2_gemm_f16", "deepseek_v2_gemm_f32",
    "deepseek_v2_embed_batched_q8", "deepseek_v2_dequantize", "deepseek_v2_embed_batched_k", "deepseek_v2_dequantize_k",
};
static BOOL batched_available = NO;

static void start(void) {
    if (!command) command = [queue commandBuffer];
    if (!encoder) encoder = [command computeCommandEncoder];
}
static void dispatch(id<MTLComputePipelineState> pso, NSUInteger threads) {
    [encoder setComputePipelineState:pso];
    NSUInteger width = MIN((NSUInteger)256, pso.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}
static void dispatch_rows(id<MTLComputePipelineState> pso, NSUInteger rows) {
    [encoder setComputePipelineState:pso];
    NSUInteger width = MIN((NSUInteger)256, pso.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}
static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> function = [lib newFunctionWithName:name];
    if (!function) return nil;
    return [device newComputePipelineStateWithFunction:function error:&error];
}
int deepseek_v2_metal_init(const char *path) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) return -1;
    queue = [device newCommandQueue];
    NSError *error = nil;
    char resolved[PATH_MAX];
    NSString *base = [NSString stringWithUTF8String:moirae_resource_path(path, resolved, sizeof resolved)];
    id<MTLLibrary> lib = nil;
    /* The Metal 4 build of the same kernels adds the tensor GEMM used by batched prefill. */
    if ([device supportsFamily:(MTLGPUFamily)5002] && !getenv("MOIRAE_DEEPSEEK_V2_DISABLE_METAL4")) {
        NSString *metal4 = [[base stringByDeletingPathExtension] stringByAppendingString:@"_metal4.metallib"];
        lib = [device newLibraryWithURL:[NSURL fileURLWithPath:metal4] error:&error];
        if (lib) {
            batched_available = YES;
            for (int k = 0; k < DEEPSEEK_V2_BATCH_KERNELS; ++k) {
                batch_pso[k] = pipeline(lib, [NSString stringWithUTF8String:batch_names[k]]);
                if (!batch_pso[k]) batched_available = NO;
            }
        }
    }
    if (!lib) lib = [device newLibraryWithURL:[NSURL fileURLWithPath:base] error:&error];
    if (!lib) { NSLog(@"[DeepSeek-V2] Cannot load Metal library: %@", error); return -1; }
#define LOAD(x, name) if (!(x = pipeline(lib, @name))) { NSLog(@"[DeepSeek-V2] Missing Metal kernel %s", name); return -1; }
    LOAD(embed, "deepseek_v2_embed"); LOAD(embed_q8, "deepseek_v2_embed_q8"); LOAD(gemv_q8, "deepseek_v2_gemv_q8");
    LOAD(moe_gate_up_q8, "deepseek_v2_moe_gate_up_q8"); LOAD(moe_down_q8, "deepseek_v2_moe_down_q8");
    LOAD(embed_k, "deepseek_v2_embed_k"); LOAD(gemv_k, "deepseek_v2_gemv_k"); LOAD(moe_gate_up_k, "deepseek_v2_moe_gate_up_k"); LOAD(moe_down_k, "deepseek_v2_moe_down_k");
    LOAD(gemv, "deepseek_v2_gemv"); LOAD(rmsnorm, "deepseek_v2_rmsnorm");
    LOAD(residual, "deepseek_v2_residual"); LOAD(swiglu, "deepseek_v2_swiglu"); LOAD(rope, "deepseek_v2_yarn_rope");
    LOAD(cache_append, "deepseek_v2_mla_cache_append"); LOAD(absorb, "deepseek_v2_mla_absorb");
    LOAD(scores, "deepseek_v2_mla_scores"); LOAD(softmax, "deepseek_v2_mla_softmax");
    LOAD(latent_attention, "deepseek_v2_mla_latent_attention"); LOAD(value_project, "deepseek_v2_mla_value_project");
    LOAD(route, "deepseek_v2_route_top6"); LOAD(moe_gate_up, "deepseek_v2_moe_gate_up"); LOAD(moe_down, "deepseek_v2_moe_down"); LOAD(argmax, "deepseek_v2_argmax");
#undef LOAD
    NSLog(@"[DeepSeek-V2] Metal device: %@", device.name);
    return 0;
}
void *deepseek_v2_metal_bind(void *p, size_t n) { return (__bridge_retained void *)[device newBufferWithBytesNoCopy:p length:n options:MTLResourceStorageModeShared deallocator:nil]; }
static uint64_t reserved_total;
uint64_t deepseek_v2_metal_reserved_bytes(void) { return reserved_total; }
void *deepseek_v2_metal_allocate(size_t n) {
    id<MTLBuffer> buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (buffer) reserved_total += buffer.allocatedSize;
    return (__bridge_retained void *)buffer;
}
void *deepseek_v2_metal_contents(void *p) { return [(__bridge id<MTLBuffer>)p contents]; }
void deepseek_v2_metal_release(void *p) { if (p) CFRelease(p); }
int deepseek_v2_batched_available(void) { return batched_available; }
void deepseek_v2_batched(DeepseekV2BatchKernel kernel, const DeepseekV2Binding *bindings, uint32_t binding_count,
                         const DeepseekV2Batch *parameters, uint32_t grid_x, uint32_t grid_y) {
    start();
    id<MTLComputePipelineState> pso = batch_pso[kernel];
    for (uint32_t i = 0; i < binding_count; ++i)
        [encoder setBuffer:(__bridge id<MTLBuffer>)bindings[i].buffer offset:bindings[i].offset atIndex:i];
    [encoder setBytes:parameters length:sizeof(*parameters) atIndex:8];
    [encoder setComputePipelineState:pso];
    if (kernel == DEEPSEEK_V2_GEMM_F16 || kernel == DEEPSEEK_V2_GEMM_F32) {
        /* grid = (tokens, outputs); each threadgroup covers a 64 x 64 tile. */
        [encoder setThreadgroupMemoryLength:64 * 64 * sizeof(float) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((grid_x + 63) / 64, (grid_y + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (kernel == DEEPSEEK_V2_RMSNORM_BATCHED) {
        [encoder dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, pso.maxTotalThreadsPerThreadgroup), 1, 1)];
    } else {
        [encoder dispatchThreads:MTLSizeMake(grid_x, grid_y, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, pso.maxTotalThreadsPerThreadgroup), 1, 1)];
    }
}
void deepseek_v2_metal_wait(void) {
    if (encoder) { [encoder endEncoding]; encoder = nil; }
    if (command) {
        [command commit]; [command waitUntilCompleted];
        /* A failed buffer would otherwise produce garbage tokens silently. */
        if (command.status == MTLCommandBufferStatusError) {
            NSLog(@"[DeepSeek-V2] GPU command buffer failed: %@", command.error.localizedDescription);
            exit(1);
        }
        command = nil;
    }
}
/* The token ID is copied at encode time: prompt tokens are encoded before the GPU runs. */
void deepseek_v2_embed(void *o, void *w, uint64_t off, uint32_t token) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)w offset:off atIndex:1]; [encoder setBytes:&token length:4 atIndex:2]; dispatch(embed, DEEPSEEK_V2_HIDDEN); }
void deepseek_v2_embed_q8(void *o, void *w, uint64_t off, uint32_t token) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)w offset:off atIndex:1]; [encoder setBytes:&token length:4 atIndex:2]; dispatch(embed_q8, DEEPSEEK_V2_HIDDEN); }
void deepseek_v2_gemv(void *o, void *i, void *w, uint64_t off, uint32_t rows, uint32_t cols) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)i offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)w offset:off atIndex:2]; [encoder setBytes:&rows length:4 atIndex:3]; [encoder setBytes:&cols length:4 atIndex:4]; dispatch_rows(gemv, rows); }
void deepseek_v2_gemv_q8(void *o, void *i, void *w, uint64_t off, uint32_t rows, uint32_t cols) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)i offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)w offset:off atIndex:2]; [encoder setBytes:&rows length:4 atIndex:3]; [encoder setBytes:&cols length:4 atIndex:4]; dispatch_rows(gemv_q8, rows); }
void deepseek_v2_rmsnorm(void *o, void *i, void *w, uint64_t off, uint32_t n) { float eps=DEEPSEEK_V2_RMS_EPS; start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)i offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)w offset:off atIndex:2]; [encoder setBytes:&n length:4 atIndex:3]; [encoder setBytes:&eps length:4 atIndex:4]; dispatch_rows(rmsnorm, 1); }
void deepseek_v2_residual(void *a, void *b, uint32_t n) { start(); [encoder setBuffer:(__bridge id)a offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)b offset:0 atIndex:1]; [encoder setBytes:&n length:4 atIndex:2]; dispatch(residual,n); }
void deepseek_v2_swiglu(void *o, void *g, void *u, uint32_t n) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)g offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)u offset:0 atIndex:2]; [encoder setBytes:&n length:4 atIndex:3]; dispatch(swiglu,n); }
void deepseek_v2_rope(void *q_out, void *q, void *key_out, void *key, uint64_t p) {
    start(); [encoder setBuffer:(__bridge id)q_out offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id)q offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id)key_out offset:0 atIndex:2];
    [encoder setBuffer:(__bridge id)key offset:DEEPSEEK_V2_KV_LORA_RANK * sizeof(uint16_t) atIndex:3];
    [encoder setBytes:&p length:8 atIndex:4]; dispatch(rope, DEEPSEEK_V2_Q_HEADS * (DEEPSEEK_V2_QK_NOPE + DEEPSEEK_V2_QK_ROPE));
}
void deepseek_v2_cache_append(void *cache, void *latent, void *key, uint32_t layer, uint64_t token) { uint32_t context=DEEPSEEK_V2_CONTEXT; start(); [encoder setBuffer:(__bridge id)cache offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)latent offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)key offset:0 atIndex:2]; [encoder setBytes:&layer length:4 atIndex:3]; [encoder setBytes:&token length:8 atIndex:4]; [encoder setBytes:&context length:4 atIndex:5]; dispatch(cache_append,DEEPSEEK_V2_KV_CACHE_VALUES); }
void deepseek_v2_attention(void *o, void *latent_out, void *q, void *cache, void *b, void *q_abs, void *scores_out, uint64_t off, uint32_t layer, uint64_t count) {
    uint32_t context=DEEPSEEK_V2_CONTEXT; start();
    [encoder setBuffer:(__bridge id)q_abs offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)q offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)b offset:off atIndex:2]; dispatch(absorb, DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_KV_LORA_RANK);
    [encoder setBuffer:(__bridge id)scores_out offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)q_abs offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)q offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)cache offset:0 atIndex:3]; [encoder setBytes:&layer length:4 atIndex:4]; [encoder setBytes:&count length:8 atIndex:5]; [encoder setBytes:&context length:4 atIndex:6]; dispatch(scores, DEEPSEEK_V2_Q_HEADS * count);
    [encoder setBuffer:(__bridge id)scores_out offset:0 atIndex:0]; [encoder setBytes:&count length:8 atIndex:1]; [encoder setBytes:&context length:4 atIndex:2]; dispatch(softmax, DEEPSEEK_V2_Q_HEADS);
    [encoder setBuffer:(__bridge id)latent_out offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)scores_out offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)cache offset:0 atIndex:2]; [encoder setBytes:&layer length:4 atIndex:3]; [encoder setBytes:&count length:8 atIndex:4]; [encoder setBytes:&context length:4 atIndex:5]; dispatch(latent_attention, DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_KV_LORA_RANK);
    [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)latent_out offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)b offset:off atIndex:2]; dispatch(value_project, DEEPSEEK_V2_HIDDEN);
}
void deepseek_v2_route(void *logits, void *indices, void *weights) { start(); [encoder setBuffer:(__bridge id)logits offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)indices offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; dispatch(route,1); }
void deepseek_v2_moe(void *out, void *intermediate, void *in, void *weights, void *ids, void *route_weights, void *offsets, uint32_t layer) {
    start(); [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)in offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3]; [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:4]; [encoder setBytes:&layer length:4 atIndex:5]; dispatch(moe_gate_up, DEEPSEEK_V2_ACTIVE_EXPERTS * DEEPSEEK_V2_MOE_INTERMEDIATE);
    [encoder setBuffer:(__bridge id)out offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3]; [encoder setBuffer:(__bridge id)route_weights offset:0 atIndex:4]; [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:5]; [encoder setBytes:&layer length:4 atIndex:6]; dispatch_rows(moe_down, DEEPSEEK_V2_HIDDEN);
}
void deepseek_v2_moe_q8(void *out, void *intermediate, void *in, void *weights, void *ids, void *route_weights, void *offsets, uint32_t layer) {
    start(); [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)in offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3]; [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:4]; [encoder setBytes:&layer length:4 atIndex:5]; dispatch(moe_gate_up_q8, DEEPSEEK_V2_ACTIVE_EXPERTS * DEEPSEEK_V2_MOE_INTERMEDIATE);
    [encoder setBuffer:(__bridge id)out offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:1]; [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3]; [encoder setBuffer:(__bridge id)route_weights offset:0 atIndex:4]; [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:5]; [encoder setBytes:&layer length:4 atIndex:6]; dispatch_rows(moe_down_q8, DEEPSEEK_V2_HIDDEN);
}
void deepseek_v2_argmax(void *o, void *l, uint32_t n) { start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)l offset:0 atIndex:1]; [encoder setBytes:&n length:4 atIndex:2]; dispatch_rows(argmax,1); }

void deepseek_v2_embed_k(void *o, void *w, uint64_t off, uint32_t token, uint32_t type) {
    start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)w offset:off atIndex:1];
    [encoder setBytes:&token length:4 atIndex:2]; [encoder setBytes:&type length:4 atIndex:3]; dispatch(embed_k, DEEPSEEK_V2_HIDDEN);
}
void deepseek_v2_gemv_k(void *o, void *i, void *w, uint64_t off, uint32_t rows, uint32_t cols, uint32_t type) {
    start(); [encoder setBuffer:(__bridge id)o offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)i offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id)w offset:off atIndex:2]; [encoder setBytes:&rows length:4 atIndex:3];
    [encoder setBytes:&cols length:4 atIndex:4]; [encoder setBytes:&type length:4 atIndex:5]; dispatch_rows(gemv_k, rows);
}
void deepseek_v2_moe_k(void *out, void *intermediate, void *in, void *weights, void *ids, void *route_weights, void *offsets,
               uint32_t layer, uint32_t in_type, uint32_t down_type) {
    start(); [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)in offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3];
    [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:4]; [encoder setBytes:&layer length:4 atIndex:5];
    [encoder setBytes:&in_type length:4 atIndex:6]; dispatch(moe_gate_up_k, DEEPSEEK_V2_ACTIVE_EXPERTS * DEEPSEEK_V2_MOE_INTERMEDIATE);
    [encoder setBuffer:(__bridge id)out offset:0 atIndex:0]; [encoder setBuffer:(__bridge id)intermediate offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id)weights offset:0 atIndex:2]; [encoder setBuffer:(__bridge id)ids offset:0 atIndex:3];
    [encoder setBuffer:(__bridge id)route_weights offset:0 atIndex:4]; [encoder setBuffer:(__bridge id)offsets offset:0 atIndex:5];
    [encoder setBytes:&layer length:4 atIndex:6]; [encoder setBytes:&down_type length:4 atIndex:7]; dispatch_rows(moe_down_k, DEEPSEEK_V2_HIDDEN);
}
