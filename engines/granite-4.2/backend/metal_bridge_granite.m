#import <Foundation/Foundation.h>
#include "granite_config.h"
#import <Metal/Metal.h>
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
#import <dispatch/dispatch.h>
#include "qwen_cpu_q4_dequant.h"
#endif
#include "moirae_paths.h"
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"
#include "qwen_precision.h"

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> command_queue = nil;
static id<MTLCommandBuffer> active_cmd_buf = nil;
static id<MTLComputeCommandEncoder> active_encoder = nil;

// Forward-declare ensure_encoder to prevent implicit declaration errors
static void ensure_encoder(void);

// Pipeline States (Single Token)
static id<MTLComputePipelineState> pso_embed = nil;
static id<MTLComputePipelineState> pso_rmsnorm = nil;
static id<MTLComputePipelineState> pso_rope = nil;
static id<MTLComputePipelineState> pso_kv_append = nil;
static id<MTLComputePipelineState> pso_gqa_scores = nil;
static id<MTLComputePipelineState> pso_gqa_softmax = nil;
static id<MTLComputePipelineState> pso_gqa_values = nil;
static id<MTLBuffer> gqa_scores = nil;
/* Bytes of Metal buffers this bridge created; the engine reports it in its budget. */
static uint64_t reserved_total = 0;
static id<MTLComputePipelineState> pso_gemv = nil;
static id<MTLComputePipelineState> pso_swiglu = nil;
static id<MTLComputePipelineState> pso_residual_add = nil;
static id<MTLComputePipelineState> pso_argmax = nil;
static id<MTLComputePipelineState> pso_bias_add_f32 = nil;
static id<MTLComputePipelineState> pso_bias_add_f16 = nil;
static id<MTLComputePipelineState> pso_fused_res_rmsnorm = nil;

// Pipeline States (Batched Pre-fill)
static id<MTLComputePipelineState> pso_embed_batched = nil;
static id<MTLComputePipelineState> pso_gemm_batched = nil;
static id<MTLComputePipelineState> pso_gemm_batched_metal4 = nil;
static id<MTLComputePipelineState> pso_gemm_batched_metal4_direct = nil;
static id<MTLComputePipelineState> pso_gemm_q4_weight_stationary = nil;
static id<MTLComputePipelineState> pso_gemm_q8_weight_stationary = nil;
// Q4_K_M prefill: dequantize a matrix once to FP16 scratch, then multiply with the FP16 kernel.
static id<MTLComputePipelineState> pso_dequant_q4_f16 = nil;
static id<MTLComputePipelineState> pso_gemm_q4_f16 = nil;
static id<MTLComputePipelineState> pso_gemm_q4_f16_128x32 = nil;
static id<MTLComputePipelineState> pso_gemm_q4_f16_128x48 = nil;
static id<MTLComputePipelineState> pso_gemm_q4_f16_128x64 = nil;
static id<MTLBuffer> q4_f16_scratch = nil;
static id<MTLComputePipelineState> pso_rmsnorm_batched = nil;
static id<MTLComputePipelineState> pso_rope_batched = nil;
static id<MTLComputePipelineState> pso_kv_append_batched = nil;
static id<MTLComputePipelineState> pso_causal_gqa_batched = nil;
static id<MTLComputePipelineState> pso_causal_gqa_batched_metal4 = nil;
#if GRANITE_KIVI
/* Set when the cooperative tensor layout is the one granite_kivi_causal_gqa_batched accumulates in. */
static id<MTLComputePipelineState> pso_causal_gqa_kivi = nil;
#endif
static id<MTLComputePipelineState> pso_fused_res_rmsnorm_batched = nil;

static BOOL qwen_uses_q4_blocks(void) {
    return strcmp(qwen_weight_format, "q4_k") == 0 ||
           strcmp(qwen_weight_format, "q4_k_m") == 0;
}

static const char* qwen_q4_format_name(void) {
    return strcmp(qwen_weight_format, "q4_k") == 0 ? "Q4_K" : "Q4_K_M";
}

#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
static id<MTLComputePipelineState> pso_gemm_q4_predecoded_metal4 = nil;
static id<MTLBuffer> q4_predecoded_buffers[2] = { nil, nil };
static dispatch_semaphore_t q4_predecoded_available[2];
static uint32_t q4_predecoded_next_slot = 0;
static BOOL q4_cpu_weight_pipeline_active = NO;
static const NSUInteger q4_predecoded_buffer_size =
    (NSUInteger)27648 * 5120 * sizeof(uint16_t);
#endif

static void ensure_encoder(void) {
    if (!active_cmd_buf) {
        active_cmd_buf = [command_queue commandBuffer];
    }
    if (!active_encoder) {
        active_encoder = [active_cmd_buf computeCommandEncoder];
    }
}

/* The library the pipelines came from, kept for the kernels an engine adds (metal_dispatch_custom). */
static id<MTLLibrary> custom_library = nil;
static NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* custom_pipelines = nil;

static id<MTLCommandBuffer> finish_active_command_buffer(void) {
    if (active_encoder) {
        [active_encoder endEncoding];
        active_encoder = nil;
    }

    id<MTLCommandBuffer> command_buffer = active_cmd_buf;
    active_cmd_buf = nil;
    return command_buffer;
}

#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
static void commit_active_command_buffer(void) {
    id<MTLCommandBuffer> command_buffer = finish_active_command_buffer();
    if (command_buffer) {
        [command_buffer commit];
    }
}
#endif

void metal_barrier(void) {
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
    if (q4_cpu_weight_pipeline_active) {
        commit_active_command_buffer();
        return;
    }
#endif
    if (active_encoder) {
        [active_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void metal_enable_cpu_weight_pipeline(uint32_t prompt_tokens) {
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
    q4_cpu_weight_pipeline_active =
        prompt_tokens >= 64 &&
        strcmp(qwen_weight_format, "q4_k_m") == 0 &&
        pso_gemm_q4_predecoded_metal4 != nil;
    static BOOL logged_pipeline_availability = NO;
    if (!logged_pipeline_availability) {
        NSLog(@"[Metal Bridge] CPU-predecoded Q4 pipeline %@",
              q4_cpu_weight_pipeline_active ? @"enabled" :
              @"unavailable; using the standard Q4 path");
        logged_pipeline_availability = YES;
    }
#else
    (void)prompt_tokens;
#endif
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

static id<MTLComputePipelineState> load_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *kernelName) {
    id<MTLFunction> fn = [lib newFunctionWithName:kernelName];
    if (!fn) {
        NSLog(@"[Metal Bridge Error] Missing kernel function '%@' in metallib.", kernelName);
        exit(1);
    }
    NSError *pError = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pError];
    if (!pso) {
        NSLog(@"[Metal Bridge Error] Failed to create pipeline for '%@': %@", kernelName, pError.localizedDescription);
        exit(1);
    }
    return pso;
}

#if GRANITE_KIVI
/* Whether every thread owns its PV elements in runs of four that share a query, the same for the static
 * and the edge product, and together they cover a 64-query tile once. */
static BOOL kivi_attention_layout_supported(id<MTLLibrary> lib) {
    enum { THREADS = GRANITE_KIVI_ATTENTION_THREADS, OWNED = GRANITE_KIVI_ATTENTION_OWNED,
           QUERIES = GRANITE_KIVI_QUERY_TILE, CHANNELS = 128 };
    id<MTLComputePipelineState> probe = load_pipeline(device, lib, @"granite_kivi_gqa_layout");
    id<MTLBuffer> layout = [device newBufferWithLength:THREADS * 2 * OWNED * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [command_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!layout || !commands || !encoder) return NO;
    [encoder setComputePipelineState:probe];
    [encoder setBuffer:layout offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) return NO;

    const uint32_t* owned = layout.contents;
    uint8_t seen[QUERIES][CHANNELS] = {{0}};
    for (uint32_t thread = 0; thread < THREADS; thread++) {
        const uint32_t* interior = owned + thread * 2 * OWNED;
        const uint32_t* edge = interior + OWNED;
        for (uint32_t i = 0; i < OWNED; i++) {
            uint32_t query = interior[i] >> 16, channel = interior[i] & 0xFFFF;
            if (interior[i] != edge[i] || query >= QUERIES || channel >= CHANNELS ||
                seen[query][channel]++ || query != interior[i - i % 4] >> 16) {
                return NO;
            }
        }
    }
    return YES;
}
#endif

int metal_build_pipelines(const char* metallib_path) {
    if (!device) return -1;

    static const MTLGPUFamily metal4_family = (MTLGPUFamily)5002;
    BOOL use_metal4 = [device supportsFamily:metal4_family] &&
                      getenv("MOIRAE_QWEN_DISABLE_METAL4") == NULL &&
                      qwen_weight_supports_metal4;
    const char* selected_metallib_path = use_metal4 ? qwen_metallib_metal4_path : metallib_path;
    NSError* error = nil;
    char resolved[PATH_MAX];
    selected_metallib_path = moirae_resource_path(selected_metallib_path, resolved, sizeof resolved);
    NSString* path = [NSString stringWithUTF8String:selected_metallib_path];
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!lib) {
        NSLog(@"[Metal Bridge] Failed to load metallib at %s: %@",
              selected_metallib_path, error.localizedDescription);
        return -1;
    }
    NSLog(@"[Metal Bridge] Prefill GEMM path: %@",
          use_metal4 ? @"Metal 4 tensor API (prefill batches >= 64 tokens)" : @"legacy simdgroup");
    custom_library = lib;
#if GRANITE_KIVI
    /* Do not compile a new pipeline in the first decode step or at the first flush. */
    custom_pipelines = [NSMutableDictionary dictionary];
    for (NSString *name in @[@"granite_kivi_expand", @"granite_kivi_pack_keys",
                            @"granite_kivi_pack_values", @"granite_kivi_tails",
                            @"granite_kivi_push", @"granite_kivi_copy_state",
                            @"granite_kivi_split", @"granite_kivi_merge"]) {
        custom_pipelines[name] = load_pipeline(device, lib, name);
    }
#endif

    // Single-token pipelines
    pso_embed              = load_pipeline(device, lib, [NSString stringWithUTF8String:qwen_embed_kernel_name]);
    pso_rmsnorm           = load_pipeline(device, lib, @"qwen_rmsnorm");
    pso_rope              = load_pipeline(device, lib, @"qwen_rope");
    pso_kv_append         = load_pipeline(device, lib, @"qwen_kv_cache_append");
    pso_gqa_scores        = load_pipeline(device, lib, @"qwen_gqa_decode_scores");
    pso_gqa_softmax       = load_pipeline(device, lib, @"qwen_gqa_decode_softmax");
    pso_gqa_values        = load_pipeline(device, lib, @"qwen_gqa_decode_values");
    pso_gemv               = load_pipeline(device, lib, [NSString stringWithUTF8String:qwen_gemv_kernel_name]);
    pso_swiglu            = load_pipeline(device, lib, @"qwen_swiglu");
    pso_residual_add      = load_pipeline(device, lib, @"qwen_residual_add");
    pso_argmax            = load_pipeline(device, lib, @"qwen_argmax");
    pso_bias_add_f32      = load_pipeline(device, lib, @"qwen_bias_add_f32");
    pso_bias_add_f16      = load_pipeline(device, lib, @"qwen_bias_add_f16");
    pso_fused_res_rmsnorm = load_pipeline(device, lib, @"qwen_fused_residual_rmsnorm");

    // Batched pre-fill pipelines
    pso_embed_batched     = load_pipeline(device, lib, [NSString stringWithUTF8String:qwen_embed_batched_kernel_name]);
    pso_gemm_batched      = load_pipeline(device, lib, [NSString stringWithUTF8String:qwen_gemm_batched_kernel_name]);
    if (use_metal4) {
        pso_gemm_batched_metal4 =
            load_pipeline(device, lib, [NSString stringWithUTF8String:qwen_gemm_batched_metal4_kernel_name]);
        if (qwen_gemm_batched_metal4_direct_kernel_name) {
            pso_gemm_batched_metal4_direct =
                load_pipeline(device, lib,
                              [NSString stringWithUTF8String:qwen_gemm_batched_metal4_direct_kernel_name]);
        }
        const char* weight_stationary_setting = getenv("MOIRAE_QWEN_Q4_WEIGHT_STATIONARY");
        if (qwen_uses_q4_blocks() &&
            (!weight_stationary_setting || strcmp(weight_stationary_setting, "0") != 0)) {
            pso_gemm_q4_weight_stationary =
                load_pipeline(device, lib, @"qwen_gemm_q4_k_m_batched_metal4_weight_stationary");
            pso_dequant_q4_f16 = load_pipeline(device, lib, @"qwen_dequant_q4_k_m_f16");
            pso_gemm_q4_f16 = load_pipeline(device, lib, @"qwen_gemm_batched_metal4_f16_direct");
            pso_gemm_q4_f16_128x32 =
                load_pipeline(device, lib, @"qwen_gemm_batched_metal4_f16_direct_128x32");
            pso_gemm_q4_f16_128x48 =
                load_pipeline(device, lib, @"qwen_gemm_batched_metal4_f16_direct_128x48");
            pso_gemm_q4_f16_128x64 =
                load_pipeline(device, lib, @"qwen_gemm_batched_metal4_f16_direct_128x64");
        }
        const char* q8_weight_stationary_setting =
            getenv("MOIRAE_QWEN_Q8_WEIGHT_STATIONARY");
        if (strcmp(qwen_weight_format, "q8_0") == 0 &&
            q8_weight_stationary_setting &&
            strcmp(q8_weight_stationary_setting, "1") == 0) {
            pso_gemm_q8_weight_stationary =
                load_pipeline(device, lib, @"qwen_gemm_q8_0_batched_metal4_weight_stationary");
        }
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
        pso_gemm_q4_predecoded_metal4 =
            load_pipeline(device, lib,
                          @"qwen_gemm_q4_k_m_batched_metal4_predecoded");
        if (pso_gemm_q4_predecoded_metal4) {
            q4_predecoded_available[0] = dispatch_semaphore_create(1);
            q4_predecoded_available[1] = dispatch_semaphore_create(1);
        }
#endif
    }
    pso_rmsnorm_batched           = load_pipeline(device, lib, @"qwen_rmsnorm_batched");
    pso_rope_batched              = load_pipeline(device, lib, @"qwen_rope_batched");
    pso_kv_append_batched         = load_pipeline(device, lib, @"qwen_kv_cache_append_batched");
    pso_causal_gqa_batched        = load_pipeline(device, lib, @"qwen_causal_gqa_batched");
    if (use_metal4) {
        pso_causal_gqa_batched_metal4 =
            load_pipeline(device, lib, @"qwen_causal_gqa_batched_metal4");
#if GRANITE_KIVI
        if (kivi_attention_layout_supported(lib)) {
            pso_causal_gqa_kivi = load_pipeline(device, lib, @"granite_kivi_causal_gqa_batched");
        }
#endif
    }
    pso_fused_res_rmsnorm_batched = load_pipeline(device, lib, @"qwen_fused_residual_rmsnorm_batched");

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
    uint64_t ids_offset,
    uint32_t prompt_tokens, 
    uint32_t dim,
    uint32_t weight_type
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_embed_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)prompt_ids_buf offset:ids_offset atIndex:2];
    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&prompt_tokens length:sizeof(uint32_t) atIndex:4];
    if (qwen_weight_uses_type_arg) {
        [active_encoder setBytes:&weight_type length:sizeof(uint32_t) atIndex:5];
    }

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
    uint64_t pos,
    uint32_t H_q, 
    uint32_t H_kv, 
    float theta_base, 
    uint32_t M
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rope_batched];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBytes:&pos length:sizeof(uint64_t) atIndex:2];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&theta_base length:sizeof(float) atIndex:5];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:6];

    MTLSize tg = MTLSizeMake(1, 64, 1);
    MTLSize grid = MTLSizeMake(H_q, 64, M);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_kv_append_batched_split(
    void* key_pool,
    void* value_pool,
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
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)key_pool offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)value_pool offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)v_buf offset:0 atIndex:3];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&seq_pos length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:7];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:8];

    MTLSize tg = MTLSizeMake(1, 128, 1);
    MTLSize grid = MTLSizeMake(H_kv, 128, M);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_causal_gqa_batched_split(
    void* attn_out, 
    void* q_heads, 
    void* key_pool,
    void* value_pool,
    uint32_t layer_idx, 
    uint32_t seq_len, 
    uint32_t max_seq_len, 
    uint32_t M
) {
    ensure_encoder();
    const char* mpp_attention_setting = getenv("MOIRAE_QWEN_MPP_ATTENTION");
    BOOL mpp_attention_default = NO;
#if defined(GRANITE_8B) || defined(GRANITE_30B)
    mpp_attention_default = YES;
#endif
    const NSUInteger mpp_attention_shared_memory_size = 28 * 1024;
    BOOL use_mpp_attention = pso_causal_gqa_batched_metal4 != nil &&
                             M >= 64 &&
                             mpp_attention_shared_memory_size <=
                                 device.maxThreadgroupMemoryLength &&
                             (mpp_attention_setting
                                  ? strcmp(mpp_attention_setting, "1") == 0
                                  : mpp_attention_default);
    BOOL use_register_attention = NO;
#if GRANITE_KIVI
    /* 64 selects the kernel that accumulates in registers (the default where the layout allows it), 32 the
     * kernel it reproduces. */
    const char* query_tile_setting = getenv("MOIRAE_GRANITE_ATTENTION_QUERY_TILE");
    BOOL has_query_tile_setting = query_tile_setting && *query_tile_setting;
    if (has_query_tile_setting && strcmp(query_tile_setting, "32") != 0 &&
        strcmp(query_tile_setting, "64") != 0) {
        NSLog(@"[Metal Bridge] Invalid MOIRAE_GRANITE_ATTENTION_QUERY_TILE=%s; expected 32 or 64",
              query_tile_setting);
        exit(1);
    }
    use_register_attention = use_mpp_attention && pso_causal_gqa_kivi != nil &&
                             !(has_query_tile_setting && strcmp(query_tile_setting, "32") == 0);
#endif
    static BOOL logged_attention_dispatch = NO;
    if (!logged_attention_dispatch) {
        NSLog(@"[Metal Bridge] Batched attention dispatch: %@ (M=%u)",
              use_register_attention ? @"Metal 4 tiled MPP, 64 queries accumulated in registers" :
              use_mpp_attention ? @"Metal 4 tiled MPP" : @"legacy SIMD", M);
        logged_attention_dispatch = YES;
    }
    id<MTLComputePipelineState> attention_pipeline =
        use_mpp_attention ? pso_causal_gqa_batched_metal4 : pso_causal_gqa_batched;
#if GRANITE_KIVI
    if (use_register_attention) attention_pipeline = pso_causal_gqa_kivi;
#endif
    [active_encoder setComputePipelineState:attention_pipeline];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)attn_out offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_heads offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)key_pool offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)value_pool offset:0 atIndex:3];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:7];

    MTLSize tg;
    MTLSize tg_count;
    if (use_register_attention) {
        [active_encoder setThreadgroupMemoryLength:GRANITE_KIVI_ATTENTION_SHARED_BYTES atIndex:0];
        tg = MTLSizeMake(GRANITE_KIVI_ATTENTION_THREADS, 1, 1);
        tg_count = MTLSizeMake(GRANITE_HEADS, (M + GRANITE_KIVI_QUERY_TILE - 1) / GRANITE_KIVI_QUERY_TILE, 1);
    } else if (use_mpp_attention) {
        [active_encoder setThreadgroupMemoryLength:mpp_attention_shared_memory_size atIndex:0];
        tg = MTLSizeMake(128, 1, 1);
        tg_count = MTLSizeMake(GRANITE_HEADS, (M + GRANITE_MPP_QUERY_TILE - 1) / GRANITE_MPP_QUERY_TILE, 1);
    } else {
        tg = MTLSizeMake(32, 1, 1);
        tg_count = MTLSizeMake(GRANITE_HEADS, M, 1);
    }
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
    uint32_t weight_type
) {
    const char* staged_setting = getenv("MOIRAE_QWEN_METAL4_STAGE_WEIGHTS");
    const char* weight_stationary_setting = getenv("MOIRAE_QWEN_Q4_WEIGHT_STATIONARY");
    const char* q8_weight_stationary_setting = getenv("MOIRAE_QWEN_Q8_WEIGHT_STATIONARY");
    BOOL use_direct = pso_gemm_batched_metal4_direct != nil &&
                      !(staged_setting && strcmp(staged_setting, "1") == 0);
    BOOL use_metal4 = pso_gemm_batched_metal4 != nil && M >= 64;
    BOOL use_q4_weight_stationary = pso_gemm_q4_weight_stationary != nil &&
                                    use_metal4 && qwen_uses_q4_blocks() &&
                                    (!weight_stationary_setting ||
                                     strcmp(weight_stationary_setting, "0") != 0);
    BOOL use_q8_weight_stationary = pso_gemm_q8_weight_stationary != nil &&
                                    use_metal4 &&
                                    q8_weight_stationary_setting &&
                                    strcmp(q8_weight_stationary_setting, "1") == 0;
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
    if (q4_cpu_weight_pipeline_active && use_metal4 &&
        strcmp(qwen_weight_format, "q4_k_m") == 0) {
        static BOOL logged_cpu_pipeline = NO;
        if (!logged_cpu_pipeline) {
            NSLog(@"[Metal Bridge] Batched GEMM dispatch: CPU-predecoded Q4_K_M tensor API (M=%u)", M);
            logged_cpu_pipeline = YES;
        }

        commit_active_command_buffer();

        uint32_t slot = q4_predecoded_next_slot++ & 1;
        dispatch_semaphore_wait(q4_predecoded_available[slot], DISPATCH_TIME_FOREVER);
        uint64_t output_bytes = (uint64_t)N * K * sizeof(uint16_t);
        uint64_t blocks_per_row = K / 256;
        uint64_t block_bytes = weight_type == 12 ? 144 : 210;
        uint64_t source_bytes = (uint64_t)N * blocks_per_row * block_bytes;
        id<MTLBuffer> source = (__bridge id<MTLBuffer>)weights_metal_buf;
        if (!q4_predecoded_buffers[slot] || output_bytes > q4_predecoded_buffer_size ||
            w_offset > source.length || source_bytes > source.length - w_offset) {
            NSLog(@"[Metal Bridge] Invalid CPU-predecoded Q4 buffer size (N=%u K=%u type=%u)",
                  N, K, weight_type);
            exit(1);
        }

        const uint8_t* source_weights =
            (const uint8_t*)source.contents + w_offset;
        uint16_t* predecoded_weights =
            (uint16_t*)q4_predecoded_buffers[slot].contents;
        if (qwen_cpu_dequantize_q4_k_m(source_weights, weight_type, N, K,
                                       predecoded_weights) != 0) {
            NSLog(@"[Metal Bridge] CPU Q4_K_M weight dequantization failed (N=%u K=%u type=%u)",
                  N, K, weight_type);
            exit(1);
        }

        ensure_encoder();
        [active_encoder setComputePipelineState:pso_gemm_q4_predecoded_metal4];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:0];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)A offset:0 atIndex:1];
        [active_encoder setBuffer:q4_predecoded_buffers[slot] offset:0 atIndex:2];
        [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:3];
        [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:5];
        if (has_bias) {
            [active_encoder setBuffer:source offset:bias_offset atIndex:6];
        } else {
            [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:6];
        }
        [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:7];
        [active_encoder setThreadgroupMemoryLength:64 * 64 * sizeof(float)
                                            atIndex:0];
        MTLSize tg = MTLSizeMake(128, 1, 1);
        MTLSize tg_count = MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1);
        [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];

        dispatch_semaphore_t available = q4_predecoded_available[slot];
        [active_cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
            (void)command_buffer;
            dispatch_semaphore_signal(available);
        }];
        commit_active_command_buffer();
        return;
    }
#endif
    ensure_encoder();
    const char* predecode_setting = getenv("MOIRAE_QWEN_Q4_PREDECODE");
    uint32_t predecode_min = predecode_setting ? (uint32_t)strtoul(predecode_setting, NULL, 10) : 256;
    static BOOL predecode_unavailable = NO;
    BOOL use_predecode = !predecode_unavailable && pso_dequant_q4_f16 && pso_gemm_q4_f16 &&
                         use_q4_weight_stationary && predecode_min > 0 && M >= predecode_min &&
                         (weight_type == 12 || weight_type == 14) && K % 256 == 0 && !has_bias;
    NSUInteger scratch_bytes = (NSUInteger)N * K * sizeof(uint16_t);
    if (use_predecode && (!q4_f16_scratch || q4_f16_scratch.length < scratch_bytes)) {
        q4_f16_scratch = [device newBufferWithLength:scratch_bytes options:MTLResourceStorageModePrivate];
        if (!q4_f16_scratch) {
            NSLog(@"[Metal Bridge] Cannot allocate %lu bytes for Q4_K_M predecoding; using the weight-stationary kernel",
                  (unsigned long)scratch_bytes);
            predecode_unavailable = YES;
            use_predecode = NO;
        }
    }
    if (use_predecode) {
        static BOOL logged_predecode = NO;
        const char* tile_setting = getenv("MOIRAE_QWEN_F16_PREFILL_TILE");
        BOOL has_tile_setting = tile_setting && *tile_setting;
        if (has_tile_setting &&
            strcmp(tile_setting, "64x64") != 0 &&
            strcmp(tile_setting, "128x32") != 0 &&
            strcmp(tile_setting, "128x48") != 0 &&
            strcmp(tile_setting, "128x64") != 0) {
            NSLog(@"[Metal Bridge] Invalid MOIRAE_QWEN_F16_PREFILL_TILE=%s; "
                  "expected 64x64, 128x32, 128x48 or 128x64", tile_setting);
            exit(1);
        }
        BOOL m5 = [device.name rangeOfString:@"Apple M5"].location != NSNotFound;
#if defined(Q35_KIVI)
        BOOL default_128x48 = YES;
#else
        BOOL default_128x48 = NO;
#endif
#if GRANITE_KIVI
        BOOL default_128x64 = YES;
#else
        BOOL default_128x64 = NO;
#endif
        BOOL use_128x64 = has_tile_setting
            ? strcmp(tile_setting, "128x64") == 0
            : default_128x64 && qwen_uses_q4_blocks() && m5;
        BOOL use_128x48 = has_tile_setting
            ? strcmp(tile_setting, "128x48") == 0
            : default_128x48 && qwen_uses_q4_blocks() && m5;
        BOOL use_128x32 = has_tile_setting
            ? strcmp(tile_setting, "128x32") == 0
            : !use_128x64 && !use_128x48 && qwen_uses_q4_blocks() && m5;
        if (!logged_predecode) {
            NSLog(@"[Metal Bridge] Batched GEMM dispatch: %s predecoded to FP16 "
                  "(M>=%u, %s)",
                  qwen_q4_format_name(), predecode_min,
                  use_128x64 ? "128x64" : use_128x48 ? "128x48" : use_128x32 ? "128x32" : "64x64");
            logged_predecode = YES;
        }
        uint32_t type = weight_type;
        [active_encoder setComputePipelineState:pso_dequant_q4_f16];
        [active_encoder setBuffer:q4_f16_scratch offset:0 atIndex:0];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:1];
        [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:2];
        [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
        [active_encoder setBytes:&type length:sizeof(uint32_t) atIndex:4];
        NSUInteger groups = (NSUInteger)N * (K / 32);
        [active_encoder dispatchThreads:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [active_encoder setComputePipelineState:
            use_128x64 ? pso_gemm_q4_f16_128x64 :
            use_128x48 ? pso_gemm_q4_f16_128x48 :
            use_128x32 ? pso_gemm_q4_f16_128x32 :
                         pso_gemm_q4_f16];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:0];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)A offset:0 atIndex:1];
        [active_encoder setBuffer:q4_f16_scratch offset:0 atIndex:2];
        [active_encoder setBytes:&M length:sizeof(uint32_t) atIndex:3];
        [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
        [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:5];
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)C offset:0 atIndex:6];
        [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:7];
        /* Up to this K the product's SIMD groups run without a barrier a K tile; Granite's 32,768-wide MLP
         * down projection keeps it (see gemm_f16_direct). MOIRAE_QWEN_F16_PREFILL_FREE_K moves the boundary;
         * 0 restores the barrier everywhere. */
        static uint32_t free_k = UINT32_MAX;
        if (free_k == UINT32_MAX) {
            const char* free_setting = getenv("MOIRAE_QWEN_F16_PREFILL_FREE_K");
            free_k = 24576;
            if (free_setting && *free_setting) {
                char* end = NULL;
                unsigned long parsed = strtoul(free_setting, &end, 10);
                if (*end || parsed >= UINT32_MAX) {
                    NSLog(@"[Metal Bridge] Invalid MOIRAE_QWEN_F16_PREFILL_FREE_K=%s", free_setting);
                    exit(1);
                }
                free_k = (uint32_t)parsed;
            }
        }
        uint32_t free_running = K <= free_k;
        [active_encoder setBytes:&free_running length:sizeof(uint32_t) atIndex:8];
        NSUInteger token_tile = use_128x64 || use_128x48 || use_128x32 ? 128 : 64;
        NSUInteger output_tile = use_128x64 ? 64 : use_128x48 ? 48 : use_128x32 ? 32 : 64;
        [active_encoder setThreadgroupMemoryLength:token_tile * output_tile * sizeof(float) atIndex:0];
        MTLSize tile_groups = MTLSizeMake((M + token_tile - 1) / token_tile,
                                          (N + output_tile - 1) / output_tile, 1);
        [active_encoder dispatchThreadgroups:tile_groups
                       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    static BOOL logged_gemm_dispatch = NO;
    if (!logged_gemm_dispatch) {
        NSLog(@"[Metal Bridge] Batched GEMM dispatch: %@ (M=%u)",
              use_q4_weight_stationary ? @"Q4_K_M weight-stationary tensor API" :
              use_q8_weight_stationary ? @"Q8_0 weight-stationary tensor API" :
              use_direct && use_metal4 ? @"Metal 4 direct-read tensor API" :
              use_metal4 ? @"Metal 4 staged tensor API" : @"legacy simdgroup", M);
        logged_gemm_dispatch = YES;
    }
    id<MTLComputePipelineState> pipeline =
        use_q4_weight_stationary ? pso_gemm_q4_weight_stationary :
        use_q8_weight_stationary ? pso_gemm_q8_weight_stationary :
        use_metal4 ? (use_direct ? pso_gemm_batched_metal4_direct : pso_gemm_batched_metal4)
                   : pso_gemm_batched;
    [active_encoder setComputePipelineState:pipeline];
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
    if (qwen_weight_uses_type_arg) {
        [active_encoder setBytes:&weight_type length:sizeof(uint32_t) atIndex:8];
    }

    MTLSize tg;
    MTLSize tg_count;
    if (use_q4_weight_stationary || use_q8_weight_stationary) {
        [active_encoder setThreadgroupMemoryLength:
            128 * 32 * sizeof(float) + 32 * 32 * sizeof(uint16_t)
                                            atIndex:0];
        tg = MTLSizeMake(128, 1, 1);
        tg_count = MTLSizeMake((M + 127) / 128, (N + 31) / 32, 1);
    } else if (use_metal4) {
        NSUInteger shared_memory_size = 64 * 64 * sizeof(float);
        if (!use_direct) {
            shared_memory_size += 64 * qwen_gemm_batched_tile_k * sizeof(uint16_t);
        }
        [active_encoder setThreadgroupMemoryLength:shared_memory_size
                                            atIndex:0];
        tg = MTLSizeMake(128, 1, 1);
        tg_count = MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1);
    } else {
        tg = MTLSizeMake(512, 1, 1);
        tg_count = MTLSizeMake((N + qwen_gemm_batched_tile_n - 1) / qwen_gemm_batched_tile_n,
                               (M + 31) / 32, 1);
    }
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

void metal_unbind_buffer(void* buffer) {
    if (buffer) (void)(__bridge_transfer id<MTLBuffer>)buffer;
}

void* metal_allocate_buffer(size_t length) {
    if (!device) return NULL;
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (buffer) reserved_total += buffer.allocatedSize;
    return (__bridge_retained void*)buffer;
}

void metal_release_buffer(void *buffer) {
    if (!buffer) return;
    id<MTLBuffer> owned = (__bridge_transfer id<MTLBuffer>)buffer;
    const uint64_t bytes = owned.allocatedSize;
    if (bytes <= reserved_total) reserved_total -= bytes;
    else reserved_total = 0;
}

uint64_t metal_reserved_bytes(void) {
    return reserved_total;
}

int metal_reserve(uint32_t max_seq_len) {
    if (!device) return -1;
    NSUInteger score_bytes = (NSUInteger)GRANITE_HEADS * max_seq_len * sizeof(float);
    gqa_scores = [device newBufferWithLength:score_bytes options:MTLResourceStorageModeShared];
    if (!gqa_scores) {
        NSLog(@"[Metal Bridge] Failed to reserve decode attention scores.");
        return -1;
    }
    reserved_total += gqa_scores.allocatedSize;
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
    if (pso_gemm_q4_predecoded_metal4 != nil &&
        strcmp(qwen_weight_format, "q4_k_m") == 0) {
        for (int slot = 0; slot < 2; ++slot) {
            q4_predecoded_buffers[slot] =
                [device newBufferWithLength:q4_predecoded_buffer_size
                                    options:MTLResourceStorageModeShared];
            if (!q4_predecoded_buffers[slot]) {
                NSLog(@"[Metal Bridge] Failed to reserve Q4 predecode buffers.");
                return -1;
            }
            reserved_total += q4_predecoded_buffers[slot].allocatedSize;
        }
    }
#endif
    return 0;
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
    uint32_t weight_type
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_embed];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)dst_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:1];

	// Bind out_token_id buffer by reference directly to [[buffer(2)]]
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)token_id_buf offset:0 atIndex:2];

    [active_encoder setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    if (qwen_weight_uses_type_arg) {
        [active_encoder setBytes:&weight_type length:sizeof(uint32_t) atIndex:4];
    }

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

void metal_dispatch_rope(void* q_buf, void* k_buf, uint64_t pos, uint32_t H_q, uint32_t H_kv, float theta_base) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_rope];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_buf offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:1];
    [active_encoder setBytes:&pos length:sizeof(uint64_t) atIndex:2];
    [active_encoder setBytes:&H_q length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&theta_base length:sizeof(float) atIndex:5];

    MTLSize tg = MTLSizeMake(1, 64, 1);
    MTLSize grid = MTLSizeMake(H_q, 64, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_kv_append_split(void* key_pool, void* value_pool, void* k_buf, void* v_buf,
                                    uint32_t layer_idx, uint32_t seq_pos, uint32_t max_seq_len,
                                    uint32_t H_kv) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_kv_append];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)key_pool offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)value_pool offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)k_buf offset:0 atIndex:2];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)v_buf offset:0 atIndex:3];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&seq_pos length:sizeof(uint32_t) atIndex:5];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:6];
    [active_encoder setBytes:&H_kv length:sizeof(uint32_t) atIndex:7];

    MTLSize tg = MTLSizeMake(1, 128, 1);
    MTLSize grid = MTLSizeMake(H_kv, 128, 1);
    [active_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
}

void metal_dispatch_linear_gqa_split(void* attn_out, void* q_heads, void* key_pool, void* value_pool,
                                     uint32_t layer_idx, uint32_t seq_len, uint32_t max_seq_len) {
    NSUInteger score_bytes = (NSUInteger)GRANITE_HEADS * max_seq_len * sizeof(float);
    if (!gqa_scores || gqa_scores.length < score_bytes) {
        NSLog(@"[Metal Bridge] Decode attention scores exceed the reservation.");
        exit(1);
    }
    ensure_encoder();

    // Pass 1: scores for every (cached token, KV head).
    [active_encoder setComputePipelineState:pso_gqa_scores];
    [active_encoder setBuffer:gqa_scores offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)q_heads offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)key_pool offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
    [active_encoder dispatchThreads:MTLSizeMake(seq_len, 8, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    metal_barrier();
    ensure_encoder();

    // Pass 2: softmax per query head.
    [active_encoder setComputePipelineState:pso_gqa_softmax];
    [active_encoder setBuffer:gqa_scores offset:0 atIndex:0];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:1];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:2];
    [active_encoder dispatchThreadgroups:MTLSizeMake(GRANITE_HEADS, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    metal_barrier();
    ensure_encoder();

    // Pass 3: one SIMD group reads each V head once and updates all Q heads
    // in that GQA group.
    [active_encoder setComputePipelineState:pso_gqa_values];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)attn_out offset:0 atIndex:0];
    [active_encoder setBuffer:gqa_scores offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)value_pool offset:0 atIndex:2];
    [active_encoder setBytes:&layer_idx length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&seq_len length:sizeof(uint32_t) atIndex:4];
    [active_encoder setBytes:&max_seq_len length:sizeof(uint32_t) atIndex:5];
#if defined(GRANITE_8B) || defined(GRANITE_30B)
    [active_encoder dispatchThreadgroups:MTLSizeMake(32, GRANITE_KV_HEADS, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
#else
    [active_encoder dispatchThreadgroups:MTLSizeMake(32, GRANITE_HEADS, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
#endif
}

void metal_dispatch_gemv(void* y, void* x, void* W, uint32_t K, uint32_t N) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_gemv];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)W offset:0 atIndex:2];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake((N + 3) / 4, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_gemv_offset(
    void* y, 
    void* x, 
    uint64_t x_offset,
    void* weights_metal_buf, 
    uint64_t w_offset, 
    uint32_t K, 
    uint32_t N,
    uint64_t bias_offset,
    uint32_t has_bias,
    uint32_t weight_type
) {
    ensure_encoder();
    [active_encoder setComputePipelineState:pso_gemv];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:0];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:1];
    [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:w_offset atIndex:2];
    [active_encoder setBytes:&K length:sizeof(uint32_t) atIndex:3];
    [active_encoder setBytes:&N length:sizeof(uint32_t) atIndex:4];
    
    if (has_bias) {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)weights_metal_buf offset:bias_offset atIndex:5];
    } else {
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:5];
    }
    [active_encoder setBytes:&has_bias length:sizeof(uint32_t) atIndex:6];
    if (qwen_weight_uses_type_arg) {
        [active_encoder setBytes:&weight_type length:sizeof(uint32_t) atIndex:7];
    }

    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize tg_count = MTLSizeMake((N + 3) / 4, 1, 1);
    [active_encoder dispatchThreadgroups:tg_count threadsPerThreadgroup:tg];
}

void metal_dispatch_custom(const char* kernel, const MetalBinding* bindings, uint32_t binding_count,
                           const void* params, uint32_t params_size, const uint32_t groups[3],
                           const uint32_t threads[3]) {
    NSString* name = [NSString stringWithUTF8String:kernel];
    if (!custom_pipelines) custom_pipelines = [NSMutableDictionary dictionary];
    id<MTLComputePipelineState> pipeline = custom_pipelines[name];
    if (!pipeline) {
        if (!custom_library) {
            NSLog(@"[Metal Bridge Error] metal_dispatch_custom('%s') before the pipelines were built.", kernel);
            exit(1);
        }
        pipeline = load_pipeline(device, custom_library, name);
        custom_pipelines[name] = pipeline;
    }
    ensure_encoder();
    [active_encoder setComputePipelineState:pipeline];
    for (uint32_t i = 0; i < binding_count; i++)
        [active_encoder setBuffer:(__bridge id<MTLBuffer>)bindings[i].buffer offset:bindings[i].offset atIndex:i];
    if (params_size) [active_encoder setBytes:params length:params_size atIndex:binding_count];
    if (!strcmp(kernel, "granite_transmla_gemm_f16") ||
        !strcmp(kernel, "granite_transmla_gemm_f32")) {
        [active_encoder setThreadgroupMemoryLength:
            64 * 64 * sizeof(float) atIndex:0];
    }
    [active_encoder dispatchThreadgroups:MTLSizeMake(groups[0], groups[1], groups[2])
                   threadsPerThreadgroup:MTLSizeMake(threads[0], threads[1], threads[2])];
}

int metal_prepare_kernel(const char* kernel) {
    NSString* name = [NSString stringWithUTF8String:kernel];
    if (!custom_library || ![custom_library.functionNames containsObject:name]) return 0;
    if (!custom_pipelines) custom_pipelines = [NSMutableDictionary dictionary];
    if (!custom_pipelines[name]) custom_pipelines[name] = load_pipeline(device, custom_library, name);
    return 1;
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

    MTLSize tg = MTLSizeMake(GRANITE_KIVI ? 1024 : 256, 1, 1);
    [active_encoder dispatchThreads:tg threadsPerThreadgroup:tg];
}

void metal_commit_and_wait(void) {
    id<MTLCommandBuffer> command_buffer = finish_active_command_buffer();
    if (command_buffer) {
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        // A failed buffer (typically weights plus KV cache exceeding what the
        // GPU can bind) would otherwise produce garbage tokens silently.
        if (command_buffer.status == MTLCommandBufferStatusError) {
            NSLog(@"[Metal Bridge] GPU command buffer failed: %@",
                  command_buffer.error.localizedDescription);
            exit(1);
        }
    }
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
    q4_cpu_weight_pipeline_active = NO;
#endif
}
