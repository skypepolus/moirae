#ifndef DEEPSEEK_V2_METAL_H
#define DEEPSEEK_V2_METAL_H

#include <stddef.h>
#include <stdint.h>

int deepseek_v2_metal_init(const char *metallib_path);
void *deepseek_v2_metal_bind(void *pointer, size_t length);
void *deepseek_v2_metal_allocate(size_t length);
/* Bytes of Metal buffers created so far; the engine reports it in its budget. */
uint64_t deepseek_v2_metal_reserved_bytes(void);
void *deepseek_v2_metal_contents(void *buffer);
void deepseek_v2_metal_wait(void);
void deepseek_v2_embed(void *, void *, uint64_t, uint32_t);
void deepseek_v2_embed_q8(void *, void *, uint64_t, uint32_t);
void deepseek_v2_gemv(void *, void *, void *, uint64_t, uint32_t, uint32_t);
/* Q8_0 counterparts of the kernels that read quantizable weights. */
void deepseek_v2_gemv_q8(void *, void *, void *, uint64_t, uint32_t, uint32_t);
void deepseek_v2_rmsnorm(void *, void *, void *, uint64_t, uint32_t);
void deepseek_v2_residual(void *, void *, uint32_t);
void deepseek_v2_swiglu(void *, void *, void *, uint32_t);
void deepseek_v2_rope(void *, void *, void *, void *, uint64_t);
void deepseek_v2_cache_append(void *, void *, void *, uint32_t, uint64_t);
void deepseek_v2_attention(void *, void *, void *, void *, void *, void *, void *, uint64_t, uint32_t, uint64_t);
void deepseek_v2_route(void *, void *, void *);
void deepseek_v2_moe(void *, void *, void *, void *, void *, void *, void *, uint32_t);
void deepseek_v2_moe_q8(void *, void *, void *, void *, void *, void *, void *, uint32_t);
/* Q4_K / Q6_K counterparts; the trailing arguments are GGML types (12 or 14). */
void deepseek_v2_embed_k(void *, void *, uint64_t, uint32_t, uint32_t);
void deepseek_v2_gemv_k(void *, void *, void *, uint64_t, uint32_t, uint32_t, uint32_t);
void deepseek_v2_moe_k(void *, void *, void *, void *, void *, void *, void *, uint32_t, uint32_t, uint32_t);
void deepseek_v2_argmax(void *, void *, uint32_t);

/* Batched prefill. Kernel order matches the name table in the Metal bridge. */
typedef enum {
    DEEPSEEK_V2_EMBED_BATCHED,
    DEEPSEEK_V2_RMSNORM_BATCHED,
    DEEPSEEK_V2_ROPE_BATCHED,
    DEEPSEEK_V2_APPEND_BATCHED,
    DEEPSEEK_V2_ABSORB_BATCHED,
    DEEPSEEK_V2_SOFTMAX_BATCHED,
    DEEPSEEK_V2_LATENT_TRANSPOSE,
    DEEPSEEK_V2_VALUE_BATCHED,
    DEEPSEEK_V2_ROUTE_BATCHED,
    DEEPSEEK_V2_MOE_GATHER,
    DEEPSEEK_V2_MOE_SCATTER,
    DEEPSEEK_V2_GEMM_F16,
    DEEPSEEK_V2_GEMM_F32,
    DEEPSEEK_V2_EMBED_BATCHED_Q8,
    DEEPSEEK_V2_DEQUANTIZE,
    DEEPSEEK_V2_EMBED_BATCHED_K,
    DEEPSEEK_V2_DEQUANTIZE_K,
    DEEPSEEK_V2_BATCH_KERNELS
} DeepseekV2BatchKernel;

/* Mirrors BatchParams in deepseek_v2.metal. */
typedef struct {
    uint64_t position;
    uint32_t tokens, layer, rows, cols, count;
    float scale;
} DeepseekV2Batch;

typedef struct {
    void *buffer;
    uint64_t offset;
} DeepseekV2Binding;

/* Nonzero when the Metal 4 library with the tensor GEMM kernels was loaded. */
int deepseek_v2_batched_available(void);
void deepseek_v2_batched(DeepseekV2BatchKernel kernel, const DeepseekV2Binding *bindings,
                         uint32_t binding_count, const DeepseekV2Batch *parameters,
                         uint32_t grid_x, uint32_t grid_y);
void deepseek_v2_metal_release(void *buffer);

#endif
