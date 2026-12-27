#ifndef KANANA_METAL_H
#define KANANA_METAL_H

#include <stddef.h>
#include <stdint.h>

int kanana_metal_init(const char *metallib_path);
void *kanana_metal_bind(void *pointer, size_t length);
void *kanana_metal_allocate(size_t length);
/* Bytes of Metal buffers created so far; the engine reports it in its budget. */
uint64_t kanana_metal_reserved_bytes(void);
void *kanana_metal_contents(void *buffer);
void kanana_metal_wait(void);
void kanana_embed(void *, void *, uint64_t, uint32_t);
void kanana_embed_q8(void *, void *, uint64_t, uint32_t);
void kanana_gemv(void *, void *, void *, uint64_t, uint32_t, uint32_t);
/* Q8_0 counterparts of the kernels that read quantizable weights. */
void kanana_gemv_q8(void *, void *, void *, uint64_t, uint32_t, uint32_t);
void kanana_rmsnorm(void *, void *, void *, uint64_t, uint32_t);
void kanana_residual(void *, void *, uint32_t);
void kanana_swiglu(void *, void *, void *, uint32_t);
void kanana_rope(void *, void *, void *, void *, uint64_t);
void kanana_cache_append(void *, void *, void *, uint32_t, uint64_t);
void kanana_attention(void *, void *, void *, void *, void *, void *, void *, uint64_t, uint32_t, uint64_t);
void kanana_route(void *, void *, void *, void *, uint64_t);
void kanana_moe(void *, void *, void *, void *, void *, void *, void *, uint32_t);
void kanana_moe_q8(void *, void *, void *, void *, void *, void *, void *, uint32_t);
/* Q4_K / Q6_K counterparts; the trailing arguments are GGML types (12 or 14). */
void kanana_embed_k(void *, void *, uint64_t, uint32_t, uint32_t);
void kanana_gemv_k(void *, void *, void *, uint64_t, uint32_t, uint32_t, uint32_t);
void kanana_moe_k(void *, void *, void *, void *, void *, void *, void *, uint32_t, uint32_t, uint32_t);
void kanana_argmax(void *, void *, uint32_t);

/* Batched prefill. Kernel order matches the name table in the Metal bridge. */
typedef enum {
    KANANA_EMBED_BATCHED,
    KANANA_RMSNORM_BATCHED,
    KANANA_ROPE_BATCHED,
    KANANA_APPEND_BATCHED,
    KANANA_ABSORB_BATCHED,
    KANANA_SOFTMAX_BATCHED,
    KANANA_LATENT_TRANSPOSE,
    KANANA_VALUE_BATCHED,
    KANANA_ROUTE_BATCHED,
    KANANA_MOE_GATHER,
    KANANA_MOE_SCATTER,
    KANANA_GEMM_F16,
    KANANA_GEMM_F32,
    KANANA_EMBED_BATCHED_Q8,
    KANANA_DEQUANTIZE,
    KANANA_EMBED_BATCHED_K,
    KANANA_DEQUANTIZE_K,
    KANANA_BATCH_KERNELS
} KananaBatchKernel;

/* Mirrors BatchParams in kanana.metal. */
typedef struct {
    uint64_t position;
    uint32_t tokens, layer, rows, cols, count;
    float scale;
} KananaBatch;

typedef struct {
    void *buffer;
    uint64_t offset;
} KananaBinding;

/* Nonzero when the Metal 4 library with the tensor GEMM kernels was loaded. */
int kanana_batched_available(void);
void kanana_batched(KananaBatchKernel kernel, const KananaBinding *bindings,
                         uint32_t binding_count, const KananaBatch *parameters,
                         uint32_t grid_x, uint32_t grid_y);
void kanana_metal_release(void *buffer);

#endif
