#ifndef GRANITE_H_METAL_H
#define GRANITE_H_METAL_H

#include <stddef.h>
#include <stdint.h>

/* Kernel order matches the table in the Metal bridge. */
typedef enum {
    GH_EMBED, GH_GEMV, GH_RMSNORM, GH_AXPY, GH_SCALE, GH_SWIGLU_SPLIT,
    GH_MAMBA_CONV, GH_MAMBA_SSM, GH_MAMBA_NORM,
    GH_KV_APPEND, GH_ATTENTION_SCORES, GH_ATTENTION_SOFTMAX, GH_ATTENTION_VALUES,
    GH_ROUTE, GH_MOE_IN, GH_MOE_OUT, GH_ARGMAX, GH_CONCAT, GH_ROPE,
    GH_TO_HALF, GH_MAMBA1_NORMS, GH_MAMBA1_DT, GH_MAMBA1_SSM,
    /* Q8_0 counterparts of the kernels that read weights. */
    GH_EMBED_Q8, GH_GEMV_Q8, GH_MOE_IN_Q8, GH_MOE_OUT_Q8,
    /* Q4_K / Q6_K counterparts. */
    GH_EMBED_K, GH_GEMV_K, GH_MOE_IN_K, GH_MOE_OUT_K,
    /* Batched prefill; optional, and gh_batched_available() reports whether they loaded. */
    GH_EMBED_BATCHED, GH_RMSNORM_BATCHED, GH_SWIGLU_SPLIT_BATCHED,
    GH_MAMBA_CONV_BATCHED, GH_MAMBA_CONV_STATE, GH_MAMBA_DT, GH_MAMBA_SSM_BATCHED, GH_MAMBA_NORM_BATCHED,
    GH_KV_APPEND_BATCHED, GH_ATTENTION_BATCHED, GH_ROUTE_BATCHED, GH_MOE_GATHER, GH_MOE_SCATTER, GH_GEMM,
    GH_EMBED_BATCHED_Q8, GH_DEQUANTIZE, GH_EMBED_BATCHED_K, GH_DEQUANTIZE_K,
    GH_KERNELS
} GhKernel;
#define GH_FIRST_BATCHED GH_EMBED_BATCHED

/* Mirrors Params in granite_h.metal; bound at buffer index 8. */
typedef struct {
    uint64_t position;  /* token position, or number of visible tokens */
    uint32_t n;         /* vector length */
    uint32_t rows, cols;
    uint32_t slot;      /* attention layer slot, or token ID for the embedding */
    float scale;
    float eps;
} GhParams;

typedef struct {
    void *buffer;
    uint64_t offset;
} GhBinding;

int gh_metal_init(const char *metallib_path);
void *gh_metal_bind(void *pointer, size_t length);
void *gh_metal_allocate(size_t length);
/* Bytes of Metal buffers created so far; the engine reports it in its budget. */
uint64_t gh_metal_reserved_bytes(void);
void *gh_metal_contents(void *buffer);
void gh_metal_wait(void);
void gh_metal_release(void *buffer);
/* Nonzero when the Metal 4 library with the tensor GEMM was loaded. */
int gh_batched_available(void);
/* The grid is in threads, or in threadgroups for the kernels that reduce
 * across a threadgroup; for GH_GEMM it is (tokens, outputs). */
void gh_run2(GhKernel kernel, const GhBinding *bindings, uint32_t binding_count,
             const GhParams *parameters, uint64_t x, uint64_t y);
static inline void gh_run(GhKernel kernel, const GhBinding *bindings, uint32_t binding_count,
                          const GhParams *parameters, uint64_t count) {
    gh_run2(kernel, bindings, binding_count, parameters, count, 1);
}

#endif
