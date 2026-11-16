#ifndef BITNET_METAL_H
#define BITNET_METAL_H

#include <stddef.h>
#include <stdint.h>

/* Kernel order matches the table in the Metal bridge. */
typedef enum {
    BN_K_EMBED, BN_K_RMSNORM, BN_K_QUANTIZE, BN_K_GEMV_TERNARY, BN_K_GEMV_F16, BN_K_ADD, BN_K_ACTIVATION,
    BN_K_ROPE, BN_K_KV_APPEND, BN_K_ATTENTION_SCORES, BN_K_ATTENTION_SOFTMAX, BN_K_ATTENTION_VALUES,
    BN_K_ARGMAX,
    BN_KERNELS
} BnKernel;

/* Mirrors Params in bitnet.metal; bound at buffer index 8. */
typedef struct {
    uint64_t position;  /* token position, or number of visible tokens */
    uint32_t n;         /* vector length */
    uint32_t rows, cols;
    uint32_t layer;     /* layer, or token ID for the embedding */
    float scale;
    float eps;
} BnParams;

typedef struct {
    void *buffer;
    uint64_t offset;
} BnBinding;

int bn_metal_init(const char *metallib_path);
void *bn_metal_bind(void *pointer, size_t length);
void *bn_metal_allocate(size_t length);
void *bn_metal_contents(void *buffer);
void bn_metal_wait(void);
/* `count` is the number of threads, or of threadgroups for the kernels that
 * reduce across a threadgroup. */
void bn_run(BnKernel kernel, const BnBinding *bindings, uint32_t binding_count,
            const BnParams *parameters, uint64_t count);

#endif
