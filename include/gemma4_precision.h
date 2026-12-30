#ifndef GEMMA4_PRECISION_H
#define GEMMA4_PRECISION_H

#include <stdint.h>

/* Compile-time precision selection for the Gemma 4 31B Metal engine,
 * mirroring qwen_precision.h. Exactly one of
 * engines/gemma-4-31b/backend/gemma4_precision_{q8_0,q4_k_m}.c is
 * linked into a build; it defines these symbols and the bridge picks
 * the GEMM/embed kernels by name. */

extern const char gemma4_weight_format[];
extern const uint32_t gemma4_weight_uses_type_arg;
extern const char gemma4_embed_kernel_name[];
extern const char gemma4_gemm_kernel_name[];

#endif /* GEMMA4_PRECISION_H */