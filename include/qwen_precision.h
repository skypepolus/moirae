#ifndef QWEN_PRECISION_H
#define QWEN_PRECISION_H

#include <stdint.h>

extern const uint32_t qwen_weight_ggml_type;
extern const uint32_t qwen_weight_ggml_type_alt;
extern const uint32_t qwen_weight_uses_type_arg;
extern const uint32_t qwen_weight_supports_metal4;
extern const uint32_t qwen_gemm_batched_tile_n;
extern const uint32_t qwen_gemm_batched_tile_k;
extern const char qwen_weight_format[];
extern const char qwen_metallib_path[];
extern const char qwen_metallib_metal4_path[];

extern const char qwen_embed_kernel_name[];
extern const char qwen_embed_batched_kernel_name[];
extern const char qwen_gemv_kernel_name[];
extern const char qwen_gemm_batched_kernel_name[];
extern const char qwen_gemm_batched_metal4_kernel_name[];
extern const char* const qwen_gemm_batched_metal4_direct_kernel_name;

#endif
