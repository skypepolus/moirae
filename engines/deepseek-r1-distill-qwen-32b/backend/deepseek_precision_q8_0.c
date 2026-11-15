#include "qwen_precision.h"

const uint32_t qwen_weight_ggml_type = 8;
const uint32_t qwen_weight_ggml_type_alt = 0;
const uint32_t qwen_weight_uses_type_arg = 0;
const uint32_t qwen_weight_supports_metal4 = 1;
const uint32_t qwen_gemm_batched_tile_n = 32;
const uint32_t qwen_gemm_batched_tile_k = 32;
const char qwen_weight_format[] = "q8_0";
const char qwen_metallib_path[] =
    "build/deepseek-r1-distill-qwen-32b/q8_0/deepseek_kernels.metallib";
const char qwen_metallib_metal4_path[] =
    "build/deepseek-r1-distill-qwen-32b/q8_0/deepseek_kernels_metal4.metallib";

const char qwen_embed_kernel_name[] = "qwen_embed_q8_0";
const char qwen_embed_batched_kernel_name[] = "qwen_embed_q8_0_batched";
const char qwen_gemv_kernel_name[] = "qwen_gemv_q8_0";
const char qwen_gemm_batched_kernel_name[] = "qwen_gemm_q8_0_batched_32x32";
const char qwen_gemm_batched_metal4_kernel_name[] = "qwen_gemm_q8_0_batched_metal4";
const char* const qwen_gemm_batched_metal4_direct_kernel_name = 0;
