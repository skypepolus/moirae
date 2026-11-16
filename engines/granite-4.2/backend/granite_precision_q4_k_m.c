#include "qwen_precision.h"
#include "qwen_model_config.h"

/* Q4_K (12) with Q6_K (14) for the tensors a Q4_K_M mix gives more bits. */
const uint32_t qwen_weight_ggml_type = 12;
const uint32_t qwen_weight_ggml_type_alt = 14;
const uint32_t qwen_weight_uses_type_arg = 1;
const uint32_t qwen_weight_supports_metal4 = 1;
const uint32_t qwen_gemm_batched_tile_n = 64;
const uint32_t qwen_gemm_batched_tile_k = 32;
const char qwen_weight_format[] = "q4_k_m";
const char qwen_metallib_path[] = MOIRAE_METALLIB_PATH;
const char qwen_metallib_metal4_path[] = MOIRAE_METALLIB_METAL4_PATH;

const char qwen_embed_kernel_name[] = "qwen_embed_q4_k_m";
const char qwen_embed_batched_kernel_name[] = "qwen_embed_q4_k_m_batched";
const char qwen_gemv_kernel_name[] = "qwen_gemv_q4_k_m";
const char qwen_gemm_batched_kernel_name[] = "qwen_gemm_q4_k_m_batched";
const char qwen_gemm_batched_metal4_kernel_name[] = "qwen_gemm_q4_k_m_batched_metal4";
const char* const qwen_gemm_batched_metal4_direct_kernel_name = 0;
