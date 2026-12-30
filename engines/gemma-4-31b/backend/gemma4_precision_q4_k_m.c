#include "gemma4_precision.h"

const char gemma4_weight_format[] = "q4_k_m";
const uint32_t gemma4_weight_uses_type_arg = 1;
const char gemma4_embed_kernel_name[] = "gemma4_embed_q4_k_m_batched";
const char gemma4_gemm_kernel_name[] = "gemma4_gemm_q4_k_m_batched";