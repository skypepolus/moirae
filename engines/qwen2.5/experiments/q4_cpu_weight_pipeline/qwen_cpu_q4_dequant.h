#ifndef QWEN_CPU_Q4_DEQUANT_H
#define QWEN_CPU_Q4_DEQUANT_H

#include <stdint.h>

int qwen_cpu_dequantize_q4_k_m(
    const uint8_t* weights,
    uint32_t weight_type,
    uint32_t rows,
    uint32_t columns,
    uint16_t* output
);

#endif
