#include "qwen_cpu_q4_dequant.h"

#include <stddef.h>
#include <string.h>

enum {
    QWEN_GGML_TYPE_Q4_K = 12,
    QWEN_GGML_TYPE_Q6_K = 14,
    QWEN_K_BLOCK = 256,
    QWEN_K_GROUP = 32
};

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} QwenBlockQ4K;

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} QwenBlockQ6K;

_Static_assert(sizeof(QwenBlockQ4K) == 144, "Q4_K block layout mismatch");
_Static_assert(sizeof(QwenBlockQ6K) == 210, "Q6_K block layout mismatch");

static float qwen_half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float)value;
}

static uint16_t qwen_float_to_half(float value) {
    _Float16 half_value = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &half_value, sizeof(bits));
    return bits;
}

static void qwen_q4_k_scale_min(
    const uint8_t* scales,
    uint32_t group,
    uint32_t* scale,
    uint32_t* minimum
) {
    if (group < 4) {
        *scale = scales[group] & 63;
        *minimum = scales[group + 4] & 63;
        return;
    }

    *scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
    *minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
}

static void qwen_dequantize_q4_k(
    const QwenBlockQ4K* block,
    uint16_t* output
) {
    float d = qwen_half_to_float(block->d);
    float dmin = qwen_half_to_float(block->dmin);

    for (uint32_t group = 0; group < 8; ++group) {
        uint32_t scale;
        uint32_t minimum;
        qwen_q4_k_scale_min(block->scales, group, &scale, &minimum);

        for (uint32_t lane = 0; lane < QWEN_K_GROUP; ++lane) {
            uint32_t packed = block->qs[(group / 2) * QWEN_K_GROUP + lane];
            uint32_t quant = (group & 1) ? packed >> 4 : packed & 15;
            float value = d * (float)scale * (float)quant -
                          dmin * (float)minimum;
            output[group * QWEN_K_GROUP + lane] = qwen_float_to_half(value);
        }
    }
}

static void qwen_dequantize_q6_k(
    const QwenBlockQ6K* block,
    uint16_t* output
) {
    float d = qwen_half_to_float(block->d);

    for (uint32_t group = 0; group < 8; ++group) {
        uint32_t half_block = group / 4;
        uint32_t group_in_half = group % 4;

        for (uint32_t lane = 0; lane < QWEN_K_GROUP; ++lane) {
            uint32_t ql_index = half_block * 64 + lane +
                                ((group_in_half & 1) ? 32 : 0);
            uint32_t ql = block->ql[ql_index];
            uint32_t qh = block->qh[half_block * 32 + lane];
            uint32_t quant = (group_in_half < 2) ? ql & 15 : ql >> 4;
            quant |= ((qh >> (2 * group_in_half)) & 3) << 4;
            int32_t signed_quant = (int32_t)quant - 32;
            uint32_t scale_index = half_block * 8 + group_in_half * 2 +
                                   lane / 16;
            float value = d * (float)block->scales[scale_index] *
                          (float)signed_quant;
            output[group * QWEN_K_GROUP + lane] = qwen_float_to_half(value);
        }
    }
}

int qwen_cpu_dequantize_q4_k_m(
    const uint8_t* weights,
    uint32_t weight_type,
    uint32_t rows,
    uint32_t columns,
    uint16_t* output
) {
    if (!weights || !output || !rows || !columns ||
        columns % QWEN_K_BLOCK != 0 ||
        (weight_type != QWEN_GGML_TYPE_Q4_K &&
         weight_type != QWEN_GGML_TYPE_Q6_K)) {
        return -1;
    }

    uint32_t blocks_per_row = columns / QWEN_K_BLOCK;
    size_t block_size = weight_type == QWEN_GGML_TYPE_Q4_K
        ? sizeof(QwenBlockQ4K)
        : sizeof(QwenBlockQ6K);
    if ((size_t)rows > SIZE_MAX / columns / sizeof(*output) ||
        (size_t)rows > SIZE_MAX / blocks_per_row / block_size) {
        return -1;
    }

    for (uint32_t row = 0; row < rows; ++row) {
        const uint8_t* row_weights =
            weights + (size_t)row * blocks_per_row * block_size;
        uint16_t* row_output = output + (size_t)row * columns;

        for (uint32_t block_index = 0; block_index < blocks_per_row;
             ++block_index) {
            if (weight_type == QWEN_GGML_TYPE_Q4_K) {
                const QwenBlockQ4K* block =
                    (const QwenBlockQ4K*)row_weights +
                    block_index;
                qwen_dequantize_q4_k(
                    block, row_output + (size_t)block_index * QWEN_K_BLOCK);
            } else {
                const QwenBlockQ6K* block =
                    (const QwenBlockQ6K*)row_weights +
                    block_index;
                qwen_dequantize_q6_k(
                    block, row_output + (size_t)block_index * QWEN_K_BLOCK);
            }
        }
    }

    return 0;
}
