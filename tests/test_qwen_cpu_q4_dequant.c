#include "qwen_cpu_q4_dequant.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

static void store_half(uint8_t* bytes, uint16_t bits) {
    memcpy(bytes, &bits, sizeof(bits));
}

int main(void) {
    uint8_t q4_block[144] = {0};
    uint16_t output[256];
    store_half(q4_block, 0x3c00);
    q4_block[4] = 1;
    q4_block[5] = 2;
    memset(q4_block + 16, 0x21, 128);

    assert(qwen_cpu_dequantize_q4_k_m(q4_block, 12, 1, 256, output) == 0);
    assert(output[0] == 0x3c00);
    assert(output[32] == 0x4400);
    assert(qwen_cpu_dequantize_q4_k_m(q4_block, 12, 1, 255, output) != 0);
    assert(qwen_cpu_dequantize_q4_k_m(q4_block, 0, 1, 256, output) != 0);

    uint8_t q6_block[210] = {0};
    store_half(q6_block + 208, 0x3c00);
    q6_block[0] = 0x21;
    q6_block[32] = 0x03;
    q6_block[128] = 0x04;
    q6_block[192] = 1;
    q6_block[194] = 3;
    q6_block[196] = 2;

    assert(qwen_cpu_dequantize_q4_k_m(q6_block, 14, 1, 256, output) == 0);
    assert(output[0] == 0xcfc0);
    assert(output[32] == 0xd0e0);
    assert(output[64] == 0xd380);

    return 0;
}
