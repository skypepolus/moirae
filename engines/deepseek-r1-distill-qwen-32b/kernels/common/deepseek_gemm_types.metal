struct block_q8_0 {
    half   d;       // Delta quantization scale (FP16)
    int8_t qs[32];  // 32 x 8-bit signed quantized weights
};
