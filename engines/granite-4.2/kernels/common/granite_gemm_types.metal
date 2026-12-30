struct block_q8_0 {
    half   d;       // Delta quantization scale (FP16)
    int8_t qs[32];  // 32 x 8-bit signed quantized weights
};

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

#if defined(GRANITE_30B_KIVI8_G128) || defined(MUSE_KIVI) || defined(Q35_KIVI)
/* A 144-byte Q4_K block keeps its header 16-byte aligned. Unpack the
 * lane's two scales and minima as four packed bytes before widening. */
static inline float q4_k_gemv_lane_words(
    device const block_q4_K *row, device const half *x, uint blocks, uint lane) {
    const uint pair = (lane % 16) / 4;
    const uint shift = (pair & 1u) * 16;
    const uint element = (lane % 4) * 8;
    float sum = 0.0f;
    #pragma unroll(4)
    for (uint index = lane / 16; index < blocks; index += 2) {
        device const block_q4_K &block = row[index];
        const uint4 header = *(device const uint4 *)&block;
        const float2 d_dmin = float2(as_type<half2>(header.x));
        uint sm = ((header.y >> shift) & 0xffffu) | ((header.z >> shift) << 16);
        const uint h = header.w >> shift;
        sm = pair < 2 ? sm & 0x3f3f3f3fu :
            ((sm >> 2) & 0x30303030u) | (h & 0x0f0fu) | ((h & 0xf0f0u) << 12);
        float4 scales = d_dmin.xxyy * float4(as_type<uchar4>(sm));
        const uint2 packed = *(device const uint2 *)(block.qs + pair * 32 + element);
        const uint2 lo = packed & 0x0f0f0f0fu;
        // Keep the high nibbles in place and divide their shared scale once.
        const uint2 hi = packed & 0xf0f0f0f0u;
        scales.y *= 0.0625f;
        const half4 w00 = half4(scales.x * float4(as_type<uchar4>(lo.x)) - scales.z);
        const half4 w01 = half4(scales.x * float4(as_type<uchar4>(lo.y)) - scales.z);
        const half4 w10 = half4(scales.y * float4(as_type<uchar4>(hi.x)) - scales.w);
        const half4 w11 = half4(scales.y * float4(as_type<uchar4>(hi.y)) - scales.w);
        const uint k = index * 256 + pair * 64 + element;
        sum += dot(float4(w00), float4(*(device const packed_half4 *)(x + k))) +
               dot(float4(w01), float4(*(device const packed_half4 *)(x + k + 4))) +
               dot(float4(w10), float4(*(device const packed_half4 *)(x + k + 32))) +
               dot(float4(w11), float4(*(device const packed_half4 *)(x + k + 36)));
    }
    return sum;
}
#endif
