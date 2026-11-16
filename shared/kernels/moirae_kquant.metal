/* GGML K-quant decoding shared by the engines' Metal kernels (include after
 * `using namespace metal;`).
 *
 * Both formats store 256 weights per block:
 *   Q4_K (type 12, 144 bytes): FP16 d, FP16 dmin, 12 bytes holding a 6-bit
 *     scale and a 6-bit minimum for each of 8 sub-blocks of 32, then 4-bit
 *     values; weight = d * scale * q - dmin * minimum.
 *   Q6_K (type 14, 210 bytes): 6-bit values split into low nibbles and high
 *     bit pairs, 16 signed 8-bit scales for sub-blocks of 16, then FP16 d;
 *     weight = d * scale * (q - 32).
 * Kernels decode 32 consecutive weights at a time; `index` is the tensor
 * element index of the first one and must be a multiple of 32. */
constant uint KQ_Q4_K = 12, KQ_Q6_K = 14;

static inline void kq_decode32(device const uchar *weights, uint type, ulong index, thread float *out) {
    ulong block = index / 256;
    uint group = uint(index % 256) / 32;
    if (type == KQ_Q4_K) {
        device const uchar *base = weights + block * 144;
        device const uchar *scales = base + 4;
        float d = float(*(device const half *)base), dmin = float(*(device const half *)(base + 2));
        uint sc, m;
        if (group < 4) { sc = scales[group] & 63; m = scales[group + 4] & 63; }
        else {
            sc = (scales[group + 4] & 0xF) | ((scales[group - 4] >> 6) << 4);
            m = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        device const uchar *q = base + 16 + (group / 2) * 32;
        float scale = d * float(sc), offset = dmin * float(m);
        uint shift = (group & 1) * 4;
        for (uint l = 0; l < 32; ++l) out[l] = scale * float((q[l] >> shift) & 0xF) - offset;
    } else {
        device const uchar *base = weights + block * 210;
        uint part = group / 4, k = group % 4;
        device const uchar *ql = base + part * 64 + (k & 1) * 32;
        device const uchar *qh = base + 128 + part * 32;
        device const char *sc = (device const char *)(base + 192) + part * 8 + k * 2;
        float d = float(*(device const half *)(base + 208));
        uint shift = (k >> 1) * 4;
        for (uint l = 0; l < 32; ++l) {
            int q = int(((ql[l] >> shift) & 0xF) | (((qh[l] >> (2 * k)) & 3) << 4)) - 32;
            out[l] = d * float(sc[l / 16]) * float(q);
        }
    }
}

/* Dot product of 32 decoded weights with FP16 activations. */
static inline float kq_dot32(device const uchar *weights, uint type, ulong index, device const half *in) {
    float w[32];
    kq_decode32(weights, type, index, w);
    float sum = 0.0f;
    for (uint l = 0; l < 32; l += 4)
        sum += dot(float4(w[l], w[l + 1], w[l + 2], w[l + 3]), float4(*(device const half4 *)(in + l)));
    return sum;
}

/* One weight; for lookups such as the embedding. */
static inline float kq_value(device const uchar *weights, uint type, ulong index) {
    float w[32];
    kq_decode32(weights, type, index & ~31ul, w);
    return w[index & 31];
}
