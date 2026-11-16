#include <metal_stdlib>
#include "bitnet_config.h"
using namespace metal;

/* Mirrors BnParams in include/bitnet_metal.h. */
struct Params {
    ulong position;
    uint n;
    uint rows, cols;
    uint layer;
    float scale;
    float eps;
    uint tokens;
};

/* Every kernel works on a chunk of p.tokens consecutive tokens: decoding uses
 * one, prefill many. Buffers hold one vector per token, and each token's
 * arithmetic is the same whatever the chunk size, so results do not depend on it. */

/* Reduces one value per thread across a threadgroup of up to 256 threads. */
#define GROUP_REDUCE(value, lane, width, partial, SIMD, COMBINE) \
    value = SIMD(value); \
    if ((lane & 31) == 0) partial[lane >> 5] = value; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (lane == 0) { float total = partial[0]; for (uint g = 1; g < (width + 31) / 32; ++g) total = COMBINE(total, partial[g]); partial[0] = total; } \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define PLUS(a, b) ((a) + (b))

/* Activations are FP32 throughout; only the embedding matrix is FP16. */
kernel void bn_embed(device float *out [[buffer(0)]], device const half *weights [[buffer(1)]],
                     device const uint *ids [[buffer(2)]], constant Params &p [[buffer(8)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < BN_HIDDEN && gid.y < p.tokens)
        out[gid.y * BN_HIDDEN + gid.x] = float(weights[(ulong)ids[gid.y] * BN_HIDDEN + gid.x]);
}

kernel void bn_rmsnorm(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                       device const float *weight [[buffer(2)]], constant Params &p [[buffer(8)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    uint width = size.x;
    if (group.y >= p.tokens) return;
    in += group.y * p.n; out += group.y * p.n;
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += width) sum += in[i] * in[i];
    threadgroup float partial[8];
    GROUP_REDUCE(sum, lane, width, partial, simd_sum, PLUS)
    float scale = rsqrt(partial[0] / float(p.n) + p.eps);
    for (uint i = lane; i < p.n; i += width) out[i] = in[i] * scale * weight[i];
}

/* BitNet activation quantization: 8 bits, scaled by the vector's largest
 * magnitude. The result is written as bit planes, planes[w][b] holding bit b
 * of the two's-complement values of columns 32w .. 32w + 31, and each
 * token's step receives the value of one quantization step. */
kernel void bn_quantize(device uint *planes [[buffer(0)]], device float *step [[buffer(1)]],
                        device const float *in [[buffer(2)]], constant Params &p [[buffer(8)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    uint width = size.x;
    if (group.y >= p.tokens) return;
    in += group.y * p.n; planes += group.y * (p.n / BN_MASK_BITS) * BN_PLANES;
    float largest = 0.0f;
    for (uint i = lane; i < p.n; i += width) largest = max(largest, abs(in[i]));
    threadgroup float partial[8];
    GROUP_REDUCE(largest, lane, width, partial, simd_max, max)
    float scale = 127.0f / max(partial[0], 1e-5f);
    uint words = p.n / BN_MASK_BITS;
    for (uint word = lane; word < words; word += width) {
        uint bits[BN_PLANES] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint j = 0; j < BN_MASK_BITS; ++j) {
            uint value = uint(int(clamp(rint(in[word * BN_MASK_BITS + j] * scale), -128.0f, 127.0f))) & 0xFFu;
            for (uint b = 0; b < BN_PLANES; ++b) bits[b] |= ((value >> b) & 1u) << j;
        }
        for (uint b = 0; b < BN_PLANES; ++b) planes[word * BN_PLANES + b] = bits[b];
    }
    if (lane == 0) step[group.y] = 1.0f / scale;
}

/* out[rows] = (ternary W . quantized in) x step x p.scale, in exact integer
 * arithmetic: for each bit plane, the +1 columns minus the -1 columns with
 * that bit set are counted with popcount and weighted by the bit's value
 * (-128 for the sign bit). One SIMD group per row and token, lanes splitting
 * the row's 32-column groups; p.cols is the number of groups per row. */
kernel void bn_gemv_ternary(device float *out [[buffer(0)]], device const uint *planes [[buffer(1)]],
                            device const float *step [[buffer(2)]], device const uint2 *weights [[buffer(3)]],
                            constant Params &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    /* Tokens along x, so that neighbouring groups read the same weight row. */
    uint token = group.x, row = group.y;
    if (row >= p.rows || token >= p.tokens) return;
    planes += token * p.cols * BN_PLANES;
    device const uint2 *masks = weights + (ulong)row * p.cols;
    int sum = 0;
    for (uint word = lane; word < p.cols; word += 32) {
        uint2 m = masks[word];
        device const uint *bits = planes + word * BN_PLANES;
        for (uint b = 0; b < BN_PLANES - 1; ++b)
            sum += (int(popcount(m.x & bits[b])) - int(popcount(m.y & bits[b]))) << b;
        sum -= (int(popcount(m.x & bits[BN_PLANES - 1])) - int(popcount(m.y & bits[BN_PLANES - 1]))) << (BN_PLANES - 1);
    }
    sum = simd_sum(sum);
    if (lane == 0) out[token * p.rows + row] = float(sum) * step[token] * p.scale;
}

/* Output projection: FP16 logits = FP16 W[rows, cols] x FP32 in. */
kernel void bn_gemv_f16(device half *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        device const half *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                        uint width [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    float sum = 0.0f;
    device const half *row_weights = weights + (ulong)row * p.cols;
    for (uint col = lane * 4; col < p.cols; col += width * 4)
        sum += dot(float4(*(device const half4 *)(row_weights + col)), *(device const float4 *)(in + col));
    threadgroup float partial[8];
    GROUP_REDUCE(sum, lane, width, partial, simd_sum, PLUS)
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void bn_add(device float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                   constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) a[i] += b[i];
}

/* MLP activation: relu(gate)^2 x up for BitNet b1.58, silu(gate) x up otherwise. */
kernel void bn_activation(device float *out [[buffer(0)]], device const float *gate [[buffer(1)]],
                          device const float *up [[buffer(2)]], constant Params &p [[buffer(8)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
#if BN_RELU2
    float g = max(gate[i], 0.0f);
    out[i] = g * g * up[i];
#else
    out[i] = gate[i] / (1.0f + exp(-gate[i])) * up[i];
#endif
}

/* RoPE in place on the query heads and the key heads: dimension d pairs with d + 64. */
kernel void bn_rope(device float *q [[buffer(0)]], device float *k [[buffer(1)]],
                    constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    const uint half_dim = BN_HEAD_DIM / 2;
    uint index = gid.x;
    if (index >= (BN_HEADS + BN_KV_HEADS) * half_dim || gid.y >= p.tokens) return;
    q += gid.y * (BN_HEADS * BN_HEAD_DIM); k += gid.y * BN_KV_WIDTH;
    uint head = index / half_dim, pair = index % half_dim;
    float angle = float(p.position + gid.y) * pow(BN_ROPE_THETA, -float(pair) / float(half_dim));
    float c = cos(angle), s = sin(angle);
    device float *x = head < BN_HEADS ? q + head * BN_HEAD_DIM : k + (head - BN_HEADS) * BN_HEAD_DIM;
    float a = x[pair], b = x[pair + half_dim];
    x[pair] = a * c - b * s;
    x[pair + half_dim] = b * c + a * s;
}

/* Cache layout: [layer][token][key (KV width), value (KV width)], FP32. */
static inline ulong cache_index(uint layer, ulong token) {
    return ((ulong)layer * BN_CONTEXT + token) * BN_KV_CACHE_VALUES;
}

kernel void bn_kv_append(device float *cache [[buffer(0)]], device const float *key [[buffer(1)]],
                         device const float *value [[buffer(2)]], constant Params &p [[buffer(8)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, token = gid.y;
    if (i >= BN_KV_CACHE_VALUES || token >= p.tokens) return;
    cache[cache_index(p.layer, p.position + token) + i] =
        i < BN_KV_WIDTH ? key[token * BN_KV_WIDTH + i] : value[token * BN_KV_WIDTH + i - BN_KV_WIDTH];
}

/* Chunk token q, at position p.position + q, sees the tokens up to and
 * including itself: scores[q][head][token]. */
kernel void bn_attention_scores(device float *scores [[buffer(0)]], device const float *q [[buffer(1)]],
                                device const float *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint span = uint(p.position) + p.tokens;  /* tokens visible to the chunk's last token */
    if (gid.x >= BN_HEADS * span || gid.y >= p.tokens) return;
    uint head = gid.x / span;
    ulong token = gid.x % span;
    if (token > p.position + gid.y) return;
    device const float4 *query = (device const float4 *)(q + (gid.y * BN_HEADS + head) * BN_HEAD_DIM);
    device const float4 *key = (device const float4 *)(
        cache + cache_index(p.layer, token) + (head / (BN_HEADS / BN_KV_HEADS)) * BN_HEAD_DIM);
    float sum = 0.0f;
    for (uint i = 0; i < BN_HEAD_DIM / 4; ++i) sum += dot(query[i], key[i]);
    scores[((ulong)gid.y * BN_HEADS + head) * BN_CONTEXT + token] = sum * BN_ATTENTION_SCALE;
}

/* One SIMD group per (head, chunk token) normalizes its scores in place. */
kernel void bn_attention_softmax(device float *scores [[buffer(0)]], constant Params &p [[buffer(8)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint head = group.x;
    if (head >= BN_HEADS || group.y >= p.tokens) return;
    ulong visible = p.position + group.y + 1;
    device float *row = scores + ((ulong)group.y * BN_HEADS + head) * BN_CONTEXT;
    float maximum = -INFINITY;
    for (ulong t = lane; t < visible; t += 32) maximum = max(maximum, row[t]);
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (ulong t = lane; t < visible; t += 32) { float e = exp(row[t] - maximum); row[t] = e; sum += e; }
    float inverse = 1.0f / simd_sum(sum);
    for (ulong t = lane; t < visible; t += 32) row[t] *= inverse;
}

/* One SIMD group per (head, four value dimensions, chunk token); lanes split the visible tokens. */
kernel void bn_attention_values(device float *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                                device const float *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (group.x >= BN_HEADS * (BN_HEAD_DIM / 4) || group.y >= p.tokens) return;
    uint head = group.x / (BN_HEAD_DIM / 4), chunk = group.x % (BN_HEAD_DIM / 4);
    ulong visible = p.position + group.y + 1;
    device const float *row = scores + ((ulong)group.y * BN_HEADS + head) * BN_CONTEXT;
    out += group.y * (BN_HEADS * BN_HEAD_DIM);
    uint value = BN_KV_WIDTH + (head / (BN_HEADS / BN_KV_HEADS)) * BN_HEAD_DIM + chunk * 4;
    float4 sum = float4(0.0f);
    for (ulong t = lane; t < visible; t += 32)
        sum += row[t] * *(device const float4 *)(cache + cache_index(p.layer, t) + value);
    sum = float4(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (lane == 0) *(device float4 *)(out + head * BN_HEAD_DIM + chunk * 4) = sum;
}

/* One threadgroup; every lane scans a stride of the logits. Ties go to the lowest index. */
kernel void bn_argmax(device uint *out [[buffer(0)]], device const half *logits [[buffer(1)]],
                      constant Params &p [[buffer(8)]], uint lane [[thread_index_in_threadgroup]],
                      uint width [[threads_per_threadgroup]]) {
    threadgroup float best_value[256];
    threadgroup uint best_index[256];
    float best = -INFINITY; uint index = 0xFFFFFFFFu;
    for (uint i = lane; i < p.n; i += width) if (float(logits[i]) > best) { best = float(logits[i]); index = i; }
    best_value[lane] = best; best_index[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;
    for (uint l = 1; l < width; ++l)
        if (best_value[l] > best || (best_value[l] == best && best_index[l] < index)) {
            best = best_value[l]; index = best_index[l];
        }
    out[0] = index;
}
