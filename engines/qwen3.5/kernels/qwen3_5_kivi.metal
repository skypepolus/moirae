#include "../../../include/kivi_g128.h"

struct Q35CacheAppendParams {
    uint kv_heads, head_dim, first_position, tokens;
};

kernel void q35_kivi_pack_keys(
    device half *keys [[buffer(0)]], device const half *incoming [[buffer(1)]],
    constant Q35CacheAppendParams &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint width = p.kv_heads * p.head_dim;
    const uint d = group.x, channel = d % KIVI_GROUP;
    const uint tile = p.first_position / KIVI_GROUP + group.y;
    device KiviBlock *blocks = (device KiviBlock *)(keys + KIVI_GROUP * width);
    device KiviBlock &block = blocks[tile * (width / KIVI_GROUP) + d / KIVI_GROUP];
    float4 x;
    for (uint i = 0; i < 4; ++i) {
        const uint slot = lane + i * 32, t = tile * KIVI_GROUP + slot;
        x[i] = t < p.first_position ? keys[slot * width + d]
                                   : incoming[(t - p.first_position) * width + d];
    }
    const half2 range = kivi_range(x);
    if (!lane) block.affine[channel] = range;
    const uchar4 codes = kivi_codes(x, range);
    for (uint i = 0; i < 4; ++i) block.codes[lane + i * 32][channel] = codes[i];
}

kernel void q35_kivi_append(
    device half4 *keys [[buffer(0)]], device half4 *values [[buffer(1)]],
    device const half4 *new_keys [[buffer(2)]], device const half4 *new_values [[buffer(3)]],
    constant Q35CacheAppendParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint stride = p.kv_heads * p.head_dim / 4;
    const uint i = group.x, block_index = group.y, d = block_index * 32 + lane;
    const uint t = p.first_position + i, slot = (t % KIVI_GROUP) * stride + d;
    if (t >= KIVI_GROUP) {
        const uint expired = t - KIVI_GROUP;
        const float4 x = float4(i < KIVI_GROUP ? values[slot]
                                              : new_values[(i - KIVI_GROUP) * stride + d]);
        device KiviBlock *blocks = (device KiviBlock *)(values + KIVI_GROUP * stride);
        device KiviBlock &block = blocks[expired / KIVI_GROUP * (stride / 32) + block_index];
        const uint row = expired % KIVI_GROUP;
        const half2 range = kivi_range(x);
        if (!lane) block.affine[row] = range;
        *(device uchar4 *)(block.codes[row] + lane * 4) = kivi_codes(x, range);
    }
    // The first wrap reads the old V slot; only its thread may replace that slot.
    if (i < KIVI_GROUP) {
        const uint last = i + (p.tokens - 1 - i) / KIVI_GROUP * KIVI_GROUP;
        keys[slot] = new_keys[last * stride + d];
        values[slot] = new_values[last * stride + d];
    }
}

template <bool Key>
static inline half4 q35_kivi_read4(
    device const half *cache, device const half *incoming, uint prior, uint t,
    uint width, uint dimension) {
    if (t >= prior) return *(device const half4 *)(incoming + (t - prior) * width + dimension);
    const uint row = t % KIVI_GROUP;
    if (Key ? t / KIVI_GROUP == prior / KIVI_GROUP : t + KIVI_GROUP >= prior)
        return *(device const half4 *)(cache + row * width + dimension);
    device const KiviBlock *blocks = (device const KiviBlock *)(cache + KIVI_GROUP * width);
    device const KiviBlock &block = blocks[t / KIVI_GROUP * (width / KIVI_GROUP) + dimension / KIVI_GROUP];
    const uint d = dimension % KIVI_GROUP;
    const float4 x = float4(*(device const uchar4 *)(block.codes[row] + d));
    if (Key) {
        const float4 a = float4(*(device const half4 *)(block.affine + d));
        const float4 b = float4(*(device const half4 *)(block.affine + d + 2));
        return half4(x * float4(a.xz, b.xz) + float4(a.yw, b.yw));
    }
    const float2 range = float2(block.affine[row]);
    return half4(x * range.x + range.y);
}

/* Dense FP16 keys and values of the `first_position` positions before a prefill chunk, as attention reads
 * them (q35_kivi_read4): a threadgroup to a position, a thread to four channels of both planes. */
kernel void q35_kivi_expand(
    device half4 *dense_keys [[buffer(0)]], device half4 *dense_values [[buffer(1)]],
    device const half *keys [[buffer(2)]], device const half *values [[buffer(3)]],
    constant Q35CacheAppendParams &p [[buffer(4)]],
    uint position [[threadgroup_position_in_grid]], uint four [[thread_index_in_threadgroup]]) {
    const uint width = p.kv_heads * p.head_dim;
    if (four >= width / 4) return;
    const ulong at = (ulong)position * (width / 4) + four;
    dense_keys[at] = q35_kivi_read4<true>(keys, keys, p.first_position, position, width, four * 4);
    dense_values[at] = q35_kivi_read4<false>(values, values, p.first_position, position, width, four * 4);
}

template <bool Key>
static inline uint4 q35_kivi_read8(
    device const half *cache, device const half *incoming, uint prior, uint t,
    uint width, uint dimension) {
    return uint4(as_type<uint2>(q35_kivi_read4<Key>(cache, incoming, prior, t, width, dimension)),
                 as_type<uint2>(q35_kivi_read4<Key>(cache, incoming, prior, t, width, dimension + 4)));
}

static inline float q35_kivi_value(
    device const half *cache, device const half *incoming, uint prior, uint t,
    uint width, uint dimension) {
    if (t >= prior) return float(incoming[(t - prior) * width + dimension]);
    const uint row = t % KIVI_GROUP;
    if (t + KIVI_GROUP >= prior) return float(cache[row * width + dimension]);
    device const KiviBlock *blocks = (device const KiviBlock *)(cache + KIVI_GROUP * width);
    device const KiviBlock &block = blocks[t / KIVI_GROUP * (width / KIVI_GROUP) + dimension / KIVI_GROUP];
    const float2 range = float2(block.affine[row]);
    return float(half(float(block.codes[row][dimension % KIVI_GROUP]) * range.x + range.y));
}
