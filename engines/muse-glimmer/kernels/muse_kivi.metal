/* Each global plane begins with the mutable FP16 ring. Packed blocks follow
 * in (time group, head) order. Muse's SIMD lanes read adjacent channels. */
kernel void muse_kivi_pack_keys(
    device half *keys [[buffer(0)]],
    device const half *incoming [[buffer(1)]],
    constant MuseCacheAppendParams &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint d = group.x, channel = d % KIVI_GROUP;
    const uint tile = p.first_position / KIVI_GROUP + group.y;
    device KiviBlock *blocks = (device KiviBlock *)(
        keys + KIVI_GROUP * MUSE_KV_WIDTH);
    device KiviBlock &block = blocks[tile * MUSE_KV_HEADS + d / KIVI_GROUP];
    float4 x;
    for (uint i = 0; i < 4; ++i) {
        const uint slot = lane + i * 32;
        const uint t = tile * KIVI_GROUP + slot;
        x[i] = t < p.first_position
            ? keys[slot * MUSE_KV_WIDTH + d]
            : incoming[(t - p.first_position) * MUSE_KV_WIDTH + d];
    }
    const half2 range = kivi_range(x);
    if (!lane) block.affine[channel] = range;
    const uchar4 codes = kivi_codes(x, range);
    for (uint i = 0; i < 4; ++i)
        block.codes[lane + i * 32][channel] = codes[i];
}

kernel void muse_kivi_append(
    device half4 *keys [[buffer(0)]],
    device half4 *values [[buffer(1)]],
    device const half4 *new_keys [[buffer(2)]],
    device const half4 *new_values [[buffer(3)]],
    constant MuseCacheAppendParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint stride = MUSE_KV_WIDTH / 4;
    const uint i = group.x, head = group.y, d = head * 32 + lane;
    const uint t = p.first_position + i;
    const uint slot = (t % KIVI_GROUP) * stride + d;
    if (t >= KIVI_GROUP) {
        const uint expired = t - KIVI_GROUP;
        const float4 x = float4(i < KIVI_GROUP
            ? values[slot] : new_values[(i - KIVI_GROUP) * stride + d]);
        device KiviBlock *blocks = (device KiviBlock *)(values + KIVI_GROUP * stride);
        device KiviBlock &block = blocks[expired / KIVI_GROUP * MUSE_KV_HEADS + head];
        const uint row = expired % KIVI_GROUP;
        const half2 range = kivi_range(x);
        if (!lane) block.affine[row] = range;
        *(device uchar4 *)(block.codes[row] + lane * 4) = kivi_codes(x, range);
    }
    /* Only the group that read the old slot may overwrite it. Later wraps
     * within this chunk read exclusively from the immutable incoming rows. */
    if (i < KIVI_GROUP) {
        const uint last = i + (p.tokens - 1 - i) / KIVI_GROUP * KIVI_GROUP;
        keys[slot] = new_keys[last * stride + d];
        values[slot] = new_values[last * stride + d];
    }
}

static inline device const KiviBlock *muse_kivi_block(
    device const half *cache, uint t, uint head) {
    return (device const KiviBlock *)(cache + KIVI_GROUP * MUSE_KV_WIDTH)
        + t / KIVI_GROUP * MUSE_KV_HEADS + head;
}

template <bool Key>
static inline half4 muse_kivi_read4(
    device const half *cache, uint prior, uint t, uint head, uint d) {
    const uint row = t % KIVI_GROUP;
    if (Key ? t / KIVI_GROUP == prior / KIVI_GROUP : t + KIVI_GROUP >= prior)
        return *(device const half4 *)(cache + row * MUSE_KV_WIDTH + head * KIVI_GROUP + d);
    device const KiviBlock &block = *muse_kivi_block(cache, t, head);
    const float4 x = float4(*(device const uchar4 *)(block.codes[row] + d));
    if (Key) {
        const float4 a = float4(*(device const half4 *)(block.affine + d));
        const float4 b = float4(*(device const half4 *)(block.affine + d + 2));
        return half4(x * float4(a.xz, b.xz) + float4(a.yw, b.yw));
    }
    const float2 pair = float2(block.affine[row]);
    return half4(x * pair.x + pair.y);
}

template <bool Key>
static inline uint4 muse_kivi_read8(
    device const half *cache, uint prior, uint t, uint head, uint d) {
    return uint4(as_type<uint2>(muse_kivi_read4<Key>(cache, prior, t, head, d)),
                 as_type<uint2>(muse_kivi_read4<Key>(cache, prior, t, head, d + 4)));
}
