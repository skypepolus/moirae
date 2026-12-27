#include "granite_kivi.h"

/* K has one affine pair per channel over 128 positions. V has one per
 * position over 128 channels. Neither groups across heads. */
struct KiviBlock {
    half2 affine[KIVI_GROUP];
    uchar codes[KIVI_GROUP][KIVI_GROUP];
};
struct KiviPartial {
    float4 maximum, sum;
    float4 value[KIVI_GROUP];
};
static_assert(sizeof(KiviBlock) == KIVI_BLOCK_BYTES);
static_assert(sizeof(KiviPartial) == KIVI_PARTIAL_BYTES);

static inline half2 kivi_range(float4 x) {
    float lo = simd_min(min(min(x.x, x.y), min(x.z, x.w)));
    float hi = simd_max(max(max(x.x, x.y), max(x.z, x.w)));
    return half2((hi - lo) / 255.0f, lo);
}

static inline uchar4 kivi_codes(float4 x, half2 range) {
    if (range.x == 0.0h) return uchar4(0);
    return uchar4(clamp(floor((x - float(range.y)) / float(range.x) + 0.5f), 0.0f, 255.0f));
}

kernel void granite_kivi_pack_keys(
    device uchar *pool [[buffer(0)]], device const half *keys [[buffer(1)]],
    constant GraniteKiviParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint d = group.x * 4 + sg;
    uint head = d / KIVI_GROUP, channel = d % KIVI_GROUP;
    uint index = (p.prior / KIVI_GROUP + group.y) * GRANITE_KV_HEADS + head;
    device KiviBlock &block = ((device KiviBlock *)(pool + KIVI_TAIL_BYTES))[index];
    device const half *from = keys + (ulong)group.y * KIVI_GROUP * GRANITE_KV_WIDTH + d;
    float4 x;
    for (uint i = 0; i < 4; ++i) x[i] = float(from[(lane + i * 32) * GRANITE_KV_WIDTH]);
    half2 range = kivi_range(x);
    uchar4 codes = kivi_codes(x, range);
    if (!lane) block.affine[channel] = range;
    /* Consecutive lanes in the score pass own consecutive positions. */
    device uchar *dst = (device uchar *)block.codes + channel / 4 * 512 + channel % 4;
    for (uint i = 0; i < 4; ++i) dst[(lane + i * 32) * 4] = codes[i];
}

static inline void kivi_pack_v(device uchar *pool, uint position, uint head, uint lane, float4 x) {
    uint idx = position / KIVI_GROUP * GRANITE_KV_HEADS + head;
    device KiviBlock &block = ((device KiviBlock *)(pool + KIVI_TAIL_BYTES))[idx];
    uint t = position % KIVI_GROUP;
    half2 range = kivi_range(x);
    if (!lane) block.affine[t] = range;
    /* Interleave four positions for each channel: the decode value pass
     * reads four adjacent bytes per thread, contiguous across a SIMD group. */
    uchar4 q = kivi_codes(x, range);
    device uchar *dst = (device uchar *)block.codes + t / 4 * 512 + lane * 16 + t % 4;
    for (uint j = 0; j < 4; ++j) dst[j * 4] = q[j];
}

kernel void granite_kivi_pack_values(
    device uchar *pool [[buffer(0)]], device const half4 *values [[buffer(1)]],
    constant GraniteKiviParams &p [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = group + (p.prior > KIVI_GROUP ? p.prior - KIVI_GROUP : 0);
    kivi_pack_v(pool, t, head, lane, float4(values[(t * GRANITE_KV_HEADS + head) * 32 + lane]));
}

kernel void granite_kivi_tails(
    device half4 *keys [[buffer(0)]], device half4 *values [[buffer(1)]],
    device const half4 *staged_k [[buffer(2)]], device const half4 *staged_v [[buffer(3)]],
    constant GraniteKiviParams &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint t = p.prior + p.count - 1 - group;
    uint to = (t % KIVI_GROUP) * (GRANITE_KV_WIDTH / 4) + tid;
    uint from = t * (GRANITE_KV_WIDTH / 4) + tid;
    keys[to] = staged_k[from];
    values[to] = staged_v[from];
}

kernel void granite_kivi_push(
    device half4 *keys [[buffer(0)]], device half4 *values [[buffer(1)]],
    device const half4 *k [[buffer(2)]], device const half4 *v [[buffer(3)]],
    constant GraniteKiviParams &p [[buffer(4)]], uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint d = head * 32 + lane;
    uint slot = (p.prior % KIVI_GROUP) * (GRANITE_KV_WIDTH / 4) + d;
    if (p.prior >= KIVI_GROUP)
        kivi_pack_v((device uchar *)values, p.prior - KIVI_GROUP, head, lane, float4(values[slot]));
    values[slot] = v[d];
    keys[slot] = k[d];
}

static inline half4 kivi_read_k(device const KiviBlock &block, uint row, uint lane) {
    float4 a = float4(((device const half4 *)block.affine)[lane * 2]);
    float4 b = float4(((device const half4 *)block.affine)[lane * 2 + 1]);
    float4 codes = float4(((device const uchar4 *)block.codes)[lane * KIVI_GROUP + row]);
    return half4(codes * float4(a.xz, b.xz) + float4(a.yw, b.yw));
}

kernel void granite_kivi_expand(
    device half4 *staged_k [[buffer(0)]], device half4 *staged_v [[buffer(1)]],
    device const half4 *keys [[buffer(2)]], device const half4 *values [[buffer(3)]],
    constant GraniteKiviParams &p [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint row = t % KIVI_GROUP, block = t / KIVI_GROUP * GRANITE_KV_HEADS + tid / 32;
    uint pos = t * (GRANITE_KV_WIDTH / 4) + tid, slot = row * (GRANITE_KV_WIDTH / 4) + tid;
    device const KiviBlock *kb = (device const KiviBlock *)((device const uchar *)keys + KIVI_TAIL_BYTES);
    device const KiviBlock *vb = (device const KiviBlock *)((device const uchar *)values + KIVI_TAIL_BYTES);
    staged_k[pos] = t / KIVI_GROUP < p.prior / KIVI_GROUP ?
        kivi_read_k(kb[block], row, tid % 32) : keys[slot];
    if (t + KIVI_GROUP < p.prior) {
        float2 a = float2(vb[block].affine[row]);
        device const uchar *src = (device const uchar *)vb[block].codes +
                                  row / 4 * 512 + (tid % 32) * 16 + row % 4;
        float4 q = float4(src[0], src[4], src[8], src[12]);
        staged_v[pos] = half4(q * a.x + a.y);
    } else {
        staged_v[pos] = values[slot];
    }
}

kernel void granite_kivi_copy_state(
    device uint4 *dst_h [[buffer(0)]], device uint4 *dst_n [[buffer(1)]],
    device const uint4 *src_h [[buffer(2)]], device const uint4 *src_n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    dst_h[i] = src_h[i];
    dst_n[i] = src_n[i];
}

static inline float4 kivi_simd_sum(float4 x) {
    return float4(simd_sum(x.x), simd_sum(x.y), simd_sum(x.z), simd_sum(x.w));
}

static inline float4 kivi_simd_max(float4 x) {
    return float4(simd_max(x.x), simd_max(x.y), simd_max(x.z), simd_max(x.w));
}

/* One threadgroup per (range, KV head), sharing both streams across the
 * four queries. Only softmax partials leave the group, never unpacked KV. */
kernel void granite_kivi_split(
    device KiviPartial *partials [[buffer(0)]], device const half4 *q [[buffer(1)]],
    device const half *keys [[buffer(2)]], device const half *values [[buffer(3)]],
    device const half4 *k [[buffer(4)]], device const half *v [[buffer(5)]],
    constant GraniteKiviParams &p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint head = group.y, column = head * KIVI_GROUP + tid;
    device const KiviBlock *kb = (device const KiviBlock *)((device const uchar *)keys + KIVI_TAIL_BYTES);
    device const KiviBlock *vb = (device const KiviBlock *)((device const uchar *)values + KIVI_TAIL_BYTES);
    threadgroup float4 queries[4][32], scratch[4];
    threadgroup float shifts[4];
    threadgroup float4 weights[KIVI_GROUP];
    float4 peak(-1e30f), sum(0), acc(0), bias(0);
    const float4 query = float4(q[head * 128 + tid]);
    for (uint tile = group.x; tile <= p.prior / KIVI_GROUP; tile += p.splits) {
        uint base = tile * KIVI_GROUP, index = tile * GRANITE_KV_HEADS + head;
        uint n = min(KIVI_GROUP, p.prior + 1 - base);
        const bool quantized = tile < p.prior / KIVI_GROUP;
        float4 scale(1), lo(0);
        if (quantized) {
            float4 a = float4(((device const half4 *)kb[index].affine)[2 * lane]);
            float4 b = float4(((device const half4 *)kb[index].affine)[2 * lane + 1]);
            scale = float4(a.xz, b.xz);
            lo = float4(a.yw, b.yw);
        }
        queries[sg][lane] = query * scale;
        float shift = simd_sum(dot(query, lo));
        if (!lane) shifts[sg] = shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 score(-1e30f);
        if (tid < n) {
            float4 dots(0);
            device const uchar4 *packed_k = (device const uchar4 *)kb[index].codes;
            device const half4 *raw = base + tid == p.prior ? k + head * 32 :
                (device const half4 *)keys + (tid * GRANITE_KV_HEADS + head) * 32;
            #pragma unroll(4)
            for (uint i = 0; i < 32; ++i) {
                float4 x = quantized ? float4(packed_k[i * KIVI_GROUP + tid]) : float4(raw[i]);
                dots.x += dot(queries[0][i], x);
                dots.y += dot(queries[1][i], x);
                dots.z += dot(queries[2][i], x);
                dots.w += dot(queries[3][i], x);
            }
            score = (dots + float4(shifts[0], shifts[1], shifts[2], shifts[3])) * GRANITE_ATTENTION_SCALE;
        }
        float4 top = kivi_simd_max(score);
        if (!lane) scratch[sg] = top;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 next = max(peak, kivi_simd_max(lane < 4 ? scratch[lane] : float4(-1e30f)));
        float4 fade = exp(peak - next);
        peak = next;
        float4 w = tid < n ? exp(score - peak) : float4(0);
        sum = sum * fade + w;
        /* V has a single scale and offset for the whole row. Apply the
         * scale to its four weights once, and reduce the common bias once. */
        uint packed = min(n, max(p.prior, base + KIVI_GROUP) - (base + KIVI_GROUP));
        bias *= fade;
        if (tid < packed) {
            float2 affine = float2(vb[index].affine[tid]);
            bias += w * affine.y;
            w *= affine.x;
        }
        weights[tid] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc *= fade;
        device const uchar4 *codes = (device const uchar4 *)vb[index].codes;
        #pragma unroll(4)
        for (uint i = 0; i < (packed & ~3u); i += 4) {
            float4 x = float4(codes[i / 4 * KIVI_GROUP + tid]);
            acc += weights[i] * x.x + weights[i + 1] * x.y +
                   weights[i + 2] * x.z + weights[i + 3] * x.w;
        }
        for (uint i = packed & ~3u; i < packed; ++i)
            acc += weights[i] * float(codes[i / 4 * KIVI_GROUP + tid][i % 4]);
        if (packed < n) {
            uint end = min(n, p.prior - base);
            #pragma unroll(4)
            for (uint i = packed; i < end; ++i)
                acc += weights[i] * float(values[i * GRANITE_KV_WIDTH + column]);
            if (end < n) acc += weights[end] * float(v[column]);
        }
    }
    device KiviPartial &out = partials[head * p.splits + group.x];
    float4 sub = kivi_simd_sum(sum), shift = kivi_simd_sum(bias);
    if (!lane) {
        scratch[sg] = sub;
        queries[0][sg] = shift;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out.value[tid] = acc + kivi_simd_sum(lane < 4 ? queries[0][lane] : float4(0));
    if (!sg) {
        float4 total = kivi_simd_sum(lane < 4 ? scratch[lane] : float4(0));
        if (!lane) { out.maximum = peak; out.sum = total; }
    }
}

kernel void granite_kivi_merge(
    device half *out [[buffer(0)]], device const KiviPartial *partials [[buffer(1)]],
    constant GraniteKiviParams &p [[buffer(2)]], uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint groups = (KIVI_SPLITS + 31) / 32;
    threadgroup float4 weight[KIVI_SPLITS], tops[groups], sums[groups];
    threadgroup float4 accum[KIVI_MERGE_THREADS];
    partials += head * p.splits;
    float4 m = tid < p.splits ? partials[tid].maximum : float4(-1e30f);
    float4 top = kivi_simd_max(m);
    if (!lane && sg < groups) tops[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = kivi_simd_max(lane < groups ? tops[lane] : float4(-1e30f));
    float4 w = exp(m - top);
    if (tid < p.splits) weight[tid] = w;
    float4 subtotal = kivi_simd_sum(tid < p.splits ? partials[tid].sum * w : float4(0));
    if (!lane && sg < groups) sums[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = tid % KIVI_GROUP;
    float4 acc(0);
    for (uint i = tid / KIVI_GROUP; i < p.splits; i += 4)
        acc += weight[i] * partials[i].value[d];
    accum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= KIVI_GROUP) return;
    acc += accum[d + 128] + accum[d + 256] + accum[d + 384];
    float4 total = kivi_simd_sum(lane < groups ? sums[lane] : float4(0));
    half4 result = half4(acc / total);
    for (uint i = 0; i < 4; ++i) out[(head * 4 + i) * KIVI_GROUP + tid] = result[i];
}
