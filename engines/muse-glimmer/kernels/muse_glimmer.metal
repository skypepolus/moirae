#include <metal_stdlib>
using namespace metal;
#include "common/granite_gemm_types.metal"
#include "muse_config.h"

struct MuseAttentionPrepParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint rotary;
    uint first_position;
    uint tokens;
    uint window;
    float eps;
    float theta;
};

struct MuseAttentionParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint first_position;
    uint tokens;
    uint window;
};

struct MuseSplitParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint first_position;
    uint tokens;
    uint splits;
    uint chunk;
    uint window;
};

struct MuseNormParams {
    uint width;
    uint tokens;
    float eps;
};

struct MuseSandwichParams {
    uint width;
    float post_eps;
    float next_eps;
};

struct MuseCacheAppendParams {
    uint kv_heads;
    uint head_dim;
    uint first_position;
    uint tokens;
    uint cache_capacity;
};

struct MuseSoftcapParams {
    float multiplier;
    float cap;
    uint values;
};

struct MuseGemvParams {
    uint k;
    uint n;
};

struct MuseVisionRmsParams {
    uint rows;
    uint width;
    float eps;
};

struct MuseVisionPackParams {
    uint tokens;
    uint width;
    uint head_dim;
};

struct MuseCopyRowsParams {
    uint tokens;
    uint width;
};

/*
 * Muse's model is all Q4_K. This is the established Granite/Qwen Q4_K decode
 * shape without its Q6_K branch or runtime type selection, which lets Metal
 * lower the kernel for the full 16-weight lane path with fewer live registers.
 */
kernel void muse_gemv_q4_k(
    device half *y [[buffer(0)]],
    device const half *x [[buffer(1)]],
    device const uchar *weights [[buffer(2)]],
    constant MuseGemvParams &p [[buffer(3)]],
    uint threadgroup_row [[threadgroup_position_in_grid]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = threadgroup_row * 4 + simd_index;
    if (row >= p.n) return;
    const uint blocks_per_row = p.k / 256;
    device const block_q4_K *row_weights =
        (device const block_q4_K *)(
            weights + (ulong)row * blocks_per_row * 144);
#ifdef MUSE_KIVI
    const float lane_sum = q4_k_gemv_lane_words(row_weights, x, blocks_per_row, lane);
#else
    float lane_sum = 0.0f;
    const uint block_offset = lane / 16;
    const uint lane16 = lane % 16;
    const uint pair = lane16 / 4;
    const uint element = (lane16 % 4) * 8;
    const uint group = pair * 2;
    const bool low = group < 4;
    const uint low_offset = low ? group : group + 4;
    const uint mid_offset = low ? group + 4 : group - 4;
    const uint low_mask = low ? 63u : 15u;
    const uint high_mask = low ? 0u : 0x30u;
    const uint min_shift = low ? 0u : 4u;
    for (uint block = 0; block < blocks_per_row; block += 2) {
        const uint index = block + block_offset;
        if (index >= blocks_per_row) continue;
        device const block_q4_K &current = row_weights[index];
        const float2 d_dmin =
            float2(*(device const packed_half2 *)&current.d);
        const uint lo =
            *(device const ushort *)(current.scales + low_offset);
        const uint mid =
            *(device const ushort *)(current.scales + mid_offset);
        const uint hi =
            *(device const ushort *)(current.scales + group);
        const uint mins = (low ? mid : lo) >> min_shift;
        const float scale0 = d_dmin.x * float(
            (lo & low_mask) | ((mid >> 2) & high_mask));
        const float min0 = d_dmin.y * float(
            (mins & low_mask) | ((hi >> 2) & high_mask));
        const float scale1 = d_dmin.x * float(
            ((lo >> 8) & low_mask) | ((mid >> 10) & high_mask));
        const float min1 = d_dmin.y * float(
            ((mins >> 8) & low_mask) | ((hi >> 10) & high_mask));
        const uint4 packed0 = uint4(
            *(device const packed_uchar4 *)(
                current.qs + pair * 32 + element));
        const uint4 packed1 = uint4(
            *(device const packed_uchar4 *)(
                current.qs + pair * 32 + element + 4));
        const half4 w00 = half4(
            scale0 * float4(packed0 & 15u) - min0);
        const half4 w01 = half4(
            scale0 * float4(packed1 & 15u) - min0);
        const half4 w10 = half4(
            scale1 * float4(packed0 >> 4u) - min1);
        const half4 w11 = half4(
            scale1 * float4(packed1 >> 4u) - min1);
        const uint k = index * 256 + group * 32 + element;
        lane_sum +=
            dot(float4(w00),
                float4(*(device const packed_half4 *)(x + k))) +
            dot(float4(w01),
                float4(*(device const packed_half4 *)(x + k + 4))) +
            dot(float4(w10),
                float4(*(device const packed_half4 *)(x + k + 32))) +
            dot(float4(w11),
                float4(*(device const packed_half4 *)(x + k + 36)));
    }
#endif
    const float result = simd_sum(lane_sum);
    if (lane == 0) y[row] = half(result);
}

kernel void muse_embed_norm(
    device half *hidden [[buffer(0)]],
    constant MuseNormParams &p [[buffer(1)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    const uint per = (p.width + 1023) / 1024;
    float values[8], squares = 0.0f;
    for (uint i = 0; i < per; ++i) {
        const uint column = tid * per + i;
        const float value = column < p.width
            ? float(hidden[(ulong)token * p.width + column]) : 0.0f;
        values[i] = value;
        squares += value * value;
    }
    squares = simd_sum(squares);
    if (lane == 0) partial[simd_index] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(
        simd_sum(partial[lane]) / float(p.width) + p.eps);
    for (uint i = 0; i < per; ++i) {
        const uint column = tid * per + i;
        if (column < p.width)
            hidden[(ulong)token * p.width + column] = half(values[i] * scale);
    }
}

kernel void muse_vision_rms_norm(
    device half *out [[buffer(0)]],
    device const half *in [[buffer(1)]],
    constant MuseVisionRmsParams &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + simd;
    if (row >= p.rows) return;
    float squares = 0.0f;
    device const half *source = in + (ulong)row * p.width;
    for (uint column = lane; column < p.width; column += 32) {
        const float value = float(source[column]);
        squares += value * value;
    }
    const float scale = rsqrt(
        simd_sum(squares) / float(p.width) + p.eps);
    device half *target = out + (ulong)row * p.width;
    for (uint column = lane; column < p.width; column += 32)
        target[column] = half(float(source[column]) * scale);
}

kernel void muse_vision_pre_norm(
    device float *out [[buffer(0)]],
    device const float *in [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    constant MuseVisionRmsParams &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + simd;
    if (row >= p.rows) return;
    device const float *source = in + (ulong)row * p.width;
    float sum = 0.0f;
    for (uint column = lane; column < p.width; column += 32)
        sum += source[column];
    const float mean = simd_sum(sum) / float(p.width);
    float squares = 0.0f;
    for (uint column = lane; column < p.width; column += 32) {
        const float delta = source[column] - mean;
        squares += delta * delta;
    }
    const float scale = rsqrt(
        simd_sum(squares) / float(p.width) + p.eps);
    device float *target = out + (ulong)row * p.width;
    for (uint column = lane; column < p.width; column += 32)
        target[column] = (source[column] - mean) * scale *
            weight[column] + bias[column];
}

kernel void muse_vision_pack_qkv(
    device half *packed [[buffer(0)]],
    device const half *planar [[buffer(1)]],
    constant MuseVisionPackParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    const uint values = p.tokens * p.width;
    if (id >= values * 3) return;
    const uint part = id / values;
    const uint row = (id - part * values) / p.width;
    const uint column = (id - part * values) % p.width;
    // The shared vision RoPE expects split halves. GGUF interleaves Q and K, not V.
    const uint d = column % p.head_dim;
    const uint half_dim = p.head_dim / 2;
    const uint input_column = part < 2
        ? column - d + 2 * (d % half_dim) + d / half_dim : column;
    packed[((ulong)row * 3 + part) * p.width + column] =
        planar[(ulong)part * values + row * p.width + input_column];
}

kernel void muse_copy_rows(
    device half *hidden [[buffer(0)]],
    device const half *features [[buffer(1)]],
    constant MuseCopyRowsParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    const ulong values = (ulong)p.tokens * p.width;
    if (id < values) hidden[id] = features[id];
}

/*
 * The Muse sandwich does two adjacent reductions for a decoded token:
 *   post = RMSNorm(block, post_weight)
 *   residual = half(residual + post)
 *   next = RMSNorm(residual, next_weight)
 * Keeping the block in registers avoids a temporary post-norm buffer and one
 * dispatch. The second mean uses the pre-round residual value, matching the
 * existing dense kernel, while its output multiplies the stored FP16 residual.
 */
kernel void muse_sandwich_add_norm(
    device half *residual [[buffer(0)]],
    device half *out [[buffer(1)]],
    device const half *block [[buffer(2)]],
    device const float *post_weight [[buffer(3)]],
    device const float *next_weight [[buffer(4)]],
    constant MuseSandwichParams &p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    const uint per = (p.width + 1023) / 1024;
    const uint first = tid * per;
    float block_values[8];
    float post_squares = 0.0f;
    for (uint i = 0; i < per; ++i) {
        const uint at = first + i;
        const float value = at < p.width ? float(block[at]) : 0.0f;
        block_values[i] = value;
        post_squares += value * value;
    }
    post_squares = simd_sum(post_squares);
    if (lane == 0) partial[simd_index] = post_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float post_scale = rsqrt(
        simd_sum(partial[lane]) / float(p.width) + p.post_eps);

    float residual_squares = 0.0f;
    for (uint i = 0; i < per; ++i) {
        const uint at = first + i;
        if (at >= p.width) continue;
        const half post = half(
            block_values[i] * post_scale * post_weight[at]);
        const float value = float(residual[at]) + float(post);
        const half stored = half(value);
        residual[at] = stored;
        block_values[i] = float(stored);
        residual_squares += value * value;
    }
    residual_squares = simd_sum(residual_squares);
    // All SIMD groups must have read the first reduction before reusing partial.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[simd_index] = residual_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float next_scale = rsqrt(
        simd_sum(partial[lane]) / float(p.width) + p.next_eps);
    for (uint i = 0; i < per; ++i) {
        const uint at = first + i;
        if (at < p.width)
            out[at] = half(
                block_values[i] * next_scale * next_weight[at]);
    }
}

kernel void muse_attn_prep(
    device half *q_out [[buffer(0)]],
    device const half *q_in [[buffer(1)]],
    device half *k_out [[buffer(2)]],
    device const half *k_in [[buffer(3)]],
    device const float *q_norm [[buffer(4)]],
    device const float *k_norm [[buffer(5)]],
    constant MuseAttentionPrepParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group.x, which = group.y;
    if (which >= p.heads + p.kv_heads) return;
    const bool is_query = which < p.heads;
    const uint head = is_query ? which : which - p.heads;
    device const half *source = is_query
        ? q_in + ((ulong)token * p.heads + head) * p.head_dim
        : k_in + ((ulong)token * p.kv_heads + head) * p.head_dim;
    device half *target = is_query
        ? q_out + ((ulong)token * p.heads + head) * p.head_dim
        : k_out + ((ulong)token * p.kv_heads + head) * p.head_dim;
    device const float *weight = is_query ? q_norm : k_norm;

    float sum = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32) {
        const float value = float(source[d]);
        sum += value * value;
    }
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(p.head_dim) + p.eps);
    if (!p.rotary) {
        for (uint d = lane; d < p.head_dim; d += 32)
            target[d] = half(float(source[d]) * scale * weight[d]);
        return;
    }
    // The GGUF already interleaves the two halves of each HF Q/K head.
    const uint half_rotary = p.rotary / 2;
    const float log_theta = precise::log(p.theta);
    for (uint i = lane; i < half_rotary; i += 32) {
        const uint d = 2 * i;
        const float first = float(source[d]) * scale * weight[d];
        const float second = float(source[d + 1]) * scale * weight[d + 1];
        const float inverse = precise::exp(
            -log_theta * float(2 * i) / float(p.rotary));
        const float angle = float(p.first_position + token) * inverse;
        const float c = precise::cos(angle), s = precise::sin(angle);
        target[d] = half(first * c - second * s);
        target[d + 1] = half(second * c + first * s);
    }
}

kernel void muse_cache_append(
    device half *keys [[buffer(0)]],
    device half *values [[buffer(1)]],
    device const half *new_keys [[buffer(2)]],
    device const half *new_values [[buffer(3)]],
    constant MuseCacheAppendParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group.x, head = group.y;
    // The final occurrence of a wrapped slot is the only writer.
    if (token + p.cache_capacity < p.tokens) return;
    const uint position = p.first_position + token;
    const uint slot = position % p.cache_capacity;
    device half *key = keys +
        ((ulong)slot * p.kv_heads + head) * p.head_dim;
    device half *value = values +
        ((ulong)slot * p.kv_heads + head) * p.head_dim;
    device const half *new_key = new_keys +
        ((ulong)token * p.kv_heads + head) * p.head_dim;
    device const half *new_value = new_values +
        ((ulong)token * p.kv_heads + head) * p.head_dim;
    for (uint d = lane; d < p.head_dim; d += 32) {
        key[d] = new_key[d];
        value[d] = new_value[d];
    }
}

#ifdef MUSE_KIVI
#include "muse_kivi.metal"
#endif

#define MUSE_SPLIT_NONE (-1e30f)

template <uint PL>
struct MuseLaneValues {
    float4 four[PL >= 4 ? PL / 4 : 1];
    float one[PL % 4 ? PL % 4 : 1];
};

template <uint PL>
static inline MuseLaneValues<PL> muse_lane_values(
    device const half *from, float scale) {
    MuseLaneValues<PL> value;
    for (uint i = 0; i < PL / 4; ++i)
        value.four[i] =
            float4(*(device const packed_half4 *)(from + 4 * i)) * scale;
    for (uint i = 0; i < PL % 4; ++i)
        value.one[i] = float(from[PL / 4 * 4 + i]) * scale;
    return value;
}

template <uint PL>
static inline float muse_lane_dot(
    const MuseLaneValues<PL> a, const MuseLaneValues<PL> b) {
    float sum = 0.0f;
    for (uint i = 0; i < PL / 4; ++i)
        sum += dot(a.four[i], b.four[i]);
    for (uint i = 0; i < PL % 4; ++i)
        sum += a.one[i] * b.one[i];
    return sum;
}

static inline device const half *muse_key_at(
    device const half *cache, device const half *current, uint position,
    constant MuseSplitParams &p, uint kv) {
    if (position >= p.first_position)
        return current +
            ((ulong)(position - p.first_position) * p.kv_heads + kv) *
            p.head_dim;
    const uint slot = p.window ? position % p.window : position;
    return cache + ((ulong)slot * p.kv_heads + kv) * p.head_dim;
}

template <bool Packed>
static inline float muse_split_value(
    device const half *cache, device const half *current, uint t,
    constant MuseSplitParams &p, uint kv, uint d) {
#ifdef MUSE_KIVI
    if (Packed && t < p.first_position) {
        const uint row = t % KIVI_GROUP;
        if (t + KIVI_GROUP >= p.first_position)
            return float(cache[row * MUSE_KV_WIDTH + kv * KIVI_GROUP + d]);
        device const KiviBlock &block = *muse_kivi_block(cache, t, kv);
        const float2 pair = float2(block.affine[row]);
        return float(half(float(block.codes[row][d]) * pair.x + pair.y));
    }
#endif
    return float(muse_key_at(cache, current, t, p, kv)[d]);
}

template <uint G, uint PL, bool Packed>
static inline void muse_attention_split_body(
    device float *partials, device const half *q,
    device const half *k_cache, device const half *v_cache,
    device const half *new_keys, device const half *new_values,
    constant MuseSplitParams &p, uint3 group, uint tid, uint lane, uint sg,
    threadgroup float *weight, threadgroup float *shared) {
    const uint split = group.x, token = group.z;
    // Two eight-query groups can share a KV head, but never a partial slot.
    const uint first_head = group.y * G;
    const uint kv = first_head / (MUSE_HEADS / MUSE_KV_HEADS);
    const uint last = p.first_position + token;
    const uint oldest = p.window && last + 1 > p.window
        ? last + 1 - p.window : 0;
    const uint begin = oldest + split * p.chunk;
    const uint end = min(begin + p.chunk, last + 1);
    const float scale = 1.0f / sqrt(float(p.head_dim));

    float maximum[G], total[G], accumulator[G];
    for (uint h = 0; h < G; ++h) {
        maximum[h] = MUSE_SPLIT_NONE;
        total[h] = 0.0f;
        accumulator[h] = 0.0f;
    }
    for (uint tile = begin; tile < end; tile += 256) {
        const uint count = min(end - tile, 256u);
        {
            MuseLaneValues<PL> query[G];
            float top[G];
            for (uint h = 0; h < G; ++h) {
                query[h] = muse_lane_values<PL>(
                    q + ((ulong)token * p.heads + first_head + h) *
                            p.head_dim + lane * PL,
                    scale);
                top[h] = MUSE_SPLIT_NONE;
            }
            for (uint at = sg; at < count; at += 8) {
                const uint position = tile + at;
                MuseLaneValues<PL> values;
#ifdef MUSE_KIVI
                if (Packed && position < p.first_position) {
                    values.four[0] = float4(muse_kivi_read4<true>(
                        k_cache, p.first_position, position, kv, lane * PL));
                } else
#endif
                {
                    device const half *key =
                        muse_key_at(k_cache, new_keys, position, p, kv);
                    values = muse_lane_values<PL>(key + lane * PL, 1.0f);
                }
                for (uint h = 0; h < G; ++h) {
                    const float score = simd_sum(
                        muse_lane_dot<PL>(query[h], values));
                    top[h] = max(top[h], score);
                    if (lane == 0) weight[h * 256 + at] = score;
                }
            }
            if (lane == 0)
                for (uint h = 0; h < G; ++h)
                    shared[sg * G + h] = top[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < G; ++h) {
            const float top = simd_max(
                lane < 8 ? shared[lane * G + h] : MUSE_SPLIT_NONE);
            if (top > maximum[h]) {
                const float fade = maximum[h] > 0.5f * MUSE_SPLIT_NONE
                    ? exp(maximum[h] - top) : 0.0f;
                accumulator[h] *= fade;
                total[h] *= fade;
                maximum[h] = top;
            }
            if (tid < count) {
                const float value = exp(
                    weight[h * 256 + tid] - maximum[h]);
                weight[h * 256 + tid] = value;
                total[h] += value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
#ifdef MUSE_KIVI
            if (Packed && count == 256 && tile % KIVI_GROUP == 0 &&
                tile + count + KIVI_GROUP <= p.first_position) {
                for (uint part = 0; part < count; part += KIVI_GROUP) {
                    device const KiviBlock &block = *muse_kivi_block(v_cache, tile + part, kv);
                    #pragma unroll(4)
                    for (uint i = 0; i < KIVI_GROUP; i += 4) {
                        const half4 a = *(device const half4 *)(block.affine + i);
                        const half4 b = *(device const half4 *)(block.affine + i + 2);
                        const half4 codes = half4(block.codes[i][tid], block.codes[i + 1][tid],
                                                  block.codes[i + 2][tid], block.codes[i + 3][tid]);
                        const float4 vector = float4(fma(codes, half4(a.xz, b.xz), half4(a.yw, b.yw)));
                        #pragma unroll
                        for (uint h = 0; h < G; ++h)
                            accumulator[h] += dot(vector, float4(*(threadgroup const packed_float4 *)(
                                weight + h * 256 + part + i)));
                    }
                }
            } else
#endif
            {
                uint i = 0;
                for (; i + 4 <= count; i += 4) {
                    float4 vector;
                    for (uint part = 0; part < 4; ++part) {
                        vector[part] = muse_split_value<Packed>(
                            v_cache, new_values, tile + i + part, p, kv, tid);
                    }
                    for (uint h = 0; h < G; ++h)
                        accumulator[h] += dot(
                            vector, float4(*(threadgroup const packed_float4 *)(
                                weight + h * 256 + i)));
                }
                for (; i < count; ++i) {
                    const float value = muse_split_value<Packed>(
                        v_cache, new_values, tile + i, p, kv, tid);
                    for (uint h = 0; h < G; ++h)
                        accumulator[h] += value * weight[h * 256 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint h = 0; h < G; ++h) {
        const float sum = simd_sum(total[h]);
        if (lane == 0) shared[sg * G + h] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < G; ++h) {
        device float *slot = partials +
            (((ulong)token * p.heads + first_head + h) *
                p.splits + split) * (p.head_dim + 2);
        if (tid < p.head_dim) slot[2 + tid] = accumulator[h];
        if (sg == 0) {
            const float sum = simd_sum(
                lane < 8 ? shared[lane * G + h] : 0.0f);
            if (lane == 0) {
                slot[0] = maximum[h];
                slot[1] = sum;
            }
        }
    }
}

#define MUSE_ATTENTION_SPLIT_KERNEL(NAME, G, PL, PACKED)                        \
    kernel void NAME(                                                           \
        device float *partials [[buffer(0)]],                                  \
        device const half *q [[buffer(1)]],                                    \
        device const half *k_cache [[buffer(2)]],                              \
        device const half *v_cache [[buffer(3)]],                              \
        device const half *new_keys [[buffer(4)]],                             \
        device const half *new_values [[buffer(5)]],                           \
        constant MuseSplitParams &p [[buffer(6)]],                            \
        uint3 group [[threadgroup_position_in_grid]],                          \
        uint3 local [[thread_position_in_threadgroup]],                        \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]) {                          \
        threadgroup float weight[(G) * 256], shared[8 * (G)];                  \
        muse_attention_split_body<(G), (PL), PACKED>(                          \
            partials, q, k_cache, v_cache, new_keys, new_values, p,            \
            group, local.x, lane, sg, weight, shared);                         \
    }

#if defined(MUSE_30B)
MUSE_ATTENTION_SPLIT_KERNEL(muse_attention_split_16_4, 16, 4, false)
#ifdef MUSE_KIVI
MUSE_ATTENTION_SPLIT_KERNEL(muse_attention_split_8_4, MUSE_KIVI_LOCAL_DECODE_QUERIES, 4, false)
MUSE_ATTENTION_SPLIT_KERNEL(muse_kivi_split, 16, 4, true)
MUSE_ATTENTION_SPLIT_KERNEL(muse_kivi_split_8, MUSE_KIVI_GLOBAL_DECODE_QUERIES, 4, true)
#endif
#elif defined(MUSE_TINY)
MUSE_ATTENTION_SPLIT_KERNEL(muse_attention_split_2_1, 2, 1, false)
#else
#error "Define MUSE_30B or MUSE_TINY for Muse Metal kernels"
#endif

kernel void muse_attention_merge(
    device half *out [[buffer(0)]],
    device const float *partials [[buffer(1)]],
    device const half *gate [[buffer(2)]],
    constant MuseSplitParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 local [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weight[256], top_of[8], sum_of[8];
    const uint token = group.x, head = group.y, tid = local.x;
    const uint width = p.head_dim + 2;
    device const float *base = partials +
        ((ulong)token * p.heads + head) * p.splits * width;
    const bool has = tid < p.splits;
    const float maximum = has
        ? base[tid * width] : MUSE_SPLIT_NONE;
    float top = simd_max(maximum);
    if (lane == 0) top_of[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(lane < 8 ? top_of[lane] : MUSE_SPLIT_NONE);
    const float range_weight =
        maximum > 0.5f * MUSE_SPLIT_NONE ? exp(maximum - top) : 0.0f;
    weight[tid] = range_weight;
    float total = simd_sum(
        has ? range_weight * base[tid * width + 1] : 0.0f);
    if (lane == 0) sum_of[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < 8 ? sum_of[lane] : 0.0f);
    if (tid >= p.head_dim) return;
    device const float *column = base + 2 + tid;
    float accumulator = 0.0f;
    uint split = 0;
    for (; split + 4 <= p.splits; split += 4) {
        const float4 values = float4(
            column[split * width], column[(split + 1) * width],
            column[(split + 2) * width], column[(split + 3) * width]);
        accumulator += dot(
            values, float4(*(threadgroup const packed_float4 *)(
                weight + split)));
    }
    for (; split < p.splits; ++split)
        accumulator += column[split * width] * weight[split];
    const ulong at = ((ulong)token * p.heads + head) * p.head_dim + tid;
    out[at] = half(
        accumulator / total / (1.0f + exp(-float(gate[at]))));
}

#ifndef MUSE_FLASH_KEYS
#define MUSE_FLASH_KEYS 16u
#endif
#ifndef MUSE_FLASH_SIMDS
#define MUSE_FLASH_SIMDS 4u
#endif
#define MUSE_FLASH_QUERIES (MUSE_FLASH_SIMDS * 8u)

template <uint HD, uint DSPLIT, bool Packed>
static inline void muse_attention_flash_body(
    device half *out, device const half *q,
    device const half *k_cache, device const half *v_cache,
    device const half *gate,
    device const half *new_keys, device const half *new_values,
    constant MuseAttentionParams &p, uint2 group, uint tid, uint simd,
    uint lane, threadgroup half *kv, threadgroup float *scores,
    threadgroup half *weights, threadgroup float *diagonals) {
    constexpr uint DB = HD / 8;
    constexpr uint OHD = HD / DSPLIT;
    constexpr uint ODB = OHD / 8;
    constexpr uint LD = HD + 8, LDV = OHD + 8, STAGE_LD = OHD + 8;
    threadgroup half *keys = kv, *values =
        kv + MUSE_FLASH_KEYS * LD;
    const uint head = group.y / DSPLIT, dpart = group.y % DSPLIT;
    const uint kv_head = head / (p.heads / p.kv_heads);
    const uint row = lane / 4, part = lane % 4;
    const uint block_first = group.x * MUSE_FLASH_QUERIES;
    const uint token = block_first + simd * 8 + row;
    const bool active = token < p.tokens;
    const bool simd_active =
        block_first + simd * 8 < p.tokens;
    const uint position = p.first_position + token;
    for (uint i = tid; i < MUSE_FLASH_QUERIES * DB;
         i += MUSE_FLASH_SIMDS * 32) {
        const uint r = i / DB, chunk = i % DB;
        uint4 value = uint4(0);
        if (block_first + r < p.tokens)
            value = *(device const uint4 *)(
                q + ((ulong)(block_first + r) * p.heads + head) *
                        HD + chunk * 8);
        *(threadgroup uint4 *)(kv + r * LD + chunk * 8) = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 qf[DB];
    simdgroup_float8x8 output[ODB];
    for (uint d = 0; d < DB; ++d)
        simdgroup_load(
            qf[d], kv + simd * 8 * LD + d * 8, LD);
    for (uint d = 0; d < ODB; ++d)
        output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    diagonals[simd * 64 + lane] = 0.0f;
    diagonals[simd * 64 + 32 + lane] = 0.0f;
    const simdgroup_float8x8 zero =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float running_max = -INFINITY, running_sum = 0.0f;
    const float scale = 1.4426950408889634f / sqrt(float(HD));
    const uint block_last = p.first_position +
        min(block_first + MUSE_FLASH_QUERIES, p.tokens) - 1;
    const uint simd_last = p.first_position +
        min(block_first + simd * 8 + 8, p.tokens) - 1;
    const uint first_key = p.window &&
        p.first_position + block_first >= p.window
        ? p.first_position + block_first + 1 - p.window : 0;
    threadgroup float *mine =
        scores + simd * 8 * MUSE_FLASH_KEYS;
    threadgroup half *probabilities =
        weights + simd * 8 * MUSE_FLASH_KEYS;

    for (uint first = first_key; first <= block_last;
         first += MUSE_FLASH_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < MUSE_FLASH_KEYS * DB;
             i += MUSE_FLASH_SIMDS * 32) {
            const uint key = i / DB, chunk = i % DB;
            const uint at = first + key;
            uint4 value = uint4(0);
            if (at <= block_last) {
                if (at >= p.first_position) {
                    value = *(device const uint4 *)(
                        new_keys + ((ulong)(at - p.first_position) *
                                       p.kv_heads + kv_head) *
                                      HD + chunk * 8);
                }
#ifdef MUSE_KIVI
                else if (Packed) {
                    value = muse_kivi_read8<true>(
                        k_cache, p.first_position, at, kv_head, chunk * 8);
                }
#endif
                else {
                    const uint slot = p.window ? at % p.window : at;
                    value = *(device const uint4 *)(
                        k_cache + ((ulong)slot * p.kv_heads + kv_head) *
                                      HD + chunk * 8);
                }
            }
            *(threadgroup uint4 *)(keys + key * LD + chunk * 8) = value;
        }
        for (uint i = tid; i < MUSE_FLASH_KEYS * ODB;
             i += MUSE_FLASH_SIMDS * 32) {
            const uint key = i / ODB, chunk = i % ODB;
            const uint at = first + key;
            uint4 value = uint4(0);
            if (at <= block_last) {
                if (at >= p.first_position) {
                    value = *(device const uint4 *)(
                        new_values + ((ulong)(at - p.first_position) *
                                         p.kv_heads + kv_head) *
                                        HD + dpart * OHD + chunk * 8);
                }
#ifdef MUSE_KIVI
                else if (Packed) {
                    value = muse_kivi_read8<false>(
                        v_cache, p.first_position, at, kv_head, dpart * OHD + chunk * 8);
                }
#endif
                else {
                    const uint slot = p.window ? at % p.window : at;
                    value = *(device const uint4 *)(
                        v_cache + ((ulong)slot * p.kv_heads + kv_head) *
                                      HD + dpart * OHD + chunk * 8);
                }
            }
            *(threadgroup uint4 *)(values + key * LDV + chunk * 8) =
                value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_active || first > simd_last) continue;

        simdgroup_float8x8 score[MUSE_FLASH_KEYS / 8];
        for (uint j = 0; j < MUSE_FLASH_KEYS / 8; ++j)
            score[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < DB; ++d) {
            for (uint j = 0; j < MUSE_FLASH_KEYS / 8; ++j) {
                simdgroup_half8x8 key;
                simdgroup_load(
                    key, keys + j * 8 * LD + d * 8, LD,
                    ulong2(0, 0), true);
                simdgroup_multiply_accumulate(
                    score[j], qf[d], key, score[j]);
            }
        }
        for (uint j = 0; j < MUSE_FLASH_KEYS / 8; ++j)
            simdgroup_store(
                score[j], mine + j * 8, MUSE_FLASH_KEYS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float x[MUSE_FLASH_KEYS / 4], tile_max = -INFINITY;
        for (uint e = 0; e < MUSE_FLASH_KEYS / 4; ++e) {
            const uint at =
                first + part * (MUSE_FLASH_KEYS / 4) + e;
            const bool in_window =
                !p.window || at + p.window > position;
            x[e] = (active && at <= position && in_window)
                ? mine[row * MUSE_FLASH_KEYS +
                       part * (MUSE_FLASH_KEYS / 4) + e] * scale
                : -INFINITY;
            tile_max = max(tile_max, x[e]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float new_max = max(running_max, tile_max);
        const float reference =
            new_max == -INFINITY ? 0.0f : new_max;
        const float correction = exp2(running_max - reference);
        running_max = new_max;
        float sum = 0.0f;
        for (uint e = 0; e < MUSE_FLASH_KEYS / 4; ++e) {
            const float probability = exp2(x[e] - reference);
            sum += probability;
            probabilities[
                row * MUSE_FLASH_KEYS +
                part * (MUSE_FLASH_KEYS / 4) + e] =
                half(probability);
        }
        running_sum = running_sum * correction + sum;
        const bool rescale = simd_any(correction != 1.0f);
        if (rescale && part == 0)
            diagonals[simd * 64 + row * 9] = correction;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, diagonals + simd * 64, 8);
            for (uint d = 0; d < ODB; ++d)
                simdgroup_multiply_accumulate(
                    output[d], diagonal, output[d], zero);
        }
        for (uint j = 0; j < MUSE_FLASH_KEYS / 8; ++j) {
            simdgroup_half8x8 probability;
            simdgroup_load(
                probability, probabilities + j * 8,
                MUSE_FLASH_KEYS);
            for (uint d = 0; d < ODB; ++d) {
                simdgroup_half8x8 value;
                simdgroup_load(
                    value, values + j * 8 * LDV + d * 8, LDV);
                simdgroup_multiply_accumulate(
                    output[d], probability, value, output[d]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_active) return;
    running_sum += simd_shuffle_xor(running_sum, 1);
    running_sum += simd_shuffle_xor(running_sum, 2);
    if (part == 0)
        diagonals[simd * 64 + row * 9] =
            active ? 1.0f / running_sum : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 diagonal;
    simdgroup_load(diagonal, diagonals + simd * 64, 8);
    threadgroup float *stage =
        (threadgroup float *)kv + simd * 8 * STAGE_LD;
    for (uint d = 0; d < ODB; ++d) {
        simdgroup_multiply_accumulate(
            output[d], diagonal, output[d], zero);
        simdgroup_store(output[d], stage + d * 8, STAGE_LD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    const ulong at =
        ((ulong)token * p.heads + head) * HD + dpart * OHD;
    for (uint c = 0; c < OHD / 4; ++c) {
        const uint column = part * (OHD / 4) + c;
        out[at + column] = half(
            stage[row * STAGE_LD + column] *
            (1.0f / (1.0f + exp(-float(gate[at + column])))));
    }
}

#define MUSE_FLASH_MAX(a, b) ((a) > (b) ? (a) : (b))
#define MUSE_FLASH_KV_HALVES(HD, DSPLIT)                                        \
    MUSE_FLASH_MAX(                                                             \
        MUSE_FLASH_MAX(                                                         \
            MUSE_FLASH_KEYS * (((HD) + 8) + ((HD) / (DSPLIT) + 8)),            \
            MUSE_FLASH_QUERIES * ((HD) + 8)),                                   \
        MUSE_FLASH_SIMDS * 8 * ((HD) / (DSPLIT) + 8) * 2)

#define MUSE_ATTENTION_FLASH_KERNEL(NAME, HD, DSPLIT, PACKED)                   \
    kernel void NAME(                                                           \
        device half *out [[buffer(0)]],                                        \
        device const half *q [[buffer(1)]],                                    \
        device const half *k_cache [[buffer(2)]],                              \
        device const half *v_cache [[buffer(3)]],                              \
        device const half *gate [[buffer(4)]],                                 \
        device const half *new_keys [[buffer(5)]],                             \
        device const half *new_values [[buffer(6)]],                           \
        constant MuseAttentionParams &p [[buffer(7)]],                         \
        uint2 group [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint simd [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                             \
        threadgroup half kv[MUSE_FLASH_KV_HALVES((HD), (DSPLIT))]             \
            __attribute__((aligned(16)));                                       \
        threadgroup float scores[MUSE_FLASH_SIMDS * 8 * MUSE_FLASH_KEYS];       \
        threadgroup half weights[MUSE_FLASH_SIMDS * 8 * MUSE_FLASH_KEYS];      \
        threadgroup float diagonals[MUSE_FLASH_SIMDS * 64];                     \
        muse_attention_flash_body<(HD), (DSPLIT), PACKED>(                      \
            out, q, k_cache, v_cache, gate, new_keys, new_values, p,           \
            group, tid, simd, lane, kv, scores, weights, diagonals);            \
    }

#if defined(MUSE_30B)
MUSE_ATTENTION_FLASH_KERNEL(muse_attention_flash_128, 128, 1, false)
#ifdef MUSE_KIVI
MUSE_ATTENTION_FLASH_KERNEL(muse_kivi_flash, 128, 1, true)
#endif
#elif defined(MUSE_TINY)
MUSE_ATTENTION_FLASH_KERNEL(muse_attention_flash_32, 32, 1, false)
#endif

#ifdef MUSE_KIVI
kernel void muse_kivi_decode_mma(
    device float *partials [[buffer(0)]], device const half *q [[buffer(1)]],
    device const half *k_cache [[buffer(2)]], device const half *v_cache [[buffer(3)]],
    device const half *new_keys [[buffer(4)]], device const half *new_values [[buffer(5)]],
    constant MuseSplitParams &p [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    static_assert(MUSE_HEAD_DIM == 128 && MUSE_HEADS / MUSE_KV_HEADS == 16,
                  "Muse matrix decode uses sixteen 128-wide queries per KV head");
    constexpr uint HD = 128, KEYS = 16, LD = 136, PLD = 24;
    threadgroup half keys[KEYS * LD], values[KEYS * LD];
    threadgroup float scores[16 * PLD], diagonals[128];
    threadgroup half probability_hi[16 * PLD], probability_lo[16 * PLD];
    threadgroup uint changes[4];
    const uint kv = group.y, row_group = simd / 2, column_group = simd % 2;
    const uint row = tid / 8, part = tid % 8;
    const uint begin = group.x * p.chunk, end = min(begin + p.chunk, p.first_position + 1);
    const float scale = 1.0f / sqrt(float(HD));
    float maximum = MUSE_SPLIT_NONE, total = 0.0f;
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 output[8];
    for (uint i = 0; i < 8; ++i) output[i] = zero;
    diagonals[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint first = begin; first < end; first += KEYS) {
        for (uint i = tid; i < KEYS * HD / 4; i += 128) {
            const uint at = first + i / (HD / 4), d = i % (HD / 4) * 4;
            half4 k(0), v(0);
            if (at < end) {
                if (at >= p.first_position) {
                    k = *(device const half4 *)(new_keys + kv * HD + d);
                    v = *(device const half4 *)(new_values + kv * HD + d);
                } else {
                    k = muse_kivi_read4<true>(k_cache, p.first_position, at, kv, d);
                    v = muse_kivi_read4<false>(v_cache, p.first_position, at, kv, d);
                }
            }
            *(threadgroup half4 *)(keys + (at - first) * LD + d) = k;
            *(threadgroup half4 *)(values + (at - first) * LD + d) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 score = zero;
        for (uint d = 0; d < HD; d += 8) {
            simdgroup_half8x8 query, key;
            simdgroup_load(query, q + (kv * 16 + row_group * 8) * HD + d, HD);
            simdgroup_load(key, keys + column_group * 8 * LD + d, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(score, query, key, score);
        }
        simdgroup_store(score, scores + row_group * 8 * PLD + column_group * 8, PLD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint column = part * 2;
        float2 s = *(threadgroup float2 *)(scores + row * PLD + column) * scale;
        if (first + column >= end) s.x = MUSE_SPLIT_NONE;
        if (first + column + 1 >= end) s.y = MUSE_SPLIT_NONE;
        float top = max(s.x, s.y);
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 2));
        top = max(top, simd_shuffle_xor(top, 4));
        const float next = max(maximum, top);
        const float fade = maximum > 0.5f * MUSE_SPLIT_NONE ? exp(maximum - next) : 0.0f;
        const float2 probability = exp(s - next);
        maximum = next;
        total = total * fade + probability.x + probability.y;
        // High/low halves avoid rounding each softmax weight to a single FP16 value.
        const half2 high = half2(probability), low = half2(probability - float2(high));
        *(threadgroup half2 *)(probability_hi + row * PLD + column) = high;
        *(threadgroup half2 *)(probability_lo + row * PLD + column) = low;
        if (!part) diagonals[row / 8 * 64 + row % 8 * 9] = fade;
        const bool changed = simd_any(fade != 1.0f);
        if (!lane) changes[simd] = changed;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (first != begin && (changes[row_group * 2] || changes[row_group * 2 + 1])) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, diagonals + row_group * 64, 8);
            for (uint d = 0; d < 8; ++d)
                simdgroup_multiply_accumulate(output[d], diagonal, output[d], zero);
        }
        for (uint key = 0; key < KEYS; key += 8) {
            simdgroup_half8x8 high_weights, low_weights;
            simdgroup_load(high_weights, probability_hi + row_group * 8 * PLD + key, PLD);
            simdgroup_load(low_weights, probability_lo + row_group * 8 * PLD + key, PLD);
            for (uint d = 0; d < 8; ++d) {
                simdgroup_half8x8 value;
                simdgroup_load(value, values + key * LD + column_group * 64 + d * 8, LD);
                simdgroup_multiply_accumulate(output[d], high_weights, value, output[d]);
                simdgroup_multiply_accumulate(output[d], low_weights, value, output[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    total += simd_shuffle_xor(total, 1);
    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 4);
    if (!part) {
        device float *slot = partials + ((kv * 16 + row) * p.splits + group.x) * (HD + 2);
        slot[0] = maximum;
        slot[1] = total;
    }
    device float *destination = partials +
        ((kv * 16 + row_group * 8) * p.splits + group.x) * (HD + 2) + 2 + column_group * 64;
    for (uint d = 0; d < 8; ++d)
        simdgroup_store(output[d], destination + d * 8, p.splits * (HD + 2));
}
#endif

kernel void muse_logit_softcap(
    device half *logits [[buffer(0)]],
    constant MuseSoftcapParams &p [[buffer(1)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= p.values) return;
    const float value =
        float(logits[id]) * p.multiplier / p.cap;
    logits[id] = half(tanh(value) * p.cap);
}
