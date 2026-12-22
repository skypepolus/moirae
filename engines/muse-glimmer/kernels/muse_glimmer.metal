#include <metal_stdlib>
using namespace metal;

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
    for (uint d = lane; d < p.head_dim; d += 32) {
        target[d] = half(float(source[d]) * scale * weight[d]);
    }
    if (!p.rotary) return;
    const uint half_rotary = p.rotary / 2;
    const float log_theta = precise::log(p.theta);
    for (uint i = lane; i < half_rotary; i += 32) {
        const float first = float(source[i]) * scale * weight[i];
        const float second =
            float(source[i + half_rotary]) * scale * weight[i + half_rotary];
        const float inverse = precise::exp(
            -log_theta * float(2 * i) / float(p.rotary));
        const float angle = float(p.first_position + token) * inverse;
        const float c = precise::cos(angle), s = precise::sin(angle);
        target[i] = half(first * c - second * s);
        target[i + half_rotary] = half(second * c + first * s);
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

template <uint G, uint PL>
static inline void muse_attention_split_body(
    device float *partials, device const half *q,
    device const half *k_cache, device const half *v_cache,
    device const half *new_keys, device const half *new_values,
    constant MuseSplitParams &p, uint3 group, uint tid, uint lane, uint sg,
    threadgroup float *weight, threadgroup float *shared) {
    const uint split = group.x, kv = group.y, token = group.z;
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
                    q + ((ulong)token * p.heads + kv * G + h) *
                            p.head_dim + lane * PL,
                    scale);
                top[h] = MUSE_SPLIT_NONE;
            }
            for (uint at = sg; at < count; at += 8) {
                const uint position = tile + at;
                device const half *key =
                    muse_key_at(k_cache, new_keys, position, p, kv);
                const MuseLaneValues<PL> values =
                    muse_lane_values<PL>(key + lane * PL, 1.0f);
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
            uint i = 0;
            for (; i + 4 <= count; i += 4) {
                float4 vector;
                for (uint part = 0; part < 4; ++part) {
                    device const half *values = muse_key_at(
                        v_cache, new_values, tile + i + part, p, kv);
                    vector[part] = float(values[tid]);
                }
                for (uint h = 0; h < G; ++h)
                    accumulator[h] += dot(
                        vector, float4(*(threadgroup const packed_float4 *)(
                            weight + h * 256 + i)));
            }
            for (; i < count; ++i) {
                device const half *values =
                    muse_key_at(v_cache, new_values, tile + i, p, kv);
                const float value = float(values[tid]);
                for (uint h = 0; h < G; ++h)
                    accumulator[h] += value * weight[h * 256 + i];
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
            (((ulong)token * p.heads + kv * G + h) *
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

#define MUSE_ATTENTION_SPLIT_KERNEL(G, PL)                                      \
    kernel void muse_attention_split_##G##_##PL(                                \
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
        muse_attention_split_body<(G), (PL)>(                                  \
            partials, q, k_cache, v_cache, new_keys, new_values, p,            \
            group, local.x, lane, sg, weight, shared);                         \
    }

#if defined(MUSE_30B)
MUSE_ATTENTION_SPLIT_KERNEL(16, 4)
#elif defined(MUSE_TINY)
MUSE_ATTENTION_SPLIT_KERNEL(2, 1)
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

template <uint HD, uint DSPLIT>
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
                } else {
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
                } else {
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

#define MUSE_ATTENTION_FLASH_KERNEL(HD, DSPLIT)                                  \
    kernel void muse_attention_flash_##HD(                                      \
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
        muse_attention_flash_body<(HD), (DSPLIT)>(                              \
            out, q, k_cache, v_cache, gate, new_keys, new_values, p,           \
            group, tid, simd, lane, kv, scores, weights, diagonals);            \
    }

#if defined(MUSE_30B)
MUSE_ATTENTION_FLASH_KERNEL(128, 1)
#elif defined(MUSE_TINY)
MUSE_ATTENTION_FLASH_KERNEL(32, 1)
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
