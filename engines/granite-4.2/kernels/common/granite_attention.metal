#include <metal_stdlib>
#include "granite_config.h"
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

#if GRANITE_KIVI
#include "granite_kivi.metal"
#endif

/* Rotation frequency of pair d of a 128-wide head. With Llama 3.1 scaling,
 * wavelengths longer than the original 8192-token context are stretched by 8,
 * those shorter than 2048 are unchanged, and those between are blended. */
static inline float rope_frequency(float theta_base, uint d) {
    float freq = 1.0f / pow(theta_base, float(d * 2) / 128.0f);
#if GRANITE_ROPE_LLAMA3
    const float factor = 8.0f, low = 1.0f, high = 4.0f, context = 8192.0f;
    float wavelength = 6.283185307179586f / freq;
    if (wavelength > context / low) return freq / factor;
    if (wavelength < context / high) return freq;
    float smooth = (context / wavelength - low) / (high - low);
    return (1.0f - smooth) * freq / factor + smooth * freq;
#elif GRANITE_ROPE_YARN
    /* YaRN: pairs up to LOW keep their frequency, pairs from HIGH on are divided by the factor. */
    float keep = 1.0f - clamp((float(d) - GRANITE_YARN_LOW) / (GRANITE_YARN_HIGH - GRANITE_YARN_LOW), 0.0f, 1.0f);
    return freq / GRANITE_YARN_FACTOR * (1.0f - keep) + freq * keep;
#else
    return freq;
#endif
}

/* TODO to utilize metal::cooperative_matrix for M5 Neural Accelerator */

// ==============================================================================
// 1. RMSNorm Operators
// ==============================================================================

kernel void qwen_rmsnorm(
    device half*                 out          [[buffer(0)]],
    device const half*           in           [[buffer(1)]],
    device const float*          weight       [[buffer(2)]], // GGUF norm weights are F32
    constant float&              eps          [[buffer(3)]],
    constant uint&               dim          [[buffer(4)]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
    float local_sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float val = float(in[i]);
        local_sum_sq += val * val;
    }

    local_sum_sq = simd_sum(local_sum_sq);

    uint lane = tid % 32;
    uint simd_id = tid / 32;
    if (lane == 0) {
        shared_sum[simd_id] = local_sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_sum = 0.0f;
        uint num_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < num_simd; ++s) {
            total_sum += shared_sum[s];
        }
        shared_sum[0] = rsqrt((total_sum / float(dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_scale = shared_sum[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out[i] = half(float(in[i]) * rms_scale * weight[i]);
    }
}

// ==============================================================================
// 2. Rotary Position Embeddings (RoPE) - Split-Half NeoX Layout
// ==============================================================================

kernel void qwen_rope(
    device half*                 q            [[buffer(0)]], // [H_q, d_h]
    device half*                 k            [[buffer(1)]], // [H_kv, d_h]
    constant ulong&              pos          [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]], // 40
    constant uint&               H_kv         [[buffer(4)]], // 8
    constant float&              theta_base   [[buffer(5)]], // 1000000.0f
    uint2                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.y;
    if (d >= 64) return;

    float freq = rope_frequency(theta_base, d);
    float angle = float(pos) * freq;
    float cos_val = cos(angle) * GRANITE_ROPE_MSCALE;
    float sin_val = sin(angle) * GRANITE_ROPE_MSCALE;

    if (gid.x < H_q) {
        uint base = gid.x * 128;
        float x0 = float(q[base + d]);
        float x1 = float(q[base + d + 64]);
        q[base + d]      = half(x0 * cos_val - x1 * sin_val);
        q[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }

    if (gid.x < H_kv) {
        uint base = gid.x * 128;
        float x0 = float(k[base + d]);
        float x1 = float(k[base + d + 64]);
        k[base + d]      = half(x0 * cos_val - x1 * sin_val);
        k[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }
}

// ==============================================================================
// 3. Split Linear KV Cache Ingestion
// ==============================================================================

kernel void qwen_kv_cache_append(
    device half*                 keys         [[buffer(0)]],
    device half*                 values       [[buffer(1)]],
    device const half*           k_in         [[buffer(2)]], // [H_kv, 128]
    device const half*           v_in         [[buffer(3)]], // [H_kv, 128]
    constant uint&               layer_idx    [[buffer(4)]],
    constant uint&               seq_pos      [[buffer(5)]],
    constant uint&               max_seq_len  [[buffer(6)]],
    constant uint&               H_kv         [[buffer(7)]],
    uint2                        gid          [[thread_position_in_grid]]
) {
    if (gid.x >= H_kv || gid.y >= 128) return;

    constexpr ulong head_stride = 128;
    ulong seq_stride = (ulong)H_kv * head_stride;
    ulong layer_stride = (ulong)max_seq_len * seq_stride;
    ulong base_offset = (ulong)layer_idx * layer_stride + (ulong)seq_pos * seq_stride +
                        (ulong)gid.x * head_stride + gid.y;
    uint in_idx = gid.x * 128 + gid.y;

    keys[base_offset] = k_in[in_idx];
    values[base_offset] = v_in[in_idx];
}

#if GRANITE_TRANSMLA
static inline ulong granite_transmla_row(constant GraniteTransMLAParams& p, uint token) {
    return ((ulong)p.layer * p.context + token) * GRANITE_MLA_KV_CACHE_VALUES;
}

#if GRANITE_MLA_LATENT_BITS == 4
/* One 32-bit word: FP16 scale, then four signed nibbles in channel order.
 * Map the largest magnitude to -8 so the peak is preserved with either sign. */
static inline uint granite_pack_int4(float4 x) {
    float hi = max(max(x.x, x.y), max(x.z, x.w));
    float lo = min(min(x.x, x.y), min(x.z, x.w));
    half scale = half((hi > -lo ? -hi : -lo) * 0.125f);
    if (scale == 0.0h) return 0;
    int4 codes = int4(clamp(floor(x / float(scale) + 0.5f), -8.0f, 7.0f));
    uint4 n = as_type<uint4>(codes) & 15u;
    return uint(as_type<ushort>(scale)) | (n.x << 16) | (n.y << 20) |
           (n.z << 24) | (n.w << 28);
}
#endif

#if GRANITE_MLA_QUANTIZED
static inline half granite_transmla_latent(device const half* row, uint i) {
#if GRANITE_MLA_LATENT_BITS == 4
    uint word = ((device const uint*)row)[i / 4];
    uint nibble = (word >> (16 + (i % 4) * 4)) & 15u;
    return half(int(nibble ^ 8u) - 8) * as_type<half>(ushort(word));
#else
    return half(((device const char*)row)[i]);
#endif
}
#endif

static inline void granite_transmla_store(
    device half* row, device const half* kv, device const half* rope,
    constant GraniteTransMLAParams& p, uint i) {
#if GRANITE_MLA_QUANTIZED
    if (i >= GRANITE_MLA_LATENT_WRITERS) {
        uint r = i - GRANITE_MLA_LATENT_WRITERS;
        row[GRANITE_MLA_KV_CACHE_VALUES - GRANITE_MLA_QK_ROPE + r] = rope[r];
        return;
    }
#if GRANITE_MLA_LATENT_BITS == 4
    /* Group across the K/V boundary even when the adaptive K rank is odd. */
    float4 x = float4(((device const packed_half4*)kv)[i]);
    ((device uint*)row)[i] = granite_pack_int4(x);
#else
    ((device char*)row)[i] = char(rint(clamp(float(kv[i]), -127.0f, 127.0f)));
#endif
#else
    if (i < p.rank_k)
        row[i] = kv[i];
    else if (i < p.rank_k + GRANITE_MLA_QK_ROPE)
        row[i] = rope[i - p.rank_k];
    else
        row[i] = i < p.kv_width ? kv[i - GRANITE_MLA_QK_ROPE] : 0.0h;
#endif
}

static inline half granite_transmla_key(
    device const half* row, constant GraniteTransMLAParams& p, uint i) {
#if GRANITE_MLA_QUANTIZED
    return i < p.rank_k ? granite_transmla_latent(row, i) :
        row[GRANITE_MLA_KV_CACHE_VALUES - GRANITE_MLA_QK_ROPE + (i - p.rank_k)];
#else
    return row[i];
#endif
}

static inline half granite_transmla_value(
    device const half* row, constant GraniteTransMLAParams& p, uint i) {
#if GRANITE_MLA_QUANTIZED
    return granite_transmla_latent(row, p.rank_k + i);
#else
    return row[p.rank_k + GRANITE_MLA_QK_ROPE + i];
#endif
}

/* The transformed Q/K RoPE slices use DeepSeek-style interleaved input pairs
 * and split-half output pairs, matching TransMLA's decoupled-RoPE export. */
kernel void granite_transmla_rope(
    device half* q_out [[buffer(0)]],
    device const half* q_in [[buffer(1)]],
    device const half* kv_a [[buffer(2)]],
    device half* rope_key [[buffer(3)]],
    constant GraniteTransMLAParams& p [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= GRANITE_MLA_Q_WIDTH) return;
    uint head = index / GRANITE_MLA_Q_HEAD_DIM;
    uint dimension = index % GRANITE_MLA_Q_HEAD_DIM;
    if (dimension < GRANITE_MLA_QK_NOPE) {
        q_out[index] = q_in[index];
        return;
    }
    const uint pairs = GRANITE_MLA_QK_ROPE / 2;
    uint rope_dimension = dimension - GRANITE_MLA_QK_NOPE;
    uint pair = rope_dimension % pairs;
    float frequency = 1.0f / pow(
        GRANITE_ROPE_THETA,
        2.0f * float(pair) / float(GRANITE_MLA_QK_ROPE));
    float angle = float(p.position) * frequency;
    float c = cos(angle), s = sin(angle);
    device const half* q_rope =
        q_in + head * GRANITE_MLA_Q_HEAD_DIM +
        GRANITE_MLA_QK_NOPE;
    uint source = pair * 2;
    float q0 = float(q_rope[source]), q1 = float(q_rope[source + 1]);
    q_out[index] = rope_dimension < pairs
        ? half(q0 * c - q1 * s)
        : half(q0 * s + q1 * c);
    if (head == 0 && rope_dimension < GRANITE_MLA_QK_ROPE) {
        device const half* key = kv_a +
            p.rank_k + p.rank_v;
        float k0 = float(key[source]), k1 = float(key[source + 1]);
        rope_key[rope_dimension] = rope_dimension < pairs
            ? half(k0 * c - k1 * s)
            : half(k0 * s + k1 * c);
    }
}

kernel void granite_transmla_cache_append(
    device half* cache [[buffer(0)]],
    device const half* kv_a [[buffer(1)]],
    device const half* rope_key [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= GRANITE_MLA_APPEND_WIDTH) return;
    granite_transmla_store(cache + granite_transmla_row(p, p.sequence),
                           kv_a, rope_key, p, index);
}

/* Absorbs the non-RoPE key reconstruction into Q; the final RoPE section is
 * the independent decoupled query and is copied unchanged. */
kernel void granite_transmla_absorb(
    device half* query [[buffer(0)]],
    device const half* q [[buffer(1)]],
    device const half* kv_b [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    const uint query_width =
        p.rank_k + GRANITE_MLA_QK_ROPE;
    if (index >= GRANITE_HEADS * query_width) return;
    uint head = index / query_width;
    uint value = index % query_width;
    device const half* head_q =
        q + head * GRANITE_MLA_Q_HEAD_DIM;
    if (value >= p.rank_k) {
        query[index] =
            head_q[GRANITE_MLA_QK_NOPE +
                   value - p.rank_k];
        return;
    }
    float sum = 0.0f;
    for (uint dim = 0; dim < GRANITE_MLA_QK_NOPE; ++dim) {
        ulong row = (ulong)head * GRANITE_MLA_QK_NOPE + dim;
        sum += float(head_q[dim]) *
            float(kv_b[row * p.rank_k + value]);
    }
    query[index] = half(sum);
}

kernel void granite_transmla_scores(
    device float* scores [[buffer(0)]],
    device const half* query [[buffer(1)]],
    device const half* cache [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= GRANITE_HEADS * p.count) return;
    uint head = index / p.count, token = index % p.count;
    const uint query_width =
        p.rank_k + GRANITE_MLA_QK_ROPE;
    device const half* q = query + head * query_width;
    device const half* row = cache + granite_transmla_row(p, token);
    float sum = 0.0f;
    for (uint value = 0; value < query_width; ++value)
        sum += float(q[value]) * float(granite_transmla_key(row, p, value));
    scores[(ulong)head * p.context + token] =
        sum * GRANITE_ATTENTION_SCALE;
}

kernel void granite_transmla_softmax(
    device float* scores [[buffer(0)]],
    constant GraniteTransMLAParams& p [[buffer(1)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    if (head >= GRANITE_HEADS) return;
    device float* row = scores + (ulong)head * p.context;
    float maximum = -INFINITY;
    for (uint token = lane; token < p.count; token += 32)
        maximum = max(maximum, row[token]);
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (uint token = lane; token < p.count; token += 32) {
        float value = exp(row[token] - maximum);
        row[token] = value;
        sum += value;
    }
    sum = simd_sum(sum);
    float inverse = 1.0f / sum;
    for (uint token = lane; token < p.count; token += 32)
        row[token] *= inverse;
}

kernel void granite_transmla_latent_attention(
    device half* latent_out [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device const half* cache [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= GRANITE_HEADS * p.rank_v) return;
    uint head = index / p.rank_v;
    uint latent = index % p.rank_v;
    device const float* row = scores + (ulong)head * p.context;
    float sum = 0.0f;
    for (uint token = 0; token < p.count; ++token) {
        device const half* cached = cache + granite_transmla_row(p, token);
        sum += row[token] * float(granite_transmla_value(cached, p, latent));
    }
    latent_out[index] = half(sum);
}

kernel void granite_transmla_value_project(
    device half* attention [[buffer(0)]],
    device const half* latent [[buffer(1)]],
    device const half* kv_b [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= GRANITE_MLA_ATTENTION_DIM) return;
    uint head = index / GRANITE_MLA_VALUE;
    uint dimension = index % GRANITE_MLA_VALUE;
    device const half* head_latent =
        latent + head * p.rank_v;
    ulong row =
        (ulong)head * GRANITE_MLA_VALUE + dimension;
    float sum = 0.0f;
    for (uint latent_index = 0;
         latent_index < p.rank_v; ++latent_index)
        sum += float(head_latent[latent_index]) *
            float(kv_b[
                row * p.rank_v + latent_index]);
    attention[index] = half(sum);
}

kernel void granite_transmla_rope_batched(
    device half* q_out [[buffer(0)]],
    device const half* q_in [[buffer(1)]],
    device const half* kv_a [[buffer(2)]],
    device half* rope_key [[buffer(3)]],
    constant GraniteTransMLAParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint token = gid.y, index = gid.x;
    if (token >= p.count - p.sequence ||
        index >= GRANITE_MLA_Q_WIDTH) return;
    device const half* q = q_in +
        (ulong)token * GRANITE_MLA_Q_WIDTH;
    device half* out = q_out +
        (ulong)token * GRANITE_MLA_Q_WIDTH;
    uint head = index / GRANITE_MLA_Q_HEAD_DIM;
    uint dimension = index % GRANITE_MLA_Q_HEAD_DIM;
    if (dimension < GRANITE_MLA_QK_NOPE) {
        out[index] = q[index];
        return;
    }
    uint rope_dimension = dimension - GRANITE_MLA_QK_NOPE;
    uint pairs = GRANITE_MLA_QK_ROPE / 2;
    uint pair = rope_dimension % pairs;
    float frequency = 1.0f / pow(
        GRANITE_ROPE_THETA,
        2.0f * float(pair) / float(GRANITE_MLA_QK_ROPE));
    float angle =
        float(p.position + token) * frequency;
    float c = cos(angle), s = sin(angle);
    device const half* q_rope =
        q + head * GRANITE_MLA_Q_HEAD_DIM +
        GRANITE_MLA_QK_NOPE;
    uint source = pair * 2;
    float q0 = float(q_rope[source]), q1 = float(q_rope[source + 1]);
    out[index] = rope_dimension < pairs
        ? half(q0 * c - q1 * s)
        : half(q0 * s + q1 * c);
    if (head == 0) {
        device const half* key = kv_a +
            (ulong)token * p.kv_width +
            p.rank_k + p.rank_v;
        float k0 = float(key[source]), k1 = float(key[source + 1]);
        rope_key[(ulong)token * GRANITE_MLA_QK_ROPE + rope_dimension] =
            rope_dimension < pairs
                ? half(k0 * c - k1 * s)
                : half(k0 * s + k1 * c);
    }
}

kernel void granite_transmla_cache_append_batched(
    device half* cache [[buffer(0)]],
    device const half* kv_a [[buffer(1)]],
    device const half* rope_key [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint value = gid.x, token = gid.y;
    if (value >= GRANITE_MLA_APPEND_WIDTH ||
        token >= p.count - p.sequence) return;
    granite_transmla_store(cache + granite_transmla_row(p, p.sequence + token),
                           kv_a + (ulong)token * p.kv_width,
                           rope_key + (ulong)token * GRANITE_MLA_QK_ROPE, p, value);
}

#if GRANITE_MLA_QUANTIZED
kernel void granite_transmla_expand_keys(
    device half* output [[buffer(0)]],
    device const half* cache [[buffer(1)]],
    constant GraniteTransMLAParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint width = p.rank_k + GRANITE_MLA_QK_ROPE;
    if (gid.x >= width || gid.y >= p.count) return;
    device const half* row = cache + granite_transmla_row(p, gid.y);
    output[(ulong)gid.y * width + gid.x] = granite_transmla_key(row, p, gid.x);
}
#endif

kernel void granite_transmla_absorb_batched(
    device half* query [[buffer(0)]],
    device const half* q [[buffer(1)]],
    device const half* kv_b [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint value = gid.x, row = gid.y;
    const uint query_width =
        p.rank_k + GRANITE_MLA_QK_ROPE;
    if (value >= query_width ||
        row >= (p.count - p.sequence) * GRANITE_HEADS) return;
    uint token = row / GRANITE_HEADS, head = row % GRANITE_HEADS;
    device const half* head_q =
        q + (ulong)token * GRANITE_MLA_Q_WIDTH +
        head * GRANITE_MLA_Q_HEAD_DIM;
    if (value >= p.rank_k) {
        query[(ulong)row * query_width + value] =
            head_q[
                GRANITE_MLA_QK_NOPE +
                value - p.rank_k];
        return;
    }
    float sum = 0.0f;
    for (uint dimension = 0;
         dimension < GRANITE_MLA_QK_NOPE; ++dimension) {
        ulong weight_row =
            (ulong)head * GRANITE_MLA_QK_NOPE + dimension;
        sum += float(head_q[dimension]) *
            float(kv_b[
                weight_row * p.rank_k + value]);
    }
    query[(ulong)row * query_width + value] =
        half(sum);
}

kernel void granite_transmla_softmax_batched(
    device half* probabilities [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    constant GraniteTransMLAParams& p [[buffer(2)]],
    uint row [[thread_position_in_grid]]) {
    if (row >= (p.count - p.sequence) * GRANITE_HEADS) return;
    uint token = row / GRANITE_HEADS;
    uint visible = p.sequence + token + 1;
    device const float* in =
        scores + (ulong)row * p.count;
    device half* out =
        probabilities + (ulong)row * p.count;
    float maximum = -INFINITY;
    for (uint at = 0; at < visible; ++at)
        maximum = max(maximum, in[at]);
    float denominator = 0.0f;
    for (uint at = 0; at < visible; ++at)
        denominator += exp(in[at] - maximum);
    for (uint at = 0; at < visible; ++at)
        out[at] = half(
            exp(in[at] - maximum) / denominator);
    for (uint at = visible; at < p.count; ++at)
        out[at] = 0.0h;
}

kernel void granite_transmla_latent_transpose(
    device half* output [[buffer(0)]],
    device const half* cache [[buffer(1)]],
    constant GraniteTransMLAParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint token = gid.x, latent = gid.y;
    if (token >= p.count || latent >= p.rank_v)
        return;
    device const half* row = cache + granite_transmla_row(p, token);
    output[(ulong)latent * p.count + token] = granite_transmla_value(row, p, latent);
}

kernel void granite_transmla_value_project_batched(
    device half* output [[buffer(0)]],
    device const half* latent [[buffer(1)]],
    device const half* kv_b [[buffer(2)]],
    constant GraniteTransMLAParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint index = gid.x, token = gid.y;
    if (index >= GRANITE_MLA_ATTENTION_DIM ||
        token >= p.count - p.sequence) return;
    uint head = index / GRANITE_MLA_VALUE;
    uint dimension = index % GRANITE_MLA_VALUE;
    ulong weight_row =
        (ulong)head * GRANITE_MLA_VALUE + dimension;
    device const half* values =
        latent + (ulong)(token * GRANITE_HEADS + head) *
        p.rank_v;
    device const half* weights =
        kv_b + weight_row * p.rank_v;
    float sum = 0.0f;
    uint at = 0;
    for (; at + 4 <= p.rank_v; at += 4)
        sum += dot(
            float4(*(device const packed_half4*)(values + at)),
            float4(*(device const packed_half4*)(weights + at)));
    for (; at < p.rank_v; ++at)
        sum += float(values[at]) * float(weights[at]);
    output[(ulong)token * GRANITE_MLA_ATTENTION_DIM + index] =
        half(sum);
}

#if defined(QWEN_METAL_USE_TENSOR)
/* Batched matrix multiply for MLA scores and latent attention. */
#define GRANITE_TRANSMLA_GEMM(NAME, OUT_TYPE, STRIDE) \
kernel void NAME( \
    device OUT_TYPE* output [[buffer(0)]], \
    device half* input [[buffer(1)]], \
    device half* weights [[buffer(2)]], \
    constant GraniteTransMLABatchParams& p [[buffer(3)]], \
    threadgroup char* shared [[threadgroup(0)]], \
    uint2 threadgroup_position [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_threadgroup]]) { \
    constexpr uint TOKEN_TILE = 64; \
    constexpr uint OUTPUT_TILE = 64; \
    constexpr uint K_TILE = 32; \
    constexpr uint THREADS = 128; \
    uint tokens = p.tokens, rows = p.rows, cols = p.cols; \
    const uint weight_stride = (STRIDE); \
    uint token_base = \
        threadgroup_position.x * TOKEN_TILE; \
    uint row_base = \
        threadgroup_position.y * OUTPUT_TILE; \
    if (token_base >= tokens || row_base >= rows) return; \
    uint token_count = min( \
        TOKEN_TILE, tokens - token_base); \
    uint row_count = min(OUTPUT_TILE, rows - row_base); \
    threadgroup float* shared_output = \
        (threadgroup float*)shared; \
    auto weight_tensor = tensor( \
        weights + (ulong)row_base * weight_stride, \
        dextents<int32_t, 2>(cols, row_count), \
        array<int, 2>({1, int(weight_stride)})); \
    auto input_tensor = tensor( \
        input + (ulong)token_base * cols, \
        dextents<int32_t, 2>(cols, token_count), \
        array<int, 2>({1, int(cols)})); \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            TOKEN_TILE, OUTPUT_TILE, \
            static_cast<int>(dynamic_extent), false, true, true, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        execution_simdgroups<4>> multiply; \
    auto result = multiply.get_destination_cooperative_tensor< \
        decltype(input_tensor), decltype(weight_tensor), float>(); \
    for (uint column = 0; column < cols; column += K_TILE) { \
        uint width = min(K_TILE, cols - column); \
        auto weight_tile = tensor( \
            weights + (ulong)row_base * weight_stride + column, \
            dextents<int32_t, 2>(width, row_count), \
            array<int, 2>({1, int(weight_stride)})); \
        auto input_tile = tensor( \
            input + (ulong)token_base * cols + column, \
            dextents<int32_t, 2>(width, token_count), \
            array<int, 2>({1, int(cols)})); \
        multiply.run(input_tile, weight_tile, result); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    auto tile = tensor< \
        threadgroup float, dextents<int32_t, 2>, tensor_inline>( \
        shared_output, \
        dextents<int32_t, 2>(row_count, token_count), \
        array<int, 2>({1, int(OUTPUT_TILE)})); \
    result.store(tile); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint at = lane; \
         at < token_count * row_count; at += THREADS) { \
        uint token = at / row_count; \
        uint row = at % row_count; \
        output[ \
            (ulong)(token_base + token) * rows + \
            row_base + row] = OUT_TYPE( \
                shared_output[token * OUTPUT_TILE + row] * \
                p.scale); \
    } \
}
GRANITE_TRANSMLA_GEMM(granite_transmla_gemm_f16, half, p.cols)
GRANITE_TRANSMLA_GEMM(granite_transmla_gemm_f32, float,
                      GRANITE_MLA_QUANTIZED ? p.cols : GRANITE_MLA_KV_CACHE_VALUES)
#endif
#endif

// ==============================================================================
// 4. Linear Grouped-Query Attention (GQA 5:1 Single-Pass Online Softmax Decode)
// ==============================================================================

// Single-token decode attention in three parallel passes. The earlier kernel
// walked every cached token serially inside one SIMD group per query head.

// Pass 1: one thread per (cached token, KV head) reads the key once and scores
// the five query heads that share it.
kernel void qwen_gqa_decode_scores(
    device float*                scores       [[buffer(0)]], // [40, max_seq_len]
    device const half*           q_heads      [[buffer(1)]], // [40, 128]
    device const half*           keys         [[buffer(2)]],
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               seq_len      [[buffer(4)]],
    constant uint&               max_seq_len  [[buffer(5)]],
    uint2                        gid          [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint kv_head = gid.y;
    if (t >= seq_len || kv_head >= 8) return;

    constexpr float q_scale = GRANITE_ATTENTION_SCALE;
    ulong layer_stride = (ulong)max_seq_len * 1024;
    device const half4* key = (device const half4*)(
        keys + (ulong)layer_idx * layer_stride + (ulong)t * 1024 + kv_head * 128);
    device const half4* query = (device const half4*)(q_heads + kv_head * GRANITE_GROUP * 128);

    float sums[GRANITE_GROUP];
    for (uint j = 0; j < GRANITE_GROUP; ++j) sums[j] = 0.0f;
    for (uint i = 0; i < 32; ++i) {
        float4 k = float4(key[i]);
        for (uint j = 0; j < GRANITE_GROUP; ++j) sums[j] += dot(float4(query[j * 32 + i]), k);
    }
    for (uint j = 0; j < GRANITE_GROUP; ++j) {
        scores[(ulong)(kv_head * GRANITE_GROUP + j) * max_seq_len + t] = sums[j] * q_scale;
    }
}

// Pass 2: one SIMD group per query head normalizes its scores in place.
kernel void qwen_gqa_decode_softmax(
    device float*                scores       [[buffer(0)]],
    constant uint&               seq_len      [[buffer(1)]],
    constant uint&               max_seq_len  [[buffer(2)]],
    uint                         head_idx     [[threadgroup_position_in_grid]],
    uint                         lane         [[thread_index_in_threadgroup]]
) {
    if (head_idx >= GRANITE_HEADS) return;
    device float* row = scores + (ulong)head_idx * max_seq_len;

    float maximum = -INFINITY;
    for (uint t = lane; t < seq_len; t += 32) maximum = max(maximum, row[t]);
    maximum = simd_max(maximum);

    float sum = 0.0f;
    for (uint t = lane; t < seq_len; t += 32) {
        float e = exp(row[t] - maximum);
        row[t] = e;
        sum += e;
    }
    float inv = 1.0f / simd_sum(sum);
    for (uint t = lane; t < seq_len; t += 32) row[t] *= inv;
}

// Pass 3: one SIMD group per (KV head, four value dimensions) splits the
// cached tokens across its lanes. It reads each value vector once and applies
// it to every query head in the KV head's GQA group.
kernel void qwen_gqa_decode_values(
    device half*                 attn_out     [[buffer(0)]], // [40, 128]
    device const float*          scores       [[buffer(1)]],
    device const half*           values       [[buffer(2)]],
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               seq_len      [[buffer(4)]],
    constant uint&               max_seq_len  [[buffer(5)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint                         lane         [[thread_index_in_threadgroup]]
) {
    uint chunk = tg_pos.x;
#if defined(GRANITE_8B) || defined(GRANITE_30B)
    uint kv_head_idx = tg_pos.y;
    if (chunk >= 32 || kv_head_idx >= GRANITE_KV_HEADS) return;

    ulong layer_stride = (ulong)max_seq_len * 1024;
    device const half* value = values + (ulong)layer_idx * layer_stride +
                               kv_head_idx * 128 + chunk * 4;

    float4 accum[GRANITE_GROUP];
    for (uint group_head = 0; group_head < GRANITE_GROUP; ++group_head)
        accum[group_head] = float4(0.0f);
    for (uint t = lane; t < seq_len; t += 32) {
        float4 cached_value = float4(
            *(device const half4*)(value + (ulong)t * 1024));
        for (uint group_head = 0; group_head < GRANITE_GROUP; ++group_head) {
            device const float* row = scores +
                (ulong)(kv_head_idx * GRANITE_GROUP + group_head) * max_seq_len;
            accum[group_head] += row[t] * cached_value;
        }
    }
    for (uint group_head = 0; group_head < GRANITE_GROUP; ++group_head) {
        float4 total = float4(
            simd_sum(accum[group_head].x), simd_sum(accum[group_head].y),
            simd_sum(accum[group_head].z), simd_sum(accum[group_head].w));
        if (lane == 0) {
            uint head_idx = kv_head_idx * GRANITE_GROUP + group_head;
            *(device half4*)(attn_out + head_idx * 128 + chunk * 4) =
                half4(total);
        }
    }
#else
    uint head_idx = tg_pos.y;
    if (chunk >= 32 || head_idx >= GRANITE_HEADS) return;

    ulong layer_stride = (ulong)max_seq_len * 1024;
    device const half* value = values + (ulong)layer_idx * layer_stride +
                               (head_idx / GRANITE_GROUP) * 128 + chunk * 4;
    device const float* row = scores + (ulong)head_idx * max_seq_len;

    float4 accum = float4(0.0f);
    for (uint t = lane; t < seq_len; t += 32) {
        accum += row[t] * float4(*(device const half4*)(value + (ulong)t * 1024));
    }
    accum = float4(
        simd_sum(accum.x), simd_sum(accum.y),
        simd_sum(accum.z), simd_sum(accum.w));
    if (lane == 0) {
        *(device half4*)(attn_out + head_idx * 128 + chunk * 4) = half4(accum);
    }
#endif
}

// ==============================================================================
// 5. MLP Activation: SwiGLU & Residual Add
// ==============================================================================

kernel void qwen_swiglu(
    device half*                 out          [[buffer(0)]],
    device const half*           gate         [[buffer(1)]],
    device const half*           up           [[buffer(2)]],
    constant uint&               dim          [[buffer(3)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;

    float g = float(gate[gid]);
    float u = float(up[gid]);
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * u);
}

kernel void qwen_residual_add(
    device half*                 a            [[buffer(0)]],
    device const half*           b            [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    a[gid] = half(float(a[gid]) + float(b[gid]));
}

// ==============================================================================
// 7. QKV Bias Addition Operators
// ==============================================================================

kernel void qwen_bias_add_f32(
    device half*                 x            [[buffer(0)]],
    device const float*          bias         [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    x[gid] = half(float(x[gid]) + bias[gid]);
}

kernel void qwen_bias_add_f16(
    device half*                 x            [[buffer(0)]],
    device const half*           bias         [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    x[gid] = half(float(x[gid]) + float(bias[gid]));
}

kernel void qwen_fused_residual_rmsnorm(
    device half*                 residual     [[buffer(0)]],
    device half*                 out          [[buffer(1)]],
    device const half*           in           [[buffer(2)]],
    device const float*          weight       [[buffer(3)]],
    constant float&              eps          [[buffer(4)]],
    constant uint&               dim          [[buffer(5)]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
#if GRANITE_KIVI
    /* Four values per lane keep the 4096-wide residual in registers. */
    float4 x = float4(((device half4*)residual)[tid]) + float4(((device const half4*)in)[tid]);
    half4 stored = half4(x);
    ((device half4*)residual)[tid] = stored;
    float partial = simd_sum(dot(x, x));
    uint lane = tid % 32;
    if (!lane) shared_sum[tid / 32] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = rsqrt(simd_sum(shared_sum[lane]) / float(GRANITE_HIDDEN) + eps);
    ((device half4*)out)[tid] = half4(float4(stored) * rms * ((device const float4*)weight)[tid]);
#else
    float local_sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float val = float(residual[i]) + float(in[i]);
        residual[i] = half(val);
        local_sum_sq += val * val;
    }

    local_sum_sq = simd_sum(local_sum_sq);

    uint lane = tid % 32;
    uint simd_id = tid / 32;
    if (lane == 0) {
        shared_sum[simd_id] = local_sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_sum = 0.0f;
        uint num_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < num_simd; ++s) {
            total_sum += shared_sum[s];
        }
        shared_sum[0] = rsqrt((total_sum / float(dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_scale = shared_sum[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out[i] = half(float(residual[i]) * rms_scale * weight[i]);
    }
#endif
}

// ==============================================================================
// Batched RoPE & KV Cache Ingestion
// ==============================================================================

kernel void qwen_rope_batched(
    device half*                 q            [[buffer(0)]],
    device half*                 k            [[buffer(1)]],
    constant ulong&              base_pos     [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]],
    constant uint&               H_kv         [[buffer(4)]],
    constant float&              theta_base   [[buffer(5)]],
    constant uint&               M            [[buffer(6)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.y; // 0..63
    uint t = gid.z; // 0..M-1
    if (d >= 64 || t >= M) return;

    float freq = rope_frequency(theta_base, d);
    float angle = float(base_pos + ulong(t)) * freq;
    float cos_val = cos(angle) * GRANITE_ROPE_MSCALE;
    float sin_val = sin(angle) * GRANITE_ROPE_MSCALE;

    if (gid.x < H_q) {
        uint base = t * (H_q * 128) + gid.x * 128;
        float x0 = float(q[base + d]);
        float x1 = float(q[base + d + 64]);
        q[base + d]      = half(x0 * cos_val - x1 * sin_val);
        q[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }

    if (gid.x < H_kv) {
        uint base = t * (H_kv * 128) + gid.x * 128;
        float x0 = float(k[base + d]);
        float x1 = float(k[base + d + 64]);
        k[base + d]      = half(x0 * cos_val - x1 * sin_val);
        k[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }
}

kernel void qwen_kv_cache_append_batched(
    device half*                 keys         [[buffer(0)]],
    device half*                 values       [[buffer(1)]],
    device const half*           k_in         [[buffer(2)]],
    device const half*           v_in         [[buffer(3)]],
    constant uint&               layer_idx    [[buffer(4)]],
    constant uint&               base_pos     [[buffer(5)]],
    constant uint&               max_seq_len  [[buffer(6)]],
    constant uint&               H_kv         [[buffer(7)]],
    constant uint&               M            [[buffer(8)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint h = gid.x; // 0..H_kv-1
    uint d = gid.y; // 0..127
    uint t = gid.z; // 0..M-1
    if (h >= H_kv || d >= 128 || t >= M) return;

    constexpr ulong head_stride = 128;
    ulong seq_stride = (ulong)H_kv * head_stride;
    ulong layer_stride = (ulong)max_seq_len * seq_stride;
    ulong pool_offset = (ulong)layer_idx * layer_stride +
                        ((ulong)base_pos + t) * seq_stride + (ulong)h * head_stride + d;
    uint in_offset = t * seq_stride + h * head_stride + d;

    keys[pool_offset] = k_in[in_offset];
    values[pool_offset] = v_in[in_offset];
}

// ==============================================================================
// Batched RMSNorm & Fused Residual
// ==============================================================================

kernel void qwen_rmsnorm_batched(
    device half*                 out          [[buffer(0)]],
    device const half*           in           [[buffer(1)]],
    device const float*          weight       [[buffer(2)]],
    constant float&              eps          [[buffer(3)]],
    constant uint&               dim          [[buffer(4)]],
    uint                         t            [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
    device const half* in_row = in + (ulong)t * dim;
    device half* out_row = out + (ulong)t * dim;

    float local_sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float val = float(in_row[i]);
        local_sum_sq += val * val;
    }
    local_sum_sq = simd_sum(local_sum_sq);

    uint lane = tid % 32;
    uint simd_id = tid / 32;
    if (lane == 0) shared_sum[simd_id] = local_sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_sum = 0.0f;
        uint num_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < num_simd; ++s) total_sum += shared_sum[s];
        shared_sum[0] = rsqrt((total_sum / float(dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_scale = shared_sum[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out_row[i] = half(float(in_row[i]) * rms_scale * weight[i]);
    }
}

kernel void qwen_fused_residual_rmsnorm_batched(
    device half*                 residual     [[buffer(0)]],
    device half*                 out          [[buffer(1)]],
    device const half*           in           [[buffer(2)]],
    device const float*          weight       [[buffer(3)]],
    constant float&              eps          [[buffer(4)]],
    constant uint&               dim          [[buffer(5)]],
    uint                         t            [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
    device half* res_row = residual + (ulong)t * dim;
    device half* out_row = out + (ulong)t * dim;
    device const half* in_row = in + (ulong)t * dim;

    float local_sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float val = float(res_row[i]) + float(in_row[i]);
        res_row[i] = half(val);
        local_sum_sq += val * val;
    }
    local_sum_sq = simd_sum(local_sum_sq);

    uint lane = tid % 32;
    uint simd_id = tid / 32;
    if (lane == 0) shared_sum[simd_id] = local_sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_sum = 0.0f;
        uint num_simd = (tg_size + 31) / 32;
        for (uint s = 0; s < num_simd; ++s) total_sum += shared_sum[s];
        shared_sum[0] = rsqrt((total_sum / float(dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_scale = shared_sum[0];
    for (uint i = tid; i < dim; i += tg_size) {
        out_row[i] = half(float(res_row[i]) * rms_scale * weight[i]);
    }
}

// ==============================================================================
// Batched Causal GQA (Grid dispatch uses MTLSizeMake(40, M, 1))
// ==============================================================================

kernel void qwen_causal_gqa_batched(
    device half*                 attn_out     [[buffer(0)]],
    device const half*           q_heads      [[buffer(1)]],
    device const half*           keys         [[buffer(2)]],
    device const half*           values       [[buffer(3)]],
    constant uint&               layer_idx    [[buffer(4)]],
    constant uint&               base_pos     [[buffer(5)]],
    constant uint&               max_seq_len  [[buffer(6)]],
    constant uint&               M            [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_index_in_threadgroup]]
) {
    uint head_idx  = tg_pos.x;   // 0..39
    uint token_idx = tg_pos.y;   // 0..M-1
    if (head_idx >= GRANITE_HEADS || token_idx >= M) return;

    uint kv_head_idx = head_idx / GRANITE_GROUP;
    constexpr float q_scale = GRANITE_ATTENTION_SCALE;

    constexpr ulong head_stride = 128;
    constexpr ulong seq_stride = 8 * head_stride;
    ulong layer_stride = (ulong)max_seq_len * seq_stride;

    float q_values[4];
    float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint q_offset = token_idx * (GRANITE_HEADS * 128) + head_idx * 128 + tid;
    for (uint i = 0; i < 4; ++i) {
        q_values[i] = float(q_heads[q_offset + i * 32]);
    }
    uint seq_len = base_pos + token_idx + 1; // Causal visibility up to current token

    float m_prev = -1e9f;
    float d_prev = 0.0f;

    for (uint t = 0; t < seq_len; ++t) {
        ulong k_offset = (ulong)layer_idx * layer_stride + (ulong)t * seq_stride +
                         (ulong)kv_head_idx * head_stride;
        float lane_dot = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            lane_dot += q_values[i] * float(keys[k_offset + tid + i * 32]);
        }
        float score = simd_sum(lane_dot) * q_scale;
        float m_new = max(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float beta = exp(score - m_new);
        d_prev = d_prev * alpha + beta;
        m_prev = m_new;

        ulong v_offset = (ulong)layer_idx * layer_stride +
                         (ulong)t * seq_stride + (ulong)kv_head_idx * head_stride;
        for (uint i = 0; i < 4; ++i) {
            float v_val = float(values[v_offset + tid + i * 32]);
            accum[i] = accum[i] * alpha + beta * v_val;
        }
    }

    float inv_denom = 1.0f / (d_prev + 1e-6f);
    uint out_offset = token_idx * (GRANITE_HEADS * 128) + head_idx * 128 + tid;
    for (uint i = 0; i < 4; ++i) {
        attn_out[out_offset + i * 32] = half(accum[i] * inv_denom);
    }
}

#if defined(QWEN_METAL_USE_TENSOR)
kernel void qwen_causal_gqa_batched_metal4(
    device half*                 attn_out     [[buffer(0)]],
    device half*                 q_heads      [[buffer(1)]],
    device half*                 keys         [[buffer(2)]],
    device half*                 values       [[buffer(3)]],
    constant uint&               layer_idx    [[buffer(4)]],
    constant uint&               base_pos     [[buffer(5)]],
    constant uint&               max_seq_len  [[buffer(6)]],
    constant uint&               M            [[buffer(7)]],
    threadgroup char*            shared       [[threadgroup(0)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    ushort                       tid          [[thread_index_in_threadgroup]]
) {
    constexpr uint QUERY_TILE = GRANITE_MPP_QUERY_TILE;
    constexpr uint KEY_TILE = 32;
    constexpr uint HEAD_DIM = 128;
    constexpr uint THREADS = 128;
    constexpr uint SEQ_STRIDE = 8 * HEAD_DIM;
    constexpr float Q_SCALE = GRANITE_ATTENTION_SCALE;
    constexpr uint SCORE_BYTES = QUERY_TILE * KEY_TILE * sizeof(float);
    constexpr uint PROB_BYTES = QUERY_TILE * KEY_TILE * sizeof(half);
    constexpr uint OUTPUT_BYTES = QUERY_TILE * HEAD_DIM * sizeof(float);

    uint head_idx = tg_pos.x;
    uint query_base = tg_pos.y * QUERY_TILE;
    if (head_idx >= GRANITE_HEADS || query_base >= M) return;

    uint kv_head_idx = head_idx / GRANITE_GROUP;
    uint query_count = min(QUERY_TILE, M - query_base);
    uint key_end = base_pos + query_base + query_count;
    ulong layer_stride = (ulong)max_seq_len * SEQ_STRIDE;
    ulong layer_offset = (ulong)layer_idx * layer_stride;

    threadgroup float* scores = (threadgroup float*)shared;
    threadgroup half* probabilities =
        (threadgroup half*)(shared + SCORE_BYTES);
    threadgroup float* chunk_output =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES);
#if GRANITE_KIVI
    // One thread per output channel. A register accumulator leaves room for
    // twice as many queries without changing the 32-key softmax reduction.
    float accumulator[QUERY_TILE] = {};
    threadgroup float* running_max =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES + OUTPUT_BYTES);
#else
    threadgroup float* accumulator =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES + OUTPUT_BYTES);
    threadgroup float* running_max =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES + 2 * OUTPUT_BYTES);
    for (uint i = tid; i < QUERY_TILE * HEAD_DIM; i += THREADS) {
        accumulator[i] = 0.0f;
    }
#endif
    threadgroup float* running_sum = running_max + QUERY_TILE;
    threadgroup float* chunk_max = running_sum + QUERY_TILE;
    threadgroup float* chunk_sum = chunk_max + QUERY_TILE;
    threadgroup float* alpha = chunk_sum + QUERY_TILE;
    threadgroup float* beta = alpha + QUERY_TILE;

    for (uint row = tid; row < QUERY_TILE; row += THREADS) {
        running_max[row] = -INFINITY;
        running_sum[row] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* q_ptr =
        q_heads + (ulong)query_base * GRANITE_HEADS * HEAD_DIM + head_idx * HEAD_DIM;
    auto query_shape = tensor(q_ptr,
                              dextents<int32_t, 2>(HEAD_DIM, query_count),
                              array<int, 2>({1, int(GRANITE_HEADS * HEAD_DIM)}));

    for (uint key_base = 0; key_base < key_end; key_base += KEY_TILE) {
        uint key_count = min(KEY_TILE, key_end - key_base);
        ulong k_offset = layer_offset + (ulong)key_base * SEQ_STRIDE +
                         kv_head_idx * HEAD_DIM;
        device half* k_ptr = keys + k_offset;
        auto key_shape = tensor(k_ptr,
                                dextents<int32_t, 2>(HEAD_DIM, key_count),
                                array<int, 2>({1, int(SEQ_STRIDE)}));

        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                QUERY_TILE, KEY_TILE, static_cast<int>(dynamic_extent),
                false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<4>> qk_multiply;
        auto qk_result = qk_multiply.get_destination_cooperative_tensor<
            decltype(query_shape), decltype(key_shape), float>();
        qk_multiply.run(query_shape, key_shape, qk_result);
        auto score_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            scores, dextents<int32_t, 2>(key_count, query_count),
            array<int, 2>({1, int(KEY_TILE)}));
        qk_result.store(score_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint simd_group = tid / 32;
        uint lane = tid % 32;
        for (uint row = simd_group; row < query_count; row += 4) {
            uint query_pos = base_pos + query_base + row;
            bool valid = lane < key_count && key_base + lane <= query_pos;
            float score = valid ? scores[row * KEY_TILE + lane] * Q_SCALE : -INFINITY;
            float row_max = simd_max(score);
            float p = valid ? exp(score - row_max) : 0.0f;
            half p_half = half(p);
            float row_sum = simd_sum(float(p_half));
            probabilities[row * KEY_TILE + lane] = p_half;
            if (lane == 0) {
                chunk_max[row] = row_max;
                chunk_sum[row] = row_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device half* v_ptr =
            values + layer_offset +
            (ulong)key_base * SEQ_STRIDE + kv_head_idx * HEAD_DIM;
#if GRANITE_KIVI
        // PV can read the dense single-layer staging buffer in row order.
        auto value_shape = tensor(
            v_ptr, dextents<int32_t, 2>(HEAD_DIM, key_count),
            array<int, 2>({1, int(SEQ_STRIDE)}));
#else
        threadgroup half* value_tile = (threadgroup half*)(
            shared + SCORE_BYTES + PROB_BYTES + 2 * OUTPUT_BYTES +
            6 * QUERY_TILE * sizeof(float));
        for (uint i = tid; i < HEAD_DIM * KEY_TILE; i += THREADS) {
            uint dim = i / KEY_TILE;
            uint key = i % KEY_TILE;
            value_tile[i] = key < key_count
                ? v_ptr[(ulong)key * SEQ_STRIDE + dim]
                : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto value_shape = tensor(
            value_tile, dextents<int32_t, 2>(key_count, HEAD_DIM),
            array<int, 2>({1, int(KEY_TILE)}));
#endif
        auto probability_shape = tensor(
            probabilities, dextents<int32_t, 2>(key_count, query_count),
            array<int, 2>({1, int(KEY_TILE)}));

        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                QUERY_TILE, HEAD_DIM, static_cast<int>(dynamic_extent),
                false, !GRANITE_KIVI, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<4>> pv_multiply;
        auto pv_result = pv_multiply.get_destination_cooperative_tensor<
            decltype(probability_shape), decltype(value_shape), float>();
        pv_multiply.run(probability_shape, value_shape, pv_result);
        auto output_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            chunk_output, dextents<int32_t, 2>(HEAD_DIM, query_count),
            array<int, 2>({1, int(HEAD_DIM)}));
        pv_result.store(output_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row = tid; row < query_count; row += THREADS) {
            float old_sum = running_sum[row];
            float tile_sum = chunk_sum[row];
            if (tile_sum == 0.0f) {
                alpha[row] = 1.0f;
                beta[row] = 0.0f;
            } else if (old_sum == 0.0f) {
                alpha[row] = 0.0f;
                beta[row] = 1.0f;
                running_max[row] = chunk_max[row];
                running_sum[row] = tile_sum;
            } else {
                float new_max = max(running_max[row], chunk_max[row]);
                float row_alpha = exp(running_max[row] - new_max);
                float row_beta = exp(chunk_max[row] - new_max);
                alpha[row] = row_alpha;
                beta[row] = row_beta;
                running_max[row] = new_max;
                running_sum[row] = old_sum * row_alpha + tile_sum * row_beta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if GRANITE_KIVI
        #pragma unroll
        for (uint row = 0; row < QUERY_TILE; ++row) {
            if (row < query_count)
                accumulator[row] = accumulator[row] * alpha[row] +
                                   chunk_output[row * HEAD_DIM + tid] * beta[row];
        }
#else
        for (uint i = tid; i < query_count * HEAD_DIM; i += THREADS) {
            uint row = i / HEAD_DIM;
            accumulator[i] = accumulator[i] * alpha[row] +
                             chunk_output[i] * beta[row];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if GRANITE_KIVI
    #pragma unroll
    for (uint row = 0; row < QUERY_TILE; ++row) {
        if (row < query_count)
            attn_out[(ulong)(query_base + row) * GRANITE_HEADS * HEAD_DIM + head_idx * HEAD_DIM + tid] =
                half(accumulator[row] / (running_sum[row] + 1e-6f));
    }
#else
    for (uint i = tid; i < query_count * HEAD_DIM; i += THREADS) {
        uint row = i / HEAD_DIM;
        uint dim = i % HEAD_DIM;
        float value = accumulator[i] / (running_sum[row] + 1e-6f);
        attn_out[(ulong)(query_base + row) * GRANITE_HEADS * HEAD_DIM +
                 head_idx * HEAD_DIM + dim] = half(value);
    }
#endif
}

#if GRANITE_KIVI
/* KIVI prefill attention over the dense single-layer staging buffers. It keeps the 32-key tiles, the
 * softmax groups and the arithmetic of qwen_causal_gqa_batched_metal4, so its results are bit-identical,
 * but a thread accumulates the PV elements it owns in the cooperative tensor instead of reading the
 * product back from threadgroup memory, and the key tiles that precede every query of a full query tile
 * take static shapes and no mask. Eight SIMD groups take 64 queries of a head.
 *
 * The layout of a cooperative tensor is the implementation's. granite_kivi_gqa_layout reports it, and the
 * host dispatches this kernel only where a thread's elements come in runs of four that share a query. */
typedef tensor<device half, extents<int32_t, 128, GRANITE_KIVI_QUERY_TILE>, tensor_inline> KiviQueryTile;
typedef tensor<device half, extents<int32_t, 128, 32>, tensor_inline> KiviKeyTile;
typedef tensor<threadgroup float, extents<int32_t, 32, GRANITE_KIVI_QUERY_TILE>, tensor_inline> KiviScoreTile;
typedef tensor<threadgroup half, extents<int32_t, 32, GRANITE_KIVI_QUERY_TILE>, tensor_inline> KiviProbabilityTile;
typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> KiviEdgeTile;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> KiviEdgeScores;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> KiviEdgeProbabilities;
typedef execution_simdgroups<GRANITE_KIVI_ATTENTION_THREADS / 32> KiviAttentionScope;
typedef matmul2d<matmul2d_descriptor(GRANITE_KIVI_QUERY_TILE, 32, 128, false, true, true,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 KiviAttentionScope> KiviScoreProduct;
typedef matmul2d<matmul2d_descriptor(GRANITE_KIVI_QUERY_TILE, 32, static_cast<int>(dynamic_extent), false, true, true,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 KiviAttentionScope> KiviEdgeScoreProduct;
typedef matmul2d<matmul2d_descriptor(GRANITE_KIVI_QUERY_TILE, 128, 32, false, false, true,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 KiviAttentionScope> KiviValueProduct;
typedef matmul2d<matmul2d_descriptor(GRANITE_KIVI_QUERY_TILE, 128, static_cast<int>(dynamic_extent), false, false, true,
                                     matmul2d_descriptor::mode::multiply_accumulate),
                 KiviAttentionScope> KiviEdgeValueProduct;

/* For each thread, the query << 16 | channel of every PV element it owns, for the static product and then
 * for the edge product; UINT_MAX where an element is not valid. One threadgroup. */
kernel void granite_kivi_gqa_layout(
    device uint*                 layout       [[buffer(0)]],
    ushort                       tid          [[thread_index_in_threadgroup]]
) {
    constexpr uint OWNED = GRANITE_KIVI_ATTENTION_OWNED;
    KiviValueProduct interior_product;
    KiviEdgeValueProduct edge_product;
    auto interior = interior_product.get_destination_cooperative_tensor<KiviProbabilityTile, KiviKeyTile, float>();
    auto edge = edge_product.get_destination_cooperative_tensor<KiviEdgeProbabilities, KiviEdgeTile, float>();
    for (uint16_t i = 0; i < OWNED; ++i) {
        uint first = UINT_MAX, second = UINT_MAX;
        if (interior.get_capacity() == OWNED && interior.is_valid_element(i)) {
            auto at = interior.get_multidimensional_index(i);
            first = uint(at[1]) << 16 | uint(at[0]);
        }
        if (edge.get_capacity() == OWNED && edge.is_valid_element(i)) {
            auto at = edge.get_multidimensional_index(i);
            second = uint(at[1]) << 16 | uint(at[0]);
        }
        layout[tid * 2 * OWNED + i] = first;
        layout[(tid * 2 + 1) * OWNED + i] = second;
    }
}

/* Folds a 32-key tile into a query's running softmax, and returns the factors that rescale what was
 * accumulated before the tile and the tile's own product. */
static inline float2 kivi_gqa_merge(thread float& state_max, thread float& state_sum,
                                    float tile_max, float tile_sum) {
    if (tile_sum == 0.0f) return float2(1.0f, 0.0f);
    if (state_sum == 0.0f) {
        state_max = tile_max;
        state_sum = tile_sum;
        return float2(0.0f, 1.0f);
    }
    float merged = max(state_max, tile_max);
    float2 scale = float2(exp(state_max - merged), exp(tile_max - merged));
    state_max = merged;
    state_sum = state_sum * scale.x + tile_sum * scale.y;
    return scale;
}

kernel void granite_kivi_causal_gqa_batched(
    device half*                 attn_out     [[buffer(0)]],
    device half*                 q_heads      [[buffer(1)]],
    device half*                 keys         [[buffer(2)]],
    device half*                 values       [[buffer(3)]],
    constant uint&               layer_idx    [[buffer(4)]],
    constant uint&               base_pos     [[buffer(5)]],
    constant uint&               max_seq_len  [[buffer(6)]],
    constant uint&               M            [[buffer(7)]],
    threadgroup char*            shared       [[threadgroup(0)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    ushort                       tid          [[thread_index_in_threadgroup]]
) {
    constexpr uint QUERY_TILE = GRANITE_KIVI_QUERY_TILE;
    constexpr uint KEY_TILE = 32;
    constexpr uint HEAD_DIM = 128;
    constexpr uint SIMD_GROUPS = GRANITE_KIVI_ATTENTION_THREADS / 32;
    constexpr uint SOFTMAX_ROWS = QUERY_TILE / SIMD_GROUPS;  /* queries a SIMD group normalizes */
    constexpr uint OWNED = GRANITE_KIVI_ATTENTION_OWNED;
    constexpr uint SEQ_STRIDE = GRANITE_KV_HEADS * HEAD_DIM;
    constexpr float Q_SCALE = GRANITE_ATTENTION_SCALE;

    uint head_idx = tg_pos.x;
    uint query_base = tg_pos.y * QUERY_TILE;
    if (head_idx >= GRANITE_HEADS || query_base >= M) return;

    uint kv_head_idx = head_idx / GRANITE_GROUP;
    uint query_count = min(QUERY_TILE, M - query_base);
    uint key_end = base_pos + query_base + query_count;
    ulong layer_offset = (ulong)layer_idx * max_seq_len * SEQ_STRIDE;
    uint simd_group = tid / 32;
    uint lane = tid % 32;

    threadgroup float* scores = (threadgroup float*)shared;
    threadgroup half* probabilities = (threadgroup half*)(scores + QUERY_TILE * KEY_TILE);
    threadgroup float* running_max = (threadgroup float*)(probabilities + QUERY_TILE * KEY_TILE);
    threadgroup float* running_sum = running_max + QUERY_TILE;
    threadgroup float* chunk_max = running_sum + QUERY_TILE;
    threadgroup float* chunk_sum = chunk_max + QUERY_TILE;
    threadgroup float* alpha = chunk_sum + QUERY_TILE;
    threadgroup float* beta = alpha + QUERY_TILE;

    if (tid < QUERY_TILE) {
        running_max[tid] = -INFINITY;
        running_sum[tid] = 0.0f;
        alpha[tid] = 1.0f;
        beta[tid] = 0.0f;
    }

    /* The query of each run of four elements this thread owns in a PV product. */
    uint rows[OWNED / 4];
    {
        KiviValueProduct product;
        auto owned = product.get_destination_cooperative_tensor<KiviProbabilityTile, KiviKeyTile, float>();
        #pragma clang loop unroll(full)
        for (uint16_t run = 0; run < OWNED / 4; ++run)
            rows[run] = uint(owned.get_multidimensional_index(run * 4)[1]);
    }
    float accumulator[OWNED] = {};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* q_ptr = q_heads + (ulong)query_base * GRANITE_HEADS * HEAD_DIM + head_idx * HEAD_DIM;

    /* Interior tiles. Lane j < SOFTMAX_ROWS of a SIMD group keeps the running softmax of query
     * simd_group + SIMD_GROUPS * j in registers. */
    uint interior_end = query_count == QUERY_TILE ? (base_pos + query_base) / KEY_TILE * KEY_TILE : 0;
    float state_max = -INFINITY, state_sum = 0.0f;
    for (uint key_base = 0; key_base < interior_end; key_base += KEY_TILE) {
        ulong offset = layer_offset + (ulong)key_base * SEQ_STRIDE + kv_head_idx * HEAD_DIM;
        KiviQueryTile query_tile(q_ptr, extents<int32_t, HEAD_DIM, QUERY_TILE>(),
                                 array<int, 2>({1, int(GRANITE_HEADS * HEAD_DIM)}));
        KiviKeyTile key_tile(keys + offset, extents<int32_t, HEAD_DIM, KEY_TILE>(),
                             array<int, 2>({1, int(SEQ_STRIDE)}));
        KiviScoreProduct score_product;
        auto qk = score_product.get_destination_cooperative_tensor<KiviQueryTile, KiviKeyTile, float>();
        score_product.run(query_tile, key_tile, qk);
        KiviScoreTile score_tile(scores, extents<int32_t, KEY_TILE, QUERY_TILE>(),
                                 array<int, 2>({1, int(KEY_TILE)}));
        qk.store(score_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_max = 0.0f, tile_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SOFTMAX_ROWS; ++j) {
            uint row = simd_group + SIMD_GROUPS * j;
            float score = scores[row * KEY_TILE + lane] * Q_SCALE;
            float row_max = simd_max(score);
            half p = half(exp(score - row_max));
            float row_sum = simd_sum(float(p));
            probabilities[row * KEY_TILE + lane] = p;
            tile_max = lane == j ? row_max : tile_max;
            tile_sum = lane == j ? row_sum : tile_sum;
        }
        if (lane < SOFTMAX_ROWS) {
            uint row = simd_group + SIMD_GROUPS * lane;
            float2 scale = kivi_gqa_merge(state_max, state_sum, tile_max, tile_sum);
            alpha[row] = scale.x;
            beta[row] = scale.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        KiviKeyTile value_tile(values + offset, extents<int32_t, HEAD_DIM, KEY_TILE>(),
                               array<int, 2>({1, int(SEQ_STRIDE)}));
        KiviProbabilityTile probability_tile(probabilities, extents<int32_t, KEY_TILE, QUERY_TILE>(),
                                             array<int, 2>({1, int(KEY_TILE)}));
        KiviValueProduct value_product;
        auto pv = value_product.get_destination_cooperative_tensor<KiviProbabilityTile, KiviKeyTile, float>();
        value_product.run(probability_tile, value_tile, pv);
        #pragma clang loop unroll(full)
        for (uint16_t run = 0; run < OWNED / 4; ++run) {
            float a = alpha[rows[run]], b = beta[rows[run]];
            #pragma clang loop unroll(full)
            for (uint16_t i = run * 4; i < run * 4 + 4; ++i)
                accumulator[i] = accumulator[i] * a + pv[i] * b;
        }
    }
    if (interior_end != 0) {
        if (lane < SOFTMAX_ROWS) {
            uint row = simd_group + SIMD_GROUPS * lane;
            running_max[row] = state_max;
            running_sum[row] = state_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Edge tiles: the keys among the queries themselves, and every tile of a partial query tile. */
    KiviEdgeTile query_shape(q_ptr, dextents<int32_t, 2>(HEAD_DIM, query_count),
                             array<int, 2>({1, int(GRANITE_HEADS * HEAD_DIM)}));
    for (uint key_base = interior_end; key_base < key_end; key_base += KEY_TILE) {
        uint key_count = min(KEY_TILE, key_end - key_base);
        ulong offset = layer_offset + (ulong)key_base * SEQ_STRIDE + kv_head_idx * HEAD_DIM;
        KiviEdgeTile key_shape(keys + offset, dextents<int32_t, 2>(HEAD_DIM, key_count),
                               array<int, 2>({1, int(SEQ_STRIDE)}));
        KiviEdgeScoreProduct score_product;
        auto qk = score_product.get_destination_cooperative_tensor<KiviEdgeTile, KiviEdgeTile, float>();
        score_product.run(query_shape, key_shape, qk);
        KiviEdgeScores score_tile(scores, dextents<int32_t, 2>(key_count, query_count),
                                  array<int, 2>({1, int(KEY_TILE)}));
        qk.store(score_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint row = simd_group; row < query_count; row += SIMD_GROUPS) {
            uint query_pos = base_pos + query_base + row;
            bool valid = lane < key_count && key_base + lane <= query_pos;
            float score = valid ? scores[row * KEY_TILE + lane] * Q_SCALE : -INFINITY;
            float row_max = simd_max(score);
            half p = half(valid ? exp(score - row_max) : 0.0f);
            float row_sum = simd_sum(float(p));
            probabilities[row * KEY_TILE + lane] = p;
            if (lane == 0) {
                chunk_max[row] = row_max;
                chunk_sum[row] = row_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < query_count) {
            float merged_max = running_max[tid], merged_sum = running_sum[tid];
            float2 scale = kivi_gqa_merge(merged_max, merged_sum, chunk_max[tid], chunk_sum[tid]);
            running_max[tid] = merged_max;
            running_sum[tid] = merged_sum;
            alpha[tid] = scale.x;
            beta[tid] = scale.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        KiviEdgeTile value_shape(values + offset, dextents<int32_t, 2>(HEAD_DIM, key_count),
                                 array<int, 2>({1, int(SEQ_STRIDE)}));
        KiviEdgeProbabilities probability_shape(probabilities, dextents<int32_t, 2>(key_count, query_count),
                                                array<int, 2>({1, int(KEY_TILE)}));
        KiviEdgeValueProduct value_product;
        auto pv = value_product.get_destination_cooperative_tensor<KiviEdgeProbabilities, KiviEdgeTile, float>();
        value_product.run(probability_shape, value_shape, pv);
        #pragma clang loop unroll(full)
        for (uint16_t run = 0; run < OWNED / 4; ++run) {
            float a = alpha[rows[run]], b = beta[rows[run]];
            #pragma clang loop unroll(full)
            for (uint16_t i = run * 4; i < run * 4 + 4; ++i)
                accumulator[i] = accumulator[i] * a + pv[i] * b;
        }
    }

    KiviValueProduct product;
    auto owned = product.get_destination_cooperative_tensor<KiviProbabilityTile, KiviKeyTile, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < OWNED; ++i) {
        auto at = owned.get_multidimensional_index(i);
        uint row = uint(at[1]);
        if (row < query_count)
            attn_out[(ulong)(query_base + row) * GRANITE_HEADS * HEAD_DIM + head_idx * HEAD_DIM + uint(at[0])] =
                half(accumulator[i] / (running_sum[row] + 1e-6f));
    }
}
#endif
#endif
