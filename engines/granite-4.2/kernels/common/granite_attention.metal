#include <metal_stdlib>
#include "granite_config.h"
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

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
    constexpr uint QUERY_TILE = 16;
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
    threadgroup float* accumulator =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES + OUTPUT_BYTES);
    threadgroup float* running_max =
        (threadgroup float*)(shared + SCORE_BYTES + PROB_BYTES + 2 * OUTPUT_BYTES);
    threadgroup float* running_sum = running_max + QUERY_TILE;
    threadgroup float* chunk_max = running_sum + QUERY_TILE;
    threadgroup float* chunk_sum = chunk_max + QUERY_TILE;
    threadgroup float* alpha = chunk_sum + QUERY_TILE;
    threadgroup float* beta = alpha + QUERY_TILE;

    for (uint i = tid; i < QUERY_TILE * HEAD_DIM; i += THREADS) {
        accumulator[i] = 0.0f;
    }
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

        auto probability_shape = tensor(
            probabilities, dextents<int32_t, 2>(key_count, query_count),
            array<int, 2>({1, int(KEY_TILE)}));
        auto value_shape = tensor(
            value_tile, dextents<int32_t, 2>(key_count, HEAD_DIM),
            array<int, 2>({1, int(KEY_TILE)}));

        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                QUERY_TILE, HEAD_DIM, static_cast<int>(dynamic_extent),
                false, true, true,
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

        for (uint i = tid; i < query_count * HEAD_DIM; i += THREADS) {
            uint row = i / HEAD_DIM;
            accumulator[i] = accumulator[i] * alpha[row] +
                             chunk_output[i] * beta[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < query_count * HEAD_DIM; i += THREADS) {
        uint row = i / HEAD_DIM;
        uint dim = i % HEAD_DIM;
        float value = accumulator[i] / (running_sum[row] + 1e-6f);
        attn_out[(ulong)(query_base + row) * GRANITE_HEADS * HEAD_DIM +
                 head_idx * HEAD_DIM + dim] = half(value);
    }
}
#endif
