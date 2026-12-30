/* Gemma 4 31B attention/norm/activation kernels (Step 2b, Q8_0).
 *
 * Parameterized where Granite's kernels were hardcoded: head_dim is
 * 256 (sliding) or 512 (full), RoPE is "default" (theta 10000, all
 * pairs rotated) or "proportional" (theta 1e6, first 64 of 256 pairs
 * rotated, NoPE tail), attention scale is 1.0, and sliding layers are
 * masked to exactly `window` visible keys with an exclusive lower
 * bound (kv_idx > q_idx - window), matching HF's sliding_window_overlay.
 */

#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// 1. RMSNorm over the hidden dimension, one threadgroup per row.
// ==============================================================================

kernel void gemma4_rmsnorm_batched(
    device half*                 out          [[buffer(0)]], // [M, dim]
    device const half*           in           [[buffer(1)]], // [M, dim]
    device const float*          weight       [[buffer(2)]], // F32
    constant float&              eps          [[buffer(3)]],
    constant uint&               dim          [[buffer(4)]],
    constant uint&               M            [[buffer(5)]],
    uint                         t            [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
    if (t >= M) return;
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

// ==============================================================================
// 2. Per-head RMSNorm over head_dim, in place. One threadgroup per
//    (token, head). has_weight == 0 is the weightless v_norm.
// ==============================================================================

kernel void gemma4_head_norm_batched(
    device half*                 out          [[buffer(0)]], // [M, heads, head_dim]
    device const half*           in           [[buffer(1)]], // [M, heads, head_dim]
    device const float*          weight       [[buffer(2)]], // F32, head_dim (ignored if has_weight == 0)
    constant float&              eps          [[buffer(3)]],
    constant uint&               heads        [[buffer(4)]],
    constant uint&               head_dim     [[buffer(5)]],
    constant uint&               M            [[buffer(6)]],
    constant uint&               has_weight   [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid2         [[thread_position_in_threadgroup]],
    uint2                        tg_size2     [[threads_per_threadgroup]],
    threadgroup float*           shared_sum   [[threadgroup(0)]]
) {
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    uint head = tg_pos.x;
    uint t = tg_pos.y;
    if (head >= heads || t >= M) return;
    device const half* in_row = in + ((ulong)t * heads + head) * head_dim;
    device half* out_row = out + ((ulong)t * heads + head) * head_dim;

    float local_sum_sq = 0.0f;
    for (uint i = tid; i < head_dim; i += tg_size) {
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
        shared_sum[0] = rsqrt((total_sum / float(head_dim)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rms_scale = shared_sum[0];
    for (uint i = tid; i < head_dim; i += tg_size) {
        float w = has_weight ? weight[i] : 1.0f;
        out_row[i] = half(float(in_row[i]) * rms_scale * w);
    }
}

// ==============================================================================
// 3. RoPE on q and k, in place. Grid: (head, pair, token). Pairs at or
//    beyond rotated_pairs have zero inverse frequency (NoPE tail), so
//    their cos = 1, sin = 0 and the vector passes through unchanged.
//    Layout matches HF rotate_half: out[0:half] uses (x0, -x1),
//    out[half:] uses (x1, +x0).
// ==============================================================================

kernel void gemma4_rope_batched(
    device half*                 q            [[buffer(0)]], // [M, H_q, head_dim]
    device half*                 k            [[buffer(1)]], // [M, H_kv, head_dim]
    constant ulong&              base_pos     [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]],
    constant uint&               H_kv         [[buffer(4)]],
    constant uint&               head_dim     [[buffer(5)]],
    constant float&              theta        [[buffer(6)]],
    constant uint&               rotated_pairs [[buffer(7)]],
    constant uint&               M            [[buffer(8)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint head = gid.x;
    uint pair = gid.y;
    uint t = gid.z;
    if (t >= M || pair >= head_dim / 2) return;

    float inv_freq = (pair >= rotated_pairs)
        ? 0.0f
        : 1.0f / pow(theta, float(2 * pair) / float(head_dim));
    float angle = float(base_pos + ulong(t)) * inv_freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    if (head < H_q) {
        uint half_dim = head_dim / 2;
        uint base = t * (H_q * head_dim) + head * head_dim;
        float x0 = float(q[base + pair]);
        float x1 = float(q[base + pair + half_dim]);
        q[base + pair] = half(x0 * cos_val - x1 * sin_val);
        q[base + pair + half_dim] = half(x1 * cos_val + x0 * sin_val);
    }
    if (head < H_kv) {
        uint half_dim = head_dim / 2;
        uint base = t * (H_kv * head_dim) + head * head_dim;
        float x0 = float(k[base + pair]);
        float x1 = float(k[base + pair + half_dim]);
        k[base + pair] = half(x0 * cos_val - x1 * sin_val);
        k[base + pair + half_dim] = half(x1 * cos_val + x0 * sin_val);
    }
}

// ==============================================================================
// 4. KV cache ingestion. Grid: (kv_head, head_dim, token). The cache
//    buffer is layer-specific: [max_rows, H_kv, head_dim].
// ==============================================================================

kernel void gemma4_kv_append_batched(
    device half*                 keys         [[buffer(0)]],
    device half*                 values       [[buffer(1)]],
    device const half*           k_in         [[buffer(2)]], // [M, H_kv, head_dim]
    device const half*           v_in         [[buffer(3)]], // [M, H_kv, head_dim]
    constant ulong&              base_pos     [[buffer(4)]],
    constant uint&               H_kv         [[buffer(5)]],
    constant uint&               head_dim     [[buffer(6)]],
    constant uint&               M            [[buffer(7)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint head = gid.x;
    uint d = gid.y;
    uint t = gid.z;
    if (head >= H_kv || d >= head_dim || t >= M) return;

    ulong seq_stride = (ulong)H_kv * head_dim;
    ulong pool_offset = ((base_pos + ulong(t)) * seq_stride) + (ulong)head * head_dim + d;
    ulong in_offset = (ulong)t * seq_stride + (ulong)head * head_dim + d;
    keys[pool_offset] = k_in[in_offset];
    values[pool_offset] = v_in[in_offset];
}

// ==============================================================================
// 5. Causal grouped-query attention over the KV cache. One SIMD group
//    per (query head, token); lanes split head_dim in chunks of 32.
//    window == 0 means full attention. Score scale is 1.0.
// ==============================================================================

kernel void gemma4_causal_gqa_batched(
    device half*                 attn_out     [[buffer(0)]], // [M, H_q, head_dim]
    device const half*           q_heads      [[buffer(1)]], // [M, H_q, head_dim]
    device const half*           keys         [[buffer(2)]], // [max_rows, H_kv, head_dim]
    device const half*           values       [[buffer(3)]], // [max_rows, H_kv, head_dim]
    constant ulong&              base_pos     [[buffer(4)]],
    constant uint&               H_q          [[buffer(5)]],
    constant uint&               H_kv         [[buffer(6)]],
    constant uint&               head_dim     [[buffer(7)]],
    constant uint&               window       [[buffer(8)]],
    constant uint&               M            [[buffer(9)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_index_in_threadgroup]]
) {
    uint head_idx = tg_pos.x;
    uint token_idx = tg_pos.y;
    if (head_idx >= H_q || token_idx >= M) return;

    uint kv_head_idx = head_idx / (H_q / H_kv);
    uint q_pos = uint(base_pos) + token_idx;
    uint t_start = (window > 0 && q_pos >= window) ? q_pos - window + 1 : 0;

    ulong seq_stride = (ulong)H_kv * head_dim;
    ulong q_offset = (ulong)token_idx * H_q * head_dim + (ulong)head_idx * head_dim;
    ulong out_offset = q_offset;

    float q_values[16];
    for (uint c = 0; c < head_dim / 32; ++c) q_values[c] = float(q_heads[q_offset + tid + c * 32]);

    float accum[16] = {0.0f};
    float m_prev = -1e9f;
    float d_prev = 0.0f;

    for (uint t = t_start; t <= q_pos; ++t) {
        ulong k_offset = (ulong)t * seq_stride + (ulong)kv_head_idx * head_dim;
        float lane_dot = 0.0f;
        for (uint c = 0; c < head_dim / 32; ++c) {
            lane_dot += q_values[c] * float(keys[k_offset + tid + c * 32]);
        }
        float score = simd_sum(lane_dot); /* scale 1.0 */
        float m_new = max(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float beta = exp(score - m_new);
        d_prev = d_prev * alpha + beta;
        m_prev = m_new;

        for (uint c = 0; c < head_dim / 32; ++c) {
            accum[c] = accum[c] * alpha + beta * float(values[k_offset + tid + c * 32]);
        }
    }

    float inv_denom = 1.0f / (d_prev + 1e-6f);
    for (uint c = 0; c < head_dim / 32; ++c) {
        attn_out[out_offset + tid + c * 32] = half(accum[c] * inv_denom);
    }
}

// ==============================================================================
// 6. MLP activation: gelu_pytorch_tanh(gate) * up.
// ==============================================================================

kernel void gemma4_mlp_act(
    device half*                 out          [[buffer(0)]],
    device const half*           gate         [[buffer(1)]],
    device const half*           up           [[buffer(2)]],
    constant uint&               dim          [[buffer(3)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    /* Clamp the tanh argument: Metal's tanh returns NaN for large |x|
     * (observed at |x| ~ 47), while tanh(+-10) is 1.0 in float precision. */
    float x = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -10.0f, 10.0f);
    float gelu_g = 0.5f * g * (1.0f + tanh(x));
    out[gid] = half(gelu_g * u);
}

// ==============================================================================
// 7. Row-wise helpers over [M, dim] buffers.
// ==============================================================================

kernel void gemma4_residual_add_batched(
    device half*                 a            [[buffer(0)]],
    device const half*           b            [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    a[gid] = half(float(a[gid]) + float(b[gid]));
}

kernel void gemma4_layer_scale(
    device half*                 a            [[buffer(0)]],
    constant float&              scalar       [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    a[gid] = half(float(a[gid]) * scalar);
}

// Final-logit softcap: tanh(logit / 30) * 30.
kernel void gemma4_softcap(
    device half*                 logits       [[buffer(0)]],
    constant uint&               dim          [[buffer(1)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    logits[gid] = half(tanh(float(logits[gid]) / 30.0f) * 30.0f);
}