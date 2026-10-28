#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// 1. RMSNorm Operators
// ==============================================================================

// Standard RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight
kernel void qwen_rmsnorm(
    device half*                 out          [[buffer(0)]],
    device const half*           in           [[buffer(1)]],
    device const half*           weight       [[buffer(2)]],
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

    // Warp-level reduction
    local_sum_sq = simd_sum(local_sum_sq);

    // Threadgroup-level reduction across SIMDgroups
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
        out[i] = half(float(in[i]) * rms_scale * float(weight[i]));
    }
}

// Fused Residual Addition + RMSNorm
// Updates residual buffer in-place: residual += in; out = rmsnorm(residual, weight)
kernel void qwen_fused_residual_rmsnorm(
    device half*                 residual     [[buffer(0)]],
    device half*                 out          [[buffer(1)]],
    device const half*           in           [[buffer(2)]],
    device const half*           weight       [[buffer(3)]],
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
        out[i] = half(float(residual[i]) * rms_scale * float(weight[i]));
    }
}

// ==============================================================================
// 2. Rotary Position Embeddings (RoPE) - Split-Half NeoX Layout
// ==============================================================================

// Qwen 2.5: theta_base = 1000000.0f, d_h = 128
// Applies rotation to pairs (v[d], v[d + 64]) for d in [0, 63]
kernel void qwen_rope(
    device half*                 q            [[buffer(0)]], // [H_q, d_h]
    device half*                 k            [[buffer(1)]], // [H_kv, d_h]
    constant uint&               pos          [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]], // 40
    constant uint&               H_kv         [[buffer(4)]], // 8
    constant float&              theta_base   [[buffer(5)]], // 1000000.0f
    uint2                        gid          [[thread_position_in_grid]]
) {
    // gid.x = head index, gid.y = half-dim index (0 .. 63)
    uint d = gid.y;
    if (d >= 64) return;

    float freq = 1.0f / pow(theta_base, float(d * 2) / 128.0f);
    float angle = float(pos) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    // Apply to Query heads
    if (gid.x < H_q) {
        uint base = gid.x * 128;
        float x0 = float(q[base + d]);
        float x1 = float(q[base + d + 64]);
        q[base + d]      = half(x0 * cos_val - x1 * sin_val);
        q[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }

    // Apply to Key heads
    if (gid.x < H_kv) {
        uint base = gid.x * 128;
        float x0 = float(k[base + d]);
        float x1 = float(k[base + d + 64]);
        k[base + d]      = half(x0 * cos_val - x1 * sin_val);
        k[base + d + 64] = half(x0 * sin_val + x1 * cos_val);
    }
}

// ==============================================================================
// 3. Monolithic Linear KV Cache Ingestion
// ==============================================================================

// Contiguous pool layout:
// K buffer: [num_layers, max_seq_len, H_kv, head_dim]
// V buffer: starts at offset (num_layers * max_seq_len * H_kv * head_dim)
kernel void qwen_kv_cache_append(
    device half*                 kv_pool      [[buffer(0)]],
    device const half*           k_in         [[buffer(1)]], // [H_kv, 128]
    device const half*           v_in         [[buffer(2)]], // [H_kv, 128]
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               seq_pos      [[buffer(4)]],
    constant uint&               max_seq_len  [[buffer(5)]], // 32768
    constant uint&               H_kv         [[buffer(6)]], // 8
    uint2                        gid          [[thread_position_in_grid]]
) {
    // gid.x = kv_head (0..7), gid.y = dim element (0..127)
    if (gid.x >= H_kv || gid.y >= 128) return;

    uint head_stride = 128;
    uint seq_stride = H_kv * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint total_layer_elements = 64 * layer_stride;

    uint base_offset = layer_idx * layer_stride + seq_pos * seq_stride + gid.x * head_stride + gid.y;
    uint in_idx = gid.x * 128 + gid.y;

    // Write K
    kv_pool[base_offset] = k_in[in_idx];

    // Write V at offset after full K pool
    kv_pool[total_layer_elements + base_offset] = v_in[in_idx];
}

// ==============================================================================
// 4. Linear Grouped-Query Attention (GQA 5:1 Decode)
// ==============================================================================

// Head count: H_q = 40, H_kv = 8, d_h = 128. Grid: 40 threadgroups, one per Q head.
// TG size: 128 threads (4 SIMDgroups).
kernel void qwen_linear_gqa_decode(
    device half*                 attn_out     [[buffer(0)]], // [40, 128]
    device const half*           q_heads      [[buffer(1)]], // [40, 128]
    device const half*           kv_pool      [[buffer(2)]], // Monolithic KV pool
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               seq_len      [[buffer(4)]], // Active context tokens
    constant uint&               max_seq_len  [[buffer(5)]], // 32768
    uint                         head_idx     [[threadgroup_position_in_grid]], // 0..39
    uint                         tid          [[thread_position_in_threadgroup]],
    threadgroup float*           shared_mem   [[threadgroup(0)]]
) {
    if (head_idx >= 40) return;

    uint kv_head_idx = head_idx / 5; // 5:1 GQA mapping
    constant float q_scale = 0.088388347648f; // 1.0f / sqrt(128.0f)

    uint head_stride = 128;
    uint seq_stride = 8 * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint v_base_offset = 64 * layer_stride;

    device const half* q = q_heads + head_idx * 128;

    // Phase 1: Compute Q @ K^T across all context tokens [0 .. seq_len - 1]
    float thread_max = -1e9f;
    for (uint t = tid; t < seq_len; t += 128) {
        uint k_offset = layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride;
        device const half* k = kv_pool + k_offset;

        // Vectorized 128-element dot product using half4
        float dot = 0.0f;
        for (uint d = 0; d < 128; d += 4) {
            half4 q4 = *reinterpret_cast<device const half4*>(q + d);
            half4 k4 = *reinterpret_cast<device const half4*>(k + d);
            dot += float(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
        }
        dot *= q_scale;

        shared_mem[t] = dot;
        if (dot > thread_max) thread_max = dot;
    }

    // SIMD reduction for max score
    thread_max = simd_max(thread_max);
    if (tid % 32 == 0) {
        shared_mem[seq_len + (tid / 32)] = thread_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float global_max = shared_mem[seq_len];
        for (uint s = 1; s < 4; ++s) {
            global_max = max(global_max, shared_mem[seq_len + s]);
        }
        shared_mem[seq_len + 4] = global_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float global_max = shared_mem[seq_len + 4];

    // Phase 2: Compute Softmax Exponent and Normalizer
    float thread_exp_sum = 0.0f;
    for (uint t = tid; t < seq_len; t += 128) {
        float exp_score = exp(shared_mem[t] - global_max);
        shared_mem[t] = exp_score;
        thread_exp_sum += exp_score;
    }

    thread_exp_sum = simd_sum(thread_exp_sum);
    if (tid % 32 == 0) {
        shared_mem[seq_len + (tid / 32)] = thread_exp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total_exp = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            total_exp += shared_mem[seq_len + s];
        }
        shared_mem[seq_len + 5] = 1.0f / (total_exp + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sum = shared_mem[seq_len + 5];

    // Phase 3: Weighted sum over V values for head dimension (128 elements)
    if (tid < 128) {
        float accum = 0.0f;
        for (uint t = 0; t < seq_len; ++t) {
            float weight = shared_mem[t] * inv_sum;
            uint v_offset = v_base_offset + layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride + tid;
            accum += weight * float(kv_pool[v_offset]);
        }
        attn_out[head_idx * 128 + tid] = half(accum);
    }
}

// ==============================================================================
// 5. MLP Activation: SwiGLU
// ==============================================================================

// out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
kernel void qwen_swiglu(
    device half*                 out          [[buffer(0)]], // [intermediate_size]
    device const half*           gate         [[buffer(1)]], // [intermediate_size]
    device const half*           up           [[buffer(2)]], // [intermediate_size]
    constant uint&               dim          [[buffer(3)]], // 27648
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;

    float g = float(gate[gid]);
    float u = float(up[gid]);
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * u);
}

// ==============================================================================
// 6. Element-wise Residual Add
// ==============================================================================

kernel void qwen_residual_add(
    device half*                 a            [[buffer(0)]], // in-place a += b
    device const half*           b            [[buffer(1)]],
    constant uint&               dim          [[buffer(2)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    a[gid] = half(float(a[gid]) + float(b[gid]));
}
