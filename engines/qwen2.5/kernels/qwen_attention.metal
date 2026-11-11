#include <metal_stdlib>
using namespace metal;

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
    constant uint&               pos          [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]], // 40
    constant uint&               H_kv         [[buffer(4)]], // 8
    constant float&              theta_base   [[buffer(5)]], // 1000000.0f
    uint2                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.y;
    if (d >= 64) return;

    float freq = 1.0f / pow(theta_base, float(d * 2) / 128.0f);
    float angle = float(pos) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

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
// 3. Monolithic Linear KV Cache Ingestion
// ==============================================================================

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
    if (gid.x >= H_kv || gid.y >= 128) return;

    uint head_stride = 128;
    uint seq_stride = H_kv * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint total_layer_elements = 64 * layer_stride;

    uint base_offset = layer_idx * layer_stride + seq_pos * seq_stride + gid.x * head_stride + gid.y;
    uint in_idx = gid.x * 128 + gid.y;

    kv_pool[base_offset] = k_in[in_idx];
    kv_pool[total_layer_elements + base_offset] = v_in[in_idx];
}

// ==============================================================================
// 4. Linear Grouped-Query Attention (GQA 5:1 Single-Pass Online Softmax Decode)
// ==============================================================================

kernel void qwen_linear_gqa_decode(
    device half*                 attn_out     [[buffer(0)]], // [40, 128]
    device const half*           q_heads      [[buffer(1)]], // [40, 128]
    device const half*           kv_pool      [[buffer(2)]], // Monolithic KV pool
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               seq_len      [[buffer(4)]], // Active context tokens
    constant uint&               max_seq_len  [[buffer(5)]], // 32768
    uint                         head_idx     [[threadgroup_position_in_grid]], // 0..39
    uint                         tid          [[thread_position_in_threadgroup]],
    threadgroup float*           shared_mem   [[threadgroup(0)]] // Fixed 8 floats (32 bytes)
) {
    if (head_idx >= 40) return;

    uint kv_head_idx = head_idx / 5;
	constexpr float q_scale = 0.088388347648f; // 1.0f / sqrt(128.0f)

    uint head_stride = 128;
    uint seq_stride = 8 * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint v_base_offset = 64 * layer_stride;

    // Cache query dimension in register for this thread
    float q_val = float(q_heads[head_idx * 128 + tid]);

    float m_prev = -1e9f;
    float d_prev = 0.0f;
    float accum = 0.0f;

    // Single streaming pass over context tokens
    for (uint t = 0; t < seq_len; ++t) {
        uint k_offset = layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride + tid;
        float k_val = float(kv_pool[k_offset]);

        // Cooperatively compute q * k dot product
        float thread_prod = q_val * k_val;
        float simd_dot = simd_sum(thread_prod);

        uint lane = tid % 32;
        uint simd_id = tid / 32;
        if (lane == 0) {
            shared_mem[simd_id] = simd_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Thread 0 computes online softmax coefficients
        if (tid == 0) {
            float total_dot = (shared_mem[0] + shared_mem[1] + shared_mem[2] + shared_mem[3]) * q_scale;
            float m_new = max(m_prev, total_dot);
            float alpha = exp(m_prev - m_new);
            float beta = exp(total_dot - m_new);
            d_prev = d_prev * alpha + beta;
            m_prev = m_new;

            shared_mem[4] = alpha;
            shared_mem[5] = beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = shared_mem[4];
        float beta = shared_mem[5];

        // Stream corresponding dimension of V and accumulate
        uint v_offset = v_base_offset + layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride + tid;
        float v_val = float(kv_pool[v_offset]);
        accum = accum * alpha + beta * v_val;
    }

    if (tid == 0) {
        shared_mem[6] = 1.0f / (d_prev + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    attn_out[head_idx * 128 + tid] = half(accum * shared_mem[6]);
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
    constant uint&               base_pos     [[buffer(2)]],
    constant uint&               H_q          [[buffer(3)]],
    constant uint&               H_kv         [[buffer(4)]],
    constant float&              theta_base   [[buffer(5)]],
    constant uint&               M            [[buffer(6)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.y; // 0..63
    uint t = gid.z; // 0..M-1
    if (d >= 64 || t >= M) return;

    float freq = 1.0f / pow(theta_base, float(d * 2) / 128.0f);
    float angle = float(base_pos + t) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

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
    device half*                 kv_pool      [[buffer(0)]],
    device const half*           k_in         [[buffer(1)]],
    device const half*           v_in         [[buffer(2)]],
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               base_pos     [[buffer(4)]],
    constant uint&               max_seq_len  [[buffer(5)]],
    constant uint&               H_kv         [[buffer(6)]],
    constant uint&               M            [[buffer(7)]],
    uint3                        gid          [[thread_position_in_grid]]
) {
    uint h = gid.x; // 0..H_kv-1
    uint d = gid.y; // 0..127
    uint t = gid.z; // 0..M-1
    if (h >= H_kv || d >= 128 || t >= M) return;

    uint head_stride = 128;
    uint seq_stride = H_kv * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint total_layer_elements = 64 * layer_stride;

    uint pool_offset = layer_idx * layer_stride + (base_pos + t) * seq_stride + h * head_stride + d;
    uint in_offset = t * seq_stride + h * head_stride + d;

    kv_pool[pool_offset] = k_in[in_offset];
    kv_pool[total_layer_elements + pool_offset] = v_in[in_offset];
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
    device const half*           kv_pool      [[buffer(2)]],
    constant uint&               layer_idx    [[buffer(3)]],
    constant uint&               base_pos     [[buffer(4)]],
    constant uint&               max_seq_len  [[buffer(5)]],
    constant uint&               M            [[buffer(6)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]],
    threadgroup float*           shared_mem   [[threadgroup(0)]]
) {
    uint head_idx  = tg_pos.x;   // 0..39
    uint token_idx = tg_pos.y;   // 0..M-1
    uint tid       = tid_pos.x;  // 0..127 (threads_per_threadgroup.x)
    if (head_idx >= 40 || token_idx >= M) return;

    uint kv_head_idx = head_idx / 5;
    constexpr float q_scale = 0.088388347648f; // 1.0f / sqrt(128.0f)

    uint head_stride = 128;
    uint seq_stride = 8 * head_stride;
    uint layer_stride = max_seq_len * seq_stride;
    uint v_base_offset = 64 * layer_stride;

    float q_val = float(q_heads[token_idx * (40 * 128) + head_idx * 128 + tid]);
    uint seq_len = base_pos + token_idx + 1; // Causal visibility up to current token

    float m_prev = -1e9f;
    float d_prev = 0.0f;
    float accum = 0.0f;

    for (uint t = 0; t < seq_len; ++t) {
        uint k_offset = layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride + tid;
        float k_val = float(kv_pool[k_offset]);

        float thread_prod = q_val * k_val;
        float simd_dot = simd_sum(thread_prod);

        uint lane = tid % 32;
        uint simd_id = tid / 32;
        if (lane == 0) shared_mem[simd_id] = simd_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float total_dot = (shared_mem[0] + shared_mem[1] + shared_mem[2] + shared_mem[3]) * q_scale;
            float m_new = max(m_prev, total_dot);
            float alpha = exp(m_prev - m_new);
            float beta = exp(total_dot - m_new);
            d_prev = d_prev * alpha + beta;
            m_prev = m_new;
            shared_mem[4] = alpha;
            shared_mem[5] = beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = shared_mem[4];
        float beta = shared_mem[5];

        uint v_offset = v_base_offset + layer_idx * layer_stride + t * seq_stride + kv_head_idx * head_stride + tid;
        float v_val = float(kv_pool[v_offset]);
        accum = accum * alpha + beta * v_val;
    }

    if (tid == 0) shared_mem[6] = 1.0f / (d_prev + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    attn_out[token_idx * (40 * 128) + head_idx * 128 + tid] = half(accum * shared_mem[6]);
}
