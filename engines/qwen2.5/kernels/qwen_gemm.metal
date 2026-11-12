#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// High-Throughput GEMV FP16 (M = 1) with 4-Way half4 Vectorization
// ==============================================================================
kernel void qwen_gemv_f16(
    device half*                 y            [[buffer(0)]], // [N]
    device const half*           x            [[buffer(1)]], // [K]
    device const half*           W            [[buffer(2)]], // [N, K]
    constant uint&               K            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    device const float*          bias         [[buffer(5)]], // Optional F32 bias
    constant uint&               has_bias     [[buffer(6)]],
    uint                         tg_row_base  [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_position_in_threadgroup]]
) {
    uint simd_id = tid / 32;
    uint lane    = tid % 32;

    uint row = tg_row_base * 4 + simd_id;
    if (row >= N) return;

    // 64-bit offset calculation to prevent overflow on large matrices (e.g. lm_head)
    device const half* row_w = W + (ulong)row * K;
    device const half4* w_vec = (device const half4*)row_w;
    device const half4* x_vec = (device const half4*)x;

    uint k_vec_count = K / 4;
    float lane_accum = 0.0f;
    uint idx = lane;

    // 4-way loop unroll: 16 FP16 elements loaded concurrently per thread
    for (; idx + 3 * 32 < k_vec_count; idx += 4 * 32) {
        half4 w0 = w_vec[idx + 0 * 32];
        half4 x0 = x_vec[idx + 0 * 32];
        half4 w1 = w_vec[idx + 1 * 32];
        half4 x1 = x_vec[idx + 1 * 32];
        half4 w2 = w_vec[idx + 2 * 32];
        half4 x2 = x_vec[idx + 2 * 32];
        half4 w3 = w_vec[idx + 3 * 32];
        half4 x3 = x_vec[idx + 3 * 32];

        lane_accum += dot(float4(w0), float4(x0));
        lane_accum += dot(float4(w1), float4(x1));
        lane_accum += dot(float4(w2), float4(x2));
        lane_accum += dot(float4(w3), float4(x3));
    }

    // Residual vector cleanup loop
    for (; idx < k_vec_count; idx += 32) {
        half4 w  = w_vec[idx];
        half4 xv = x_vec[idx];
        lane_accum += dot(float4(w), float4(xv));
    }

    // Scalar cleanup if K is not a multiple of 4
    for (uint k = k_vec_count * 4 + lane; k < K; k += 32) {
        lane_accum += float(row_w[k]) * float(x[k]);
    }

    // Intra-warp SIMD reduction across 32 lanes
    float row_accum = simd_sum(lane_accum);

    if (lane == 0) {
        if (has_bias) {
            row_accum += bias[row];
        }
        y[row] = half(row_accum);
    }
}

struct block_q8_0 {
    half   d;       // Delta quantization scale (FP16)
    int8_t qs[32];  // 32 x 8-bit signed quantized weights
};

// ==============================================================================
// 1. High-Throughput GEMV (M = 1) with Hoisted Reduction & 4-Way Block Unroll
// ==============================================================================
kernel void qwen_gemv_q8_0(
    device half*                 y            [[buffer(0)]], // [N]
    device const half*           x            [[buffer(1)]], // [K]
    device const block_q8_0*     W            [[buffer(2)]], // [N, K / 32]
    constant uint&               K            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    device const float*          bias         [[buffer(5)]], // Optional F32 bias
    constant uint&               has_bias     [[buffer(6)]],
    uint                         tg_row_base  [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_position_in_threadgroup]]
) {
    uint simd_id = tid / 32;
    uint lane = tid % 32;

    uint row = tg_row_base * 4 + simd_id;
    if (row >= N) return;

    uint blocks_per_row = K / 32;
    device const block_q8_0* row_blocks = W + row * blocks_per_row;

    float lane_accum = 0.0f;
    uint b = 0;

    // 4-way unrolled loop: issues multiple burst memory requests per thread
    for (; b + 3 < blocks_per_row; b += 4) {
        device const block_q8_0& b0 = row_blocks[b + 0];
        device const block_q8_0& b1 = row_blocks[b + 1];
        device const block_q8_0& b2 = row_blocks[b + 2];
        device const block_q8_0& b3 = row_blocks[b + 3];

        float4 d = float4(float(b0.d), float(b1.d), float(b2.d), float(b3.d));
        float4 w = float4(float(b0.qs[lane]), float(b1.qs[lane]), float(b2.qs[lane]), float(b3.qs[lane]));
        float4 xv = float4(
            float(x[(b + 0) * 32 + lane]),
            float(x[(b + 1) * 32 + lane]),
            float(x[(b + 2) * 32 + lane]),
            float(x[(b + 3) * 32 + lane])
        );

        lane_accum += dot(w * d, xv);
    }

    // Scalar cleanup loop
    for (; b < blocks_per_row; ++b) {
        device const block_q8_0& blk = row_blocks[b];
        lane_accum += (float(blk.qs[lane]) * float(blk.d)) * float(x[b * 32 + lane]);
    }

    // Single reduction across the SIMDgroup at the end of the entire row
    float row_accum = simd_sum(lane_accum);

    if (lane == 0) {
        if (has_bias) {
            row_accum += bias[row];
        }
        y[row] = half(row_accum);
    }
}

// ==============================================================================
// 3. Fast Embedding Lookup & Dequantization (Q8_0 & F16)
// ==============================================================================

kernel void qwen_embed_q8_0(
    device half*                 dst          [[buffer(0)]], // Output hidden state [dim]
    device const block_q8_0*     weights      [[buffer(1)]], // token_embd table [vocab_size, dim / 32]
    device const uint*           token_id_buf [[buffer(2)]], // Directly bound to out_token_id buffer
    constant uint&               dim          [[buffer(3)]],
    uint                         idx          [[thread_position_in_grid]]
) {
    if (idx >= dim) return;

	// Dereference token ID directly from GPU memory
	uint token_id = *token_id_buf;	
    uint blocks_per_row = dim / 32;
    device const block_q8_0* row = weights + (ulong)token_id * blocks_per_row;

    uint b    = idx >> 5;  // Block index (idx / 32)
    uint lane = idx & 31;  // Lane index in block (idx % 32)

    device const block_q8_0& blk = row[b];
    // Hardware FP16 multiply: scale * int8_t weight
    dst[idx] = blk.d * half(blk.qs[lane]);
}

kernel void qwen_embed_f16(
    device half*                 dst          [[buffer(0)]],
    device const half*           weights      [[buffer(1)]],
    device const uint*           token_id_buf [[buffer(2)]], // Directly bound to out_token_id buffer
    constant uint&               dim          [[buffer(3)]],
    uint                         idx          [[thread_position_in_grid]]
) {
    if (idx >= dim) return;

	uint token_id = *token_id_buf;
    dst[idx] = weights[(ulong)token_id * dim + idx];
}

// ==============================================================================
// 4. Parallel Argmax for Vocabulary Sampling
// ==============================================================================

kernel void qwen_argmax(
    device uint*                 out_token    [[buffer(0)]],
    device const half*           logits       [[buffer(1)]],
    constant uint&               vocab_size   [[buffer(2)]],
    uint                         tid          [[thread_position_in_threadgroup]],
    uint                         tg_size      [[threads_per_threadgroup]],
    threadgroup float*           shared_max   [[threadgroup(0)]],
    threadgroup uint*            shared_idx   [[threadgroup(1)]]
) {
    float local_max = -1e9f;
    uint local_idx = 0;

    for (uint i = tid; i < vocab_size; i += tg_size) {
        float val = float(logits[i]);
        if (val > local_max) {
            local_max = val;
            local_idx = i;
        }
    }

    for (uint offset = 16; offset > 0; offset /= 2) {
        float other_max = simd_shuffle_down(local_max, offset);
        uint other_idx = simd_shuffle_down(local_idx, offset);
        if (other_max > local_max) {
            local_max = other_max;
            local_idx = other_idx;
        }
    }

    uint lane = tid % 32;
    uint simd_id = tid / 32;
    if (lane == 0) {
        shared_max[simd_id] = local_max;
        shared_idx[simd_id] = local_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float global_max = shared_max[0];
        uint best_token = shared_idx[0];
        uint num_simd = (tg_size + 31) / 32;
        for (uint s = 1; s < num_simd; ++s) {
            if (shared_max[s] > global_max) {
                global_max = shared_max[s];
                best_token = shared_idx[s];
            }
        }
        out_token[0] = best_token;
    }
}

// ==============================================================================
// Batched Embedding
// ==============================================================================

kernel void qwen_embed_f16_batched(
    device half*                 dst          [[buffer(0)]], // [M, dim]
    device const half*           weights      [[buffer(1)]], // [vocab_size, dim]
    device const uint*           token_ids    [[buffer(2)]], // [M]
    constant uint&               dim          [[buffer(3)]],
    constant uint&               M            [[buffer(4)]],
    uint2                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (t >= M || d >= dim) return;

    uint token_id = token_ids[t];
    dst[(ulong)t * dim + d] = weights[(ulong)token_id * dim + d];
}

// ==============================================================================
// 32x64 Tiled Batched Q8_0 GEMM (512 Threads / 16 SIMDgroups)
// Computes M=32 x N=64 tile per threadgroup (2 accumulators per SIMDgroup)
// ==============================================================================
kernel void qwen_gemm_q8_0_batched(
    device half*                 C            [[buffer(0)]], // [M, N]
    device const half*           A            [[buffer(1)]], // [M, K]
    device const block_q8_0*     B            [[buffer(2)]], // [N, K / 32]
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 64;      // 64 columns of N
    uint m_base   = tg_pos.y * 32;      // 32 tokens along M

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;          // 0..511
    uint simd_id  = tid / 32;           // 0..15 (16 SIMDgroups)
    uint lane     = tid % 32;           // 0..31

    // 2D SIMDgroup arrangement: 4 token slices x 4 column slices
    uint simd_row = simd_id / 4;        // 0..3 (8 tokens: m_base + simd_row * 8)
    uint simd_col = simd_id % 4;        // 0..3 (16 columns: 2 blocks of 8)

    uint row_tile  = m_base + simd_row * 8;
    uint col_sub0  = simd_col * 16 + 0;
    uint col_sub1  = simd_col * 16 + 8;

    // 32 K-steps x 64 N-cols = 2048 halfs = 4096 bytes
    threadgroup half shared_b[32][64];
    threadgroup float store_stage[16][128];

    simdgroup_matrix<float, 8, 8> accum0;
    simdgroup_matrix<float, 8, 8> accum1;
    accum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blocks_per_row = K / 32;
    uint col_base_simd = simd_id * 4;

    for (uint b = 0; b < blocks_per_row; ++b) {
        // 16 SIMDgroups load 64 columns (4 columns per SIMDgroup in coalesced 32-byte bursts)
        #pragma unroll
        for (uint c_idx = 0; c_idx < 4; ++c_idx) {
            uint col = col_base_simd + c_idx;
            if (col_tile + col < N) {
                device const block_q8_0& blk = B[(ulong)(col_tile + col) * blocks_per_row + b];
                shared_b[lane][col] = half(float(blk.qs[lane]) * float(blk.d));
            } else {
                shared_b[lane][col] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware matrix multiplication: a_frag is reused across both column fragments
        if (row_tile < M) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag0;
            simdgroup_matrix<half, 8, 8> b_frag1;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(a_frag, A + (ulong)row_tile * K + b * 32 + sub_k, K, ulong2(0, 0), false);

                if (col_tile + col_sub0 < N) {
                    simdgroup_load(b_frag0, &shared_b[sub_k][col_sub0], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum0, a_frag, b_frag0, accum0);
                }

                if (col_tile + col_sub1 < N) {
                    simdgroup_load(b_frag1, &shared_b[sub_k][col_sub1], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum1, a_frag, b_frag1, accum1);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Parallel boundary-checked writeback to C [M, N]
    if (row_tile < M) {
        if (col_tile + col_sub0 < N) {
            simdgroup_store(accum0, &store_stage[simd_id][0], 8);
        }
        if (col_tile + col_sub1 < N) {
            simdgroup_store(accum1, &store_stage[simd_id][64], 8);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M) {
        uint r = lane / 8; // 0..3
        uint c = lane % 8; // 0..7

        // Writeback block 0
        uint out_col0 = col_tile + col_sub0 + c;
        if (col_tile + col_sub0 < N && out_col0 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][r * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r) * N + out_col0] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][(r + 4) * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r + 4) * N + out_col0] = half(val);
            }
        }

        // Writeback block 1
        uint out_col1 = col_tile + col_sub1 + c;
        if (col_tile + col_sub1 < N && out_col1 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][64 + r * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r) * N + out_col1] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][64 + (r + 4) * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r + 4) * N + out_col1] = half(val);
            }
        }
    }
}

// ==============================================================================
// 32x64 Tiled Batched FP16 GEMM (512 Threads / 16 SIMDgroups)
// ==============================================================================
kernel void qwen_gemm_f16_batched(
    device half*                 C            [[buffer(0)]], // [M, N]
    device const half*           A            [[buffer(1)]], // [M, K]
    device const half*           W            [[buffer(2)]], // [N, K]
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 64;
    uint m_base   = tg_pos.y * 32;

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;
    uint simd_id  = tid / 32;
    uint lane     = tid % 32;

    uint simd_row = simd_id / 4;
    uint simd_col = simd_id % 4;

    uint row_tile  = m_base + simd_row * 8;
    uint col_sub0  = simd_col * 16 + 0;
    uint col_sub1  = simd_col * 16 + 8;

    threadgroup half shared_b[32][64];
    threadgroup float store_stage[16][128];

    simdgroup_matrix<float, 8, 8> accum0;
    simdgroup_matrix<float, 8, 8> accum1;
    accum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint col_base_simd = simd_id * 4;

    for (uint k = 0; k < K; k += 32) {
        #pragma unroll
        for (uint c_idx = 0; c_idx < 4; ++c_idx) {
            uint col = col_base_simd + c_idx;
            if (col_tile + col < N) {
                shared_b[lane][col] = W[(ulong)(col_tile + col) * K + k + lane];
            } else {
                shared_b[lane][col] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag0;
            simdgroup_matrix<half, 8, 8> b_frag1;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(a_frag, A + (ulong)row_tile * K + k + sub_k, K, ulong2(0, 0), false);

                if (col_tile + col_sub0 < N) {
                    simdgroup_load(b_frag0, &shared_b[sub_k][col_sub0], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum0, a_frag, b_frag0, accum0);
                }

                if (col_tile + col_sub1 < N) {
                    simdgroup_load(b_frag1, &shared_b[sub_k][col_sub1], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum1, a_frag, b_frag1, accum1);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_tile < M) {
        if (col_tile + col_sub0 < N) {
            simdgroup_store(accum0, &store_stage[simd_id][0], 8);
        }
        if (col_tile + col_sub1 < N) {
            simdgroup_store(accum1, &store_stage[simd_id][64], 8);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M) {
        uint r = lane / 8;
        uint c = lane % 8;

        uint out_col0 = col_tile + col_sub0 + c;
        if (col_tile + col_sub0 < N && out_col0 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][r * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r) * N + out_col0] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][(r + 4) * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r + 4) * N + out_col0] = half(val);
            }
        }

        uint out_col1 = col_tile + col_sub1 + c;
        if (col_tile + col_sub1 < N && out_col1 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][64 + r * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r) * N + out_col1] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][64 + (r + 4) * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r + 4) * N + out_col1] = half(val);
            }
        }
    }
}

// ==============================================================================
// 1. Cooperative Shared-A + Bank-Padded 32x32 Batched Q8_0 GEMM
// ==============================================================================
kernel void qwen_gemm_q8_0_batched_32x32(
    device half*                 C            [[buffer(0)]], // [M, N]
    device const half*           A            [[buffer(1)]], // [M, K]
    device const block_q8_0*     B            [[buffer(2)]], // [N, K / 32]
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 32;
    uint m_base   = tg_pos.y * 32;

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;          // 0..511
    uint simd_id  = tid / 32;           // 0..15
    uint lane     = tid % 32;           // 0..31

    uint simd_row = simd_id / 4;        // 0..3
    uint simd_col = simd_id % 4;        // 0..3

    uint row_sub  = simd_row * 8;
    uint col_sub  = simd_col * 8;
    uint row_tile = m_base + row_sub;

    // Padded strides eliminate bank conflicts while preserving 16-byte alignment
    threadgroup half shared_a[32][72];
    threadgroup half shared_b[64][40];
    threadgroup float store_stage[16][64];

    simdgroup_matrix<float, 8, 8> accum;
    accum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blocks_per_row = K / 32;
    uint col_a = simd_id * 2;
    uint col_b = simd_id * 2 + 1;

    // 512 threads cooperatively load 32x64 FP16 activations via 128-byte cache-line bursts
    uint a_r = tid >> 4;                // 0..31
    uint a_c = (tid & 15) << 2;         // 0, 4, 8, ..., 60

    uint b = 0;
    for (; b + 1 < blocks_per_row; b += 2) {
        if (m_base + a_r < M) {
            half4 a_vec = *(device const half4*)(&A[(ulong)(m_base + a_r) * K + b * 32 + a_c]);
            shared_a[a_r][a_c + 0] = a_vec.x;
            shared_a[a_r][a_c + 1] = a_vec.y;
            shared_a[a_r][a_c + 2] = a_vec.z;
            shared_a[a_r][a_c + 3] = a_vec.w;
        } else {
            shared_a[a_r][a_c + 0] = 0.0h;
            shared_a[a_r][a_c + 1] = 0.0h;
            shared_a[a_r][a_c + 2] = 0.0h;
            shared_a[a_r][a_c + 3] = 0.0h;
        }

        if (col_tile + col_a < N) {
            device const block_q8_0& blk_a0 = B[(ulong)(col_tile + col_a) * blocks_per_row + (b + 0)];
            device const block_q8_0& blk_a1 = B[(ulong)(col_tile + col_a) * blocks_per_row + (b + 1)];
            shared_b[lane][col_a]      = half(float(blk_a0.qs[lane]) * float(blk_a0.d));
            shared_b[lane + 32][col_a] = half(float(blk_a1.qs[lane]) * float(blk_a1.d));
        } else {
            shared_b[lane][col_a]      = 0.0h;
            shared_b[lane + 32][col_a] = 0.0h;
        }

        if (col_tile + col_b < N) {
            device const block_q8_0& blk_b0 = B[(ulong)(col_tile + col_b) * blocks_per_row + (b + 0)];
            device const block_q8_0& blk_b1 = B[(ulong)(col_tile + col_b) * blocks_per_row + (b + 1)];
            shared_b[lane][col_b]      = half(float(blk_b0.qs[lane]) * float(blk_b0.d));
            shared_b[lane + 32][col_b] = half(float(blk_b1.qs[lane]) * float(blk_b1.d));
        } else {
            shared_b[lane][col_b]      = 0.0h;
            shared_b[lane + 32][col_b] = 0.0h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M && (col_tile + col_sub) < N) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 64; sub_k += 8) {
                simdgroup_load(a_frag, &shared_a[row_sub][sub_k], 72, ulong2(0, 0), false);
                simdgroup_load(b_frag, &shared_b[sub_k][col_sub], 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(accum, a_frag, b_frag, accum);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (; b < blocks_per_row; ++b) {
        if (col_tile + col_a < N) {
            device const block_q8_0& blk_a = B[(ulong)(col_tile + col_a) * blocks_per_row + b];
            shared_b[lane][col_a] = half(float(blk_a.qs[lane]) * float(blk_a.d));
        } else {
            shared_b[lane][col_a] = 0.0h;
        }

        if (col_tile + col_b < N) {
            device const block_q8_0& blk_b = B[(ulong)(col_tile + col_b) * blocks_per_row + b];
            shared_b[lane][col_b] = half(float(blk_b.qs[lane]) * float(blk_b.d));
        } else {
            shared_b[lane][col_b] = 0.0h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M && (col_tile + col_sub) < N) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(b_frag, &shared_b[sub_k][col_sub], 40, ulong2(0, 0), false);
                simdgroup_load(a_frag, A + (ulong)row_tile * K + b * 32 + sub_k, K, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(accum, a_frag, b_frag, accum);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_tile < M && (col_tile + col_sub) < N) {
        simdgroup_store(accum, store_stage[simd_id], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M && (col_tile + col_sub) < N) {
        uint r = lane / 8;
        uint c = lane % 8;
        uint out_col = col_tile + col_sub + c;

        if (row_tile + r < M && out_col < N) {
            float val = store_stage[simd_id][r * 8 + c];
            if (has_bias) val += bias[out_col];
            C[(ulong)(row_tile + r) * N + out_col] = half(val);
        }

        if (row_tile + r + 4 < M && out_col < N) {
            float val = store_stage[simd_id][(r + 4) * 8 + c];
            if (has_bias) val += bias[out_col];
            C[(ulong)(row_tile + r + 4) * N + out_col] = half(val);
        }
    }
}

// ==============================================================================
// 2. Cooperative Shared-A + 64-Bit half4 Vectorized 32x32 Batched FP16 GEMM
// ==============================================================================
kernel void qwen_gemm_f16_batched_32x32(
    device half*                 C            [[buffer(0)]],
    device const half*           A            [[buffer(1)]],
    device const half*           W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 32;
    uint m_base   = tg_pos.y * 32;

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;
    uint simd_id  = tid / 32;
    uint lane     = tid % 32;

    uint simd_row = simd_id / 4;
    uint simd_col = simd_id % 4;

    uint row_sub  = simd_row * 8;
    uint col_sub  = simd_col * 8;
    uint row_tile = m_base + row_sub;

    threadgroup half shared_a[32][72];
    threadgroup half shared_b[64][40];
    threadgroup float store_stage[16][64];

    simdgroup_matrix<float, 8, 8> accum;
    accum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 512 threads load 32x64 tiles for both A and W in 128-byte cache-line bursts
    uint tile_row = tid >> 4;           // 0..31 (token row in A, output col in W)
    uint tile_k   = (tid & 15) << 2;    // 0, 4, 8, ..., 60

    uint k = 0;
    for (; k + 63 < K; k += 64) {
        if (m_base + tile_row < M) {
            half4 a_vec = *(device const half4*)(&A[(ulong)(m_base + tile_row) * K + k + tile_k]);
            shared_a[tile_row][tile_k + 0] = a_vec.x;
            shared_a[tile_row][tile_k + 1] = a_vec.y;
            shared_a[tile_row][tile_k + 2] = a_vec.z;
            shared_a[tile_row][tile_k + 3] = a_vec.w;
        } else {
            shared_a[tile_row][tile_k + 0] = 0.0h;
            shared_a[tile_row][tile_k + 1] = 0.0h;
            shared_a[tile_row][tile_k + 2] = 0.0h;
            shared_a[tile_row][tile_k + 3] = 0.0h;
        }

        if (col_tile + tile_row < N) {
            half4 w_vec = *(device const half4*)(&W[(ulong)(col_tile + tile_row) * K + k + tile_k]);
            shared_b[tile_k + 0][tile_row] = w_vec.x;
            shared_b[tile_k + 1][tile_row] = w_vec.y;
            shared_b[tile_k + 2][tile_row] = w_vec.z;
            shared_b[tile_k + 3][tile_row] = w_vec.w;
        } else {
            shared_b[tile_k + 0][tile_row] = 0.0h;
            shared_b[tile_k + 1][tile_row] = 0.0h;
            shared_b[tile_k + 2][tile_row] = 0.0h;
            shared_b[tile_k + 3][tile_row] = 0.0h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M && (col_tile + col_sub) < N) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 64; sub_k += 8) {
                simdgroup_load(a_frag, &shared_a[row_sub][sub_k], 72, ulong2(0, 0), false);
                simdgroup_load(b_frag, &shared_b[sub_k][col_sub], 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(accum, a_frag, b_frag, accum);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint col_a = simd_id * 2;
    uint col_b = simd_id * 2 + 1;
    for (; k < K; k += 32) {
        if (col_tile + col_a < N) shared_b[lane][col_a] = W[(ulong)(col_tile + col_a) * K + k + lane];
        else                      shared_b[lane][col_a] = 0.0h;

        if (col_tile + col_b < N) shared_b[lane][col_b] = W[(ulong)(col_tile + col_b) * K + k + lane];
        else                      shared_b[lane][col_b] = 0.0h;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M && (col_tile + col_sub) < N) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(b_frag, &shared_b[sub_k][col_sub], 40, ulong2(0, 0), false);
                simdgroup_load(a_frag, A + (ulong)row_tile * K + k + sub_k, K, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(accum, a_frag, b_frag, accum);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_tile < M && (col_tile + col_sub) < N) {
        simdgroup_store(accum, store_stage[simd_id], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M && (col_tile + col_sub) < N) {
        uint r = lane / 8;
        uint c = lane % 8;
        uint out_col = col_tile + col_sub + c;

        if (row_tile + r < M && out_col < N) {
            float val = store_stage[simd_id][r * 8 + c];
            if (has_bias) val += bias[out_col];
            C[(ulong)(row_tile + r) * N + out_col] = half(val);
        }

        if (row_tile + r + 4 < M && out_col < N) {
            float val = store_stage[simd_id][(r + 4) * 8 + c];
            if (has_bias) val += bias[out_col];
            C[(ulong)(row_tile + r + 4) * N + out_col] = half(val);
        }
    }
}

// ==============================================================================
// 2. 32x64 Tiled Batched Q8_0 GEMM (Optimal for N > 5120: Gate, Up Projections)
// Threadgroup: 512 threads (16 SIMDgroups) computing M=32 x N=64
// ==============================================================================
kernel void qwen_gemm_q8_0_batched_32x64(
    device half*                 C            [[buffer(0)]], // [M, N]
    device const half*           A            [[buffer(1)]], // [M, K]
    device const block_q8_0*     B            [[buffer(2)]], // [N, K / 32]
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 64;      // 64 columns of N
    uint m_base   = tg_pos.y * 32;      // 32 tokens along M

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;          // 0..511
    uint simd_id  = tid / 32;           // 0..15 (16 SIMDgroups)
    uint lane     = tid % 32;           // 0..31

    uint simd_row = simd_id / 4;        // 0..3 (8 tokens)
    uint simd_col = simd_id % 4;        // 0..3 (16 columns: 2 blocks of 8)

    uint row_tile  = m_base + simd_row * 8;
    uint col_sub0  = simd_col * 16 + 0;
    uint col_sub1  = simd_col * 16 + 8;

    threadgroup half shared_b[32][64];
    threadgroup float store_stage[16][128];

    simdgroup_matrix<float, 8, 8> accum0;
    simdgroup_matrix<float, 8, 8> accum1;
    accum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blocks_per_row = K / 32;
    uint col_base_simd = simd_id * 4;

    for (uint b = 0; b < blocks_per_row; ++b) {
        #pragma unroll
        for (uint c_idx = 0; c_idx < 4; ++c_idx) {
            uint col = col_base_simd + c_idx;
            if (col_tile + col < N) {
                device const block_q8_0& blk = B[(ulong)(col_tile + col) * blocks_per_row + b];
                shared_b[lane][col] = half(float(blk.qs[lane]) * float(blk.d));
            } else {
                shared_b[lane][col] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag0;
            simdgroup_matrix<half, 8, 8> b_frag1;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(a_frag, A + (ulong)row_tile * K + b * 32 + sub_k, K, ulong2(0, 0), false);

                if (col_tile + col_sub0 < N) {
                    simdgroup_load(b_frag0, &shared_b[sub_k][col_sub0], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum0, a_frag, b_frag0, accum0);
                }

                if (col_tile + col_sub1 < N) {
                    simdgroup_load(b_frag1, &shared_b[sub_k][col_sub1], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum1, a_frag, b_frag1, accum1);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_tile < M) {
        if (col_tile + col_sub0 < N) simdgroup_store(accum0, &store_stage[simd_id][0], 8);
        if (col_tile + col_sub1 < N) simdgroup_store(accum1, &store_stage[simd_id][64], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M) {
        uint r = lane / 8; // 0..3
        uint c = lane % 8; // 0..7

        uint out_col0 = col_tile + col_sub0 + c;
        if (col_tile + col_sub0 < N && out_col0 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][r * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r) * N + out_col0] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][(r + 4) * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r + 4) * N + out_col0] = half(val);
            }
        }

        uint out_col1 = col_tile + col_sub1 + c;
        if (col_tile + col_sub1 < N && out_col1 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][64 + r * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r) * N + out_col1] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][64 + (r + 4) * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r + 4) * N + out_col1] = half(val);
            }
        }
    }
}

// ==============================================================================
// 4. 32x64 Tiled Batched FP16 GEMM
// ==============================================================================
kernel void qwen_gemm_f16_batched_32x64(
    device half*                 C            [[buffer(0)]],
    device const half*           A            [[buffer(1)]],
    device const half*           W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint2                        tid_pos      [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 64;
    uint m_base   = tg_pos.y * 32;

    if (col_tile >= N || m_base >= M) return;

    uint tid      = tid_pos.x;
    uint simd_id  = tid / 32;
    uint lane     = tid % 32;

    uint simd_row = simd_id / 4;
    uint simd_col = simd_id % 4;

    uint row_tile  = m_base + simd_row * 8;
    uint col_sub0  = simd_col * 16 + 0;
    uint col_sub1  = simd_col * 16 + 8;

    threadgroup half shared_b[32][64];
    threadgroup float store_stage[16][128];

    simdgroup_matrix<float, 8, 8> accum0;
    simdgroup_matrix<float, 8, 8> accum1;
    accum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint col_base_simd = simd_id * 4;

    for (uint k = 0; k < K; k += 32) {
        #pragma unroll
        for (uint c_idx = 0; c_idx < 4; ++c_idx) {
            uint col = col_base_simd + c_idx;
            if (col_tile + col < N) shared_b[lane][col] = W[(ulong)(col_tile + col) * K + k + lane];
            else                    shared_b[lane][col] = 0.0h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_tile < M) {
            simdgroup_matrix<half, 8, 8> a_frag;
            simdgroup_matrix<half, 8, 8> b_frag0;
            simdgroup_matrix<half, 8, 8> b_frag1;

            #pragma unroll
            for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                simdgroup_load(a_frag, A + (ulong)row_tile * K + k + sub_k, K, ulong2(0, 0), false);

                if (col_tile + col_sub0 < N) {
                    simdgroup_load(b_frag0, &shared_b[sub_k][col_sub0], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum0, a_frag, b_frag0, accum0);
                }

                if (col_tile + col_sub1 < N) {
                    simdgroup_load(b_frag1, &shared_b[sub_k][col_sub1], 64, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(accum1, a_frag, b_frag1, accum1);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_tile < M) {
        if (col_tile + col_sub0 < N) simdgroup_store(accum0, &store_stage[simd_id][0], 8);
        if (col_tile + col_sub1 < N) simdgroup_store(accum1, &store_stage[simd_id][64], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_tile < M) {
        uint r = lane / 8;
        uint c = lane % 8;

        uint out_col0 = col_tile + col_sub0 + c;
        if (col_tile + col_sub0 < N && out_col0 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][r * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r) * N + out_col0] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][(r + 4) * 8 + c];
                if (has_bias) val += bias[out_col0];
                C[(ulong)(row_tile + r + 4) * N + out_col0] = half(val);
            }
        }

        uint out_col1 = col_tile + col_sub1 + c;
        if (col_tile + col_sub1 < N && out_col1 < N) {
            if (row_tile + r < M) {
                float val = store_stage[simd_id][64 + r * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r) * N + out_col1] = half(val);
            }
            if (row_tile + r + 4 < M) {
                float val = store_stage[simd_id][64 + (r + 4) * 8 + c];
                if (has_bias) val += bias[out_col1];
                C[(ulong)(row_tile + r + 4) * N + out_col1] = half(val);
            }
        }
    }
}

// ==============================================================================
// Batched Q8_0 Embedding Lookup for Prompt Pre-fill
// ==============================================================================

kernel void qwen_embed_q8_0_batched(
    device half*                 dst          [[buffer(0)]], // [M, dim]
    device const block_q8_0*     weights      [[buffer(1)]], // [vocab_size, dim / 32]
    device const uint*           token_ids    [[buffer(2)]], // [M]
    constant uint&               dim          [[buffer(3)]],
    constant uint&               M            [[buffer(4)]],
    uint2                        gid          [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (t >= M || d >= dim) return;

    uint token_id = token_ids[t];
    uint blocks_per_row = dim / 32;
    device const block_q8_0* row = weights + (ulong)token_id * blocks_per_row;

    uint b    = d >> 5;  // Block index (d / 32)
    uint lane = d & 31;  // Lane index in block (d % 32)

    device const block_q8_0& blk = row[b];
    dst[(ulong)t * dim + d] = blk.d * half(blk.qs[lane]);
}
