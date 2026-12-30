/* Q8_0 GEMM/GEMV/embed for Gemma 4 31B (Step 2b).
 * Adapted from the generic Qwen/Granite Q8_0 kernels: every Gemma
 * dimension (5376, 21504, q_dim, k_dim, vocab) is divisible by 32,
 * so the block layout and tiling carry over unchanged. The embed
 * kernels add the sqrt(hidden) scale of Gemma4TextScaledWordEmbedding.
 */
#include <metal_stdlib>
using namespace metal;
#include "common/gemma4_gemm_types.metal"

kernel void gemma4_gemv_q8_0(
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

    // Each lane owns four consecutive weights of one block, so a SIMD group
    // covers four blocks per step with one 4-byte weight load, one 4-wide
    // activation load and one scale load per lane.
    uint block_in_step = lane / 8;
    uint element = (lane % 8) * 4;

    float lane_accum = 0.0f;
    uint b = 0;

    // Two steps (eight blocks) per iteration keep several loads in flight.
    for (; b + 7 < blocks_per_row; b += 8) {
        uint block0 = b + block_in_step;
        uint block1 = block0 + 4;
        device const block_q8_0& b0 = row_blocks[block0];
        device const block_q8_0& b1 = row_blocks[block1];
        float4 w0 = float4(*(device const packed_char4*)(b0.qs + element));
        float4 w1 = float4(*(device const packed_char4*)(b1.qs + element));
        float4 x0 = float4(*(device const packed_half4*)(x + block0 * 32 + element));
        float4 x1 = float4(*(device const packed_half4*)(x + block1 * 32 + element));
        lane_accum += float(b0.d) * dot(w0, x0) + float(b1.d) * dot(w1, x1);
    }

    for (; b < blocks_per_row; b += 4) {
        uint block = b + block_in_step;
        if (block >= blocks_per_row) continue;
        device const block_q8_0& blk = row_blocks[block];
        float4 w = float4(*(device const packed_char4*)(blk.qs + element));
        float4 xv = float4(*(device const packed_half4*)(x + block * 32 + element));
        lane_accum += float(blk.d) * dot(w, xv);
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

kernel void gemma4_embed_q8_0(
    device half*                 dst          [[buffer(0)]], // Output hidden state [dim]
    device const block_q8_0*     weights      [[buffer(1)]], // token_embd table [vocab_size, dim / 32]
    device const uint*           token_id_buf [[buffer(2)]], // Directly bound to out_token_id buffer
    constant uint&               dim          [[buffer(3)]],
    constant float&              embed_scale  [[buffer(4)]],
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
    dst[idx] = half(embed_scale * float(blk.d) * float(blk.qs[lane]));
}

kernel void gemma4_gemm_q8_0_batched(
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

kernel void gemma4_embed_q8_0_batched(
    device half*                 dst          [[buffer(0)]], // [M, dim]
    device const block_q8_0*     weights      [[buffer(1)]], // [vocab_size, dim / 32]
    device const uint*           token_ids    [[buffer(2)]], // [M]
    constant uint&               dim          [[buffer(3)]],
    constant uint&               M            [[buffer(4)]],
    constant float&              embed_scale  [[buffer(5)]],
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
    dst[(ulong)t * dim + d] = half(embed_scale * float(blk.d) * float(blk.qs[lane]));
}



