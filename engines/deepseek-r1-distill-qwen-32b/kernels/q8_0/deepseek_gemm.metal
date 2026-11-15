#include <metal_stdlib>
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;
#include "common/deepseek_gemm_types.metal"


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


#if defined(QWEN_METAL_USE_TENSOR)

template <typename Weight, bool IsQ8>
kernel void qwen_gemm_batched_metal4(
    device half*                 C            [[buffer(0)]],
    device half*                 A            [[buffer(1)]],
    device const Weight*         W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    threadgroup char*            shared       [[threadgroup(0)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    ushort                       tid          [[thread_index_in_threadgroup]]
) {
    constexpr uint TOKEN_TILE = 64;
    constexpr uint OUTPUT_TILE = 64;
    constexpr uint K_TILE = 32;
    constexpr uint THREADS = 128;

    uint token_base = tg_pos.x * TOKEN_TILE;
    uint output_base = tg_pos.y * OUTPUT_TILE;
    uint token_count = min(TOKEN_TILE, M - token_base);
    uint output_count = min(OUTPUT_TILE, N - output_base);

    threadgroup half* shared_weights = (threadgroup half*) shared;
    threadgroup float* shared_output =
        (threadgroup float*) (shared + OUTPUT_TILE * K_TILE * sizeof(half));

    auto weights_shape = tensor(shared_weights,
                                dextents<int32_t, 2>(K_TILE, OUTPUT_TILE),
                                array<int, 2>({1, int(K_TILE)}));
    auto activations_shape = tensor(A + (ulong)token_base * K,
                                    dextents<int32_t, 2>(K, token_count),
                                    array<int, 2>({1, int(K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            TOKEN_TILE, OUTPUT_TILE, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> multiply;
    auto result = multiply.get_destination_cooperative_tensor<
        decltype(activations_shape), decltype(weights_shape), float>();

    uint blocks_per_row = K / 32;
    for (uint k_base = 0; k_base < K; k_base += K_TILE) {
        if constexpr (IsQ8) {
            for (uint work = tid; work < OUTPUT_TILE * 2; work += THREADS) {
                uint row = work / 2;
                uint chunk = work % 2;
                if (output_base + row < N) {
                    device const block_q8_0& block =
                        W[(ulong)(output_base + row) * blocks_per_row + k_base / 32];
                    float scale = float(block.d);
                    for (uint i = 0; i < 16; ++i) {
                        shared_weights[row * K_TILE + chunk * 16 + i] =
                            half(float(block.qs[chunk * 16 + i]) * scale);
                    }
                } else {
                    for (uint i = 0; i < 16; ++i) {
                        shared_weights[row * K_TILE + chunk * 16 + i] = 0.0h;
                    }
                }
            }
        } else {
            for (uint work = tid; work < OUTPUT_TILE * (K_TILE / 4); work += THREADS) {
                uint row = work / (K_TILE / 4);
                uint k4 = (work % (K_TILE / 4)) * 4;
                half4 values = 0.0h;
                if (output_base + row < N) {
                    values = *(device const half4*)(
                        &W[(ulong)(output_base + row) * K + k_base + k4]);
                }
                shared_weights[row * K_TILE + k4 + 0] = values.x;
                shared_weights[row * K_TILE + k4 + 1] = values.y;
                shared_weights[row * K_TILE + k4 + 2] = values.z;
                shared_weights[row * K_TILE + k4 + 3] = values.w;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_count = min(K_TILE, K - k_base);
        auto weights_tile = tensor(shared_weights,
                                   dextents<int32_t, 2>(k_count, output_count),
                                   array<int, 2>({1, int(K_TILE)}));
        auto activations_tile = tensor(A + (ulong)token_base * K + k_base,
                                       dextents<int32_t, 2>(k_count, token_count),
                                       array<int, 2>({1, int(K)}));
        multiply.run(activations_tile, weights_tile, result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto output_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        shared_output, dextents<int32_t, 2>(output_count, token_count),
        array<int, 2>({1, int(OUTPUT_TILE)}));
    result.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < token_count * output_count; i += THREADS) {
        uint token = i / output_count;
        uint row = i % output_count;
        uint out_col = output_base + row;
        float value = shared_output[token * OUTPUT_TILE + row];
        if (has_bias) value += bias[out_col];
        C[(ulong)(token_base + token) * N + out_col] = half(value);
    }
}

typedef decltype(qwen_gemm_batched_metal4<block_q8_0, true>) qwen_gemm_metal4_q8_t;
template [[host_name("qwen_gemm_q8_0_batched_metal4")]]
kernel qwen_gemm_metal4_q8_t qwen_gemm_batched_metal4<block_q8_0, true>;

kernel void qwen_gemm_q8_0_batched_metal4_weight_stationary(
    device half*                 C            [[buffer(0)]],
    device half*                 A            [[buffer(1)]],
    device const block_q8_0*     W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    threadgroup char*            shared       [[threadgroup(0)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    ushort                       tid          [[thread_index_in_threadgroup]]
) {
    constexpr uint TOKEN_TILE = 128;
    constexpr uint OUTPUT_TILE = 32;
    constexpr uint K_TILE = 32;
    constexpr uint THREADS = 128;

    uint token_base = tg_pos.x * TOKEN_TILE;
    uint output_base = tg_pos.y * OUTPUT_TILE;
    uint token_count = min(TOKEN_TILE, M - token_base);
    uint output_count = min(OUTPUT_TILE, N - output_base);

    threadgroup half* shared_weights = (threadgroup half*)shared;
    threadgroup float* shared_output =
        (threadgroup float*)(shared + OUTPUT_TILE * K_TILE * sizeof(half));

    auto weights_shape = tensor(shared_weights,
                                dextents<int32_t, 2>(K_TILE, OUTPUT_TILE),
                                array<int, 2>({1, int(K_TILE)}));
    auto activations_shape = tensor(A + (ulong)token_base * K,
                                    dextents<int32_t, 2>(K, token_count),
                                    array<int, 2>({1, int(K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            TOKEN_TILE, OUTPUT_TILE, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> multiply;
    auto result = multiply.get_destination_cooperative_tensor<
        decltype(activations_shape), decltype(weights_shape), float>();

    uint blocks_per_row = K / 32;
    for (uint k_base = 0; k_base < K; k_base += K_TILE) {
        for (uint work = tid; work < OUTPUT_TILE * 2; work += THREADS) {
            uint row = work / 2;
            uint chunk = work % 2;
            if (output_base + row < N) {
                device const block_q8_0& block =
                    W[(ulong)(output_base + row) * blocks_per_row + k_base / 32];
                float scale = float(block.d);
                for (uint i = 0; i < 16; ++i) {
                    shared_weights[row * K_TILE + chunk * 16 + i] =
                        half(float(block.qs[chunk * 16 + i]) * scale);
                }
            } else {
                for (uint i = 0; i < 16; ++i) {
                    shared_weights[row * K_TILE + chunk * 16 + i] = 0.0h;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_count = min(K_TILE, K - k_base);
        auto weights_tile = tensor(shared_weights,
                                   dextents<int32_t, 2>(k_count, output_count),
                                   array<int, 2>({1, int(K_TILE)}));
        auto activations_tile = tensor(A + (ulong)token_base * K + k_base,
                                       dextents<int32_t, 2>(k_count, token_count),
                                       array<int, 2>({1, int(K)}));
        multiply.run(activations_tile, weights_tile, result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto output_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        shared_output, dextents<int32_t, 2>(output_count, token_count),
        array<int, 2>({1, int(OUTPUT_TILE)}));
    result.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < token_count * output_count; i += THREADS) {
        uint token = i / output_count;
        uint row = i % output_count;
        uint out_col = output_base + row;
        float value = shared_output[token * OUTPUT_TILE + row];
        if (has_bias) value += bias[out_col];
        C[(ulong)(token_base + token) * N + out_col] = half(value);
    }
}
#endif
