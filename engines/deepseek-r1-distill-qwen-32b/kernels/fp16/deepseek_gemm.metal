#include <metal_stdlib>
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;
#include "common/deepseek_gemm_types.metal"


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

kernel void qwen_gemm_f16_batched_metal4_direct(
    device half*                 C            [[buffer(0)]],
    device half*                 A            [[buffer(1)]],
    device half*                 W            [[buffer(2)]],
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
    threadgroup float* shared_output = (threadgroup float*)shared;

    auto weights_shape = tensor(W + (ulong)output_base * K,
                                dextents<int32_t, 2>(K, output_count),
                                array<int, 2>({1, int(K)}));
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

    for (uint k_base = 0; k_base < K; k_base += K_TILE) {
        uint k_count = min(K_TILE, K - k_base);
        auto weights_tile = tensor(W + (ulong)output_base * K + k_base,
                                   dextents<int32_t, 2>(k_count, output_count),
                                   array<int, 2>({1, int(K)}));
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

typedef decltype(qwen_gemm_batched_metal4<half, false>) qwen_gemm_metal4_f16_t;
template [[host_name("qwen_gemm_f16_batched_metal4")]]
kernel qwen_gemm_metal4_f16_t qwen_gemm_batched_metal4<half, false>;
#endif
