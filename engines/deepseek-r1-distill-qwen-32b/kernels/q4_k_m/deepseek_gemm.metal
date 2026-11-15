#include <metal_stdlib>
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;
#include "common/deepseek_gemm_types.metal"

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

inline uint2 qwen_q4_k_scale_min(device const uchar* scales, uint group) {
    if (group < 4) {
        return uint2(scales[group] & 63, scales[group + 4] & 63);
    }
    return uint2(
        (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
        (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)
    );
}

inline half qwen_q4_k_value(device const block_q4_K& block, uint group, uint lane) {
    uint packed = block.qs[(group / 2) * 32 + lane];
    uint quant = (group & 1) ? packed >> 4 : packed & 15;
    uint2 scale_min = qwen_q4_k_scale_min(block.scales, group);
    return half(float(block.d) * float(scale_min.x) * float(quant) -
                float(block.dmin) * float(scale_min.y));
}

inline half qwen_q6_k_value(device const block_q6_K& block, uint group, uint lane) {
    uint half_block = group / 4;
    uint group_in_half = group % 4;
    uint ql_index = half_block * 64 + lane + ((group_in_half & 1) ? 32 : 0);
    uint ql = block.ql[ql_index];
    uint qh = block.qh[half_block * 32 + lane];
    uint quant = (group_in_half < 2) ? (ql & 15) : (ql >> 4);
    quant |= ((qh >> (2 * group_in_half)) & 3) << 4;
    int signed_quant = int(quant) - 32;
    uint scale_index = half_block * 8 + group_in_half * 2 + lane / 16;
    return half(float(block.d) * float(block.scales[scale_index]) * float(signed_quant));
}

inline half qwen_q4_k_weight(device const uchar* weights, uint type, ulong row, uint K,
                             uint block_index, uint group, uint lane) {
    uint blocks_per_row = K / 256;
    if (type == 12) {
        device const block_q4_K* block =
            (device const block_q4_K*)(weights + ((row * blocks_per_row + block_index) * 144));
        return qwen_q4_k_value(*block, group, lane);
    }
    device const block_q6_K* block =
        (device const block_q6_K*)(weights + ((row * blocks_per_row + block_index) * 210));
    return qwen_q6_k_value(*block, group, lane);
}

kernel void qwen_embed_q4_k_m(
    device half* dst [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const uint* token_id_buf [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& type [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= dim) return;
    uint token_id = *token_id_buf;
    uint row_bytes = (dim / 256) * (type == 12 ? 144 : 210);
    device const uchar* row = weights + ulong(token_id) * row_bytes;
    dst[idx] = qwen_q4_k_weight(row, type, 0, dim, idx / 256, (idx % 256) / 32, idx % 32);
}

kernel void qwen_embed_q4_k_m_batched(
    device half* dst [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const uint* token_ids [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& type [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (t >= M || d >= dim) return;
    uint row_bytes = (dim / 256) * (type == 12 ? 144 : 210);
    device const uchar* row = weights + ulong(token_ids[t]) * row_bytes;
    dst[ulong(t) * dim + d] =
        qwen_q4_k_weight(row, type, 0, dim, d / 256, (d % 256) / 32, d % 32);
}

kernel void qwen_gemv_q4_k_m(
    device half* y [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    constant uint& type [[buffer(7)]],
    uint tg_row_base [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint simd_id = tid / 32;
    uint lane = tid % 32;
    uint row = tg_row_base * 4 + simd_id;
    if (row >= N) return;

    float lane_accum = 0.0f;
    uint blocks_per_row = K / 256;

    if (type == 12) {
        device const block_q4_K* row_weights =
            (device const block_q4_K*)(W + ulong(row) * blocks_per_row * 144);
        for (uint b = 0; b < blocks_per_row; ++b) {
            device const block_q4_K& block = row_weights[b];
            float d = float(block.d);
            float dmin = float(block.dmin);
            uint k_base = b * 256;
            for (uint pair = 0; pair < 4; ++pair) {
                uint group = pair * 2;
                uint packed = block.qs[pair * 32 + lane];
                uint2 scale_min0 = qwen_q4_k_scale_min(block.scales, group);
                uint2 scale_min1 = qwen_q4_k_scale_min(block.scales, group + 1);
                half w0 = half(d * float(scale_min0.x) * float(packed & 15) -
                               dmin * float(scale_min0.y));
                half w1 = half(d * float(scale_min1.x) * float(packed >> 4) -
                               dmin * float(scale_min1.y));
                float2 weights = float2(float(w0), float(w1));
                float2 activations = float2(
                    float(x[k_base + group * 32 + lane]),
                    float(x[k_base + (group + 1) * 32 + lane]));
                lane_accum += dot(weights, activations);
            }
        }
    } else {
        device const block_q6_K* row_weights =
            (device const block_q6_K*)(W + ulong(row) * blocks_per_row * 210);
        for (uint b = 0; b < blocks_per_row; ++b) {
            device const block_q6_K& block = row_weights[b];
            float d = float(block.d);
            uint k_base = b * 256;
            for (uint half_block = 0; half_block < 2; ++half_block) {
                uint ql_index = half_block * 64 + lane;
                uint ql0 = block.ql[ql_index];
                uint ql1 = block.ql[ql_index + 32];
                uint qh = block.qh[half_block * 32 + lane];
                uint scale_base = half_block * 8 + lane / 16;
                int q0 = int((ql0 & 15) | ((qh & 3) << 4)) - 32;
                int q1 = int((ql1 & 15) | (((qh >> 2) & 3) << 4)) - 32;
                int q2 = int((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32;
                int q3 = int((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32;
                float4 scales = float4(
                    float(block.scales[scale_base + 0]),
                    float(block.scales[scale_base + 2]),
                    float(block.scales[scale_base + 4]),
                    float(block.scales[scale_base + 6]));
                float4 quantized = float4(float(q0), float(q1), float(q2), float(q3));
                float4 weights = d * scales * quantized;
                half4 rounded_weights = half4(weights);
                float4 activations = float4(
                    float(x[k_base + half_block * 128 + lane]),
                    float(x[k_base + half_block * 128 + 32 + lane]),
                    float(x[k_base + half_block * 128 + 64 + lane]),
                    float(x[k_base + half_block * 128 + 96 + lane]));
                lane_accum += dot(float4(rounded_weights), activations);
            }
        }
    }
    float row_accum = simd_sum(lane_accum);
    if (lane == 0) {
        if (has_bias) row_accum += bias[row];
        y[row] = half(row_accum);
    }
}

kernel void qwen_gemm_q4_k_m_batched(
    device half* C [[buffer(0)]],
    device const half* A [[buffer(1)]],
    device const uchar* W [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    constant uint& type [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_pos [[thread_position_in_threadgroup]]
) {
    uint col_tile = tg_pos.x * 64;
    uint m_base = tg_pos.y * 32;
    if (col_tile >= N || m_base >= M) return;

    uint tid = tid_pos.x;
    uint simd_id = tid / 32;
    uint lane = tid % 32;
    uint simd_row = simd_id / 4;
    uint simd_col = simd_id % 4;
    uint row_tile = m_base + simd_row * 8;
    uint col_sub0 = simd_col * 16;
    uint col_sub1 = col_sub0 + 8;
    uint col_base_simd = simd_id * 4;

    threadgroup half shared_b[128][64];
    threadgroup float store_stage[16][128];
    simdgroup_matrix<float, 8, 8> accum0;
    simdgroup_matrix<float, 8, 8> accum1;
    accum0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accum1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blocks_per_row = K / 256;
    for (uint b = 0; b < blocks_per_row; ++b) {
        for (uint group_base = 0; group_base < 8; group_base += 4) {
            #pragma unroll
            for (uint c_idx = 0; c_idx < 4; ++c_idx) {
                uint col = col_base_simd + c_idx;
                for (uint group_offset = 0; group_offset < 4; ++group_offset) {
                    uint group = group_base + group_offset;
                    uint k_row = group_offset * 32 + lane;
                    if (col_tile + col < N) {
                        shared_b[k_row][col] =
                            qwen_q4_k_weight(W, type, col_tile + col, K, b, group, lane);
                    } else {
                        shared_b[k_row][col] = 0.0h;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_tile < M) {
                simdgroup_matrix<half, 8, 8> a_frag;
                simdgroup_matrix<half, 8, 8> b_frag0;
                simdgroup_matrix<half, 8, 8> b_frag1;
                #pragma unroll
                for (uint group_offset = 0; group_offset < 4; ++group_offset) {
                    uint k_offset = group_offset * 32;
                    for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
                        simdgroup_load(a_frag,
                            A + ulong(row_tile) * K + b * 256 + group_base * 32 + k_offset + sub_k,
                            K, ulong2(0, 0), false);
                        if (col_tile + col_sub0 < N) {
                            simdgroup_load(b_frag0,
                                &shared_b[k_offset + sub_k][col_sub0], 64, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(accum0, a_frag, b_frag0, accum0);
                        }
                        if (col_tile + col_sub1 < N) {
                            simdgroup_load(b_frag1,
                                &shared_b[k_offset + sub_k][col_sub1], 64, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(accum1, a_frag, b_frag1, accum1);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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
        uint out_col1 = col_tile + col_sub1 + c;
        if (out_col0 < N && col_tile + col_sub0 < N) {
            for (uint output_row = 0; output_row < 2; ++output_row) {
                uint local_row = r + output_row * 4;
                if (row_tile + local_row < M) {
                    float val = store_stage[simd_id][local_row * 8 + c];
                    if (has_bias) val += bias[out_col0];
                    C[ulong(row_tile + local_row) * N + out_col0] = half(val);
                }
            }
        }
        if (out_col1 < N && col_tile + col_sub1 < N) {
            for (uint output_row = 0; output_row < 2; ++output_row) {
                uint local_row = r + output_row * 4;
                if (row_tile + local_row < M) {
                    float val = store_stage[simd_id][64 + local_row * 8 + c];
                    if (has_bias) val += bias[out_col1];
                    C[ulong(row_tile + local_row) * N + out_col1] = half(val);
                }
            }
        }
    }
}

#if defined(QWEN_METAL_USE_TENSOR)

kernel void qwen_gemm_q4_k_m_batched_metal4(
    device half*                 C            [[buffer(0)]],
    device half*                 A            [[buffer(1)]],
    device const uchar*          W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    constant uint&               type         [[buffer(8)]],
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

    for (uint k_base = 0; k_base < K; k_base += K_TILE) {
        uint block_index = k_base / 256;
        uint group = (k_base % 256) / 32;
        for (uint work = tid; work < OUTPUT_TILE * K_TILE; work += THREADS) {
            uint row = work / K_TILE;
            uint k = work % K_TILE;
            half value = 0.0h;
            if (output_base + row < N) {
                value = qwen_q4_k_weight(W, type, output_base + row, K,
                                         block_index, group, k);
            }
            shared_weights[row * K_TILE + k] = value;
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

kernel void qwen_gemm_q4_k_m_batched_metal4_weight_stationary(
    device half*                 C            [[buffer(0)]],
    device half*                 A            [[buffer(1)]],
    device const uchar*          W            [[buffer(2)]],
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    device const float*          bias         [[buffer(6)]],
    constant uint&               has_bias     [[buffer(7)]],
    constant uint&               type         [[buffer(8)]],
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

    for (uint k_base = 0; k_base < K; k_base += K_TILE) {
        uint block_index = k_base / 256;
        uint group = (k_base % 256) / 32;
        for (uint work = tid; work < OUTPUT_TILE * K_TILE; work += THREADS) {
            uint row = work / K_TILE;
            uint k = work % K_TILE;
            half value = 0.0h;
            if (output_base + row < N) {
                value = qwen_q4_k_weight(W, type, output_base + row, K,
                                         block_index, group, k);
            }
            shared_weights[row * K_TILE + k] = value;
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
