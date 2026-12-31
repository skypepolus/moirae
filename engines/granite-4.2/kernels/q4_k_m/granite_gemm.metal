#include <metal_stdlib>
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;
#include "common/granite_gemm_types.metal"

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

// One token's product. A SIMD group owns a row and takes two blocks a step, 16 lanes
// to each; a threadgroup is four rows.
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
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_row_base * 4 + simd_id;
    if (row >= N) return;

    float lane_accum = 0.0f;
    uint blocks_per_row = K / 256;
    uint block_offset = lane / 16;

    if (type == 12) {
        device const block_q4_K* row_weights =
            (device const block_q4_K*)(W + ulong(row) * blocks_per_row * 144);
#if defined(GRANITE_30B_KIVI8_G128) || defined(Q35_KIVI)
        lane_accum = q4_k_gemv_lane_words(row_weights, x, blocks_per_row, lane);
#else
        // Each lane owns eight consecutive packed bytes of one group pair: 16
        // weights per step from two 4-byte loads, with the block's d/dmin read
        // once. The per-weight arithmetic is that of the prefill decoder. With
        // four bytes to a lane and one block a step the kernel read 472 GB/s;
        // this way it reads 515 GB/s, as much as the Q6_K path below.
        uint lane16 = lane % 16;
        uint pair = lane16 / 4;
        uint element = (lane16 % 4) * 8;
        uint group = pair * 2;
        bool low = group < 4;
        // The lane's two groups never change, so the bytes that hold their 6-bit
        // scales and minimums sit at fixed offsets: three 16-bit loads and masks
        // chosen once, instead of picking bytes out of the 12 by a variable index
        // (which held this kernel to 375 GB/s).
        uint low_offset = low ? group : group + 4;
        uint mid_offset = low ? group + 4 : group - 4;
        uint low_mask = low ? 63u : 15u;
        uint high_mask = low ? 0u : 0x30u;
        uint min_shift = low ? 0u : 4u;
        for (uint b = 0; b < blocks_per_row; b += 2) {
            uint index = b + block_offset;
            if (index >= blocks_per_row) continue;
            device const block_q4_K& block = row_weights[index];
            float2 d_dmin = float2(*(device const packed_half2*)&block.d);
            uint lo = *(device const ushort*)(block.scales + low_offset);
            uint mid = *(device const ushort*)(block.scales + mid_offset);
            uint hi = *(device const ushort*)(block.scales + group);
            uint mins = (low ? mid : lo) >> min_shift;
            float scale0 = d_dmin.x * float((lo & low_mask) | ((mid >> 2) & high_mask));
            float min0 = d_dmin.y * float((mins & low_mask) | ((hi >> 2) & high_mask));
            float scale1 = d_dmin.x * float(((lo >> 8) & low_mask) | ((mid >> 10) & high_mask));
            float min1 = d_dmin.y * float(((mins >> 8) & low_mask) | ((hi >> 10) & high_mask));
            uint4 packed0 = uint4(*(device const packed_uchar4*)(block.qs + pair * 32 + element));
            uint4 packed1 = uint4(*(device const packed_uchar4*)(block.qs + pair * 32 + element + 4));
            half4 w00 = half4(scale0 * float4(packed0 & 15u) - min0);
            half4 w01 = half4(scale0 * float4(packed1 & 15u) - min0);
            half4 w10 = half4(scale1 * float4(packed0 >> 4u) - min1);
            half4 w11 = half4(scale1 * float4(packed1 >> 4u) - min1);
            uint k = index * 256 + group * 32 + element;
            lane_accum += dot(float4(w00), float4(*(device const packed_half4*)(x + k))) +
                          dot(float4(w01), float4(*(device const packed_half4*)(x + k + 4))) +
                          dot(float4(w10), float4(*(device const packed_half4*)(x + k + 32))) +
                          dot(float4(w11), float4(*(device const packed_half4*)(x + k + 36)));
        }
#endif
    } else {
        // Q6_K: each lane owns four consecutive positions of one half block,
        // which is 16 weights.
        uint half_block = (lane / 8) % 2;
        uint position = (lane % 8) * 4;
        uint scale_index = position / 16;
        device const block_q6_K* row_weights =
            (device const block_q6_K*)(W + ulong(row) * blocks_per_row * 210);
        for (uint b = 0; b < blocks_per_row; b += 2) {
            uint index = b + block_offset;
            if (index >= blocks_per_row) continue;
            device const block_q6_K& block = row_weights[index];
            float d = float(block.d);
#if defined(GRANITE_30B_KIVI8_G128) || defined(Q35_KIVI)
            // Q6_K blocks have a 210-byte stride, so loads must remain unaligned.
            uint ql0 = as_type<uint>(uchar4(*(device const packed_uchar4*)(block.ql + half_block * 64 + position)));
            uint ql1 = as_type<uint>(uchar4(*(device const packed_uchar4*)(block.ql + half_block * 64 + 32 + position)));
            uint qh = as_type<uint>(uchar4(*(device const packed_uchar4*)(block.qh + half_block * 32 + position)));
#else
            uint4 ql0 = uint4(*(device const packed_uchar4*)(block.ql + half_block * 64 + position));
            uint4 ql1 = uint4(*(device const packed_uchar4*)(block.ql + half_block * 64 + 32 + position));
            uint4 qh = uint4(*(device const packed_uchar4*)(block.qh + half_block * 32 + position));
#endif
            char4 scales_low = *(device const packed_char4*)(block.scales + half_block * 8);
            char4 scales_high = *(device const packed_char4*)(block.scales + half_block * 8 + 4);
#if defined(GRANITE_30B_KIVI8_G128) || defined(Q35_KIVI)
            float4 q0 = float4(as_type<uchar4>((ql0 & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u))) - 32;
            float4 q1 = float4(as_type<uchar4>((ql1 & 0x0f0f0f0fu) | ((qh << 2) & 0x30303030u))) - 32;
            float4 q2 = float4(as_type<uchar4>(((ql0 >> 4) & 0x0f0f0f0fu) | (qh & 0x30303030u))) - 32;
            float4 q3 = float4(as_type<uchar4>(((ql1 >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x30303030u))) - 32;
#else
            float4 q0 = float4(int4((ql0 & 15u) | ((qh & 3u) << 4u)) - 32);
            float4 q1 = float4(int4((ql1 & 15u) | (((qh >> 2u) & 3u) << 4u)) - 32);
            float4 q2 = float4(int4((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
            float4 q3 = float4(int4((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
#endif
            half4 w0 = half4(d * float(scales_low[scale_index]) * q0);
            half4 w1 = half4(d * float(scales_low[scale_index + 2]) * q1);
            half4 w2 = half4(d * float(scales_high[scale_index]) * q2);
            half4 w3 = half4(d * float(scales_high[scale_index + 2]) * q3);
            uint k = index * 256 + half_block * 128 + position;
            lane_accum += dot(float4(w0), float4(*(device const packed_half4*)(x + k))) +
                          dot(float4(w1), float4(*(device const packed_half4*)(x + k + 32))) +
                          dot(float4(w2), float4(*(device const packed_half4*)(x + k + 64))) +
                          dot(float4(w3), float4(*(device const packed_half4*)(x + k + 96)));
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

/*
 * Dequantizes a Q4_K or Q6_K weight matrix [N][K] to FP16, once, so that a batch of tokens can multiply by it
 * with the FP16 kernel: the weight-stationary Q4_K_M kernel below dequantizes every tile again for each 128
 * tokens, which costs a third of its time. One thread decodes one group of 32 values of a row, with the scale
 * (and minimum) fetched once for the group; the values are those qwen_q4_k_weight gives, bit for bit.
 */
kernel void qwen_dequant_q4_k_m_f16(
    device half*                 out          [[buffer(0)]],
    device const uchar*          W            [[buffer(1)]],
    constant uint&               N            [[buffer(2)]],
    constant uint&               K            [[buffer(3)]],
    constant uint&               type         [[buffer(4)]],
    uint                         gid          [[thread_position_in_grid]]
) {
    const uint groups_per_row = K / 32;
    if (gid >= N * groups_per_row) return;
    const uint row = gid / groups_per_row, g = gid % groups_per_row;
    const uint block_index = g / 8, group = g % 8, blocks_per_row = K / 256;
    device half* dst = out + (ulong)row * K + g * 32;
    if (type == 12) {
        device const block_q4_K& block =
            *(device const block_q4_K*)(W + (((ulong)row * blocks_per_row + block_index) * 144));
        const uint2 scale_min = qwen_q4_k_scale_min(block.scales, group);
        const float scale = float(block.d) * float(scale_min.x);
        const float minimum = float(block.dmin) * float(scale_min.y);
        device const uchar* qs = block.qs + (group / 2) * 32;
        const bool high = (group & 1) != 0;
        for (uint lane = 0; lane < 32; lane += 4) {
            half4 values;
            for (uint i = 0; i < 4; i++) {
                const uint packed = qs[lane + i];
                values[i] = half(scale * float(high ? packed >> 4 : packed & 15) - minimum);
            }
            *(device half4*)(dst + lane) = values;
        }
    } else {
        device const block_q6_K& block =
            *(device const block_q6_K*)(W + (((ulong)row * blocks_per_row + block_index) * 210));
        const uint half_block = group / 4, group_in_half = group % 4;
        const uint scale_index = half_block * 8 + group_in_half * 2;
        const float scales[2] = {float(block.d) * float(block.scales[scale_index]),
                                 float(block.d) * float(block.scales[scale_index + 1])};
        for (uint lane = 0; lane < 32; lane += 4) {
            half4 values;
            for (uint i = 0; i < 4; i++) {
                const uint l = lane + i;
                const uint ql = block.ql[half_block * 64 + l + ((group_in_half & 1) ? 32 : 0)];
                const uint qh = block.qh[half_block * 32 + l];
                uint quant = (group_in_half < 2) ? (ql & 15) : (ql >> 4);
                quant |= ((qh >> (2 * group_in_half)) & 3) << 4;
                values[i] = half(scales[l / 16] * float(int(quant) - 32));
            }
            *(device half4*)(dst + lane) = values;
        }
    }
}

#if defined(QWEN_METAL_USE_TENSOR)

kernel void qwen_gemm_batched_metal4_f16_direct(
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

kernel void qwen_gemm_batched_metal4_f16_direct_128x32(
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
    constexpr uint TOKEN_TILE = 128;
    constexpr uint OUTPUT_TILE = 32;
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

kernel void qwen_gemm_batched_metal4_f16_direct_128x48(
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
    constexpr uint TOKEN_TILE = 128;
    constexpr uint OUTPUT_TILE = 48;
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

kernel void qwen_gemm_batched_metal4_f16_direct_128x64(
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
    constexpr uint TOKEN_TILE = 128;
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
