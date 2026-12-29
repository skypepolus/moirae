/* Q4_K_M GEMM/embed for Gemma 4 31B (Step 2c).
 * Adapted from the generic Qwen/Granite Q4_K_M kernels: every Gemma
 * dimension (5376, 21504, q_dim, k_dim, vocab) is divisible by 256,
 * so the K-quant block layout carries over unchanged. The embed
 * kernel adds the sqrt(hidden) scale of Gemma4TextScaledWordEmbedding.
 */
#include <metal_stdlib>
using namespace metal;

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

inline uint2 gemma4_q4_k_scale_min(device const uchar* scales, uint group) {
    if (group < 4) {
        return uint2(scales[group] & 63, scales[group + 4] & 63);
    }
    return uint2(
        (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
        (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4)
    );
}

inline half gemma4_q4_k_value(device const block_q4_K& block, uint group, uint lane) {
    uint packed = block.qs[(group / 2) * 32 + lane];
    uint quant = (group & 1) ? packed >> 4 : packed & 15;
    uint2 scale_min = gemma4_q4_k_scale_min(block.scales, group);
    return half(float(block.d) * float(scale_min.x) * float(quant) -
                float(block.dmin) * float(scale_min.y));
}

inline half gemma4_q6_k_value(device const block_q6_K& block, uint group, uint lane) {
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

inline half gemma4_q4_k_weight(device const uchar* weights, uint type, ulong row, uint K,
                             uint block_index, uint group, uint lane) {
    uint blocks_per_row = K / 256;
    if (type == 12) {
        device const block_q4_K* block =
            (device const block_q4_K*)(weights + ((row * blocks_per_row + block_index) * 144));
        return gemma4_q4_k_value(*block, group, lane);
    }
    device const block_q6_K* block =
        (device const block_q6_K*)(weights + ((row * blocks_per_row + block_index) * 210));
    return gemma4_q6_k_value(*block, group, lane);
}

kernel void gemma4_embed_q4_k_m_batched(
    device half* dst [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const uint* token_ids [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& type [[buffer(5)]],
    constant float& embed_scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (t >= M || d >= dim) return;
    uint row_bytes = (dim / 256) * (type == 12 ? 144 : 210);
    device const uchar* row = weights + ulong(token_ids[t]) * row_bytes;
    dst[ulong(t) * dim + d] = half(embed_scale * float(gemma4_q4_k_weight(row, type, 0, dim, d / 256, (d % 256) / 32, d % 32)));
}

// Scale and minimum for one group, decoded from the 12 packed scale bytes held
// in registers (three little-endian words) rather than re-read from memory.
inline uint gemma4_q4_k_scale_byte(uint3 packed, uint index) {
    return (packed[index >> 2] >> ((index & 3) * 8)) & 255u;
}

inline uint2 gemma4_q4_k_scale_min_packed(uint3 packed, uint group) {
    if (group < 4) {
        return uint2(gemma4_q4_k_scale_byte(packed, group) & 63,
                     gemma4_q4_k_scale_byte(packed, group + 4) & 63);
    }
    uint high = gemma4_q4_k_scale_byte(packed, group + 4);
    return uint2((high & 15) | ((gemma4_q4_k_scale_byte(packed, group - 4) >> 6) << 4),
                 (high >> 4) | ((gemma4_q4_k_scale_byte(packed, group) >> 6) << 4));
}

kernel void gemma4_gemm_q4_k_m_batched(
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
                            gemma4_q4_k_weight(W, type, col_tile + col, K, b, group, lane);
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
 * (and minimum) fetched once for the group; the values are those gemma4_q4_k_weight gives, bit for bit.
 */
