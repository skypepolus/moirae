#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// 1. GGML Standard Q8_0 Data Structure (34 bytes per block of 32 weights)
// ==============================================================================

struct block_q8_0 {
    half   d;       // Delta quantization scale (FP16)
    int8_t qs[32];  // 32 x 8-bit signed quantized weights
};

// ==============================================================================
// 2. High-Throughput Autoregressive Decode GEMV (M = 1)
// ==============================================================================

// Computes y = W * x
// x: Activation vector [K] (FP16)
// W: Quantized matrix [N, K] composed of block_q8_0 (K must be divisible by 32)
// y: Output vector [N] (FP16)
//
// Threadgroup dispatch:
// - TG size: 128 threads = 4 SIMDgroups (32 threads each).
// - Each SIMDgroup calculates 1 entire row of N.
// - Each threadgroup processes 4 rows in parallel, fully saturating memory bandwidth.
kernel void qwen_gemv_q8_0(
    device half*                 y            [[buffer(0)]], // [N]
    device const half*           x            [[buffer(1)]], // [K]
    device const block_q8_0*     W            [[buffer(2)]], // [N, K / 32]
    constant uint&               K            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    uint                         tg_row_base  [[threadgroup_position_in_grid]], // TG index
    uint                         tid          [[thread_position_in_threadgroup]]
) {
    uint simd_id = tid / 32;
    uint lane = tid % 32;

    uint row = tg_row_base * 4 + simd_id;
    if (row >= N) return;

    uint blocks_per_row = K / 32;
    device const block_q8_0* row_blocks = W + row * blocks_per_row;

    float row_accum = 0.0f;

    // Stream through all blocks along dimension K
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const block_q8_0& blk = row_blocks[b];
        float d = float(blk.d);

        // Lane reads its corresponding weight and activation
        float w_val = float(blk.qs[lane]);
        float x_val = float(x[b * 32 + lane]);

        // Multiply and sum across the SIMDgroup
        float partial_dot = simd_sum(w_val * x_val);

        if (lane == 0) {
            row_accum += partial_dot * d;
        }
    }

    if (lane == 0) {
        y[row] = half(row_accum);
    }
}

// ==============================================================================
// 3. Batched Quantized GEMM for Parallel Prompt Pre-fill (M > 1)
// ==============================================================================

// Computes C [M, N] = A [M, K] * B^T [K, N]
// Uses SIMDgroup matrix multiply-accumulate primitives (8x8 tile tiles)
kernel void qwen_gemm_q8_0_batched(
    device half*                 C            [[buffer(0)]], // [M, N]
    device const half*           A            [[buffer(1)]], // [M, K]
    device const block_q8_0*     B            [[buffer(2)]], // [N, K / 32]
    constant uint&               M            [[buffer(3)]],
    constant uint&               N            [[buffer(4)]],
    constant uint&               K            [[buffer(5)]],
    uint2                        tg_pos       [[threadgroup_position_in_grid]],
    uint                         simd_lane    [[thread_index_in_simdgroup]]
) {
    uint row_tile = tg_pos.y * 8; // M index
    uint col_tile = tg_pos.x * 8; // N index

    if (row_tile >= M || col_tile >= N) return;

    simdgroup_matrix<float, 8, 8> accum;
    accum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint blocks_per_row = K / 32;

    for (uint b = 0; b < blocks_per_row; ++b) {
        // Dequantize 8 columns of 32 elements into threadgroup or SIMD registers
        // Accumulate into 8x8 submatrix
        simdgroup_matrix<half, 8, 8> a_frag;
        simdgroup_matrix<half, 8, 8> b_frag;

        for (uint sub_k = 0; sub_k < 32; sub_k += 8) {
            simdgroup_load(a_frag, A + row_tile * K + b * 32 + sub_k, K);

            // Dequantize B block on the fly
            half dequant_b[64]; // 8 rows x 8 cols
            for (uint r = 0; r < 8; ++r) {
                uint n_idx = col_tile + r;
                if (n_idx < N) {
                    device const block_q8_0& blk = B[n_idx * blocks_per_row + b];
                    float scale = float(blk.d);
                    for (uint c = 0; c < 8; ++c) {
                        dequant_b[r * 8 + c] = half(float(blk.qs[sub_k + c]) * scale);
                    }
                }
            }

            simdgroup_load(b_frag, dequant_b, 8);
            simdgroup_multiply_accumulate(accum, a_frag, b_frag, accum);
        }
    }

    // Store computed 8x8 tile back to output matrix C
    simdgroup_matrix<half, 8, 8> result;
    result = make_filled_simdgroup_matrix<half, 8, 8>(0.0);
    for (uint r = 0; r < 8; ++r) {
        for (uint c = 0; c < 8; ++c) {
            if (row_tile + r < M && col_tile + c < N) {
                C[(row_tile + r) * N + (col_tile + c)] = half(accum.thread_elements()[0]);
            }
        }
    }
}

// ==============================================================================
// 4. Parallel Argmax for Vocabulary Sampling
// ==============================================================================

// Finds token index with highest logit from vocabulary logits [152,064]
kernel void qwen_argmax(
    device uint*                 out_token    [[buffer(0)]],
    device const half*           logits       [[buffer(1)]],
    constant uint&               vocab_size   [[buffer(2)]], // 152064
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

    // Warp-level reduction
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
