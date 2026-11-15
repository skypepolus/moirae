#include "q4_k_m/qwen_gemm.metal"

kernel void qwen_gemm_q4_k_m_batched_metal4_k64(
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
    constexpr uint K_TILE = 64;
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
            if (output_base + row < N) {
                shared_weights[row * K_TILE + k] =
                    qwen_q4_k_weight(W, type, output_base + row, K,
                                     block_index, group + k / 32, k % 32);
            } else {
                shared_weights[row * K_TILE + k] = 0.0h;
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
