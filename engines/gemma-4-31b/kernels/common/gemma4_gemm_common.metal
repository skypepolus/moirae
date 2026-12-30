#include <metal_stdlib>
using namespace metal;

kernel void gemma4_argmax(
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