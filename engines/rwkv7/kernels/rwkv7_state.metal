#include <metal_stdlib>
using namespace metal;

struct Rwkv7StateParams {
    uint heads;
    uint head_size;
};

struct Rwkv7ProjectionParams {
    uint rows;
    uint columns;
    uint square_relu_input;
};

inline float projection_input(float value, uint square_relu_input) {
    if (!square_relu_input) return value;
    const float positive = max(value, 0.0f);
    return positive * positive;
}

kernel void rwkv7_fp16_gemv(
    device const half *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Rwkv7StateParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    if (row >= params.heads) {
        return;
    }
    float sum = 0.0f;
    const ulong row_offset = (ulong)row * params.head_size;
    for (uint column = lane; column < params.head_size; column += width) {
        sum += float(weights[row_offset + column]) * float(input[column]);
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) {
        partial[lane >> 5] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float total = 0.0f;
        for (uint group = 0; group < (width + 31) / 32; ++group) {
            total += partial[group];
        }
        output[row] = total;
    }
}

kernel void rwkv7_fp16_weights_float_gemv(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Rwkv7ProjectionParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    if (row >= params.rows) {
        return;
    }
    float sum = 0.0f;
    const ulong row_offset = (ulong)row * params.columns;
    for (uint column = lane; column < params.columns; column += width) {
        sum += float(weights[row_offset + column]) *
               projection_input(input[column], params.square_relu_input);
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) {
        partial[lane >> 5] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float total = 0.0f;
        for (uint group = 0; group < (width + 31) / 32; ++group) {
            total += partial[group];
        }
        output[row] = total;
    }
}

kernel void rwkv7_fp16_transposed_float_gemv(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Rwkv7ProjectionParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    if (row >= params.rows) return;
    float sum = 0.0f;
    for (uint column = lane; column < params.columns; column += width) {
        sum += float(weights[(ulong)column * params.rows + row]) *
               input[column];
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float total = 0.0f;
        for (uint group = 0; group < (width + 31) / 32; ++group)
            total += partial[group];
        output[row] = total;
    }
}

kernel void rwkv7_q8_gemv(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Rwkv7ProjectionParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    if (row >= params.rows) {
        return;
    }
    const uint groups = params.columns / 32;
    float sum = 0.0f;
    for (uint group = lane; group < groups; group += width) {
        device const uchar *block =
            weights + ((ulong)row * groups + group) * 34;
        float scale = float(*(device const half *)block);
        device const char *quantized = (device const char *)(block + 2);
        uint offset = group * 32;
        for (uint index = 0; index < 32; ++index) {
            sum += scale * float(quantized[index]) *
                   projection_input(input[offset + index],
                                    params.square_relu_input);
        }
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) {
        partial[lane >> 5] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float total = 0.0f;
        for (uint group = 0; group < (width + 31) / 32; ++group)
            total += partial[group];
        output[row] = total;
    }
}

kernel void rwkv7_wkv_update(
    device const float *state [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *normalized_key [[buffer(2)]],
    device const float *gate_a [[buffer(3)]],
    device const float *value [[buffer(4)]],
    device const float *key [[buffer(5)]],
    device float *next_state [[buffer(6)]],
    constant Rwkv7StateParams &params [[buffer(7)]],
    uint3 position [[thread_position_in_grid]]
) {
    const uint column = position.x;
    const uint row = position.y;
    const uint head = position.z;
    if (head >= params.heads || row >= params.head_size ||
        column >= params.head_size) {
        return;
    }

    const ulong head_offset =
        (ulong)head * params.head_size * params.head_size;
    const uint vector_offset = head * params.head_size;
    const ulong cell = head_offset + (ulong)row * params.head_size + column;
    const float update_gate = normalized_key[vector_offset + column] *
                              gate_a[vector_offset + column];
    float anti_update = 0.0f;
    for (uint k = 0; k < params.head_size; ++k) {
        const float source = state[head_offset +
                                   (ulong)row * params.head_size + k];
        anti_update += source * (-normalized_key[vector_offset + k]) *
                       update_gate;
    }
    next_state[cell] =
        state[cell] * decay[vector_offset + column] +
        anti_update +
        value[vector_offset + row] * key[vector_offset + column];
}
