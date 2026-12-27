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

/*
 * Whole-model forward pass. Every kernel works on a batch of tokens (a decode step is a batch of one)
 * held in float buffers of [token][channel]; only the recurrent update walks the tokens in order.
 * Reductions run over one threadgroup.
 */

inline float group_sum(float value, threadgroup float *scratch, uint lane, uint width) {
    value = simd_sum(value);
    if ((lane & 31) == 0) scratch[lane >> 5] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint group = 0; group < (width + 31) / 32; ++group) total += scratch[group];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float stable_sigmoid(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + exp(-value));
    const float exponential = exp(value);
    return exponential / (1.0f + exponential);
}

struct NormParams {
    uint hidden;
    uint tokens;
    uint input_offset;
    float epsilon;
};

struct FloatLoad {
    device const float *source;
    float get(uint index) const { return source[index]; }
};

struct HalfLoad {
    device const half *source;
    float get(uint index) const { return float(source[index]); }
};

template <typename Load>
inline void layer_norm_row(
    Load load, device const half *weight, device const half *bias, device float *output,
    constant NormParams &params, threadgroup float *scratch, uint lane, uint width
) {
    float sum = 0.0f;
    for (uint index = lane; index < params.hidden; index += width) sum += load.get(index);
    const float mean = group_sum(sum, scratch, lane, width) / float(params.hidden);
    float spread = 0.0f;
    for (uint index = lane; index < params.hidden; index += width) {
        const float difference = load.get(index) - mean;
        spread += difference * difference;
    }
    const float inverse = 1.0f /
        sqrt(group_sum(spread, scratch, lane, width) / float(params.hidden) + params.epsilon);
    for (uint index = lane; index < params.hidden; index += width) {
        output[index] = (load.get(index) - mean) * inverse * float(weight[index]) + float(bias[index]);
    }
}

kernel void rwkv7_layer_norm(
    device const float *input [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant NormParams &params [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float scratch[32];
    const ulong row = (ulong)token * params.hidden;
    FloatLoad load = {input + params.input_offset + row};
    layer_norm_row(load, weight, bias, output + row, params, scratch, lane, width);
}

/* The first norm of the model reads the embedding row of each token. */
kernel void rwkv7_embed_layer_norm(
    device const half *embedding [[buffer(0)]],
    device const half *weight [[buffer(1)]],
    device const half *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    device const uint *tokens [[buffer(4)]],
    constant NormParams &params [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    threadgroup float scratch[32];
    HalfLoad load = {embedding + (ulong)tokens[token] * params.hidden};
    layer_norm_row(load, weight, bias, output + (ulong)token * params.hidden, params, scratch, lane, width);
}

struct MixParams {
    uint hidden;
    uint tokens;
};

/*
 * Token shift: mixes each token with the one before it (the saved shift state for the first token) in
 * six ways, then keeps the last token as the next shift state.
 */
kernel void rwkv7_mix6(
    device const half *mix_r [[buffer(0)]],
    device const half *mix_w [[buffer(1)]],
    device const half *mix_k [[buffer(2)]],
    device const half *mix_v [[buffer(3)]],
    device const half *mix_a [[buffer(4)]],
    device const half *mix_g [[buffer(5)]],
    device const float *normalized [[buffer(6)]],
    constant MixParams &params [[buffer(7)]],
    device float *mixed [[buffer(8)]],
    device float *shift [[buffer(9)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= params.hidden) return;
    const float wr = float(mix_r[index]), ww = float(mix_w[index]), wk = float(mix_k[index]);
    const float wv = float(mix_v[index]), wa = float(mix_a[index]), wg = float(mix_g[index]);
    const ulong plane = (ulong)params.tokens * params.hidden;
    float previous = shift[index];
    for (uint token = 0; token < params.tokens; ++token) {
        const ulong at = (ulong)token * params.hidden + index;
        const float current = normalized[at];
        const float difference = previous - current;
        mixed[at] = current + difference * wr;
        mixed[plane + at] = current + difference * ww;
        mixed[2 * plane + at] = current + difference * wk;
        mixed[3 * plane + at] = current + difference * wv;
        mixed[4 * plane + at] = current + difference * wa;
        mixed[5 * plane + at] = current + difference * wg;
        previous = current;
    }
    shift[index] = previous;
}

kernel void rwkv7_mix1(
    device const half *mix [[buffer(0)]],
    device const float *normalized [[buffer(6)]],
    constant MixParams &params [[buffer(7)]],
    device float *mixed [[buffer(8)]],
    device float *shift [[buffer(9)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= params.hidden) return;
    const float weight = float(mix[index]);
    float previous = shift[index];
    for (uint token = 0; token < params.tokens; ++token) {
        const ulong at = (ulong)token * params.hidden + index;
        const float current = normalized[at];
        mixed[at] = current + (previous - current) * weight;
        previous = current;
    }
    shift[index] = previous;
}

struct GemvParams {
    uint rows;
    uint columns;
    uint tokens;
    uint input_stride;
    uint output_stride;
    uint epilogue; /* 0 none, 1 ReLU squared, 2 tanh, 3 sigmoid */
    uint add;      /* add the same element of buffer 3 */
};

inline float epilogue_of(float value, uint kind) {
    if (kind == 1) {
        const float positive = max(value, 0.0f);
        return positive * positive;
    }
    /* tanh saturates long before 20; fast-math tanh turns larger inputs into NaN. */
    if (kind == 2) return tanh(clamp(value, -20.0f, 20.0f));
    if (kind == 3) return stable_sigmoid(value);
    return value;
}

/*
 * outputs[token][row] = weights[row] . inputs[token], one simdgroup per row; eight rows per
 * threadgroup. A lane reads eight consecutive weights at a time.
 */
template <uint TOKENS>
kernel void gemv_f16(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 8 + simdgroup;
    if (row >= params.rows) return;
    device const half4 *weight4 = (device const half4 *)(weights + (ulong)row * params.columns);
    const uint quads = params.columns / 4;
    float sum[TOKENS];
    for (uint token = 0; token < TOKENS; ++token) sum[token] = 0.0f;
    for (uint quad = lane * 2; quad < quads; quad += 64) {
        const float4 first = float4(weight4[quad]);
        const float4 second = float4(weight4[quad + 1]);
        for (uint token = 0; token < TOKENS; ++token) {
            if (TOKENS > 1 && token >= params.tokens) break;
            device const float4 *source =
                (device const float4 *)(input + (ulong)token * params.input_stride);
            sum[token] += dot(first, source[quad]) + dot(second, source[quad + 1]);
        }
    }
    for (uint token = 0; token < TOKENS; ++token) {
        if (TOKENS > 1 && token >= params.tokens) break;
        const float total = simd_sum(sum[token]);
        if (lane == 0) {
            const ulong at = (ulong)token * params.output_stride + row;
            float value = epilogue_of(total, params.epilogue);
            if (params.add) value += added[at];
            output[at] = value;
        }
    }
}

template [[host_name("rwkv7_gemv_f16_t1")]] kernel decltype(gemv_f16<1>) gemv_f16<1>;
template [[host_name("rwkv7_gemv_f16_t16")]] kernel decltype(gemv_f16<16>) gemv_f16<16>;

/*
 * The same product for a batch of tokens, where reading the inputs would cost more than reading the
 * weights: a simdgroup owns ROWS rows, so each input it loads serves all of them. Four simdgroups
 * per threadgroup.
 */
template <uint TOKENS, uint ROWS>
kernel void gemv_f16_blocked(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint first_row = (group * 4 + simdgroup) * ROWS;
    if (first_row >= params.rows) return;
    const uint quads = params.columns / 4;
    float sum[ROWS][TOKENS];
    for (uint row = 0; row < ROWS; ++row)
        for (uint token = 0; token < TOKENS; ++token) sum[row][token] = 0.0f;
    for (uint quad = lane * 2; quad < quads; quad += 64) {
        float4 first[ROWS], second[ROWS];
        for (uint row = 0; row < ROWS; ++row) {
            const uint at = min(first_row + row, params.rows - 1);
            device const half4 *weight4 = (device const half4 *)(weights + (ulong)at * params.columns);
            first[row] = float4(weight4[quad]);
            second[row] = float4(weight4[quad + 1]);
        }
        for (uint token = 0; token < TOKENS; ++token) {
            if (token >= params.tokens) break;
            device const float4 *source =
                (device const float4 *)(input + (ulong)token * params.input_stride);
            const float4 input_first = source[quad], input_second = source[quad + 1];
            for (uint row = 0; row < ROWS; ++row)
                sum[row][token] += dot(first[row], input_first) + dot(second[row], input_second);
        }
    }
    for (uint token = 0; token < TOKENS; ++token) {
        if (token >= params.tokens) break;
        for (uint row = 0; row < ROWS; ++row) {
            const float total = simd_sum(sum[row][token]);
            if (lane == 0 && first_row + row < params.rows) {
                const ulong at = (ulong)token * params.output_stride + first_row + row;
                float value = epilogue_of(total, params.epilogue);
                if (params.add) value += added[at];
                output[at] = value;
            }
        }
    }
}

template [[host_name("rwkv7_gemv_f16_b16")]] kernel decltype(gemv_f16_blocked<16, 4>) gemv_f16_blocked<16, 4>;

/*
 * The same batch product on the matrix units. A threadgroup of two simdgroups owns 16 rows. It stages
 * 64 columns of those weights and of the 16 tokens' inputs in threadgroup memory with contiguous
 * reads, and each simdgroup multiplies its 8 rows by them in 8x8 tiles, so every weight is read once
 * for the batch. Rows must be a multiple of 8 and columns of 64.
 */
kernel void rwkv7_gemm_f16(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half weight_tile[16][64];
    threadgroup float input_tile[16][64];
    threadgroup float result_tile[2][2][64];
    const uint linear = simdgroup * 32 + lane;
    const uint row_base = group * 16;
    const uint load_line = linear / 4, load_part = (linear % 4) * 16;
    device const half4 *weight_source = (device const half4 *)(
        weights + (ulong)min(row_base + load_line, params.rows - 1) * params.columns + load_part);
    device const float4 *input_source = (device const float4 *)(
        input + (ulong)load_line * params.input_stride + load_part);
    simdgroup_float8x8 first = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 second = simdgroup_float8x8(0.0f);
    for (uint column = 0; column < params.columns; column += 64) {
        threadgroup half4 *weight_target = (threadgroup half4 *)&weight_tile[load_line][load_part];
        threadgroup float4 *input_target = (threadgroup float4 *)&input_tile[load_line][load_part];
        for (uint part = 0; part < 4; ++part) {
            weight_target[part] = weight_source[column / 4 + part];
            input_target[part] = input_source[column / 4 + part];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0; step < 64; step += 8) {
            simdgroup_half8x8 tile;
            simdgroup_float8x8 first_inputs, second_inputs;
            simdgroup_load(tile, &weight_tile[simdgroup * 8][step], 64);
            simdgroup_load(first_inputs, &input_tile[0][step], 64, ulong2(0, 0), true);
            simdgroup_load(second_inputs, &input_tile[8][step], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(first, tile, first_inputs, first);
            simdgroup_multiply_accumulate(second, tile, second_inputs, second);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row0 = row_base + simdgroup * 8;
    if (row0 >= params.rows) return;
    simdgroup_store(first, &result_tile[simdgroup][0][0], 8);
    simdgroup_store(second, &result_tile[simdgroup][1][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    /* result_tile[half][row][token]; a lane takes consecutive rows of one token. */
    for (uint half_index = 0; half_index < 2; ++half_index) {
        for (uint item = lane; item < 64; item += 32) {
            const uint token = half_index * 8 + item / 8;
            if (token >= params.tokens) continue;
            const ulong at = (ulong)token * params.output_stride + row0 + item % 8;
            float value = epilogue_of(result_tile[simdgroup][half_index][(item % 8) * 8 + item / 8], params.epilogue);
            if (params.add) value += added[at];
            output[at] = value;
        }
    }
}

/* Q8_0 weights: 32 int8 values behind a half scale, 34 bytes per block. */
template <uint TOKENS>
kernel void gemv_q8(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 8 + simdgroup;
    if (row >= params.rows) return;
    const uint blocks = params.columns / 32;
    float sum[TOKENS];
    for (uint token = 0; token < TOKENS; ++token) sum[token] = 0.0f;
    for (uint block = lane; block < blocks; block += 32) {
        device const uchar *start = weights + ((ulong)row * blocks + block) * 34;
        const float scale = float(*(device const half *)start);
        device const char *quantized = (device const char *)(start + 2);
        for (uint token = 0; token < TOKENS; ++token) {
            if (TOKENS > 1 && token >= params.tokens) break;
            device const float *source = input + (ulong)token * params.input_stride + block * 32;
            float partial = 0.0f;
            for (uint item = 0; item < 32; ++item) partial += float(quantized[item]) * source[item];
            sum[token] += scale * partial;
        }
    }
    for (uint token = 0; token < TOKENS; ++token) {
        if (TOKENS > 1 && token >= params.tokens) break;
        const float total = simd_sum(sum[token]);
        if (lane == 0) {
            const ulong at = (ulong)token * params.output_stride + row;
            float value = epilogue_of(total, params.epilogue);
            if (params.add) value += added[at];
            output[at] = value;
        }
    }
}

template [[host_name("rwkv7_gemv_q8_t1")]] kernel decltype(gemv_q8<1>) gemv_q8<1>;
template [[host_name("rwkv7_gemv_q8_t16")]] kernel decltype(gemv_q8<16>) gemv_q8<16>;

/*
 * Q8_0 on the matrix units, staged like rwkv7_gemm_f16. The weights are dequantized into a float
 * tile (a half scale times an int8 is exact in float), so the products match the single-token kernel.
 * Rows must be a multiple of 8 and columns of 64, so a chunk is two whole blocks.
 */
kernel void rwkv7_gemm_q8(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float weight_tile[16][64];
    threadgroup float input_tile[16][64];
    threadgroup float result_tile[2][2][64];
    const uint linear = simdgroup * 32 + lane;
    const uint row_base = group * 16;
    const uint load_line = linear / 4, load_part = (linear % 4) * 16;
    const uint blocks = params.columns / 32;
    device const uchar *row_start = weights +
        (ulong)min(row_base + load_line, params.rows - 1) * blocks * 34;
    device const float4 *input_source = (device const float4 *)(
        input + (ulong)load_line * params.input_stride + load_part);
    simdgroup_float8x8 first = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 second = simdgroup_float8x8(0.0f);
    for (uint column = 0; column < params.columns; column += 64) {
        device const uchar *block = row_start + (ulong)(column / 32 + load_part / 32) * 34;
        const float scale = float(*(device const half *)block);
        device const char *quantized = (device const char *)(block + 2) + (load_part % 32);
        threadgroup float *weight_target = &weight_tile[load_line][load_part];
        for (uint item = 0; item < 16; ++item) weight_target[item] = scale * float(quantized[item]);
        threadgroup float4 *input_target = (threadgroup float4 *)&input_tile[load_line][load_part];
        for (uint part = 0; part < 4; ++part) input_target[part] = input_source[column / 4 + part];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0; step < 64; step += 8) {
            simdgroup_float8x8 tile, first_inputs, second_inputs;
            simdgroup_load(tile, &weight_tile[simdgroup * 8][step], 64);
            simdgroup_load(first_inputs, &input_tile[0][step], 64, ulong2(0, 0), true);
            simdgroup_load(second_inputs, &input_tile[8][step], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(first, tile, first_inputs, first);
            simdgroup_multiply_accumulate(second, tile, second_inputs, second);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row0 = row_base + simdgroup * 8;
    if (row0 >= params.rows) return;
    simdgroup_store(first, &result_tile[simdgroup][0][0], 8);
    simdgroup_store(second, &result_tile[simdgroup][1][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_index = 0; half_index < 2; ++half_index) {
        for (uint item = lane; item < 64; item += 32) {
            const uint token = half_index * 8 + item / 8;
            if (token >= params.tokens) continue;
            const ulong at = (ulong)token * params.output_stride + row0 + item % 8;
            float value = epilogue_of(result_tile[simdgroup][half_index][(item % 8) * 8 + item / 8], params.epilogue);
            if (params.add) value += added[at];
            output[at] = value;
        }
    }
}

/*
 * The low-rank matrices are stored [input][output]. A lane owns one output; the eight simdgroups
 * share the inputs between them and add their sums at the end.
 */
template <uint TOKENS>
kernel void gemv_transposed(
    device const half *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *added [[buffer(3)]],
    constant GemvParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 32 + lane;
    const bool active = row < params.rows;
    float sum[TOKENS];
    for (uint token = 0; token < TOKENS; ++token) sum[token] = 0.0f;
    for (uint column = simdgroup; column < params.columns; column += 8) {
        const float weight = active ? float(weights[(ulong)column * params.rows + row]) : 0.0f;
        for (uint token = 0; token < TOKENS; ++token) {
            if (TOKENS > 1 && token >= params.tokens) break;
            sum[token] += weight * input[(ulong)token * params.input_stride + column];
        }
    }
    threadgroup float partial[8][32][TOKENS];
    for (uint token = 0; token < TOKENS; ++token) partial[simdgroup][lane][token] = sum[token];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0 || !active) return;
    for (uint token = 0; token < TOKENS; ++token) {
        if (TOKENS > 1 && token >= params.tokens) break;
        float total = 0.0f;
        for (uint other = 0; other < 8; ++other) total += partial[other][lane][token];
        const ulong at = (ulong)token * params.output_stride + row;
        float value = epilogue_of(total, params.epilogue);
        if (params.add) value += added[at];
        output[at] = value;
    }
}

template [[host_name("rwkv7_gemv_tr_t1")]] kernel decltype(gemv_transposed<1>) gemv_transposed<1>;
template [[host_name("rwkv7_gemv_tr_t16")]] kernel decltype(gemv_transposed<16>) gemv_transposed<16>;

struct PrepParams {
    uint hidden;
    uint head_size;
    uint tokens;
    uint value_mix; /* layers after the first mix in the first layer's value */
};

/* The elementwise part of the time mix, one threadgroup per (head, token). */
kernel void rwkv7_prepare(
    device float *decay [[buffer(0)]],
    device float *gate_a [[buffer(1)]],
    device const float *value_gate [[buffer(2)]],
    device float *value [[buffer(3)]],
    device float *key [[buffer(4)]],
    device float *normalized_key [[buffer(5)]],
    device float *first_value [[buffer(6)]],
    constant PrepParams &params [[buffer(7)]],
    device const half *w0 [[buffer(8)]],
    device const half *a0 [[buffer(9)]],
    device const half *v0 [[buffer(10)]],
    device const half *k_k [[buffer(11)]],
    device const half *k_a [[buffer(12)]],
    uint2 position [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float scratch[32];
    const uint channel = position.x * params.head_size + lane;
    const ulong at = (ulong)position.y * params.hidden + channel;
    decay[at] = exp(-0.606531f * stable_sigmoid(decay[at] + float(w0[channel])));
    const float gate = stable_sigmoid(float(a0[channel]) + gate_a[at]);
    gate_a[at] = gate;
    if (params.value_mix) {
        const float mix = stable_sigmoid(float(v0[channel]) + value_gate[at]);
        value[at] += (first_value[at] - value[at]) * mix;
    } else {
        first_value[at] = value[at];
    }
    const float scaled = key[at] * float(k_k[channel]);
    const float norm = max(sqrt(group_sum(scaled * scaled, scratch, lane, params.head_size)), 1.0e-12f);
    normalized_key[at] = scaled / norm;
    key[at] *= 1.0f + (gate - 1.0f) * float(k_a[channel]);
}

struct WkvBatchParams {
    uint hidden;
    uint head_size;
    uint tokens;
};

/*
 * The recurrent update for a batch of tokens. One threadgroup owns one row of one head's state matrix,
 * a thread owns a cell of it, and the row stays in registers across the tokens.
 */
kernel void rwkv7_wkv_batch(
    device float *state [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *normalized_key [[buffer(2)]],
    device const float *gate_a [[buffer(3)]],
    device const float *value [[buffer(4)]],
    device const float *key [[buffer(5)]],
    device const float *receptance [[buffer(6)]],
    constant WkvBatchParams &params [[buffer(7)]],
    device float *output [[buffer(8)]],
    uint row_of_head [[threadgroup_position_in_grid]],
    uint column [[thread_index_in_threadgroup]]
) {
    threadgroup float scratch[32];
    const uint head = row_of_head / params.head_size;
    const uint row = row_of_head % params.head_size;
    const ulong cell = (ulong)row_of_head * params.head_size + column;
    float cell_value = state[cell];
    for (uint token = 0; token < params.tokens; ++token) {
        const ulong base = (ulong)token * params.hidden + head * params.head_size;
        const float key_unit = normalized_key[base + column];
        const float anti = group_sum(-cell_value * key_unit, scratch, column, params.head_size);
        cell_value = cell_value * decay[base + column] + anti * (key_unit * gate_a[base + column]) +
                     value[base + row] * key[base + column];
        const float projected =
            group_sum(cell_value * receptance[base + column], scratch, column, params.head_size);
        if (column == 0) output[base + row] = projected;
    }
    state[cell] = cell_value;
}

struct GateParams {
    uint hidden;
    uint head_size;
    float epsilon;
};

/* Group norm of the recurrent output, the bonus term and the output gate. */
kernel void rwkv7_gate_output(
    device const float *recurrent [[buffer(0)]],
    device const float *receptance [[buffer(1)]],
    device const float *key [[buffer(2)]],
    device const float *value [[buffer(3)]],
    device const float *gate [[buffer(4)]],
    device const half *norm_weight [[buffer(5)]],
    device const half *norm_bias [[buffer(6)]],
    constant GateParams &params [[buffer(7)]],
    device const half *bonus [[buffer(8)]],
    device float *output [[buffer(9)]],
    uint2 position [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float scratch[32];
    const uint channel = position.x * params.head_size + lane;
    const ulong at = (ulong)position.y * params.hidden + channel;
    const float y = recurrent[at];
    const float mean = group_sum(y, scratch, lane, params.head_size) / float(params.head_size);
    const float difference = y - mean;
    const float variance =
        group_sum(difference * difference, scratch, lane, params.head_size) / float(params.head_size);
    const float scale = 1.0f / sqrt(variance + params.epsilon * float(params.head_size));
    const float normalized =
        difference * scale * float(norm_weight[channel]) + float(norm_bias[channel]);
    const float bonus_sum =
        group_sum(receptance[at] * key[at] * float(bonus[channel]), scratch, lane, params.head_size);
    output[at] = (normalized + bonus_sum * value[at]) * gate[at];
}
