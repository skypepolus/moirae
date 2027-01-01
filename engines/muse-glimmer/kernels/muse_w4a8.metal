/*
 * Muse W4A8: INT8 activations on the INT4 weights, as Meta's Metal engine runs Muse Glimmer.
 *
 * Muse's Q4_K weights are Meta's INT4 weights: a 256-weight block has one scale and one minimum, so that
 * w = d q - dmin m with q in 0..15 (muse_w4a8_check). The input of every linear layer is quantized to INT8
 * with one scale a token, and the products are taken on the codes:
 *
 *   scale = half(max(amax * (1 / 127), 2^-24))    amax: the largest magnitude of the token's row
 *   code  = clamp(rint(x / scale), -127, 127)     IEEE division, ties to even
 *   y[r]  = half(scale * sum over blocks g of (d[r][g] sum_k code[k] q[r][k] - dmin[r][g] m[r][g] sum_k code[k]))
 *
 * A prompt takes the sums of a block in integers on the Metal 4 tensor product and folds them into FP32
 * with the block's two factors. A single token multiplies the codes by the weights d q - dmin m in FP32
 * (muse_w4a8_gemv). The two agree to the rounding of an FP32 sum.
 *
 * Against Meta's engine: the activations between layers are FP16 here and BF16 there, so Meta's
 * correction of the scale for the BF16 rounding of code * scale has no counterpart; projections that
 * share an input are separate products on the same codes, not one fused product; and a single token's
 * weights are not rounded to FP16.
 */
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "muse_w4a8.h"
using namespace metal;
using namespace mpp::tensor_ops;

struct MuseW4A8Matrix {
    uint outputs;
    uint width;
};

struct MuseW4A8Product {
    uint tokens;
    uint outputs;
    uint width;
};

/* The quantizers and the fold are defined to the bit: no reciprocal for the division, no reassociation. */
#pragma METAL fp math_mode(safe)

/* The largest magnitude of eight values as FP16 bits, where a NaN sorts above infinity and infinity above
 * every number: a float maximum can lose a NaN. */
static inline uint w4a8_magnitude(device const half *at) {
    const ushort4 a = as_type<ushort4>(half4(*(device const packed_half4 *)at)) & ushort(0x7fff);
    const ushort4 b = as_type<ushort4>(half4(*(device const packed_half4 *)(at + 4))) & ushort(0x7fff);
    const ushort4 m = max(a, b);
    return uint(max(max(m.x, m.y), max(m.z, m.w)));
}

/* A token's scale, or NaN where the row holds an infinity or a NaN. The 32 SIMD groups of the token's
 * threadgroup take its blocks in turn and a lane eight values of a block. */
static inline float w4a8_scale(device const half *row, uint blocks, uint simd, uint lane,
                               threadgroup uint *maxima) {
    uint largest = 0;
    for (uint block = simd; block < blocks; block += 32)
        largest = max(largest, w4a8_magnitude(row + block * MUSE_W4A8_BLOCK + lane * 8));
    largest = simd_max(largest);
    if (lane == 0) maxima[simd] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    largest = simd_max(maxima[lane]);
    if (largest > 0x7bffu) return as_type<float>(0x7fc00000u);
    const float amax = float(as_type<half>(ushort(largest)));
    return float(half(max(amax * (1.0f / 127.0f), 0x1p-24f)));
}

static inline int4 w4a8_codes(device const half *at, float scale) {
    return int4(clamp(rint(float4(*(device const packed_half4 *)at) / scale), -127.0f, 127.0f));
}

/* A prompt: INT8 codes [token][width], their sums over each block [token][width / 256] and the scales.
 * One threadgroup of 1,024 threads a token. */
kernel void muse_w4a8_quantize(
    device char *codes [[buffer(0)]], device short *sums [[buffer(1)]], device float *scales [[buffer(2)]],
    device const half *x [[buffer(3)]], constant uint &width [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint maxima[32];
    const uint blocks = width / MUSE_W4A8_BLOCK;
    device const half *row = x + (ulong)token * width;
    const float scale = w4a8_scale(row, blocks, simd, lane, maxima);
    const bool valid = !isnan(scale);
    if (simd == 0 && lane == 0) scales[token] = scale;
    for (uint block = simd; block < blocks; block += 32) {
        const uint first = block * MUSE_W4A8_BLOCK + lane * 8;
        int4 a = 0, b = 0;
        if (valid) {
            a = w4a8_codes(row + first, scale);
            b = w4a8_codes(row + first + 4, scale);
        }
        const int sum = simd_sum(a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
        if (lane == 0) sums[(ulong)token * blocks + block] = short(sum);
        device char *out = codes + (ulong)token * width + first;
        *(device packed_char4 *)out = char4(a);
        *(device packed_char4 *)(out + 4) = char4(b);
    }
}

/* One token: the codes as FP16, which holds them exactly, and the scale. One threadgroup of 1,024. */
kernel void muse_w4a8_quantize_one(
    device half *codes [[buffer(0)]], device float *scale_out [[buffer(1)]], device const half *x [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint maxima[32];
    const uint blocks = width / MUSE_W4A8_BLOCK;
    const float scale = w4a8_scale(x, blocks, simd, lane, maxima);
    const bool valid = !isnan(scale);
    if (simd == 0 && lane == 0) scale_out[0] = scale;
    for (uint block = simd; block < blocks; block += 32) {
        const uint first = block * MUSE_W4A8_BLOCK + lane * 8;
        int4 a = 0, b = 0;
        if (valid) {
            a = w4a8_codes(x + first, scale);
            b = w4a8_codes(x + first + 4, scale);
        }
        *(device packed_half4 *)(codes + first) = half4(a);
        *(device packed_half4 *)(codes + first + 4) = half4(b);
    }
}

/* Q4_K rows to what the product reads: the codes as signed nibbles q - 8 in the order of the weights,
 * width / 2 bytes a row, and for every block two planes of factors over the rows, d and 8 d - dmin m:
 *   d sum_k code q - dmin m sum_k code  =  d sum_k code (q - 8) + (8 d - dmin m) sum_k code.
 * Q4_K holds 64 weights in 32 bytes, the first 32 in the low nibbles. One thread takes 32 bytes. */
kernel void muse_w4a8_repack(
    device uchar *nibbles [[buffer(0)]], device float *table [[buffer(1)]],
    device const uchar *weights [[buffer(2)]], constant MuseW4A8Matrix &p [[buffer(3)]],
    uint chunk [[thread_position_in_grid]]) {
    const uint blocks = p.width / MUSE_W4A8_BLOCK, index = chunk / 4, part = chunk % 4;
    if (index >= p.outputs * blocks) return;
    device const uchar *block = weights + (ulong)index * MUSE_W4A8_BLOCK_BYTES;
    device const packed_uint4 *source = (device const packed_uint4 *)(block + 16 + part * 32);
    device packed_ushort4 *out = (device packed_ushort4 *)(nibbles + (ulong)index * 128 + part * 32);
    #pragma clang loop unroll(full)
    for (uint half_chunk = 0; half_chunk < 2; half_chunk++) {
        const uint4 words = uint4(source[half_chunk]);
        /* Bytes 0 and 2 of a word then hold the nibbles of its bytes 0, 1 and 2, 3. */
        const uint4 low = words & 0x0f0f0f0fu, high = (words >> 4) & 0x0f0f0f0fu;
        const uint4 first = low | (low >> 4), second = high | (high >> 4);
        out[half_chunk] = ushort4(((first & 0xffu) | ((first >> 8) & 0xff00u)) ^ 0x8888u);
        out[2 + half_chunk] = ushort4(((second & 0xffu) | ((second >> 8) & 0xff00u)) ^ 0x8888u);
    }
    if (part == 0) {
        const uint row = index / blocks, g = index % blocks;
        const float d = float(*(device const half *)block);
        const float offset = float(*(device const half *)(block + 2)) * float(block[8] & 63);
        table[(ulong)(2 * g) * p.outputs + row] = d;
        table[(ulong)(2 * g + 1) * p.outputs + row] = 8.0f * d - offset;
    }
}

/* C = codes W^T for a prompt. A threadgroup takes a tile of tokens by outputs and one block of K at a
 * time; the thread that owns an element of the integer product folds it into FP32 with the block's
 * factors. Threads own runs of four consecutive rows of one token (muse_w4a8_layout), so a run folds as
 * a vector. The codes and sums of whole tiles are read: rows past `tokens` must exist and are not written. */
typedef tensor<device int4b_format, extents<int32_t, MUSE_W4A8_BLOCK, MUSE_W4A8_OUTPUT_TILE>, tensor_inline>
    W4A8WeightTile;
typedef tensor<device int8_t, extents<int32_t, MUSE_W4A8_BLOCK, MUSE_W4A8_TOKEN_TILE>, tensor_inline>
    W4A8CodeTile;
typedef matmul2d<matmul2d_descriptor(MUSE_W4A8_TOKEN_TILE, MUSE_W4A8_OUTPUT_TILE, MUSE_W4A8_BLOCK, false, true,
                                     true, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<MUSE_W4A8_SIMDS>> W4A8Multiply;

kernel void muse_w4a8_product(
    device half *C [[buffer(0)]], device int8_t *codes [[buffer(1)]], device uchar *nibbles [[buffer(2)]],
    device const float *table [[buffer(3)]], device const short *sums [[buffer(4)]],
    device const float *scales [[buffer(5)]], constant MuseW4A8Product &p [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr uint RUNS = MUSE_W4A8_OWNED / 4;
    const uint token_base = tile.x * MUSE_W4A8_TOKEN_TILE, output_base = tile.y * MUSE_W4A8_OUTPUT_TILE;
    const uint blocks = p.width / MUSE_W4A8_BLOCK;
    device uchar *weights = nibbles + (ulong)output_base * (p.width / 2);
    device int8_t *activations = codes + (ulong)token_base * p.width;
    W4A8Multiply multiply;
    auto dot = multiply.get_destination_cooperative_tensor<W4A8CodeTile, W4A8WeightTile, int>();
    float4 acc[RUNS];
    uint rows[RUNS], tokens[RUNS];
    #pragma clang loop unroll(full)
    for (uint16_t run = 0; run < RUNS; run++) {
        auto index = dot.get_multidimensional_index(run * 4);
        rows[run] = output_base + uint(index[0]);
        tokens[run] = token_base + uint(index[1]);
        acc[run] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MUSE_W4A8_OWNED; i++) dot[i] = 0;

    for (uint block = 0; block < blocks; block++) {
        W4A8WeightTile w(weights + block * 128, extents<int32_t, MUSE_W4A8_BLOCK, MUSE_W4A8_OUTPUT_TILE>(),
                         array<int, 2>({1, int(p.width)}));
        W4A8CodeTile a(activations + block * MUSE_W4A8_BLOCK,
                       extents<int32_t, MUSE_W4A8_BLOCK, MUSE_W4A8_TOKEN_TILE>(), array<int, 2>({1, int(p.width)}));
        multiply.run(a, w, dot);
        device const float *scale_plane = table + (ulong)(2 * block) * p.outputs;
        device const float *offset_plane = scale_plane + p.outputs;
        #pragma clang loop unroll(full)
        for (uint16_t run = 0; run < RUNS; run++) {
            const float4 d = *(device const packed_float4 *)(scale_plane + rows[run]);
            const float4 e = *(device const packed_float4 *)(offset_plane + rows[run]);
            const float plain = float(sums[(ulong)tokens[run] * blocks + block]);
            const int4 coded = int4(dot[run * 4], dot[run * 4 + 1], dot[run * 4 + 2], dot[run * 4 + 3]);
            acc[run] = fma(e, float4(plain), fma(d, float4(coded), acc[run]));
            #pragma clang loop unroll(full)
            for (uint16_t i = run * 4; i < run * 4 + 4; i++) dot[i] = 0;
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t run = 0; run < RUNS; run++) {
        if (tokens[run] < p.tokens)
            *(device packed_half4 *)(C + (ulong)tokens[run] * p.outputs + rows[run]) =
                half4(scales[tokens[run]] * acc[run]);
    }
}

#pragma METAL fp math_mode(fast)

/* One token: y = half(scale * W codes) with the weights d q - dmin m in FP32, not rounded to FP16 as the
 * ordinary matrix-vector kernel has them. Its shape is that kernel's: a SIMD group takes a row, half of
 * its lanes the even blocks and half the odd ones, and a lane sixteen weights of a block, eight bytes
 * that hold weights k .. k + 7 in their low nibbles and k + 32 .. k + 39 in their high ones. */
kernel void muse_w4a8_gemv(
    device half *y [[buffer(0)]], device const half *codes [[buffer(1)]], device const float *scale [[buffer(2)]],
    device const uchar *weights [[buffer(3)]], constant MuseW4A8Matrix &p [[buffer(4)]],
    uint threadgroup_row [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = threadgroup_row * 4 + simd;
    if (row >= p.outputs) return;
    const uint blocks = p.width / MUSE_W4A8_BLOCK;
    device const uchar *row_weights = weights + (ulong)row * blocks * MUSE_W4A8_BLOCK_BYTES;
    const uint lane16 = lane % 16, chunk = lane16 / 4, element = (lane16 % 4) * 8;
    float lane_sum = 0.0f;
    for (uint block = lane / 16; block < blocks; block += 2) {
        device const uchar *current = row_weights + block * MUSE_W4A8_BLOCK_BYTES;
        const float2 d_dmin = float2(*(device const packed_half2 *)current);
        const float offset = d_dmin.y * float(current[8] & 63);
        device const uchar *packed = current + 16 + chunk * 32 + element;
        const uint4 packed0 = uint4(*(device const packed_uchar4 *)packed);
        const uint4 packed1 = uint4(*(device const packed_uchar4 *)(packed + 4));
        device const half *x = codes + block * MUSE_W4A8_BLOCK + chunk * 64 + element;
        lane_sum +=
            dot(d_dmin.x * float4(packed0 & 15u) - offset, float4(*(device const packed_half4 *)x)) +
            dot(d_dmin.x * float4(packed1 & 15u) - offset, float4(*(device const packed_half4 *)(x + 4))) +
            dot(d_dmin.x * float4(packed0 >> 4u) - offset, float4(*(device const packed_half4 *)(x + 32))) +
            dot(d_dmin.x * float4(packed1 >> 4u) - offset, float4(*(device const packed_half4 *)(x + 36)));
    }
    const float result = simd_sum(lane_sum);
    if (lane == 0) y[row] = half(result * scale[0]);
}

/* For each thread of one threadgroup, row << 16 | token of every element of the product it owns, or
 * UINT_MAX: the layout of a cooperative tensor is the implementation's. */
kernel void muse_w4a8_layout(device uint *layout [[buffer(0)]], ushort tid [[thread_index_in_threadgroup]]) {
    W4A8Multiply multiply;
    auto dot = multiply.get_destination_cooperative_tensor<W4A8CodeTile, W4A8WeightTile, int>();
    for (uint16_t i = 0; i < MUSE_W4A8_OWNED; i++) {
        uint at = UINT_MAX;
        if (dot.get_capacity() == MUSE_W4A8_OWNED && dot.is_valid_element(i)) {
            auto index = dot.get_multidimensional_index(i);
            at = uint(index[0]) << 16 | uint(index[1]);
        }
        layout[tid * MUSE_W4A8_OWNED + i] = at;
    }
}

/* Counts the Q4_K blocks that are not one scale and one minimum: eight sub-block scales of 1 and eight
 * equal minima in the twelve bytes of 6-bit fields. One thread a block. */
kernel void muse_w4a8_check(
    device atomic_uint *failures [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    constant uint &blocks [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= blocks) return;
    device const uint *fields = (device const uint *)(weights + (ulong)index * MUSE_W4A8_BLOCK_BYTES + 4);
    const uint scales = fields[0], minima = fields[1], upper = fields[2];
    const uint expected = (minima & 63u) * 0x01010101u;
    const bool affine = scales == 0x01010101u && (upper & 0x0f0f0f0fu) == 0x01010101u &&
                        (minima & 0x3f3f3f3fu) == expected &&
                        (((upper >> 4) & 0x0f0f0f0fu) | ((minima >> 2) & 0x30303030u)) == expected;
    if (!affine) atomic_fetch_add_explicit(failures, 1u, memory_order_relaxed);
}
