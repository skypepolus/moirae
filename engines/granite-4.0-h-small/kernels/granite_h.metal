#include <metal_stdlib>
#if defined(GH_METAL4)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include "granite_h_config.h"
using namespace metal;
#include "moirae_kquant.metal"

/* Mirrors GhParams in include/granite_h_metal.h. */
struct Params {
    ulong position;
    uint n;
    uint rows, cols;
    uint slot;
    float scale;
    float eps;
};

static inline float silu(float x) { return x / (1.0f + exp(-x)); }

/* Sums one value per thread across a threadgroup of up to 256 threads. */
#define GROUP_SUM(value, lane, width, partial) \
    value = simd_sum(value); \
    if ((lane & 31) == 0) partial[lane >> 5] = value; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (lane == 0) { float total = 0.0f; for (uint g = 0; g < (width + 31) / 32; ++g) total += partial[g]; partial[0] = total; } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

/* ---- Q8_0 weights -----------------------------------------------------------
 * GGML Q8_0: blocks of 32 values stored as an FP16 scale followed by 32 signed
 * bytes (34 bytes per block), value = scale x byte. Every matrix row here is a
 * whole number of blocks. */
constant uint Q8_BLOCK = 34;
static inline float q8_scale(device const uchar *weights, ulong block) {
    return float(*(device const half *)(weights + block * Q8_BLOCK));
}
static inline device const char *q8_values(device const uchar *weights, ulong block) {
    return (device const char *)(weights + block * Q8_BLOCK + 2);
}
static inline float q8_value(device const uchar *weights, ulong index) {
    return q8_scale(weights, index / 32) * float(q8_values(weights, index / 32)[index % 32]);
}

kernel void gh_embed_q8(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                        constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < GH_HIDDEN) out[i] = half(q8_value(weights, (ulong)p.slot * GH_HIDDEN + i) * p.scale);
}

kernel void gh_gemv_q8(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                       device const uchar *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                       uint width [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    ulong first = (ulong)row * (p.cols / 32);
    float sum = 0.0f;
    for (uint col = lane * 4; col < p.cols; col += width * 4) {
        ulong block = first + col / 32;
        float4 w = float4(*(device const packed_char4 *)(q8_values(weights, block) + col % 32));
        sum += q8_scale(weights, block) * dot(w, float4(*(device const half4 *)(in + col)));
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

/* Writes rows x cols FP16 values for the batched matrix product to read. */
kernel void gh_dequantize(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                          constant Params &p [[buffer(8)]], uint block [[thread_position_in_grid]]) {
    if (block >= p.rows * (p.cols / 32)) return;
    float scale = q8_scale(weights, block);
    device const char *q = q8_values(weights, block);
    device half *o = out + (ulong)block * 32;
    for (uint i = 0; i < 32; ++i) o[i] = half(scale * float(q[i]));
}

/* ---- Q4_K / Q6_K weights (see moirae_kquant.metal) ---------------------------
 * The GGML type travels in a Params field the kernel does not otherwise use:
 * p.n for the embedding, p.rows for the batched embedding, p.slot elsewhere. */
kernel void gh_embed_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                       constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < GH_HIDDEN) out[i] = half(kq_value(weights, p.n, (ulong)p.slot * GH_HIDDEN + i) * p.scale);
}

/* One threadgroup per row; lanes split the row's groups of 32 weights. */
kernel void gh_gemv_k(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                      device const uchar *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                      uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                      uint width [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    float sum = 0.0f;
    for (uint group = lane; group < p.cols / 32; group += width)
        sum += kq_dot32(weights, p.slot, (ulong)row * p.cols + group * 32, in + group * 32);
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void gh_dequantize_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                            constant Params &p [[buffer(8)]], uint group [[thread_position_in_grid]]) {
    if (group >= p.rows * (p.cols / 32)) return;
    float w[32];
    kq_decode32(weights, p.slot, (ulong)group * 32, w);
    device half *o = out + (ulong)group * 32;
    for (uint i = 0; i < 32; ++i) o[i] = half(w[i]);
}

kernel void gh_moe_in_k(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                        device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                        constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index >= GH_TOPK * GH_EXPERT_WIDTH) return;
    uint route = index / GH_EXPERT_WIDTH, neuron = index % GH_EXPERT_WIDTH;
    ulong gate = ((ulong)ids[route] * 2 * GH_EXPERT_WIDTH + neuron) * GH_HIDDEN;
    ulong up = gate + (ulong)GH_EXPERT_WIDTH * GH_HIDDEN;
    float g = 0.0f, u = 0.0f;
    for (uint group = 0; group < GH_HIDDEN / 32; ++group) {
        g += kq_dot32(weights, p.slot, gate + group * 32, in + group * 32);
        u += kq_dot32(weights, p.slot, up + group * 32, in + group * 32);
    }
    out[index] = half(silu(g) * u);
}

/* One threadgroup per output row; lanes split the (route, group of 32) pairs. */
kernel void gh_moe_out_k(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                         device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                         device const half *route_weights [[buffer(4)]], constant Params &p [[buffer(8)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                         uint width [[threads_per_threadgroup]]) {
    if (row >= GH_HIDDEN) return;
    const uint groups = GH_EXPERT_WIDTH / 32;
    float sum = 0.0f;
    for (uint k = lane; k < GH_TOPK * groups; k += width) {
        uint route = k / groups, group = k % groups;
        sum += float(route_weights[route]) *
               kq_dot32(weights, p.slot, ((ulong)ids[route] * GH_HIDDEN + row) * GH_EXPERT_WIDTH + group * 32,
                        intermediate + route * GH_EXPERT_WIDTH + group * 32);
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void gh_embed(device half *out [[buffer(0)]], device const half *weights [[buffer(1)]],
                     constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < GH_HIDDEN) out[i] = half(float(weights[(ulong)p.slot * GH_HIDDEN + i]) * p.scale);
}

/* out[rows] = W[rows, cols] x in[cols]; one threadgroup per row. */
kernel void gh_gemv(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                    device const half *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                    uint width [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    float sum = 0.0f;
    device const half *row_weights = weights + (ulong)row * p.cols;
    for (uint col = lane * 4; col < p.cols; col += width * 4)
        sum += dot(float4(*(device const half4 *)(row_weights + col)), float4(*(device const half4 *)(in + col)));
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void gh_rmsnorm(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                       device const half *weight [[buffer(2)]], constant Params &p [[buffer(8)]],
                       uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    float sum = 0.0f;
    for (uint i = lane; i < p.n; i += width) sum += float(in[i]) * float(in[i]);
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    float scale = rsqrt(partial[0] / float(p.n) + p.eps);
    for (uint i = lane; i < p.n; i += width) out[i] = half(float(in[i]) * scale * float(weight[i]));
}

kernel void gh_axpy(device half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                    constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) a[i] = half(float(a[i]) + float(b[i]) * p.scale);
}

kernel void gh_scale(device half *a [[buffer(0)]], constant Params &p [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < p.n) a[i] = half(float(a[i]) * p.scale);
}

/* The MLPs store gate and up rows in one matrix: out = silu(first half) x second half. */
kernel void gh_swiglu_split(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                            constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = half(silu(float(in[i])) * float(in[p.n + i]));
}

/* ---- Mamba2 ----------------------------------------------------------------
 * The input projection holds [gate (inner), conv input (inner, then B and C
 * for each group), dt (heads)]. A group is GH_MAMBA_HEADS / GH_MAMBA_GROUPS
 * consecutive heads that share B and C; the gated norm is per group too. */
static inline uint mamba_b_offset(uint head) {
    return GH_MAMBA_INNER + head / (GH_MAMBA_HEADS / GH_MAMBA_GROUPS) * GH_MAMBA_STATE;
}
constant uint MAMBA_C_FROM_B = GH_MAMBA_GROUPS * GH_MAMBA_STATE;

/* Causal depthwise convolution over the last four conv inputs, then SiLU. The
 * state keeps the previous three inputs per channel and starts at zero. */
kernel void gh_mamba_conv(device float *out [[buffer(0)]], device const half *projection [[buffer(1)]],
                          device half *state [[buffer(2)]], device const float *weight [[buffer(3)]],
                          device const float *bias [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= GH_MAMBA_CONV_DIM) return;
    half x = projection[GH_MAMBA_INNER + c];
    device half *s = state + c * 3;
    device const float *w = weight + c * 4;
    float sum = float(s[0]) * w[0] + float(s[1]) * w[1] + float(s[2]) * w[2] + float(x) * w[3] + bias[c];
    s[0] = s[1]; s[1] = s[2]; s[2] = x;
    out[c] = silu(sum);
}

/* Selective state-space step. One SIMD group per inner channel; each lane
 * owns four of the channel's 128 state values:
 *   state = state * exp(dt * A) + dt * x * B;  y = state . C + D * x
 * with dt, A and D per head and B, C per group. */
kernel void gh_mamba_ssm(device float *y [[buffer(0)]], device float *state [[buffer(1)]],
                         device const float *conv [[buffer(2)]], device const half *projection [[buffer(3)]],
                         device const float *a_log [[buffer(4)]], device const float *d [[buffer(5)]],
                         device const float *dt_bias [[buffer(6)]],
                         uint channel [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (channel >= GH_MAMBA_INNER) return;
    uint head = channel / GH_MAMBA_HEAD_DIM;
    float raw = float(projection[GH_MAMBA_DT_OFFSET + head]) + dt_bias[head];
    float dt = raw > 20.0f ? raw : log(1.0f + exp(raw));
    float decay = exp(-exp(a_log[head]) * dt);
    float x = conv[channel];
    uint b_at = mamba_b_offset(head) + lane * 4;
    float4 b = *(device const float4 *)(conv + b_at);
    float4 c = *(device const float4 *)(conv + b_at + MAMBA_C_FROM_B);
    device float4 *s = (device float4 *)(state + (ulong)channel * GH_MAMBA_STATE + lane * 4);
    float4 next = *s * decay + (dt * x) * b;
    *s = next;
    float sum = simd_sum(dot(next, c));
    if (lane == 0) y[channel] = sum + d[head] * x;
}

/* Gated RMSNorm: normalizes y * silu(gate) within each group of the inner
 * width. One threadgroup per group. */
kernel void gh_mamba_norm(device half *out [[buffer(0)]], device const float *y [[buffer(1)]],
                          device const half *projection [[buffer(2)]], device const half *weight [[buffer(3)]],
                          constant Params &p [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    if (group >= GH_MAMBA_GROUPS) return;
    uint first = group * GH_MAMBA_GROUP_WIDTH, end = first + GH_MAMBA_GROUP_WIDTH;
    float sum = 0.0f;
    for (uint i = first + lane; i < end; i += width) {
        float v = y[i] * silu(float(projection[i]));
        sum += v * v;
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    float scale = rsqrt(partial[0] / float(GH_MAMBA_GROUP_WIDTH) + p.eps);
    for (uint i = first + lane; i < end; i += width)
        out[i] = half(y[i] * silu(float(projection[i])) * scale * float(weight[i]));
}

/* ---- Attention (grouped-query, no positional encoding) ----------------------
 * Cache layout: [slot][token][key (KV width), value (KV width)]. */
static inline ulong cache_index(uint slot, ulong token) {
    return ((ulong)slot * GH_CONTEXT + token) * GH_KV_CACHE_VALUES;
}

kernel void gh_kv_append(device half *cache [[buffer(0)]], device const half *key [[buffer(1)]],
                         device const half *value [[buffer(2)]], constant Params &p [[buffer(8)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= GH_KV_CACHE_VALUES) return;
    cache[cache_index(p.slot, p.position) + i] = i < GH_KV_WIDTH ? key[i] : value[i - GH_KV_WIDTH];
}

/* scores[head][token] for the p.position visible tokens. */
kernel void gh_attention_scores(device float *scores [[buffer(0)]], device const half *q [[buffer(1)]],
                                device const half *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= GH_HEADS * p.position) return;
    uint head = index / (uint)p.position;
    ulong token = index % (uint)p.position;
    device const half4 *query = (device const half4 *)(q + head * GH_HEAD_DIM);
    device const half4 *key = (device const half4 *)(
        cache + cache_index(p.slot, token) + (head / (GH_HEADS / GH_KV_HEADS)) * GH_HEAD_DIM);
    float sum = 0.0f;
    for (uint i = 0; i < GH_HEAD_DIM / 4; ++i) sum += dot(float4(query[i]), float4(key[i]));
    scores[(ulong)head * GH_CONTEXT + token] = sum * GH_ATTENTION_SCALE;
}

/* One SIMD group per head normalizes its scores in place. */
kernel void gh_attention_softmax(device float *scores [[buffer(0)]], constant Params &p [[buffer(8)]],
                                 uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (head >= GH_HEADS) return;
    device float *row = scores + (ulong)head * GH_CONTEXT;
    float maximum = -INFINITY;
    for (ulong t = lane; t < p.position; t += 32) maximum = max(maximum, row[t]);
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (ulong t = lane; t < p.position; t += 32) { float e = exp(row[t] - maximum); row[t] = e; sum += e; }
    float inverse = 1.0f / simd_sum(sum);
    for (ulong t = lane; t < p.position; t += 32) row[t] *= inverse;
}

/* One SIMD group per (head, four value dimensions); lanes split the tokens. */
kernel void gh_attention_values(device half *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                                device const half *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (group >= GH_HEADS * (GH_HEAD_DIM / 4)) return;
    uint head = group / (GH_HEAD_DIM / 4), chunk = group % (GH_HEAD_DIM / 4);
    device const float *row = scores + (ulong)head * GH_CONTEXT;
    uint value = GH_KV_WIDTH + (head / (GH_HEADS / GH_KV_HEADS)) * GH_HEAD_DIM + chunk * 4;
    float4 sum = float4(0.0f);
    for (ulong t = lane; t < p.position; t += 32)
        sum += row[t] * float4(*(device const half4 *)(cache + cache_index(p.slot, t) + value));
    sum = float4(simd_sum(sum.x), simd_sum(sum.y), simd_sum(sum.z), simd_sum(sum.w));
    if (lane == 0) *(device half4 *)(out + head * GH_HEAD_DIM + chunk * 4) = half4(sum);
}

/* ---- Mixture of experts ----------------------------------------------------
 * Routing: the ten largest router logits, weighted by a softmax over just those. */
static inline void route(device const half *logits, device ushort *indices, device half *weights) {
    ushort chosen[GH_TOPK];
    float value[GH_TOPK];
    for (uint i = 0; i < GH_TOPK; ++i) {
        float best = -INFINITY; ushort selected = 0;
        for (ushort e = 0; e < GH_EXPERTS; ++e) {
            bool used = false;
            for (uint j = 0; j < i; ++j) used |= chosen[j] == e;
            if (!used && float(logits[e]) > best) { best = float(logits[e]); selected = e; }
        }
        chosen[i] = selected; value[i] = best;
    }
    float total = 0.0f, maximum = value[0];
    for (uint i = 0; i < GH_TOPK; ++i) { value[i] = exp(value[i] - maximum); total += value[i]; }
    for (uint i = 0; i < GH_TOPK; ++i) { indices[i] = chosen[i]; weights[i] = half(value[i] / total); }
}

kernel void gh_route(device const half *logits [[buffer(0)]], device ushort *indices [[buffer(1)]],
                     device half *weights [[buffer(2)]], uint lane [[thread_position_in_grid]]) {
    if (lane) return;
    route(logits, indices, weights);
}

/* Expert input matrices are [expert][2 x width][hidden]: gate rows, then up rows. */
kernel void gh_moe_in(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                      device const half *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                      uint index [[thread_position_in_grid]]) {
    if (index >= GH_TOPK * GH_EXPERT_WIDTH) return;
    uint route = index / GH_EXPERT_WIDTH, neuron = index % GH_EXPERT_WIDTH;
    device const half *gate = weights + ((ulong)ids[route] * 2 * GH_EXPERT_WIDTH + neuron) * GH_HIDDEN;
    device const half *up = gate + (ulong)GH_EXPERT_WIDTH * GH_HIDDEN;
    float g = 0.0f, u = 0.0f;
    for (uint d = 0; d < GH_HIDDEN; d += 4) {
        float4 x = float4(*(device const half4 *)(in + d));
        g += dot(float4(*(device const half4 *)(gate + d)), x);
        u += dot(float4(*(device const half4 *)(up + d)), x);
    }
    out[index] = half(silu(g) * u);
}

static inline float q8_row_dot(device const uchar *weights, ulong first_block, device const half *in, uint cols) {
    float sum = 0.0f;
    for (uint b = 0; b < cols / 32; ++b) {
        device const char *q = q8_values(weights, first_block + b);
        float partial = 0.0f;
        for (uint i = 0; i < 32; i += 4)
            partial += dot(float4(*(device const packed_char4 *)(q + i)), float4(*(device const half4 *)(in + b * 32 + i)));
        sum += q8_scale(weights, first_block + b) * partial;
    }
    return sum;
}

kernel void gh_moe_in_q8(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                         device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                         uint index [[thread_position_in_grid]]) {
    if (index >= GH_TOPK * GH_EXPERT_WIDTH) return;
    uint route = index / GH_EXPERT_WIDTH, neuron = index % GH_EXPERT_WIDTH;
    ulong gate = ((ulong)ids[route] * 2 * GH_EXPERT_WIDTH + neuron) * (GH_HIDDEN / 32);
    ulong up = gate + (ulong)GH_EXPERT_WIDTH * (GH_HIDDEN / 32);
    float g = q8_row_dot(weights, gate, in, GH_HIDDEN), u = q8_row_dot(weights, up, in, GH_HIDDEN);
    out[index] = half(silu(g) * u);
}

kernel void gh_moe_out_q8(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                          device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                          device const half *route_weights [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                          uint width [[threads_per_threadgroup]]) {
    if (row >= GH_HIDDEN) return;
    float sum = 0.0f;
    for (uint k = lane; k < GH_TOPK * GH_EXPERT_WIDTH; k += width) {
        uint route = k / GH_EXPERT_WIDTH, neuron = k % GH_EXPERT_WIDTH;
        sum += float(route_weights[route]) * float(intermediate[k]) *
               q8_value(weights, ((ulong)ids[route] * GH_HIDDEN + row) * GH_EXPERT_WIDTH + neuron);
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

/* Expert output matrices are [expert][hidden][width]; one threadgroup per output row. */
kernel void gh_moe_out(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                       device const half *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                       device const half *route_weights [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                       uint width [[threads_per_threadgroup]]) {
    if (row >= GH_HIDDEN) return;
    float sum = 0.0f;
    for (uint k = lane; k < GH_TOPK * GH_EXPERT_WIDTH; k += width) {
        uint route = k / GH_EXPERT_WIDTH, neuron = k % GH_EXPERT_WIDTH;
        sum += float(route_weights[route]) * float(intermediate[k]) *
               float(weights[((ulong)ids[route] * GH_HIDDEN + row) * GH_EXPERT_WIDTH + neuron]);
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    if (lane == 0) out[row] = half(partial[0]);
}

/* One threadgroup; every lane scans a stride of the logits. Ties go to the lowest index. */
kernel void gh_argmax(device uint *out [[buffer(0)]], device const half *logits [[buffer(1)]],
                      constant Params &p [[buffer(8)]], uint lane [[thread_index_in_threadgroup]],
        uint width [[threads_per_threadgroup]]) {
    threadgroup float best_value[256];
    threadgroup uint best_index[256];
    float best = -INFINITY; uint index = 0xFFFFFFFFu;
    for (uint i = lane; i < p.n; i += width) if (float(logits[i]) > best) { best = float(logits[i]); index = i; }
    best_value[lane] = best; best_index[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;
    for (uint l = 1; l < width; ++l)
        if (best_value[l] > best || (best_value[l] == best && best_index[l] < index)) {
            best = best_value[l]; index = best_index[l];
        }
    out[0] = index;
}

/* ---- Batched prefill ---------------------------------------------------------
 * These kernels process a chunk of p.n prompt tokens at once; p.position is the
 * history position of the chunk's first token. */

kernel void gh_embed_batched(device half *out [[buffer(0)]], device const half *weights [[buffer(1)]],
                             device const uint *tokens [[buffer(2)]], constant Params &p [[buffer(8)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= GH_HIDDEN || gid.y >= p.n) return;
    out[(ulong)gid.y * GH_HIDDEN + gid.x] = half(float(weights[(ulong)tokens[gid.y] * GH_HIDDEN + gid.x]) * p.scale);
}

kernel void gh_embed_batched_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                               device const uint *tokens [[buffer(2)]], constant Params &p [[buffer(8)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= GH_HIDDEN || gid.y >= p.n) return;
    out[(ulong)gid.y * GH_HIDDEN + gid.x] =
        half(kq_value(weights, p.rows, (ulong)tokens[gid.y] * GH_HIDDEN + gid.x) * p.scale);
}

kernel void gh_embed_batched_q8(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                device const uint *tokens [[buffer(2)]], constant Params &p [[buffer(8)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= GH_HIDDEN || gid.y >= p.n) return;
    out[(ulong)gid.y * GH_HIDDEN + gid.x] = half(q8_value(weights, (ulong)tokens[gid.y] * GH_HIDDEN + gid.x) * p.scale);
}

/* One threadgroup per token. */
kernel void gh_rmsnorm_batched(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                               device const half *weight [[buffer(2)]], constant Params &p [[buffer(8)]],
                               uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                               uint width [[threads_per_threadgroup]]) {
    device const half *x = in + (ulong)row * GH_HIDDEN;
    device half *y = out + (ulong)row * GH_HIDDEN;
    float sum = 0.0f;
    for (uint i = lane; i < GH_HIDDEN; i += width) sum += float(x[i]) * float(x[i]);
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    float scale = rsqrt(partial[0] / float(GH_HIDDEN) + p.eps);
    for (uint i = lane; i < GH_HIDDEN; i += width) y[i] = half(float(x[i]) * scale * float(weight[i]));
}

/* Rows are [n] outputs from [2n] inputs: silu(first half) x second half. */
kernel void gh_swiglu_split_batched(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                    constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    device const half *x = in + (ulong)gid.y * 2 * p.cols;
    out[(ulong)gid.y * p.cols + gid.x] = half(silu(float(x[gid.x])) * float(x[p.cols + gid.x]));
}

/* Convolution for every token of the chunk; inputs before the chunk come from the state. */
kernel void gh_mamba_conv_batched(device float *out [[buffer(0)]], device const half *projection [[buffer(1)]],
                                  device const half *state [[buffer(2)]], device const float *weight [[buffer(3)]],
                                  device const float *bias [[buffer(4)]], constant Params &p [[buffer(8)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, t = gid.y;
    if (c >= GH_MAMBA_CONV_DIM || t >= p.n) return;
    float sum = bias[c];
    for (uint tap = 0; tap < 4; ++tap) {
        int source = int(t) - 3 + int(tap);
        half x = source >= 0 ? projection[(ulong)source * GH_MAMBA_PROJ + GH_MAMBA_INNER + c] : state[c * 3 + 3 + source];
        sum += float(x) * weight[c * 4 + tap];
    }
    out[(ulong)t * GH_MAMBA_CONV_DIM + c] = silu(sum);
}

/* Leaves the chunk's last three conv inputs in the state. Runs after the convolution. */
kernel void gh_mamba_conv_state(device half *state [[buffer(0)]], device const half *projection [[buffer(1)]],
                                constant Params &p [[buffer(8)]], uint c [[thread_position_in_grid]]) {
    if (c >= GH_MAMBA_CONV_DIM) return;
    for (int slot = 0; slot < 3; ++slot) {
        int source = int(p.n) - 3 + slot;
        /* Older state entries are read before this loop overwrites them. */
        state[c * 3 + slot] = source >= 0 ? projection[(ulong)source * GH_MAMBA_PROJ + GH_MAMBA_INNER + c]
                                          : state[c * 3 + 3 + source];
    }
}

/* Step size and decay per (token, head): out[t][head] = (dt, exp(dt * A)). */
kernel void gh_mamba_dt(device float2 *out [[buffer(0)]], device const half *projection [[buffer(1)]],
                        device const float *a_log [[buffer(2)]], device const float *dt_bias [[buffer(3)]],
                        constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint head = gid.x, t = gid.y;
    if (head >= GH_MAMBA_HEADS || t >= p.n) return;
    float raw = float(projection[(ulong)t * GH_MAMBA_PROJ + GH_MAMBA_DT_OFFSET + head]) + dt_bias[head];
    float dt = raw > 20.0f ? raw : log(1.0f + exp(raw));
    out[(ulong)t * GH_MAMBA_HEADS + head] = float2(dt, exp(-exp(a_log[head]) * dt));
}

/* The state-space recurrence over the chunk, in token order. One SIMD group
 * per inner channel, as in gh_mamba_ssm. */
kernel void gh_mamba_ssm_batched(device float *y [[buffer(0)]], device float *state [[buffer(1)]],
                                 device const float *conv [[buffer(2)]], device const float2 *steps [[buffer(3)]],
                                 device const float *d [[buffer(4)]], constant Params &p [[buffer(8)]],
                                 uint channel [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (channel >= GH_MAMBA_INNER) return;
    uint head = channel / GH_MAMBA_HEAD_DIM;
    float skip = d[head];
    uint b_at = mamba_b_offset(head) + lane * 4;
    device float4 *s = (device float4 *)(state + (ulong)channel * GH_MAMBA_STATE + lane * 4);
    float4 value = *s;
    for (uint t = 0; t < p.n; ++t) {
        device const float *row = conv + (ulong)t * GH_MAMBA_CONV_DIM;
        float2 step = steps[(ulong)t * GH_MAMBA_HEADS + head];
        float x = row[channel];
        float4 b = *(device const float4 *)(row + b_at);
        float4 c = *(device const float4 *)(row + b_at + MAMBA_C_FROM_B);
        value = value * step.y + (step.x * x) * b;
        float sum = simd_sum(dot(value, c));
        if (lane == 0) y[(ulong)t * GH_MAMBA_INNER + channel] = sum + skip * x;
    }
    *s = value;
}

/* One threadgroup per (token, group). */
kernel void gh_mamba_norm_batched(device half *out [[buffer(0)]], device const float *y [[buffer(1)]],
                                  device const half *projection [[buffer(2)]], device const half *weight [[buffer(3)]],
                                  constant Params &p [[buffer(8)]], uint index [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    uint row = index / GH_MAMBA_GROUPS, group = index % GH_MAMBA_GROUPS;
    if (row >= p.n) return;
    uint first = group * GH_MAMBA_GROUP_WIDTH, end = first + GH_MAMBA_GROUP_WIDTH;
    device const float *v = y + (ulong)row * GH_MAMBA_INNER;
    device const half *gate = projection + (ulong)row * GH_MAMBA_PROJ;
    float sum = 0.0f;
    for (uint i = first + lane; i < end; i += width) {
        float x = v[i] * silu(float(gate[i]));
        sum += x * x;
    }
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    float scale = rsqrt(partial[0] / float(GH_MAMBA_GROUP_WIDTH) + p.eps);
    for (uint i = first + lane; i < end; i += width)
        out[(ulong)row * GH_MAMBA_INNER + i] = half(v[i] * silu(float(gate[i])) * scale * float(weight[i]));
}

kernel void gh_kv_append_batched(device half *cache [[buffer(0)]], device const half *key [[buffer(1)]],
                                 device const half *value [[buffer(2)]], constant Params &p [[buffer(8)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    if (i >= GH_KV_CACHE_VALUES || t >= p.n) return;
    cache[cache_index(p.slot, p.position + t) + i] =
        i < GH_KV_WIDTH ? key[(ulong)t * GH_KV_WIDTH + i] : value[(ulong)t * GH_KV_WIDTH + i - GH_KV_WIDTH];
}

/* Causal attention for every (head, token) of the chunk: one SIMD group each,
 * every lane owning four of the head's dimensions, with a running softmax. */
kernel void gh_attention_batched(device half *out [[buffer(0)]], device const half *q [[buffer(1)]],
                                 device const half *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint head = group.x, t = group.y;
    if (head >= GH_HEADS || t >= p.n) return;
    uint kv = (head / (GH_HEADS / GH_KV_HEADS)) * GH_HEAD_DIM + lane * 4;
    ulong at = (ulong)t * GH_HIDDEN + head * GH_HEAD_DIM + lane * 4;
    float4 query = float4(*(device const half4 *)(q + at));
    float4 sum = float4(0.0f);
    float maximum = -INFINITY, denominator = 0.0f;
    ulong visible = p.position + t + 1;
    for (ulong token = 0; token < visible; ++token) {
        device const half *row = cache + cache_index(p.slot, token);
        float score = simd_sum(dot(query, float4(*(device const half4 *)(row + kv)))) * GH_ATTENTION_SCALE;
        float next = max(maximum, score);
        float keep = exp(maximum - next), weight = exp(score - next);
        denominator = denominator * keep + weight;
        sum = sum * keep + weight * float4(*(device const half4 *)(row + GH_KV_WIDTH + kv));
        maximum = next;
    }
    *(device half4 *)(out + at) = half4(sum / denominator);
}

kernel void gh_route_batched(device const half *logits [[buffer(0)]], device ushort *indices [[buffer(1)]],
                             device half *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= p.n) return;
    route(logits + (ulong)t * GH_EXPERTS, indices + (ulong)t * GH_TOPK, weights + (ulong)t * GH_TOPK);
}

/* Copies each routed (token, expert) pair's input row; pairs are sorted by expert. */
kernel void gh_moe_gather(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                          device const uint *pair_token [[buffer(2)]], constant Params &p [[buffer(8)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= GH_HIDDEN || gid.y >= p.n * GH_TOPK) return;
    out[(ulong)gid.y * GH_HIDDEN + gid.x] = in[(ulong)pair_token[gid.y] * GH_HIDDEN + gid.x];
}

kernel void gh_moe_scatter(device half *out [[buffer(0)]], device const half *expert_out [[buffer(1)]],
                           device const half *route_weights [[buffer(2)]], device const uint *pair_position [[buffer(3)]],
                           constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint dim = gid.x, t = gid.y;
    if (dim >= GH_HIDDEN || t >= p.n) return;
    float sum = 0.0f;
    for (uint r = 0; r < GH_TOPK; ++r)
        sum += float(route_weights[(ulong)t * GH_TOPK + r]) *
               float(expert_out[(ulong)pair_position[(ulong)t * GH_TOPK + r] * GH_HIDDEN + dim]);
    out[(ulong)t * GH_HIDDEN + dim] = half(sum);
}

#if defined(GH_METAL4)
/* C[n, rows] = scale * A[n, cols] x W[rows, cols]^T using the Metal 4 tensor
 * matmul, reading weights directly from device memory. */
kernel void gh_gemm(device half *C [[buffer(0)]], device half *A [[buffer(1)]], device half *W [[buffer(2)]],
                    constant Params &p [[buffer(8)]], threadgroup char *shared [[threadgroup(0)]],
                    uint2 tg_pos [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint TOKEN_TILE = 64;
    constexpr uint OUTPUT_TILE = 64;
    constexpr uint K_TILE = 32;
    constexpr uint THREADS = 128;
    uint M = p.n, N = p.rows, K = p.cols;
    uint token_base = tg_pos.x * TOKEN_TILE;
    uint output_base = tg_pos.y * OUTPUT_TILE;
    if (token_base >= M || output_base >= N) return;
    uint token_count = min(TOKEN_TILE, M - token_base);
    uint output_count = min(OUTPUT_TILE, N - output_base);
    threadgroup float *shared_output = (threadgroup float *)shared;
    auto weights_shape = tensor(W + (ulong)output_base * K, dextents<int32_t, 2>(K, output_count),
                                array<int, 2>({1, int(K)}));
    auto activations_shape = tensor(A + (ulong)token_base * K, dextents<int32_t, 2>(K, token_count),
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
                                   dextents<int32_t, 2>(k_count, output_count), array<int, 2>({1, int(K)}));
        auto activations_tile = tensor(A + (ulong)token_base * K + k_base,
                                       dextents<int32_t, 2>(k_count, token_count), array<int, 2>({1, int(K)}));
        multiply.run(activations_tile, weights_tile, result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto output_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        shared_output, dextents<int32_t, 2>(output_count, token_count), array<int, 2>({1, int(OUTPUT_TILE)}));
    result.store(output_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < token_count * output_count; i += THREADS) {
        uint token = i / output_count, row = i % output_count;
        C[(ulong)(token_base + token) * N + output_base + row] = half(shared_output[token * OUTPUT_TILE + row]);
    }
}
#endif
