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

#if GH_MLP_GELU
/* GELU with the exact error function, which Metal lacks: Abramowitz and
 * Stegun 7.1.26, accurate to 1.5e-7. */
static inline float gelu(float x) {
    float z = abs(x) * 0.7071067811865476f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_z = 1.0f - poly * exp(-z * z);
    return 0.5f * x * (1.0f + (x < 0.0f ? -erf_z : erf_z));
}
#endif
/* Activation of the two-halves MLPs: out = act(first half) x second half. */
static inline float mlp_activation(float x) {
#if GH_MLP_GELU
    return gelu(x);
#else
    return silu(x);
#endif
}

#if !GH_MAMBA1
/* The Mamba 2 state-space kernels give each of a SIMD group's 32 lanes an equal share of a channel's state. */
#if GH_MAMBA_STATE_PER_LANE == 4
typedef float4 StateVec;
#else
typedef float2 StateVec;
#endif
static_assert(GH_MAMBA_STATE == 32 * GH_MAMBA_STATE_PER_LANE, "state size must be 32 lanes of StateVec");
#endif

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
    if (i < p.n) out[i] = half(mlp_activation(float(in[i])) * float(in[p.n + i]));
}

/* ---- Mamba2 ----------------------------------------------------------------
 * The input projection holds [gate (inner), conv input (inner, then B and C
 * for each group), dt (heads)]. A group is GH_MAMBA_HEADS / GH_MAMBA_GROUPS
 * consecutive heads that share B and C; the gated norm is per group too. */
#if !GH_MAMBA1
static inline uint mamba_b_offset(uint head) {
    return GH_MAMBA_INNER + head / (GH_MAMBA_HEADS / GH_MAMBA_GROUPS) * GH_MAMBA_STATE;
}
constant uint MAMBA_C_FROM_B = GH_MAMBA_GROUPS * GH_MAMBA_STATE;
#endif

/* Causal depthwise convolution over the last four conv inputs, then SiLU. The
 * state keeps the previous three inputs per channel and starts at zero. */
kernel void gh_mamba_conv(device float *out [[buffer(0)]], device const half *projection [[buffer(1)]],
                          device half *state [[buffer(2)]], device const float *weight [[buffer(3)]],
                          device const float *bias [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= GH_MAMBA_CONV_DIM) return;
    half x = projection[GH_MAMBA_CONV_OFFSET + c];
    device half *s = state + c * 3;
    device const float *w = weight + c * 4;
    float sum = float(s[0]) * w[0] + float(s[1]) * w[1] + float(s[2]) * w[2] + float(x) * w[3] + bias[c];
    s[0] = s[1]; s[1] = s[2]; s[2] = x;
    out[c] = silu(sum);
}

#if !GH_MAMBA1
/* Selective state-space step. One SIMD group per inner channel; each lane
 * owns an equal share (a StateVec) of the channel's state values:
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
    float dt = max(raw > 20.0f ? raw : log(1.0f + exp(raw)), GH_MAMBA_DT_MIN);
    float decay = exp(-exp(a_log[head]) * dt);
    float x = conv[channel];
    uint b_at = mamba_b_offset(head) + lane * GH_MAMBA_STATE_PER_LANE;
    StateVec b = *(device const StateVec *)(conv + b_at);
    StateVec c = *(device const StateVec *)(conv + b_at + MAMBA_C_FROM_B);
    device StateVec *s = (device StateVec *)(state + (ulong)channel * GH_MAMBA_STATE + lane * GH_MAMBA_STATE_PER_LANE);
    StateVec next = *s * decay + (dt * x) * b;
    *s = next;
    float sum = simd_sum(dot(next, c));
    if (lane == 0) y[channel] = sum + d[head] * x;
}
#else
kernel void gh_mamba_ssm(uint i [[thread_position_in_grid]]) {}
#endif

#if !GH_MAMBA1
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
#else
kernel void gh_mamba_norm(uint i [[thread_position_in_grid]]) {}
#endif

/* ---- Mamba 1 ---------------------------------------------------------------
 * The input projection holds [conv input (inner), gate (inner)]. A second
 * projection of the convolution's output gives the step size (through a
 * low-rank map), B and C; each channel has GH_MAMBA_STATE states with their
 * own A. These kernels take p.n tokens: one when decoding, a chunk in prefill. */
kernel void gh_to_half(device half *out [[buffer(0)]], device const float *in [[buffer(1)]],
                       constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = half(in[i]);
}

#if GH_MAMBA1
/* RMSNorm of the three parts of the second projection, per token: the step-size
 * input goes to `dt`, and B then C to `bc`. One thread per (part, token). */
kernel void gh_mamba1_norms(device half *dt [[buffer(0)]], device half *bc [[buffer(1)]],
                            device const half *x [[buffer(2)]], device const half *dt_gain [[buffer(3)]],
                            device const half *b_gain [[buffer(4)]], device const half *c_gain [[buffer(5)]],
                            constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint part = gid.x, t = gid.y;
    if (part >= 3 || t >= p.n) return;
    uint width = part == 0 ? (uint)GH_MAMBA_DT_RANK : (uint)GH_MAMBA_STATE;
    uint first = part == 0 ? 0u : GH_MAMBA_DT_RANK + (part - 1) * GH_MAMBA_STATE;
    device const half *in = x + (ulong)t * GH_MAMBA_X_PROJ + first;
    device const half *gain = part == 0 ? dt_gain : part == 1 ? b_gain : c_gain;
    device half *out = part == 0 ? dt + (ulong)t * GH_MAMBA_DT_RANK
                                 : bc + (ulong)t * 2 * GH_MAMBA_STATE + (part - 1) * GH_MAMBA_STATE;
    float sum = 0.0f;
    for (uint i = 0; i < width; ++i) sum += float(in[i]) * float(in[i]);
    float scale = rsqrt(sum / float(width) + p.eps);
    for (uint i = 0; i < width; ++i) out[i] = half(float(in[i]) * scale * float(gain[i]));
}

/* Step size per (token, channel): softplus(projection + bias). */
kernel void gh_mamba1_dt(device float *out [[buffer(0)]], device const half *in [[buffer(1)]],
                         device const float *bias [[buffer(2)]], constant Params &p [[buffer(8)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.n * GH_MAMBA_INNER) return;
    float raw = float(in[i]) + bias[i % GH_MAMBA_INNER];
    out[i] = raw > 20.0f ? raw : log(1.0f + exp(raw));
}

/* The recurrence over p.n tokens in order, one thread per channel:
 *   state = state * exp(dt * A) + dt * x * B;  y = state . C + D * x;  out = y * silu(gate). */
kernel void gh_mamba1_ssm(device half *out [[buffer(0)]], device float *state [[buffer(1)]],
                          device const float *conv [[buffer(2)]], device const float *dt [[buffer(3)]],
                          device const half *bc [[buffer(4)]], device const half *projection [[buffer(5)]],
                          device const float *a_log [[buffer(6)]], device const float *d [[buffer(7)]],
                          constant Params &p [[buffer(8)]], uint channel [[thread_position_in_grid]]) {
    if (channel >= GH_MAMBA_INNER) return;
    float a[GH_MAMBA_STATE], h[GH_MAMBA_STATE];
    device float *s = state + (ulong)channel * GH_MAMBA_STATE;
    for (uint n = 0; n < GH_MAMBA_STATE; ++n) { a[n] = -exp(a_log[(ulong)channel * GH_MAMBA_STATE + n]); h[n] = s[n]; }
    float skip = d[channel];
    for (uint t = 0; t < p.n; ++t) {
        float step = dt[(ulong)t * GH_MAMBA_INNER + channel], x = conv[(ulong)t * GH_MAMBA_INNER + channel];
        device const half *b = bc + (ulong)t * 2 * GH_MAMBA_STATE;
        float y = skip * x;
        for (uint n = 0; n < GH_MAMBA_STATE; ++n) {
            h[n] = h[n] * exp(a[n] * step) + step * float(b[n]) * x;
            y += h[n] * float(b[GH_MAMBA_STATE + n]);
        }
        float gate = float(projection[(ulong)t * GH_MAMBA_PROJ + GH_MAMBA_GATE_OFFSET + channel]);
        out[(ulong)t * GH_MAMBA_INNER + channel] = half(y * silu(gate));
    }
    for (uint n = 0; n < GH_MAMBA_STATE; ++n) s[n] = h[n];
}
#else
kernel void gh_mamba1_norms(uint i [[thread_position_in_grid]]) {}
kernel void gh_mamba1_dt(uint i [[thread_position_in_grid]]) {}
kernel void gh_mamba1_ssm(uint i [[thread_position_in_grid]]) {}
#endif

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

/* Joins two rows of GH_HIDDEN values per token into one of twice the width. */
kernel void gh_concat(device half *out [[buffer(0)]], device const half *first [[buffer(1)]],
                      device const half *second [[buffer(2)]], constant Params &p [[buffer(8)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2 * GH_HIDDEN || gid.y >= p.n) return;
    ulong row = (ulong)gid.y * GH_HIDDEN;
    out[2 * row + gid.x] = gid.x < GH_HIDDEN ? first[row + gid.x] : second[row + gid.x - GH_HIDDEN];
}

#if GH_SHARED_BLOCKS
/* Rotary position encoding in place on the queries and keys of p.n tokens
 * starting at p.position: dimension d of a head pairs with d + half its width. */
kernel void gh_rope(device half *q [[buffer(0)]], device half *k [[buffer(1)]],
                    constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    const uint half_dim = GH_HEAD_DIM / 2;
    if (gid.x >= (GH_HEADS + GH_KV_HEADS) * half_dim || gid.y >= p.n) return;
    uint head = gid.x / half_dim, pair = gid.x % half_dim;
    float angle = float(p.position + gid.y) * pow(GH_ROPE_THETA, -float(pair) / float(half_dim));
    float c = cos(angle), s = sin(angle);
    device half *x = head < GH_HEADS ? q + (ulong)gid.y * GH_ATTENTION_WIDTH + head * GH_HEAD_DIM
                                     : k + (ulong)gid.y * GH_KV_WIDTH + (head - GH_HEADS) * GH_HEAD_DIM;
    float a = float(x[pair]), b = float(x[pair + half_dim]);
    x[pair] = half(a * c - b * s);
    x[pair + half_dim] = half(b * c + a * s);
}
#else
kernel void gh_rope(device half *q [[buffer(0)]], device half *k [[buffer(1)]],
                    constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {}
#endif

/* ---- Mixture of experts ----------------------------------------------------
 * Routing: the GH_TOPK largest router logits, weighted by a softmax over just
 * those (Granite), or by their share of a softmax over every expert, so that
 * the weights sum to less than one (Jamba). */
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
#if GH_ROUTE_OVER_ALL
    total = 0.0f;
    for (uint e = 0; e < GH_EXPERTS; ++e) total += exp(float(logits[e]) - maximum);
#endif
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
    /* Rows are GH_HIDDEN wide unless p.cols gives another width. */
    uint n = p.cols ? p.cols : (uint)GH_HIDDEN;
    device const half *x = in + (ulong)row * n;
    device half *y = out + (ulong)row * n;
    float sum = 0.0f;
    for (uint i = lane; i < n; i += width) sum += float(x[i]) * float(x[i]);
    threadgroup float partial[8];
    GROUP_SUM(sum, lane, width, partial)
    float scale = rsqrt(partial[0] / float(n) + p.eps);
    for (uint i = lane; i < n; i += width) y[i] = half(float(x[i]) * scale * float(weight[i]));
}

/* Rows are [n] outputs from [2n] inputs: silu(first half) x second half. */
kernel void gh_swiglu_split_batched(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                    constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    device const half *x = in + (ulong)gid.y * 2 * p.cols;
    out[(ulong)gid.y * p.cols + gid.x] = half(mlp_activation(float(x[gid.x])) * float(x[p.cols + gid.x]));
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
        half x = source >= 0 ? projection[(ulong)source * GH_MAMBA_PROJ + GH_MAMBA_CONV_OFFSET + c] : state[c * 3 + 3 + source];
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
        state[c * 3 + slot] = source >= 0 ? projection[(ulong)source * GH_MAMBA_PROJ + GH_MAMBA_CONV_OFFSET + c]
                                          : state[c * 3 + 3 + source];
    }
}

#if !GH_MAMBA1
/* Step size and decay per (token, head): out[t][head] = (dt, exp(dt * A)). */
kernel void gh_mamba_dt(device float2 *out [[buffer(0)]], device const half *projection [[buffer(1)]],
                        device const float *a_log [[buffer(2)]], device const float *dt_bias [[buffer(3)]],
                        constant Params &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint head = gid.x, t = gid.y;
    if (head >= GH_MAMBA_HEADS || t >= p.n) return;
    float raw = float(projection[(ulong)t * GH_MAMBA_PROJ + GH_MAMBA_DT_OFFSET + head]) + dt_bias[head];
    float dt = max(raw > 20.0f ? raw : log(1.0f + exp(raw)), GH_MAMBA_DT_MIN);
    out[(ulong)t * GH_MAMBA_HEADS + head] = float2(dt, exp(-exp(a_log[head]) * dt));
}
#else
kernel void gh_mamba_dt(uint i [[thread_position_in_grid]]) {}
#endif

#if !GH_MAMBA1
/* The state-space recurrence over the chunk, in token order. One SIMD group
 * per inner channel, as in gh_mamba_ssm. */
kernel void gh_mamba_ssm_batched(device float *y [[buffer(0)]], device float *state [[buffer(1)]],
                                 device const float *conv [[buffer(2)]], device const float2 *steps [[buffer(3)]],
                                 device const float *d [[buffer(4)]], constant Params &p [[buffer(8)]],
                                 uint channel [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (channel >= GH_MAMBA_INNER) return;
    uint head = channel / GH_MAMBA_HEAD_DIM;
    float skip = d[head];
    uint b_at = mamba_b_offset(head) + lane * GH_MAMBA_STATE_PER_LANE;
    device StateVec *s = (device StateVec *)(state + (ulong)channel * GH_MAMBA_STATE + lane * GH_MAMBA_STATE_PER_LANE);
    StateVec value = *s;
    for (uint t = 0; t < p.n; ++t) {
        device const float *row = conv + (ulong)t * GH_MAMBA_CONV_DIM;
        float2 step = steps[(ulong)t * GH_MAMBA_HEADS + head];
        float x = row[channel];
        StateVec b = *(device const StateVec *)(row + b_at);
        StateVec c = *(device const StateVec *)(row + b_at + MAMBA_C_FROM_B);
        value = value * step.y + (step.x * x) * b;
        float sum = simd_sum(dot(value, c));
        if (lane == 0) y[(ulong)t * GH_MAMBA_INNER + channel] = sum + skip * x;
    }
    *s = value;
}
#else
kernel void gh_mamba_ssm_batched(uint i [[thread_position_in_grid]]) {}
#endif

#if !GH_MAMBA1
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
#else
kernel void gh_mamba_norm_batched(uint i [[thread_position_in_grid]]) {}
#endif

kernel void gh_kv_append_batched(device half *cache [[buffer(0)]], device const half *key [[buffer(1)]],
                                 device const half *value [[buffer(2)]], constant Params &p [[buffer(8)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, t = gid.y;
    if (i >= GH_KV_CACHE_VALUES || t >= p.n) return;
    cache[cache_index(p.slot, p.position + t) + i] =
        i < GH_KV_WIDTH ? key[(ulong)t * GH_KV_WIDTH + i] : value[(ulong)t * GH_KV_WIDTH + i - GH_KV_WIDTH];
}

/* Causal attention for every (head, token) of the chunk: one SIMD group each,
 * the lanes sharing the head's dimensions four at a time (one or two float4
 * per lane), with a running softmax. */
constant uint ATTENTION_CHUNKS = GH_HEAD_DIM / 4;
constant uint ATTENTION_PER_LANE = (ATTENTION_CHUNKS + 31) / 32;
kernel void gh_attention_batched(device half *out [[buffer(0)]], device const half *q [[buffer(1)]],
                                 device const half *cache [[buffer(2)]], constant Params &p [[buffer(8)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint head = group.x, t = group.y;
    if (head >= GH_HEADS || t >= p.n) return;
    uint kv = (head / (GH_HEADS / GH_KV_HEADS)) * GH_HEAD_DIM;
    ulong at = (ulong)t * GH_ATTENTION_WIDTH + head * GH_HEAD_DIM;
    float4 query[ATTENTION_PER_LANE], sum[ATTENTION_PER_LANE];
    for (uint j = 0; j < ATTENTION_PER_LANE; ++j) {
        uint chunk = lane + 32 * j;
        query[j] = chunk < ATTENTION_CHUNKS ? float4(*(device const half4 *)(q + at + chunk * 4)) : float4(0.0f);
        sum[j] = float4(0.0f);
    }
    float maximum = -INFINITY, denominator = 0.0f;
    ulong visible = p.position + t + 1;
    for (ulong token = 0; token < visible; ++token) {
        device const half *row = cache + cache_index(p.slot, token);
        float partial = 0.0f;
        for (uint j = 0; j < ATTENTION_PER_LANE; ++j) {
            uint chunk = lane + 32 * j;
            if (chunk < ATTENTION_CHUNKS) partial += dot(query[j], float4(*(device const half4 *)(row + kv + chunk * 4)));
        }
        float score = simd_sum(partial) * GH_ATTENTION_SCALE;
        float next = max(maximum, score);
        float keep = exp(maximum - next), weight = exp(score - next);
        denominator = denominator * keep + weight;
        for (uint j = 0; j < ATTENTION_PER_LANE; ++j) {
            uint chunk = lane + 32 * j;
            if (chunk < ATTENTION_CHUNKS)
                sum[j] = sum[j] * keep + weight * float4(*(device const half4 *)(row + GH_KV_WIDTH + kv + chunk * 4));
        }
        maximum = next;
    }
    for (uint j = 0; j < ATTENTION_PER_LANE; ++j) {
        uint chunk = lane + 32 * j;
        if (chunk < ATTENTION_CHUNKS) *(device half4 *)(out + at + chunk * 4) = half4(sum[j] / denominator);
    }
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
