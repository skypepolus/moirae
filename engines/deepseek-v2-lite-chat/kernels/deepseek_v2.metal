#include <metal_stdlib>
#if defined(DEEPSEEK_V2_METAL4)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#include "moirae_kquant.metal"

constant uint HIDDEN = 2048, HEADS = 16, NOPE = 128, ROPE = 64, VALUE = 128;
constant uint LATENT = 512, CACHE_VALUES = 576, EXPERTS = 64, TOPK = 6;
constant float YARN_ATTENTION_SCALE =
    (1.0f + 0.1f * 0.707f * 3.6888794541f) *
    (1.0f + 0.1f * 0.707f * 3.6888794541f);

/* ---- Q8_0 weights -----------------------------------------------------------
 * GGML Q8_0: blocks of 32 values stored as an FP16 scale followed by 32 signed
 * bytes (34 bytes per block), value = scale x byte. Every matrix row here is a
 * whole number of blocks. Norm gains, the router and KV-B stay FP16. */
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

kernel void deepseek_v2_embed_q8(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                         device const uint *token [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < HIDDEN) out[i] = half(q8_value(weights, (ulong)token[0] * HIDDEN + i));
}

kernel void deepseek_v2_gemv_q8(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                        device const uchar *weights [[buffer(2)]], constant uint &rows [[buffer(3)]],
                        constant uint &cols [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    ulong first = (ulong)row * (cols / 32);
    float sum = 0.0f;
    for (uint col = lane * 4; col < cols; col += width * 4) {
        ulong block = first + col / 32;
        float4 w = float4(*(device const packed_char4 *)(q8_values(weights, block) + col % 32));
        sum += q8_scale(weights, block) * dot(w, float4(*(device const half4 *)(in + col)));
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) out[row] = half(partial[0]);
}

/* `offsets` holds byte offsets of each expert's gate, up and down matrices. */
kernel void deepseek_v2_moe_gate_up_q8(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                               device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                               device const ulong *offsets [[buffer(4)]], constant uint &layer [[buffer(5)]],
                               uint index [[thread_position_in_grid]]) {
    if (index >= TOPK * 1408u) return;
    uint route = index / 1408u, neuron = index % 1408u, expert = ids[route];
    ulong base = ((ulong)layer * EXPERTS + expert) * 3;
    float g = q8_row_dot(weights + offsets[base], (ulong)neuron * (HIDDEN / 32), in, HIDDEN);
    float u = q8_row_dot(weights + offsets[base + 1], (ulong)neuron * (HIDDEN / 32), in, HIDDEN);
    out[index] = half((g / (1.0f + exp(-g))) * u);
}

kernel void deepseek_v2_moe_down_q8(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                            device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                            device const half *route_weights [[buffer(4)]], device const ulong *offsets [[buffer(5)]],
                            constant uint &layer [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    if (row >= HIDDEN) return;
    float sum = 0.0f;
    for (uint k = lane; k < TOPK * 1408u; k += width) {
        uint route = k / 1408u, neuron = k % 1408u, expert = ids[route];
        ulong down = offsets[((ulong)layer * EXPERTS + expert) * 3 + 2];
        sum += float(route_weights[route]) * q8_value(weights + down, (ulong)row * 1408u + neuron) * float(intermediate[k]);
    }
    sum = simd_sum(sum); threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) out[row] = half(partial[0]);
}

/* ---- Q4_K / Q6_K weights (see moirae_kquant.metal) --------------------------- */
kernel void deepseek_v2_embed_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                        device const uint *token [[buffer(2)]], constant uint &type [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < HIDDEN) out[i] = half(kq_value(weights, type, (ulong)token[0] * HIDDEN + i));
}

/* One threadgroup per row; lanes split the row's groups of 32 weights. */
kernel void deepseek_v2_gemv_k(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                       device const uchar *weights [[buffer(2)]], constant uint &rows [[buffer(3)]],
                       constant uint &cols [[buffer(4)]], constant uint &type [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                       uint width [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    float sum = 0.0f;
    for (uint group = lane; group < cols / 32; group += width)
        sum += kq_dot32(weights, type, (ulong)row * cols + group * 32, in + group * 32);
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void deepseek_v2_moe_gate_up_k(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                              device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                              device const ulong *offsets [[buffer(4)]], constant uint &layer [[buffer(5)]],
                              constant uint &type [[buffer(6)]], uint index [[thread_position_in_grid]]) {
    if (index >= TOPK * 1408u) return;
    uint route = index / 1408u, neuron = index % 1408u, expert = ids[route];
    ulong base = ((ulong)layer * EXPERTS + expert) * 3;
    float g = 0.0f, u = 0.0f;
    for (uint group = 0; group < HIDDEN / 32; ++group) {
        ulong at = (ulong)neuron * HIDDEN + group * 32;
        g += kq_dot32(weights + offsets[base], type, at, in + group * 32);
        u += kq_dot32(weights + offsets[base + 1], type, at, in + group * 32);
    }
    out[index] = half((g / (1.0f + exp(-g))) * u);
}

/* One threadgroup per output row; lanes split the (route, group of 32) pairs. */
kernel void deepseek_v2_moe_down_k(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                           device const uchar *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                           device const half *route_weights [[buffer(4)]], device const ulong *offsets [[buffer(5)]],
                           constant uint &layer [[buffer(6)]], constant uint &type [[buffer(7)]],
                           uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                           uint width [[threads_per_threadgroup]]) {
    if (row >= HIDDEN) return;
    const uint groups = 1408u / 32;
    float sum = 0.0f;
    for (uint k = lane; k < TOPK * groups; k += width) {
        uint route = k / groups, group = k % groups, expert = ids[route];
        ulong down = offsets[((ulong)layer * EXPERTS + expert) * 3 + 2];
        sum += float(route_weights[route]) *
               kq_dot32(weights + down, type, (ulong)row * 1408u + group * 32, intermediate + route * 1408u + group * 32);
    }
    sum = simd_sum(sum); threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) out[row] = half(partial[0]);
}

kernel void deepseek_v2_embed(device half *out [[buffer(0)]], device const half *weights [[buffer(1)]],
                              device const uint *token [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < HIDDEN) out[i] = weights[(ulong)token[0] * HIDDEN + i];
}

kernel void deepseek_v2_gemv(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                              device const half *weights [[buffer(2)]], constant uint &rows [[buffer(3)]],
                              constant uint &cols [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    float sum = 0.0f;
    device const half *row_weights = weights + (ulong)row * cols;
    for (uint col = lane * 4; col < cols; col += width * 4) {
        half4 w = *(device const half4 *)(row_weights + col);
        half4 x = *(device const half4 *)(in + col);
        sum += dot(float4(w), float4(x));
    }
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) out[row] = half(partial[0]);
}

kernel void deepseek_v2_rmsnorm(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                device const half *weight [[buffer(2)]], constant uint &n [[buffer(3)]],
                                constant float &eps [[buffer(4)]], uint lane [[thread_index_in_threadgroup]],
                                uint width [[threads_per_threadgroup]]) {
    float sum = 0.0f;
    for (uint i = lane; i < n; i += width) sum += float(in[i]) * float(in[i]);
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(partial[0] / float(n) + eps);
    for (uint i = lane; i < n; i += width)
        out[i] = half(float(in[i]) * scale * float(weight[i]));
}

kernel void deepseek_v2_residual(device half *a [[buffer(0)]], device const half *b [[buffer(1)]],
                                 constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) a[i] = half(float(a[i]) + float(b[i]));
}

kernel void deepseek_v2_swiglu(device half *out [[buffer(0)]], device const half *gate [[buffer(1)]],
                                device const half *up [[buffer(2)]], constant uint &n [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i < n) {
        float x = float(gate[i]);
        out[i] = half((x / (1.0f + exp(-x))) * float(up[i]));
    }
}

/* Reference YaRN: high frequencies stay unscaled, low frequencies are divided
 * by the factor. config mscale and mscale_all_dim are both .707, so the
 * cos/sin multiplier is 1. */
static inline float yarn_angle(uint pair, ulong position) {
    float low = floor(float(ROPE) * log(4096.0f / (32.0f * 6.28318530718f)) / (2.0f * log(10000.0f)));
    float high = ceil(float(ROPE) * log(4096.0f / 6.28318530718f) / (2.0f * log(10000.0f)));
    float ramp = clamp((float(pair) - low) / max(high - low, 0.001f), 0.0f, 1.0f);
    float inv = pow(10000.0f, -2.0f * float(pair) / float(ROPE));
    return float(position) * (inv * (1.0f - ramp) + inv / 40.0f * ramp);
}

kernel void deepseek_v2_yarn_rope(device half *q_out [[buffer(0)]], device const half *q [[buffer(1)]],
                                  device half *key_out [[buffer(2)]], device const half *key [[buffer(3)]],
                                  constant ulong &position [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= HEADS * (NOPE + ROPE)) return;
    uint group = i / (NOPE + ROPE), dim = i % (NOPE + ROPE);
    if (dim < NOPE) {
        q_out[i] = q[i];
        return;
    }
    uint rope_dim = dim - NOPE, pair = rope_dim % (ROPE / 2);
    float angle = yarn_angle(pair, position), c = cos(angle), s = sin(angle);
    /* Reference layout: interleaved input pairs (2p, 2p+1) rotate into halves (p, p+32). */
    uint source = pair * 2;
    device const half *q_rope = q + group * (NOPE + ROPE) + NOPE;
    float q0 = float(q_rope[source]), q1 = float(q_rope[source + 1]);
    q_out[i] = rope_dim < ROPE / 2 ? half(q0 * c - q1 * s) : half(q1 * c + q0 * s);
    if (group == 0 && rope_dim < ROPE) {
        float k0 = float(key[source]), k1 = float(key[source + 1]);
        key_out[rope_dim] = rope_dim < ROPE / 2 ? half(k0 * c - k1 * s) : half(k1 * c + k0 * s);
    }
}

kernel void deepseek_v2_mla_cache_append(device half *cache [[buffer(0)]], device const half *latent [[buffer(1)]],
                                         device const half *rope_key [[buffer(2)]], constant uint &layer [[buffer(3)]],
                                         constant ulong &token [[buffer(4)]], constant uint &context [[buffer(5)]],
                                         uint i [[thread_position_in_grid]]) {
    if (i < CACHE_VALUES) {
        ulong base = ((ulong)layer * context + token) * CACHE_VALUES;
        cache[base + i] = i < LATENT ? latent[i] : rope_key[i - LATENT];
    }
}

/* MLA absorption: q_abs[h,z] = sum_d q_nope[h,d] * K_up[h,d,z]. */
kernel void deepseek_v2_mla_absorb(device half *q_abs [[buffer(0)]], device const half *q [[buffer(1)]],
                                   device const half *kv_b [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= HEADS * LATENT) return;
    uint h = index / LATENT, z = index % LATENT; float sum = 0.0f;
    for (uint d = 0; d < NOPE; ++d)
        sum += float(q[h * (NOPE + ROPE) + d]) * float(kv_b[(ulong)(h * (NOPE + VALUE) + d) * LATENT + z]);
    q_abs[index] = half(sum);
}

kernel void deepseek_v2_mla_scores(device float *scores [[buffer(0)]], device const half *q_abs [[buffer(1)]],
                                   device const half *q [[buffer(2)]], device const half *cache [[buffer(3)]],
                                   constant uint &layer [[buffer(4)]], constant ulong &count [[buffer(5)]],
                                   constant uint &context [[buffer(6)]], uint index [[thread_position_in_grid]]) {
    if (index >= HEADS * count) return;
    uint h = index / count; ulong t = index % count;
    device const half *c = cache + ((ulong)layer * context + t) * CACHE_VALUES;
    float score = 0.0f;
    for (uint z = 0; z < LATENT; ++z) score += float(q_abs[h * LATENT + z]) * float(c[z]);
    for (uint d = 0; d < ROPE; ++d) score += float(q[h * (NOPE + ROPE) + NOPE + d]) * float(c[LATENT + d]);
    scores[(ulong)h * context + t] =
        score * rsqrt(192.0f) * YARN_ATTENTION_SCALE;
}

kernel void deepseek_v2_mla_softmax(device float *scores [[buffer(0)]], constant ulong &count [[buffer(1)]],
                                    constant uint &context [[buffer(2)]], uint h [[thread_position_in_grid]]) {
    if (h >= HEADS) return;
    device float *row = scores + (ulong)h * context; float maximum = -INFINITY;
    for (ulong t = 0; t < count; ++t) maximum = max(maximum, row[t]);
    float denom = 0.0f;
    for (ulong t = 0; t < count; ++t) { row[t] = exp(row[t] - maximum); denom += row[t]; }
    for (ulong t = 0; t < count; ++t) row[t] /= denom;
}

kernel void deepseek_v2_mla_latent_attention(device half *out [[buffer(0)]], device const float *scores [[buffer(1)]],
                                             device const half *cache [[buffer(2)]], constant uint &layer [[buffer(3)]],
                                             constant ulong &count [[buffer(4)]], constant uint &context [[buffer(5)]],
                                             uint index [[thread_position_in_grid]]) {
    if (index >= HEADS * LATENT) return;
    uint h = index / LATENT, z = index % LATENT; float sum = 0.0f;
    device const float *row = scores + (ulong)h * context;
    for (ulong t = 0; t < count; ++t)
        sum += row[t] * float(cache[((ulong)layer * context + t) * CACHE_VALUES + z]);
    out[index] = half(sum);
}

kernel void deepseek_v2_mla_value_project(device half *out [[buffer(0)]], device const half *latent [[buffer(1)]],
                                          device const half *kv_b [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index >= HEADS * VALUE) return;
    uint h = index / VALUE, d = index % VALUE; float sum = 0.0f;
    /* KV-B rows are per head: 128 K rows followed by 128 V rows. */
    uint row = h * (NOPE + VALUE) + NOPE + d;
    for (uint z = 0; z < LATENT; ++z) sum += float(kv_b[(ulong)row * LATENT + z]) * float(latent[h * LATENT + z]);
    out[index] = half(sum);
}

kernel void deepseek_v2_route_top6(device const half *logits [[buffer(0)]], device ushort *indices [[buffer(1)]],
                                   device half *weights [[buffer(2)]], uint lane [[thread_position_in_grid]]) {
    if (lane) return;
    float p[EXPERTS], maximum = -INFINITY, denominator = 0.0f;
    for (uint e = 0; e < EXPERTS; ++e) maximum = max(maximum, float(logits[e]));
    for (uint e = 0; e < EXPERTS; ++e) { p[e] = exp(float(logits[e]) - maximum); denominator += p[e]; }
    for (uint i = 0; i < TOPK; ++i) {
        float best = -INFINITY; ushort selected = 0;
        for (ushort e = 0; e < EXPERTS; ++e) {
            bool used = false; for (uint j = 0; j < i; ++j) used |= indices[j] == e;
            if (!used && p[e] > best) { best = p[e]; selected = e; }
        }
        indices[i] = selected; weights[i] = half(best / denominator);
    }
}

kernel void deepseek_v2_moe_gate_up(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                    device const half *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                                    device const ulong *offsets [[buffer(4)]], constant uint &layer [[buffer(5)]],
                                    uint index [[thread_position_in_grid]]) {
    if (index >= TOPK * 1408) return;
    uint route = index / 1408, neuron = index % 1408, expert = ids[route];
    ulong base = ((ulong)layer * EXPERTS + expert) * 3, gate = offsets[base], up = offsets[base + 1];
    device const half *gw = weights + gate / sizeof(half), *uw = weights + up / sizeof(half);
    float g = 0.0f, u = 0.0f;
    for (uint d = 0; d < HIDDEN; ++d) { float x = float(in[d]); g += float(gw[(ulong)neuron * HIDDEN + d]) * x; u += float(uw[(ulong)neuron * HIDDEN + d]) * x; }
    out[index] = half((g / (1.0f + exp(-g))) * u);
}

kernel void deepseek_v2_moe_down(device half *out [[buffer(0)]], device const half *intermediate [[buffer(1)]],
                                 device const half *weights [[buffer(2)]], device const ushort *ids [[buffer(3)]],
                                 device const half *route_weights [[buffer(4)]], device const ulong *offsets [[buffer(5)]],
                                 constant uint &layer [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]], uint width [[threads_per_threadgroup]]) {
    if (row >= HIDDEN) return;
    float sum = 0.0f;
    for (uint k = lane; k < TOPK * 1408; k += width) {
        uint route = k / 1408, neuron = k % 1408, expert = ids[route];
        ulong down = offsets[((ulong)layer * EXPERTS + expert) * 3 + 2];
        sum += float(route_weights[route]) * float(weights[down / sizeof(half) + (ulong)row * 1408 + neuron]) * float(intermediate[k]);
    }
    sum = simd_sum(sum); threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) out[row] = half(partial[0]);
}

/* One threadgroup; every lane scans a stride of the logits. Ties go to the lowest index. */
kernel void deepseek_v2_argmax(device uint *out [[buffer(0)]], device const half *logits [[buffer(1)]],
                               constant uint &n [[buffer(2)]], uint lane [[thread_index_in_threadgroup]],
        uint width [[threads_per_threadgroup]]) {
    threadgroup float best_value[256];
    threadgroup uint best_index[256];
    float best = -INFINITY; uint index = 0xFFFFFFFFu;
    for (uint i = lane; i < n; i += width) if (float(logits[i]) > best) { best = float(logits[i]); index = i; }
    best_value[lane] = best; best_index[lane] = index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) return;
    for (uint l = 1; l < width; ++l)
        if (best_value[l] > best || (best_value[l] == best && best_index[l] < index)) {
            best = best_value[l]; index = best_index[l];
        }
    out[0] = index;
}

/* ---- Batched prefill ----------------------------------------------------
 * These kernels process a chunk of prompt tokens at once. Shared parameters
 * mirror DeepseekV2Batch in include/deepseek_v2_metal.h. */
struct BatchParams {
    ulong position; /* history position of the chunk's first token */
    uint tokens;    /* tokens in the chunk (or GEMM rows) */
    uint layer;
    uint rows;      /* kernel-specific: vector length or GEMM outputs */
    uint cols;      /* kernel-specific: input stride or GEMM inner size */
    uint count;     /* cached tokens visible at the end of the chunk */
    float scale;
};
constant uint CONTEXT = 131072, Q_DIM = 3072, CACHE_Q = 576;

kernel void deepseek_v2_embed_batched_q8(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                 device const uint *tokens [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= HIDDEN || gid.y >= p.tokens) return;
    out[(ulong)gid.y * HIDDEN + gid.x] = half(q8_value(weights, (ulong)tokens[gid.y] * HIDDEN + gid.x));
}

/* Writes rows x cols FP16 values for the batched matrix product to read. */
kernel void deepseek_v2_dequantize(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                           constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint block = gid.x;
    if (block >= p.rows * (p.cols / 32)) return;
    float scale = q8_scale(weights, block);
    device const char *q = q8_values(weights, block);
    device half *o = out + (ulong)block * 32;
    for (uint i = 0; i < 32; ++i) o[i] = half(scale * float(q[i]));
}

/* For the two K-quant kernels below, p.count carries the GGML type. */
kernel void deepseek_v2_embed_batched_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                device const uint *tokens [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= HIDDEN || gid.y >= p.tokens) return;
    out[(ulong)gid.y * HIDDEN + gid.x] = half(kq_value(weights, p.count, (ulong)tokens[gid.y] * HIDDEN + gid.x));
}

/* Writes rows x cols FP16 values for the batched matrix product to read; one thread per 32 weights. */
kernel void deepseek_v2_dequantize_k(device half *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                             constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint group = gid.x;
    if (group >= p.rows * (p.cols / 32)) return;
    float w[32];
    kq_decode32(weights, p.count, (ulong)group * 32, w);
    device half *o = out + (ulong)group * 32;
    for (uint i = 0; i < 32; ++i) o[i] = half(w[i]);
}

kernel void deepseek_v2_embed_batched(device half *out [[buffer(0)]], device const half *weights [[buffer(1)]],
                                      device const uint *tokens [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= HIDDEN || gid.y >= p.tokens) return;
    out[(ulong)gid.y * HIDDEN + gid.x] = weights[(ulong)tokens[gid.y] * HIDDEN + gid.x];
}

/* One threadgroup per token; rows = vector length, cols = input row stride. */
kernel void deepseek_v2_rmsnorm_batched(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                        device const half *weight [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                                        uint width [[threads_per_threadgroup]]) {
    uint n = p.rows;
    device const half *x = in + (ulong)row * p.cols;
    device half *y = out + (ulong)row * n;
    float sum = 0.0f;
    for (uint i = lane; i < n; i += width) sum += float(x[i]) * float(x[i]);
    sum = simd_sum(sum);
    threadgroup float partial[8];
    if ((lane & 31) == 0) partial[lane >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { float total = 0.0f; for (uint i = 0; i < (width + 31) / 32; ++i) total += partial[i]; partial[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(partial[0] / float(n) + 1e-6f);
    for (uint i = lane; i < n; i += width) y[i] = half(float(x[i]) * scale * float(weight[i]));
}

kernel void deepseek_v2_yarn_rope_batched(device half *q_out [[buffer(0)]], device const half *q [[buffer(1)]],
                                          device half *key_out [[buffer(2)]], device const half *kv_a [[buffer(3)]],
                                          constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, m = gid.y;
    if (i >= Q_DIM || m >= p.tokens) return;
    ulong base = (ulong)m * Q_DIM;
    uint head = i / (NOPE + ROPE), dim = i % (NOPE + ROPE);
    if (dim < NOPE) { q_out[base + i] = q[base + i]; return; }
    uint rope_dim = dim - NOPE, pair = rope_dim % (ROPE / 2), source = pair * 2;
    float angle = yarn_angle(pair, p.position + m), c = cos(angle), s = sin(angle);
    device const half *q_rope = q + base + head * (NOPE + ROPE) + NOPE;
    float q0 = float(q_rope[source]), q1 = float(q_rope[source + 1]);
    q_out[base + i] = rope_dim < ROPE / 2 ? half(q0 * c - q1 * s) : half(q1 * c + q0 * s);
    if (head == 0) {
        device const half *key = kv_a + (ulong)m * CACHE_VALUES + LATENT;
        float k0 = float(key[source]), k1 = float(key[source + 1]);
        key_out[(ulong)m * ROPE + rope_dim] = rope_dim < ROPE / 2 ? half(k0 * c - k1 * s) : half(k1 * c + k0 * s);
    }
}

kernel void deepseek_v2_mla_cache_append_batched(device half *cache [[buffer(0)]], device const half *latent [[buffer(1)]],
                                                 device const half *rope_key [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, m = gid.y;
    if (i >= CACHE_VALUES || m >= p.tokens) return;
    ulong base = ((ulong)p.layer * CONTEXT + p.position + m) * CACHE_VALUES;
    cache[base + i] = i < LATENT ? latent[(ulong)m * LATENT + i] : rope_key[(ulong)m * ROPE + i - LATENT];
}

/* Builds the 576-wide attention query per (token, head): absorbed K-up
 * projection followed by the rotated RoPE part. */
kernel void deepseek_v2_mla_absorb_batched(device half *out [[buffer(0)]], device const half *rope_q [[buffer(1)]],
                                           device const half *kv_b [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= CACHE_Q || row >= p.tokens * HEADS) return;
    uint m = row / HEADS, h = row % HEADS;
    device const half *q = rope_q + (ulong)m * Q_DIM + h * (NOPE + ROPE);
    if (j >= LATENT) { out[(ulong)row * CACHE_Q + j] = q[NOPE + j - LATENT]; return; }
    float sum = 0.0f;
    for (uint d = 0; d < NOPE; ++d)
        sum += float(q[d]) * float(kv_b[(ulong)(h * (NOPE + VALUE) + d) * LATENT + j]);
    out[(ulong)row * CACHE_Q + j] = half(sum);
}

/* Causal softmax per (token, head). Positions after the token are written as
 * zero so the following matrix multiply can run over the whole chunk. */
kernel void deepseek_v2_mla_softmax_batched(device half *probabilities [[buffer(0)]], device const float *scores [[buffer(1)]],
                                            constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    if (row >= p.tokens * HEADS) return;
    ulong count = p.position + row / HEADS + 1;
    device const float *in = scores + (ulong)row * p.count;
    device half *out = probabilities + (ulong)row * p.count;
    float maximum = -INFINITY, denominator = 0.0f;
    for (ulong t = 0; t < count; ++t) maximum = max(maximum, in[t]);
    for (ulong t = 0; t < count; ++t) denominator += exp(in[t] - maximum);
    for (ulong t = 0; t < count; ++t) out[t] = half(exp(in[t] - maximum) / denominator);
    for (ulong t = count; t < p.count; ++t) out[t] = 0.0h;
}

/* Latent cache rows [t][z] -> [z][t] so the weighted sum is a plain GEMM. */
kernel void deepseek_v2_mla_latent_transpose(device half *out [[buffer(0)]], device const half *cache [[buffer(1)]],
                                             constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint t = gid.x, z = gid.y;
    if (t >= p.count || z >= LATENT) return;
    out[(ulong)z * p.count + t] = cache[((ulong)p.layer * CONTEXT + t) * CACHE_VALUES + z];
}

kernel void deepseek_v2_mla_value_project_batched(device half *out [[buffer(0)]], device const half *latent [[buffer(1)]],
                                                  device const half *kv_b [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                                  uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, m = gid.y;
    if (i >= HIDDEN || m >= p.tokens) return;
    uint h = i / VALUE, d = i % VALUE;
    device const half *weights = kv_b + (ulong)(h * (NOPE + VALUE) + NOPE + d) * LATENT;
    device const half *x = latent + ((ulong)m * HEADS + h) * LATENT;
    float sum = 0.0f;
    for (uint z = 0; z < LATENT; z += 4)
        sum += dot(float4(*(device const half4 *)(weights + z)), float4(*(device const half4 *)(x + z)));
    out[(ulong)m * HIDDEN + i] = half(sum);
}

kernel void deepseek_v2_route_top6_batched(device const half *logits [[buffer(0)]], device ushort *indices [[buffer(1)]],
                                           device half *weights [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    uint m = gid.x;
    if (m >= p.tokens) return;
    device const half *row = logits + (ulong)m * EXPERTS;
    float probability[EXPERTS], maximum = -INFINITY, denominator = 0.0f;
    for (uint e = 0; e < EXPERTS; ++e) maximum = max(maximum, float(row[e]));
    for (uint e = 0; e < EXPERTS; ++e) { probability[e] = exp(float(row[e]) - maximum); denominator += probability[e]; }
    ushort chosen[TOPK];
    for (uint i = 0; i < TOPK; ++i) {
        float best = -INFINITY; ushort selected = 0;
        for (ushort e = 0; e < EXPERTS; ++e) {
            bool used = false; for (uint j = 0; j < i; ++j) used |= chosen[j] == e;
            if (!used && probability[e] > best) { best = probability[e]; selected = e; }
        }
        chosen[i] = selected;
        indices[(ulong)m * TOPK + i] = selected;
        weights[(ulong)m * TOPK + i] = half(best / denominator);
    }
}

/* Copies each routed (token, expert) pair's input row; pairs are sorted by expert. */
kernel void deepseek_v2_moe_gather(device half *out [[buffer(0)]], device const half *in [[buffer(1)]],
                                   device const uint *pair_token [[buffer(2)]], constant BatchParams &p [[buffer(8)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= HIDDEN || gid.y >= p.tokens * TOPK) return;
    out[(ulong)gid.y * HIDDEN + gid.x] = in[(ulong)pair_token[gid.y] * HIDDEN + gid.x];
}

kernel void deepseek_v2_moe_scatter(device half *out [[buffer(0)]], device const half *expert_out [[buffer(1)]],
                                    device const half *route_weights [[buffer(2)]], device const uint *pair_position [[buffer(3)]],
                                    constant BatchParams &p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, m = gid.y;
    if (d >= HIDDEN || m >= p.tokens) return;
    float sum = 0.0f;
    for (uint r = 0; r < TOPK; ++r)
        sum += float(route_weights[(ulong)m * TOPK + r]) *
               float(expert_out[(ulong)pair_position[(ulong)m * TOPK + r] * HIDDEN + d]);
    out[(ulong)m * HIDDEN + d] = half(sum);
}

#if defined(DEEPSEEK_V2_METAL4)
/* C[tokens, rows] = scale * A[tokens, cols] x W[rows, cols]^T using the Metal 4
 * tensor matmul, reading weights directly from device memory. */
#define DEEPSEEK_V2_GEMM(NAME, OUT_TYPE) \
kernel void NAME(device OUT_TYPE *C [[buffer(0)]], device half *A [[buffer(1)]], device half *W [[buffer(2)]], \
                 constant BatchParams &p [[buffer(8)]], threadgroup char *shared [[threadgroup(0)]], \
                 uint2 tg_pos [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) { \
    constexpr uint TOKEN_TILE = 64; \
    constexpr uint OUTPUT_TILE = 64; \
    constexpr uint K_TILE = 32; \
    constexpr uint THREADS = 128; \
    uint M = p.tokens, N = p.rows, K = p.cols; \
    uint token_base = tg_pos.x * TOKEN_TILE; \
    uint output_base = tg_pos.y * OUTPUT_TILE; \
    if (token_base >= M || output_base >= N) return; \
    uint token_count = min(TOKEN_TILE, M - token_base); \
    uint output_count = min(OUTPUT_TILE, N - output_base); \
    threadgroup float *shared_output = (threadgroup float *)shared; \
    auto weights_shape = tensor(W + (ulong)output_base * K, dextents<int32_t, 2>(K, output_count), \
                                array<int, 2>({1, int(K)})); \
    auto activations_shape = tensor(A + (ulong)token_base * K, dextents<int32_t, 2>(K, token_count), \
                                    array<int, 2>({1, int(K)})); \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            TOKEN_TILE, OUTPUT_TILE, static_cast<int>(dynamic_extent), false, true, true, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        execution_simdgroups<4>> multiply; \
    auto result = multiply.get_destination_cooperative_tensor< \
        decltype(activations_shape), decltype(weights_shape), float>(); \
    for (uint k_base = 0; k_base < K; k_base += K_TILE) { \
        uint k_count = min(K_TILE, K - k_base); \
        auto weights_tile = tensor(W + (ulong)output_base * K + k_base, \
                                   dextents<int32_t, 2>(k_count, output_count), array<int, 2>({1, int(K)})); \
        auto activations_tile = tensor(A + (ulong)token_base * K + k_base, \
                                       dextents<int32_t, 2>(k_count, token_count), array<int, 2>({1, int(K)})); \
        multiply.run(activations_tile, weights_tile, result); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    auto output_tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>( \
        shared_output, dextents<int32_t, 2>(output_count, token_count), array<int, 2>({1, int(OUTPUT_TILE)})); \
    result.store(output_tile); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = tid; i < token_count * output_count; i += THREADS) { \
        uint token = i / output_count, row = i % output_count; \
        C[(ulong)(token_base + token) * N + output_base + row] = \
            OUT_TYPE(shared_output[token * OUTPUT_TILE + row] * p.scale); \
    } \
}
DEEPSEEK_V2_GEMM(deepseek_v2_gemm_f16, half)
DEEPSEEK_V2_GEMM(deepseek_v2_gemm_f32, float)
#endif
