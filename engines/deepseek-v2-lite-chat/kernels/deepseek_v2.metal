#include <metal_stdlib>
using namespace metal;

constant uint HIDDEN = 2048, HEADS = 16, NOPE = 128, ROPE = 64, VALUE = 128;
constant uint LATENT = 512, CACHE_VALUES = 576, EXPERTS = 64, TOPK = 6;
constant float YARN_ATTENTION_SCALE =
    (1.0f + 0.1f * 0.707f * 3.6888794541f) *
    (1.0f + 0.1f * 0.707f * 3.6888794541f);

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
    float low = floor(float(ROPE) * log(4096.0f / (32.0f * 6.28318530718f)) / (2.0f * log(10000.0f)));
    float high = ceil(float(ROPE) * log(4096.0f / 6.28318530718f) / (2.0f * log(10000.0f)));
    float ramp = clamp((float(pair) - low) / max(high - low, 0.001f), 0.0f, 1.0f);
    float inv = pow(10000.0f, -2.0f * float(pair) / float(ROPE));
    /* Reference YaRN: high frequencies stay unscaled, low frequencies are divided by the factor. */
    inv = inv * (1.0f - ramp) + inv / 40.0f * ramp;
    /* config mscale and mscale_all_dim are both .707, so their YaRN ratio is 1. */
    float angle = float(position) * inv, c = cos(angle), s = sin(angle);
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

kernel void deepseek_v2_argmax(device uint *out [[buffer(0)]], device const half *logits [[buffer(1)]],
                               constant uint &n [[buffer(2)]], uint lane [[thread_position_in_grid]]) {
    if (lane) return;
    float best = -INFINITY; uint index = 0;
    for (uint i = 0; i < n; ++i) if (float(logits[i]) > best) { best = float(logits[i]); index = i; }
    out[0] = index;
}
