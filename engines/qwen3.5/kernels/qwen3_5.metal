#include <metal_stdlib>
using namespace metal;

/*
 * Kernels of the Qwen3.5 hybrid engine (Qwen3.8): Gated DeltaNet and gated full attention. The GEMMs, the
 * RMSNorm, SwiGLU and the residual add are the dense engine's. Every kernel takes its sizes in a constant
 * struct, so one library serves the 27B model and the small test models; ananke/tools/qwen35_export/
 * reference.py is the specification each is tested against (tests/test_qwen3_5_kernels.py).
 *
 * Activations between kernels are half, as in the dense engine; the convolution output, the recurrent state
 * and the convolution state are float. The model's largest activation is far below the FP16 limit (824 in
 * the residual stream, measured on the real weights).
 */

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

/* The sum of `value` over a threadgroup of up to 8 SIMD groups, at every thread. */
static inline float group_sum(float value, uint lane, uint simd_index, uint simd_count, threadgroup float *partial) {
    value = simd_sum(value);
    if (lane == 0) partial[simd_index] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < simd_count; i++) total += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/* ---- Gated DeltaNet: convolution ------------------------------------------------------------------ */

struct ConvParams {
    uint channels;
    uint taps;    /* at most 8 */
    uint tokens;
};

/*
 * Causal depthwise convolution over time of the qkv projection, then SiLU. `state` holds each channel's
 * previous taps - 1 inputs (oldest first), zero at the start of a sequence, and is left holding the last
 * taps - 1 inputs. out[t][c] = silu(sum_k weight[c][k] * x[t - (taps - 1) + k][c]). One thread per channel
 * walks the tokens in order.
 */
kernel void q35_conv_silu(device float *out [[buffer(0)]], device const half *in [[buffer(1)]],
                          device float *state [[buffer(2)]], device const float *weight [[buffer(3)]],
                          constant ConvParams &p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    const uint history = p.taps - 1;
    float window[8];
    for (uint i = 0; i < history; i++) window[i] = state[c * history + i];
    device const float *w = weight + c * p.taps;
    for (uint t = 0; t < p.tokens; t++) {
        float x = float(in[t * p.channels + c]);
        float sum = w[history] * x;
        for (uint k = 0; k < history; k++) sum += w[k] * window[k];
        out[t * p.channels + c] = silu(sum);
        for (uint k = 0; k + 1 < history; k++) window[k] = window[k + 1];
        if (history) window[history - 1] = x;
    }
    for (uint i = 0; i < history; i++) state[c * history + i] = window[i];
}

/* ---- Gated DeltaNet: the delta rule ----------------------------------------------------------------- */

struct DeltaParams {
    uint k_heads;
    uint v_heads;
    uint k_dim;   /* a multiple of 4 */
    uint v_dim;
    uint tokens;
    float eps;    /* of the gated RMSNorm */
};

#define Q35_MAX_DIM 256

/*
 * The gated delta rule for one value head per threadgroup, over `tokens` tokens in order, followed by the
 * gated RMSNorm of its output. The threadgroup has one thread per value column j (at least v_dim, a
 * multiple of 32, at most 256). Per token, with the head's key head kh = h / (v_heads / k_heads):
 *
 *   q, k   = L2-normalized head of the convolution output (q also divided by sqrt(k_dim))
 *   g      = decay[h] * softplus(alpha + dt_bias[h]);  beta = sigmoid(beta_in)
 *   S      = S * exp(g)                     S is [k_dim, v_dim]; thread j owns column j
 *   delta  = (v - S^T k) * beta
 *   S      = S + k delta^T
 *   o      = S^T q
 *   out    = RMSNorm(o) * norm_weight * silu(z)
 *
 * `state` is stored column-major, [v_heads][v_dim][k_dim], so each thread streams one contiguous row.
 * The convolution output is [tokens][q (k_heads * k_dim) | k | v (v_heads * v_dim)].
 */
kernel void q35_delta_rule(device half *out [[buffer(0)]], device float *state [[buffer(1)]],
                           device const float *conv [[buffer(2)]], device const half *alpha [[buffer(3)]],
                           device const half *beta_in [[buffer(4)]], device const half *z [[buffer(5)]],
                           device const float *decay [[buffer(6)]], device const float *dt_bias [[buffer(7)]],
                           device const float *norm_weight [[buffer(8)]], constant DeltaParams &p [[buffer(9)]],
                           uint head [[threadgroup_position_in_grid]], uint j [[thread_position_in_threadgroup]],
                           uint width [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint simd_index [[simdgroup_index_in_threadgroup]]) {
    threadgroup float query[Q35_MAX_DIM], key[Q35_MAX_DIM], partial[8];
    const uint simd_count = (width + 31) / 32;
    const uint key_total = p.k_heads * p.k_dim, value_total = p.v_heads * p.v_dim;
    const uint channels = 2 * key_total + value_total;
    const uint kh = head / (p.v_heads / p.k_heads);
    const bool live = j < p.v_dim;
    device float4 *row = (device float4 *)(state + ((ulong)head * p.v_dim + (live ? j : 0)) * p.k_dim);
    const uint quads = p.k_dim / 4;

    for (uint t = 0; t < p.tokens; t++) {
        device const float *frame = conv + (ulong)t * channels;
        float q = j < p.k_dim ? frame[kh * p.k_dim + j] : 0.0f;
        float k = j < p.k_dim ? frame[key_total + kh * p.k_dim + j] : 0.0f;
        float q_sum = group_sum(q * q, lane, simd_index, simd_count, partial);
        float k_sum = group_sum(k * k, lane, simd_index, simd_count, partial);
        if (j < p.k_dim) {
            query[j] = q / sqrt(q_sum + 1e-6f) / sqrt(float(p.k_dim));
            key[j] = k / sqrt(k_sum + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float o = 0.0f;
        if (live) {
            float g = decay[head] * softplus(float(alpha[t * p.v_heads + head]) + dt_bias[head]);
            float forget = exp(g);
            float beta = sigmoid(float(beta_in[t * p.v_heads + head]));
            float v = frame[2 * key_total + head * p.v_dim + j];
            float memory = 0.0f;
            for (uint i = 0; i < quads; i++) {
                float4 s = row[i] * forget;
                row[i] = s;
                memory += dot(s, float4(key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]));
            }
            float delta = (v - memory) * beta;
            for (uint i = 0; i < quads; i++) {
                float4 s = row[i] + float4(key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]) * delta;
                row[i] = s;
                o += dot(s, float4(query[4 * i], query[4 * i + 1], query[4 * i + 2], query[4 * i + 3]));
            }
        }
        float o_sum = group_sum(o * o, lane, simd_index, simd_count, partial);
        if (live) {
            float scale = 1.0f / sqrt(o_sum / float(p.v_dim) + p.eps);
            float gate = float(z[(ulong)t * value_total + head * p.v_dim + j]);
            out[(ulong)t * value_total + head * p.v_dim + j] = half(o * scale * norm_weight[j] * silu(gate));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ---- A small FP16 matrix product ------------------------------------------------------------------- */

struct DenseParams {
    uint k;
    uint n;
    uint tokens;
};

struct CopyParams {
    uint width;     /* values per row */
    uint rows;
    uint dst_row;   /* first row of dst written */
};

/* dst[dst_row + r][*] = src[r][*] for r < rows: the image features replacing the embeddings of image tokens. */
kernel void q35_copy_rows(device half *dst [[buffer(0)]], device const half *src [[buffer(1)]],
                          constant CopyParams &p [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x >= p.width || id.y >= p.rows) return;
    dst[(ulong)(p.dst_row + id.y) * p.width + id.x] = src[(ulong)id.y * p.width + id.x];
}

/*
 * out[m][n] = sum_k x[m][k] * w[n][k], for FP16 weights whatever the build's precision: the Gated DeltaNet's
 * decay and update-strength projections (n = v_heads) stay FP16, and the dense engine's kernels do not read
 * FP16 weights in a quantized build. One SIMD group per output value.
 */
kernel void q35_dense_f16(device half *out [[buffer(0)]], device const half *x [[buffer(1)]],
                          device const half *w [[buffer(2)]], constant DenseParams &p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = group.x, m = group.y;
    if (n >= p.n || m >= p.tokens) return;
    device const half *row = w + (ulong)n * p.k, *input = x + (ulong)m * p.k;
    float sum = 0.0f;
    for (uint k = lane; k < p.k; k += 32) sum += float(row[k]) * float(input[k]);
    sum = simd_sum(sum);
    if (lane == 0) out[(ulong)m * p.n + n] = half(sum);
}

/* ---- Gated attention ------------------------------------------------------------------------------- */

struct AttnPrepParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint rotary;          /* values rotated at the start of each head; even */
    uint first_position;  /* cache slot of the first token */
    uint tokens;
    uint h_limit;         /* 3 * the row section of the rotary embedding: pairs below it, 1 mod 3, follow the row */
    uint w_limit;         /* 3 * the column section: pairs below it, 2 mod 3, follow the column */
    float eps;
    float theta;
};

/*
 * Per-head RMSNorm and partial rotary embedding of the queries and keys, and the keys' and values' move
 * into the cache. One SIMD group per (token, head): heads [0, heads) are query heads, written to q_out;
 * then kv_heads key heads, written to the key cache; then kv_heads value heads, copied to the value cache.
 * Caches are [position][kv_heads][head_dim]. The rotation pairs value i with value i + rotary / 2.
 *
 * The rotary angle of a token comes from `positions` [token][time, row, column] (int32), the multimodal
 * rotary embedding: pair i turns with the row if i % 3 == 1 and i < h_limit, with the column if i % 3 == 2 and
 * i < w_limit, else with the time. Text has all three equal, whatever the limits.
 */
kernel void q35_attn_prep(device half *q_out [[buffer(0)]], device const half *q_in [[buffer(1)]],
                          device const half *k_in [[buffer(2)]], device const half *v_in [[buffer(3)]],
                          device half *k_cache [[buffer(4)]], device half *v_cache [[buffer(5)]],
                          device const float *q_norm [[buffer(6)]], device const float *k_norm [[buffer(7)]],
                          device const int *positions [[buffer(8)]],
                          constant AttnPrepParams &p [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group.x, which = group.y;
    const uint position = p.first_position + token;
    if (which >= p.heads + 2 * p.kv_heads) return;
    if (which >= p.heads + p.kv_heads) {
        uint kv = which - p.heads - p.kv_heads;
        for (uint d = lane; d < p.head_dim; d += 32)
            v_cache[((ulong)position * p.kv_heads + kv) * p.head_dim + d] = v_in[((ulong)token * p.kv_heads + kv) * p.head_dim + d];
        return;
    }
    const bool is_query = which < p.heads;
    const uint index = is_query ? which : which - p.heads;
    device const half *source = (is_query ? q_in + ((ulong)token * p.heads + index) * p.head_dim
                                          : k_in + ((ulong)token * p.kv_heads + index) * p.head_dim);
    device half *target = (is_query ? q_out + ((ulong)token * p.heads + index) * p.head_dim
                                    : k_cache + ((ulong)position * p.kv_heads + index) * p.head_dim);
    device const float *weight = is_query ? q_norm : k_norm;

    float sum = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32) {
        float x = float(source[d]);
        sum += x * x;
    }
    sum = simd_sum(sum);
    const float scale = 1.0f / sqrt(sum / float(p.head_dim) + p.eps);
    const uint half_rotary = p.rotary / 2;
    for (uint d = lane; d < p.head_dim; d += 32) {
        if (d >= p.rotary) target[d] = half(float(source[d]) * scale * weight[d]);
    }
    const float log_theta = precise::log(p.theta);
    for (uint i = lane; i < half_rotary; i += 32) {
        float first = float(source[i]) * scale * weight[i];
        float second = float(source[i + half_rotary]) * scale * weight[i + half_rotary];
        const uint axis = (i % 3 == 1 && i < p.h_limit) ? 1 : ((i % 3 == 2 && i < p.w_limit) ? 2 : 0);
        float angle = float(positions[token * 3 + axis]) * precise::exp(-log_theta * float(2 * i) / float(p.rotary));
        float c = precise::cos(angle), s = precise::sin(angle);
        target[i] = half(first * c - second * s);
        target[i + half_rotary] = half(second * c + first * s);
    }
}

struct AttnParams {
    uint heads;
    uint kv_heads;
    uint head_dim;        /* a multiple of 32, at most 256 */
    uint first_position;
    uint tokens;
};

/*
 * Causal grouped-query attention with the output gate: out = softmax(q k^T / sqrt(head_dim)) v * sigmoid(gate).
 * One threadgroup of 8 SIMD groups per (token, query head). Each SIMD group walks every eighth key with an
 * online softmax, its lanes holding head_dim / 32 values each; the eight partial results are merged at the
 * end. The caches are [position][kv_heads][head_dim].
 */
kernel void q35_attention(device half *out [[buffer(0)]], device const half *q [[buffer(1)]],
                          device const half *k_cache [[buffer(2)]], device const half *v_cache [[buffer(3)]],
                          device const half *gate [[buffer(4)]], constant AttnParams &p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x, head = group.y;
    const uint per_lane = p.head_dim / 32;
    const uint kv = head / (p.heads / p.kv_heads);
    const uint last = p.first_position + token;
    const float scale = 1.0f / sqrt(float(p.head_dim));
    device const half *query = q + ((ulong)token * p.heads + head) * p.head_dim;

    float qv[8], acc[8];
    for (uint i = 0; i < per_lane; i++) {
        qv[i] = float(query[lane * per_lane + i]) * scale;
        acc[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint pos = sg; pos <= last; pos += 8) {
        device const half *key = k_cache + ((ulong)pos * p.kv_heads + kv) * p.head_dim + lane * per_lane;
        float dot_value = 0.0f;
        for (uint i = 0; i < per_lane; i++) dot_value += qv[i] * float(key[i]);
        float s = simd_sum(dot_value);
        float m_new = max(m, s);
        float old = m == -INFINITY ? 0.0f : exp(m - m_new);
        float w = exp(s - m_new);
        device const half *value = v_cache + ((ulong)pos * p.kv_heads + kv) * p.head_dim + lane * per_lane;
        for (uint i = 0; i < per_lane; i++) acc[i] = acc[i] * old + w * float(value[i]);
        l = l * old + w;
        m = m_new;
    }

    threadgroup float shared_m[8], shared_l[8], shared_acc[8][256];
    if (lane == 0) {
        shared_m[sg] = m;
        shared_l[sg] = l;
    }
    for (uint i = 0; i < per_lane; i++) shared_acc[sg][lane * per_lane + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float big = -INFINITY;
    for (uint s = 0; s < 8; s++) big = max(big, shared_m[s]);
    float total = 0.0f;
    float weights[8];
    for (uint s = 0; s < 8; s++) {
        weights[s] = shared_m[s] == -INFINITY ? 0.0f : exp(shared_m[s] - big);
        total += shared_l[s] * weights[s];
    }
    for (uint i = 0; i < per_lane; i++) {
        uint d = lane * per_lane + i;
        float sum = 0.0f;
        for (uint s = 0; s < 8; s++) sum += shared_acc[s][d] * weights[s];
        ulong at = ((ulong)token * p.heads + head) * p.head_dim + d;
        out[at] = half(sum / total * sigmoid(float(gate[at])));
    }
}

struct SplitParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint first_position;
    uint tokens;
    uint splits;  /* key ranges per (token, head) */
    uint chunk;   /* positions in each range, a multiple of 8 */
};

/*
 * Split-K attention for a few tokens over a long cache (decoding): q35_attention gives each (token, head) one
 * threadgroup, which walks the whole cache by itself: one token keeps 24 of the GPU's threadgroups busy, and the
 * six query heads of a key-value head each read its keys and values over again. Here a threadgroup takes one
 * range of `chunk` positions of one (token, key-value head) and serves all G query heads of the head from a
 * single read; it writes each one's unnormalized partial result (the running maximum m, the sum l and the
 * accumulator, all FP32) to partials[((token * heads + head) * splits + split) * (head_dim + 2)], and
 * q35_attention_merge combines the ranges. A range past the token's last position writes m = -inf, which the
 * merge skips. G (query heads per key-value head) and PL (head_dim / 32) are template parameters, so that
 * the per-lane vectors live in registers; the instances are named q35_attention_split_<G>_<PL>.
 */
template <uint G, uint PL>
static inline void attention_split_body(device float *partials, device const half *q, device const half *k_cache,
                                        device const half *v_cache, constant SplitParams &p, uint3 group, uint lane,
                                        uint sg, threadgroup float *shared_m, threadgroup float *shared_l,
                                        threadgroup float *shared_acc) {
    const uint split = group.x, kv = group.y, token = group.z;
    const uint last = p.first_position + token;
    const uint begin = split * p.chunk, end = min(begin + p.chunk, last + 1);
    const float scale = 1.0f / sqrt(float(p.head_dim));

    float qv[G][PL], acc[G][PL], m[G], l[G];
    for (uint h = 0; h < G; h++) {
        device const half *query = q + ((ulong)token * p.heads + kv * G + h) * p.head_dim + lane * PL;
        for (uint i = 0; i < PL; i++) {
            qv[h][i] = float(query[i]) * scale;
            acc[h][i] = 0.0f;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
    }
    for (uint pos = begin + sg; pos < end; pos += 8) {
        const ulong at = ((ulong)pos * p.kv_heads + kv) * p.head_dim + lane * PL;
        float key[PL], value[PL];
        for (uint i = 0; i < PL; i++) {
            key[i] = float(k_cache[at + i]);
            value[i] = float(v_cache[at + i]);
        }
        for (uint h = 0; h < G; h++) {
            float dot_value = 0.0f;
            for (uint i = 0; i < PL; i++) dot_value += qv[h][i] * key[i];
            const float s = simd_sum(dot_value);
            const float m_new = max(m[h], s);
            const float old = m[h] == -INFINITY ? 0.0f : exp(m[h] - m_new);
            const float w = exp(s - m_new);
            for (uint i = 0; i < PL; i++) acc[h][i] = acc[h][i] * old + w * value[i];
            l[h] = l[h] * old + w;
            m[h] = m_new;
        }
    }

    /* The eight SIMD groups' results are merged one query head at a time through a buffer of 8 rows. */
    if (lane == 0) {
        for (uint h = 0; h < G; h++) {
            shared_m[sg * G + h] = m[h];
            shared_l[sg * G + h] = l[h];
        }
    }
    for (uint h = 0; h < G; h++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < PL; i++) shared_acc[sg * PL * 32 + lane * PL + i] = acc[h][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) continue;
        float big = -INFINITY;
        for (uint s = 0; s < 8; s++) big = max(big, shared_m[s * G + h]);
        float weights[8], total = 0.0f;
        for (uint s = 0; s < 8; s++) {
            weights[s] = shared_m[s * G + h] == -INFINITY ? 0.0f : exp(shared_m[s * G + h] - big);
            total += shared_l[s * G + h] * weights[s];
        }
        device float *slot = partials + (((ulong)token * p.heads + kv * G + h) * p.splits + split) * (p.head_dim + 2);
        if (lane == 0) {
            slot[0] = big;
            slot[1] = total;
        }
        for (uint i = 0; i < PL; i++) {
            const uint d = lane * PL + i;
            float sum = 0.0f;
            for (uint s = 0; s < 8; s++) sum += shared_acc[s * PL * 32 + d] * weights[s];
            slot[2 + d] = sum;
        }
    }
}

#define ATTENTION_SPLIT_KERNEL(G, PL)                                                                            \
    kernel void q35_attention_split_##G##_##PL(                                                                  \
        device float *partials [[buffer(0)]], device const half *q [[buffer(1)]],                                \
        device const half *k_cache [[buffer(2)]], device const half *v_cache [[buffer(3)]],                     \
        constant SplitParams &p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],                    \
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                  \
        threadgroup float shared_m[8 * G], shared_l[8 * G], shared_acc[8 * PL * 32];                             \
        attention_split_body<G, PL>(partials, q, k_cache, v_cache, p, group, lane, sg, shared_m, shared_l,       \
                                    shared_acc);                                                                 \
    }

ATTENTION_SPLIT_KERNEL(6, 8)  /* Qwen3.8-27B: 24 query heads on 4 key-value heads of 256 */
ATTENTION_SPLIT_KERNEL(2, 2)  /* the kernel tests' small dimensions (head size 64) */
ATTENTION_SPLIT_KERNEL(2, 1)  /* the tiny model */

/* One SIMD group per (token, head): out = sum of the ranges' accumulators weighted by exp(m - max m), over the
 * sum of their l likewise, times sigmoid(gate). */
kernel void q35_attention_merge(device half *out [[buffer(0)]], device const float *partials [[buffer(1)]],
                                device const half *gate [[buffer(2)]], constant SplitParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint token = group.x, head = group.y;
    const uint per_lane = p.head_dim / 32;
    device const float *base = partials + ((ulong)token * p.heads + head) * p.splits * (p.head_dim + 2);
    float big = -INFINITY;
    for (uint s = 0; s < p.splits; s++) big = max(big, base[s * (p.head_dim + 2)]);
    float total = 0.0f, acc[8];
    for (uint i = 0; i < per_lane; i++) acc[i] = 0.0f;
    for (uint s = 0; s < p.splits; s++) {
        device const float *slot = base + s * (p.head_dim + 2);
        if (slot[0] == -INFINITY) continue;
        const float weight = exp(slot[0] - big);
        total += slot[1] * weight;
        for (uint i = 0; i < per_lane; i++) acc[i] += slot[2 + lane * per_lane + i] * weight;
    }
    for (uint i = 0; i < per_lane; i++) {
        const uint d = lane * per_lane + i;
        const ulong at = ((ulong)token * p.heads + head) * p.head_dim + d;
        out[at] = half(acc[i] / total * sigmoid(float(gate[at])));
    }
}
