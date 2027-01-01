#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(QWEN_METAL_USE_TENSOR)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#include "qwen3_5_kivi.metal"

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

/*
 * The gated delta rule, in three kernels. Per token, with the value head h and its key head kh = h / (v_heads /
 * k_heads), over the convolution output [tokens][q (k_heads * k_dim) | k | v (v_heads * v_dim)]:
 *
 *   q, k   = L2-normalized head of the convolution output (q also divided by sqrt(k_dim))
 *   g      = decay[h] * softplus(alpha + dt_bias[h]);  beta = sigmoid(beta_in)
 *   S      = S * exp(g)                     S is [k_dim, v_dim]
 *   delta  = (v - S^T k) * beta
 *   S      = S + k delta^T
 *   o      = S^T q
 *   out    = RMSNorm(o) * norm_weight * silu(z)
 *
 * Only the update of S is a recurrence over the tokens. The normalizations of q and k and of o need nothing
 * from the other tokens, so they run in kernels of their own with a threadgroup for every token and head,
 * and the scan itself has no reduction to wait for.
 */

/* q and k of every token and key head, normalized in place. */
kernel void q35_delta_normalize(device float *conv [[buffer(0)]], constant DeltaParams &p [[buffer(1)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 local [[thread_position_in_threadgroup]],
                                uint2 sizes [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint simd_index [[simdgroup_index_in_threadgroup]]) {
    const uint j = local.x, width = sizes.x;
    threadgroup float partial[8];
    const uint key_total = p.k_heads * p.k_dim, channels = 2 * key_total + p.v_heads * p.v_dim;
    device float *frame = conv + (ulong)group.x * channels;
    const uint query_at = group.y * p.k_dim + j, key_at = key_total + query_at;
    const float q = j < p.k_dim ? frame[query_at] : 0.0f, k = j < p.k_dim ? frame[key_at] : 0.0f;
    const uint simd_count = (width + 31) / 32;
    const float q_sum = group_sum(q * q, lane, simd_index, simd_count, partial);
    const float k_sum = group_sum(k * k, lane, simd_index, simd_count, partial);
    if (j < p.k_dim) {
        frame[query_at] = q / sqrt(q_sum + 1e-6f) / sqrt(float(p.k_dim));
        frame[key_at] = k / sqrt(k_sum + 1e-6f);
    }
}

/*
 * The recurrence for one value head per threadgroup, over `tokens` tokens in order, on normalized q and k.
 * Two threads share each column j of the state (S^T row j: k_dim values, contiguous in `state`, stored
 * [v_heads][v_dim][k_dim]) and keep their half of it in registers for all the tokens, trading their partial
 * sums through a shuffle; the state is read once at the start and written once at the end. The result before
 * its normalization, o, goes to raw[token][v_heads * v_dim]. QH, the float4s of a thread's half
 * (k_dim / 8), is a template parameter: the instances are named q35_delta_scan_<QH>.
 */
template <uint QH>
static inline void delta_scan_body(device float *raw, device float *state, device const float *conv,
                                   device const half *alpha, device const half *beta_in, device const float *decay,
                                   device const float *dt_bias, constant DeltaParams &p, uint head, uint tid) {
    const uint j = tid / 2, offset = (tid % 2) * (4 * QH);
    const bool live = j < p.v_dim;
    const uint key_total = p.k_heads * p.k_dim, value_total = p.v_heads * p.v_dim;
    const uint channels = 2 * key_total + value_total;
    const uint kh = head / (p.v_heads / p.k_heads);
    device float4 *row = (device float4 *)(state + ((ulong)head * p.v_dim + (live ? j : 0)) * p.k_dim + offset);
    float4 s[QH];
    for (uint i = 0; i < QH; i++) s[i] = row[i];
    const float decay_head = decay[head], bias = dt_bias[head];

    for (uint t = 0; t < p.tokens; t++) {
        device const float *frame = conv + (ulong)t * channels;
        device const float4 *query = (device const float4 *)(frame + kh * p.k_dim + offset);
        device const float4 *key = (device const float4 *)(frame + key_total + kh * p.k_dim + offset);
        const float forget = exp(decay_head * softplus(float(alpha[t * p.v_heads + head]) + bias));
        const float beta = sigmoid(float(beta_in[t * p.v_heads + head]));
        const float v = live ? frame[2 * key_total + head * p.v_dim + j] : 0.0f;
        float memory = 0.0f;
        for (uint i = 0; i < QH; i++) {
            s[i] *= forget;
            memory += dot(s[i], key[i]);
        }
        memory += simd_shuffle_xor(memory, 1);
        const float delta = (v - memory) * beta;
        float o = 0.0f;
        for (uint i = 0; i < QH; i++) {
            s[i] += key[i] * delta;
            o += dot(s[i], query[i]);
        }
        o += simd_shuffle_xor(o, 1);
        if (live && offset == 0) raw[(ulong)t * value_total + head * p.v_dim + j] = o;
    }
    if (live)
        for (uint i = 0; i < QH; i++) row[i] = s[i];
}

#define DELTA_SCAN_KERNEL(QH)                                                                                    \
    kernel void q35_delta_scan_##QH(                                                                             \
        device float *raw [[buffer(0)]], device float *state [[buffer(1)]], device const float *conv [[buffer(2)]], \
        device const half *alpha [[buffer(3)]], device const half *beta_in [[buffer(4)]],                        \
        device const float *decay [[buffer(5)]], device const float *dt_bias [[buffer(6)]],                      \
        constant DeltaParams &p [[buffer(7)]], uint head [[threadgroup_position_in_grid]],                      \
        uint tid [[thread_position_in_threadgroup]]) {                                                           \
        delta_scan_body<QH>(raw, state, conv, alpha, beta_in, decay, dt_bias, p, head, tid);                     \
    }

DELTA_SCAN_KERNEL(16) /* Qwen3.8-27B: k_dim 128 */
DELTA_SCAN_KERNEL(2)  /* the small test models: k_dim 16 */

/* out = RMSNorm(o) * norm_weight * silu(z) for every token and value head; one threadgroup each. */
kernel void q35_delta_output(device half *out [[buffer(0)]], device const float *raw [[buffer(1)]],
                             device const half *z [[buffer(2)]], device const float *norm_weight [[buffer(3)]],
                             constant DeltaParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                             uint2 local [[thread_position_in_threadgroup]], uint2 sizes [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint simd_index [[simdgroup_index_in_threadgroup]]) {
    const uint j = local.x, width = sizes.x;
    threadgroup float partial[8];
    const uint value_total = p.v_heads * p.v_dim;
    const ulong at = (ulong)group.x * value_total + group.y * p.v_dim + j;
    const float o = j < p.v_dim ? raw[at] : 0.0f;
    const float o_sum = group_sum(o * o, lane, simd_index, (width + 31) / 32, partial);
    if (j < p.v_dim) {
        const float scale = 1.0f / sqrt(o_sum / float(p.v_dim) + p.eps);
        out[at] = half(o * scale * norm_weight[j] * silu(float(z[at])));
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
 * FP16 weights in a quantized build. One SIMD group per output value; a lane takes four values to a load, a
 * run of them in every 128 (k is a multiple of 4), which is four times fewer steps than one value at a time.
 */
kernel void q35_dense_f16(device half *out [[buffer(0)]], device const half *x [[buffer(1)]],
                          device const half *w [[buffer(2)]], constant DenseParams &p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = group.x, m = group.y;
    if (n >= p.n || m >= p.tokens) return;
    device const half *row = w + (ulong)n * p.k, *input = x + (ulong)m * p.k;
    float sum = 0.0f;
    for (uint k = lane * 4; k < p.k; k += 128) {
        sum += dot(float4(*(device const packed_half4 *)(row + k)), float4(*(device const packed_half4 *)(input + k)));
    }
    sum = simd_sum(sum);
    if (lane == 0) out[(ulong)m * p.n + n] = half(sum);
}

/*
 * q35_dense_f16 for two matrices at once and one thing to wait for (the decay and the update-strength projection
 * of a decoded token): a threadgroup of ten SIMD groups to each output value, a thread on a run of k / 320 values,
 * in fours, so that a product is 4 steps long at k = 5,120 and not 40. Dispatches run one after another, and a
 * small kernel costs what its longest thread does: the two q35_dense_f16 of a layer took 22 us, this takes 1.
 * out_a[m][n] = x[m] . w_a[n] where group.z is 0, out_b likewise where it is 1. k is a multiple of 4.
 */
kernel void q35_dense_pair_f16(device half *out_a [[buffer(0)]], device half *out_b [[buffer(1)]],
                               device const half *x [[buffer(2)]], device const half *w_a [[buffer(3)]],
                               device const half *w_b [[buffer(4)]], constant DenseParams &p [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]], uint3 local [[thread_position_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint simd_index [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[10];
    const uint n = group.x, m = group.y;
    device const half *row = (group.z == 0 ? w_a : w_b) + (ulong)n * p.k, *input = x + (ulong)m * p.k;
    const uint fours = (p.k + 4 * 320 - 1) / (4 * 320);
    float sum = 0.0f;
    for (uint i = 0, k = local.x * fours * 4; i < fours && k < p.k; i++, k += 4) {
        sum += dot(float4(*(device const packed_half4 *)(row + k)), float4(*(device const packed_half4 *)(input + k)));
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[simd_index] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_index != 0) return;
    const float total = simd_sum(lane < 10 ? partial[lane] : 0.0f);
    if (lane == 0) (group.z == 0 ? out_a : out_b)[(ulong)m * p.n + n] = half(total);
}

/* ---- RMSNorm of a decoded token --------------------------------------------------------------------- */

struct NormParams {
    uint dim;   /* at most 8,192 */
    float eps;
};

/*
 * residual += in; out = RMSNorm(residual) * weight, for one token: what the dense engine's
 * qwen_fused_residual_rmsnorm computes, in one threadgroup of 1,024 threads. A thread takes a run of
 * dim / 1,024 values and keeps them in registers between the sum and the scaling, and every SIMD group adds
 * the 32 partial sums itself, so a thread walks 5 values once where it walked 20 twice (16 us a call, 129 calls
 * a token; 6 us this way). The sum of squares is over the values before they are rounded to half, the output
 * is that of the rounded ones, as there.
 */
kernel void q35_add_norm(device half *residual [[buffer(0)]], device half *out [[buffer(1)]],
                         device const half *in [[buffer(2)]], device const float *weight [[buffer(3)]],
                         constant NormParams &p [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint simd_index [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    const uint per = (p.dim + 1023) / 1024, first = tid * per;
    float value[8], squares = 0.0f;
    for (uint j = 0; j < per; j++) {
        const uint i = first + j;
        float v = 0.0f;
        if (i < p.dim) {
            v = float(residual[i]) + float(in[i]);
            const half stored = half(v);
            residual[i] = stored;
            squares += v * v;
            v = float(stored);
        }
        value[j] = v;
    }
    squares = simd_sum(squares);
    if (lane == 0) partial[simd_index] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(simd_sum(partial[lane]) / float(p.dim) + p.eps);
    for (uint j = 0; j < per; j++) {
        const uint i = first + j;
        if (i < p.dim) out[i] = half(value[j] * scale * weight[i]);
    }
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
    float yarn_factor;
    float yarn_low;
    float yarn_high;
    float yarn_mscale;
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
        float inverse = precise::exp(-log_theta * float(2 * i) / float(p.rotary));
        if (p.yarn_factor > 1.0f) {
            float keep = 1.0f - clamp((float(i) - p.yarn_low) /
                                      (p.yarn_high - p.yarn_low), 0.0f, 1.0f);
            inverse = inverse * keep + inverse / p.yarn_factor * (1.0f - keep);
        }
        float angle = float(positions[token * 3 + axis]) * inverse;
        float c = precise::cos(angle) * p.yarn_mscale, s = precise::sin(angle) * p.yarn_mscale;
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

struct SplitParams {
    uint heads;
    uint kv_heads;
    uint head_dim;        /* a multiple of 32, at most 256 */
    uint first_position;
    uint tokens;
    uint splits;  /* key ranges per (token, head), at most 256 */
    uint chunk;   /* positions in each range */
};

/* The maximum of no score: finite, so that nothing here computes with an infinity. */
#define SPLIT_NONE (-1e30f)

/* The PL values of a head that a lane holds, as float: four to a load and to a product where PL allows. Scalar
 * arrays of PL values, loaded and multiplied one at a time, read the cache at 404 GB/s where this reads 487. */
template <uint PL>
struct LaneValues {
    float4 four[PL >= 4 ? PL / 4 : 1];
    float one[PL % 4 ? PL % 4 : 1];
};

template <uint PL>
static inline LaneValues<PL> lane_values(device const half *from, float scale) {
    LaneValues<PL> v;
    for (uint i = 0; i < PL / 4; i++) v.four[i] = float4(*(device const packed_half4 *)(from + 4 * i)) * scale;
    for (uint i = 0; i < PL % 4; i++) v.one[i] = float(from[PL / 4 * 4 + i]) * scale;
    return v;
}

template <uint PL>
static inline float lane_dot(const LaneValues<PL> a, const LaneValues<PL> b) {
    float sum = 0.0f;
    for (uint i = 0; i < PL / 4; i++) sum += dot(a.four[i], b.four[i]);
    for (uint i = 0; i < PL % 4; i++) sum += a.one[i] * b.one[i];
    return sum;
}

/*
 * Causal grouped-query attention with the output gate for a few tokens (decoding), by key ranges:
 * out = softmax(q k^T / sqrt(head_dim)) v * sigmoid(gate), the caches being [position][kv_heads][head_dim].
 * q35_attention_split_<G>_<PL> gives one range of `chunk` positions of one (token, key-value head) to a
 * threadgroup, which serves all G query heads of the head from a single read of the keys and of the values; it
 * writes each one's unnormalized partial result (the maximum score m, the sum of the weights l and the
 * accumulator, all FP32) to partials[((token * heads + head) * splits + split) * (head_dim + 2)], and
 * q35_attention_merge combines the ranges. A range past the token's last position writes m = SPLIT_NONE and
 * weighs nothing.
 *
 * A threadgroup is 256 threads and walks its range in tiles of 256 positions, in three phases a tile:
 *   1. scores: a SIMD group to a position (every eighth of the tile), a lane to PL = head_dim / 32 dimensions,
 *      the G queries in registers;
 *   2. each query head's running maximum and the weights exp(s - m), a thread to a position, so that a weight
 *      costs one exponential;
 *   3. values: a thread to a dimension, the tile's positions four at a time against the G rows of weights.
 * A thread keeps G accumulators, G sums and G maxima between tiles, what it walks is in proportion to the
 * positions of its tile, and over a long cache each pass over the keys or the values is bound by memory:
 * 485 GB/s over 512K positions. An online softmax in every lane for every position (two exponentials and the
 * rescaling of eight accumulators for each head) read 258 GB/s.
 */
template <uint G, uint PL, bool Packed = false>
static inline void attention_split_body(device float *partials, device const half *q, device const half *k_cache,
                                        device const half *v_cache, device const half *new_keys,
                                        device const half *new_values, constant SplitParams &p, uint3 group, uint tid,
                                        uint lane, uint sg, threadgroup float *weight, threadgroup float *shared) {
    const uint split = group.x, kv = group.y, token = group.z;
    const uint last = p.first_position + token;
    const uint begin = split * p.chunk, end = min(begin + p.chunk, last + 1);
    const uint stride = p.kv_heads * p.head_dim;
    const float scale = 1.0f / sqrt(float(p.head_dim));

    float m[G], sum[G], acc[G];
    for (uint h = 0; h < G; h++) {
        m[h] = SPLIT_NONE;
        sum[h] = 0.0f;
        acc[h] = 0.0f;
    }
    for (uint tile = begin; tile < end; tile += 256) {
        const uint count = min(end - tile, 256u);
        {
            LaneValues<PL> query[G];
            half4 key_step[(PL + 3) / 4] = {}, key_minimum[(PL + 3) / 4] = {};
            uint loaded_group = ~0u;
            float top[G];
            for (uint h = 0; h < G; h++) {
                query[h] = lane_values<PL>(q + ((ulong)token * p.heads + kv * G + h) * p.head_dim + lane * PL, scale);
                top[h] = SPLIT_NONE;
            }
            for (uint at = sg; at < count; at += 8) {
                LaneValues<PL> key;
                const uint position = tile + at;
                if (Packed && position < p.first_position / KIVI_GROUP * KIVI_GROUP) {
                    const uint dimension = kv * p.head_dim + lane * PL;
                    device const KiviBlock *blocks =
                        (device const KiviBlock *)(k_cache + KIVI_GROUP * stride);
                    device const KiviBlock &block = blocks[
                        position / KIVI_GROUP * (stride / KIVI_GROUP) + dimension / KIVI_GROUP];
                    const uint d = dimension % KIVI_GROUP;
                    if (loaded_group != position / KIVI_GROUP) {
                        for (uint i = 0; i < PL / 4; ++i) {
                            const half4 a = *(device const half4 *)(block.affine + d + i * 4);
                            const half4 b = *(device const half4 *)(block.affine + d + i * 4 + 2);
                            key_step[i] = half4(a.xz, b.xz);
                            key_minimum[i] = half4(a.yw, b.yw);
                        }
                        loaded_group = position / KIVI_GROUP;
                    }
                    for (uint i = 0; i < PL / 4; ++i) {
                        const half4 codes = half4(*(device const uchar4 *)(
                            block.codes[position % KIVI_GROUP] + d + i * 4));
                        key.four[i] = float4(fma(codes, key_step[i], key_minimum[i]));
                    }
                } else if (Packed) {
                    for (uint i = 0; i < PL / 4; ++i)
                        key.four[i] = float4(q35_kivi_read4<true>(
                            k_cache, new_keys, p.first_position, tile + at, stride,
                            kv * p.head_dim + lane * PL + i * 4));
                } else {
                    key = lane_values<PL>(
                        k_cache + ((ulong)(tile + at) * p.kv_heads + kv) * p.head_dim + lane * PL, 1.0f);
                }
                for (uint h = 0; h < G; h++) {
                    const float s = simd_sum(lane_dot<PL>(query[h], key));
                    top[h] = max(top[h], s);
                    if (lane == 0) weight[h * 256 + at] = s;
                }
            }
            if (lane == 0) {
                for (uint h = 0; h < G; h++) shared[sg * G + h] = top[h];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < G; h++) {
            const float top = simd_max(lane < 8 ? shared[lane * G + h] : SPLIT_NONE);
            if (top > m[h]) {
                /* What was gathered under a smaller maximum shrinks; before the first score there is nothing. */
                const float fade = m[h] > 0.5f * SPLIT_NONE ? exp(m[h] - top) : 0.0f;
                acc[h] *= fade;
                sum[h] *= fade;
                m[h] = top;
            }
            if (tid < count) {
                const float w = exp(weight[h * 256 + tid] - m[h]);
                weight[h * 256 + tid] = w;
                sum[h] += w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.head_dim) {
            if (Packed && count == 256 && tile % KIVI_GROUP == 0 &&
                tile + count + KIVI_GROUP <= p.first_position) {
                const uint dimension = kv * p.head_dim + tid, d = dimension % KIVI_GROUP;
                device const KiviBlock *blocks =
                    (device const KiviBlock *)(v_cache + KIVI_GROUP * stride);
                for (uint part = 0; part < count; part += KIVI_GROUP) {
                    device const KiviBlock &block = blocks[
                        (tile + part) / KIVI_GROUP * (stride / KIVI_GROUP) + dimension / KIVI_GROUP];
                    #pragma unroll(4)
                    for (uint i = 0; i < KIVI_GROUP; i += 4) {
                        const half4 a = *(device const half4 *)(block.affine + i);
                        const half4 b = *(device const half4 *)(block.affine + i + 2);
                        const half4 codes = half4(block.codes[i][d], block.codes[i + 1][d],
                                                  block.codes[i + 2][d], block.codes[i + 3][d]);
                        const float4 v4 = float4(fma(codes, half4(a.xz, b.xz), half4(a.yw, b.yw)));
                        #pragma unroll
                        for (uint h = 0; h < G; ++h)
                            acc[h] += dot(v4, float4(*(threadgroup const packed_float4 *)(
                                weight + h * 256 + part + i)));
                    }
                }
            } else {
                device const half *value = v_cache + ((ulong)tile * p.kv_heads + kv) * p.head_dim + tid;
                uint i = 0;
                for (; i + 4 <= count; i += 4) {
                    float4 v4;
                    if (Packed) {
                        v4 = float4(
                            q35_kivi_value(v_cache, new_values, p.first_position, tile + i, stride, kv * p.head_dim + tid),
                            q35_kivi_value(v_cache, new_values, p.first_position, tile + i + 1, stride, kv * p.head_dim + tid),
                            q35_kivi_value(v_cache, new_values, p.first_position, tile + i + 2, stride, kv * p.head_dim + tid),
                            q35_kivi_value(v_cache, new_values, p.first_position, tile + i + 3, stride, kv * p.head_dim + tid));
                    } else {
                        v4 = float4(float(value[(ulong)i * stride]), float(value[(ulong)(i + 1) * stride]),
                                    float(value[(ulong)(i + 2) * stride]), float(value[(ulong)(i + 3) * stride]));
                    }
                    for (uint h = 0; h < G; h++) {
                        acc[h] += dot(v4, float4(*(threadgroup const packed_float4 *)(weight + h * 256 + i)));
                    }
                }
                for (; i < count; i++) {
                    const float v = Packed ? q35_kivi_value(
                        v_cache, new_values, p.first_position, tile + i, stride, kv * p.head_dim + tid)
                        : float(value[(ulong)i * stride]);
                    for (uint h = 0; h < G; h++) acc[h] += v * weight[h * 256 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); /* the next tile writes its scores */
    }

    for (uint h = 0; h < G; h++) {
        const float total = simd_sum(sum[h]);
        if (lane == 0) shared[sg * G + h] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < G; h++) {
        device float *slot = partials + (((ulong)token * p.heads + kv * G + h) * p.splits + split) * (p.head_dim + 2);
        if (tid < p.head_dim) slot[2 + tid] = acc[h];
        if (sg == 0) {
            const float total = simd_sum(lane < 8 ? shared[lane * G + h] : 0.0f);
            if (lane == 0) {
                slot[0] = m[h];
                slot[1] = total;
            }
        }
    }
}

#define ATTENTION_SPLIT_KERNEL(G, PL)                                                                            \
    kernel void q35_attention_split_##G##_##PL(                                                                  \
        device float *partials [[buffer(0)]], device const half *q [[buffer(1)]],                                \
        device const half *k_cache [[buffer(2)]], device const half *v_cache [[buffer(3)]],                     \
        constant SplitParams &p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],                    \
        uint3 local [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                                            \
        threadgroup float weight[G * 256], shared[8 * G];                                                        \
        attention_split_body<G, PL>(partials, q, k_cache, v_cache, k_cache, v_cache, p, group, local.x, lane, sg, weight, shared); \
    }

ATTENTION_SPLIT_KERNEL(6, 8)  /* Qwen3.8-27B: 24 query heads on 4 key-value heads of 256 */
ATTENTION_SPLIT_KERNEL(2, 2)  /* the kernel tests' small dimensions (head size 64) */
ATTENTION_SPLIT_KERNEL(2, 1)  /* the tiny model */

kernel void q35_kivi_split(
    device float *partials [[buffer(0)]], device const half *q [[buffer(1)]],
    device const half *keys [[buffer(2)]], device const half *values [[buffer(3)]],
    device const half *new_keys [[buffer(4)]], device const half *new_values [[buffer(5)]],
    constant SplitParams &p [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weight[6 * 256], shared[8 * 6];
    attention_split_body<6, 8, true>(
        partials, q, keys, values, new_keys, new_values, p, group, tid, lane, sg, weight, shared);
}

/*
 * out = the sum of the ranges' accumulators weighted by exp(m - max m), over the sum of their l likewise, times
 * sigmoid(gate). A threadgroup of 256 threads to a (token, head): a thread to a range for the maximum and the
 * weights, then a thread to a dimension, four ranges a step. (One SIMD group that walked the ranges with an
 * exponential in every lane for every range took 50 us longer at 54 ranges.)
 */
kernel void q35_attention_merge(device half *out [[buffer(0)]], device const float *partials [[buffer(1)]],
                                device const half *gate [[buffer(2)]], constant SplitParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 local [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weight[256], top_of[8], sum_of[8];
    const uint token = group.x, head = group.y, tid = local.x, width = p.head_dim + 2;
    device const float *base = partials + ((ulong)token * p.heads + head) * p.splits * width;
    const bool has = tid < p.splits;
    const float m = has ? base[tid * width] : SPLIT_NONE;
    float top = simd_max(m);
    if (lane == 0) top_of[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(lane < 8 ? top_of[lane] : SPLIT_NONE);
    const float w = m > 0.5f * SPLIT_NONE ? exp(m - top) : 0.0f;
    weight[tid] = w;
    float total = simd_sum(has ? w * base[tid * width + 1] : 0.0f);
    if (lane == 0) sum_of[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < 8 ? sum_of[lane] : 0.0f);
    if (tid >= p.head_dim) return;
    device const float *column = base + 2 + tid;
    float acc = 0.0f;
    uint s = 0;
    for (; s + 4 <= p.splits; s += 4) {
        const float4 v = float4(column[s * width], column[(s + 1) * width], column[(s + 2) * width],
                                column[(s + 3) * width]);
        acc += dot(v, float4(*(threadgroup const packed_float4 *)(weight + s)));
    }
    for (; s < p.splits; s++) acc += column[s * width] * weight[s];
    const ulong at = ((ulong)token * p.heads + head) * p.head_dim + tid;
    out[at] = half(acc / total * sigmoid(float(gate[at])));
}

/*
 * Causal attention for a batch of tokens (prefill), on the matrix units: the computation of q35_attention_split,
 * for many queries at once. One SIMD group owns 8 queries of one head and a threadgroup of four owns 32; the keys
 * and values of the head's key-value head stream through threadgroup memory in tiles of 16 positions, from the
 * start of the cache to the threadgroup's last query. Per tile a SIMD group forms S = Q K^T as 8 x 8 matrix
 * products, stores it to a small buffer of its own where its lanes mask it (a query sees positions up to its
 * own), take each row's maximum (four lanes to a row) and write P = exp(S - max) as half; the output
 * accumulators stay in registers, scaled by a diagonal matrix of the corrections when some row's maximum grew,
 * then P V is added. Softmax runs in base 2. The matrices' elements are never read from registers
 * (thread_elements is far slower than a trip through threadgroup memory).
 *
 * The head size HD (a multiple of 8) and DSPLIT are template parameters; the instances are named
 * q35_attention_flash_<HD> and run on a grid of (blocks of 32 queries, heads * DSPLIT). With DSPLIT 2 a
 * threadgroup produces one half of a head's output dimensions: it still forms all of S, but accumulates only
 * half of P V, which is what keeps the 256-wide head's accumulators (64 registers a lane, otherwise) from
 * costing the kernel most of its speed: 1.8 against 12 TFLOP/s at the head size 64.
 */
#ifndef FLASH_KEYS
#define FLASH_KEYS 16u
#endif
#ifndef FLASH_SIMDS
#define FLASH_SIMDS 4u
#endif
#define FLASH_QUERIES (FLASH_SIMDS * 8u)

template <uint HD, uint DSPLIT, bool Packed = false>
static inline void attention_flash_body(device half *out, device const half *q, device const half *k_cache,
                                        device const half *v_cache, device const half *gate,
                                        device const half *new_keys, device const half *new_values, constant AttnParams &p,
                                        uint2 group, uint tid, uint simd, uint lane, threadgroup half *kv,
                                        threadgroup float *scores, threadgroup half *weights,
                                        threadgroup float *diagonals) {
    constexpr uint DB = HD / 8;          /* 8-wide blocks of the head */
    constexpr uint OHD = HD / DSPLIT;    /* output dimensions of this threadgroup */
    constexpr uint ODB = OHD / 8;
    /* Rows of tiles in threadgroup memory are padded: rows of 256 halves are 512 bytes apart and would all hit
     * one bank. */
    constexpr uint LD = HD + 8, LDV = OHD + 8, STAGE_LD = OHD + 8;
    threadgroup half *keys = kv, *values = kv + FLASH_KEYS * LD;
    const uint head = group.y / DSPLIT, dpart = group.y % DSPLIT, kv_head = head / (p.heads / p.kv_heads);
    const uint row = lane / 4, part = lane % 4;  /* four lanes share a query row, four keys of a tile each */
    const uint block_first = group.x * FLASH_QUERIES;
    const uint token = block_first + simd * 8 + row;
    const bool active = token < p.tokens, simd_active = block_first + simd * 8 < p.tokens;
    const uint position = p.first_position + token;  /* a query sees the cache up to here */
    const ulong cache_stride = (ulong)p.kv_heads * HD;

    /* The block's queries come through the key and value buffer, so that none is read past the end of q. */
    for (uint i = tid; i < FLASH_QUERIES * DB; i += FLASH_SIMDS * 32) {
        const uint r = i / DB, chunk = i % DB;
        uint4 v = uint4(0);
        if (block_first + r < p.tokens)
            v = *(device const uint4 *)(q + ((ulong)(block_first + r) * p.heads + head) * HD + chunk * 8);
        *(threadgroup uint4 *)(kv + r * LD + chunk * 8) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qf[DB];
    simdgroup_float8x8 o[ODB];
    for (uint d = 0; d < DB; d++) simdgroup_load(qf[d], kv + simd * 8 * LD + d * 8, LD);
    for (uint d = 0; d < ODB; d++) o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    diagonals[simd * 64 + lane] = 0.0f;  /* only the diagonal is ever written */
    diagonals[simd * 64 + 32 + lane] = 0.0f;
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float running_max = -INFINITY, running_sum = 0.0f;
    const float scale = 1.4426950408889634f / sqrt(float(HD));
    const uint block_last = p.first_position + min(block_first + FLASH_QUERIES, p.tokens) - 1;
    const uint simd_last = p.first_position + min(block_first + simd * 8 + 8, p.tokens) - 1;
    threadgroup float *mine = scores + simd * 8 * FLASH_KEYS;
    threadgroup half *probabilities = weights + simd * 8 * FLASH_KEYS;

    for (uint first = 0; first <= block_last; first += FLASH_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < FLASH_KEYS * DB; i += FLASH_SIMDS * 32) {
            const uint key = i / DB, chunk = i % DB, at = first + key;
            uint4 k = uint4(0);
            if (at <= block_last)
                k = Packed ? q35_kivi_read8<true>(
                    k_cache, new_keys, p.first_position, at, (uint)cache_stride, kv_head * HD + chunk * 8)
                    : *(device const uint4 *)(k_cache + at * cache_stride + kv_head * HD + chunk * 8);
            *(threadgroup uint4 *)(keys + key * LD + chunk * 8) = k;
        }
        for (uint i = tid; i < FLASH_KEYS * ODB; i += FLASH_SIMDS * 32) {
            const uint key = i / ODB, chunk = i % ODB, at = first + key;
            uint4 v = uint4(0);
            if (at <= block_last)
                v = Packed ? q35_kivi_read8<false>(
                    v_cache, new_values, p.first_position, at, (uint)cache_stride, kv_head * HD + dpart * OHD + chunk * 8)
                    : *(device const uint4 *)(v_cache + at * cache_stride + kv_head * HD + dpart * OHD + chunk * 8);
            *(threadgroup uint4 *)(values + key * LDV + chunk * 8) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_active || first > simd_last) continue;  /* every key of the tile is after these queries */

        simdgroup_float8x8 s[FLASH_KEYS / 8];
        for (uint j = 0; j < FLASH_KEYS / 8; j++) s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < DB; d++) {
            for (uint j = 0; j < FLASH_KEYS / 8; j++) {
                simdgroup_half8x8 k;
                simdgroup_load(k, keys + j * 8 * LD + d * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[j], qf[d], k, s[j]);
            }
        }
        for (uint j = 0; j < FLASH_KEYS / 8; j++) simdgroup_store(s[j], mine + j * 8, FLASH_KEYS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float x[FLASH_KEYS / 4], tile_max = -INFINITY;
        for (uint e = 0; e < FLASH_KEYS / 4; e++) {
            const uint at = first + part * (FLASH_KEYS / 4) + e;
            x[e] = (active && at <= position) ? mine[row * FLASH_KEYS + part * (FLASH_KEYS / 4) + e] * scale
                                              : -INFINITY;
            tile_max = max(tile_max, x[e]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float new_max = max(running_max, tile_max);
        const float reference = new_max == -INFINITY ? 0.0f : new_max;  /* a row with nothing to see yet */
        const float correction = exp2(running_max - reference);
        running_max = new_max;
        float sum = 0.0f;
        for (uint e = 0; e < FLASH_KEYS / 4; e++) {
            const float weight = exp2(x[e] - reference);
            sum += weight;
            probabilities[row * FLASH_KEYS + part * (FLASH_KEYS / 4) + e] = half(weight);
        }
        running_sum = running_sum * correction + sum;  /* this lane's share; the four are added at the end */
        const bool rescale = simd_any(correction != 1.0f);
        if (rescale && part == 0) diagonals[simd * 64 + row * 9] = correction;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, diagonals + simd * 64, 8);
            for (uint d = 0; d < ODB; d++) simdgroup_multiply_accumulate(o[d], diagonal, o[d], zero);
        }
        for (uint j = 0; j < FLASH_KEYS / 8; j++) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, probabilities + j * 8, FLASH_KEYS);
            for (uint d = 0; d < ODB; d++) {
                simdgroup_half8x8 v;
                simdgroup_load(v, values + j * 8 * LDV + d * 8, LDV);
                simdgroup_multiply_accumulate(o[d], pm, v, o[d]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  /* the staging below reuses the key and value buffer */
    if (!simd_active) return;
    running_sum += simd_shuffle_xor(running_sum, 1);
    running_sum += simd_shuffle_xor(running_sum, 2);
    if (part == 0) diagonals[simd * 64 + row * 9] = active ? 1.0f / running_sum : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 diagonal;
    simdgroup_load(diagonal, diagonals + simd * 64, 8);
    threadgroup float *stage = (threadgroup float *)kv + simd * 8 * STAGE_LD;
    for (uint d = 0; d < ODB; d++) {
        simdgroup_multiply_accumulate(o[d], diagonal, o[d], zero);
        simdgroup_store(o[d], stage + d * 8, STAGE_LD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    const ulong at = ((ulong)token * p.heads + head) * HD + dpart * OHD;
    for (uint c = 0; c < OHD / 4; c++) {
        const uint column = part * (OHD / 4) + c;
        out[at + column] = half(stage[row * STAGE_LD + column] * sigmoid(float(gate[at + column])));
    }
}

/* Halves of the key and value buffer: it holds the tiles, the block's queries when they are loaded and the
 * output's staging area, whichever is largest. */
#define FLASH_MAX(a, b) ((a) > (b) ? (a) : (b))
#define FLASH_KV_HALVES(HD, DSPLIT)                                                                            \
    FLASH_MAX(FLASH_MAX(FLASH_KEYS * (((HD) + 8) + ((HD) / (DSPLIT) + 8)), FLASH_QUERIES * ((HD) + 8)),      \
              FLASH_SIMDS * 8 * ((HD) / (DSPLIT) + 8) * 2)

#define ATTENTION_FLASH_KERNEL(HD, DSPLIT)                                                                       \
    kernel void q35_attention_flash_##HD(                                                                        \
        device half *out [[buffer(0)]], device const half *q [[buffer(1)]],                                      \
        device const half *k_cache [[buffer(2)]], device const half *v_cache [[buffer(3)]],                     \
        device const half *gate [[buffer(4)]], constant AttnParams &p [[buffer(5)]],                             \
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                 \
        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                \
        threadgroup half kv[FLASH_KV_HALVES(HD, DSPLIT)] __attribute__((aligned(16)));                           \
        threadgroup float scores[FLASH_SIMDS * 8 * FLASH_KEYS];                                                  \
        threadgroup half weights[FLASH_SIMDS * 8 * FLASH_KEYS];                                                  \
        threadgroup float diagonals[FLASH_SIMDS * 64];                                                           \
        attention_flash_body<HD, DSPLIT>(out, q, k_cache, v_cache, gate, k_cache, v_cache, p, group, tid, simd, lane, kv, scores,  \
                                         weights, diagonals);                                                    \
    }

ATTENTION_FLASH_KERNEL(256, 2) /* Qwen3.8-27B */
ATTENTION_FLASH_KERNEL(64, 1)  /* the kernel tests' small dimensions */
ATTENTION_FLASH_KERNEL(32, 1)  /* the tiny model */

kernel void q35_kivi_flash(
    device half *out [[buffer(0)]], device const half *q [[buffer(1)]],
    device const half *keys [[buffer(2)]], device const half *values [[buffer(3)]],
    device const half *gate [[buffer(4)]], device const half *new_keys [[buffer(5)]],
    device const half *new_values [[buffer(6)]], constant AttnParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half kv[FLASH_KV_HALVES(256, 2)] __attribute__((aligned(16)));
    threadgroup float scores[FLASH_SIMDS * 8 * FLASH_KEYS];
    threadgroup half weights[FLASH_SIMDS * 8 * FLASH_KEYS];
    threadgroup float diagonals[FLASH_SIMDS * 64];
    attention_flash_body<256, 2, true>(
        out, q, keys, values, gate, new_keys, new_values, p, group, tid, simd, lane, kv, scores, weights, diagonals);
}

#if defined(QWEN_METAL_USE_TENSOR)
/*
 * q35_attention_flash_256 on the Metal 4 tensor products, for dense FP16 keys and values
 * [position][kv_heads][256]: the packed history of a KIVI cache expanded by q35_kivi_expand, with the chunk's
 * own rows after it. Eight SIMD groups take 32 queries of a head and all 256 output dimensions, so S is
 * formed once a head. S = Q K^T is taken 64 keys at a time; the online softmax and P V keep the 16-key steps
 * of q35_attention_flash, so a weight is rounded to half against the same running maximum. The accumulator
 * is the P V product's cooperative tensor: a thread rescales the elements it owns when a query's maximum
 * grew and divides them by the query's sum at the end. Tiles that precede every query of a full block take
 * static shapes and no mask.
 *
 * The products add in blocks of 16 where the SIMD-group matrices add one term at a time, so the results are
 * not those of q35_attention_flash bit for bit: two values in a hundred on a short prompt and nine in a
 * hundred at 32K positions differ, nearly all by a unit in the last place of a half, and the error against a
 * double-precision reference is the same.
 *
 * The layout of a cooperative tensor is the implementation's. q35_attention_flash_tensor_layout reports it,
 * and the host uses this kernel only where a thread owns its elements in runs of four that share a query.
 */
#define FLASH_TENSOR_DIM 256
#define FLASH_TENSOR_QUERIES 32
#define FLASH_TENSOR_KEYS 64  /* keys to a tile of S */
#define FLASH_TENSOR_STEP 16  /* keys to a softmax and P V step */
#define FLASH_TENSOR_SIMDS 8
#define FLASH_TENSOR_OWNED (FLASH_TENSOR_QUERIES * FLASH_TENSOR_DIM / (32 * FLASH_TENSOR_SIMDS))

typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> FlashEdgeTile;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> FlashEdgeWeights;
typedef execution_simdgroups<FLASH_TENSOR_SIMDS> FlashTensorScope;
/* One descriptor for every P V product: they all accumulate into the same cooperative tensor. */
typedef mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(FLASH_TENSOR_QUERIES, FLASH_TENSOR_DIM, static_cast<int>(dynamic_extent),
                                         false, false, true,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    FlashTensorScope> FlashValueProduct;

/* For each thread, the query << 16 | channel of every P V element it owns, or UINT_MAX. One threadgroup. */
kernel void q35_attention_flash_tensor_layout(device uint *layout [[buffer(0)]],
                                              ushort tid [[thread_index_in_threadgroup]]) {
    FlashValueProduct product;
    auto owned = product.get_destination_cooperative_tensor<FlashEdgeWeights, FlashEdgeTile, float>();
    for (uint16_t i = 0; i < FLASH_TENSOR_OWNED; i++) {
        uint at = UINT_MAX;
        if (owned.get_capacity() == FLASH_TENSOR_OWNED && owned.is_valid_element(i)) {
            auto index = owned.get_multidimensional_index(i);
            at = uint(index[1]) << 16 | uint(index[0]);
        }
        layout[tid * FLASH_TENSOR_OWNED + i] = at;
    }
}

struct FlashTensorState {
    float running_max, running_sum;
};

/* The softmax of 16 keys for a lane: eight lanes serve a query and a lane takes two keys. The weights are
 * relative to the running maximum as it stands after these keys; the factor returned brings what was
 * accumulated before them to that scale. `first` is the position of the first of the 16. */
template <bool Masked>
static inline float flash_tensor_softmax(thread FlashTensorState &state, threadgroup const float *scores,
                                         threadgroup half *weights, uint row, uint part, float scale,
                                         bool active, uint first, uint position) {
    const uint base = part * 2;
    float x[2], tile_max = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < 2; e++) {
        const bool visible = !Masked || (active && first + base + e <= position);
        x[e] = visible ? scores[row * FLASH_TENSOR_KEYS + base + e] * scale : -INFINITY;
        tile_max = max(tile_max, x[e]);
    }
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4));
    const float new_max = max(state.running_max, tile_max);
    const float reference = new_max == -INFINITY ? 0.0f : new_max;  /* a row with nothing to see yet */
    const float correction = exp2(state.running_max - reference);
    state.running_max = new_max;
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < 2; e++) {
        const float weight = exp2(x[e] - reference);
        sum += weight;
        weights[row * FLASH_TENSOR_STEP + base + e] = half(weight);
    }
    state.running_sum = state.running_sum * correction + sum;  /* this lane's share of the query's sum */
    return correction;
}

kernel void q35_attention_flash_tensor(
    device half *out [[buffer(0)]], device half *q [[buffer(1)]],
    device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
    device const half *gate [[buffer(4)]], constant AttnParams &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint HD = FLASH_TENSOR_DIM, QUERIES = FLASH_TENSOR_QUERIES, KEYS = FLASH_TENSOR_KEYS;
    constexpr uint STEP = FLASH_TENSOR_STEP, OWNED = FLASH_TENSOR_OWNED;
    constexpr uint SIMD_ROWS = QUERIES / FLASH_TENSOR_SIMDS;  /* queries a SIMD group normalizes */
    typedef tensor<device half, extents<int32_t, HD, QUERIES>, tensor_inline> QueryTile;
    typedef tensor<device half, extents<int32_t, HD, KEYS>, tensor_inline> KeyTile;
    typedef tensor<device half, extents<int32_t, HD, STEP>, tensor_inline> ValueTile;
    typedef tensor<threadgroup float, extents<int32_t, KEYS, QUERIES>, tensor_inline> ScoreTile;
    typedef tensor<threadgroup half, extents<int32_t, STEP, QUERIES>, tensor_inline> WeightTile;
    typedef mpp::tensor_ops::matmul2d_descriptor::mode mode;
    threadgroup float scores[QUERIES * KEYS];
    threadgroup half weights[KEYS / STEP * QUERIES * STEP];  /* a buffer to each step of a tile */
    threadgroup float factors[KEYS / STEP * QUERIES];

    const uint head = group.y, kv_head = head / (p.heads / p.kv_heads);
    const uint block_first = group.x * QUERIES;
    if (block_first >= p.tokens) return;
    const uint query_count = min(QUERIES, p.tokens - block_first);
    const uint simd = tid / 32, lane = tid % 32;
    const uint row = simd * SIMD_ROWS + lane / 8, part = lane % 8;
    const bool active = block_first + row < p.tokens;
    const uint position = p.first_position + block_first + row;  /* a query sees the cache up to here */
    const ulong stride = (ulong)p.kv_heads * HD;
    const uint block_last = p.first_position + block_first + query_count - 1;
    const float scale = 1.4426950408889634f / sqrt(float(HD));  /* softmax runs in base 2 */

    FlashValueProduct value_product;
    auto accumulator = value_product.get_destination_cooperative_tensor<FlashEdgeWeights, FlashEdgeTile, float>();
    uint owners[OWNED / 4];  /* the query of each run of four elements this thread owns */
    #pragma clang loop unroll(full)
    for (uint16_t run = 0; run < OWNED / 4; run++)
        owners[run] = uint(accumulator.get_multidimensional_index(run * 4)[1]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < OWNED; i++) accumulator[i] = 0.0f;

    device half *q_ptr = q + ((ulong)block_first * p.heads + head) * HD;
    FlashTensorState state = {-INFINITY, 0.0f};

    /* Interior tiles: every key precedes every query of a full block. */
    const uint interior_end = query_count == QUERIES ? (p.first_position + block_first) / KEYS * KEYS : 0;
    for (uint first = 0; first < interior_end; first += KEYS) {
        const ulong offset = first * stride + kv_head * HD;
        QueryTile query_tile(q_ptr, extents<int32_t, HD, QUERIES>(), array<int, 2>({1, int(p.heads * HD)}));
        KeyTile key_tile(k_cache + offset, extents<int32_t, HD, KEYS>(), array<int, 2>({1, int(stride)}));
        mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(QUERIES, KEYS, HD, false, true, true,
                                                                       mode::multiply_accumulate),
                                  FlashTensorScope> score_product;
        auto qk = score_product.get_destination_cooperative_tensor<QueryTile, KeyTile, float>();
        score_product.run(query_tile, key_tile, qk);
        ScoreTile score_tile(scores, extents<int32_t, KEYS, QUERIES>(), array<int, 2>({1, int(KEYS)}));
        qk.store(score_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint step = 0; step < KEYS / STEP; step++) {
            threadgroup half *step_weights = weights + step * QUERIES * STEP;
            threadgroup float *step_factors = factors + step * QUERIES;
            const float correction = flash_tensor_softmax<false>(
                state, scores + step * STEP, step_weights, row, part, scale, true, first + step * STEP, position);
            if (part == 0) step_factors[row] = correction;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t run = 0; run < OWNED / 4; run++) {
                const float factor = step_factors[owners[run]];
                if (factor != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = run * 4; i < run * 4 + 4; i++) accumulator[i] = accumulator[i] * factor;
                }
            }
            ValueTile value_tile(v_cache + offset + step * STEP * stride, extents<int32_t, HD, STEP>(),
                                 array<int, 2>({1, int(stride)}));
            WeightTile weight_tile(step_weights, extents<int32_t, STEP, QUERIES>(), array<int, 2>({1, int(STEP)}));
            value_product.run(weight_tile, value_tile, accumulator);
        }
    }

    /* Edge tiles: the keys among the block's own queries, and every tile of a partial block. */
    FlashEdgeTile query_shape(q_ptr, dextents<int32_t, 2>(HD, query_count), array<int, 2>({1, int(p.heads * HD)}));
    for (uint first = interior_end; first <= block_last; first += KEYS) {
        const uint key_count = min(KEYS, block_last + 1 - first);
        const ulong offset = first * stride + kv_head * HD;
        FlashEdgeTile key_shape(k_cache + offset, dextents<int32_t, 2>(HD, key_count), array<int, 2>({1, int(stride)}));
        mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(QUERIES, KEYS, static_cast<int>(dynamic_extent),
                                                                       false, true, true, mode::multiply_accumulate),
                                  FlashTensorScope> score_product;
        auto qk = score_product.get_destination_cooperative_tensor<FlashEdgeTile, FlashEdgeTile, float>();
        score_product.run(query_shape, key_shape, qk);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> score_tile(
            scores, dextents<int32_t, 2>(key_count, query_count), array<int, 2>({1, int(KEYS)}));
        qk.store(score_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step_first = 0; step_first < key_count; step_first += STEP) {
            const uint step_count = min(STEP, key_count - step_first);
            threadgroup half *step_weights = weights + step_first / STEP * QUERIES * STEP;
            threadgroup float *step_factors = factors + step_first / STEP * QUERIES;
            const float correction = flash_tensor_softmax<true>(
                state, scores + step_first, step_weights, row, part, scale, active, first + step_first, position);
            if (part == 0) step_factors[row] = correction;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t run = 0; run < OWNED / 4; run++) {
                const float factor = step_factors[owners[run]];
                if (factor != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = run * 4; i < run * 4 + 4; i++) accumulator[i] = accumulator[i] * factor;
                }
            }
            FlashEdgeTile value_shape(v_cache + offset + step_first * stride, dextents<int32_t, 2>(HD, step_count),
                                      array<int, 2>({1, int(stride)}));
            FlashEdgeWeights weight_shape(step_weights, dextents<int32_t, 2>(step_count, query_count),
                                          array<int, 2>({1, int(STEP)}));
            value_product.run(weight_shape, value_shape, accumulator);
        }
    }

    /* The eight lanes of a query add their shares of its sum; its reciprocal scales the output. */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = state.running_sum;
    total += simd_shuffle_xor(total, 1);
    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 4);
    if (part == 0) factors[row] = active ? 1.0f / total : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < OWNED; i++) {
        auto index = accumulator.get_multidimensional_index(i);
        const uint owner = uint(index[1]);
        if (owner < query_count) {
            const ulong at = ((ulong)(block_first + owner) * p.heads + head) * HD + uint(index[0]);
            out[at] = half(accumulator[i] * factors[owner] * sigmoid(float(gate[at])));
        }
    }
}
#endif
