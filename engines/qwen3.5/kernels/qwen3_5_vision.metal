#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

/*
 * Kernels of the Qwen3.5 vision tower (Qwen3.8's ViT): a tiled FP16 matrix multiply with fused epilogues,
 * LayerNorm, the 2D rotary embedding, and attention within each frame. The residual stream is FP32 and
 * every matrix product's input and output FP16, accumulated in FP32. ananke/tools/qwen35_export/
 * vision_reference.py is the specification each is tested against (tests/test_qwen3_5_vision.py).
 */

/* ---- Matrix multiply -------------------------------------------------------------------------------- */

struct GemmParams {
    uint tokens;
    uint features;
    uint k;        /* a multiple of 8 */
    uint mode;     /* see the epilogue below */
};

static inline float gelu_tanh(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(clamp(inner, -20.0f, 20.0f)));
}

/* erf by Abramowitz and Stegun 7.1.26 refined once (absolute error below 2e-7), which Metal's library lacks. */
static inline float erf_approx(float x) {
    const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));
    const float poly = ((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f;
    const float y = 1.0f - poly * t * exp(-x * x);
    return x < 0.0f ? -y : y;
}

static inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865476f)); }

/*
 * out = A [tokens][k] x W^T, W being [features][k] (an FP16 weight matrix), plus a bias, then one of:
 *   0  stored as half
 *   1  GELU (tanh form), stored as half
 *   2  GELU (exact), stored as half
 *   3  added to the FP32 residual stream out_float [tokens][features]
 *   4  written to out_float with the patch's four position-table rows, weighted, added (the patch embedding)
 * One threadgroup computes a 32 x 32 tile with four SIMD groups of 16 x 16 each.
 */
kernel void v_gemm(device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],
                   device const float *bias [[buffer(2)]], device half *out_half [[buffer(3)]],
                   device float *out_float [[buffer(4)]], device const half *pos_table [[buffer(5)]],
                   device const int *taps [[buffer(6)]], device const float *tap_weights [[buffer(7)]],
                   constant GemmParams &p [[buffer(8)]], uint2 tile [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tile_a[1024] __attribute__((aligned(16)));
    threadgroup half tile_b[1024] __attribute__((aligned(16)));
    threadgroup float tile_c[1024];
    const uint row0 = tile.y * 32, col0 = tile.x * 32;
    const uint sg_row = (simd / 2) * 16, sg_col = (simd % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_row = tid / 4, load_col = (tid % 4) * 8;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        const uint c = k0 + load_col;
        uint4 va = uint4(0), vb = uint4(0);
        if (c < p.k) {
            if (row0 + load_row < p.tokens) va = *(device const uint4 *)(a + (ulong)(row0 + load_row) * p.k + c);
            if (col0 + load_row < p.features) vb = *(device const uint4 *)(w + (ulong)(col0 + load_row) * p.k + c);
        }
        *(threadgroup uint4 *)(tile_a + load_row * 32 + load_col) = va;
        *(threadgroup uint4 *)(tile_b + load_row * 32 + load_col) = vb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 fa[2], fb[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(fa[i], tile_a + (sg_row + i * 8) * 32 + kk, 32);
            for (uint j = 0; j < 2; j++)
                simdgroup_load(fb[j], tile_b + (sg_col + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(acc[i][j], tile_c + (sg_row + i * 8) * 32 + sg_col + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = row0 + tid / 4;
    if (r >= p.tokens) return;
    for (uint e = 0; e < 8; e++) {
        const uint col = (tid % 4) * 8 + e, c = col0 + col;
        if (c >= p.features) break;
        const float v = tile_c[(tid / 4) * 32 + col] + bias[c];
        const ulong at = (ulong)r * p.features + c;
        switch (p.mode) {
            case 0: out_half[at] = half(v); break;
            case 1: out_half[at] = half(gelu_tanh(v)); break;
            case 2: out_half[at] = half(gelu_erf(v)); break;
            case 3: out_float[at] += v; break;
            default: {
                float position = 0.0f;
                for (uint t = 0; t < 4; t++)
                    position += tap_weights[r * 4 + t] * float(pos_table[(ulong)taps[r * 4 + t] * p.features + c]);
                out_float[at] = v + position;
            }
        }
    }
}

/* ---- LayerNorm -------------------------------------------------------------------------------------- */

struct NormParams {
    uint rows;
    uint width;
    float eps;
};

/* One SIMD group per row, four rows per threadgroup: (x - mean) / sqrt(variance + eps) * weight + bias. */
kernel void v_layernorm(device half *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        device const float *weight [[buffer(2)]], device const float *bias [[buffer(3)]],
                        constant NormParams &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + simd;
    if (row >= p.rows) return;
    device const float *x = in + (ulong)row * p.width;
    float sum = 0.0f;
    for (uint i = lane; i < p.width; i += 32) sum += x[i];
    const float mean = simd_sum(sum) / float(p.width);
    float squares = 0.0f;
    for (uint i = lane; i < p.width; i += 32) squares += (x[i] - mean) * (x[i] - mean);
    const float scale = rsqrt(simd_sum(squares) / float(p.width) + p.eps);
    for (uint i = lane; i < p.width; i += 32)
        out[(ulong)row * p.width + i] = half((x[i] - mean) * scale * weight[i] + bias[i]);
}

/* ---- Rotary embedding ------------------------------------------------------------------------------- */

struct RopeParams {
    uint tokens;
    uint heads;
    uint head_dim;
};

/*
 * The 2D rotary embedding of the queries and keys, in place, in the qkv projection [token][q | k | v][head]
 * [head_dim]. cos and sin are [token][head_dim] (the row's frequencies, then the column's, repeated for the
 * second half), and the rotation pairs value d with d + head_dim / 2 (rotate-half). One thread per pair.
 */
kernel void v_rope(device half *qkv [[buffer(0)]], device const float *cos_table [[buffer(1)]],
                   device const float *sin_table [[buffer(2)]], constant RopeParams &p [[buffer(3)]],
                   uint id [[thread_position_in_grid]]) {
    const uint half_dim = p.head_dim / 2;
    const uint total = p.tokens * p.heads * half_dim;
    if (id >= total) return;
    const uint d = id % half_dim, head = (id / half_dim) % p.heads, token = id / (half_dim * p.heads);
    const uint width = p.heads * p.head_dim;
    const ulong row = (ulong)token * 3 * width + head * p.head_dim;
    const float c0 = cos_table[token * p.head_dim + d], s0 = sin_table[token * p.head_dim + d];
    const float c1 = cos_table[token * p.head_dim + d + half_dim], s1 = sin_table[token * p.head_dim + d + half_dim];
    for (uint which = 0; which < 2; which++) {
        device half *x = qkv + row + which * width;
        const float x0 = float(x[d]), x1 = float(x[d + half_dim]);
        x[d] = half(x0 * c0 - x1 * s0);
        x[d + half_dim] = half(x1 * c1 + x0 * s1);
    }
}

/* ---- Attention -------------------------------------------------------------------------------------- */

struct AttentionParams {
    uint tokens;
    uint heads;
    uint frame_tokens;  /* a query attends to the keys of its own frame only */
    float scale;
};

#define ATTENTION_QUERIES 64u
#define ATTENTION_KEYS 64u

/*
 * Bidirectional attention. One thread per (query, head), 64 queries to a threadgroup; the keys and values
 * of a head stream through threadgroup memory in tiles of 64 and the softmax is online. The head size is a
 * template parameter so the per-thread vectors live in registers.
 */
template <uint HD>
static inline void attention_body(device half *out, device const half *qkv, constant AttentionParams &p,
                                  uint2 group, uint tid, threadgroup half *keys, threadgroup half *values) {
    const uint head = group.y, query = group.x * ATTENTION_QUERIES + tid;
    const uint width = p.heads * HD, stride = 3 * width;
    const bool active = query < p.tokens;
    const uint frame_first = (group.x * ATTENTION_QUERIES / p.frame_tokens) * p.frame_tokens;
    const uint last_query = min(group.x * ATTENTION_QUERIES + ATTENTION_QUERIES, p.tokens) - 1;
    const uint frame_last = min((last_query / p.frame_tokens + 1) * p.frame_tokens, p.tokens);
    const uint my_first = active ? (query / p.frame_tokens) * p.frame_tokens : 0;
    const uint my_last = active ? min(my_first + p.frame_tokens, p.tokens) : 0;

    float q[HD], acc[HD];
    if (active)
        for (uint d = 0; d < HD; d++) q[d] = float(qkv[(ulong)query * stride + head * HD + d]);
    for (uint d = 0; d < HD; d++) acc[d] = 0.0f;
    float running_max = -INFINITY, denominator = 0.0f;

    for (uint first = frame_first; first < frame_last; first += ATTENTION_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < ATTENTION_KEYS * HD; i += ATTENTION_QUERIES) {
            const uint key = i / HD, d = i % HD, at = first + key;
            half k = 0.0h, v = 0.0h;
            if (at < p.tokens) {
                k = qkv[(ulong)at * stride + width + head * HD + d];
                v = qkv[(ulong)at * stride + 2 * width + head * HD + d];
            }
            keys[i] = k;
            values[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active) continue;
        const uint count = min(ATTENTION_KEYS, frame_last - first);
        for (uint j = 0; j < count; j++) {
            const uint at = first + j;
            if (at < my_first || at >= my_last) continue;
            float score = 0.0f;
            for (uint d = 0; d < HD; d++) score += q[d] * float(keys[j * HD + d]);
            score *= p.scale;
            if (score > running_max) {
                const float correction = exp(running_max - score);
                denominator *= correction;
                for (uint d = 0; d < HD; d++) acc[d] *= correction;
                running_max = score;
            }
            const float weight = exp(score - running_max);
            denominator += weight;
            for (uint d = 0; d < HD; d++) acc[d] += weight * float(values[j * HD + d]);
        }
    }
    if (!active) return;
    const float inverse = 1.0f / denominator;
    for (uint d = 0; d < HD; d++) out[(ulong)query * width + head * HD + d] = half(acc[d] * inverse);
}

#define ATTENTION_KERNEL(NAME, HD)                                                                              \
    kernel void NAME(device half *out [[buffer(0)]], device const half *qkv [[buffer(1)]],                      \
                     constant AttentionParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],  \
                     uint tid [[thread_index_in_threadgroup]]) {                                                \
        threadgroup half keys[ATTENTION_KEYS * HD], values[ATTENTION_KEYS * HD];                                 \
        attention_body<HD>(out, qkv, p, group, tid, keys, values);                                               \
    }

ATTENTION_KERNEL(v_attention_12, 12)
ATTENTION_KERNEL(v_attention_96, 96)

/*
 * The real tower's head size, on the matrix units. One SIMD group owns 8 queries and a threadgroup of four
 * owns 32; the keys and values of a head stream through threadgroup memory in tiles of 32. Per tile a SIMD
 * group forms S = Q K^T as 8 x 8 matrix products and stores it to a small buffer of its own, where its lanes
 * mask it, take each row's maximum (four lanes to a row) and write P = exp(S - max) as half. The output
 * accumulators stay in registers: when a row's maximum grew they are scaled by a diagonal matrix of the
 * corrections (one more matrix product, and only for the tiles where some row's maximum changed), then P V
 * is added. Softmax runs in base 2. The matrices' elements are never read from registers: that lowering
 * (thread_elements) made the kernel several times slower than going through threadgroup memory.
 */
#define FLASH_HD 72u
#define FLASH_DBLOCKS 9u  /* FLASH_HD / 8 */
#define FLASH_KEYS 32u
#define FLASH_SIMDS 4u
#define FLASH_QUERIES (FLASH_SIMDS * 8u)

kernel void v_attention_72(device half *out [[buffer(0)]], device const half *qkv [[buffer(1)]],
                           constant AttentionParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half kv[2 * FLASH_KEYS * FLASH_HD] __attribute__((aligned(16)));  /* keys, then values */
    threadgroup float scores[FLASH_SIMDS * 8 * FLASH_KEYS];
    threadgroup half weights[FLASH_SIMDS * 8 * FLASH_KEYS];
    threadgroup float diagonals[FLASH_SIMDS * 64];
    threadgroup half *keys = kv, *values = kv + FLASH_KEYS * FLASH_HD;
    const uint head = group.y, width = p.heads * FLASH_HD, stride = 3 * width;
    const uint row = lane / 4, part = lane % 4;  /* four lanes share a query row, eight keys of a tile each */
    const uint block_first = group.x * FLASH_QUERIES;
    const uint query = block_first + simd * 8 + row;
    const bool active = query < p.tokens, simd_active = block_first + simd * 8 < p.tokens;
    const uint my_first = active ? (query / p.frame_tokens) * p.frame_tokens : 0;  /* a query sees its own frame */
    const uint my_last = active ? min(my_first + p.frame_tokens, p.tokens) : 0;

    /* The block's queries come through the key buffer, so that none is read past the end of qkv. */
    for (uint i = tid; i < FLASH_QUERIES * FLASH_DBLOCKS; i += FLASH_SIMDS * 32) {
        const uint r = i / FLASH_DBLOCKS, chunk = i % FLASH_DBLOCKS;
        uint4 v = uint4(0);
        if (block_first + r < p.tokens)
            v = *(device const uint4 *)(qkv + (ulong)(block_first + r) * stride + head * FLASH_HD + chunk * 8);
        *(threadgroup uint4 *)(keys + r * FLASH_HD + chunk * 8) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q[FLASH_DBLOCKS];
    simdgroup_float8x8 o[FLASH_DBLOCKS];
    for (uint d = 0; d < FLASH_DBLOCKS; d++) {
        simdgroup_load(q[d], keys + simd * 8 * FLASH_HD + d * 8, FLASH_HD);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    diagonals[simd * 64 + lane] = 0.0f;  /* only the diagonal is ever written */
    diagonals[simd * 64 + 32 + lane] = 0.0f;
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float running_max = -INFINITY, running_sum = 0.0f;
    const float scale = p.scale * 1.4426950408889634f;
    const uint frame_first = (block_first / p.frame_tokens) * p.frame_tokens;
    const uint last_query = min(block_first + FLASH_QUERIES, p.tokens) - 1;
    const uint frame_last = min((last_query / p.frame_tokens + 1) * p.frame_tokens, p.tokens);
    threadgroup float *mine = scores + simd * 8 * FLASH_KEYS;
    threadgroup half *probabilities = weights + simd * 8 * FLASH_KEYS;

    for (uint first = frame_first; first < frame_last; first += FLASH_KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < FLASH_KEYS * FLASH_DBLOCKS; i += FLASH_SIMDS * 32) {
            const uint key = i / FLASH_DBLOCKS, chunk = i % FLASH_DBLOCKS, at = first + key;
            uint4 k = uint4(0), v = uint4(0);
            if (at < p.tokens) {
                k = *(device const uint4 *)(qkv + (ulong)at * stride + width + head * FLASH_HD + chunk * 8);
                v = *(device const uint4 *)(qkv + (ulong)at * stride + 2 * width + head * FLASH_HD + chunk * 8);
            }
            *(threadgroup uint4 *)(keys + key * FLASH_HD + chunk * 8) = k;
            *(threadgroup uint4 *)(values + key * FLASH_HD + chunk * 8) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_active) continue;

        simdgroup_float8x8 s[FLASH_KEYS / 8];
        for (uint j = 0; j < FLASH_KEYS / 8; j++) s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < FLASH_DBLOCKS; d++) {
            for (uint j = 0; j < FLASH_KEYS / 8; j++) {
                simdgroup_half8x8 k;
                simdgroup_load(k, keys + j * 8 * FLASH_HD + d * 8, FLASH_HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[j], q[d], k, s[j]);
            }
        }
        for (uint j = 0; j < FLASH_KEYS / 8; j++) simdgroup_store(s[j], mine + j * 8, FLASH_KEYS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float x[8], tile_max = -INFINITY;
        for (uint e = 0; e < 8; e++) {
            const uint at = first + part * 8 + e;
            x[e] = (at >= my_first && at < my_last) ? mine[row * FLASH_KEYS + part * 8 + e] * scale : -INFINITY;
            tile_max = max(tile_max, x[e]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        const float new_max = max(running_max, tile_max);
        const float reference = new_max == -INFINITY ? 0.0f : new_max;  /* a row with nothing to see yet */
        const float correction = exp2(running_max - reference);
        running_max = new_max;
        float sum = 0.0f;
        for (uint e = 0; e < 8; e++) {
            const float weight = exp2(x[e] - reference);
            sum += weight;
            probabilities[row * FLASH_KEYS + part * 8 + e] = half(weight);
        }
        running_sum = running_sum * correction + sum;  /* this lane's share; the four are added at the end */
        const bool rescale = simd_any(correction != 1.0f);
        if (rescale && part == 0) diagonals[simd * 64 + row * 9] = correction;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 diagonal;
            simdgroup_load(diagonal, diagonals + simd * 64, 8);
            for (uint d = 0; d < FLASH_DBLOCKS; d++) simdgroup_multiply_accumulate(o[d], diagonal, o[d], zero);
        }
        for (uint j = 0; j < FLASH_KEYS / 8; j++) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, probabilities + j * 8, FLASH_KEYS);
            for (uint d = 0; d < FLASH_DBLOCKS; d++) {
                simdgroup_half8x8 v;
                simdgroup_load(v, values + j * 8 * FLASH_HD + d * 8, FLASH_HD);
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
    threadgroup float *stage = (threadgroup float *)kv + simd * 8 * FLASH_HD;
    for (uint d = 0; d < FLASH_DBLOCKS; d++) {
        simdgroup_multiply_accumulate(o[d], diagonal, o[d], zero);
        simdgroup_store(o[d], stage + d * 8, FLASH_HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    for (uint c = 0; c < FLASH_HD / 4; c++) {
        const uint col = part * (FLASH_HD / 4) + c;
        out[(ulong)query * width + head * FLASH_HD + col] = half(stage[row * FLASH_HD + col]);
    }
}
