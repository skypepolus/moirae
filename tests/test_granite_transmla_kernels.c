#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "granite_config.h"
#include "metal_bridge.h"

extern const char qwen_metallib_path[];

static void dispatch(
    const char *name, const MetalBinding *bindings, uint32_t binding_count,
    const GraniteTransMLAParams *params, uint32_t values, uint32_t threads) {
    uint32_t groups[] = {(values + threads - 1) / threads, 1, 1};
    uint32_t per_group[] = {threads, 1, 1};
    metal_dispatch_custom(
        name, bindings, binding_count, params, sizeof *params,
        groups, per_group);
}

static int close_float(float actual, float expected, float tolerance) {
    return fabsf(actual - expected) <= tolerance *
        fmaxf(1.0f, fabsf(expected));
}

int main(void) {
    assert(metal_init() == 0);
    assert(metal_build_pipelines(qwen_metallib_path) == 0);

    const uint32_t rank_k = GRANITE_MLA_QUANTIZED ? 785 : 305;
    const uint32_t rank_v = GRANITE_MLA_KV_RANK - rank_k;
    const uint32_t key_width = rank_k + GRANITE_MLA_QK_ROPE;
    const size_t q_values = GRANITE_MLA_Q_WIDTH;
    const size_t cache_values = GRANITE_MLA_KV_CACHE_VALUES;
    const size_t query_values = GRANITE_HEADS * key_width;
    const size_t kv_b_k_values = GRANITE_MLA_ATTENTION_DIM * rank_k;
    const size_t kv_b_v_values = GRANITE_MLA_ATTENTION_DIM * rank_v;
    void *q = metal_allocate_buffer(q_values * sizeof(_Float16));
    void *rope_q = metal_allocate_buffer(
        q_values * sizeof(_Float16));
    void *kv_a = metal_allocate_buffer(
        GRANITE_MLA_KV_A_WIDTH * sizeof(_Float16));
    void *rope_key = metal_allocate_buffer(
        GRANITE_MLA_QK_ROPE * sizeof(_Float16));
    void *cache = metal_allocate_buffer(
        4 * cache_values * sizeof(_Float16));
    void *kv_b_k = metal_allocate_buffer(
        kv_b_k_values * sizeof(_Float16));
    void *kv_b_v = metal_allocate_buffer(
        kv_b_v_values * sizeof(_Float16));
    void *absorbed = metal_allocate_buffer(
        query_values * sizeof(_Float16));
    void *scores = metal_allocate_buffer(
        GRANITE_HEADS * 4 * sizeof(float));
    void *latent = metal_allocate_buffer(
        GRANITE_HEADS * rank_v *
        sizeof(_Float16));
    void *attention = metal_allocate_buffer(
        GRANITE_MLA_ATTENTION_DIM * sizeof(_Float16));
    assert(q && rope_q && kv_a && rope_key && cache &&
           kv_b_k && kv_b_v &&
           absorbed && scores && latent && attention);

    _Float16 *qh = metal_buffer_contents(q);
    _Float16 *kh = metal_buffer_contents(kv_a);
    _Float16 *bkh = metal_buffer_contents(kv_b_k);
    _Float16 *bvh = metal_buffer_contents(kv_b_v);
    for (size_t index = 0; index < q_values; ++index)
        qh[index] = (_Float16)((int)(index % 31) - 15) * (_Float16)0.03125f;
    for (size_t index = 0; index < GRANITE_MLA_KV_A_WIDTH; ++index)
        kh[index] = (_Float16)((int)(index % 23) - 11) * (_Float16)0.047f;
    _Float16 codes[GRANITE_MLA_KV_RANK];
#if GRANITE_MLA_LATENT_BITS == 4
    /* Fixed words check the nibble order, signed scales, zero and tied peaks.
     * Group 196 contains the last K coordinate and the first three V coordinates. */
    const struct {
        _Float16 input[4], decoded[4];
        uint32_t word;
    } blocks[] = {
        {{0, 0, 0, 0}, {0, 0, 0, 0}, 0},
        {{-8, 7, -3, 2}, {-8, 7, -3, 2}, 0x2d783c00},
        {{8, -7, -2.5, 1}, {8, -7, -3, 1}, 0xf378bc00},
        {{-4, 4, -0.875, 0.25}, {-4, 3.5, -1, 0.5}, 0x1e783800},
        {{2, 1, -1, 0.25}, {2, 1, -1, 0.25}, 0xf4c8b400},
    };
    const size_t block_count = sizeof blocks / sizeof blocks[0];
    for (size_t i = 0; i < GRANITE_MLA_KV_RANK / 4; ++i) {
        size_t b = i % block_count;
        memcpy(kh + 4 * i, blocks[b].input, sizeof blocks[b].input);
        memcpy(codes + 4 * i, blocks[b].decoded, sizeof blocks[b].decoded);
    }
#else
    for (size_t i = 0; i < GRANITE_MLA_KV_RANK; ++i) {
#if GRANITE_MLA_QUANTIZED
        kh[i] = (_Float16)(((int)(i % 561) - 280) * 0.5f);
        codes[i] = (_Float16)fmaxf(-127, fminf(127, nearbyintf((float)kh[i])));
#else
        codes[i] = kh[i];
#endif
    }
#endif
    memset(bkh, 0, kv_b_k_values * sizeof(_Float16));
    memset(bvh, 0, kv_b_v_values * sizeof(_Float16));
    const size_t rows = GRANITE_MLA_ATTENTION_DIM;
    for (size_t row = 0; row < rows; ++row) {
        size_t latent_k = (row * 19 + 7) % rank_k;
        bkh[row * rank_k + latent_k] =
            (_Float16)(0.25f + (row % 5) * 0.03125f);
        size_t latent_v = (row * 23 + 11) % rank_v;
        bvh[row * rank_v] = 0.5;
        bvh[row * rank_v + latent_v] =
            (_Float16)(0.375f + (row % 7) * 0.015625f);
    }
    memset(metal_buffer_contents(cache), 0,
           4 * cache_values * sizeof(_Float16));
    memset(metal_buffer_contents(scores), 0,
           GRANITE_HEADS * 4 * sizeof(float));

    _Float16 *q_original = malloc(q_values * sizeof(_Float16));
    _Float16 *key_original = malloc(
        GRANITE_MLA_QK_ROPE * sizeof(_Float16));
    assert(q_original && key_original);
    memcpy(q_original, qh, q_values * sizeof(_Float16));
    memcpy(key_original,
           kh + GRANITE_MLA_KV_RANK,
           GRANITE_MLA_QK_ROPE * sizeof(_Float16));

    GraniteTransMLAParams params = {
        .position = 37,
        .layer = 0,
        .sequence = 0,
        .context = 4,
        .count = 1,
        .rank_k = rank_k,
        .rank_v = rank_v,
        .kv_width = GRANITE_MLA_KV_A_WIDTH,
    };
    MetalBinding rope[] = {
        {rope_q, 0}, {q, 0}, {kv_a, 0}, {rope_key, 0}
    };
    dispatch(
        "granite_transmla_rope", rope, 4, &params,
        GRANITE_MLA_Q_WIDTH, 256);
    metal_commit_and_wait();

    qh = metal_buffer_contents(rope_q);
    _Float16 *rh = metal_buffer_contents(rope_key);
    for (uint32_t head = 0; head < GRANITE_HEADS; ++head) {
        const _Float16 *source = q_original +
            head * GRANITE_MLA_Q_HEAD_DIM + GRANITE_MLA_QK_NOPE;
        _Float16 *output = qh +
            head * GRANITE_MLA_Q_HEAD_DIM + GRANITE_MLA_QK_NOPE;
        for (uint32_t pair = 0;
             pair < GRANITE_MLA_QK_ROPE / 2; ++pair) {
            float angle = params.position *
                powf(
                    GRANITE_ROPE_THETA,
                    -2.0f * pair / GRANITE_MLA_QK_ROPE);
            float expected0 =
                (float)source[pair * 2] * cosf(angle) -
                (float)source[pair * 2 + 1] * sinf(angle);
            float expected1 =
                (float)source[pair * 2] * sinf(angle) +
                (float)source[pair * 2 + 1] * cosf(angle);
            if (!close_float((float)output[pair], expected0, 0.002f) ||
                !close_float(
                    (float)output[pair + GRANITE_MLA_QK_ROPE / 2],
                    expected1, 0.002f)) {
                fprintf(
                    stderr,
                    "rope mismatch h=%u p=%u actual=(%g,%g) "
                    "expected=(%g,%g) source=(%g,%g) angle=%g\n",
                    head, pair,
                    (float)output[pair],
                    (float)output[pair + GRANITE_MLA_QK_ROPE / 2],
                    expected0, expected1,
                    (float)source[pair * 2],
                    (float)source[pair * 2 + 1],
                    angle);
                assert(0);
            }
            if (head == 0) {
                float key0 =
                    (float)key_original[pair * 2] * cosf(angle) -
                    (float)key_original[pair * 2 + 1] * sinf(angle);
                float key1 =
                    (float)key_original[pair * 2] * sinf(angle) +
                    (float)key_original[pair * 2 + 1] * cosf(angle);
                assert(close_float((float)rh[pair], key0, 0.002f));
                assert(close_float(
                    (float)rh[pair + GRANITE_MLA_QK_ROPE / 2],
                    key1, 0.002f));
            }
        }
    }

    MetalBinding append[] = {{cache, 0}, {kv_a, 0}, {rope_key, 0}};
    dispatch(
        "granite_transmla_cache_append", append, 3, &params,
        GRANITE_MLA_APPEND_WIDTH, 256);
    metal_barrier();
    GraniteTransMLAParams batch = params;
    batch.sequence = 1;
    batch.count = 2;
    dispatch("granite_transmla_cache_append_batched", append, 3, &batch,
             GRANITE_MLA_APPEND_WIDTH, 256);
    metal_commit_and_wait();
    _Float16 *cache_row = metal_buffer_contents(cache);
    assert(memcmp(cache_row, cache_row + cache_values, GRANITE_MLA_KV_CACHE_BYTES) == 0);
    _Float16 key[GRANITE_KV_WIDTH];
    memcpy(key, codes, rank_k * sizeof(*key));
    memcpy(key + rank_k, rh, GRANITE_MLA_QK_ROPE * sizeof(*key));
#if GRANITE_MLA_QUANTIZED
#if GRANITE_MLA_LATENT_BITS == 4
    for (size_t i = 0; i < GRANITE_MLA_KV_RANK / 4; ++i) {
        uint32_t word;
        memcpy(&word, cache_row + 2 * i, sizeof word);
        assert(word == blocks[i % block_count].word);
    }
#else
    for (size_t i = 0; i < GRANITE_MLA_KV_RANK; ++i)
        assert(((int8_t *)cache_row)[i] == codes[i]);
#endif
    assert(memcmp(cache_row + GRANITE_MLA_KV_RANK / 2, rh,
                  GRANITE_MLA_QK_ROPE * sizeof(*rh)) == 0);
    MetalBinding expand[] = {{latent, 0}, {cache, 0}};
    uint32_t expand_groups[] = {(key_width + 31) / 32, 2, 1};
    uint32_t expand_threads[] = {32, 1, 1};
    metal_dispatch_custom("granite_transmla_expand_keys", expand, 2,
                          &batch, sizeof batch, expand_groups, expand_threads);
    metal_commit_and_wait();
    _Float16 *expanded = metal_buffer_contents(latent);
    for (uint32_t i = 0; i < 2 * key_width; ++i)
        assert(expanded[i] == key[i % key_width]);
#else
    assert(memcmp(cache_row, key, key_width * sizeof(*key)) == 0);
    assert(memcmp(cache_row + key_width, codes + rank_k, rank_v * sizeof(*codes)) == 0);
#endif
    MetalBinding transpose[] = {{latent, 0}, {cache, 0}};
    uint32_t transpose_groups[] = {1, (rank_v + 31) / 32, 1};
    uint32_t transpose_threads[] = {2, 32, 1};
    metal_dispatch_custom("granite_transmla_latent_transpose", transpose, 2,
                          &batch, sizeof batch, transpose_groups, transpose_threads);
    metal_commit_and_wait();
    _Float16 *lh = metal_buffer_contents(latent);
    for (uint32_t i = 0; i < 2 * rank_v; ++i)
        assert(lh[i] == codes[rank_k + i / 2]);

    MetalBinding absorb[] = {
        {absorbed, 0}, {rope_q, 0}, {kv_b_k, 0}
    };
    dispatch(
        "granite_transmla_absorb", absorb, 3, &params,
        query_values, 256);
    metal_commit_and_wait();
    _Float16 *ah = metal_buffer_contents(absorbed);
    for (uint32_t head = 0; head < GRANITE_HEADS; ++head) {
        for (uint32_t latent_index = 0;
             latent_index < rank_k; ++latent_index) {
            float expected = 0.0f;
            for (uint32_t dimension = 0;
                 dimension < GRANITE_MLA_QK_NOPE; ++dimension) {
                uint64_t row =
                        (uint64_t)head * GRANITE_MLA_QK_NOPE +
                        dimension;
                expected +=
                    (float)qh[
                        head * GRANITE_MLA_Q_HEAD_DIM + dimension] *
                    (float)bkh[row * rank_k + latent_index];
            }
            size_t offset = head * key_width + latent_index;
            assert(close_float(
                (float)ah[offset], expected, 0.004f));
        }
        for (uint32_t dimension = 0;
             dimension < GRANITE_MLA_QK_ROPE; ++dimension)
            assert(ah[head * key_width + rank_k + dimension] ==
                qh[
                    head * GRANITE_MLA_Q_HEAD_DIM +
                    GRANITE_MLA_QK_NOPE + dimension]);
    }

    MetalBinding score[] = {{scores, 0}, {absorbed, 0}, {cache, 0}};
    dispatch(
        "granite_transmla_scores", score, 3, &params,
        GRANITE_HEADS, 256);
    metal_commit_and_wait();
    float *score_values = metal_buffer_contents(scores);
    for (uint32_t head = 0; head < GRANITE_HEADS; ++head) {
        float expected = 0.0f;
        for (uint32_t value = 0; value < key_width; ++value)
            expected += (float)ah[head * key_width + value] * (float)key[value];
        assert(close_float(
            score_values[(size_t)head * params.context],
            expected * GRANITE_ATTENTION_SCALE,
            0.004f));
    }

    MetalBinding softmax[] = {{scores, 0}};
    uint32_t groups[] = {GRANITE_HEADS, 1, 1};
    uint32_t threads[] = {32, 1, 1};
    metal_dispatch_custom(
        "granite_transmla_softmax", softmax, 1,
        &params, sizeof params, groups, threads);
    metal_commit_and_wait();
    score_values = metal_buffer_contents(scores);
    for (uint32_t head = 0; head < GRANITE_HEADS; ++head)
        assert(score_values[(size_t)head * params.context] == 1.0f);

    MetalBinding latent_bindings[] = {
        {latent, 0}, {scores, 0}, {cache, 0}
    };
    dispatch(
        "granite_transmla_latent_attention",
        latent_bindings, 3, &params,
        GRANITE_HEADS * rank_v, 256);
    metal_commit_and_wait();
    for (uint32_t head = 0; head < GRANITE_HEADS; ++head)
        for (uint32_t value = 0; value < rank_v; ++value)
            assert(lh[head * rank_v + value] == codes[rank_k + value]);

    MetalBinding value[] = {
        {attention, 0}, {latent, 0}, {kv_b_v, 0}
    };
    const char *kernels[] = {"granite_transmla_value_project",
                             "granite_transmla_value_project_batched"};
    for (size_t i = 0; i < 2; ++i) {
        dispatch(kernels[i], value, 3, &params, GRANITE_MLA_ATTENTION_DIM, 256);
        metal_commit_and_wait();
        _Float16 *oh = metal_buffer_contents(attention);
        for (size_t row = 0; row < rows; ++row) {
            size_t head = row / GRANITE_MLA_VALUE;
            float expected = 0.0f;
            for (uint32_t j = 0; j < rank_v; ++j)
                expected += (float)lh[head * rank_v + j] * (float)bvh[row * rank_v + j];
            assert(close_float((float)oh[row], expected, 0.006f));
        }
    }

    const uint32_t gemm_tokens = 64, gemm_rows = 69;
    const size_t gemm_width = key_width;
    const size_t stride = GRANITE_MLA_QUANTIZED ? key_width : cache_values;
    void *gemm_input = metal_allocate_buffer(
        gemm_tokens * gemm_width * sizeof(_Float16));
    void *gemm_weights = metal_allocate_buffer(
        gemm_rows * stride * sizeof(_Float16));
    void *gemm_float = metal_allocate_buffer(
        gemm_tokens * gemm_rows * sizeof(float));
    void *gemm_half = metal_allocate_buffer(
        gemm_tokens * gemm_rows * sizeof(_Float16));
    assert(gemm_input && gemm_weights && gemm_float && gemm_half);
    _Float16 *gi = metal_buffer_contents(gemm_input);
    _Float16 *gw = metal_buffer_contents(gemm_weights);
    for (size_t index = 0;
         index < (size_t)gemm_tokens * gemm_width; ++index)
        gi[index] = (_Float16)(
            (int)(index % 17) - 8) * (_Float16)0.03125f;
    for (size_t index = 0;
         index < (size_t)gemm_rows * stride; ++index)
        gw[index] = index % stride < gemm_width ?
            (_Float16)((int)(index % 17) - 8) * (_Float16)0.046875f : 5;
    GraniteTransMLABatchParams gemm_params = {
        .tokens = gemm_tokens,
        .count = gemm_rows,
        .rows = gemm_rows,
        .cols = gemm_width,
        .rank_k = rank_k, .rank_v = rank_v,
        .scale = 0.0078125f,
    };
    MetalBinding score_gemm[] = {
        {gemm_float, 0}, {gemm_input, 0}, {gemm_weights, 0},
    };
    uint32_t gemm_groups[] = {1, 2, 1};
    uint32_t gemm_threads[] = {128, 1, 1};
    metal_dispatch_custom(
        "granite_transmla_gemm_f32", score_gemm, 3,
        &gemm_params, sizeof gemm_params,
        gemm_groups, gemm_threads);
    metal_commit_and_wait();
    float *gf = metal_buffer_contents(gemm_float);
    for (uint32_t token = 0; token < gemm_tokens; ++token) {
        for (uint32_t row = 0; row < gemm_rows; ++row) {
            float expected = 0.0f;
            for (uint32_t column = 0;
                 column < gemm_width; ++column)
                expected +=
                    (float)gi[
                        (size_t)token * gemm_width + column] *
                    (float)gw[
                        (size_t)row * stride + column];
            expected *= gemm_params.scale;
            assert(close_float(
                gf[(size_t)token * gemm_rows + row],
                expected, 0.004f));
        }
    }
    for (size_t row = 0; row < gemm_rows; ++row)
        memmove(gw + row * gemm_width, gw + row * stride, gemm_width * sizeof(*gw));
    MetalBinding latent_gemm[] = {
        {gemm_half, 0}, {gemm_input, 0}, {gemm_weights, 0},
    };
    gemm_params.scale = 1.0f;
    metal_dispatch_custom(
        "granite_transmla_gemm_f16", latent_gemm, 3,
        &gemm_params, sizeof gemm_params,
        gemm_groups, gemm_threads);
    metal_commit_and_wait();
    _Float16 *gh = metal_buffer_contents(gemm_half);
    for (uint32_t token = 0; token < gemm_tokens; ++token) {
        for (uint32_t row = 0; row < gemm_rows; ++row) {
            float expected = gf[
                (size_t)token * gemm_rows + row] /
                0.0078125f;
            assert(close_float(
                (float)gh[(size_t)token * gemm_rows + row],
                expected, 0.006f));
        }
    }

    free(key_original);
    free(q_original);
    return 0;
}
