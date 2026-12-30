/*
 * Gemma 4 31B text tower, FP16 prefill oracle (Step 2a).
 *
 * Implements the frozen formulas in engines/gemma-4-31b/SPEC.md against
 * the pinned transformers reference (f49b28caecaa62d8ada68f639d06aad8b2aea7b6):
 *   residual + post_attention_layernorm(attn(input_layernorm(x)))
 *   residual + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))
 *   then * layer_scalar
 * Attention: per-head q/k norms, RoPE on q/k only, score scale 1.0,
 * sliding layers masked by gemma4_attention_allowed(), full layers use
 * V = weightless v_norm of the raw k_proj output (no v_proj).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemma4_forward.h"
#include "gemma4_layer.h"
#include "gemma4_prefill.h"
#include "gemma4_weights.h"

static const float *f32_ptr(const Gemma4Tensor *t) { return (const float *)t->host_ptr; }

/* y[t * out_dim + o] = sum_i x[t * in_dim + i] * w[o * in_dim + i].
 * w is FP16 row-major [out_dim][in_dim]. Each weight row is decoded once
 * into scratch and reused for every token. */
static void gemm_fp16(const Gemma4Tensor *w, const float *x, float *y,
                      int rows, int in_dim, int out_dim, float *scratch) {
    const uint16_t *wp = (const uint16_t *)w->host_ptr;
    for (int o = 0; o < out_dim; o++) {
        const uint16_t *row = wp + (size_t)o * (size_t)in_dim;
        for (int i = 0; i < in_dim; i++) scratch[i] = gemma4_half_to_float(row[i]);
        for (int t = 0; t < rows; t++) {
            const float *xt = x + (size_t)t * (size_t)in_dim;
            double acc = 0.0;
            for (int i = 0; i < in_dim; i++) acc += (double)xt[i] * (double)scratch[i];
            y[(size_t)t * (size_t)out_dim + o] = (float)acc;
        }
    }
}

static void rmsnorm_rows(const float *x, const float *weight, int rows, int dim,
                         float *out) {
    for (int t = 0; t < rows; t++)
        gemma4_rmsnorm(x + (size_t)t * dim, weight, dim, GEMMA4_RMS_EPS,
                       out + (size_t)t * dim);
}

/* Per-head RMSNorm (with weight, or weightless when weight == NULL) over
 * a [rows][heads][head_dim] buffer. */
static void norm_heads(float *buf, int rows, int heads, int head_dim,
                       const float *weight) {
    float *tmp = (float *)malloc((size_t)head_dim * sizeof(float));
    if (!tmp) {
        fprintf(stderr, "[Gemma4] Out of memory in norm_heads.\n");
        exit(1);
    }
    for (int t = 0; t < rows; t++)
        for (int h = 0; h < heads; h++) {
            float *vec = buf + ((size_t)t * heads + h) * head_dim;
            gemma4_rmsnorm(vec, weight, head_dim, GEMMA4_RMS_EPS, tmp);
            memcpy(vec, tmp, (size_t)head_dim * sizeof(float));
        }
    free(tmp);
}

static void rope_heads(float *buf, int rows, int heads, int head_dim, int layer) {
    float *cos = (float *)malloc((size_t)head_dim * sizeof(float));
    float *sin = (float *)malloc((size_t)head_dim * sizeof(float));
    if (!cos || !sin) {
        fprintf(stderr, "[Gemma4] Out of memory in rope_heads.\n");
        free(cos);
        free(sin);
        exit(1);
    }
    for (int t = 0; t < rows; t++) {
        gemma4_rope_cos_sin(layer, t, cos, sin);
        for (int h = 0; h < heads; h++)
            gemma4_apply_rope(buf + ((size_t)t * heads + h) * head_dim, cos, sin, head_dim);
    }
    free(cos);
    free(sin);
}

void gemma4_prefill_free(Gemma4PrefillOutput *out) {
    if (!out) return;
    free(out->hidden_states);
    free(out->logits);
    out->hidden_states = NULL;
    out->logits = NULL;
    out->n_tokens = 0;
    out->num_layers = 0;
}

int gemma4_prefill_fp16(const Gemma4ModelWeights *model, const int32_t *tokens,
                        int n_tokens, int num_layers, Gemma4PrefillOutput *out) {
    if (!model || !tokens || !out) return -1;
    if (n_tokens < 1 || n_tokens > GEMMA4_INITIAL_CONTEXT_CAP) return -1;
    if (num_layers < 1 || num_layers > GEMMA4_LAYERS) return -1;
    memset(out, 0, sizeof(*out));

    const int H = GEMMA4_HIDDEN;
    const int M = GEMMA4_MLP;
    const int max_q_dim = GEMMA4_HEADS * GEMMA4_FULL_HEAD_DIM;   /* 16384 */
    const int max_k_dim = GEMMA4_SLIDING_KV_HEADS * GEMMA4_SLIDING_HEAD_DIM; /* 4096 */

    float *hidden = NULL, *x = NULL, *x_norm = NULL, *proj = NULL;
    float *q = NULL, *k = NULL, *v = NULL, *attn_out = NULL;
    float *gate = NULL, *up = NULL, *row = NULL, *scratch = NULL, *scores = NULL;

    hidden = (float *)malloc((size_t)(num_layers + 1) * n_tokens * H * sizeof(float));
    x = (float *)malloc((size_t)n_tokens * H * sizeof(float));
    x_norm = (float *)malloc((size_t)n_tokens * H * sizeof(float));
    proj = (float *)malloc((size_t)n_tokens * H * sizeof(float));
    q = (float *)malloc((size_t)n_tokens * max_q_dim * sizeof(float));
    k = (float *)malloc((size_t)n_tokens * max_k_dim * sizeof(float));
    v = (float *)malloc((size_t)n_tokens * max_k_dim * sizeof(float));
    attn_out = (float *)malloc((size_t)n_tokens * max_q_dim * sizeof(float));
    gate = (float *)malloc((size_t)n_tokens * M * sizeof(float));
    up = (float *)malloc((size_t)n_tokens * M * sizeof(float));
    row = (float *)malloc((size_t)H * sizeof(float));
    scratch = (float *)malloc((size_t)M * sizeof(float));
    scores = (float *)malloc((size_t)n_tokens * sizeof(float));
    if (!hidden || !x || !x_norm || !proj || !q || !k || !v || !attn_out ||
        !gate || !up || !row || !scratch || !scores) {
        fprintf(stderr, "[Gemma4] Out of memory allocating prefill workspace.\n");
        goto fail;
    }

    /* Scaled embedding: token_embd[id] * sqrt(hidden). */
    {
        const uint16_t *emb = (const uint16_t *)model->token_embd.host_ptr;
        for (int t = 0; t < n_tokens; t++) {
            const uint16_t *src = emb + (size_t)tokens[t] * H;
            float *dst = hidden + (size_t)t * H;
            for (int i = 0; i < H; i++) dst[i] = gemma4_half_to_float(src[i]) * GEMMA4_EMBED_SCALE;
            memcpy(x + (size_t)t * H, dst, (size_t)H * sizeof(float));
        }
    }

    for (int layer = 0; layer < num_layers; layer++) {
        const Gemma4LayerWeights *lw = &model->layers[layer];
        const int is_full = GEMMA4_IS_FULL(layer);
        const int head_dim = GEMMA4_HEAD_DIM(layer);
        const int kv_heads = GEMMA4_KV_HEADS(layer);
        const int q_dim = GEMMA4_Q_DIM(layer);
        const int k_dim = GEMMA4_K_DIM(layer);
        const int n_rep = GEMMA4_HEADS / kv_heads;

        /* --- Attention --- */
        rmsnorm_rows(x, f32_ptr(&lw->attn_norm), n_tokens, H, x_norm);
        gemm_fp16(&lw->wq, x_norm, q, n_tokens, H, q_dim, scratch);
        gemm_fp16(&lw->wk, x_norm, k, n_tokens, H, k_dim, scratch);
        if (!is_full) {
            gemm_fp16(&lw->wv, x_norm, v, n_tokens, H, k_dim, scratch);
            /* Weightless v_norm on the v_proj output. */
            norm_heads(v, n_tokens, kv_heads, head_dim, NULL);
        } else {
            /* k_eq_v: V is the weightless norm of the RAW k_proj output,
             * before k_norm and before RoPE. */
            memcpy(v, k, (size_t)n_tokens * k_dim * sizeof(float));
            norm_heads(v, n_tokens, kv_heads, head_dim, NULL);
        }
        norm_heads(q, n_tokens, GEMMA4_HEADS, head_dim, f32_ptr(&lw->q_norm));
        norm_heads(k, n_tokens, kv_heads, head_dim, f32_ptr(&lw->k_norm));
        rope_heads(q, n_tokens, GEMMA4_HEADS, head_dim, layer);
        rope_heads(k, n_tokens, kv_heads, head_dim, layer);

        for (int t = 0; t < n_tokens; t++) {
            for (int h = 0; h < GEMMA4_HEADS; h++) {
                const float *qv = q + ((size_t)t * GEMMA4_HEADS + h) * head_dim;
                const float *kv_ptr = k + ((size_t)0 * kv_heads + h / n_rep) * head_dim;
                float *out_vec = attn_out + ((size_t)t * GEMMA4_HEADS + h) * head_dim;
                int count = 0;
                for (int s = 0; s <= t; s++) {
                    if (!gemma4_attention_allowed(layer, t, s)) continue;
                    const float *kk = kv_ptr + (size_t)s * k_dim;
                    double acc = 0.0;
                    for (int d = 0; d < head_dim; d++) acc += (double)qv[d] * (double)kk[d];
                    scores[count++] = (float)acc; /* scale 1.0 */
                }
                float mx = scores[0];
                for (int i = 1; i < count; i++) mx = fmaxf(mx, scores[i]);
                double denom = 0.0;
                for (int i = 0; i < count; i++) {
                    scores[i] = expf(scores[i] - mx);
                    denom += (double)scores[i];
                }
                for (int d = 0; d < head_dim; d++) out_vec[d] = 0.0f;
                int visible = 0;
                for (int s = 0; s <= t; s++) {
                    if (!gemma4_attention_allowed(layer, t, s)) continue;
                    const float *vv = v + ((size_t)s * kv_heads + h / n_rep) * head_dim;
                    float w = (float)((double)scores[visible++] / denom);
                    for (int d = 0; d < head_dim; d++) out_vec[d] += w * vv[d];
                }
            }
        }

        gemm_fp16(&lw->wo, attn_out, proj, n_tokens, q_dim, H, scratch);
        for (int t = 0; t < n_tokens; t++) {
            gemma4_rmsnorm(proj + (size_t)t * H, f32_ptr(&lw->post_attn_norm), H,
                           GEMMA4_RMS_EPS, row);
            float *xt = x + (size_t)t * H;
            for (int i = 0; i < H; i++) xt[i] += row[i];
        }

        /* --- MLP: down(gelu_tanh(gate(x)) * up(x)) --- */
        rmsnorm_rows(x, f32_ptr(&lw->pre_ffn_norm), n_tokens, H, x_norm);
        gemm_fp16(&lw->w_gate, x_norm, gate, n_tokens, H, M, scratch);
        gemm_fp16(&lw->w_up, x_norm, up, n_tokens, H, M, scratch);
        for (size_t i = 0; i < (size_t)n_tokens * M; i++)
            gate[i] = gemma4_gelu_tanh(gate[i]) * up[i];
        gemm_fp16(&lw->w_down, gate, proj, n_tokens, M, H, scratch);
        for (int t = 0; t < n_tokens; t++) {
            gemma4_rmsnorm(proj + (size_t)t * H, f32_ptr(&lw->post_ffn_norm), H,
                           GEMMA4_RMS_EPS, row);
            float *xt = x + (size_t)t * H;
            for (int i = 0; i < H; i++) xt[i] += row[i];
        }

        float scalar = f32_ptr(&lw->layer_scalar)[0];
        for (size_t i = 0; i < (size_t)n_tokens * H; i++) x[i] *= scalar;
        memcpy(hidden + (size_t)(layer + 1) * n_tokens * H, x,
               (size_t)n_tokens * H * sizeof(float));
    }

    /* Final norm + tied lm_head + softcap, last position only. */
    {
        float *logits = (float *)malloc((size_t)GEMMA4_VOCAB * sizeof(float));
        float *last_norm = (float *)malloc((size_t)H * sizeof(float));
        if (!logits || !last_norm) {
            fprintf(stderr, "[Gemma4] Out of memory allocating logits.\n");
            free(logits);
            free(last_norm);
            goto fail;
        }
        gemma4_rmsnorm(x + (size_t)(n_tokens - 1) * H, f32_ptr(&model->output_norm),
                       H, GEMMA4_RMS_EPS, last_norm);
        gemm_fp16(&model->lm_head, last_norm, logits, 1, H, GEMMA4_VOCAB, scratch);
        for (int i = 0; i < GEMMA4_VOCAB; i++) logits[i] = gemma4_softcap(logits[i]);
        free(last_norm);
        out->hidden_states = hidden;
        out->logits = logits;
        out->n_tokens = n_tokens;
        out->num_layers = num_layers;
    }

    free(x);
    free(x_norm);
    free(proj);
    free(q);
    free(k);
    free(v);
    free(attn_out);
    free(gate);
    free(up);
    free(row);
    free(scratch);
    free(scores);
    return 0;

fail:
    free(hidden);
    free(x);
    free(x_norm);
    free(proj);
    free(q);
    free(k);
    free(v);
    free(attn_out);
    free(gate);
    free(up);
    free(row);
    free(scratch);
    free(scores);
    return -1;
}