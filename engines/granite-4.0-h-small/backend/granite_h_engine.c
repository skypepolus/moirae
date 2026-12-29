#include <stdatomic.h>
#include "moirae_memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "granite_h_config.h"
#include "granite_h_metal.h"
#include "granite_h_weights.h"
#include "moirae_generation_limit.h"
/* Sampling defaults: the model card gives none, so decoding is greedy unless
 * overridden with -D (see include/moirae_sampler.h). */
#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE 0
#endif
#include "moirae_sampler.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"
#include "prefill_progress.h"

/*
 * MOIRAE_HISTORY_CHECKPOINT: a pure Mamba model that lets its history start over.
 * MOIRAE_STATE_CHECKPOINT: a hybrid that only resumes from a checkpoint after a restart.
 */
#if defined(MOIRAE_HISTORY_CHECKPOINT) && defined(MOIRAE_STATE_CHECKPOINT)
#error "A build either resets its history or only resumes from a checkpoint"
#endif
#if defined(MOIRAE_HISTORY_CHECKPOINT) || defined(MOIRAE_STATE_CHECKPOINT)
#define GH_CHECKPOINT 1
#endif

int prepare_temp_kv_cache_path(uint64_t, char *, size_t);
void *create_temp_kv_cache(const char *, size_t, int *);
void *map_persistent_kv_cache(const char *, size_t, int *);
int setup_uds_server(const char *);
int server_receive_frame(int, UDSControlFrame *);
int connect_uds(const char *);
int send_control_frame(int, const UDSControlFrame *);
void *map_readonly_aot_file(const char *, size_t *);

#define TAG GH_TAG
/* Selects the default weight directory; the kernels follow each tensor's stored type. */
#ifndef GH_PRECISION
#define GH_PRECISION "fp16"
#endif
#define BATCH_MAX 512u
#define PAIRS_MAX (BATCH_MAX * GH_TOPK)
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
/* The largest matrix a batched product stages as FP16, in values. */
#define STAGE_VALUES MAX2(MAX2((size_t)GH_MAMBA_PROJ * GH_HIDDEN, (size_t)2 * GH_EXPERT_WIDTH * GH_HIDDEN), \
                          MAX2((size_t)2 * GH_SHARED_WIDTH * GH_HIDDEN, (size_t)GH_ATTENTION_WIDTH * GH_ATTENTION_INPUT))

/* Buffers for batched prefill; rows are tokens unless noted. */
typedef struct {
    void *tokens, *hidden, *norm, *mix, *down;
    void *projection, *conv, *steps, *y, *gated;
    void *q, *k, *v, *attention;
    void *router, *expert_ids, *expert_weights, *shared, *shared_mid;
    void *original, *joined, *joined_norm, *adapter, *adapter_out;  /* Zamba2's shared blocks */
    void *conv_half, *x_proj, *dt_in, *bc, *dt_raw, *dt;            /* Mamba 1 */
    /* Rows are routed (token, expert) pairs, grouped by expert. */
    void *pair_token, *pair_position, *expert_in, *expert_pre, *expert_mid, *expert_out;
    void *stage;  /* FP16 copy of the Q8_0 matrix being multiplied */
} Batch;

typedef struct {
    Batch b;
    int batched;
    void *weights, *cache;
    /* Per-session Mamba state: fixed size, independent of the context length. */
    void *ssm_state;   /* [mamba layer][inner][state] FP32 */
    void *conv_state;  /* [mamba layer][conv dim][3] FP16 */
    void *hidden, *norm, *mix, *down;
    void *projection, *conv, *y, *gated;
    void *q, *k, *v, *attention, *scores;
    void *router, *expert_ids, *expert_weights, *expert_mid, *shared, *shared_mid;
    void *original, *joined, *joined_norm, *adapter, *adapter_out;  /* Zamba2's shared blocks */
    void *conv_half, *x_proj, *dt_in, *bc, *dt_raw, *dt;            /* Mamba 1 */
    void *logits, *token;
    const GhWeights *model;
    FILE *dump;
} State;

/* MOIRAE_GRANITE_H_DUMP: raw FP16 hidden state after the embedding and, for
 * every layer, after the mixer and after the feed-forward block, for each
 * token, for comparison with a reference. */
static void dump_hidden(State *s) {
    if (!s->dump) return;
    gh_metal_wait();
    fwrite(gh_metal_contents(s->hidden), sizeof(uint16_t), GH_HIDDEN, s->dump);
    fflush(s->dump);
}

#define BIND(...) (GhBinding[]){__VA_ARGS__}, (uint32_t)(sizeof((GhBinding[]){__VA_ARGS__}) / sizeof(GhBinding))

static void gemv(State *s, void *out, void *in, const GhTensor *weight, uint32_t rows, uint32_t cols) {
    GhParams p = {.rows = rows, .cols = cols, .slot = weight->kq};
    gh_run(weight->kq ? GH_GEMV_K : weight->q8 ? GH_GEMV_Q8 : GH_GEMV,
           BIND({out, 0}, {in, 0}, {s->weights, weight->offset}), &p, rows);
}

static void rmsnorm(State *s, void *out, void *in, uint64_t weight_offset) {
    GhParams p = {.n = GH_HIDDEN, .eps = GH_RMS_EPS};
    gh_run(GH_RMSNORM, BIND({out, 0}, {in, 0}, {s->weights, weight_offset}), &p, 1);
}

static void axpy_n(void *a, void *b, float scale, uint32_t n) {
    GhParams p = {.n = n, .scale = scale};
    gh_run(GH_AXPY, BIND({a, 0}, {b, 0}), &p, n);
}
static void axpy(void *a, void *b, float scale) { axpy_n(a, b, scale, GH_HIDDEN); }

/* Mamba mixer for one token: s->norm -> s->mix. */
static void mamba(State *s, uint32_t layer) {
    const GhWeights *w = s->model;
    void *W = s->weights;
    uint32_t slot = GH_MAMBA_SLOT(layer);
    GhParams p = {.eps = GH_RMS_EPS};
    gemv(s, s->projection, s->norm, &w->mamba_in[layer], GH_MAMBA_PROJ, GH_HIDDEN);
    gh_run(GH_MAMBA_CONV,
           BIND({s->conv, 0}, {s->projection, 0},
                {s->conv_state, (uint64_t)slot * GH_MAMBA_CONV_DIM * (GH_MAMBA_TAPS - 1) * sizeof(uint16_t)},
                {W, w->conv_weight[layer].offset}, {W, w->conv_bias[layer].offset}),
           &p, GH_MAMBA_CONV_DIM);
#if GH_MAMBA1
    /* Step size, B and C come from a projection of the convolution's output. */
    p.n = GH_MAMBA_INNER;
    gh_run(GH_TO_HALF, BIND({s->conv_half, 0}, {s->conv, 0}), &p, GH_MAMBA_INNER);
    gemv(s, s->x_proj, s->conv_half, &w->mamba_x[layer], GH_MAMBA_X_PROJ, GH_MAMBA_INNER);
    p.n = 1;  /* one token */
    gh_run2(GH_MAMBA1_NORMS,
            BIND({s->dt_in, 0}, {s->bc, 0}, {s->x_proj, 0}, {W, w->dt_norm[layer].offset},
                 {W, w->b_norm[layer].offset}, {W, w->c_norm[layer].offset}), &p, 3, 1);
    gemv(s, s->dt_raw, s->dt_in, &w->mamba_dt[layer], GH_MAMBA_INNER, GH_MAMBA_DT_RANK);
    gh_run(GH_MAMBA1_DT, BIND({s->dt, 0}, {s->dt_raw, 0}, {W, w->dt_bias[layer].offset}), &p, GH_MAMBA_INNER);
    gh_run(GH_MAMBA1_SSM,
           BIND({s->gated, 0}, {s->ssm_state, (uint64_t)slot * GH_MAMBA_INNER * GH_MAMBA_STATE * sizeof(float)},
                {s->conv, 0}, {s->dt, 0}, {s->bc, 0}, {s->projection, 0},
                {W, w->a_log[layer].offset}, {W, w->d[layer].offset}), &p, GH_MAMBA_INNER);
    gemv(s, s->mix, s->gated, &w->mamba_out[layer], GH_HIDDEN, GH_MAMBA_INNER);
    return;
#endif
    gh_run(GH_MAMBA_SSM,
           BIND({s->y, 0}, {s->ssm_state, (uint64_t)slot * GH_MAMBA_INNER * GH_MAMBA_STATE * sizeof(float)},
                {s->conv, 0}, {s->projection, 0}, {W, w->a_log[layer].offset}, {W, w->d[layer].offset},
                {W, w->dt_bias[layer].offset}),
           &p, GH_MAMBA_INNER);
    gh_run(GH_MAMBA_NORM, BIND({s->gated, 0}, {s->y, 0}, {s->projection, 0}, {W, w->mamba_norm[layer].offset}), &p,
           GH_MAMBA_GROUPS);
    gemv(s, s->mix, s->gated, &w->mamba_out[layer], GH_HIDDEN, GH_MAMBA_INNER);
}

/* Grouped-query attention for one token at `position`: s->norm -> s->mix. */
static void attention(State *s, uint32_t layer, uint64_t position) {
    const GhWeights *w = s->model;
    GhParams p = {.position = position, .slot = GH_ATTENTION_SLOT(layer)};
    gemv(s, s->q, s->norm, &w->q[layer], GH_HIDDEN, GH_HIDDEN);
    gemv(s, s->k, s->norm, &w->k[layer], GH_KV_WIDTH, GH_HIDDEN);
    gemv(s, s->v, s->norm, &w->v[layer], GH_KV_WIDTH, GH_HIDDEN);
    gh_run(GH_KV_APPEND, BIND({s->cache, 0}, {s->k, 0}, {s->v, 0}), &p, GH_KV_CACHE_VALUES);
    p.position = position + 1;  /* visible tokens, including this one */
    gh_run(GH_ATTENTION_SCORES, BIND({s->scores, 0}, {s->q, 0}, {s->cache, 0}), &p, GH_HEADS * p.position);
    gh_run(GH_ATTENTION_SOFTMAX, BIND({s->scores, 0}), &p, GH_HEADS);
    gh_run(GH_ATTENTION_VALUES, BIND({s->attention, 0}, {s->scores, 0}, {s->cache, 0}), &p,
           GH_HEADS * (GH_HEAD_DIM / 4));
    gemv(s, s->mix, s->attention, &w->o[layer], GH_HIDDEN, GH_HIDDEN);
}

#if GH_SHARED_BLOCKS
/* Zamba2's shared transformer block before hybrid layer `layer`, for one token:
 * s->hidden and the token's embedding -> s->down, the correction to add to the
 * Mamba layer's input. The block has no residual connections of its own. */
static void shared_block(State *s, uint32_t layer, uint64_t position) {
    const GhWeights *w = s->model;
    void *W = s->weights;
    uint32_t slot = GH_HYBRID_SLOT(layer), block = GH_BLOCK_LAYER(slot);
    GhParams p = {.position = position, .slot = slot, .n = 1};
    gh_run2(GH_CONCAT, BIND({s->joined, 0}, {s->hidden, 0}, {s->original, 0}), &p, GH_ATTENTION_INPUT, 1);
    GhParams norm = {.n = GH_ATTENTION_INPUT, .eps = GH_RMS_EPS};
    gh_run(GH_RMSNORM, BIND({s->joined_norm, 0}, {s->joined, 0}, {W, w->shared_norm[block].offset}), &norm, 1);
    gemv(s, s->q, s->joined_norm, &w->q[block], GH_ATTENTION_WIDTH, GH_ATTENTION_INPUT);
    gemv(s, s->k, s->joined_norm, &w->k[block], GH_KV_WIDTH, GH_ATTENTION_INPUT);
    gemv(s, s->v, s->joined_norm, &w->v[block], GH_KV_WIDTH, GH_ATTENTION_INPUT);
    gh_run2(GH_ROPE, BIND({s->q, 0}, {s->k, 0}), &p, (GH_HEADS + GH_KV_HEADS) * (GH_HEAD_DIM / 2), 1);
    gh_run(GH_KV_APPEND, BIND({s->cache, 0}, {s->k, 0}, {s->v, 0}), &p, GH_KV_CACHE_VALUES);
    p.position = position + 1;  /* visible tokens, including this one */
    gh_run(GH_ATTENTION_SCORES, BIND({s->scores, 0}, {s->q, 0}, {s->cache, 0}), &p, GH_HEADS * p.position);
    gh_run(GH_ATTENTION_SOFTMAX, BIND({s->scores, 0}), &p, GH_HEADS);
    gh_run(GH_ATTENTION_VALUES, BIND({s->attention, 0}, {s->scores, 0}, {s->cache, 0}), &p,
           GH_HEADS * (GH_HEAD_DIM / 4));
    gemv(s, s->mix, s->attention, &w->o[block], GH_HIDDEN, GH_ATTENTION_WIDTH);
    rmsnorm(s, s->norm, s->mix, w->shared_ffn_norm[block].offset);
    /* MLP: the shared gate/up projection plus this layer's low-rank adapter. */
    gemv(s, s->shared, s->norm, &w->shared_in[block], 2 * GH_SHARED_WIDTH, GH_HIDDEN);
    gemv(s, s->adapter, s->norm, &w->adapter_a[layer], GH_ADAPTER_RANK, GH_HIDDEN);
    gemv(s, s->adapter_out, s->adapter, &w->adapter_b[layer], 2 * GH_SHARED_WIDTH, GH_ADAPTER_RANK);
    axpy_n(s->shared, s->adapter_out, 1.0f, 2 * GH_SHARED_WIDTH);
    GhParams split = {.n = GH_SHARED_WIDTH};
    gh_run(GH_SWIGLU_SPLIT, BIND({s->shared_mid, 0}, {s->shared, 0}), &split, GH_SHARED_WIDTH);
    gemv(s, s->mix, s->shared_mid, &w->shared_out[block], GH_HIDDEN, GH_SHARED_WIDTH);
    gemv(s, s->down, s->mix, &w->linear[layer], GH_HIDDEN, GH_HIDDEN);
}
#endif

static void forward(State *s, uint64_t position) {
    const GhWeights *w = s->model;
    dump_hidden(s);
    for (uint32_t layer = 0; layer < GH_LAYERS; ++layer) {
#if GH_SHARED_BLOCKS
        if (GH_IS_HYBRID(layer)) {
            /* The Mamba layer reads hidden + correction; the residual stream itself is unchanged. */
            shared_block(s, layer, position);
            axpy(s->down, s->hidden, 1.0f);
            rmsnorm(s, s->norm, s->down, w->attention_norm[layer].offset);
        } else
#endif
        rmsnorm(s, s->norm, s->hidden, w->attention_norm[layer].offset);
        if (GH_IS_ATTENTION(layer)) attention(s, layer, position);
        else mamba(s, layer);
        axpy(s->hidden, s->mix, GH_RESIDUAL_MULTIPLIER);
        dump_hidden(s);
#if GH_HAS_FFN
        /* Routed experts (-> s->down), one MLP (-> s->mix), or both, by layer. */
        void *W = s->weights;
        GhParams p = {.n = GH_SHARED_WIDTH};
        int has_moe = GH_LAYER_HAS_MOE(layer), has_mlp = GH_LAYER_HAS_MLP(layer);
        rmsnorm(s, s->norm, s->hidden, w->ffn_norm[layer].offset);
        if (has_moe) {
            gemv(s, s->router, s->norm, &w->router[layer], GH_EXPERTS, GH_HIDDEN);
            gh_run(GH_ROUTE, BIND({s->router, 0}, {s->expert_ids, 0}, {s->expert_weights, 0}), &p, 1);
            const GhTensor *in = &w->expert_in[layer], *out = &w->expert_out[layer];
            GhParams typed = {.slot = in->kq};
            gh_run(in->kq ? GH_MOE_IN_K : in->q8 ? GH_MOE_IN_Q8 : GH_MOE_IN,
                   BIND({s->expert_mid, 0}, {s->norm, 0}, {W, in->offset}, {s->expert_ids, 0}),
                   &typed, GH_TOPK * GH_EXPERT_WIDTH);
            typed.slot = out->kq;
            gh_run(out->kq ? GH_MOE_OUT_K : out->q8 ? GH_MOE_OUT_Q8 : GH_MOE_OUT,
                   BIND({s->down, 0}, {s->expert_mid, 0}, {W, out->offset},
                                    {s->expert_ids, 0}, {s->expert_weights, 0}), &typed, GH_HIDDEN);
        }
        if (has_mlp) {
            gemv(s, s->shared, s->norm, &w->shared_in[layer], 2 * GH_SHARED_WIDTH, GH_HIDDEN);
            gh_run(GH_SWIGLU_SPLIT, BIND({s->shared_mid, 0}, {s->shared, 0}), &p, GH_SHARED_WIDTH);
            gemv(s, s->mix, s->shared_mid, &w->shared_out[layer], GH_HIDDEN, GH_SHARED_WIDTH);
            if (has_moe) axpy(s->down, s->mix, 1.0f);
        }
        axpy(s->hidden, has_moe ? s->down : s->mix, GH_RESIDUAL_MULTIPLIER);
        dump_hidden(s);
#endif
    }
}

/* C[m, rows] = A[m, cols] x W[rows, cols]^T, where W is `matrix` rows into
 * `weight` (0 except for one expert of a stacked expert tensor). A Q8_0
 * matrix is first written out as FP16; dispatches run in order, so one
 * staging buffer serves every product. */
static void gemm(State *s, void *c, uint64_t c_offset, void *a, uint64_t a_offset, const GhTensor *weight,
                 uint64_t first_row, uint32_t m, uint32_t rows, uint32_t cols) {
    GhParams p = {.n = m, .rows = rows, .cols = cols};
    void *w = s->weights;
    uint64_t w_offset = weight->offset + first_row * cols * sizeof(uint16_t);
    if (weight->kq) {
        /* K-quant blocks hold 256 weights; first_row * cols is a multiple of that for every stacked tensor. */
        GhParams typed = {.rows = rows, .cols = cols, .slot = weight->kq};
        uint64_t block_bytes = weight->kq == 12 ? 144 : 210;
        gh_run(GH_DEQUANTIZE_K, BIND({s->b.stage, 0}, {s->weights, weight->offset + first_row * cols / 256 * block_bytes}),
               &typed, (uint64_t)rows * (cols / 32));
        w = s->b.stage; w_offset = 0;
    } else if (weight->q8) {
        gh_run(GH_DEQUANTIZE, BIND({s->b.stage, 0}, {s->weights, weight->offset + first_row * (cols / 32) * 34}),
               &p, (uint64_t)rows * (cols / 32));
        w = s->b.stage; w_offset = 0;
    }
    gh_run2(GH_GEMM, BIND({c, c_offset}, {a, a_offset}, {w, w_offset}), &p, m, rows);
}
#define GEMM(c, a, weight, m, rows, cols) gemm(s, c, 0, a, 0, weight, 0, m, rows, cols)

static void axpy_batched(void *a, void *b, float scale, uint32_t m) {
    GhParams p = {.n = m * GH_HIDDEN, .scale = scale};
    gh_run(GH_AXPY, BIND({a, 0}, {b, 0}), &p, p.n);
}

/* Runs all layers for m prompt tokens starting at history position `position`.
 * The Mamba recurrence still runs in token order inside its kernel; everything
 * else is a matrix product over the chunk. */
static int prefill_chunk(State *s, const uint32_t *tokens, uint32_t m, uint64_t position,
                         PrefillProgress *progress) {
    Batch *b = &s->b;
    const GhWeights *w = s->model;
    void *W = s->weights;
    const size_t h = sizeof(uint16_t);
    memcpy(gh_metal_contents(b->tokens), tokens, (size_t)m * sizeof(uint32_t));
    GhParams p = {.position = position, .n = m, .scale = GH_EMBEDDING_MULTIPLIER, .eps = GH_RMS_EPS};
    p.rows = w->token_embedding.kq;
    GhKernel embed_kernel =
        w->token_embedding.kq ? GH_EMBED_BATCHED_K : w->token_embedding.q8 ? GH_EMBED_BATCHED_Q8 : GH_EMBED_BATCHED;
    gh_run2(embed_kernel, BIND({b->hidden, 0}, {W, w->token_embedding.offset}, {b->tokens, 0}), &p, GH_HIDDEN, m);
#if GH_SHARED_BLOCKS
    gh_run2(embed_kernel, BIND({b->original, 0}, {W, w->token_embedding.offset}, {b->tokens, 0}), &p, GH_HIDDEN, m);
    p.rows = 0;
#endif
    for (uint32_t layer = 0; layer < GH_LAYERS; ++layer) {
        if (layer && layer % 4 == 0) {
            gh_metal_wait();
            if (prefill_layer(progress, layer)) return -1;
        }
        void *mixer_input = b->hidden;
#if GH_SHARED_BLOCKS
        if (GH_IS_HYBRID(layer)) {
            /* The shared block of shared_block(), for the whole chunk. */
            uint32_t block = GH_BLOCK_LAYER(GH_HYBRID_SLOT(layer));
            p.slot = GH_HYBRID_SLOT(layer);
            gh_run2(GH_CONCAT, BIND({b->joined, 0}, {b->hidden, 0}, {b->original, 0}), &p, GH_ATTENTION_INPUT, m);
            p.cols = GH_ATTENTION_INPUT;
            gh_run(GH_RMSNORM_BATCHED, BIND({b->joined_norm, 0}, {b->joined, 0}, {W, w->shared_norm[block].offset}), &p, m);
            p.cols = 0;
            GEMM(b->q, b->joined_norm, &w->q[block], m, GH_ATTENTION_WIDTH, GH_ATTENTION_INPUT);
            GEMM(b->k, b->joined_norm, &w->k[block], m, GH_KV_WIDTH, GH_ATTENTION_INPUT);
            GEMM(b->v, b->joined_norm, &w->v[block], m, GH_KV_WIDTH, GH_ATTENTION_INPUT);
            gh_run2(GH_ROPE, BIND({b->q, 0}, {b->k, 0}), &p, (GH_HEADS + GH_KV_HEADS) * (GH_HEAD_DIM / 2), m);
            gh_run2(GH_KV_APPEND_BATCHED, BIND({s->cache, 0}, {b->k, 0}, {b->v, 0}), &p, GH_KV_CACHE_VALUES, m);
            gh_run2(GH_ATTENTION_BATCHED, BIND({b->attention, 0}, {b->q, 0}, {s->cache, 0}), &p, GH_HEADS, m);
            GEMM(b->mix, b->attention, &w->o[block], m, GH_HIDDEN, GH_ATTENTION_WIDTH);
            gh_run(GH_RMSNORM_BATCHED, BIND({b->norm, 0}, {b->mix, 0}, {W, w->shared_ffn_norm[block].offset}), &p, m);
            GEMM(b->shared, b->norm, &w->shared_in[block], m, 2 * GH_SHARED_WIDTH, GH_HIDDEN);
            GEMM(b->adapter, b->norm, &w->adapter_a[layer], m, GH_ADAPTER_RANK, GH_HIDDEN);
            GEMM(b->adapter_out, b->adapter, &w->adapter_b[layer], m, 2 * GH_SHARED_WIDTH, GH_ADAPTER_RANK);
            axpy_n(b->shared, b->adapter_out, 1.0f, m * 2 * GH_SHARED_WIDTH);
            GhParams halves = {.rows = m, .cols = GH_SHARED_WIDTH};
            gh_run2(GH_SWIGLU_SPLIT_BATCHED, BIND({b->shared_mid, 0}, {b->shared, 0}), &halves, GH_SHARED_WIDTH, m);
            GEMM(b->mix, b->shared_mid, &w->shared_out[block], m, GH_HIDDEN, GH_SHARED_WIDTH);
            GEMM(b->down, b->mix, &w->linear[layer], m, GH_HIDDEN, GH_HIDDEN);
            axpy_n(b->down, b->hidden, 1.0f, m * GH_HIDDEN);
            mixer_input = b->down;
        }
#endif
        gh_run(GH_RMSNORM_BATCHED, BIND({b->norm, 0}, {mixer_input, 0}, {W, w->attention_norm[layer].offset}), &p, m);
        if (GH_IS_ATTENTION(layer)) {
            p.slot = GH_ATTENTION_SLOT(layer);
            GEMM(b->q, b->norm, &w->q[layer], m, GH_HIDDEN, GH_HIDDEN);
            GEMM(b->k, b->norm, &w->k[layer], m, GH_KV_WIDTH, GH_HIDDEN);
            GEMM(b->v, b->norm, &w->v[layer], m, GH_KV_WIDTH, GH_HIDDEN);
            gh_run2(GH_KV_APPEND_BATCHED, BIND({s->cache, 0}, {b->k, 0}, {b->v, 0}), &p, GH_KV_CACHE_VALUES, m);
            gh_run2(GH_ATTENTION_BATCHED, BIND({b->attention, 0}, {b->q, 0}, {s->cache, 0}), &p, GH_HEADS, m);
            GEMM(b->mix, b->attention, &w->o[layer], m, GH_HIDDEN, GH_HIDDEN);
        } else {
            uint32_t slot = GH_MAMBA_SLOT(layer);
            GhBinding conv_state = {s->conv_state, (uint64_t)slot * GH_MAMBA_CONV_DIM * (GH_MAMBA_TAPS - 1) * h};
            GEMM(b->projection, b->norm, &w->mamba_in[layer], m, GH_MAMBA_PROJ, GH_HIDDEN);
            gh_run2(GH_MAMBA_CONV_BATCHED,
                    BIND({b->conv, 0}, {b->projection, 0}, conv_state, {W, w->conv_weight[layer].offset},
                         {W, w->conv_bias[layer].offset}), &p, GH_MAMBA_CONV_DIM, m);
            gh_run(GH_MAMBA_CONV_STATE, BIND(conv_state, {b->projection, 0}), &p, GH_MAMBA_CONV_DIM);
#if GH_MAMBA1
            GhParams values = {.n = m * GH_MAMBA_INNER};
            gh_run(GH_TO_HALF, BIND({b->conv_half, 0}, {b->conv, 0}), &values, values.n);
            GEMM(b->x_proj, b->conv_half, &w->mamba_x[layer], m, GH_MAMBA_X_PROJ, GH_MAMBA_INNER);
            gh_run2(GH_MAMBA1_NORMS,
                    BIND({b->dt_in, 0}, {b->bc, 0}, {b->x_proj, 0}, {W, w->dt_norm[layer].offset},
                         {W, w->b_norm[layer].offset}, {W, w->c_norm[layer].offset}), &p, 3, m);
            GEMM(b->dt_raw, b->dt_in, &w->mamba_dt[layer], m, GH_MAMBA_INNER, GH_MAMBA_DT_RANK);
            gh_run(GH_MAMBA1_DT, BIND({b->dt, 0}, {b->dt_raw, 0}, {W, w->dt_bias[layer].offset}), &p, values.n);
            gh_run(GH_MAMBA1_SSM,
                   BIND({b->gated, 0}, {s->ssm_state, (uint64_t)slot * GH_MAMBA_INNER * GH_MAMBA_STATE * sizeof(float)},
                        {b->conv, 0}, {b->dt, 0}, {b->bc, 0}, {b->projection, 0},
                        {W, w->a_log[layer].offset}, {W, w->d[layer].offset}), &p, GH_MAMBA_INNER);
#else
            gh_run2(GH_MAMBA_DT, BIND({b->steps, 0}, {b->projection, 0}, {W, w->a_log[layer].offset},
                                      {W, w->dt_bias[layer].offset}), &p, GH_MAMBA_HEADS, m);
            gh_run(GH_MAMBA_SSM_BATCHED,
                   BIND({b->y, 0}, {s->ssm_state, (uint64_t)slot * GH_MAMBA_INNER * GH_MAMBA_STATE * sizeof(float)},
                        {b->conv, 0}, {b->steps, 0}, {W, w->d[layer].offset}), &p, GH_MAMBA_INNER);
            gh_run(GH_MAMBA_NORM_BATCHED,
                   BIND({b->gated, 0}, {b->y, 0}, {b->projection, 0}, {W, w->mamba_norm[layer].offset}), &p,
                   (uint64_t)m * GH_MAMBA_GROUPS);
#endif
            GEMM(b->mix, b->gated, &w->mamba_out[layer], m, GH_HIDDEN, GH_MAMBA_INNER);
        }
        axpy_batched(b->hidden, b->mix, GH_RESIDUAL_MULTIPLIER, m);
#if GH_HAS_FFN
        uint32_t pairs = m * GH_TOPK;
        int has_moe = GH_LAYER_HAS_MOE(layer), has_mlp = GH_LAYER_HAS_MLP(layer);
        gh_run(GH_RMSNORM_BATCHED, BIND({b->norm, 0}, {b->hidden, 0}, {W, w->ffn_norm[layer].offset}), &p, m);
        if (has_moe) {
        GEMM(b->router, b->norm, &w->router[layer], m, GH_EXPERTS, GH_HIDDEN);
        gh_run(GH_ROUTE_BATCHED, BIND({b->router, 0}, {b->expert_ids, 0}, {b->expert_weights, 0}), &p, m);
        /* One readback per layer per chunk: group the routed (token, expert)
         * pairs by expert so each expert runs as a single matrix product. */
        gh_metal_wait();
        const uint16_t *ids = gh_metal_contents(b->expert_ids);
        uint32_t *pair_token = gh_metal_contents(b->pair_token);
        uint32_t *pair_position = gh_metal_contents(b->pair_position);
        uint32_t counts[GH_EXPERTS] = {0}, starts[GH_EXPERTS], filled[GH_EXPERTS] = {0};
        for (uint32_t i = 0; i < pairs; ++i) {
            if (ids[i] >= GH_EXPERTS) return -1;
            ++counts[ids[i]];
        }
        for (uint32_t e = 0, total = 0; e < GH_EXPERTS; total += counts[e++]) starts[e] = total;
        for (uint32_t i = 0; i < pairs; ++i) {
            uint32_t e = ids[i], slot = starts[e] + filled[e]++;
            pair_token[slot] = i / GH_TOPK;
            pair_position[i] = slot;
        }
        gh_run2(GH_MOE_GATHER, BIND({b->expert_in, 0}, {b->norm, 0}, {b->pair_token, 0}), &p, GH_HIDDEN, pairs);
        for (uint32_t e = 0; e < GH_EXPERTS; ++e)
            if (counts[e])
                gemm(s, b->expert_pre, (uint64_t)starts[e] * 2 * GH_EXPERT_WIDTH * h,
                     b->expert_in, (uint64_t)starts[e] * GH_HIDDEN * h,
                     &w->expert_in[layer], (uint64_t)e * 2 * GH_EXPERT_WIDTH, counts[e], 2 * GH_EXPERT_WIDTH, GH_HIDDEN);
        GhParams split = {.rows = pairs, .cols = GH_EXPERT_WIDTH};
        gh_run2(GH_SWIGLU_SPLIT_BATCHED, BIND({b->expert_mid, 0}, {b->expert_pre, 0}), &split, GH_EXPERT_WIDTH, pairs);
        for (uint32_t e = 0; e < GH_EXPERTS; ++e)
            if (counts[e])
                gemm(s, b->expert_out, (uint64_t)starts[e] * GH_HIDDEN * h,
                     b->expert_mid, (uint64_t)starts[e] * GH_EXPERT_WIDTH * h,
                     &w->expert_out[layer], (uint64_t)e * GH_HIDDEN, counts[e], GH_HIDDEN, GH_EXPERT_WIDTH);
        gh_run2(GH_MOE_SCATTER,
                BIND({b->down, 0}, {b->expert_out, 0}, {b->expert_weights, 0}, {b->pair_position, 0}), &p, GH_HIDDEN, m);
        }
        if (has_mlp) {
            GhParams halves = {.rows = m, .cols = GH_SHARED_WIDTH};
            GEMM(b->shared, b->norm, &w->shared_in[layer], m, 2 * GH_SHARED_WIDTH, GH_HIDDEN);
            gh_run2(GH_SWIGLU_SPLIT_BATCHED, BIND({b->shared_mid, 0}, {b->shared, 0}), &halves, GH_SHARED_WIDTH, m);
            GEMM(b->mix, b->shared_mid, &w->shared_out[layer], m, GH_HIDDEN, GH_SHARED_WIDTH);
            if (has_moe) axpy_batched(b->down, b->mix, 1.0f, m);
        }
        axpy_batched(b->hidden, has_moe ? b->down : b->mix, GH_RESIDUAL_MULTIPLIER, m);
#endif
    }
    /* Later CPU writes to the token and pair buffers must not race this chunk. */
    gh_metal_wait();
    return 0;
}

static int allocate_batch(Batch *b) {
    const size_t h = sizeof(uint16_t), f = sizeof(float), m = BATCH_MAX, pairs = PAIRS_MAX;
    struct { void **buffer; size_t bytes; } buffers[] = {
        {&b->tokens, m * sizeof(uint32_t)}, {&b->hidden, m * GH_HIDDEN * h}, {&b->norm, m * GH_HIDDEN * h},
        {&b->mix, m * GH_HIDDEN * h}, {&b->down, m * GH_HIDDEN * h},
        {&b->projection, m * GH_MAMBA_PROJ * h}, {&b->conv, m * GH_MAMBA_CONV_DIM * f},
        {&b->steps, m * GH_MAMBA_HEADS * 2 * f}, {&b->y, m * GH_MAMBA_INNER * f}, {&b->gated, m * GH_MAMBA_INNER * h},
        {&b->q, m * GH_ATTENTION_WIDTH * h}, {&b->k, m * GH_KV_WIDTH * h}, {&b->v, m * GH_KV_WIDTH * h},
        {&b->attention, m * GH_ATTENTION_WIDTH * h},
#if GH_MAMBA1
        {&b->conv_half, m * GH_MAMBA_INNER * h}, {&b->x_proj, m * GH_MAMBA_X_PROJ * h},
        {&b->dt_in, m * GH_MAMBA_DT_RANK * h}, {&b->bc, m * 2 * GH_MAMBA_STATE * h},
        {&b->dt_raw, m * GH_MAMBA_INNER * h}, {&b->dt, m * GH_MAMBA_INNER * f},
#endif
#if GH_SHARED_BLOCKS
        {&b->original, m * GH_HIDDEN * h}, {&b->joined, m * GH_ATTENTION_INPUT * h},
        {&b->joined_norm, m * GH_ATTENTION_INPUT * h}, {&b->adapter, m * GH_ADAPTER_RANK * h},
        {&b->adapter_out, m * 2 * GH_SHARED_WIDTH * h},
#endif
        {&b->router, m * GH_EXPERTS * h}, {&b->expert_ids, pairs * sizeof(uint16_t)}, {&b->expert_weights, pairs * h},
        {&b->shared, m * 2 * GH_SHARED_WIDTH * h}, {&b->shared_mid, m * GH_SHARED_WIDTH * h},
        {&b->pair_token, pairs * sizeof(uint32_t)}, {&b->pair_position, pairs * sizeof(uint32_t)},
        {&b->expert_in, pairs * GH_HIDDEN * h}, {&b->expert_pre, pairs * 2 * GH_EXPERT_WIDTH * h},
        {&b->expert_mid, pairs * GH_EXPERT_WIDTH * h}, {&b->expert_out, pairs * GH_HIDDEN * h},
        {&b->stage, STAGE_VALUES * h},
    };
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
        if (!(*buffers[i].buffer = gh_metal_allocate(buffers[i].bytes))) return -1;
    return 0;
}

static void embed(State *s, uint32_t token) {
    const GhTensor *e = &s->model->token_embedding;
    GhParams p = {.slot = token, .scale = GH_EMBEDDING_MULTIPLIER, .n = e->kq};
    GhKernel kernel = e->kq ? GH_EMBED_K : e->q8 ? GH_EMBED_Q8 : GH_EMBED;
    gh_run(kernel, BIND({s->hidden, 0}, {s->weights, e->offset}), &p, GH_HIDDEN);
#if GH_SHARED_BLOCKS
    /* The shared blocks read the token's embedding again at every hybrid layer. */
    gh_run(kernel, BIND({s->original, 0}, {s->weights, e->offset}), &p, GH_HIDDEN);
#endif
}

static MoiraeSampler sampler;

static uint32_t next_token(State *s) {
    rmsnorm(s, s->norm, s->hidden, s->model->output_norm.offset);
    /* Granite's output projection is the embedding matrix, and its logits are divided by 16. */
    GhParams p = {.n = GH_HIDDEN, .scale = 1.0f / GH_LOGITS_SCALING};
    if (GH_LOGITS_SCALING != 1.0f) gh_run(GH_SCALE, BIND({s->norm, 0}), &p, GH_HIDDEN);
    gemv(s, s->logits, s->norm, &s->model->output, GH_VOCAB, GH_HIDDEN);
    p.n = GH_VOCAB;
    gh_run(GH_ARGMAX, BIND({s->token, 0}, {s->logits, 0}), &p, 1);
    gh_metal_wait();
    if (MOIRAE_SAMPLING) return moirae_sampler_pick(&sampler, gh_metal_contents(s->logits), GH_VOCAB);
    return *(uint32_t *)gh_metal_contents(s->token);
}

#ifdef GH_CHECKPOINT
/* A pure Mamba2 model has only its recurrent state; see include/mamba_checkpoint.h. */
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include "mamba_checkpoint.h"

/* Identifies the model, precision and weights a state belongs to, without reading them all. */
static void checkpoint_fingerprint(const void *map, size_t size, const char *precision,
                                   uint8_t out[MAMBA_CHECKPOINT_FINGERPRINT_SIZE]) {
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    CC_SHA256_Update(&hash, MOIRAE_MODEL_ID, sizeof(MOIRAE_MODEL_ID));
    CC_SHA256_Update(&hash, precision, (CC_LONG)strlen(precision) + 1);
    uint64_t total = size;
    CC_SHA256_Update(&hash, &total, sizeof(total));
    const AOTWeightHeader *header = map;
    size_t table = sizeof(*header) + (size_t)header->num_tensors * sizeof(AOTTensorEntry);
    CC_SHA256_Update(&hash, map, (CC_LONG)(table < size ? table : size));
    const size_t sample = 4096, offsets[] = {(table + sample - 1) / sample * sample, size / 2 / sample * sample,
                                            size > sample ? size - sample : 0};
    for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i)
        if (offsets[i] < size)
            CC_SHA256_Update(&hash, (const uint8_t *)map + offsets[i],
                             (CC_LONG)(size - offsets[i] < sample ? size - offsets[i] : sample));
    CC_SHA256_Final(out, &hash);
}

static int write_all(int descriptor, const void *data, size_t size) {
    const uint8_t *cursor = data;
    while (size) {
        ssize_t written = write(descriptor, cursor, size > (8u << 20) ? (8u << 20) : size);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        cursor += written;
        size -= (size_t)written;
    }
    return 0;
}

/* Replaces <session>/mamba.state atomically, so a reader sees a whole checkpoint or the old one. */
static int checkpoint_save(uint64_t id, uint32_t epoch, uint64_t covers_end, uint32_t flags,
                           const uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE],
                           const void *ssm, size_t ssm_bytes, const void *conv, size_t conv_bytes) {
    char path[4096], temporary[4112];
    if (mamba_checkpoint_path(id, path, sizeof(path)) != 0 ||
        snprintf(temporary, sizeof(temporary), "%s.tmp.%ld", path, (long)getpid()) >= (int)sizeof(temporary)) return -1;
    MambaCheckpointHeader header = {.version = MAMBA_CHECKPOINT_VERSION, .header_size = sizeof(header),
                                    .epoch = epoch, .flags = flags, .covers_end = covers_end,
                                    .ssm_bytes = ssm_bytes, .conv_bytes = conv_bytes};
    memcpy(header.magic, "MAMBAST1", 8);
    memcpy(header.fingerprint, fingerprint, sizeof(header.fingerprint));
    int descriptor = open(temporary, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (descriptor < 0) return -1;
    int result = write_all(descriptor, &header, sizeof(header)) || write_all(descriptor, ssm, ssm_bytes) ||
                 write_all(descriptor, conv, conv_bytes) || fsync(descriptor);
    if (close(descriptor) != 0) result = -1;
    if (result == 0 && rename(temporary, path) != 0) result = -1;
    if (result != 0) unlink(temporary);
    return result;
}

static int read_all(int descriptor, void *data, size_t size) {
    uint8_t *cursor = data;
    while (size) {
        ssize_t received = read(descriptor, cursor, size);
        if (received < 0 && errno == EINTR) continue;
        if (received <= 0) return -1;
        cursor += received;
        size -= (size_t)received;
    }
    return 0;
}

/* Loads the state a checkpoint holds. Returns 0, or -1 with the buffers possibly half written. */
static int checkpoint_load(uint64_t id, const MambaCheckpointHeader *header,
                           void *ssm, size_t ssm_bytes, void *conv, size_t conv_bytes) {
    char path[4096];
    if (mamba_checkpoint_path(id, path, sizeof(path)) != 0) return -1;
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) return -1;
    struct stat info;
    int result = fstat(descriptor, &info) || (size_t)info.st_size != sizeof(*header) + ssm_bytes + conv_bytes ||
                 header->ssm_bytes != ssm_bytes || header->conv_bytes != conv_bytes ||
                 lseek(descriptor, (off_t)sizeof(*header), SEEK_SET) < 0 ||
                 read_all(descriptor, ssm, ssm_bytes) || read_all(descriptor, conv, conv_bytes);
    close(descriptor);
    return result ? -1 : 0;
}

/* How much history may pass between checkpoints. */
static uint64_t checkpoint_threshold(const QwenSession *session) {
    const char *configured = getenv("MOIRAE_HISTORY_CHECKPOINT_TOKENS");
    char *rest = NULL;
    unsigned long long value = configured ? strtoull(configured, &rest, 10) : 0;
    if (configured && rest != configured && !*rest && value > 0) return value;
#ifdef MOIRAE_STATE_CHECKPOINT
    /* A restart replays at most this much: seconds of prefill, against a few hundred MB of state to write. */
    (void)session;
    uint64_t interval = GH_CONTEXT / 4;
    return interval > 8192 ? 8192 : interval < 512 ? 512 : interval;
#else
    uint64_t capacity = atomic_load(&session->metadata->history_capacity);
    uint64_t limit = session->metadata->context_limit;
    return (capacity < limit ? capacity : limit) / 2;
#endif
}
#endif

int main(int argc, char **argv) {
    uint64_t id = 0; int have_id = 0, shutdown_on_eos = 0, shutdown_on_complete = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--session-id") && i + 1 < argc && !have_id &&
            !qwen_session_parse_id(argv[++i], &id)) have_id = 1;
        else if (!strcmp(argv[i], "--shutdown-on-eos")) shutdown_on_eos = 1;
        else if (!strcmp(argv[i], "--shutdown-on-complete")) shutdown_on_complete = 1;
        else { have_id = 0; break; }
    }
    if (!have_id) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits> [--shutdown-on-eos] [--shutdown-on-complete]\n", argv[0]);
        return 2;
    }
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, TAG);
    QwenSession session;
    if (qwen_session_open(id, 0, &session) != 0) {
        fprintf(stderr, TAG " Session %016llX is not initialized; create it with the session_create tool.\n",
                (unsigned long long)id);
        return 1;
    }
    if (strcmp(session.metadata->model, MOIRAE_MODEL_ID)) {
        fprintf(stderr, TAG " Session model is '%s', expected '%s'.\n", session.metadata->model, MOIRAE_MODEL_ID);
        qwen_session_close(&session); return 1;
    }
    int lock = qwen_session_claim_backend(id, &session, (uint32_t)getpid(), MOIRAE_MODEL_ID);
    if (lock < 0) { qwen_session_close(&session); return 1; }
    char backend_path[4096], output_path[4096], cache_path[QWEN_SESSION_KV_PATH_SIZE];
    if (qwen_session_backend_socket_path(id, backend_path, sizeof(backend_path)) ||
        qwen_session_output_socket_path(id, output_path, sizeof(output_path))) return 1;
    const char *override = getenv("MOIRAE_GRANITE_H_WEIGHTS");
    char default_path[4096], moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0 || snprintf(default_path, sizeof(default_path),
                          "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/" GH_PRECISION "/granite_h_weights_aot.bin", moirae_root) >=
                     (int)sizeof(default_path)) return 1;
    const char *path = override && *override ? override : default_path;
    size_t weight_size; void *weight_map = map_readonly_aot_file(path, &weight_size);
    if (!weight_map) { fprintf(stderr, TAG " Cannot mmap AOT weights: %s\n", path); return 1; }
    GhWeights model;
    if (gh_map_weights(weight_map, weight_size, &model)) { fprintf(stderr, TAG " Invalid AOT weight contract.\n"); return 1; }
    if (gh_metal_init(MOIRAE_METALLIB_PATH)) return 1;
    int created = 0;
    /* Only attention layers keep a per-token cache; a model without any gets a token one. */
    size_t cache_bytes = (size_t)GH_ATTENTION_LAYERS * GH_CONTEXT * GH_KV_CACHE_VALUES * sizeof(uint16_t);
    if (!cache_bytes) cache_bytes = PAGE_SIZE_BYTES;
    /* A hybrid that checkpoints keeps its cache in the session directory, so a checkpoint can name it. */
    int kv_persistent = 0, kv_reused = 0;
#ifdef MOIRAE_STATE_CHECKPOINT
    kv_persistent = GH_ATTENTION_LAYERS > 0 && mamba_checkpoint_kv_path(id, cache_path, sizeof(cache_path)) == 0;
    if (GH_ATTENTION_LAYERS > 0 && !kv_persistent)
        fprintf(stderr, TAG " The session path is too long to keep the cache there; restarts will replay the history.\n");
#endif
    void *cache_map = NULL;
    if (kv_persistent) {
        if (qwen_session_set_backend_info(&session, (uint32_t)getpid(), cache_path)) return 1;
        cache_map = map_persistent_kv_cache(cache_path, cache_bytes, &kv_reused);
    } else {
        if (prepare_temp_kv_cache_path(id, cache_path, sizeof(cache_path)) ||
            qwen_session_set_backend_info(&session, (uint32_t)getpid(), cache_path)) return 1;
        cache_map = create_temp_kv_cache(cache_path, cache_bytes, &created);
    }
    if (!cache_map) return 1;
    State s = {.weights = gh_metal_bind(weight_map, weight_size), .cache = gh_metal_bind(cache_map, cache_bytes),
               .model = &model};
    const size_t h = sizeof(uint16_t), f = sizeof(float);
    size_t ssm_bytes = (size_t)GH_MAMBA_LAYERS * GH_MAMBA_INNER * GH_MAMBA_STATE * f;
    struct { void **buffer; size_t bytes; } buffers[] = {
        {&s.ssm_state, ssm_bytes},
        {&s.conv_state, (size_t)GH_MAMBA_LAYERS * GH_MAMBA_CONV_DIM * (GH_MAMBA_TAPS - 1) * h},
        {&s.hidden, GH_HIDDEN * h}, {&s.norm, GH_HIDDEN * h}, {&s.mix, GH_HIDDEN * h}, {&s.down, GH_HIDDEN * h},
        {&s.projection, GH_MAMBA_PROJ * h}, {&s.conv, GH_MAMBA_CONV_DIM * f}, {&s.y, GH_MAMBA_INNER * f},
        {&s.gated, GH_MAMBA_INNER * h},
        {&s.q, GH_ATTENTION_WIDTH * h}, {&s.k, GH_KV_WIDTH * h}, {&s.v, GH_KV_WIDTH * h},
        {&s.attention, GH_ATTENTION_WIDTH * h},
#if GH_MAMBA1
        {&s.conv_half, GH_MAMBA_INNER * h}, {&s.x_proj, GH_MAMBA_X_PROJ * h}, {&s.dt_in, GH_MAMBA_DT_RANK * h},
        {&s.bc, 2 * GH_MAMBA_STATE * h}, {&s.dt_raw, GH_MAMBA_INNER * h}, {&s.dt, GH_MAMBA_INNER * f},
#endif
#if GH_SHARED_BLOCKS
        {&s.original, GH_HIDDEN * h}, {&s.joined, GH_ATTENTION_INPUT * h}, {&s.joined_norm, GH_ATTENTION_INPUT * h},
        {&s.adapter, GH_ADAPTER_RANK * h}, {&s.adapter_out, 2 * GH_SHARED_WIDTH * h},
#endif
        {&s.scores, (size_t)GH_HEADS * GH_CONTEXT * f},
        {&s.router, GH_EXPERTS * h}, {&s.expert_ids, GH_TOPK * sizeof(uint16_t)}, {&s.expert_weights, GH_TOPK * h},
        {&s.expert_mid, GH_TOPK * GH_EXPERT_WIDTH * h}, {&s.shared, 2 * GH_SHARED_WIDTH * h},
        {&s.shared_mid, GH_SHARED_WIDTH * h}, {&s.logits, GH_VOCAB * h}, {&s.token, sizeof(uint32_t)},
    };
    /* New Metal buffers are zero-filled, which is the initial Mamba state. */
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
        if (!(*buffers[i].buffer = gh_metal_allocate(buffers[i].bytes))) return 1;
    if (!s.weights || !s.cache) {
        fprintf(stderr, TAG " The GPU cannot bind the weights (%.1f GB) or the key/value cache (%.1f GB).\n",
                weight_size / 1e9, cache_bytes / 1e9);
        return 1;
    }
    if (moirae_budget_check(MOIRAE_MODEL_ID, weight_size, cache_bytes + gh_metal_reserved_bytes()) != 0) return 1;
    const char *dump_path = getenv("MOIRAE_GRANITE_H_DUMP");
    if (dump_path && *dump_path && !(s.dump = fopen(dump_path, "wb"))) {
        fprintf(stderr, TAG " Cannot open hidden-state dump: %s\n", dump_path);
        return 1;
    }
    /* Batched prefill needs the Metal 4 kernels; hidden-state dumps follow the per-token path. */
    s.batched = gh_batched_available() && !s.dump && !getenv("MOIRAE_GRANITE_H_DISABLE_BATCHED_PREFILL") &&
                allocate_batch(&s.b) == 0;
    /* MOIRAE_GRANITE_H_PREFILL_CHUNK (2..512) shrinks chunks, mainly to test chunk boundaries. */
    uint32_t chunk_limit = BATCH_MAX;
    const char *chunk_env = getenv("MOIRAE_GRANITE_H_PREFILL_CHUNK");
    if (chunk_env && *chunk_env) {
        char *tail; unsigned long parsed = strtoul(chunk_env, &tail, 10);
        if (*tail || parsed < 2 || parsed > BATCH_MAX) {
            fprintf(stderr, TAG " Invalid prefill chunk: %s\n", chunk_env);
            return 1;
        }
        chunk_limit = (uint32_t)parsed;
    }
    printf(TAG " Prefill path: %s.\n", s.batched ? "batched Metal 4 GEMM" : "per-token");
    int server = setup_uds_server(backend_path);
    if (server < 0) return 1;
    const char *precision = model.mamba_in[0].kq ? "q4_k_m" : model.mamba_in[0].q8 ? "q8_0" : "fp16";
    qwen_session_record_precision(&session, MOIRAE_MODEL_ID, precision);
    printf(TAG " Ready: session %016llX, %d Mamba + %d attention layers, %s weights, %.0f MB Mamba state.\n",
           (unsigned long long)id, GH_MAMBA_LAYERS, GH_ATTENTION_LAYERS, precision, ssm_bytes / 1e6);
    fflush(stdout);
    uint64_t processed = atomic_load(&session.metadata->start_offset), start = processed;
    uint32_t sequence = 0; int result = 0;
#ifdef GH_CHECKPOINT
    uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
    checkpoint_fingerprint(weight_map, weight_size, precision, fingerprint);
    const size_t conv_bytes = (size_t)GH_MAMBA_LAYERS * GH_MAMBA_CONV_DIM * (GH_MAMBA_TAPS - 1) * h;
    uint32_t epoch = atomic_load(&session.metadata->history_epoch);
    const uint64_t threshold = checkpoint_threshold(&session);
    /* Where the checkpoint on disk ends, and whether there is one worth keeping when this backend exits. */
    uint64_t saved_end __attribute__((unused)) = 0;  /* read by the hybrids' interval only */
    int checkpoint_kept = 0;
    {
        /* Resume from the saved state instead of replaying the history; after a reset it is the only way. */
        MambaCheckpointHeader saved;
        uint64_t end = atomic_load(&session.metadata->end_offset);
        int found = mamba_checkpoint_read_header(id, &saved) == 0 &&
                    !memcmp(saved.fingerprint, fingerprint, sizeof(fingerprint));
        /* A hybrid's state is only usable together with the cache file it was written beside. */
        int usable = found && start == 0 && (saved.epoch + 1 == epoch || (saved.epoch == epoch && saved.covers_end <= end)) &&
                     (GH_ATTENTION_LAYERS == 0 || (kv_persistent && kv_reused && (saved.flags & MAMBA_CHECKPOINT_HAS_KV)));
        int loaded = usable && checkpoint_load(id, &saved, gh_metal_contents(s.ssm_state), ssm_bytes,
                                               gh_metal_contents(s.conv_state), conv_bytes) == 0;
        if (loaded) {
            processed = saved.epoch == epoch ? saved.covers_end : 0;
            sequence = (uint32_t)processed;
            saved_end = saved.covers_end;
            checkpoint_kept = 1;
            printf(TAG " Resumed from a saved state covering %llu tokens (history epoch %u).\n",
                   (unsigned long long)processed, epoch);
        }
#ifdef MOIRAE_HISTORY_CHECKPOINT
        else if (epoch > 0 || (found && saved.epoch == epoch && saved.covers_end > end)) {
            fprintf(stderr, TAG " The history was reset but its saved state is missing or does not match.\n");
            return 1;
        }
#endif
        else if (usable) {
            /* A load that failed may have written part of the state; replaying the history needs it zero.
             * Without a load attempt the buffers are untouched and still zero. */
            memset(gh_metal_contents(s.ssm_state), 0, ssm_bytes);
            memset(gh_metal_contents(s.conv_state), 0, conv_bytes);
        }
    }
#endif
    uint64_t backend_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    for (;;) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) != sizeof(frame) || frame.session_id != id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;
        uint64_t owner = atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t expected_owner = owner;
        if (qwen_session_owner_role(owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(&session.metadata->owner, &expected_owner, backend_owner,
                                                     memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, TAG " Cannot claim prompt history (owner role %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner));
            continue;
        }
        uint32_t expected = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong(&session.metadata->status, &expected, QWEN_SESSION_PROCESSING)) {
            fprintf(stderr, TAG " Session is not prompt-ready (status %u).\n", expected);
            atomic_store(&session.metadata->owner, no_owner);
            continue;
        }
        uint64_t end = atomic_load(&session.metadata->end_offset);
#ifdef MOIRAE_HISTORY_CHECKPOINT
        /* The input frontend started the history over; the state in memory already covers all of the old one. */
        uint32_t current_epoch = atomic_load(&session.metadata->history_epoch);
        if (current_epoch != epoch) {
            if (current_epoch != epoch + 1 || atomic_load(&session.metadata->start_offset) != 0) {
                fprintf(stderr, TAG " Invalid session history epoch.\n");
                atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
                atomic_store(&session.metadata->owner, no_owner);
                result = 1;
                continue;
            }
            epoch = current_epoch;
            processed = start = 0;
            sequence = 0;
        }
#endif
        if (!frame.token_count || frame.history_offset < processed ||
            frame.history_offset + frame.token_count != end || end - start > GH_CONTEXT) {
            fprintf(stderr, TAG " Invalid session history state.\n");
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            atomic_store(&session.metadata->owner, no_owner);
            result = 1;
            continue;
        }
        struct timespec generation_start, first_token_time, generation_end;
        uint64_t prompt_tokens = end - processed;
        clock_gettime(CLOCK_MONOTONIC, &generation_start);
        PrefillProgress progress = prefill_begin(output_path, &frame, prompt_tokens, GH_LAYERS);
        int batch_failed = 0;
        while (s.batched && end - processed >= 2) {
            uint32_t m = end - processed < chunk_limit ? (uint32_t)(end - processed) : chunk_limit;
            progress.first = prompt_tokens - (end - processed);
            progress.count = m;
            if (prefill_chunk(&s, &session.tokens[processed], m, sequence, &progress) != 0) {
                batch_failed = 1;
                break;
            }
            processed += m; sequence += m;
            if (processed == end)
                memcpy(gh_metal_contents(s.hidden),
                       (uint16_t *)gh_metal_contents(s.b.hidden) + (size_t)(m - 1) * GH_HIDDEN,
                       GH_HIDDEN * sizeof(uint16_t));
        }
        for (; !batch_failed && processed < end; ++processed, ++sequence) {
            embed(&s, session.tokens[processed]);
            forward(&s, sequence);
            /* Bound the work queued in one command buffer. */
            if ((sequence & 7) == 7) {
                gh_metal_wait();
                if (prefill_report(&progress, prompt_tokens - (end - processed - 1))) batch_failed = 1;
            }
        }
        uint32_t generated = 0, limit = 0, token = batch_failed ? 0 : next_token(&s);
        if (batch_failed || prefill_report(&progress, prompt_tokens)) {
            fprintf(stderr, TAG " Prefill failed; session state is invalid.\n");
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            atomic_store(&session.metadata->owner, no_owner);
            result = 1;
            continue;
        }
        clock_gettime(CLOCK_MONOTONIC, &first_token_time);
        const char *limit_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(limit_env, &limit) != 0) {
            fprintf(stderr, TAG " Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; using default %u.\n",
                    MOIRAE_DEFAULT_GENERATION_LIMIT);
        }
        uint64_t capacity = atomic_load(&session.metadata->history_capacity);
        uint64_t context_remaining = GH_CONTEXT > sequence ? GH_CONTEXT - sequence : 0;
        uint64_t history_remaining = capacity > end ? capacity - end : 0;
        limit = moirae_effective_generation_limit(limit, context_remaining, history_remaining);
        int out = connect_uds(output_path), eos = 0, failed = 0;
        if (out >= 0) {
            UDSControlFrame begin = {.cmd = UDS_CMD_ECHO_BEGIN, .session_id = id};
            if (send_control_frame(out, &begin) != sizeof(begin)) { result = failed = 1; }
        }
        while (out >= 0 && !failed && generated < limit && token != GH_EOS && sequence < GH_CONTEXT) {
            uint64_t at = atomic_load(&session.metadata->end_offset);
            session.tokens[at] = token; atomic_store(&session.metadata->end_offset, at + 1);
            UDSControlFrame echo = {.cmd = UDS_CMD_ECHO_TOKEN, .session_id = id, .token_count = 1, .history_offset = at};
            if (send_control_frame(out, &echo) != sizeof(echo)) { result = failed = 1; break; }
            embed(&s, token);
            forward(&s, sequence++); token = next_token(&s); ++generated; processed = at + 1;
        }
        eos = token == GH_EOS;
        if (out >= 0) {
            /* Tell the output frontend how the reply ended. */
            UDSControlFrame done = {.cmd = failed ? UDS_CMD_ECHO_ERROR : eos ? UDS_CMD_ECHO_EOS : UDS_CMD_ECHO_TRUNCATED,
                                    .session_id = id, .token_id = eos ? token : 0};
            send_control_frame(out, &done);
        }
        if (out >= 0) close(out);
        clock_gettime(CLOCK_MONOTONIC, &generation_end);
#ifdef GH_CHECKPOINT
        /* Before the session is released, so a prompt that finds the checkpoint may rely on it. */
#ifdef MOIRAE_STATE_CHECKPOINT
        int checkpoint_due = processed >= saved_end + threshold && (GH_ATTENTION_LAYERS == 0 || kv_persistent);
#else
        int checkpoint_due = processed - start >= threshold;
#endif
        if (!result && processed == atomic_load(&session.metadata->end_offset) && checkpoint_due) {
            gh_metal_wait();
            /* The cache reaches the disk before the state that names it. */
            int cache_written = !kv_persistent || msync(cache_map, cache_bytes, MS_SYNC) == 0;
            if (cache_written &&
                checkpoint_save(id, epoch, processed, kv_persistent ? MAMBA_CHECKPOINT_HAS_KV : 0, fingerprint,
                                gh_metal_contents(s.ssm_state), ssm_bytes,
                                gh_metal_contents(s.conv_state), conv_bytes) == 0) {
                saved_end = processed;
                checkpoint_kept = 1;
            } else {
                fprintf(stderr, TAG " Cannot save the recurrent state; the history is kept and a restart replays it.\n");
            }
        }
#endif
        atomic_store(&session.metadata->status, sequence >= GH_CONTEXT ? QWEN_SESSION_CONTEXT_FULL : QWEN_SESSION_READY);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        double elapsed = (double)(generation_end.tv_sec - generation_start.tv_sec) +
            (double)(generation_end.tv_nsec - generation_start.tv_nsec) / 1e9;
        printf(TAG " Generation complete: %u tokens%s in %.3f seconds.\n", generated, eos ? " (EOS)" : "", elapsed);
        /* Prefill ends when the first token is available; decode covers the rest. */
        double prefill = (double)(first_token_time.tv_sec - generation_start.tv_sec) +
            (double)(first_token_time.tv_nsec - generation_start.tv_nsec) / 1e9;
        double decode = elapsed - prefill;
        printf(TAG " Prefill: %llu tokens in %.3f s (%.2f tok/s); decode: %u tokens in %.3f s (%.2f tok/s).\n",
               (unsigned long long)prompt_tokens, prefill, prefill > 0 ? prompt_tokens / prefill : 0.0,
               generated, decode, decode > 0 ? generated / decode : 0.0);
        fflush(stdout);
        if (shutdown_on_complete || (shutdown_on_eos && eos)) break;
    }
    /* Stop the session's output frontend as well; the shutdown tool waits for both. */
    if (access(output_path, F_OK) == 0) {
        int output = connect_uds(output_path);
        if (output >= 0) {
            UDSControlFrame stop = {.cmd = UDS_CMD_SHUTDOWN, .session_id = id};
            send_control_frame(output, &stop);
            close(output);
        }
    }
    close(server); unlink(backend_path); qwen_session_set_backend_info(&session, 0, ""); qwen_session_close(&session); close(lock);
    if (created) unlink(cache_path);
#ifdef GH_CHECKPOINT
    /* Without a checkpoint the file is useless to a restart, and it may be gigabytes. */
    if (kv_persistent && !checkpoint_kept) unlink(cache_path);
#endif
    munmap(weight_map, weight_size);
    if (s.dump) fclose(s.dump);
    return result;
}
