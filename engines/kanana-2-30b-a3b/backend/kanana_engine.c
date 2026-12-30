#include <math.h>
#include <stdatomic.h>
#include "moirae_memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "kanana_config.h"
#include "kanana_metal.h"
#include "kanana_weights.h"
#include "moirae_generation_limit.h"
/* Sampling defaults recommended for Kanana-2. Override with -D; temperature 0 is greedy. */
#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE 0.6
#endif
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 0.95
#endif
#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K 20
#endif
#include "moirae_sampler.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"
#include "prefill_progress.h"

int prepare_temp_kv_cache_path(uint64_t, char *, size_t);
void *create_temp_kv_cache(const char *, size_t, int *);
int setup_uds_server(const char *);
int server_receive_frame(int, UDSControlFrame *);
int connect_uds(const char *);
int send_control_frame(int, const UDSControlFrame *);
void *map_readonly_aot_file(const char *, size_t *);

/* Selects the default weight directory; the kernels follow each tensor's stored type. */
#ifndef KANANA_PRECISION
#define KANANA_PRECISION "fp16"
#endif
#define BATCH_MAX 512u
/* Bound on chunk tokens x visible tokens; caps the score buffers near 1.6 GiB. */
#define BATCH_SCORE_BUDGET (1ull << 23)

typedef struct {
    void *tokens, *hidden, *norm, *q, *rope_q, *kv_a, *key, *latent, *query, *latent_out, *attn, *projection;
    void *gate, *up, *intermediate, *down, *router, *expert_ids, *expert_weights;
    void *pair_token, *pair_position, *expert_in, *expert_gate, *expert_up, *expert_mid, *expert_out;
    void *scores, *probabilities, *latent_t;
    void *stage;  /* FP16 copy of the Q8_0 matrix being multiplied */
    uint64_t score_capacity, latent_capacity;
} Batch;

typedef struct {
    Batch b;
    int batched;
    void *weights, *cache, *hidden, *norm, *q, *rope_q, *kv_a, *rope_key, *latent, *attn, *latent_attn, *projection;
    void *gate, *up, *intermediate, *expert_intermediate, *down, *router, *expert_ids, *expert_weights, *expert_offsets;
    void *q_abs, *attention_scores;
    void *logits, *token;
    const KananaWeights *model;
    FILE *dump;
    int dump_layer;
} State;

/*
 * MOIRAE_KANANA_DUMP is an opt-in stream of 48-byte records:
 * stage[32], layer (u32), element_size (u32), element_count (u64), payload.
 * Each record is synchronized before copying shared Metal memory, making it
 * suitable for comparison with a deterministic reference implementation.
 */
static void dump_tensor(State *s, const char *stage, uint32_t layer,
                        void *buffer, uint64_t count, uint32_t element_size) {
    if (!s->dump || (s->dump_layer >= 0 && layer != (uint32_t)s->dump_layer &&
                     strcmp(stage, "token") && strcmp(stage, "embedding"))) return;
    struct {
        char stage[32];
        uint32_t layer, element_size;
        uint64_t count;
    } header = {{0}, layer, element_size, count};
    strncpy(header.stage, stage, sizeof(header.stage) - 1);
    kanana_metal_wait();
    fwrite(&header, sizeof(header), 1, s->dump);
    fwrite(kanana_metal_contents(buffer), element_size, (size_t)count, s->dump);
    fflush(s->dump);
}

static void gemv(State *s, void *out, void *in, const KananaTensor *weight, uint32_t rows, uint32_t cols) {
    if (weight->kq) kanana_gemv_k(out, in, s->weights, weight->offset, rows, cols, weight->kq);
    else (weight->q8 ? kanana_gemv_q8 : kanana_gemv)(out, in, s->weights, weight->offset, rows, cols);
}

static void forward(State *s, uint64_t position) {
    const KananaWeights *w = s->model;
    for (uint32_t layer = 0; layer < KANANA_LAYERS; ++layer) {
        kanana_rmsnorm(s->norm, s->hidden, s->weights, w->attention_norm[layer].offset,
                            KANANA_HIDDEN);
        dump_tensor(s, "attention_norm", layer, s->norm, 2048, sizeof(uint16_t));
        gemv(s, s->q, s->norm, &w->q[layer], KANANA_Q_DIM, KANANA_HIDDEN);
        dump_tensor(s, "q", layer, s->q, KANANA_Q_DIM, sizeof(uint16_t));
        gemv(s, s->kv_a, s->norm, &w->kv_a[layer], 576, KANANA_HIDDEN);
        dump_tensor(s, "kv_a", layer, s->kv_a, 576, sizeof(uint16_t));
        kanana_rmsnorm(s->latent, s->kv_a, s->weights, w->kv_norm[layer].offset,
                            KANANA_KV_LORA_RANK);
        dump_tensor(s, "kv_latent_norm", layer, s->latent, 512, sizeof(uint16_t));
        /* kv_a's final 64 values are the MQA RoPE key. */
        kanana_rope(s->rope_q, s->q, s->rope_key, s->kv_a, position);
        dump_tensor(s, "yarn_q", layer, s->rope_q, KANANA_Q_DIM, sizeof(uint16_t));
        dump_tensor(s, "yarn_key", layer, s->rope_key, 64, sizeof(uint16_t));
        kanana_cache_append(s->cache, s->latent, s->rope_key, layer, position);
        kanana_attention(s->attn, s->latent_attn, s->rope_q, s->cache, s->weights, s->q_abs, s->attention_scores,
                              w->kv_b[layer].offset, layer, position + 1);
        dump_tensor(s, "mla_absorbed_q", layer, s->q_abs, 8192, sizeof(uint16_t));
        dump_tensor(s, "mla_scores", layer, s->attention_scores,
                    (uint64_t)KANANA_Q_HEADS * KANANA_CONTEXT, sizeof(float));
        dump_tensor(s, "mla_latent_output", layer, s->latent_attn, 8192, sizeof(uint16_t));
        dump_tensor(s, "mla_attention", layer, s->attn, KANANA_ATTENTION_DIM, sizeof(uint16_t));
        gemv(s, s->projection, s->attn, &w->o[layer],
                          KANANA_HIDDEN, KANANA_ATTENTION_DIM);
        dump_tensor(s, "attention_projection", layer, s->projection, 2048, sizeof(uint16_t));
        kanana_residual(s->hidden, s->projection, KANANA_HIDDEN);
        dump_tensor(s, "post_attention_residual", layer, s->hidden, 2048, sizeof(uint16_t));
        kanana_rmsnorm(s->norm, s->hidden, s->weights, w->ffn_norm[layer].offset,
                            KANANA_HIDDEN);
        if (layer == 0) {
            gemv(s, s->gate, s->norm, &w->dense_gate, KANANA_DENSE_INTERMEDIATE, 2048);
            gemv(s, s->up, s->norm, &w->dense_up, KANANA_DENSE_INTERMEDIATE, 2048);
            kanana_swiglu(s->intermediate, s->gate, s->up, KANANA_DENSE_INTERMEDIATE);
            gemv(s, s->down, s->intermediate, &w->dense_down, 2048, KANANA_DENSE_INTERMEDIATE);
            dump_tensor(s, "dense_mlp", layer, s->down, 2048, sizeof(uint16_t));
            kanana_residual(s->hidden, s->down, KANANA_HIDDEN);
            dump_tensor(s, "layer_output", layer, s->hidden, 2048, sizeof(uint16_t));
            continue;
        }
        gemv(s, s->router, s->norm, &w->router[layer], KANANA_ROUTED_EXPERTS, 2048);
        kanana_route(s->router, s->expert_ids, s->expert_weights, s->weights, w->router_bias[layer].offset);
        dump_tensor(s, "router_logits", layer, s->router, KANANA_ROUTED_EXPERTS, sizeof(uint16_t));
        dump_tensor(s, "router_topk", layer, s->expert_ids, 6, sizeof(uint16_t));
        dump_tensor(s, "router_probs", layer, s->expert_weights, 6, sizeof(uint16_t));
        if (w->expert_gate[layer][0].kq)
            kanana_moe_k(s->down, s->expert_intermediate, s->norm, s->weights,
                        s->expert_ids, s->expert_weights, s->expert_offsets, layer,
                      w->expert_gate[layer][0].kq, w->expert_down[layer][0].kq);
        else
            (w->expert_gate[layer][0].q8 ? kanana_moe_q8 : kanana_moe)(s->down, s->expert_intermediate, s->norm, s->weights,
                        s->expert_ids, s->expert_weights, s->expert_offsets, layer);
        /* The two shared experts are stored as a single 1536-wide SwiGLU MLP. */
        gemv(s, s->gate, s->norm, &w->shared_gate[layer], KANANA_SHARED_INTERMEDIATE, 2048);
        gemv(s, s->up, s->norm, &w->shared_up[layer], KANANA_SHARED_INTERMEDIATE, 2048);
        kanana_swiglu(s->intermediate, s->gate, s->up, KANANA_SHARED_INTERMEDIATE);
        gemv(s, s->projection, s->intermediate, &w->shared_down[layer], 2048, KANANA_SHARED_INTERMEDIATE);
        kanana_residual(s->down, s->projection, 2048);
        dump_tensor(s, "moe_expert_sum", layer, s->down, 2048, sizeof(uint16_t));
        kanana_residual(s->hidden, s->down, 2048);
        dump_tensor(s, "layer_output", layer, s->hidden, 2048, sizeof(uint16_t));
    }
}

#define BIND(...) (KananaBinding[]){__VA_ARGS__}, \
    (uint32_t)(sizeof((KananaBinding[]){__VA_ARGS__}) / sizeof(KananaBinding))

static void gemm(KananaBatchKernel kernel, void *c, uint64_t c_offset, void *a, uint64_t a_offset,
                 void *w, uint64_t w_offset, uint32_t m, uint32_t n, uint32_t k, float scale) {
    KananaBatch p = {.tokens = m, .rows = n, .cols = k, .scale = scale};
    kanana_batched(kernel, BIND({c, c_offset}, {a, a_offset}, {w, w_offset}), &p, m, n);
}
#define GEMM(c, a, w, w_offset, m, n, k) gemm(KANANA_GEMM_F16, c, 0, a, 0, w, w_offset, m, n, k, 1.0f)

/* A product with a model matrix. A quantized matrix is first written out as FP16;
 * dispatches run in order, so one staging buffer serves every product. */
static void weight_gemm(void *weights, void *stage, void *c, uint64_t c_offset, void *a, uint64_t a_offset,
                        const KananaTensor *weight, uint32_t m, uint32_t n, uint32_t k) {
    uint64_t offset = weight->offset;
    if (weight->kq) {
        KananaBatch p = {.rows = n, .cols = k, .count = weight->kq};
        kanana_batched(KANANA_DEQUANTIZE_K, BIND({stage, 0}, {weights, weight->offset}), &p, n * (k / 32), 1);
        weights = stage; offset = 0;
    } else if (weight->q8) {
        KananaBatch p = {.rows = n, .cols = k};
        kanana_batched(KANANA_DEQUANTIZE, BIND({stage, 0}, {weights, weight->offset}), &p, n * (k / 32), 1);
        weights = stage; offset = 0;
    }
    gemm(KANANA_GEMM_F16, c, c_offset, a, a_offset, weights, offset, m, n, k, 1.0f);
}
#define WGEMM(c, a, weight, m, n, k) weight_gemm(W, b->stage, c, 0, a, 0, weight, m, n, k)

/* Runs all layers for m prompt tokens starting at history position `position`. */
static int prefill_chunk(State *s, const uint32_t *tokens, uint32_t m, uint64_t position,
                         PrefillProgress *progress) {
    Batch *b = &s->b;
    const KananaWeights *w = s->model;
    void *W = s->weights;
    uint32_t count = (uint32_t)(position + m);
    uint64_t needed = (uint64_t)m * count;
    if (needed > b->score_capacity || count > b->latent_capacity) return -1;
    memcpy(kanana_metal_contents(b->tokens), tokens, (size_t)m * sizeof(uint32_t));
    KananaBatch p = {.position = position, .tokens = m, .count = count};
    if (w->token_embedding.kq) {
        KananaBatch typed = p;
        typed.count = w->token_embedding.kq;
        kanana_batched(KANANA_EMBED_BATCHED_K, BIND({b->hidden, 0}, {W, w->token_embedding.offset}, {b->tokens, 0}), &typed, 2048, m);
    } else
        kanana_batched(w->token_embedding.q8 ? KANANA_EMBED_BATCHED_Q8 : KANANA_EMBED_BATCHED,
                    BIND({b->hidden, 0}, {W, w->token_embedding.offset}, {b->tokens, 0}), &p, 2048, m);
    float attention_scale = 1.0f / sqrtf((float)KANANA_Q_HEAD_DIM);
    uint32_t rows = m * KANANA_Q_HEADS, pairs = m * KANANA_ACTIVE_EXPERTS;
    for (uint32_t layer = 0; layer < KANANA_LAYERS; ++layer) {
        p.layer = layer;
        p.rows = 2048; p.cols = 2048;
        kanana_batched(KANANA_RMSNORM_BATCHED,
                            BIND({b->norm, 0}, {b->hidden, 0}, {W, w->attention_norm[layer].offset}), &p, m, 1);
        WGEMM(b->q, b->norm, &w->q[layer], m, KANANA_Q_DIM, 2048);
        WGEMM(b->kv_a, b->norm, &w->kv_a[layer], m, 576, 2048);
        p.rows = 512; p.cols = 576;
        kanana_batched(KANANA_RMSNORM_BATCHED,
                            BIND({b->latent, 0}, {b->kv_a, 0}, {W, w->kv_norm[layer].offset}), &p, m, 1);
        kanana_batched(KANANA_ROPE_BATCHED,
                            BIND({b->rope_q, 0}, {b->q, 0}, {b->key, 0}, {b->kv_a, 0}), &p, KANANA_Q_DIM, m);
        kanana_batched(KANANA_APPEND_BATCHED,
                            BIND({s->cache, 0}, {b->latent, 0}, {b->key, 0}), &p, 576, m);
        /* Scores for every (token, head) against all cached rows are one GEMM
         * over the 576-wide latent cache; the softmax applies the causal mask. */
        kanana_batched(KANANA_ABSORB_BATCHED,
                            BIND({b->query, 0}, {b->rope_q, 0}, {W, w->kv_b[layer].offset}), &p, 576, rows);
        gemm(KANANA_GEMM_F32, b->scores, 0, b->query, 0, s->cache,
             kanana_kv_index(layer, 0, 0) * sizeof(uint16_t), rows, count, 576, attention_scale);
        kanana_batched(KANANA_SOFTMAX_BATCHED,
                            BIND({b->probabilities, 0}, {b->scores, 0}), &p, rows, 1);
        kanana_batched(KANANA_LATENT_TRANSPOSE,
                            BIND({b->latent_t, 0}, {s->cache, 0}), &p, count, 512);
        GEMM(b->latent_out, b->probabilities, b->latent_t, 0, rows, 512, count);
        kanana_batched(KANANA_VALUE_BATCHED,
                            BIND({b->attn, 0}, {b->latent_out, 0}, {W, w->kv_b[layer].offset}), &p,
                            KANANA_ATTENTION_DIM, m);
        WGEMM(b->projection, b->attn, &w->o[layer], m, 2048, KANANA_ATTENTION_DIM);
        kanana_residual(b->hidden, b->projection, m * 2048);
        p.rows = 2048; p.cols = 2048;
        kanana_batched(KANANA_RMSNORM_BATCHED,
                            BIND({b->norm, 0}, {b->hidden, 0}, {W, w->ffn_norm[layer].offset}), &p, m, 1);
        if (layer == 0) {
            WGEMM(b->gate, b->norm, &w->dense_gate, m, KANANA_DENSE_INTERMEDIATE, 2048);
            WGEMM(b->up, b->norm, &w->dense_up, m, KANANA_DENSE_INTERMEDIATE, 2048);
            kanana_swiglu(b->intermediate, b->gate, b->up, m * KANANA_DENSE_INTERMEDIATE);
            WGEMM(b->down, b->intermediate, &w->dense_down, m, 2048, KANANA_DENSE_INTERMEDIATE);
            kanana_residual(b->hidden, b->down, m * 2048);
            continue;
        }
        WGEMM(b->router, b->norm, &w->router[layer], m, KANANA_ROUTED_EXPERTS, 2048);
        kanana_batched(KANANA_ROUTE_BATCHED,
                            BIND({b->router, 0}, {b->expert_ids, 0}, {b->expert_weights, 0},
                                 {W, w->router_bias[layer].offset}), &p, m, 1);
        /* One readback per MoE layer per chunk: group the routed (token, expert)
         * pairs by expert so each expert runs as a single GEMM. */
        kanana_metal_wait();
        if (prefill_layer(progress, layer)) return -1;
        const uint16_t *ids = kanana_metal_contents(b->expert_ids);
        uint32_t *pair_token = kanana_metal_contents(b->pair_token);
        uint32_t *pair_position = kanana_metal_contents(b->pair_position);
        uint32_t counts[KANANA_ROUTED_EXPERTS] = {0}, starts[KANANA_ROUTED_EXPERTS];
        uint32_t filled[KANANA_ROUTED_EXPERTS] = {0};
        for (uint32_t i = 0; i < pairs; ++i) {
            if (ids[i] >= KANANA_ROUTED_EXPERTS) return -1;
            ++counts[ids[i]];
        }
        for (uint32_t e = 0, total = 0; e < KANANA_ROUTED_EXPERTS; total += counts[e++]) starts[e] = total;
        for (uint32_t i = 0; i < pairs; ++i) {
            uint32_t e = ids[i], slot = starts[e] + filled[e]++;
            pair_token[slot] = i / KANANA_ACTIVE_EXPERTS;
            pair_position[i] = slot;
        }
        kanana_batched(KANANA_MOE_GATHER,
                            BIND({b->expert_in, 0}, {b->norm, 0}, {b->pair_token, 0}), &p, 2048, pairs);
        for (uint32_t e = 0; e < KANANA_ROUTED_EXPERTS; ++e) {
            if (!counts[e]) continue;
            uint64_t wide = (uint64_t)starts[e] * 2048 * sizeof(uint16_t);
            uint64_t narrow = (uint64_t)starts[e] * KANANA_MOE_INTERMEDIATE * sizeof(uint16_t);
            weight_gemm(W, b->stage, b->expert_gate, narrow, b->expert_in, wide, &w->expert_gate[layer][e], counts[e], KANANA_MOE_INTERMEDIATE, 2048);
            weight_gemm(W, b->stage, b->expert_up, narrow, b->expert_in, wide, &w->expert_up[layer][e], counts[e], KANANA_MOE_INTERMEDIATE, 2048);
        }
        kanana_swiglu(b->expert_mid, b->expert_gate, b->expert_up, pairs * KANANA_MOE_INTERMEDIATE);
        for (uint32_t e = 0; e < KANANA_ROUTED_EXPERTS; ++e) {
            if (!counts[e]) continue;
            uint64_t wide = (uint64_t)starts[e] * 2048 * sizeof(uint16_t);
            uint64_t narrow = (uint64_t)starts[e] * KANANA_MOE_INTERMEDIATE * sizeof(uint16_t);
            weight_gemm(W, b->stage, b->expert_out, wide, b->expert_mid, narrow, &w->expert_down[layer][e], counts[e], 2048, KANANA_MOE_INTERMEDIATE);
        }
        kanana_batched(KANANA_MOE_SCATTER,
                            BIND({b->down, 0}, {b->expert_out, 0}, {b->expert_weights, 0}, {b->pair_position, 0}),
                            &p, 2048, m);
        /* The two shared experts are stored as a single 1536-wide SwiGLU MLP. */
        WGEMM(b->gate, b->norm, &w->shared_gate[layer], m, KANANA_SHARED_INTERMEDIATE, 2048);
        WGEMM(b->up, b->norm, &w->shared_up[layer], m, KANANA_SHARED_INTERMEDIATE, 2048);
        kanana_swiglu(b->intermediate, b->gate, b->up, m * KANANA_SHARED_INTERMEDIATE);
        WGEMM(b->projection, b->intermediate, &w->shared_down[layer], m, 2048, KANANA_SHARED_INTERMEDIATE);
        kanana_residual(b->down, b->projection, m * 2048);
        kanana_residual(b->hidden, b->down, m * 2048);
    }
    /* Later CPU writes to the token and pair buffers must not race this chunk. */
    kanana_metal_wait();
    return 0;
}

static int allocate_batch(Batch *b) {
    size_t h = sizeof(uint16_t), m = BATCH_MAX, pairs = BATCH_MAX * KANANA_ACTIVE_EXPERTS;
    void **all[] = {&b->tokens, &b->hidden, &b->norm, &b->q, &b->rope_q, &b->kv_a, &b->key, &b->latent, &b->query,
                    &b->latent_out, &b->attn, &b->projection, &b->gate, &b->up, &b->intermediate, &b->down,
                    &b->router, &b->expert_ids, &b->expert_weights, &b->pair_token, &b->pair_position,
                    &b->expert_in, &b->expert_gate, &b->expert_up, &b->expert_mid, &b->expert_out};
    size_t bytes[] = {m * sizeof(uint32_t), m * 2048 * h, m * 2048 * h, m * KANANA_Q_DIM * h, m * KANANA_Q_DIM * h, m * 576 * h,
                      m * 64 * h, m * 512 * h, m * KANANA_Q_HEADS * 576 * h, m * KANANA_Q_HEADS * 512 * h,
                      m * KANANA_ATTENTION_DIM * h, m * 2048 * h,
                      m * KANANA_DENSE_INTERMEDIATE * h, m * KANANA_DENSE_INTERMEDIATE * h, m * KANANA_DENSE_INTERMEDIATE * h, m * 2048 * h, m * KANANA_ROUTED_EXPERTS * h, pairs * h, pairs * h,
                      pairs * sizeof(uint32_t), pairs * sizeof(uint32_t), pairs * 2048 * h,
                      pairs * KANANA_MOE_INTERMEDIATE * h, pairs * KANANA_MOE_INTERMEDIATE * h,
                      pairs * KANANA_MOE_INTERMEDIATE * h, pairs * 2048 * h};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i)
        if (!(*all[i] = kanana_metal_allocate(bytes[i]))) return -1;
    /* Room for the largest matrix. */
    if (!(b->stage = kanana_metal_allocate((size_t)KANANA_DENSE_INTERMEDIATE * KANANA_HIDDEN * h))) return -1;
    /* A chunk never exceeds BATCH_SCORE_BUDGET score rows or KANANA_CONTEXT cached tokens. */
    b->scores = kanana_metal_allocate((size_t)BATCH_SCORE_BUDGET * KANANA_Q_HEADS * sizeof(float));
    b->probabilities = kanana_metal_allocate((size_t)BATCH_SCORE_BUDGET * KANANA_Q_HEADS * sizeof(uint16_t));
    b->latent_t = kanana_metal_allocate((size_t)KANANA_CONTEXT * KANANA_KV_LORA_RANK * sizeof(uint16_t));
    if (!b->scores || !b->probabilities || !b->latent_t) return -1;
    b->score_capacity = BATCH_SCORE_BUDGET;
    b->latent_capacity = KANANA_CONTEXT;
    return 0;
}

static void embed_token(State *s, uint32_t token) {
    const KananaTensor *e = &s->model->token_embedding;
    if (e->kq) kanana_embed_k(s->hidden, s->weights, e->offset, token, e->kq);
    else (e->q8 ? kanana_embed_q8 : kanana_embed)(s->hidden, s->weights, e->offset, token);
}

static MoiraeSampler sampler;

static uint32_t next_token(State *s) {
    kanana_rmsnorm(s->norm, s->hidden, s->weights, s->model->output_norm.offset, 2048);
    dump_tensor(s, "final_norm", KANANA_LAYERS, s->norm, 2048, sizeof(uint16_t));
    gemv(s, s->logits, s->norm, &s->model->output, KANANA_VOCAB, 2048);
    dump_tensor(s, "logits", KANANA_LAYERS, s->logits, KANANA_VOCAB, sizeof(uint16_t));
    kanana_argmax(s->token, s->logits, KANANA_VOCAB);
    kanana_metal_wait();
    if (MOIRAE_SAMPLING) return moirae_sampler_pick(&sampler, kanana_metal_contents(s->logits), KANANA_VOCAB);
    return *(uint32_t *)kanana_metal_contents(s->token);
}

static void *buffer(size_t values) {
    return kanana_metal_allocate(values * sizeof(uint16_t));
}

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
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, "[Kanana-2]");
    QwenSession session;
    if (qwen_session_open(id, 0, &session) != 0) {
        fprintf(stderr, "[Kanana-2] Session %016llX is not initialized; create it with kanana_session_create.\n",
                (unsigned long long)id);
        return 1;
    }
    if (strcmp(session.metadata->model, MOIRAE_MODEL_ID)) {
        fprintf(stderr, "[Kanana-2] Session model is '%s', expected '%s'.\n", session.metadata->model, MOIRAE_MODEL_ID);
        qwen_session_close(&session); return 1;
    }
    int lock = qwen_session_claim_backend(id, &session, (uint32_t)getpid(), MOIRAE_MODEL_ID);
    if (lock < 0) { qwen_session_close(&session); return 1; }
    char backend_path[4096], output_path[4096], cache_path[QWEN_SESSION_KV_PATH_SIZE];
    if (qwen_session_backend_socket_path(id, backend_path, sizeof(backend_path)) ||
        qwen_session_output_socket_path(id, output_path, sizeof(output_path))) return 1;
    const char *override = getenv("MOIRAE_KANANA_WEIGHTS");
    char default_path[4096], moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0 || snprintf(default_path, sizeof(default_path), "%s/bin/kanana-2-30b-a3b/" KANANA_PRECISION "/kanana_weights_aot.bin", moirae_root) >= (int)sizeof(default_path)) return 1;
    const char *path = override && *override ? override : default_path;
    size_t weight_size; void *weight_map = map_readonly_aot_file(path, &weight_size);
    if (!weight_map) { fprintf(stderr, "[Kanana-2] Cannot mmap FP16 AOT weights: %s\n", path); return 1; }
    KananaWeights model;
    if (kanana_map_weights(weight_map, weight_size, &model)) { fprintf(stderr, "[Kanana-2] Invalid V2 AOT weight contract.\n"); return 1; }
    if (kanana_metal_init("build/kanana-2-30b-a3b/fp16/kanana_kernels.metallib")) return 1;
    int created = 0;
    size_t cache_bytes = (size_t)kanana_kv_bytes(KANANA_CONTEXT);
    if (prepare_temp_kv_cache_path(id, cache_path, sizeof(cache_path)) ||
        qwen_session_set_backend_info(&session, (uint32_t)getpid(), cache_path)) return 1;
    void *cache_map = create_temp_kv_cache(cache_path, cache_bytes, &created);
    if (!cache_map) return 1;
    State s = {.weights=kanana_metal_bind(weight_map, weight_size), .cache=kanana_metal_bind(cache_map, cache_bytes), .model=&model};
    const char *dump_path = getenv("MOIRAE_KANANA_DUMP");
    if (dump_path && *dump_path && !(s.dump = fopen(dump_path, "wb"))) {
        fprintf(stderr, "[Kanana-2] Cannot open tensor dump: %s\n", dump_path);
        return 1;
    }
    s.dump_layer = -1;
    const char *dump_layer = getenv("MOIRAE_KANANA_DUMP_LAYER");
    if (dump_layer && *dump_layer) {
        char *end;
        long parsed = strtol(dump_layer, &end, 10);
        /* Layer 48 selects the final norm and logits only. */
        if (*end || parsed < 0 || parsed > KANANA_LAYERS) {
            fprintf(stderr, "[Kanana-2] Invalid dump layer: %s\n", dump_layer);
            return 1;
        }
        s.dump_layer = (int)parsed;
    }
    s.hidden=buffer(2048); s.norm=buffer(2048); s.q=buffer(KANANA_Q_DIM); s.rope_q=buffer(KANANA_Q_DIM);
    s.kv_a=buffer(576); s.rope_key=buffer(64); s.latent=buffer(512);
    s.attn=buffer(KANANA_ATTENTION_DIM); s.latent_attn=buffer(KANANA_Q_HEADS * KANANA_KV_LORA_RANK);
    s.projection=buffer(2048); s.gate=buffer(KANANA_DENSE_INTERMEDIATE); s.up=buffer(KANANA_DENSE_INTERMEDIATE); s.intermediate=buffer(KANANA_DENSE_INTERMEDIATE);
    s.q_abs=buffer(KANANA_Q_HEADS * KANANA_KV_LORA_RANK);
    s.attention_scores=kanana_metal_allocate((size_t)KANANA_Q_HEADS * KANANA_CONTEXT * sizeof(float));
    s.expert_intermediate=buffer(KANANA_ACTIVE_EXPERTS * KANANA_MOE_INTERMEDIATE);
    s.down=buffer(2048); s.router=buffer(KANANA_ROUTED_EXPERTS); s.expert_ids=kanana_metal_allocate(6*sizeof(uint16_t));
    s.expert_weights=buffer(6); s.logits=buffer(KANANA_VOCAB); s.token=kanana_metal_allocate(sizeof(uint32_t));
    s.expert_offsets=kanana_metal_allocate((size_t)KANANA_LAYERS * KANANA_ROUTED_EXPERTS * 3 * sizeof(uint64_t));
    if (!s.weights || !s.cache || !s.hidden || !s.attn || !s.rope_q || !s.rope_key || !s.latent_attn || !s.token ||
        !s.q_abs || !s.attention_scores || !s.expert_intermediate || !s.expert_offsets) return 1;
    uint64_t *expert_offsets = kanana_metal_contents(s.expert_offsets);
    for (uint32_t layer = 1; layer < KANANA_LAYERS; ++layer)
        for (uint32_t expert = 0; expert < KANANA_ROUTED_EXPERTS; ++expert) {
            size_t base = ((size_t)layer * KANANA_ROUTED_EXPERTS + expert) * 3;
            expert_offsets[base] = model.expert_gate[layer][expert].offset;
            expert_offsets[base + 1] = model.expert_up[layer][expert].offset;
            expert_offsets[base + 2] = model.expert_down[layer][expert].offset;
        }
    /* Batched prefill needs the Metal 4 kernels; tensor dumps follow the per-token path. */
    s.batched = kanana_batched_available() && !s.dump &&
                !getenv("MOIRAE_KANANA_DISABLE_BATCHED_PREFILL") && allocate_batch(&s.b) == 0;
    if (moirae_budget_check("Kanana-2", weight_size, cache_bytes + kanana_metal_reserved_bytes()) != 0) return 1;
    /* MOIRAE_KANANA_PREFILL_CHUNK (2..512) shrinks chunks, mainly to test chunk boundaries. */
    uint32_t chunk_limit = BATCH_MAX;
    const char *chunk_env = getenv("MOIRAE_KANANA_PREFILL_CHUNK");
    if (chunk_env && *chunk_env) {
        char *tail; unsigned long parsed = strtoul(chunk_env, &tail, 10);
        if (*tail || parsed < 2 || parsed > BATCH_MAX) {
            fprintf(stderr, "[Kanana-2] Invalid prefill chunk: %s\n", chunk_env);
            return 1;
        }
        chunk_limit = (uint32_t)parsed;
    }
    printf("[Kanana-2] Prefill path: %s.\n", s.batched ? "batched Metal 4 GEMM" : "per-token");
    int server = setup_uds_server(backend_path);
    if (server < 0) return 1;
    qwen_session_record_precision(&session, MOIRAE_MODEL_ID, model.q[0].kq ? "q4_k_m" : model.q[0].q8 ? "q8_0" : "fp16");
    printf("[Kanana-2] Ready: session %016llX, 48-layer MLA/MoE %s backend.\n", (unsigned long long)id, model.q[0].kq ? "Q4_K_M" : model.q[0].q8 ? "Q8_0" : "FP16"); fflush(stdout);
    uint64_t processed = atomic_load(&session.metadata->start_offset), start = processed;
    uint32_t sequence = 0; int result = 0;
    uint64_t backend_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    for (;;) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) != sizeof(frame) || frame.session_id != id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;
        uint64_t owner = atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t expected_owner = owner;
        if (qwen_session_owner_role(owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(&session.metadata->owner, &expected_owner,
                                                     backend_owner, memory_order_acq_rel,
                                                     memory_order_acquire)) {
            fprintf(stderr, "[Kanana-2] Cannot claim prompt history (owner role %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner));
            continue;
        }
        uint32_t expected = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong(&session.metadata->status, &expected, QWEN_SESSION_PROCESSING)) {
            fprintf(stderr, "[Kanana-2] Session is not prompt-ready (status %u).\n", expected);
            atomic_store(&session.metadata->owner, qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0));
            continue;
        }
        uint64_t end = atomic_load(&session.metadata->end_offset);
        if (!frame.token_count || frame.history_offset < processed || frame.history_offset + frame.token_count != end ||
            end - start > KANANA_CONTEXT) { fprintf(stderr, "[Kanana-2] Invalid session history state.\n"); atomic_store(&session.metadata->status,QWEN_SESSION_ERROR); atomic_store(&session.metadata->owner, qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0)); result=1; continue; }
        struct timespec generation_start, first_token_time, generation_end;
        uint64_t prompt_tokens = end - processed;
        clock_gettime(CLOCK_MONOTONIC, &generation_start);
        PrefillProgress progress = prefill_begin(output_path, &frame, prompt_tokens, KANANA_LAYERS);
        int batch_failed = 0;
        while (s.batched && end - processed >= 2 && !batch_failed) {
            uint32_t m = end - processed < chunk_limit ? (uint32_t)(end - processed) : chunk_limit;
            while (m > 1 && (uint64_t)m * (sequence + m) > BATCH_SCORE_BUDGET) m /= 2;
            if (m < 2) break;
            progress.first = prompt_tokens - (end - processed);
            progress.count = m;
            if (prefill_chunk(&s, &session.tokens[processed], m, sequence, &progress) != 0) {
                fprintf(stderr, "[Kanana-2] Batched prefill failed; session state is invalid.\n");
                batch_failed = 1;
                break;
            }
            processed += m; sequence += m;
            if (processed == end)
                memcpy(kanana_metal_contents(s.hidden),
                       (uint16_t *)kanana_metal_contents(s.b.hidden) + (size_t)(m - 1) * 2048,
                       2048 * sizeof(uint16_t));
        }
        for (; !batch_failed && processed < end; ++processed, ++sequence) {
            *(uint32_t *)kanana_metal_contents(s.token) = session.tokens[processed];
            dump_tensor(&s, "token", UINT32_MAX, s.token, 1, sizeof(uint32_t));
            embed_token(&s, session.tokens[processed]);
            dump_tensor(&s, "embedding", UINT32_MAX, s.hidden, 2048, sizeof(uint16_t));
            forward(&s, sequence);
            if ((sequence & 7) == 7) {
                kanana_metal_wait();
                if (prefill_report(&progress, prompt_tokens - (end - processed - 1))) batch_failed = 1;
            }
        }
        uint32_t generated = 0, limit = 0, token = batch_failed ? 0 : next_token(&s);
        if (batch_failed || prefill_report(&progress, prompt_tokens)) {
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            atomic_store(&session.metadata->owner, qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0));
            result = 1;
            continue;
        }
        clock_gettime(CLOCK_MONOTONIC, &first_token_time);
        const char *limit_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(limit_env, &limit) != 0) {
            fprintf(stderr, "[Kanana-2] Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; using default %u.\n",
                    MOIRAE_DEFAULT_GENERATION_LIMIT);
        }
        uint64_t capacity = atomic_load(&session.metadata->history_capacity);
        uint64_t context_remaining = KANANA_CONTEXT > sequence ? KANANA_CONTEXT - sequence : 0;
        uint64_t history_remaining = capacity > end ? capacity - end : 0;
        limit = moirae_effective_generation_limit(limit, context_remaining, history_remaining);
        int out = connect_uds(output_path), eos = 0, failed = 0;
        if (out >= 0) {
            UDSControlFrame begin = {.cmd = UDS_CMD_ECHO_BEGIN, .session_id = id};
            if (send_control_frame(out, &begin) != sizeof(begin)) { result = failed = 1; }
        }
        while (out >= 0 && !failed && generated < limit && token != KANANA_EOS && sequence < KANANA_CONTEXT) {
            uint64_t at = atomic_load(&session.metadata->end_offset);
            session.tokens[at] = token; atomic_store(&session.metadata->end_offset, at + 1);
            UDSControlFrame echo={.cmd=UDS_CMD_ECHO_TOKEN,.session_id=id,.token_count=1,.history_offset=at};
            if (send_control_frame(out,&echo) != sizeof(echo)) { result = failed = 1; break; }
            *(uint32_t *)kanana_metal_contents(s.token)=token;
            dump_tensor(&s, "token", UINT32_MAX, s.token, 1, sizeof(uint32_t));
            embed_token(&s, token);
            dump_tensor(&s, "embedding", UINT32_MAX, s.hidden, 2048, sizeof(uint16_t));
            forward(&s,sequence++); token=next_token(&s); ++generated; processed=at+1;
        }
        eos = token == KANANA_EOS;
        if (out >= 0) {
            /* Tell the output frontend how the reply ended. */
            UDSControlFrame done = {.cmd = failed ? UDS_CMD_ECHO_ERROR : eos ? UDS_CMD_ECHO_EOS : UDS_CMD_ECHO_TRUNCATED,
                                    .session_id = id, .token_id = eos ? token : 0};
            send_control_frame(out, &done);
        }
        if (out >= 0) close(out);
        clock_gettime(CLOCK_MONOTONIC, &generation_end);
        atomic_store(&session.metadata->status, sequence >= KANANA_CONTEXT ? QWEN_SESSION_CONTEXT_FULL : QWEN_SESSION_READY);
        atomic_store_explicit(&session.metadata->owner,
                              qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0),
                              memory_order_release);
        double elapsed = (double)(generation_end.tv_sec - generation_start.tv_sec) +
            (double)(generation_end.tv_nsec - generation_start.tv_nsec) / 1e9;
        printf("[Kanana-2] Generation complete: %u tokens%s in %.3f seconds.\n",
               generated, eos ? " (EOS)" : "", elapsed);
        /* Prefill ends when the first token is available; decode covers the rest. */
        double prefill = (double)(first_token_time.tv_sec - generation_start.tv_sec) +
            (double)(first_token_time.tv_nsec - generation_start.tv_nsec) / 1e9;
        double decode = elapsed - prefill;
        printf("[Kanana-2] Prefill: %llu tokens in %.3f s (%.2f tok/s); decode: %u tokens in %.3f s (%.2f tok/s).\n",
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
    close(server); unlink(backend_path); qwen_session_set_backend_info(&session,0,""); qwen_session_close(&session); close(lock);
    if (created) unlink(cache_path);
    munmap(weight_map,weight_size);
    if (s.dump) fclose(s.dump);
    return result;
}
