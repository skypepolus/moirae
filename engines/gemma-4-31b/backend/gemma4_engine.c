/* Gemma 4 31B Q8_0 Metal engine (Step 2b): chunked prefill plus
 * single-token greedy decode over per-layer KV caches. Forward math
 * follows engines/gemma-4-31b/SPEC.md and is parity-checked against
 * the Step 2a FP16 CPU oracle (tests/test_gemma4_q8_0_parity.py).
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gemma4_config.h"
#include "gemma4_layer.h"
#include "gemma4_metal_engine.h"
#include "gemma4_weights.h"

extern int gemma4_metal_init(void);
extern int gemma4_metal_build_pipelines(const char *metallib_path);
extern void *gemma4_metal_bind_buffer_no_copy(void *host_ptr, size_t length);
extern void *gemma4_metal_allocate_buffer(size_t length);
extern void *gemma4_metal_buffer_contents(void *buffer);
extern void gemma4_metal_commit_and_wait(void);
extern void gemma4_metal_barrier(void);
extern void gemma4_metal_dispatch_embed_batched(void *dst, void *weights, uint64_t w_offset,
                                                 void *prompt_ids, uint32_t M, uint32_t dim,
                                                 uint32_t type);
extern void gemma4_metal_dispatch_gemm_batched(void *C, void *A, void *weights,
                                               uint64_t w_offset, uint32_t M, uint32_t N, uint32_t K,
                                               uint32_t type);
extern void gemma4_metal_dispatch_rmsnorm_batched(void *out, void *in, void *weights,
                                                  uint64_t w_offset, float eps, uint32_t dim,
                                                  uint32_t M);
extern void gemma4_metal_dispatch_head_norm_batched(void *out, void *in, void *weights,
                                                    uint64_t w_offset, float eps, uint32_t heads,
                                                    uint32_t head_dim, uint32_t M, uint32_t has_weight);
extern void gemma4_metal_dispatch_rope_batched(void *q, void *k, uint64_t base_pos,
                                               uint32_t H_q, uint32_t H_kv, uint32_t head_dim,
                                               float theta, uint32_t rotated_pairs, uint32_t M);
extern void gemma4_metal_dispatch_kv_append_batched(void *keys, void *values, void *k_in,
                                                    void *v_in, uint64_t base_pos,
                                                    uint32_t H_kv, uint32_t head_dim, uint32_t M);
extern void gemma4_metal_dispatch_causal_gqa_batched(void *attn_out, void *q_heads,
                                                     void *keys, void *values,
                                                     uint64_t base_pos, uint32_t H_q, uint32_t H_kv,
                                                     uint32_t head_dim, uint32_t window, uint32_t M);
extern void gemma4_metal_dispatch_mlp_act(void *out, void *gate, void *up, uint32_t dim);
extern void gemma4_metal_dispatch_residual_add_batched(void *a, void *b, uint32_t dim);
extern void gemma4_metal_dispatch_layer_scale(void *a, float scalar, uint32_t dim);
extern void gemma4_metal_dispatch_softcap(void *logits, uint32_t dim);
extern void gemma4_metal_dispatch_argmax(void *out_token, void *logits, uint32_t vocab_size);

struct Gemma4MetalSession {
    void *weights_map;
    size_t weights_size;
    void *mtl_weights;
    Gemma4ModelWeights model;

    /* Batched work buffers, GEMMA4_METAL_PREFILL_CHUNK rows. */
    void *prompt_ids;
    void *hidden;
    void *norm;
    void *q;
    void *k;
    void *v;
    void *attn_out;
    void *proj;
    void *gate;
    void *up;
    void *mlp_inter;
    void *down;
    void *hidden_row; /* single row for last_logits */
    void *logits;
    void *out_token;

    void *k_cache[GEMMA4_LAYERS];
    void *v_cache[GEMMA4_LAYERS];

    uint32_t num_layers;
    uint32_t seq_len;
    uint32_t last_chunk_M;

    int dump_hidden;
    float *hidden_dump;
    uint32_t hidden_dump_tokens;
};

static void *alloc_checked(Gemma4MetalSession *s, size_t bytes, const char *what) {
    void *buf = gemma4_metal_allocate_buffer(bytes);
    if (!buf) {
        fprintf(stderr, "[Gemma4] Failed to allocate %s (%lu bytes).\n", what,
                (unsigned long)bytes);
        gemma4_metal_free(s);
        return NULL;
    }
    return buf;
}

static int alloc_buffers(Gemma4MetalSession *s) {
    const uint32_t M = GEMMA4_METAL_PREFILL_CHUNK;
    const uint32_t H = GEMMA4_HIDDEN;
    const uint32_t max_q = GEMMA4_HEADS * GEMMA4_FULL_HEAD_DIM;
    const uint32_t max_k = GEMMA4_SLIDING_KV_HEADS * GEMMA4_SLIDING_HEAD_DIM;

    s->prompt_ids = alloc_checked(s, (size_t)M * sizeof(uint32_t), "prompt_ids");
    if (!s->prompt_ids) return -1;
    s->hidden = alloc_checked(s, (size_t)M * H * sizeof(uint16_t), "hidden");
    s->norm = alloc_checked(s, (size_t)M * H * sizeof(uint16_t), "norm");
    s->q = alloc_checked(s, (size_t)M * max_q * sizeof(uint16_t), "q");
    s->k = alloc_checked(s, (size_t)M * max_k * sizeof(uint16_t), "k");
    s->v = alloc_checked(s, (size_t)M * max_k * sizeof(uint16_t), "v");
    s->attn_out = alloc_checked(s, (size_t)M * max_q * sizeof(uint16_t), "attn_out");
    s->proj = alloc_checked(s, (size_t)M * H * sizeof(uint16_t), "proj");
    s->gate = alloc_checked(s, (size_t)M * GEMMA4_MLP * sizeof(uint16_t), "gate");
    s->up = alloc_checked(s, (size_t)M * GEMMA4_MLP * sizeof(uint16_t), "up");
    s->mlp_inter = alloc_checked(s, (size_t)M * GEMMA4_MLP * sizeof(uint16_t), "mlp_inter");
    s->down = alloc_checked(s, (size_t)M * H * sizeof(uint16_t), "down");
    s->hidden_row = alloc_checked(s, (size_t)H * sizeof(uint16_t), "hidden_row");
    s->logits = alloc_checked(s, (size_t)GEMMA4_VOCAB * sizeof(uint16_t), "logits");
    s->out_token = alloc_checked(s, sizeof(uint32_t), "out_token");
    if (!s->hidden || !s->norm || !s->q || !s->k || !s->v || !s->attn_out || !s->proj ||
        !s->gate || !s->up || !s->mlp_inter || !s->down || !s->hidden_row ||
        !s->logits || !s->out_token) {
        return -1;
    }

    for (int l = 0; l < GEMMA4_LAYERS; l++) {
        gemma4_layer_desc d = gemma4_layer_descriptor(l);
        size_t bytes = (size_t)d.max_cache_rows * d.k_dim * sizeof(uint16_t);
        s->k_cache[l] = alloc_checked(s, bytes, "k_cache");
        s->v_cache[l] = alloc_checked(s, bytes, "v_cache");
        if (!s->k_cache[l] || !s->v_cache[l]) return -1;
    }
    return 0;
}

Gemma4MetalSession *gemma4_metal_create(const char *aot_path, const char *metallib_path,
                                        uint32_t num_layers, const char *precision) {
    if (!aot_path || !metallib_path || num_layers < 1 || num_layers > GEMMA4_LAYERS) return NULL;

    int fd = open(aot_path, O_RDONLY);
    if (fd < 0) {
        perror("open Q8_0 AOT");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("fstat Q8_0 AOT");
        close(fd);
        return NULL;
    }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        perror("mmap Q8_0 AOT");
        return NULL;
    }

    Gemma4MetalSession *s = (Gemma4MetalSession *)calloc(1, sizeof(*s));
    if (!s) {
        munmap(map, (size_t)st.st_size);
        return NULL;
    }
    s->weights_map = map;
    s->weights_size = (size_t)st.st_size;
    s->num_layers = num_layers;

    int map_rc;
    if (strcmp(precision, "q4_k_m") == 0) {
        map_rc = gemma4_map_weights_q4_k_m(map, (size_t)st.st_size, &s->model);
    } else if (strcmp(precision, "q8_0") == 0) {
        map_rc = gemma4_map_weights_q8_0(map, (size_t)st.st_size, &s->model);
    } else {
        fprintf(stderr, "Unknown precision '%s' (expected q8_0 or q4_k_m).\n", precision);
        gemma4_metal_free(s);
        return NULL;
    }
    if (map_rc != 0) {
        fprintf(stderr, "Failed to map %s (%s AOT required).\n", aot_path, precision);
        gemma4_metal_free(s);
        return NULL;
    }
    if (gemma4_metal_init() != 0 || gemma4_metal_build_pipelines(metallib_path) != 0) {
        gemma4_metal_free(s);
        return NULL;
    }
    s->mtl_weights = gemma4_metal_bind_buffer_no_copy(map, (size_t)st.st_size);
    if (!s->mtl_weights || alloc_buffers(s) != 0) {
        gemma4_metal_free(s);
        return NULL;
    }
    return s;
}

void gemma4_metal_free(Gemma4MetalSession *s) {
    if (!s) return;
    free(s->hidden_dump);
    if (s->weights_map) munmap(s->weights_map, s->weights_size);
    free(s);
}

uint32_t gemma4_metal_seq_len(const Gemma4MetalSession *s) { return s ? s->seq_len : 0; }
uint32_t gemma4_metal_num_layers(const Gemma4MetalSession *s) { return s ? s->num_layers : 0; }
const float *gemma4_metal_hidden_dump(const Gemma4MetalSession *s) {
    return (s && s->dump_hidden) ? s->hidden_dump : NULL;
}
uint32_t gemma4_metal_hidden_dump_tokens(const Gemma4MetalSession *s) {
    return s ? s->hidden_dump_tokens : 0;
}

/* Record the current hidden buffer (M rows) into the dump at the given
 * layer slice and global token offset. Caller must have committed. */
static void dump_hidden_slice(Gemma4MetalSession *s, uint32_t layer_slice, uint32_t chunk_start,
                              uint32_t M) {
    const uint16_t *src = (const uint16_t *)gemma4_metal_buffer_contents(s->hidden);
    float *dst = s->hidden_dump + ((size_t)layer_slice * s->hidden_dump_tokens + chunk_start) *
                                    GEMMA4_HIDDEN;
    for (uint32_t i = 0; i < (uint32_t)M * GEMMA4_HIDDEN; i++) {
        uint32_t h = src[i];
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1fu;
        uint32_t frac = h & 0x3ffu;
        uint32_t bits;
        if (exp == 0) {
            if (frac == 0) {
                bits = sign;
            } else {
                uint32_t e = 1;
                while ((frac & 0x400u) == 0) { frac <<= 1; e--; }
                frac &= ~0x400u;
                bits = sign | ((uint32_t)(e + 112) << 23) | (frac << 13);
            }
        } else if (exp == 31) {
            bits = sign | (0xffu << 23) | (frac << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
        memcpy(&dst[i], &bits, sizeof(float));
    }
}

static void forward_layers(Gemma4MetalSession *s, uint32_t M, uint64_t base_pos,
                           uint32_t chunk_start) {
    const uint32_t H = GEMMA4_HIDDEN;
    for (uint32_t l = 0; l < s->num_layers; l++) {
        const Gemma4LayerWeights *lw = &s->model.layers[l];
        const int is_full = GEMMA4_IS_FULL(l);
        const uint32_t head_dim = GEMMA4_HEAD_DIM(l);
        const uint32_t kv_heads = GEMMA4_KV_HEADS(l);
        const uint32_t q_dim = GEMMA4_Q_DIM(l);
        const uint32_t k_dim = GEMMA4_K_DIM(l);

        /* Attention: input norm, projections. */
        gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->hidden, s->mtl_weights,
                                              lw->attn_norm.offset, GEMMA4_RMS_EPS, H, M);
        gemma4_metal_dispatch_gemm_batched(s->q, s->norm, s->mtl_weights, lw->wq.offset,
                                           M, q_dim, H, lw->wq.ggml_type);
        gemma4_metal_dispatch_gemm_batched(s->k, s->norm, s->mtl_weights, lw->wk.offset,
                                           M, k_dim, H, lw->wk.ggml_type);
        if (!is_full) {
            gemma4_metal_dispatch_gemm_batched(s->v, s->norm, s->mtl_weights, lw->wv.offset,
                                               M, k_dim, H, lw->wv.ggml_type);
            gemma4_metal_dispatch_head_norm_batched(s->v, s->v, s->mtl_weights, lw->wv.offset,
                                                    GEMMA4_RMS_EPS, kv_heads, head_dim, M, 0);
        } else {
            /* k_eq_v: V is the weightless norm of the RAW k_proj output,
             * before k_norm and before RoPE. */
            gemma4_metal_dispatch_head_norm_batched(s->v, s->k, s->mtl_weights, lw->wk.offset,
                                                    GEMMA4_RMS_EPS, kv_heads, head_dim, M, 0);
        }
        gemma4_metal_dispatch_head_norm_batched(s->q, s->q, s->mtl_weights, lw->q_norm.offset,
                                                GEMMA4_RMS_EPS, GEMMA4_HEADS, head_dim, M, 1);
        gemma4_metal_dispatch_head_norm_batched(s->k, s->k, s->mtl_weights, lw->k_norm.offset,
                                                GEMMA4_RMS_EPS, kv_heads, head_dim, M, 1);
        gemma4_metal_dispatch_rope_batched(s->q, s->k, base_pos, GEMMA4_HEADS, kv_heads,
                                           head_dim,
                                           is_full ? GEMMA4_FULL_ROPE_THETA
                                                   : GEMMA4_SLIDING_ROPE_THETA,
                                           is_full ? GEMMA4_FULL_ROTATED_PAIRS : head_dim / 2, M);
        gemma4_metal_dispatch_kv_append_batched(s->k_cache[l], s->v_cache[l], s->k, s->v,
                                                base_pos, kv_heads, head_dim, M);
        gemma4_metal_dispatch_causal_gqa_batched(s->attn_out, s->q, s->k_cache[l],
                                                 s->v_cache[l], base_pos, GEMMA4_HEADS, kv_heads,
                                                 head_dim,
                                                 is_full ? 0 : GEMMA4_SLIDING_WINDOW, M);
        gemma4_metal_dispatch_gemm_batched(s->proj, s->attn_out, s->mtl_weights,
                                           lw->wo.offset, M, H, q_dim, lw->wo.ggml_type);
        gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->proj, s->mtl_weights,
                                              lw->post_attn_norm.offset, GEMMA4_RMS_EPS, H, M);
        gemma4_metal_dispatch_residual_add_batched(s->hidden, s->norm, M * H);

        /* MLP. */
        gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->hidden, s->mtl_weights,
                                              lw->pre_ffn_norm.offset, GEMMA4_RMS_EPS, H, M);
        gemma4_metal_dispatch_gemm_batched(s->gate, s->norm, s->mtl_weights, lw->w_gate.offset,
                                           M, GEMMA4_MLP, H, lw->w_gate.ggml_type);
        gemma4_metal_dispatch_gemm_batched(s->up, s->norm, s->mtl_weights, lw->w_up.offset,
                                           M, GEMMA4_MLP, H, lw->w_up.ggml_type);
        gemma4_metal_dispatch_mlp_act(s->mlp_inter, s->gate, s->up, M * GEMMA4_MLP);
        gemma4_metal_dispatch_gemm_batched(s->down, s->mlp_inter, s->mtl_weights,
                                           lw->w_down.offset, M, H, GEMMA4_MLP, lw->w_down.ggml_type);
        gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->down, s->mtl_weights,
                                              lw->post_ffn_norm.offset, GEMMA4_RMS_EPS, H, M);
        gemma4_metal_dispatch_residual_add_batched(s->hidden, s->norm, M * H);
        float scalar = *(const float *)lw->layer_scalar.host_ptr;
        gemma4_metal_dispatch_layer_scale(s->hidden, scalar, M * H);

        if (s->dump_hidden) {
            gemma4_metal_commit_and_wait();
            dump_hidden_slice(s, l + 1, chunk_start, M);
        }
    }
}

int gemma4_metal_prefill_chunk(Gemma4MetalSession *s, const int32_t *tokens, uint32_t n,
                               uint64_t base_pos) {
    if (!s || !tokens || n == 0 || n > GEMMA4_METAL_PREFILL_CHUNK) return -1;
    if (base_pos + n > GEMMA4_INITIAL_CONTEXT_CAP) return -1;
    uint32_t *ids = (uint32_t *)gemma4_metal_buffer_contents(s->prompt_ids);
    for (uint32_t i = 0; i < n; i++) ids[i] = (uint32_t)tokens[i];
    gemma4_metal_dispatch_embed_batched(s->hidden, s->mtl_weights,
                                        s->model.token_embd.offset, s->prompt_ids, n,
                                        GEMMA4_HIDDEN, s->model.token_embd.ggml_type);
    if (s->dump_hidden) {
        gemma4_metal_commit_and_wait();
        dump_hidden_slice(s, 0, (uint32_t)base_pos, n);
    }
    forward_layers(s, n, base_pos, (uint32_t)base_pos);
    s->last_chunk_M = n;
    s->seq_len = (uint32_t)(base_pos + n);
    return 0;
}

int gemma4_metal_step_logits(Gemma4MetalSession *s, int32_t token_in, void **logits_buffer) {
    if (!s || !logits_buffer || s->seq_len >= GEMMA4_INITIAL_CONTEXT_CAP) return -1;
    uint32_t *ids = (uint32_t *)gemma4_metal_buffer_contents(s->prompt_ids);
    ids[0] = (uint32_t)token_in;
    gemma4_metal_dispatch_embed_batched(s->hidden, s->mtl_weights,
                                        s->model.token_embd.offset, s->prompt_ids, 1,
                                        GEMMA4_HIDDEN, s->model.token_embd.ggml_type);
    forward_layers(s, 1, s->seq_len, s->seq_len);
    gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->hidden, s->mtl_weights,
                                          s->model.output_norm.offset, GEMMA4_RMS_EPS,
                                          GEMMA4_HIDDEN, 1);
    gemma4_metal_dispatch_gemm_batched(s->logits, s->norm, s->mtl_weights,
                                       s->model.lm_head.offset, 1, GEMMA4_VOCAB, GEMMA4_HIDDEN,
                                       s->model.lm_head.ggml_type);
    gemma4_metal_commit_and_wait();
    s->seq_len++;
    *logits_buffer = s->logits;
    return 0;
}

int gemma4_metal_last_logits_raw(Gemma4MetalSession *s, void **logits_buffer) {
    if (!s || !logits_buffer || s->last_chunk_M == 0) return -1;
    gemma4_metal_commit_and_wait();
    const uint16_t *hidden = (const uint16_t *)gemma4_metal_buffer_contents(s->hidden);
    uint16_t *row = (uint16_t *)gemma4_metal_buffer_contents(s->hidden_row);
    memcpy(row, hidden + (size_t)(s->last_chunk_M - 1) * GEMMA4_HIDDEN,
           GEMMA4_HIDDEN * sizeof(uint16_t));
    gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->hidden_row, s->mtl_weights,
                                          s->model.output_norm.offset, GEMMA4_RMS_EPS,
                                          GEMMA4_HIDDEN, 1);
    gemma4_metal_dispatch_gemm_batched(s->logits, s->norm, s->mtl_weights,
                                       s->model.lm_head.offset, 1, GEMMA4_VOCAB, GEMMA4_HIDDEN,
                                       s->model.lm_head.ggml_type);
    gemma4_metal_commit_and_wait();
    *logits_buffer = s->logits;
    return 0;
}

int gemma4_metal_argmax_logits(Gemma4MetalSession *s, int32_t *token_out) {
    if (!s || !token_out) return -1;
    gemma4_metal_dispatch_argmax(s->out_token, s->logits, GEMMA4_VOCAB);
    gemma4_metal_commit_and_wait();
    *token_out = (int32_t)*(const uint32_t *)gemma4_metal_buffer_contents(s->out_token);
    return 0;
}

int gemma4_metal_prefill(Gemma4MetalSession *s, const int32_t *tokens, uint32_t n_tokens,
                         int dump_hidden) {
    if (!s || !tokens || n_tokens == 0 || n_tokens > GEMMA4_INITIAL_CONTEXT_CAP) return -1;
    s->seq_len = 0;
    s->dump_hidden = dump_hidden;
    s->hidden_dump = NULL;
    s->hidden_dump_tokens = 0;
    if (dump_hidden) {
        s->hidden_dump = (float *)calloc((size_t)(s->num_layers + 1) * n_tokens * GEMMA4_HIDDEN,
                                         sizeof(float));
        if (!s->hidden_dump) return -1;
        s->hidden_dump_tokens = n_tokens;
    }
    for (uint32_t start = 0; start < n_tokens; start += GEMMA4_METAL_PREFILL_CHUNK) {
        if (gemma4_metal_prefill_chunk(s, tokens + start, n_tokens - start > GEMMA4_METAL_PREFILL_CHUNK
                                                    ? GEMMA4_METAL_PREFILL_CHUNK
                                                    : n_tokens - start, start) != 0) {
            return -1;
        }
    }
    gemma4_metal_commit_and_wait();
    return 0;
}

int gemma4_metal_decode_step(Gemma4MetalSession *s, int32_t token_in, int32_t *token_out) {
    void *logits = NULL;
    if (gemma4_metal_step_logits(s, token_in, &logits) != 0) return -1;
    (void)logits;
    return gemma4_metal_argmax_logits(s, token_out);
}

int gemma4_metal_last_logits(Gemma4MetalSession *s, float *out_logits) {
    if (!s || !out_logits || s->last_chunk_M == 0) return -1;
    gemma4_metal_commit_and_wait();
    const uint16_t *hidden = (const uint16_t *)gemma4_metal_buffer_contents(s->hidden);
    uint16_t *row = (uint16_t *)gemma4_metal_buffer_contents(s->hidden_row);
    memcpy(row, hidden + (size_t)(s->last_chunk_M - 1) * GEMMA4_HIDDEN,
           GEMMA4_HIDDEN * sizeof(uint16_t));
    gemma4_metal_dispatch_rmsnorm_batched(s->norm, s->hidden_row, s->mtl_weights,
                                          s->model.output_norm.offset, GEMMA4_RMS_EPS,
                                          GEMMA4_HIDDEN, 1);
    gemma4_metal_dispatch_gemm_batched(s->logits, s->norm, s->mtl_weights,
                                       s->model.lm_head.offset, 1, GEMMA4_VOCAB, GEMMA4_HIDDEN, s->model.lm_head.ggml_type);
    gemma4_metal_dispatch_softcap(s->logits, GEMMA4_VOCAB);
    gemma4_metal_commit_and_wait();
    const uint16_t *logits = (const uint16_t *)gemma4_metal_buffer_contents(s->logits);
    for (uint32_t i = 0; i < GEMMA4_VOCAB; i++) {
        uint32_t h = logits[i];
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1fu;
        uint32_t frac = h & 0x3ffu;
        uint32_t bits;
        if (exp == 0) {
            if (frac == 0) {
                bits = sign;
            } else {
                uint32_t e = 1;
                while ((frac & 0x400u) == 0) { frac <<= 1; e--; }
                frac &= ~0x400u;
                bits = sign | ((uint32_t)(e + 112) << 23) | (frac << 13);
            }
        } else if (exp == 31) {
            bits = sign | (0xffu << 23) | (frac << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
        memcpy(&out_logits[i], &bits, sizeof(float));
    }
    return 0;
}