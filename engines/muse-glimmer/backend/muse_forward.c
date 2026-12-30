#include "muse_forward.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "metal_bridge.h"

#define HALF 2u

typedef struct {
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rotary;
    uint32_t first_position;
    uint32_t tokens;
    uint32_t window;
    float eps;
    float theta;
} MuseAttentionPrepParams;

typedef struct {
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t first_position;
    uint32_t tokens;
    uint32_t window;
} MuseAttentionParams;

typedef struct {
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t first_position;
    uint32_t tokens;
    uint32_t splits;
    uint32_t chunk;
    uint32_t window;
} MuseSplitParams;

typedef struct {
    uint32_t width;
    uint32_t tokens;
    float eps;
} MuseNormParams;

typedef struct {
    uint32_t width;
    float post_eps;
    float next_eps;
} MuseSandwichParams;

typedef struct {
    uint32_t k;
    uint32_t n;
} MuseGemvParams;

typedef struct {
    float multiplier;
    float cap;
    uint32_t values;
} MuseSoftcapParams;

typedef struct {
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t first_position;
    uint32_t tokens;
    uint32_t cache_capacity;
} MuseCacheAppendParams;

typedef struct {
    uint32_t tokens;
    uint32_t width;
} MuseCopyRowsParams;

enum {
    MUSE_SPLIT_MAX_TOKENS = 8,
    MUSE_SPLIT_BATCH_RANGES = 128,
    MUSE_SPLIT_FEW_RANGES = 16,
    MUSE_SPLIT_MIN_RANGE = 16,
    MUSE_SPLIT_TILE = 256,
};

#ifdef MUSE_KIVI
_Static_assert(MUSE_KIVI_GLOBAL_DECODE_RANGES <= 256 &&
               MUSE_KIVI_GLOBAL_DECODE_RANGES <= MUSE_SPLIT_MAX_TOKENS * MUSE_SPLIT_BATCH_RANGES,
               "single-token splits must fit the merge threads and shared partials buffer");
#endif

struct MuseForward {
    const MuseWeights *weights;
    void *weights_buffer;
    void *kv;
    uint32_t context;
    void *hidden;
    void *norm;
    void *mix;
    void *down;
    void *gate_mlp;
    void *up_mlp;
    void *inter;
    void *q_raw;
    void *gate;
    void *k_raw;
    void *k;
    void *v_raw;
    void *q;
    void *attn_out;
    void *partials;
};

static void *activation(size_t values_per_row) {
    return metal_allocate_buffer(
        values_per_row * MUSE_MAX_TOKENS * sizeof(uint16_t));
}

size_t muse_layer_cache_capacity(uint32_t layer, uint32_t context) {
    return MUSE_IS_GLOBAL(layer) ? context : MUSE_SLIDING_WINDOW;
}

static size_t layer_block_bytes(uint32_t layer, uint32_t context) {
#ifdef MUSE_KIVI
    if (MUSE_IS_GLOBAL(layer))
        return MUSE_KIVI_TAIL_BYTES +
            ((size_t)context + KIVI_GROUP - 1) / KIVI_GROUP * MUSE_KIVI_GROUP_BYTES;
#endif
    return muse_layer_cache_capacity(layer, context) *
           (size_t)MUSE_KV_WIDTH * HALF;
}

size_t muse_layer_key_offset(uint32_t layer, uint32_t context) {
    size_t offset = 0;
    for (uint32_t current = 0; current < layer; current++)
        offset += 2 * layer_block_bytes(current, context);
    return offset;
}

size_t muse_layer_value_offset(uint32_t layer, uint32_t context) {
    return muse_layer_key_offset(layer, context) +
           layer_block_bytes(layer, context);
}

size_t muse_kv_bytes(uint32_t context) {
    return muse_layer_key_offset(MUSE_LAYERS, context);
}

static void custom(
    const char *kernel, const MetalBinding *bindings, uint32_t count,
    const void *params, uint32_t size,
    const uint32_t gx, const uint32_t gy, const uint32_t gz,
    const uint32_t tx, const uint32_t ty, const uint32_t tz) {
    const uint32_t groups[3] = {gx, gy, gz};
    const uint32_t threads[3] = {tx, ty, tz};
    metal_dispatch_custom(
        kernel, bindings, count, params, size, groups, threads);
}

MuseForward *muse_create(
    const MuseWeights *weights, void *weights_buffer, void *kv_buffer,
    uint32_t context) {
    MuseForward *forward = calloc(1, sizeof *forward);
    if (!forward) return NULL;
    forward->weights = weights;
    forward->weights_buffer = weights_buffer;
    forward->kv = kv_buffer;
    forward->context = context;
    forward->hidden = activation(MUSE_HIDDEN);
    forward->norm = activation(MUSE_HIDDEN);
    forward->mix = activation(MUSE_HIDDEN);
    forward->down = activation(MUSE_HIDDEN);
    forward->gate_mlp = activation(MUSE_MLP);
    forward->up_mlp = activation(MUSE_MLP);
    forward->inter = activation(MUSE_MLP);
    forward->q_raw = activation(MUSE_Q_WIDTH);
    forward->gate = activation(MUSE_Q_WIDTH);
    forward->k_raw = activation(MUSE_KV_WIDTH);
    forward->k = activation(MUSE_KV_WIDTH);
    forward->v_raw = activation(MUSE_KV_WIDTH);
    forward->q = activation(MUSE_Q_WIDTH);
    forward->attn_out = activation(MUSE_Q_WIDTH);
    forward->partials = metal_allocate_buffer(
        (size_t)MUSE_SPLIT_MAX_TOKENS * MUSE_HEADS *
        MUSE_SPLIT_BATCH_RANGES * (MUSE_HEAD_DIM + 2) * sizeof(float));
    void *all[] = {
        forward->hidden, forward->norm, forward->mix, forward->down,
        forward->gate_mlp, forward->up_mlp, forward->inter,
        forward->q_raw, forward->gate, forward->k_raw, forward->v_raw,
        forward->k, forward->q, forward->attn_out, forward->partials,
    };
    for (size_t index = 0; index < sizeof(all) / sizeof(all[0]); index++) {
        if (!all[index]) {
            fprintf(stderr,
                    "[Backend] Failed to allocate Muse activation buffers.\n");
            free(forward);
            return NULL;
        }
    }
    return forward;
}

void *muse_hidden(const MuseForward *forward) {
    return forward->hidden;
}

void *muse_norm(const MuseForward *forward) {
    return forward->norm;
}

void muse_normalize_embeddings(MuseForward *forward, uint32_t tokens) {
    MuseNormParams params = {MUSE_HIDDEN, tokens, MUSE_RMS_EPS};
    custom(
        "muse_embed_norm",
        (MetalBinding[]){{forward->hidden, 0}}, 1,
        &params, sizeof params, tokens, 1, 1, 1024, 1, 1);
}

void muse_copy_rows(
    MuseForward *forward, uint32_t destination,
    void *features, uint64_t source, uint32_t tokens) {
    MuseCopyRowsParams params = {tokens, MUSE_HIDDEN};
    custom(
        "muse_copy_rows",
        (MetalBinding[]){
            {forward->hidden,
             (uint64_t)destination * MUSE_HIDDEN * 2},
            {features, source},
        },
        2, &params, sizeof params,
        ((uint64_t)tokens * MUSE_HIDDEN + 255) / 256,
        1, 1, 256, 1, 1);
}

static void q4_decode_gemv(
    const MuseForward *forward, void *out, void *in, uint64_t in_offset,
    const TensorRef *weight, uint32_t n, uint32_t k) {
    MuseGemvParams params = {k, n};
    custom(
        "muse_gemv_q4_k",
        (MetalBinding[]){
            {out, 0}, {in, in_offset},
            {forward->weights_buffer, weight->offset},
        },
        3, &params, sizeof params,
        (n + 3) / 4, 1, 1, 128, 1, 1);
}

static void project(
    const MuseForward *forward, void *out, const void *in,
    const TensorRef *weight, uint32_t tokens, uint32_t n, uint32_t k) {
    if (tokens == 1) {
        if (weight->ggml_type == 12) {
            q4_decode_gemv(
                forward, out, (void *)in, 0, weight, n, k);
            return;
        }
        metal_dispatch_gemv_offset(
            out, (void *)in, 0, forward->weights_buffer, weight->offset,
            k, n, 0, 0, weight->ggml_type);
    } else {
        metal_dispatch_gemm_batched(
            out, (void *)in, forward->weights_buffer, weight->offset,
            tokens, n, k, 0, 0, weight->ggml_type);
    }
}

void muse_lm_head(
    MuseForward *forward, void *logits, uint32_t row) {
    q4_decode_gemv(
        forward, logits, muse_norm(forward),
        (uint64_t)row * MUSE_HIDDEN * sizeof(uint16_t),
        &forward->weights->lm_head, MUSE_VOCAB, MUSE_HIDDEN);
}

static void rms_norm(
    const MuseForward *forward, void *out, void *in,
    const TensorRef *weight, uint32_t tokens, float eps) {
    if (tokens == 1) {
        metal_dispatch_rmsnorm(
            out, in, forward->weights_buffer, weight->offset, eps, MUSE_HIDDEN);
    } else {
        metal_dispatch_rmsnorm_batched(
            out, in, forward->weights_buffer, weight->offset, eps,
            MUSE_HIDDEN, tokens);
    }
}

static void add_and_norm(
    const MuseForward *forward, void *in, const TensorRef *weight,
    uint32_t tokens) {
    if (tokens == 1) {
        metal_dispatch_fused_residual_rmsnorm(
            forward->hidden, forward->norm, in, forward->weights_buffer,
            weight->offset, MUSE_RMS_EPS, MUSE_HIDDEN);
    } else {
        metal_dispatch_fused_residual_rmsnorm_batched(
            forward->hidden, forward->norm, in, forward->weights_buffer,
            weight->offset, MUSE_RMS_EPS, MUSE_HIDDEN, tokens);
    }
}

static void sandwich_add_norm(
    MuseForward *forward, void *block,
    const TensorRef *post_weight, const TensorRef *next_weight,
    uint32_t tokens) {
    if (tokens == 1) {
        MuseSandwichParams params = {
            MUSE_HIDDEN, MUSE_POST_NORM_EPS, MUSE_RMS_EPS
        };
        custom(
            "muse_sandwich_add_norm",
            (MetalBinding[]){
                {forward->hidden, 0}, {forward->norm, 0}, {block, 0},
                {forward->weights_buffer, post_weight->offset},
                {forward->weights_buffer, next_weight->offset},
            },
            5, &params, sizeof params, 1, 1, 1, 1024, 1, 1);
        return;
    }
    rms_norm(
        forward, block, block, post_weight, tokens, MUSE_POST_NORM_EPS);
    metal_barrier();
    add_and_norm(forward, block, next_weight, tokens);
}

static void gated_attention(
    MuseForward *forward, uint32_t layer, uint32_t tokens,
    uint32_t kv_start) {
    const MuseLayer *weights = &forward->weights->layers[layer];
    project(
        forward, forward->q_raw, forward->norm, &weights->q, tokens,
        MUSE_Q_WIDTH, MUSE_HIDDEN);
    project(
        forward, forward->gate, forward->norm, &weights->gate, tokens,
        MUSE_Q_WIDTH, MUSE_HIDDEN);
    project(
        forward, forward->k_raw, forward->norm, &weights->k, tokens,
        MUSE_KV_WIDTH, MUSE_HIDDEN);
    project(
        forward, forward->v_raw, forward->norm, &weights->v, tokens,
        MUSE_KV_WIDTH, MUSE_HIDDEN);
    metal_barrier();

    uint32_t capacity = (uint32_t)muse_layer_cache_capacity(
        layer, forward->context);
    uint32_t window = MUSE_IS_GLOBAL(layer) ? 0 : MUSE_SLIDING_WINDOW;
#ifdef MUSE_KIVI
    const int packed = MUSE_IS_GLOBAL(layer);
#else
    const int packed = 0;
#endif
    const MetalBinding keys = {forward->kv, muse_layer_key_offset(layer, forward->context)};
    const MetalBinding values = {forward->kv, muse_layer_value_offset(layer, forward->context)};
    MuseAttentionPrepParams prep = {
        MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM,
        MUSE_IS_GLOBAL(layer) ? 0 : MUSE_HEAD_DIM,
        kv_start, tokens, window, MUSE_RMS_EPS, MUSE_ROPE_THETA
    };
    custom(
        "muse_attn_prep",
        (MetalBinding[]){
            {forward->q, 0}, {forward->q_raw, 0},
            {forward->k, 0}, {forward->k_raw, 0},
            {forward->weights_buffer, weights->q_norm.offset},
            {forward->weights_buffer, weights->k_norm.offset},
        },
        6, &prep, sizeof prep, tokens,
        MUSE_HEADS + MUSE_KV_HEADS, 1, 32, 1, 1);
    metal_barrier();

    const uint32_t length = kv_start + tokens;
    if (tokens <= MUSE_SPLIT_MAX_TOKENS) {
        const int matrix_decode = packed && tokens == 1 && length >= 8192;
        uint32_t queries = MUSE_HEADS / MUSE_KV_HEADS;
        uint32_t ranges = MUSE_SPLIT_BATCH_RANGES;
#ifdef MUSE_KIVI
        if (tokens == 1) {
            if (packed) {
                ranges = MUSE_KIVI_GLOBAL_DECODE_RANGES;
                if (!matrix_decode) queries = MUSE_KIVI_GLOBAL_DECODE_QUERIES;
            } else queries = MUSE_KIVI_LOCAL_DECODE_QUERIES;
        }
#endif
        const uint32_t attended = window && length > window ? window : length;
        uint32_t chunk = (
            (attended + MUSE_SPLIT_FEW_RANGES - 1) /
            MUSE_SPLIT_FEW_RANGES + 7) / 8 * 8;
        if (chunk < MUSE_SPLIT_MIN_RANGE) chunk = MUSE_SPLIT_MIN_RANGE;
        if (chunk > MUSE_SPLIT_TILE) {
            const uint32_t most = MUSE_SPLIT_TILE * ranges;
            chunk = MUSE_SPLIT_TILE * ((attended + most - 1) / most);
        }
        MuseSplitParams split = {
            MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM,
            kv_start, tokens, (attended + chunk - 1) / chunk,
            chunk, window
        };
        char kernel[48];
        snprintf(
            kernel, sizeof kernel, "muse_attention_split_%u_%u",
            queries, MUSE_HEAD_DIM / 32);
        custom(
            matrix_decode ? "muse_kivi_decode_mma" :
                packed ? (tokens == 1 ? "muse_kivi_split_8" : "muse_kivi_split") : kernel,
            (MetalBinding[]){
                {forward->partials, 0}, {forward->q, 0},
                keys, values,
                {forward->k, 0}, {forward->v_raw, 0},
            },
            6, &split, sizeof split, split.splits, MUSE_HEADS / queries, tokens,
            matrix_decode ? 128 : 256, 1, 1);
        metal_barrier();
        custom(
            "muse_attention_merge",
            (MetalBinding[]){
                {forward->attn_out, 0}, {forward->partials, 0},
                {forward->gate, 0},
            },
            3, &split, sizeof split, tokens, MUSE_HEADS, 1, 256, 1, 1);
    } else {
        MuseAttentionParams attention = {
            MUSE_HEADS, MUSE_KV_HEADS, MUSE_HEAD_DIM, kv_start, tokens,
            window
        };
        char kernel[48];
        snprintf(kernel, sizeof kernel, "muse_attention_flash_%u",
                 MUSE_HEAD_DIM);
        custom(
            packed ? "muse_kivi_flash" : kernel,
            (MetalBinding[]){
                {forward->attn_out, 0}, {forward->q, 0},
                keys, values,
                {forward->gate, 0},
                {forward->k, 0}, {forward->v_raw, 0},
            },
            7, &attention, sizeof attention,
            (tokens + 31) / 32, MUSE_HEADS, 1, 128, 1, 1);
    }
    metal_barrier();
    MuseCacheAppendParams append = {
        MUSE_KV_HEADS, MUSE_HEAD_DIM, kv_start, tokens, capacity
    };
#ifdef MUSE_KIVI
    const uint32_t groups = (kv_start + tokens) / KIVI_GROUP - kv_start / KIVI_GROUP;
    if (packed && groups) {
        /* Complete groups still need the old raw K slots until this dispatch finishes. */
        custom(
            "muse_kivi_pack_keys",
            (MetalBinding[]){keys, {forward->k, 0}},
            2, &append, sizeof append, MUSE_KV_WIDTH, groups, 1, 32, 1, 1);
        metal_barrier();
    }
#endif
    custom(
        packed ? "muse_kivi_append" : "muse_cache_append",
        (MetalBinding[]){
            keys, values,
            {forward->k, 0}, {forward->v_raw, 0},
        },
        4, &append, sizeof append, tokens,
        MUSE_KV_HEADS, 1, 32, 1, 1);
    metal_barrier();
    project(
        forward, forward->mix, forward->attn_out, &weights->output, tokens,
        MUSE_HIDDEN, MUSE_Q_WIDTH);
    metal_barrier();
}

int muse_forward_with_progress(
    MuseForward *forward, uint32_t tokens, uint32_t kv_start,
    int (*completed)(void *, uint32_t), void *context) {
    rms_norm(
        forward, forward->norm, forward->hidden,
        &forward->weights->layers[0].attn_norm, tokens, MUSE_RMS_EPS);
    metal_barrier();
    for (uint32_t layer = 0; layer < MUSE_LAYERS; layer++) {
        const MuseLayer *weights = &forward->weights->layers[layer];
        gated_attention(forward, layer, tokens, kv_start);
        sandwich_add_norm(
            forward, forward->mix, &weights->post_attention_norm,
            &weights->ffn_norm, tokens);
        metal_barrier();
        project(
            forward, forward->gate_mlp, forward->norm,
            &weights->ffn_gate, tokens, MUSE_MLP, MUSE_HIDDEN);
        project(
            forward, forward->up_mlp, forward->norm,
            &weights->ffn_up, tokens, MUSE_MLP, MUSE_HIDDEN);
        metal_barrier();
        metal_dispatch_swiglu(
            forward->inter, forward->gate_mlp, forward->up_mlp,
            tokens * MUSE_MLP);
        metal_barrier();
        project(
            forward, forward->down, forward->inter,
            &weights->ffn_down, tokens, MUSE_HIDDEN, MUSE_MLP);
        metal_barrier();
        const TensorRef *next = layer + 1 < MUSE_LAYERS
            ? &forward->weights->layers[layer + 1].attn_norm
            : &forward->weights->output_norm;
        sandwich_add_norm(
            forward, forward->down, &weights->post_ffw_norm, next, tokens);
        metal_barrier();
        if (completed && layer + 1 < MUSE_LAYERS) {
            /* Keep the attention chunk intact. Enqueuing a layer is not progress. */
            metal_commit_and_wait();
            if (completed(context, layer + 1)) return -1;
        }
    }
    return 0;
}

void muse_forward(
    MuseForward *forward, uint32_t tokens, uint32_t kv_start) {
    muse_forward_with_progress(forward, tokens, kv_start, NULL, NULL);
}

void muse_softcap_logits(MuseForward *forward, void *logits) {
    (void)forward;
    MuseSoftcapParams params = {
        MUSE_OUTPUT_MULTIPLIER, MUSE_LOGIT_CAP, MUSE_VOCAB
    };
    custom(
        "muse_logit_softcap",
        (MetalBinding[]){{logits, 0}}, 1,
        &params, sizeof params, (MUSE_VOCAB + 255) / 256, 1, 1,
        256, 1, 1);
}
