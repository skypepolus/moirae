#include "muse_forward.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#ifdef MUSE_W4A8
#include "muse_w4a8.h"
#endif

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

#ifdef MUSE_W4A8
typedef struct {
    uint32_t outputs;
    uint32_t width;
} MuseW4A8Matrix;

typedef struct {
    uint32_t tokens;
    uint32_t outputs;
    uint32_t width;
} MuseW4A8Product;

/* The product reads whole tiles of the prompt's codes, and the blocks and outputs of every matrix whole. */
_Static_assert(MUSE_MAX_TOKENS % MUSE_W4A8_TOKEN_TILE == 0 &&
               MUSE_HIDDEN % MUSE_W4A8_BLOCK == 0 && MUSE_MLP % MUSE_W4A8_BLOCK == 0 &&
               MUSE_Q_WIDTH % MUSE_W4A8_BLOCK == 0 &&
               MUSE_HIDDEN % MUSE_W4A8_OUTPUT_TILE == 0 && MUSE_MLP % MUSE_W4A8_OUTPUT_TILE == 0 &&
               MUSE_Q_WIDTH % MUSE_W4A8_OUTPUT_TILE == 0 && MUSE_KV_WIDTH % MUSE_W4A8_OUTPUT_TILE == 0,
               "Muse W4A8 tiles must divide the model's widths");
#endif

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
    int tensor_flash;  /* prompts take muse_attention_flash_tensor in the layers whose cache is FP16 */
#ifdef MUSE_W4A8
    void *codes;    /* INT8 [token][width]: the input the products of a prompt share */
    void *sums;     /* INT16 [token][block]: the codes of each block added up */
    void *scales;   /* FP32 [token] */
    void *nibbles;  /* one matrix as the product reads it */
    void *factors;  /* and its two planes of block factors */
    void *coded;    /* FP16 [width]: one token's codes */
    void *coded_scale; /* FP32: its scale */
#endif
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

/* Whether prompts can take muse_attention_flash_tensor: the library has it (Metal 4) and every thread
 * owns its P V elements in runs of four that share a query, which together cover a block once.
 * MOIRAE_MUSE_FLASH=simd keeps muse_attention_flash. The KIVI profile keeps it too, in the layers whose
 * cache it does not pack, unless MOIRAE_MUSE_FLASH=tensor asks for the other. */
static int tensor_flash_supported(void) {
    enum { THREADS = MUSE_FLASH_TENSOR_THREADS, OWNED = MUSE_FLASH_TENSOR_OWNED,
           QUERIES = MUSE_FLASH_TENSOR_QUERIES };
    const char *setting = getenv("MOIRAE_MUSE_FLASH");
    if (setting && *setting && strcmp(setting, "simd") && strcmp(setting, "tensor")) {
        fprintf(stderr, "[Backend] Invalid MOIRAE_MUSE_FLASH; expected simd or tensor.\n");
        exit(1);
    }
#ifdef MUSE_KIVI
    const int wanted = setting && !strcmp(setting, "tensor");
#else
    const int wanted = !(setting && !strcmp(setting, "simd"));
#endif
    if (!wanted || !metal_prepare_kernel("muse_attention_flash_tensor") ||
        !metal_prepare_kernel("muse_attention_flash_tensor_layout")) return 0;
    void *layout = metal_allocate_buffer(THREADS * OWNED * sizeof(uint32_t));
    if (!layout) return 0;
    custom("muse_attention_flash_tensor_layout", (MetalBinding[]){{layout, 0}}, 1, NULL, 0,
           1, 1, 1, THREADS, 1, 1);
    metal_commit_and_wait();
    const uint32_t *owned = metal_buffer_contents(layout);
    uint8_t seen[QUERIES][MUSE_HEAD_DIM] = {{0}};
    int supported = 1;
    for (uint32_t i = 0; i < THREADS * OWNED && supported; i++) {
        const uint32_t query = owned[i] >> 16, channel = owned[i] & 0xffff;
        supported = query < QUERIES && channel < MUSE_HEAD_DIM && !seen[query][channel]++ &&
                    query == owned[i - i % 4] >> 16;
    }
    metal_release_buffer(layout);
    return supported;
}

#ifdef MUSE_W4A8
/* Whether every thread of the product owns its sums in runs of four consecutive rows of one token, and
 * the threads together own a tile once: the fold and the output are written for that layout. */
static int w4a8_layout_supported(void) {
    enum { THREADS = MUSE_W4A8_THREADS, OWNED = MUSE_W4A8_OWNED,
           TOKENS = MUSE_W4A8_TOKEN_TILE, OUTPUTS = MUSE_W4A8_OUTPUT_TILE };
    void *layout = metal_allocate_buffer(THREADS * OWNED * sizeof(uint32_t));
    if (!layout) return 0;
    custom("muse_w4a8_layout", (MetalBinding[]){{layout, 0}}, 1, NULL, 0, 1, 1, 1, THREADS, 1, 1);
    metal_commit_and_wait();
    const uint32_t *owned = metal_buffer_contents(layout);
    uint8_t seen[TOKENS][OUTPUTS] = {{0}};
    int supported = 1;
    for (uint32_t i = 0; i < THREADS * OWNED && supported; i++) {
        const uint32_t row = owned[i] >> 16, token = owned[i] & 0xffff;
        supported = row < OUTPUTS && token < TOKENS && !seen[token][row]++ &&
                    owned[i] == owned[i - i % 4] + ((i % 4) << 16);
    }
    metal_release_buffer(layout);
    return supported;
}

/* Queues a count of the matrix's Q4_K blocks that are not one scale and one minimum. */
static int w4a8_check(const MuseForward *forward, void *failures, const TensorRef *matrix) {
    if (matrix->ggml_type != 12 || matrix->size_bytes % MUSE_W4A8_BLOCK_BYTES) return -1;
    const uint32_t blocks = (uint32_t)(matrix->size_bytes / MUSE_W4A8_BLOCK_BYTES);
    custom("muse_w4a8_check",
           (MetalBinding[]){{failures, 0}, {forward->weights_buffer, matrix->offset}}, 2,
           &blocks, sizeof blocks, (blocks + 255) / 256, 1, 1, 256, 1, 1);
    return 0;
}

/* Such blocks among the linear layers and the output head, or -1 if a matrix is not Q4_K. */
static int64_t w4a8_unsupported_blocks(const MuseForward *forward) {
    void *failures = metal_allocate_buffer(sizeof(uint32_t));
    if (!failures) return -1;
    *(uint32_t *)metal_buffer_contents(failures) = 0;
    int invalid = w4a8_check(forward, failures, &forward->weights->lm_head);
    for (uint32_t layer = 0; layer < MUSE_LAYERS; layer++) {
        const MuseLayer *weights = &forward->weights->layers[layer];
        const TensorRef *matrices[] = {
            &weights->q, &weights->gate, &weights->k, &weights->v, &weights->output,
            &weights->ffn_gate, &weights->ffn_up, &weights->ffn_down,
        };
        for (size_t index = 0; index < sizeof matrices / sizeof matrices[0]; index++)
            invalid |= w4a8_check(forward, failures, matrices[index]);
    }
    metal_commit_and_wait();
    const int64_t result = invalid ? -1 : *(const uint32_t *)metal_buffer_contents(failures);
    metal_release_buffer(failures);
    return result;
}

static int w4a8_prepare(MuseForward *forward) {
    static const char *const kernels[] = {
        "muse_w4a8_quantize", "muse_w4a8_quantize_one", "muse_w4a8_repack", "muse_w4a8_product",
        "muse_w4a8_gemv", "muse_w4a8_layout", "muse_w4a8_check",
    };
    for (size_t index = 0; index < sizeof kernels / sizeof kernels[0]; index++) {
        if (!metal_prepare_kernel(kernels[index])) {
            fprintf(stderr,
                    "[Backend] Muse W4A8 needs the Metal 4 tensor products with INT8 operands; "
                    "this Metal library has no %s.\n", kernels[index]);
            return -1;
        }
    }
    if (!w4a8_layout_supported()) {
        fprintf(stderr,
                "[Backend] Muse W4A8 does not know this GPU's layout of an INT8 tensor product.\n");
        return -1;
    }
    const int64_t unsupported = w4a8_unsupported_blocks(forward);
    if (unsupported) {
        if (unsupported < 0)
            fprintf(stderr, "[Backend] Muse W4A8 needs Q4_K weights in every linear layer.\n");
        else
            fprintf(stderr,
                    "[Backend] Muse W4A8 needs Q4_K blocks of one scale and one minimum; "
                    "%lld blocks of these weights are not.\n", (long long)unsupported);
        return -1;
    }
    const size_t blocks = MUSE_MLP / MUSE_W4A8_BLOCK;
    forward->codes = metal_allocate_buffer((size_t)MUSE_MAX_TOKENS * MUSE_MLP);
    forward->sums = metal_allocate_buffer((size_t)MUSE_MAX_TOKENS * blocks * sizeof(int16_t));
    forward->scales = metal_allocate_buffer((size_t)MUSE_MAX_TOKENS * sizeof(float));
    /* The MLP's matrices are the largest either way round: MUSE_MLP x MUSE_HIDDEN weights. */
    forward->nibbles = metal_allocate_buffer((size_t)MUSE_MLP * MUSE_HIDDEN / 2);
    forward->factors = metal_allocate_buffer(
        (size_t)MUSE_MLP * MUSE_HIDDEN / MUSE_W4A8_BLOCK * 2 * sizeof(float));
    forward->coded = metal_allocate_buffer((size_t)MUSE_MLP * sizeof(uint16_t));
    forward->coded_scale = metal_allocate_buffer(sizeof(float));
    if (!forward->codes || !forward->sums || !forward->scales || !forward->nibbles ||
        !forward->factors || !forward->coded || !forward->coded_scale) {
        fprintf(stderr, "[Backend] Failed to allocate the Muse W4A8 buffers.\n");
        return -1;
    }
    printf("[Backend] Muse W4A8: INT8 activations on the INT4 weights, %ux%u product tiles.\n",
           MUSE_W4A8_TOKEN_TILE, MUSE_W4A8_OUTPUT_TILE);
    return 0;
}
#endif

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
#ifdef MUSE_W4A8
    if (w4a8_prepare(forward)) {
        free(forward);
        return NULL;
    }
#endif
    forward->tensor_flash = tensor_flash_supported();
    printf("[Backend] Muse prompt attention over FP16 keys: %s.\n",
           forward->tensor_flash ? "Metal 4 tensor products" : "SIMD-group matrices");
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

#ifndef MUSE_W4A8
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
#endif

#ifdef MUSE_W4A8
static void w4a8_quantize(
    const MuseForward *forward, void *in, uint64_t in_offset, uint32_t tokens, uint32_t width) {
    if (tokens == 1) {
        custom("muse_w4a8_quantize_one",
               (MetalBinding[]){{forward->coded, 0}, {forward->coded_scale, 0}, {in, in_offset}}, 3,
               &width, sizeof width, 1, 1, 1, 1024, 1, 1);
    } else {
        custom("muse_w4a8_quantize",
               (MetalBinding[]){
                   {forward->codes, 0}, {forward->sums, 0}, {forward->scales, 0}, {in, in_offset},
               },
               4, &width, sizeof width, tokens, 1, 1, 1024, 1, 1);
    }
    metal_barrier();
}

/* One token's product, on the codes w4a8_quantize left. */
static void w4a8_gemv(
    const MuseForward *forward, void *out, const TensorRef *weight, uint32_t n, uint32_t k) {
    const MuseW4A8Matrix matrix = {n, k};
    custom("muse_w4a8_gemv",
           (MetalBinding[]){
               {out, 0}, {forward->coded, 0}, {forward->coded_scale, 0},
               {forward->weights_buffer, weight->offset},
           },
           4, &matrix, sizeof matrix, (n + 3) / 4, 1, 1, 128, 1, 1);
}
#endif

/* Under W4A8 a linear layer multiplies the INT8 form of its input, taken here once for the projections
 * that share it. The other profiles multiply the input itself. */
static void quantize(const MuseForward *forward, void *in, uint32_t tokens, uint32_t width) {
#ifdef MUSE_W4A8
    w4a8_quantize(forward, in, 0, tokens, width);
#else
    (void)forward;
    (void)in;
    (void)tokens;
    (void)width;
#endif
}

static void project(
    const MuseForward *forward, void *out, const void *in,
    const TensorRef *weight, uint32_t tokens, uint32_t n, uint32_t k) {
#ifdef MUSE_W4A8
    /* `in` was quantized. */
    (void)in;
    if (tokens == 1) {
        w4a8_gemv(forward, out, weight, n, k);
        return;
    }
    const MuseW4A8Matrix matrix = {n, k};
    const uint32_t chunks = n * (k / MUSE_W4A8_BLOCK) * 4;
    custom("muse_w4a8_repack",
           (MetalBinding[]){
               {forward->nibbles, 0}, {forward->factors, 0},
               {forward->weights_buffer, weight->offset},
           },
           3, &matrix, sizeof matrix, (chunks + 63) / 64, 1, 1, 64, 1, 1);
    metal_barrier();
    const MuseW4A8Product product = {tokens, n, k};
    custom("muse_w4a8_product",
           (MetalBinding[]){
               {out, 0}, {forward->codes, 0}, {forward->nibbles, 0}, {forward->factors, 0},
               {forward->sums, 0}, {forward->scales, 0},
           },
           6, &product, sizeof product,
           (tokens + MUSE_W4A8_TOKEN_TILE - 1) / MUSE_W4A8_TOKEN_TILE, n / MUSE_W4A8_OUTPUT_TILE, 1,
           MUSE_W4A8_THREADS, 1, 1);
    /* The next matrix takes the same scratch. */
    metal_barrier();
#else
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
#endif
}

void muse_lm_head(
    MuseForward *forward, void *logits, uint32_t row) {
#ifdef MUSE_W4A8
    w4a8_quantize(
        forward, muse_norm(forward), (uint64_t)row * MUSE_HIDDEN * sizeof(uint16_t), 1, MUSE_HIDDEN);
    w4a8_gemv(forward, logits, &forward->weights->lm_head, MUSE_VOCAB, MUSE_HIDDEN);
#else
    q4_decode_gemv(
        forward, logits, muse_norm(forward),
        (uint64_t)row * MUSE_HIDDEN * sizeof(uint16_t),
        &forward->weights->lm_head, MUSE_VOCAB, MUSE_HIDDEN);
#endif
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
    quantize(forward, forward->norm, tokens, MUSE_HIDDEN);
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
        const int tensor = forward->tensor_flash && !packed;
        custom(
            tensor ? "muse_attention_flash_tensor" : packed ? "muse_kivi_flash" : kernel,
            (MetalBinding[]){
                {forward->attn_out, 0}, {forward->q, 0},
                keys, values,
                {forward->gate, 0},
                {forward->k, 0}, {forward->v_raw, 0},
            },
            7, &attention, sizeof attention,
            tensor ? (tokens + MUSE_FLASH_TENSOR_QUERIES - 1) / MUSE_FLASH_TENSOR_QUERIES : (tokens + 31) / 32,
            MUSE_HEADS, 1, tensor ? MUSE_FLASH_TENSOR_THREADS : 128, 1, 1);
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
    quantize(forward, forward->attn_out, tokens, MUSE_Q_WIDTH);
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
        quantize(forward, forward->norm, tokens, MUSE_HIDDEN);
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
        quantize(forward, forward->inter, tokens, MUSE_MLP);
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
