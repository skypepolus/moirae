#include "qwen3_5_forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "metal_bridge.h"
#include "moirae_memory.h"
#include "qwen3_5_config.h"
#include "qwen_model_config.h"
#ifdef Q35_KIVI
#include "qwen3_5_kivi.h"
_Static_assert(Q35_HEAD_DIM == 256 && Q35_HEADS / Q35_KV_HEADS == 6, "Qwen KIVI attention uses 6 x 256 heads");
#endif

/* Mirrors the parameter structs of engines/qwen3.5/kernels/qwen3_5.metal. */
typedef struct { uint32_t channels, taps, tokens; } ConvParams;
typedef struct { uint32_t k_heads, v_heads, k_dim, v_dim, tokens; float eps; } DeltaParams;
typedef struct {
    uint32_t heads, kv_heads, head_dim, rotary, first_position, tokens, h_limit, w_limit;
    float eps, theta, yarn_factor, yarn_low, yarn_high, yarn_mscale;
} AttnPrepParams;
typedef struct { uint32_t heads, kv_heads, head_dim, first_position, tokens; } AttnParams;
typedef struct { uint32_t heads, kv_heads, head_dim, first_position, tokens, splits, chunk; } SplitParams;
typedef struct { uint32_t k, n, tokens; } DenseParams;
typedef struct { uint32_t dim; float eps; } NormParams;
_Static_assert(Q35_HIDDEN <= 8192, "q35_add_norm keeps at most 8 values a thread in registers");
typedef struct { uint32_t width, rows, dst_row; } CopyParams;

struct Q35Forward {
    const Q35Weights *w;
    void *weights, *kv;
    uint32_t context;
    /* FP16 activations, a row per token. */
    void *hidden, *norm, *mix, *down, *gate_mlp, *up_mlp, *inter;
    void *qkv, *z, *alpha, *beta, *delta_out;  /* Gated DeltaNet */
    void *delta_raw;                           /* FP32 [token][value total]: the recurrence's output, normalized later */
    void *q_raw, *gate, *k_raw, *v_raw, *q, *attn_out;  /* full attention */
    void *conv_out;                            /* FP32 [token][conv channels] */
    void *positions;                           /* int32 [token][time, row, column]: the rotary positions */
    void *partials;                            /* FP32 split-K attention results, see gated_attention */
    /* Recurrent state, per Gated DeltaNet layer. */
    void *conv_state;                          /* FP32 [layer][channel][taps - 1] */
    void *delta_state;                         /* FP32 [layer][v heads][v dim][k dim] */
#ifdef Q35_KIVI
    /* The dense copy that q35_attention_flash_tensor reads, a layer's history and the chunk's rows: FP16
     * [context][kv width] keys, then as many values, in a file-backed shared mapping. dense_k and dense_v
     * are Metal buffers over the first dense_rows positions of the two. dense_map is NULL where that
     * kernel cannot be used. */
    void *dense_map, *dense_k, *dense_v;
    size_t dense_plane;
    uint32_t dense_rows;
#endif
};

#define HALF 2u
#define ROWS Q35_MAX_TOKENS
/* A few tokens (decoding) are attended in key ranges of their own: q35_attention_split. */
#define SPLIT_MAX_TOKENS 8
#define SPLIT_MAX_RANGES 128
#define SPLIT_KIVI_DECODE_RANGES 64
#define SPLIT_KIVI_DECODE_RANGES_MAX 256
#define SPLIT_FEW_RANGES 16u /* while a range is shorter than a tile */
#define SPLIT_MIN_RANGE 16u
#define SPLIT_TILE 256u      /* the positions a threadgroup of the kernel takes at a time */
_Static_assert(SPLIT_MAX_RANGES <= 256 && Q35_HEAD_DIM <= 256,
               "q35_attention_merge gives a thread of its 256 to a range and q35_attention_split one to a dimension");
/* Threadgroups a head takes in q35_attention_flash_<head size> (the DSPLIT of its instance in the kernel file). */
#define FLASH_DSPLIT (Q35_HEAD_DIM == 256 ? 2u : 1u)
_Static_assert(SPLIT_KIVI_DECODE_RANGES_MAX <= 256 &&
               SPLIT_KIVI_DECODE_RANGES_MAX <= SPLIT_MAX_TOKENS * SPLIT_MAX_RANGES,
               "single-token KIVI splits must fit the merge and existing partials buffer");
#define CONV_STATE_BYTES ((size_t)Q35_CONV_CHANNELS * (Q35_CONV_TAPS - 1) * 4)
#define DELTA_STATE_BYTES ((size_t)Q35_V_HEADS * Q35_V_DIM * Q35_K_DIM * 4)

size_t q35_kv_bytes(uint32_t context) {
#ifdef Q35_KIVI
    return Q35_ATTENTION_LAYERS * 2 * q35_kivi_plane_bytes(context);
#else
    return (size_t)Q35_ATTENTION_LAYERS * 2 * context * Q35_KV_WIDTH * HALF;
#endif
}

static void *activation(size_t values_per_row, size_t width) {
    return metal_allocate_buffer(values_per_row * ROWS * width);
}

static void custom(const char *kernel, const MetalBinding *bindings, uint32_t count, const void *params,
                   uint32_t size, uint32_t gx, uint32_t gy, uint32_t tx);

#ifdef Q35_KIVI
/* q35_attention_flash_tensor: eight SIMD groups take 32 queries of a head, and a thread owns 32 elements of
 * the 32 x 256 P V product. */
#define FLASH_TENSOR_QUERIES 32u
#define FLASH_TENSOR_THREADS 256u
#define FLASH_TENSOR_OWNED (FLASH_TENSOR_QUERIES * Q35_HEAD_DIM / FLASH_TENSOR_THREADS)

/* Whether batches can take q35_attention_flash_tensor: the library has it (Metal 4) and every thread owns
 * its P V elements in runs of four that share a query, which together cover a block once.
 * MOIRAE_QWEN_KIVI_FLASH=simd keeps q35_kivi_flash. */
static int tensor_flash_supported(void) {
    const char *setting = getenv("MOIRAE_QWEN_KIVI_FLASH");
    if (setting && *setting && strcmp(setting, "simd") && strcmp(setting, "tensor")) {
        fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_KIVI_FLASH; expected simd or tensor.\n");
        exit(1);
    }
    if ((setting && !strcmp(setting, "simd")) || !metal_prepare_kernel("q35_attention_flash_tensor") ||
        !metal_prepare_kernel("q35_attention_flash_tensor_layout") || !metal_prepare_kernel("q35_kivi_expand")) {
        return 0;
    }
    void *layout = metal_allocate_buffer(FLASH_TENSOR_THREADS * FLASH_TENSOR_OWNED * sizeof(uint32_t));
    if (!layout) return 0;
    custom("q35_attention_flash_tensor_layout", (MetalBinding[]){{layout, 0}}, 1, NULL, 0, 1, 1,
           FLASH_TENSOR_THREADS);
    metal_commit_and_wait();
    const uint32_t *owned = metal_buffer_contents(layout);
    uint8_t seen[FLASH_TENSOR_QUERIES][Q35_HEAD_DIM] = {{0}};
    int supported = 1;
    for (uint32_t i = 0; i < FLASH_TENSOR_THREADS * FLASH_TENSOR_OWNED; i++) {
        const uint32_t query = owned[i] >> 16, channel = owned[i] & 0xffff;
        if (query >= FLASH_TENSOR_QUERIES || channel >= Q35_HEAD_DIM || seen[query][channel]++ ||
            query != owned[i - i % 4] >> 16) {
            supported = 0;
            break;
        }
    }
    metal_release_buffer(layout);
    return supported;
}

/* shared/shm_utils.c */
int prepare_temp_kv_cache_path(uint64_t session_id, char *path, size_t path_size);
void *create_temp_kv_cache(const char *path, size_t size, int *created);

/* Maps the dense copy for `context` positions: a sparse file in the backends' scratch directory, without a
 * name once it is mapped, so that nothing is left behind. A page is zero-filled when Metal first wires it. */
static void dense_map(Q35Forward *f, uint32_t context) {
    const size_t plane = moirae_page_round((size_t)context * Q35_KV_WIDTH * HALF);
    char path[4096];
    int created = 0;
    if (prepare_temp_kv_cache_path(0, path, sizeof path) != 0) return;
    void *map = create_temp_kv_cache(path, 2 * plane, &created);
    if (created) unlink(path);
    if (!map) return;
    f->dense_map = map;
    f->dense_plane = plane;
}

/* Metal wires a buffer whole, so the dense copy is bound as far as prompts have reached, DENSE_STEP
 * positions (64 MiB a plane) at a time. Called before a pass encodes anything. Where the binding fails the
 * copy is given up, and batches go back to q35_kivi_flash. */
#define DENSE_STEP 32768u
static void dense_cover(Q35Forward *f, uint32_t rows) {
    if (rows <= f->dense_rows) return;
    uint32_t cover = (rows + DENSE_STEP - 1) / DENSE_STEP * DENSE_STEP;
    if (cover > f->context) cover = f->context;
    const size_t bytes = moirae_page_round((size_t)cover * Q35_KV_WIDTH * HALF);
    metal_commit_and_wait();  /* earlier passes may still read the shorter buffers */
    metal_unbind_buffer(f->dense_k);
    metal_unbind_buffer(f->dense_v);
    f->dense_k = metal_bind_buffer_no_copy(f->dense_map, bytes);
    f->dense_v = metal_bind_buffer_no_copy((uint8_t *)f->dense_map + f->dense_plane, bytes);
    f->dense_rows = cover;
    if (f->dense_k && f->dense_v) return;
    fprintf(stderr, "[Backend] Cannot bind %u positions of dense K/V; prefill attention reads the packed cache.\n",
            cover);
    q35_release_mapped(f);
}
#endif

Q35Forward *q35_create(const Q35Weights *weights, void *weights_buffer, void *kv_buffer, uint32_t context) {
    Q35Forward *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->w = weights;
    f->weights = weights_buffer;
    f->kv = kv_buffer;
    f->context = context;
    f->hidden = activation(Q35_HIDDEN, HALF);
    f->norm = activation(Q35_HIDDEN, HALF);
    f->mix = activation(Q35_HIDDEN, HALF);
    f->down = activation(Q35_HIDDEN, HALF);
    f->gate_mlp = activation(Q35_MLP, HALF);
    f->up_mlp = activation(Q35_MLP, HALF);
    f->inter = activation(Q35_MLP, HALF);
    f->qkv = activation(Q35_CONV_CHANNELS, HALF);
    f->z = activation(Q35_VALUE_TOTAL, HALF);
    f->alpha = activation(Q35_V_HEADS, HALF);
    f->beta = activation(Q35_V_HEADS, HALF);
    f->delta_out = activation(Q35_VALUE_TOTAL, HALF);
    f->delta_raw = activation(Q35_VALUE_TOTAL, 4);
    f->q_raw = activation(Q35_Q_WIDTH, HALF);
    f->gate = activation(Q35_Q_WIDTH, HALF);
    f->k_raw = activation(Q35_KV_WIDTH, HALF);
    f->v_raw = activation(Q35_KV_WIDTH, HALF);
    f->q = activation(Q35_Q_WIDTH, HALF);
    f->attn_out = activation(Q35_Q_WIDTH, HALF);
    f->conv_out = activation(Q35_CONV_CHANNELS, 4);
    f->positions = activation(3, 4);
    f->partials = metal_allocate_buffer((size_t)SPLIT_MAX_TOKENS * Q35_HEADS * SPLIT_MAX_RANGES * (Q35_HEAD_DIM + 2) * 4);
    f->conv_state = metal_allocate_buffer(CONV_STATE_BYTES * Q35_DELTA_LAYERS);
    f->delta_state = metal_allocate_buffer(DELTA_STATE_BYTES * Q35_DELTA_LAYERS);
    void *all[] = {f->hidden, f->norm, f->mix, f->down, f->gate_mlp, f->up_mlp, f->inter, f->qkv, f->z, f->alpha,
                   f->beta, f->delta_out, f->delta_raw, f->q_raw, f->gate, f->k_raw, f->v_raw, f->q, f->attn_out,
                   f->conv_out,
                   f->positions, f->partials, f->conv_state, f->delta_state};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        if (!all[i]) {
            fprintf(stderr, "[Backend] Failed to allocate Metal activation or state buffers.\n");
            free(f);
            return NULL;
        }
    }
#ifdef Q35_KIVI
    if (tensor_flash_supported()) dense_map(f, context);
#endif
    q35_reset(f);
    return f;
}

size_t q35_mapped_bytes(const Q35Forward *f) {
#ifdef Q35_KIVI
    return f->dense_map ? 2 * f->dense_plane : 0;
#else
    (void)f;
    return 0;
#endif
}

void q35_release_mapped(Q35Forward *f) {
#ifdef Q35_KIVI
    if (!f->dense_map) return;
    metal_commit_and_wait();
    metal_unbind_buffer(f->dense_k);
    metal_unbind_buffer(f->dense_v);
    munmap(f->dense_map, 2 * f->dense_plane);
    f->dense_map = f->dense_k = f->dense_v = NULL;
    f->dense_rows = 0;
#else
    (void)f;
#endif
}

void *q35_hidden(const Q35Forward *f) { return f->hidden; }
void *q35_norm(const Q35Forward *f) { return f->norm; }

void q35_reset(Q35Forward *f) {
    metal_commit_and_wait();
    memset(metal_buffer_contents(f->conv_state), 0, CONV_STATE_BYTES * Q35_DELTA_LAYERS);
    memset(metal_buffer_contents(f->delta_state), 0, DELTA_STATE_BYTES * Q35_DELTA_LAYERS);
}

size_t q35_conv_state_bytes(void) { return CONV_STATE_BYTES * Q35_DELTA_LAYERS; }
size_t q35_delta_state_bytes(void) { return DELTA_STATE_BYTES * Q35_DELTA_LAYERS; }
void *q35_conv_state(const Q35Forward *f) { return metal_buffer_contents(f->conv_state); }
void *q35_delta_state(const Q35Forward *f) { return metal_buffer_contents(f->delta_state); }

void q35_copy_rows(Q35Forward *f, void *source, uint64_t source_offset, uint32_t dst_row, uint32_t rows) {
    CopyParams p = {Q35_HIDDEN, rows, dst_row};
    const uint32_t groups[3] = {(Q35_HIDDEN + 255) / 256, rows, 1}, threads[3] = {256, 1, 1};
    metal_dispatch_custom("q35_copy_rows", (MetalBinding[]){{f->hidden, 0}, {source, source_offset}}, 2, &p, sizeof p, groups,
                          threads);
}

/* out = in * W^T for `tokens` rows: a GEMV for one token, a batched GEMM for more. */
static void project(const Q35Forward *f, void *out, void *in, const TensorRef *weight, uint32_t tokens, uint32_t n,
                    uint32_t k) {
    if (tokens == 1) {
        metal_dispatch_gemv_offset(out, in, 0, f->weights, weight->offset, k, n, 0, 0, weight->ggml_type);
    } else {
        metal_dispatch_gemm_batched(out, in, f->weights, weight->offset, tokens, n, k, 0, 0, weight->ggml_type);
    }
}

static void rms_norm(const Q35Forward *f, void *out, void *in, const TensorRef *weight, uint32_t tokens) {
    if (tokens == 1) {
        metal_dispatch_rmsnorm(out, in, f->weights, weight->offset, MOIRAE_RMS_NORM_EPS, Q35_HIDDEN);
    } else {
        metal_dispatch_rmsnorm_batched(out, in, f->weights, weight->offset, MOIRAE_RMS_NORM_EPS, Q35_HIDDEN, tokens);
    }
}

/* hidden += in; out = rmsnorm(hidden) * weight. */
static void add_and_norm(const Q35Forward *f, void *in, const TensorRef *weight, uint32_t tokens) {
    if (tokens == 1) {
        NormParams p = {Q35_HIDDEN, MOIRAE_RMS_NORM_EPS};
        const uint32_t groups[3] = {1, 1, 1}, threads[3] = {1024, 1, 1};
        metal_dispatch_custom("q35_add_norm",
                              (MetalBinding[]){{f->hidden, 0}, {f->norm, 0}, {in, 0}, {f->weights, weight->offset}}, 4,
                              &p, sizeof p, groups, threads);
    } else {
        metal_dispatch_fused_residual_rmsnorm_batched(f->hidden, f->norm, in, f->weights, weight->offset,
                                                      MOIRAE_RMS_NORM_EPS, Q35_HIDDEN, tokens);
    }
}

#ifdef Q35_KIVI
static uint32_t q35_kivi_decode_ranges(void) {
    static uint32_t resolved = 0;
    if (resolved) return resolved;
    const char *setting = getenv("MOIRAE_QWEN_KIVI_SPLIT_RANGES");
    if (!setting || !*setting) {
        resolved = SPLIT_KIVI_DECODE_RANGES;
        return resolved;
    }
    char *end = NULL;
    unsigned long parsed = strtoul(setting, &end, 10);
    if (*end || parsed < 1 || parsed > SPLIT_KIVI_DECODE_RANGES_MAX) {
        fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_KIVI_SPLIT_RANGES; expected 1-%u.\n",
                (unsigned)SPLIT_KIVI_DECODE_RANGES_MAX);
        exit(1);
    }
    resolved = (uint32_t)parsed;
    return resolved;
}

#endif

static void custom(const char *kernel, const MetalBinding *bindings, uint32_t count, const void *params,
                   uint32_t size, uint32_t gx, uint32_t gy, uint32_t tx) {
    const uint32_t groups[3] = {gx, gy, 1}, threads[3] = {tx, 1, 1};
    metal_dispatch_custom(kernel, bindings, count, params, size, groups, threads);
}

static void gated_delta_net(Q35Forward *f, uint32_t layer, uint32_t tokens) {
    const Q35Layer *w = &f->w->layers[layer];
    const uint32_t slot = Q35_DELTA_SLOT(layer);
    project(f, f->qkv, f->norm, &w->qkv, tokens, Q35_CONV_CHANNELS, Q35_HIDDEN);
    project(f, f->z, f->norm, &w->z, tokens, Q35_VALUE_TOTAL, Q35_HIDDEN);
    /* The decay and update-strength projections are FP16 in every precision. */
    DenseParams dense = {Q35_HIDDEN, Q35_V_HEADS, tokens};
    if (tokens == 1) {
        /* Both at once, a product spread over ten SIMD groups: see q35_dense_pair_f16. A batch gains nothing by it. */
        const uint32_t groups[3] = {Q35_V_HEADS, 1, 2}, threads[3] = {320, 1, 1};
        metal_dispatch_custom("q35_dense_pair_f16",
                              (MetalBinding[]){{f->alpha, 0}, {f->beta, 0}, {f->norm, 0}, {f->weights, w->alpha.offset},
                                               {f->weights, w->beta.offset}},
                              5, &dense, sizeof dense, groups, threads);
    } else {
        custom("q35_dense_f16", (MetalBinding[]){{f->alpha, 0}, {f->norm, 0}, {f->weights, w->alpha.offset}}, 3, &dense,
               sizeof dense, Q35_V_HEADS, tokens, 32);
        custom("q35_dense_f16", (MetalBinding[]){{f->beta, 0}, {f->norm, 0}, {f->weights, w->beta.offset}}, 3, &dense,
               sizeof dense, Q35_V_HEADS, tokens, 32);
    }
    metal_barrier();

    ConvParams conv = {Q35_CONV_CHANNELS, Q35_CONV_TAPS, tokens};
    custom("q35_conv_silu",
           (MetalBinding[]){{f->conv_out, 0}, {f->qkv, 0}, {f->conv_state, (uint64_t)slot * CONV_STATE_BYTES},
                            {f->weights, w->conv.offset}},
           4, &conv, sizeof conv, (Q35_CONV_CHANNELS + 255) / 256, 1, 256);
    metal_barrier();

    DeltaParams delta = {Q35_K_HEADS, Q35_V_HEADS, Q35_K_DIM, Q35_V_DIM, tokens, MOIRAE_RMS_NORM_EPS};
    /* q and k are normalized for every token at once, the recurrence runs with its state in registers, and the
     * gated RMSNorm of its result is again one threadgroup for every token and head. */
    custom("q35_delta_normalize", (MetalBinding[]){{f->conv_out, 0}}, 1, &delta, sizeof delta, tokens, Q35_K_HEADS,
           (Q35_K_DIM + 31) / 32 * 32);
    metal_barrier();
    char scan[40];
    snprintf(scan, sizeof scan, "q35_delta_scan_%u", Q35_K_DIM / 8);
    custom(scan,
           (MetalBinding[]){{f->delta_raw, 0}, {f->delta_state, (uint64_t)slot * DELTA_STATE_BYTES}, {f->conv_out, 0},
                            {f->alpha, 0}, {f->beta, 0}, {f->weights, w->decay.offset},
                            {f->weights, w->dt_bias.offset}},
           7, &delta, sizeof delta, Q35_V_HEADS, 1, (2 * Q35_V_DIM + 31) / 32 * 32);
    metal_barrier();
    custom("q35_delta_output",
           (MetalBinding[]){{f->delta_out, 0}, {f->delta_raw, 0}, {f->z, 0}, {f->weights, w->norm.offset}}, 4, &delta,
           sizeof delta, tokens, Q35_V_HEADS, (Q35_V_DIM + 31) / 32 * 32);
    metal_barrier();
    project(f, f->mix, f->delta_out, &w->out, tokens, Q35_HIDDEN, Q35_VALUE_TOTAL);
}

static void gated_attention(Q35Forward *f, uint32_t layer, uint32_t tokens, uint32_t kv_start) {
    const Q35Layer *w = &f->w->layers[layer];
#ifdef Q35_KIVI
    const uint64_t slot_bytes = q35_kivi_plane_bytes(f->context);
#else
    const uint64_t slot_bytes = (uint64_t)f->context * Q35_KV_WIDTH * HALF;
#endif
    const uint64_t keys = (uint64_t)Q35_ATTENTION_SLOT(layer) * 2 * slot_bytes, values = keys + slot_bytes;
    project(f, f->q_raw, f->norm, &w->q, tokens, Q35_Q_WIDTH, Q35_HIDDEN);
    project(f, f->gate, f->norm, &w->gate, tokens, Q35_Q_WIDTH, Q35_HIDDEN);
    project(f, f->k_raw, f->norm, &w->k, tokens, Q35_KV_WIDTH, Q35_HIDDEN);
    project(f, f->v_raw, f->norm, &w->v, tokens, Q35_KV_WIDTH, Q35_HIDDEN);
    metal_barrier();

    AttnPrepParams prep = {
        Q35_HEADS, Q35_KV_HEADS, Q35_HEAD_DIM, Q35_ROTARY, kv_start, tokens,
        Q35_MROPE_H_LIMIT, Q35_MROPE_W_LIMIT, MOIRAE_RMS_NORM_EPS, Q35_ROPE_THETA,
        Q35_ROPE_YARN ? Q35_YARN_FACTOR : 1.0f,
        Q35_YARN_LOW, Q35_YARN_HIGH, Q35_YARN_MSCALE
    };
#ifdef Q35_KIVI
    /* A batch's prepared rows go after the layer's history in the dense copy that the tensor kernel reads;
     * otherwise they stay in place. Either way the rotary positions come from the position buffer, so the
     * rows start at the binding. */
    const int dense = tokens > SPLIT_MAX_TOKENS && f->dense_k && kv_start + tokens <= f->dense_rows;
    const uint64_t chunk_rows = (uint64_t)kv_start * Q35_KV_WIDTH * HALF;
    prep.first_position = 0;
    const MetalBinding prepared_keys = dense ? (MetalBinding){f->dense_k, chunk_rows} : (MetalBinding){f->k_raw, 0};
    const MetalBinding prepared_values = dense ? (MetalBinding){f->dense_v, chunk_rows}
                                               : (MetalBinding){f->v_raw, 0};
#else
    const MetalBinding prepared_keys = {f->kv, keys}, prepared_values = {f->kv, values};
#endif
    custom("q35_attn_prep",
           (MetalBinding[]){{f->q, 0}, {f->q_raw, 0}, {f->k_raw, 0}, {f->v_raw, 0}, prepared_keys, prepared_values,
                            {f->weights, w->q_norm.offset}, {f->weights, w->k_norm.offset}, {f->positions, 0}},
           9, &prep, sizeof prep, tokens, Q35_HEADS + 2 * Q35_KV_HEADS, 32);
    metal_barrier();

    const uint32_t length = kv_start + tokens;
    if (tokens <= SPLIT_MAX_TOKENS) {
        /* SPLIT_FEW_RANGES ranges while they are shorter than a tile (at 1.6K and 6K positions 64 or 128 ranges
         * cost 0.3 to 0.5 ms a token more than 16 to 24), then ranges of whole tiles, with as few tiles each
         * as the partials budget allows. */
        uint32_t ranges = SPLIT_MAX_RANGES;
#ifdef Q35_KIVI
        if (tokens == 1) ranges = q35_kivi_decode_ranges();
#endif
        uint32_t chunk = ((length + SPLIT_FEW_RANGES - 1) / SPLIT_FEW_RANGES + 7) / 8 * 8;
        if (chunk < SPLIT_MIN_RANGE) chunk = SPLIT_MIN_RANGE;
        if (chunk > SPLIT_TILE) {
            const uint32_t most = SPLIT_TILE * ranges;
            chunk = SPLIT_TILE * ((length + most - 1) / most);
        }
        SplitParams split = {Q35_HEADS, Q35_KV_HEADS, Q35_HEAD_DIM, kv_start, tokens, (length + chunk - 1) / chunk,
                             chunk};
        const uint32_t groups[3] = {split.splits, Q35_KV_HEADS, tokens}, threads[3] = {256, 1, 1};
#ifdef Q35_KIVI
        metal_dispatch_custom("q35_kivi_split",
                              (MetalBinding[]){{f->partials, 0}, {f->q, 0}, {f->kv, keys}, {f->kv, values},
                                               prepared_keys, prepared_values},
                              6, &split, sizeof split, groups, threads);
#else
        char name[48];
        snprintf(name, sizeof name, "q35_attention_split_%u_%u", Q35_HEADS / Q35_KV_HEADS, Q35_HEAD_DIM / 32);
        metal_dispatch_custom(name, (MetalBinding[]){{f->partials, 0}, {f->q, 0}, {f->kv, keys}, {f->kv, values}}, 4,
                              &split, sizeof split, groups, threads);
#endif
        metal_barrier();
        custom("q35_attention_merge", (MetalBinding[]){{f->attn_out, 0}, {f->partials, 0}, {f->gate, 0}}, 3, &split,
               sizeof split, tokens, Q35_HEADS, 256);
    } else {
        /* A batch (prefill): 32 queries of a head to a threadgroup of four SIMD groups, on the matrix units. */
        AttnParams attention = {Q35_HEADS, Q35_KV_HEADS, Q35_HEAD_DIM, kv_start, tokens};
#ifdef Q35_KIVI
        if (dense) {
            /* The packed history becomes FP16 once a layer and chunk, not in every tile of every head. */
            if (kv_start) {
                const uint32_t history[] = {Q35_KV_HEADS, Q35_HEAD_DIM, kv_start, 0};
                custom("q35_kivi_expand",
                       (MetalBinding[]){{f->dense_k, 0}, {f->dense_v, 0}, {f->kv, keys}, {f->kv, values}}, 4,
                       history, sizeof history, kv_start, 1, Q35_KV_WIDTH / 4);
                metal_barrier();
            }
            const uint32_t groups[3] = {(tokens + FLASH_TENSOR_QUERIES - 1) / FLASH_TENSOR_QUERIES, Q35_HEADS, 1};
            const uint32_t threads[3] = {FLASH_TENSOR_THREADS, 1, 1};
            metal_dispatch_custom("q35_attention_flash_tensor",
                                  (MetalBinding[]){{f->attn_out, 0}, {f->q, 0}, {f->dense_k, 0}, {f->dense_v, 0},
                                                   {f->gate, 0}},
                                  5, &attention, sizeof attention, groups, threads);
        } else {
            const uint32_t groups[3] = {(tokens + 31) / 32, Q35_HEADS * FLASH_DSPLIT, 1}, threads[3] = {128, 1, 1};
            metal_dispatch_custom("q35_kivi_flash",
                                  (MetalBinding[]){{f->attn_out, 0}, {f->q, 0}, {f->kv, keys}, {f->kv, values},
                                                   {f->gate, 0}, prepared_keys, prepared_values},
                                  7, &attention, sizeof attention, groups, threads);
        }
#else
        char name[48];
        snprintf(name, sizeof name, "q35_attention_flash_%u", Q35_HEAD_DIM);
        const uint32_t groups[3] = {(tokens + 31) / 32, Q35_HEADS * FLASH_DSPLIT, 1}, threads[3] = {128, 1, 1};
        metal_dispatch_custom(name,
                              (MetalBinding[]){{f->attn_out, 0}, {f->q, 0}, {f->kv, keys}, {f->kv, values}, {f->gate, 0}},
                              5, &attention, sizeof attention, groups, threads);
#endif
    }
    metal_barrier();
#ifdef Q35_KIVI
    const uint32_t completed = length / KIVI_GROUP - kv_start / KIVI_GROUP;
    const uint32_t append[] = {Q35_KV_HEADS, Q35_HEAD_DIM, kv_start, tokens};
    if (completed) {
        custom("q35_kivi_pack_keys", (MetalBinding[]){{f->kv, keys}, prepared_keys},
               2, append, sizeof append, Q35_KV_WIDTH, completed, 32);
        metal_barrier();
    }
    custom("q35_kivi_append",
           (MetalBinding[]){{f->kv, keys}, {f->kv, values}, prepared_keys, prepared_values},
           4, append, sizeof append, tokens, Q35_KV_WIDTH / KIVI_GROUP, 32);
    metal_barrier();
#endif
    project(f, f->mix, f->attn_out, &w->output, tokens, Q35_HIDDEN, Q35_Q_WIDTH);
}

int q35_forward_with_progress(Q35Forward *f, uint32_t tokens, uint32_t kv_start,
                              const int32_t *positions, int (*completed)(void *, uint32_t), void *context) {
#ifdef Q35_KIVI
    if (tokens > SPLIT_MAX_TOKENS && f->dense_map) dense_cover(f, kv_start + tokens);
#endif
    memcpy(metal_buffer_contents(f->positions), positions, (size_t)tokens * 3 * sizeof *positions);
    rms_norm(f, f->norm, f->hidden, &f->w->layers[0].attn_norm, tokens);
    metal_barrier();
    for (uint32_t l = 0; l < Q35_LAYERS; l++) {
        const Q35Layer *w = &f->w->layers[l];
        if (Q35_IS_ATTENTION(l)) gated_attention(f, l, tokens, kv_start);
        else gated_delta_net(f, l, tokens);
        metal_barrier();
        add_and_norm(f, f->mix, &w->ffn_norm, tokens);
        metal_barrier();
        project(f, f->gate_mlp, f->norm, &w->ffn_gate, tokens, Q35_MLP, Q35_HIDDEN);
        project(f, f->up_mlp, f->norm, &w->ffn_up, tokens, Q35_MLP, Q35_HIDDEN);
        metal_barrier();
        metal_dispatch_swiglu(f->inter, f->gate_mlp, f->up_mlp, tokens * Q35_MLP);
        metal_barrier();
        project(f, f->down, f->inter, &w->ffn_down, tokens, Q35_HIDDEN, Q35_MLP);
        metal_barrier();
        const TensorRef *next = l + 1 < Q35_LAYERS ? &f->w->layers[l + 1].attn_norm : &f->w->output_norm;
        add_and_norm(f, f->down, next, tokens);
        metal_barrier();
        if (completed && l + 1 < Q35_LAYERS) {
            metal_commit_and_wait();
            if (completed(context, l + 1)) return -1;
        }
    }
    return 0;
}

void q35_forward(Q35Forward *f, uint32_t tokens, uint32_t kv_start, const int32_t *positions) {
    q35_forward_with_progress(f, tokens, kv_start, positions, NULL, NULL);
}
