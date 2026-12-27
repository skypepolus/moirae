#include "qwen3_5_vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "shm_ipc_protocol.h"

void *map_readonly_aot_file(const char *path, size_t *size);

/* Mirrors the parameter structs of engines/qwen3.5/kernels/qwen3_5_vision.metal. */
typedef struct { uint32_t tokens, features, k, mode; } GemmParams;
typedef struct { uint32_t rows, width; float eps; } NormParams;
typedef struct { uint32_t tokens, heads, head_dim; } RopeParams;
typedef struct { uint32_t tokens, heads, frame_tokens; float scale; } AttentionParams;

enum { GEMM_HALF = 0, GEMM_GELU_TANH = 1, GEMM_GELU_ERF = 2, GEMM_RESIDUAL = 3, GEMM_EMBED = 4 };
enum { GGML_F32 = 0, GGML_F16 = 1 };
#define PAGE 16384u
#define LAYER_NORM_EPS 1e-6f

typedef struct {
    uint64_t ln1_w, ln1_b, ln2_w, ln2_b, qkv_w, qkv_b, out_w, out_b, up_w, up_b, down_w, down_b;
} Block;

struct Q35Vision {
    Q35VisionConfig config;
    void *map, *weights;
    size_t map_size;
    uint32_t depth, hidden, intermediate, head_dim, out_hidden, patch_values, merged, max_patches;
    uint64_t patch_w, patch_b, pos_w, merger_norm_w, merger_norm_b, fc1_w, fc1_b, fc2_w, fc2_b;
    Block *blocks;
    /* Activations, sized for max_patches. */
    void *patches, *x, *norm, *qkv, *attn, *mid, *cos_table, *sin_table, *taps, *tap_weights, *merged_mid, *features;
};

typedef struct {
    const AOTTensorEntry *entries;
    uint32_t count;
    size_t file_size;
} Table;

static const AOTTensorEntry *find(const Table *t, const char *name) {
    for (uint32_t i = 0; i < t->count; i++)
        if (!strncmp(t->entries[i].name, name, sizeof t->entries[i].name)) return &t->entries[i];
    return NULL;
}

/* The offset of a named tensor of the given type and number of values, or UINT64_MAX with a message. */
static uint64_t tensor(const Table *t, const char *name, int type, uint64_t values) {
    const AOTTensorEntry *e = find(t, name);
    const uint64_t width = type == GGML_F32 ? 4 : 2;
    if (!e || e->ggml_type != (uint32_t)type || e->size_bytes != values * width || e->offset % PAGE ||
        e->offset + e->size_bytes > t->file_size) {
        fprintf(stderr, "[Vision] Fatal: tensor %s is missing or is not %llu %s values.\n", name,
                (unsigned long long)values, type == GGML_F32 ? "FP32" : "FP16");
        return UINT64_MAX;
    }
    return e->offset;
}

#define NEED(target, ...) \
    do { if (((target) = tensor(__VA_ARGS__)) == UINT64_MAX) goto fail; } while (0)

Q35Vision *q35v_create(const char *aot_path, const Q35VisionConfig *config, uint32_t max_patches) {
    Q35Vision *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    v->config = *config;
    v->max_patches = max_patches;
    v->map = map_readonly_aot_file(aot_path, &v->map_size);
    if (!v->map) {
        fprintf(stderr, "[Vision] Cannot map %s.\n", aot_path);
        goto fail;
    }
    const AOTWeightHeader *header = v->map;
    if (strncmp(header->magic, "AOTW", 4) || header->total_size > v->map_size) {
        fprintf(stderr, "[Vision] %s is not a Moirae AOT weights file.\n", aot_path);
        goto fail;
    }
    Table table = {(const AOTTensorEntry *)((const uint8_t *)v->map + sizeof(AOTWeightHeader)), header->num_tensors,
                   v->map_size};

    /* The sizes come from the tensors: the block count, hidden width, MLP width, patch and output sizes. */
    const AOTTensorEntry *ln = find(&table, "v.blk.0.ln1.weight"), *up = find(&table, "v.blk.0.ffn_up.bias"),
                         *fc2 = find(&table, "v.merger.fc2.bias"), *patch = find(&table, "v.patch_embd.weight");
    if (!ln || !up || !fc2 || !patch) {
        fprintf(stderr, "[Vision] %s lacks the first block or the merger.\n", aot_path);
        goto fail;
    }
    v->hidden = (uint32_t)(ln->size_bytes / 4);
    v->intermediate = (uint32_t)(up->size_bytes / 4);
    v->out_hidden = (uint32_t)(fc2->size_bytes / 4);
    v->patch_values = (uint32_t)(patch->size_bytes / 2 / v->hidden);
    v->merged = v->hidden * config->merge * config->merge;
    for (v->depth = 0;; v->depth++) {
        char name[48];
        snprintf(name, sizeof name, "v.blk.%u.ln1.weight", v->depth);
        if (!find(&table, name)) break;
    }
    if (!config->heads || v->hidden % config->heads || (v->head_dim = v->hidden / config->heads) % 4 ||
        (v->head_dim != 72 && v->head_dim != 12) || v->patch_values != 3 * config->temporal * config->patch * config->patch ||
        v->hidden % 8 || v->intermediate % 8 || v->merged % 8 || v->patch_values % 8) {
        fprintf(stderr, "[Vision] The tower's sizes do not fit the configuration (head size %u).\n", v->head_dim);
        goto fail;
    }
    NEED(v->patch_w, &table, "v.patch_embd.weight", GGML_F16, (uint64_t)v->hidden * v->patch_values);
    NEED(v->patch_b, &table, "v.patch_embd.bias", GGML_F32, v->hidden);
    NEED(v->pos_w, &table, "v.pos_embd.weight", GGML_F16, (uint64_t)config->grid * config->grid * v->hidden);
    NEED(v->merger_norm_w, &table, "v.merger.norm.weight", GGML_F32, v->hidden);
    NEED(v->merger_norm_b, &table, "v.merger.norm.bias", GGML_F32, v->hidden);
    NEED(v->fc1_w, &table, "v.merger.fc1.weight", GGML_F16, (uint64_t)v->merged * v->merged);
    NEED(v->fc1_b, &table, "v.merger.fc1.bias", GGML_F32, v->merged);
    NEED(v->fc2_w, &table, "v.merger.fc2.weight", GGML_F16, (uint64_t)v->out_hidden * v->merged);
    NEED(v->fc2_b, &table, "v.merger.fc2.bias", GGML_F32, v->out_hidden);
    v->blocks = calloc(v->depth, sizeof *v->blocks);
    for (uint32_t b = 0; v->blocks && b < v->depth; b++) {
        char name[48];
        Block *k = &v->blocks[b];
#define BLOCK_TENSOR(field, suffix, type, values) \
        snprintf(name, sizeof name, "v.blk.%u." suffix, b); NEED(k->field, &table, name, type, values)
        BLOCK_TENSOR(ln1_w, "ln1.weight", GGML_F32, v->hidden);
        BLOCK_TENSOR(ln1_b, "ln1.bias", GGML_F32, v->hidden);
        BLOCK_TENSOR(ln2_w, "ln2.weight", GGML_F32, v->hidden);
        BLOCK_TENSOR(ln2_b, "ln2.bias", GGML_F32, v->hidden);
        BLOCK_TENSOR(qkv_w, "attn_qkv.weight", GGML_F16, (uint64_t)3 * v->hidden * v->hidden);
        BLOCK_TENSOR(qkv_b, "attn_qkv.bias", GGML_F32, (uint64_t)3 * v->hidden);
        BLOCK_TENSOR(out_w, "attn_out.weight", GGML_F16, (uint64_t)v->hidden * v->hidden);
        BLOCK_TENSOR(out_b, "attn_out.bias", GGML_F32, v->hidden);
        BLOCK_TENSOR(up_w, "ffn_up.weight", GGML_F16, (uint64_t)v->intermediate * v->hidden);
        BLOCK_TENSOR(up_b, "ffn_up.bias", GGML_F32, v->intermediate);
        BLOCK_TENSOR(down_w, "ffn_down.weight", GGML_F16, (uint64_t)v->hidden * v->intermediate);
        BLOCK_TENSOR(down_b, "ffn_down.bias", GGML_F32, v->hidden);
    }
    if (!v->blocks) goto fail;
    v->weights = metal_bind_buffer_no_copy(v->map, v->map_size);
    const size_t n = max_patches;
    v->patches = metal_allocate_buffer(n * v->patch_values * 2);
    v->x = metal_allocate_buffer(n * v->hidden * 4);
    v->norm = metal_allocate_buffer(n * v->hidden * 2);
    v->qkv = metal_allocate_buffer(n * 3 * v->hidden * 2);
    v->attn = metal_allocate_buffer(n * v->hidden * 2);
    v->mid = metal_allocate_buffer(n * v->intermediate * 2);
    v->cos_table = metal_allocate_buffer(n * v->head_dim * 4);
    v->sin_table = metal_allocate_buffer(n * v->head_dim * 4);
    v->taps = metal_allocate_buffer(n * 4 * 4);
    v->tap_weights = metal_allocate_buffer(n * 4 * 4);
    v->merged_mid = metal_allocate_buffer(n / (config->merge * config->merge) * v->merged * 2);
    v->features = metal_allocate_buffer(n / (config->merge * config->merge) * v->out_hidden * 2);
    if (!v->weights || !v->patches || !v->x || !v->norm || !v->qkv || !v->attn || !v->mid || !v->cos_table ||
        !v->sin_table || !v->taps || !v->tap_weights || !v->merged_mid || !v->features) {
        fprintf(stderr, "[Vision] Cannot allocate the buffers for %u patches.\n", max_patches);
        goto fail;
    }
    return v;
fail:
    free(v->blocks);
    free(v);
    return NULL;
}

uint32_t q35v_patch_values(const Q35Vision *v) { return v->patch_values; }
uint32_t q35v_out_hidden(const Q35Vision *v) { return v->out_hidden; }

/* ---- Tables the kernels read: rotary angles and the position table's taps ---------------------------- */

/* Row and column of the patch at `index` of a frame, the patches being in blocks of merge x merge. */
static void block_position(uint32_t index, uint32_t grid_w, uint32_t merge, uint32_t *row, uint32_t *col) {
    const uint32_t blocks_w = grid_w / merge, unit = merge * merge;
    *row = index / (unit * blocks_w) * merge + (index / merge) % merge;
    *col = (index / unit) % blocks_w * merge + index % merge;
}

static void fill_tables(Q35Vision *v, uint32_t frames, uint32_t grid_h, uint32_t grid_w) {
    float *cosines = metal_buffer_contents(v->cos_table), *sines = metal_buffer_contents(v->sin_table);
    int32_t *taps = metal_buffer_contents(v->taps);
    float *weights = metal_buffer_contents(v->tap_weights);
    const uint32_t per_frame = grid_h * grid_w, merge = v->config.merge, side = v->config.grid, head_dim = v->head_dim;
    const uint32_t spatial = head_dim / 2, pairs = spatial / 2;
    double inverse[64];
    for (uint32_t j = 0; j < pairs; j++) inverse[j] = 1.0 / pow(v->config.rope_theta, (double)(2 * j) / spatial);
    for (uint32_t i = 0; i < per_frame; i++) {
        uint32_t row, col;
        block_position(i, grid_w, merge, &row, &col);
        /* The angles: the row's frequencies, then the column's, and the same again for the second half. */
        for (uint32_t j = 0; j < pairs; j++) {
            const double a_row = row * inverse[j], a_col = col * inverse[j];
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t at = i * head_dim + half * spatial + j;
                cosines[at] = (float)cos(a_row);
                sines[at] = (float)sin(a_row);
                cosines[at + pairs] = (float)cos(a_col);
                sines[at + pairs] = (float)sin(a_col);
            }
        }
        /* Bilinear resampling of the side x side table to the grid, the corners aligned. */
        const double row_source = row * (double)(side - 1) / (grid_h > 1 ? grid_h - 1 : 1);
        const double col_source = col * (double)(side - 1) / (grid_w > 1 ? grid_w - 1 : 1);
        const uint32_t row_low = (uint32_t)floor(row_source), col_low = (uint32_t)floor(col_source);
        const uint32_t row_taps[2] = {row_low, row_low + 1 < side ? row_low + 1 : side - 1};
        const uint32_t col_taps[2] = {col_low, col_low + 1 < side ? col_low + 1 : side - 1};
        const float row_fraction = (float)(row_source - row_low), col_fraction = (float)(col_source - col_low);
        const float row_weights[2] = {1.0f - row_fraction, row_fraction}, col_weights[2] = {1.0f - col_fraction, col_fraction};
        for (uint32_t r = 0; r < 2; r++)
            for (uint32_t c = 0; c < 2; c++) {
                taps[i * 4 + r * 2 + c] = (int32_t)(row_taps[r] * side + col_taps[c]);
                weights[i * 4 + r * 2 + c] = row_weights[r] * col_weights[c];
            }
    }
    for (uint32_t f = 1; f < frames; f++) {
        memcpy(cosines + (size_t)f * per_frame * head_dim, cosines, (size_t)per_frame * head_dim * 4);
        memcpy(sines + (size_t)f * per_frame * head_dim, sines, (size_t)per_frame * head_dim * 4);
        memcpy(taps + (size_t)f * per_frame * 4, taps, (size_t)per_frame * 16);
        memcpy(weights + (size_t)f * per_frame * 4, weights, (size_t)per_frame * 16);
    }
}

/* ---- The pass --------------------------------------------------------------------------------------- */

static void run(const char *kernel, const MetalBinding *bindings, uint32_t count, const void *params, uint32_t size,
                uint32_t gx, uint32_t gy, uint32_t tx) {
    const uint32_t groups[3] = {gx, gy, 1}, threads[3] = {tx, 1, 1};
    metal_dispatch_custom(kernel, bindings, count, params, size, groups, threads);
}

/* out = a x W^T + bias, then the epilogue `mode`; a is [tokens][k], W [features][k] at `weight`. */
static void gemm(Q35Vision *v, uint32_t mode, void *a, uint64_t weight, uint64_t bias, void *out_half, void *out_float,
                 uint32_t tokens, uint32_t features, uint32_t k) {
    GemmParams p = {tokens, features, k, mode};
    const MetalBinding bindings[9] = {
        {a, 0}, {v->weights, weight}, {v->weights, bias}, {out_half ? out_half : v->norm, 0},
        {out_float ? out_float : v->x, 0}, {v->weights, v->pos_w}, {v->taps, 0}, {v->tap_weights, 0}};
    run("v_gemm", bindings, 8, &p, sizeof p, (features + 31) / 32, (tokens + 31) / 32, 128);
    metal_barrier();
}

static void layer_norm(Q35Vision *v, void *out, void *in, uint64_t weight, uint64_t bias, uint32_t rows) {
    NormParams p = {rows, v->hidden, LAYER_NORM_EPS};
    run("v_layernorm", (MetalBinding[]){{out, 0}, {in, 0}, {v->weights, weight}, {v->weights, bias}}, 4, &p, sizeof p,
        (rows + 3) / 4, 1, 128);
    metal_barrier();
}

int q35v_encode(Q35Vision *v, const uint16_t *patches, uint32_t frames, uint32_t grid_h, uint32_t grid_w,
                uint16_t *features) {
    const uint32_t merge = v->config.merge, per_frame = grid_h * grid_w, n = frames * per_frame;
    if (!frames || !grid_h || !grid_w || grid_h % merge || grid_w % merge || n > v->max_patches) {
        fprintf(stderr, "[Vision] A %ux%ux%u grid does not fit (at most %u patches).\n", frames, grid_h, grid_w,
                v->max_patches);
        return -1;
    }
    memcpy(metal_buffer_contents(v->patches), patches, (size_t)n * v->patch_values * 2);
    fill_tables(v, frames, grid_h, grid_w);

    gemm(v, GEMM_EMBED, v->patches, v->patch_w, v->patch_b, NULL, v->x, n, v->hidden, v->patch_values);
    for (uint32_t b = 0; b < v->depth; b++) {
        const Block *k = &v->blocks[b];
        layer_norm(v, v->norm, v->x, k->ln1_w, k->ln1_b, n);
        gemm(v, GEMM_HALF, v->norm, k->qkv_w, k->qkv_b, v->qkv, NULL, n, 3 * v->hidden, v->hidden);
        RopeParams rope = {n, v->config.heads, v->head_dim};
        const uint32_t pairs = n * v->config.heads * (v->head_dim / 2);
        run("v_rope", (MetalBinding[]){{v->qkv, 0}, {v->cos_table, 0}, {v->sin_table, 0}}, 3, &rope, sizeof rope,
            (pairs + 255) / 256, 1, 256);
        metal_barrier();
        AttentionParams attention = {n, v->config.heads, per_frame, 1.0f / sqrtf((float)v->head_dim)};
        if (v->head_dim == 72)  /* the real tower's, on the matrix units: 32 queries to a threadgroup of 128 */
            run("v_attention_72", (MetalBinding[]){{v->attn, 0}, {v->qkv, 0}}, 2, &attention, sizeof attention,
                (n + 31) / 32, v->config.heads, 128);
        else
            run("v_attention_12", (MetalBinding[]){{v->attn, 0}, {v->qkv, 0}}, 2, &attention, sizeof attention,
                (n + 63) / 64, v->config.heads, 64);
        metal_barrier();
        gemm(v, GEMM_RESIDUAL, v->attn, k->out_w, k->out_b, NULL, v->x, n, v->hidden, v->hidden);
        layer_norm(v, v->norm, v->x, k->ln2_w, k->ln2_b, n);
        gemm(v, GEMM_GELU_TANH, v->norm, k->up_w, k->up_b, v->mid, NULL, n, v->intermediate, v->hidden);
        gemm(v, GEMM_RESIDUAL, v->mid, k->down_w, k->down_b, NULL, v->x, n, v->hidden, v->intermediate);
    }
    /* The merger: normalize each patch, then read every merge x merge neighbours as one row. */
    layer_norm(v, v->norm, v->x, v->merger_norm_w, v->merger_norm_b, n);
    const uint32_t tokens = n / (merge * merge);
    gemm(v, GEMM_GELU_ERF, v->norm, v->fc1_w, v->fc1_b, v->merged_mid, NULL, tokens, v->merged, v->merged);
    gemm(v, GEMM_HALF, v->merged_mid, v->fc2_w, v->fc2_b, v->features, NULL, tokens, v->out_hidden, v->merged);
    metal_commit_and_wait();
    memcpy(features, metal_buffer_contents(v->features), (size_t)tokens * v->out_hidden * 2);
    return 0;
}
