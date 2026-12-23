#include "muse_vision.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal_bridge.h"
#include "muse_image.h"
#include "shm_ipc_protocol.h"

#define PAGE 16384u

enum {
    MUSE_VISION_LAYERS = 50,
    MUSE_VISION_HIDDEN = 1536,
    MUSE_VISION_INTERMEDIATE = 8960,
    MUSE_VISION_HEADS = 16,
    MUSE_VISION_HEAD_DIM = 96,
    MUSE_VISION_PATCH = 14,
    MUSE_VISION_TEMPORAL = 2,
    MUSE_VISION_MERGE = 2,
    MUSE_VISION_POSITION_SIDE = 32,
    MUSE_VISION_WINDOW_SIDE = MUSE_VISION_POSITION_SIDE,
    MUSE_VISION_PATCH_VALUES =
        3 * MUSE_VISION_TEMPORAL *
        MUSE_VISION_PATCH * MUSE_VISION_PATCH,
    MUSE_VISION_MERGED = MUSE_VISION_HIDDEN *
        MUSE_VISION_MERGE * MUSE_VISION_MERGE,
    MUSE_VISION_ADAPTER = 4096,
    MUSE_TEXT_HIDDEN = 6656,
};

enum {
    GEMM_HALF = 0,
    GEMM_GELU_ERF = 2,
    GEMM_RESIDUAL = 3,
    GEMM_EMBED = 4,
};

typedef struct {
    uint32_t tokens;
    uint32_t features;
    uint32_t k;
    uint32_t mode;
} GemmParams;

typedef struct {
    uint32_t rows;
    uint32_t width;
    float eps;
} NormParams;

typedef struct {
    uint32_t tokens;
    uint32_t heads;
    uint32_t head_dim;
} RopeParams;

typedef struct {
    uint32_t tokens;
    uint32_t heads;
    uint32_t frame_tokens;
    float scale;
} AttentionParams;

typedef struct {
    uint32_t rows;
    uint32_t width;
    float eps;
} MuseVisionRmsParams;

typedef struct {
    uint32_t tokens;
    uint32_t width;
    uint32_t head_dim;
} MuseVisionPackParams;

typedef struct {
    uint64_t ln1_w, ln1_b, ln2_w, ln2_b;
    uint64_t q_w, q_b, k_w, k_b, v_w, v_b;
    uint64_t out_w, out_b, up_w, up_b, down_w, down_b;
} MuseVisionBlock;

typedef struct {
    const AOTTensorEntry *entries;
    uint32_t count;
    size_t size;
} MuseVisionTable;

struct MuseVision {
    void *map;
    size_t map_size;
    void *weights;
    uint32_t max_patches;
    uint64_t patch0_w, patch1_w, pre_ln_w, pre_ln_b;
    uint64_t pos_w, post_ln_w, post_ln_b;
    uint64_t adapter0_w, adapter1_w, adapter2_w;
    MuseVisionBlock blocks[MUSE_VISION_LAYERS];
    void *patch0, *patch1, *patch0_padded, *patch1_padded;
    void *x, *norm, *reordered;
    void *qkv, *packed_qkv, *attention, *middle, *merged;
    void *adapter, *adapter2, *features, *zero_bias;
    void *cosines, *sines, *taps, *tap_weights;
    uint32_t *order, *window_starts, *window_counts;
};

void *map_readonly_aot_file(const char *path, size_t *size);

static const AOTTensorEntry *find(
    const MuseVisionTable *table, const char *name) {
    for (uint32_t index = 0; index < table->count; index++)
        if (!strncmp(
                table->entries[index].name, name,
                sizeof table->entries[index].name))
            return &table->entries[index];
    return NULL;
}

static uint64_t tensor(
    const MuseVisionTable *table, const char *name,
    uint32_t type, uint64_t values) {
    const AOTTensorEntry *entry = find(table, name);
    uint64_t width = type == 0 ? 4 : 2;
    if (!entry || entry->ggml_type != type ||
        entry->size_bytes != values * width ||
        entry->offset % PAGE ||
        entry->offset + entry->size_bytes > table->size) {
        fprintf(
            stderr,
            "[Muse Vision] %s is missing or is not %llu values of type %u.\n",
            name, (unsigned long long)values, type);
        return UINT64_MAX;
    }
    return entry->offset;
}

#define NEED(target, ...) \
    do { \
        if (((target) = tensor(__VA_ARGS__)) == UINT64_MAX) \
            goto fail; \
    } while (0)

MuseVision *musev_create(
    const char *aot_path, uint32_t max_patches) {
    MuseVision *vision = calloc(1, sizeof *vision);
    if (!vision) return NULL;
    vision->max_patches = max_patches;
    vision->map = map_readonly_aot_file(
        aot_path, &vision->map_size);
    if (!vision->map) goto fail;
    const AOTWeightHeader *header = vision->map;
    uint64_t table_size =
        sizeof(*header) +
        (uint64_t)header->num_tensors * sizeof(AOTTensorEntry);
    if (memcmp(header->magic, "AOTW", 4) ||
        header->version != 1 ||
        header->total_size > vision->map_size ||
        table_size > vision->map_size) {
        fprintf(
            stderr, "[Muse Vision] %s is not a valid AOT file.\n",
            aot_path);
        goto fail;
    }
    MuseVisionTable table = {
        (const AOTTensorEntry *)(
            (const uint8_t *)vision->map + sizeof(*header)),
        header->num_tensors, vision->map_size
    };
    NEED(vision->patch0_w, &table,
         "v.patch_embd.weight", 1,
         (uint64_t)MUSE_VISION_HIDDEN *
         MUSE_VISION_PATCH_VALUES / MUSE_VISION_TEMPORAL);
    NEED(vision->patch1_w, &table,
         "v.patch_embd.weight.1", 1,
         (uint64_t)MUSE_VISION_HIDDEN *
         MUSE_VISION_PATCH_VALUES / MUSE_VISION_TEMPORAL);
    NEED(vision->pre_ln_w, &table,
         "v.pre_ln.weight", 0, MUSE_VISION_HIDDEN);
    NEED(vision->pre_ln_b, &table,
         "v.pre_ln.bias", 0, MUSE_VISION_HIDDEN);
    NEED(vision->pos_w, &table,
         "v.position_embd.weight", 1,
         (uint64_t)MUSE_VISION_POSITION_SIDE *
         MUSE_VISION_POSITION_SIDE * MUSE_VISION_HIDDEN);
    NEED(vision->post_ln_w, &table,
         "v.post_ln.weight", 0, MUSE_VISION_HIDDEN);
    NEED(vision->post_ln_b, &table,
         "v.post_ln.bias", 0, MUSE_VISION_HIDDEN);
    NEED(vision->adapter0_w, &table,
         "mm.0.weight", 1,
         (uint64_t)MUSE_VISION_MERGED * MUSE_VISION_ADAPTER);
    NEED(vision->adapter1_w, &table,
         "mm.1.weight", 1,
         (uint64_t)MUSE_VISION_ADAPTER * MUSE_VISION_ADAPTER);
    NEED(vision->adapter2_w, &table,
         "mm.2.weight", 1,
         (uint64_t)MUSE_VISION_ADAPTER * MUSE_TEXT_HIDDEN);

    for (uint32_t block = 0;
         block < MUSE_VISION_LAYERS; block++) {
        MuseVisionBlock *layer = &vision->blocks[block];
        char name[80];
#define BLOCK(field, suffix, type, values) \
        do { \
            snprintf( \
                name, sizeof name, \
                "v.blk.%u." suffix, block); \
            NEED((field), &table, name, (type), (values)); \
        } while (0)
        BLOCK(layer->ln1_w, "ln1.weight", 0,
              MUSE_VISION_HIDDEN);
        BLOCK(layer->ln1_b, "ln1.bias", 0,
              MUSE_VISION_HIDDEN);
        BLOCK(layer->ln2_w, "ln2.weight", 0,
              MUSE_VISION_HIDDEN);
        BLOCK(layer->ln2_b, "ln2.bias", 0,
              MUSE_VISION_HIDDEN);
#define ATTENTION(part, letter) \
        BLOCK(layer->part##_w, "attn_" #letter ".weight", 1, \
              (uint64_t)MUSE_VISION_HIDDEN * MUSE_VISION_HIDDEN); \
        BLOCK(layer->part##_b, "attn_" #letter ".bias", 0, \
              MUSE_VISION_HIDDEN)
        ATTENTION(q, q);
        ATTENTION(k, k);
        ATTENTION(v, v);
        ATTENTION(out, out);
#undef ATTENTION
        BLOCK(layer->up_w, "ffn_up.weight", 1,
              (uint64_t)MUSE_VISION_INTERMEDIATE *
              MUSE_VISION_HIDDEN);
        BLOCK(layer->up_b, "ffn_up.bias", 0,
              MUSE_VISION_INTERMEDIATE);
        BLOCK(layer->down_w, "ffn_down.weight", 1,
              (uint64_t)MUSE_VISION_HIDDEN *
              MUSE_VISION_INTERMEDIATE);
        BLOCK(layer->down_b, "ffn_down.bias", 0,
              MUSE_VISION_HIDDEN);
#undef BLOCK
    }

    vision->weights = metal_bind_buffer_no_copy(
        vision->map, vision->map_size);
    const size_t patches = max_patches;
    const size_t patch_tokens =
        patches / (MUSE_VISION_MERGE * MUSE_VISION_MERGE);
    const uint32_t patch_k =
        (MUSE_VISION_PATCH_VALUES / MUSE_VISION_TEMPORAL + 7) & ~7u;
    vision->patch0 = metal_allocate_buffer(
        patches * patch_k * 2);
    vision->patch1 = metal_allocate_buffer(
        patches * patch_k * 2);
    vision->patch0_padded = metal_allocate_buffer(
        MUSE_VISION_HIDDEN * patch_k * 2);
    vision->patch1_padded = metal_allocate_buffer(
        MUSE_VISION_HIDDEN * patch_k * 2);
    vision->x = metal_allocate_buffer(
        patches * MUSE_VISION_HIDDEN * 4);
    vision->norm = metal_allocate_buffer(
        patches * MUSE_VISION_HIDDEN * 2);
    vision->reordered = metal_allocate_buffer(
        patches * MUSE_VISION_HIDDEN * 2);
    vision->qkv = metal_allocate_buffer(
        patches * 3 * MUSE_VISION_HIDDEN * 2);
    vision->packed_qkv = metal_allocate_buffer(
        patches * 3 * MUSE_VISION_HIDDEN * 2);
    vision->attention = metal_allocate_buffer(
        patches * MUSE_VISION_HIDDEN * 2);
    vision->middle = metal_allocate_buffer(
        patches * MUSE_VISION_INTERMEDIATE * 2);
    vision->merged = metal_allocate_buffer(
        patch_tokens * MUSE_VISION_ADAPTER * 2);
    vision->adapter = metal_allocate_buffer(
        patch_tokens * MUSE_VISION_ADAPTER * 2);
    vision->adapter2 = metal_allocate_buffer(
        patch_tokens * MUSE_TEXT_HIDDEN * 2);
    vision->features = vision->adapter2;
    vision->zero_bias = metal_allocate_buffer(
        MUSE_TEXT_HIDDEN * 4);
    vision->cosines = metal_allocate_buffer(
        patches * MUSE_VISION_HEAD_DIM * 4);
    vision->sines = metal_allocate_buffer(
        patches * MUSE_VISION_HEAD_DIM * 4);
    vision->taps = metal_allocate_buffer(patches * 4 * 4);
    vision->tap_weights =
        metal_allocate_buffer(patches * 4 * 4);
    vision->order = malloc(patches * sizeof(*vision->order));
    const uint32_t max_windows = max_patches + 1;
    vision->window_starts = malloc(
        max_windows * sizeof(*vision->window_starts));
    vision->window_counts = malloc(
        max_windows * sizeof(*vision->window_counts));
    if (!vision->weights || !vision->patch0 || !vision->patch1 ||
        !vision->patch0_padded || !vision->patch1_padded ||
        !vision->x || !vision->norm || !vision->reordered ||
        !vision->qkv || !vision->packed_qkv ||
        !vision->attention || !vision->middle ||
        !vision->merged || !vision->adapter || !vision->adapter2 ||
        !vision->zero_bias || !vision->cosines || !vision->sines ||
        !vision->taps || !vision->tap_weights || !vision->order ||
        !vision->window_starts || !vision->window_counts) {
        fprintf(
            stderr,
            "[Muse Vision] Cannot allocate buffers for %u patches.\n",
            max_patches);
        goto fail;
    }
    const uint32_t raw_patch_k =
        MUSE_VISION_PATCH_VALUES / MUSE_VISION_TEMPORAL;
    const uint16_t *patch0_source =
        (const uint16_t *)(
            (const uint8_t *)vision->map + vision->patch0_w);
    const uint16_t *patch1_source =
        (const uint16_t *)(
            (const uint8_t *)vision->map + vision->patch1_w);
    uint16_t *patch0_target =
        metal_buffer_contents(vision->patch0_padded);
    uint16_t *patch1_target =
        metal_buffer_contents(vision->patch1_padded);
    memset(
        patch0_target, 0,
        (size_t)MUSE_VISION_HIDDEN * patch_k * 2);
    memset(
        patch1_target, 0,
        (size_t)MUSE_VISION_HIDDEN * patch_k * 2);
    for (uint32_t feature = 0;
         feature < MUSE_VISION_HIDDEN; feature++) {
        memcpy(
            patch0_target + (uint64_t)feature * patch_k,
            patch0_source + (uint64_t)feature * raw_patch_k,
            raw_patch_k * 2);
        memcpy(
            patch1_target + (uint64_t)feature * patch_k,
            patch1_source + (uint64_t)feature * raw_patch_k,
            raw_patch_k * 2);
    }
    memset(
        metal_buffer_contents(vision->zero_bias), 0,
        MUSE_TEXT_HIDDEN * 4);
    return vision;
fail:
    free(vision->order);
    free(vision->window_starts);
    free(vision->window_counts);
    free(vision);
    return NULL;
}

uint32_t musev_patch_values(const MuseVision *vision) {
    (void)vision;
    return MUSE_IMAGE_PATCH_VALUES;
}

uint32_t musev_output_width(const MuseVision *vision) {
    (void)vision;
    return MUSE_TEXT_HIDDEN;
}

size_t musev_weight_bytes(const MuseVision *vision) {
    return vision->map_size;
}

static void custom(
    const char *kernel, const MetalBinding *bindings,
    uint32_t count, const void *params, uint32_t params_size,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz) {
    const uint32_t groups[3] = {gx, gy, gz};
    const uint32_t threads[3] = {tx, ty, tz};
    metal_dispatch_custom(
        kernel, bindings, count, params, params_size,
        groups, threads);
}

static void gemm(
    MuseVision *vision, uint32_t mode, void *input,
    uint64_t input_offset, void *weight, uint64_t weight_offset,
    void *bias,
    uint64_t bias_offset, void *output_half, uint64_t output_offset,
    void *output_float, uint32_t tokens, uint32_t features,
    uint32_t k) {
    GemmParams params = {tokens, features, k, mode};
    custom(
        "v_gemm",
        (MetalBinding[]){
            {input, input_offset},
            {weight, weight_offset},
            {bias, bias_offset},
            {output_half ? output_half : vision->norm, output_offset},
            {output_float ? output_float : vision->x, 0},
            {vision->weights, vision->pos_w},
            {vision->taps, 0},
            {vision->tap_weights, 0},
        },
        8, &params, sizeof params,
        (features + 31) / 32, (tokens + 31) / 32, 1,
        128, 1, 1);
    metal_barrier();
}

static void layer_norm(
    MuseVision *vision, void *output, void *input,
    uint64_t weight, uint64_t bias, uint32_t rows) {
    NormParams params = {
        rows, MUSE_VISION_HIDDEN, 1e-5f
    };
    custom(
        "v_layernorm",
        (MetalBinding[]){
            {output, 0}, {input, 0},
            {vision->weights, weight},
            {vision->weights, bias},
        },
        4, &params, sizeof params,
        (rows + 3) / 4, 1, 1, 128, 1, 1);
    metal_barrier();
}

static void patch_position(
    uint32_t index, uint32_t grid_w,
    uint32_t *row, uint32_t *column) {
    const uint32_t unit =
        MUSE_VISION_MERGE * MUSE_VISION_MERGE;
    const uint32_t blocks_w = grid_w / MUSE_VISION_MERGE;
    *row = index / (unit * blocks_w) * MUSE_VISION_MERGE +
        (index / MUSE_VISION_MERGE) % MUSE_VISION_MERGE;
    *column = (index / unit) % blocks_w * MUSE_VISION_MERGE +
        index % MUSE_VISION_MERGE;
}

static uint32_t build_order(
    MuseVision *vision, uint32_t grid_h, uint32_t grid_w) {
    const uint32_t patches = grid_h * grid_w;
    const uint32_t windows_w =
        (grid_w + MUSE_VISION_WINDOW_SIDE - 1) /
        MUSE_VISION_WINDOW_SIDE;
    const uint32_t windows_h =
        (grid_h + MUSE_VISION_WINDOW_SIDE - 1) /
        MUSE_VISION_WINDOW_SIDE;
    uint32_t output = 0;
    for (uint32_t window_y = 0;
         window_y < windows_h; window_y++) {
        for (uint32_t window_x = 0;
             window_x < windows_w; window_x++) {
            const uint32_t start = output;
            for (uint32_t patch = 0; patch < patches; patch++) {
                uint32_t row, column;
                patch_position(patch, grid_w, &row, &column);
                if (row / MUSE_VISION_WINDOW_SIDE == window_y &&
                    column / MUSE_VISION_WINDOW_SIDE == window_x)
                    vision->order[output++] = patch;
            }
            vision->window_starts[
                window_y * windows_w + window_x] = start;
            vision->window_counts[
                window_y * windows_w + window_x] =
                output - start;
        }
    }
    return windows_h * windows_w;
}

static int fill_tables(
    MuseVision *vision, uint32_t grid_h, uint32_t grid_w) {
    float *cosines = metal_buffer_contents(vision->cosines);
    float *sines = metal_buffer_contents(vision->sines);
    int32_t *taps = metal_buffer_contents(vision->taps);
    float *weights = metal_buffer_contents(vision->tap_weights);
    const uint32_t patches = grid_h * grid_w;
    const uint32_t half_dim = MUSE_VISION_HEAD_DIM / 2;
    const uint32_t pairs = half_dim / 2;
    double inverse[64];
    for (uint32_t index = 0; index < pairs; index++)
        inverse[index] = 1.0 /
            pow(10000.0, (double)(2 * index) / half_dim);
    for (uint32_t ordered = 0; ordered < patches; ordered++) {
        uint32_t row, column;
        patch_position(
            vision->order[ordered], grid_w, &row, &column);
        const double row_position = row + 1.0;
        const double column_position = column + 1.0;
        for (uint32_t index = 0; index < pairs; index++) {
            const double row_angle =
                row_position * inverse[index];
            const double column_angle =
                column_position * inverse[index];
            for (uint32_t half = 0; half < 2; half++) {
                const uint32_t at =
                    ordered * MUSE_VISION_HEAD_DIM +
                    half * half_dim + index;
                cosines[at] = (float)cos(column_angle);
                sines[at] = (float)sin(column_angle);
                cosines[at + pairs] = (float)cos(row_angle);
                sines[at + pairs] = (float)sin(row_angle);
            }
        }

        /* HF interpolates the learned table on a (width, height) grid
         * but keeps the original raster index. RoPE above uses the actual axes. */
        const uint32_t raster = row * grid_w + column;
        const double row_source =
            (raster / grid_h + 0.5) * MUSE_VISION_POSITION_SIDE /
            (double)grid_w - 0.5;
        const double column_source =
            (raster % grid_h + 0.5) * MUSE_VISION_POSITION_SIDE /
            (double)grid_h - 0.5;
        const int row_low = (int)floor(row_source);
        const int column_low = (int)floor(column_source);
        const int rows[2] = {row_low, row_low + 1};
        const int columns[2] = {column_low, column_low + 1};
        const float row_fraction =
            (float)(row_source - row_low);
        const float column_fraction =
            (float)(column_source - column_low);
        const float row_weights[2] = {
            1.0f - row_fraction, row_fraction
        };
        const float column_weights[2] = {
            1.0f - column_fraction, column_fraction
        };
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 2; c++) {
                const size_t at = (size_t)ordered * 4 + r * 2 + c;
                if (rows[r] < 0 ||
                    rows[r] >= MUSE_VISION_POSITION_SIDE ||
                    columns[c] < 0 ||
                    columns[c] >= MUSE_VISION_POSITION_SIDE) {
                    taps[at] = 0;
                    weights[at] = 0.0f;
                } else {
                    taps[at] = rows[r] *
                        MUSE_VISION_POSITION_SIDE + columns[c];
                    weights[at] =
                        row_weights[r] * column_weights[c];
                }
            }
        }
    }
    return 0;
}

static void project_block(
    MuseVision *vision, const MuseVisionBlock *block,
    uint32_t patches) {
    layer_norm(
        vision, vision->norm, vision->x,
        block->ln1_w, block->ln1_b, patches);
    const uint64_t matrix = (uint64_t)MUSE_VISION_HIDDEN;
    gemm(
        vision, GEMM_HALF, vision->norm, 0,
        vision->weights, block->q_w, vision->weights, block->q_b,
        vision->qkv, 0, NULL, patches,
        MUSE_VISION_HIDDEN, MUSE_VISION_HIDDEN);
    gemm(
        vision, GEMM_HALF, vision->norm, 0,
        vision->weights, block->k_w, vision->weights, block->k_b,
        vision->qkv, patches * matrix * 2, NULL,
        patches, MUSE_VISION_HIDDEN, MUSE_VISION_HIDDEN);
    gemm(
        vision, GEMM_HALF, vision->norm, 0,
        vision->weights, block->v_w, vision->weights, block->v_b,
        vision->qkv, patches * matrix * 4, NULL,
        patches, MUSE_VISION_HIDDEN, MUSE_VISION_HIDDEN);
}

static void attention(
    MuseVision *vision, uint32_t layer, uint32_t patches) {
    AttentionParams params = {
        0, MUSE_VISION_HEADS, 0,
        1.0f / sqrtf((float)MUSE_VISION_HEAD_DIM)
    };
    const int global =
        ((layer + 1) % 4 == 0) ||
        layer == MUSE_VISION_LAYERS - 1;
    if (global) {
        params.tokens = patches;
        params.frame_tokens = patches;
        custom(
            "v_attention_96",
            (MetalBinding[]){
                {vision->attention, 0}, {vision->packed_qkv, 0},
            },
            2, &params, sizeof params,
            (patches + 63) / 64, MUSE_VISION_HEADS, 1,
            64, 1, 1);
        metal_barrier();
        return;
    }
    uint32_t windows = 0;
    uint32_t consumed = 0;
    while (consumed < patches) {
        const uint32_t start = vision->window_starts[windows];
        const uint32_t count = vision->window_counts[windows];
        params.tokens = count;
        params.frame_tokens = count;
        custom(
            "v_attention_96",
            (MetalBinding[]){
                {vision->attention,
                 (uint64_t)start * MUSE_VISION_HIDDEN * 2},
                {vision->packed_qkv,
                 (uint64_t)start * 3 *
                     MUSE_VISION_HIDDEN * 2},
            },
            2, &params, sizeof params,
            (count + 63) / 64, MUSE_VISION_HEADS, 1,
            64, 1, 1);
        consumed += count;
        windows++;
    }
    metal_barrier();
}

int musev_encode(
    MuseVision *vision, const uint16_t *patches,
    uint32_t grid_h, uint32_t grid_w, uint16_t *features) {
    const uint32_t count = grid_h * grid_w;
    if (!count || grid_h % MUSE_VISION_MERGE ||
        grid_w % MUSE_VISION_MERGE ||
        count > vision->max_patches) {
        fprintf(
            stderr,
            "[Muse Vision] %ux%u does not fit the vision buffers.\n",
            grid_w, grid_h);
        return -1;
    }
    build_order(vision, grid_h, grid_w);
    uint16_t *patch0 = metal_buffer_contents(vision->patch0);
    uint16_t *patch1 = metal_buffer_contents(vision->patch1);
    const uint32_t half_patch =
        MUSE_IMAGE_PATCH_VALUES / MUSE_VISION_TEMPORAL;
    const uint32_t patch_k = (half_patch + 7) & ~7u;
    memset(
        patch0, 0, (size_t)count * patch_k * sizeof(*patch0));
    memset(
        patch1, 0, (size_t)count * patch_k * sizeof(*patch1));
    for (uint32_t ordered = 0; ordered < count; ordered++) {
        const uint16_t *source =
            patches + (uint64_t)vision->order[ordered] *
            MUSE_IMAGE_PATCH_VALUES;
        memcpy(
            patch0 + (uint64_t)ordered * patch_k,
            source, half_patch * 2);
        memcpy(
            patch1 + (uint64_t)ordered * patch_k,
            source + half_patch, half_patch * 2);
    }
    if (fill_tables(vision, grid_h, grid_w)) return -1;

    gemm(
        vision, GEMM_EMBED, vision->patch0, 0,
        vision->patch0_padded, 0, vision->zero_bias, 0,
        NULL, 0, vision->x, count, MUSE_VISION_HIDDEN,
        patch_k);
    gemm(
        vision, GEMM_RESIDUAL, vision->patch1, 0,
        vision->patch1_padded, 0, vision->zero_bias, 0,
        NULL, 0, vision->x, count, MUSE_VISION_HIDDEN,
        patch_k);
    MuseVisionRmsParams pre_norm = {
        count, MUSE_VISION_HIDDEN, 1e-5f
    };
    custom(
        "muse_vision_pre_norm",
        (MetalBinding[]){
            {vision->x, 0}, {vision->x, 0},
            {vision->weights, vision->pre_ln_w},
            {vision->weights, vision->pre_ln_b},
        },
        4, &pre_norm, sizeof pre_norm,
        (count + 3) / 4, 1, 1, 128, 1, 1);
    metal_barrier();

    for (uint32_t layer = 0;
         layer < MUSE_VISION_LAYERS; layer++) {
        MuseVisionBlock *block = &vision->blocks[layer];
        project_block(vision, block, count);
        MuseVisionPackParams pack = {
            count, MUSE_VISION_HIDDEN, MUSE_VISION_HEAD_DIM
        };
        custom(
            "muse_vision_pack_qkv",
            (MetalBinding[]){
                {vision->packed_qkv, 0}, {vision->qkv, 0},
            },
            2, &pack, sizeof pack,
            (count * 3 * MUSE_VISION_HIDDEN + 255) / 256,
            1, 1, 256, 1, 1);
        metal_barrier();
        RopeParams rope = {
            count, MUSE_VISION_HEADS, MUSE_VISION_HEAD_DIM
        };
        custom(
            "v_rope",
            (MetalBinding[]){
                {vision->packed_qkv, 0}, {vision->cosines, 0},
                {vision->sines, 0},
            },
            3, &rope, sizeof rope,
            (count * MUSE_VISION_HEADS *
                 MUSE_VISION_HEAD_DIM / 2 + 255) / 256,
            1, 1, 256, 1, 1);
        metal_barrier();
        attention(vision, layer, count);
        gemm(
            vision, GEMM_RESIDUAL, vision->attention, 0,
            vision->weights, block->out_w,
            vision->weights, block->out_b,
            NULL, 0, vision->x, count,
            MUSE_VISION_HIDDEN, MUSE_VISION_HIDDEN);
        layer_norm(
            vision, vision->norm, vision->x,
            block->ln2_w, block->ln2_b, count);
        gemm(
            vision, GEMM_GELU_ERF, vision->norm, 0,
            vision->weights, block->up_w,
            vision->weights, block->up_b,
            vision->middle, 0, NULL, count,
            MUSE_VISION_INTERMEDIATE, MUSE_VISION_HIDDEN);
        gemm(
            vision, GEMM_RESIDUAL, vision->middle, 0,
            vision->weights, block->down_w,
            vision->weights, block->down_b,
            NULL, 0, vision->x, count,
            MUSE_VISION_HIDDEN, MUSE_VISION_INTERMEDIATE);
    }

    layer_norm(
        vision, vision->norm, vision->x,
        vision->post_ln_w, vision->post_ln_b, count);
    metal_commit_and_wait();
    const uint16_t *ordered =
        metal_buffer_contents(vision->norm);
    uint16_t *original =
        metal_buffer_contents(vision->reordered);
    const uint32_t unit = MUSE_VISION_MERGE * MUSE_VISION_MERGE;
    for (uint32_t at = 0; at < count; at++) {
        /* Undo window order and pack [merged token][channel][subpatch]. */
        const uint32_t patch = vision->order[at];
        const uint16_t *src = ordered + at * MUSE_VISION_HIDDEN;
        uint16_t *dst = original + (patch / unit) * MUSE_VISION_MERGED + patch % unit;
        for (uint32_t c = 0; c < MUSE_VISION_HIDDEN; c++)
            dst[c * unit] = src[c];
    }

    const uint32_t tokens = count / unit;
    gemm(
        vision, GEMM_GELU_ERF, vision->reordered, 0,
        vision->weights, vision->adapter0_w,
        vision->zero_bias, 0,
        vision->merged, 0, NULL, tokens,
        MUSE_VISION_ADAPTER, MUSE_VISION_MERGED);
    gemm(
        vision, GEMM_GELU_ERF, vision->merged, 0,
        vision->weights, vision->adapter1_w,
        vision->zero_bias, 0,
        vision->adapter, 0, NULL, tokens,
        MUSE_VISION_ADAPTER, MUSE_VISION_ADAPTER);
    gemm(
        vision, GEMM_HALF, vision->adapter, 0,
        vision->weights, vision->adapter2_w,
        vision->zero_bias, 0,
        vision->features, 0, NULL, tokens,
        MUSE_TEXT_HIDDEN, MUSE_VISION_ADAPTER);
    MuseVisionRmsParams norm = {
        tokens, MUSE_TEXT_HIDDEN, 1e-5f
    };
    custom(
        "muse_vision_rms_norm",
        (MetalBinding[]){
            {vision->features, 0}, {vision->features, 0},
        },
        2, &norm, sizeof norm,
        (tokens + 3) / 4, 1, 1, 128, 1, 1);
    metal_commit_and_wait();
    memcpy(
        features, metal_buffer_contents(vision->features),
        (size_t)tokens * MUSE_TEXT_HIDDEN * 2);
    return 0;
}
