#import <Foundation/Foundation.h>

#include "rwkv7_metal.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char name[96];
    uint64_t offset;
    uint32_t type;
} Rwkv7Tensor;

struct Rwkv7Model {
    Rwkv7Metal *metal;
    int descriptor;
    size_t size;
    uint8_t *mapping;
    Rwkv7ModelConfig config;
    Rwkv7Tensor *tensors;
    size_t tensor_count;
    char source_fingerprint[65];
};

const char *rwkv7_model_fingerprint(const Rwkv7Model *model) {
    return model ? model->source_fingerprint : NULL;
}

static uint64_t json_u64(const char *json, const char *key) {
    char pattern[96];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *value = strstr(json, pattern);
    if (!value) return UINT64_MAX;
    return strtoull(value + strlen(pattern), NULL, 10);
}

static float json_float(const char *json, const char *key) {
    char pattern[96];
    snprintf(pattern, sizeof(pattern), "\"%s\":", key);
    const char *value = strstr(json, pattern);
    if (!value) return NAN;
    return strtof(value + strlen(pattern), NULL);
}

float half_to_float(uint16_t value);
int projection_float(
    Rwkv7Metal *context, const void *weights, uint32_t type,
    const float *input, float *output, uint32_t rows, uint32_t columns
);
void layer_norm_public(
    const float *input, const uint16_t *weight, const uint16_t *bias,
    float *output, uint32_t size, float epsilon
);

static const Rwkv7Tensor *tensor_entry(
    const Rwkv7Model *model, const char *name
) {
    for (size_t index = 0; index < model->tensor_count; ++index) {
        if (strcmp(model->tensors[index].name, name) == 0) {
            return &model->tensors[index];
        }
    }
    fprintf(stderr, "[RWKV7] Missing tensor %s\n", name);
    return NULL;
}

static const uint16_t *tensor(
    const Rwkv7Model *model, const char *name
) {
    const Rwkv7Tensor *entry = tensor_entry(model, name);
    return entry
        ? (const uint16_t *)(model->mapping + entry->offset) : NULL;
}

static int fill_block_weights(
    Rwkv7Model *model, uint32_t layer, Rwkv7BlockWeights *weights
) {
#define FETCH(field, suffix) \
    do { \
        char name[128]; \
        snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix); \
        const Rwkv7Tensor *entry = tensor_entry(model, name); \
        weights->field = entry ? \
            (void *)(model->mapping + entry->offset) : NULL; \
        if (!weights->field) return -1; \
    } while (0)
#define FETCH_TYPED(field, type_field, suffix) \
    do { \
        FETCH(field, suffix); \
        char name[128]; \
        snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix); \
        weights->type_field = tensor_entry(model, name)->type; \
    } while (0)
    FETCH(time_mix.x_r, "attn.x_r");
    FETCH(time_mix.x_w, "attn.x_w");
    FETCH(time_mix.x_k, "attn.x_k");
    FETCH(time_mix.x_v, "attn.x_v");
    FETCH(time_mix.x_a, "attn.x_a");
    FETCH(time_mix.x_g, "attn.x_g");
    FETCH(time_mix.w0, "attn.w0");
    FETCH(time_mix.w1, "attn.w1");
    FETCH(time_mix.w2, "attn.w2");
    FETCH(time_mix.a0, "attn.a0");
    FETCH(time_mix.a1, "attn.a1");
    FETCH(time_mix.a2, "attn.a2");
    FETCH(time_mix.g1, "attn.g1");
    FETCH(time_mix.g2, "attn.g2");
    FETCH(time_mix.v0, "attn.v0");
    FETCH(time_mix.v1, "attn.v1");
    FETCH(time_mix.v2, "attn.v2");
    FETCH(time_mix.k_k, "attn.k_k");
    FETCH(time_mix.k_a, "attn.k_a");
    FETCH(time_mix.r_k, "attn.r_k");
    FETCH_TYPED(time_mix.receptance, time_mix.receptance_type,
                "attn.receptance.weight");
    FETCH_TYPED(time_mix.key, time_mix.key_type, "attn.key.weight");
    FETCH_TYPED(time_mix.value, time_mix.value_type, "attn.value.weight");
    FETCH(time_mix.group_norm_weight, "attn.ln_x.weight");
    FETCH(time_mix.group_norm_bias, "attn.ln_x.bias");
    FETCH_TYPED(time_mix.output, time_mix.output_type, "attn.output.weight");
    FETCH(attention_norm_weight, "attn_norm.weight");
    FETCH(attention_norm_bias, "attn_norm.bias");
    FETCH(ffn_norm_weight, "ffn_norm.weight");
    FETCH(ffn_norm_bias, "ffn_norm.bias");
    FETCH(ffn_x_k, "ffn.x_k");
    FETCH_TYPED(ffn_key, ffn_key_type, "ffn.key.weight");
    FETCH_TYPED(ffn_value, ffn_value_type, "ffn.value.weight");
#undef FETCH
#undef FETCH_TYPED
    return 0;
}

Rwkv7Model *rwkv7_model_open(Rwkv7Metal *metal, const char *aot_path) {
    if (!metal || !aot_path) return NULL;
    Rwkv7Model *model = calloc(1, sizeof(*model));
    if (!model) return NULL;
    model->metal = metal;
    model->descriptor = open(aot_path, O_RDONLY);
    if (model->descriptor < 0) {
        fprintf(stderr, "[RWKV7] Cannot open %s: %s\n",
                aot_path, strerror(errno));
        rwkv7_model_close(model);
        return NULL;
    }
    struct stat info;
    if (fstat(model->descriptor, &info) != 0 || info.st_size < 64) {
        rwkv7_model_close(model);
        return NULL;
    }
    model->size = (size_t)info.st_size;
    model->mapping = mmap(NULL, model->size, PROT_READ, MAP_PRIVATE,
                          model->descriptor, 0);
    if (model->mapping == MAP_FAILED) {
        model->mapping = NULL;
        rwkv7_model_close(model);
        return NULL;
    }
    if (rwkv7_metal_bind_file(
            metal, model->mapping, model->size
        ) != 0) {
        rwkv7_model_close(model);
        return NULL;
    }
    uint64_t metadata_offset = 0;
    uint64_t metadata_size = 0;
    if (memcmp(model->mapping, "RWKVAOT7", 8) != 0) {
        rwkv7_model_close(model);
        return NULL;
    }
    memcpy(&metadata_offset, model->mapping + 16, 8);
    memcpy(&metadata_size, model->mapping + 24, 8);
    if (metadata_offset != 64 ||
        metadata_size > model->size - metadata_offset) {
        rwkv7_model_close(model);
        return NULL;
    }
    char *metadata = malloc((size_t)metadata_size + 1);
    if (!metadata) {
        rwkv7_model_close(model);
        return NULL;
    }
    memcpy(metadata, model->mapping + metadata_offset,
           (size_t)metadata_size);
    metadata[metadata_size] = 0;
    const char *fingerprint = strstr(metadata, "\"source_model_sha256\":\"");
    if (!fingerprint) goto invalid;
    fingerprint += strlen("\"source_model_sha256\":\"");
    if (strlen(fingerprint) < 64 || fingerprint[64] != '"') goto invalid;
    memcpy(model->source_fingerprint, fingerprint, 64);
#define CONFIG_U64(field) \
    do { \
        uint64_t value = json_u64(metadata, #field); \
        if (value == UINT64_MAX || value > UINT32_MAX) goto invalid; \
        model->config.field = (uint32_t)value; \
    } while (0)
    CONFIG_U64(hidden_size);
    CONFIG_U64(intermediate_size);
    CONFIG_U64(num_heads);
    CONFIG_U64(head_dim);
    CONFIG_U64(vocab_size);
#undef CONFIG_U64
    #define CONFIG_ALIASED(field, key) \
        do { \
            uint64_t value = json_u64(metadata, key); \
            if (value == UINT64_MAX || value > UINT32_MAX) goto invalid; \
            model->config.field = (uint32_t)value; \
        } while (0)
    CONFIG_ALIASED(num_layers, "num_hidden_layers");
    CONFIG_ALIASED(decay_rank, "decay_low_rank_dim");
    CONFIG_ALIASED(a_rank, "a_low_rank_dim");
    CONFIG_ALIASED(gate_rank, "gate_low_rank_dim");
    CONFIG_ALIASED(value_rank, "v_low_rank_dim");
    #undef CONFIG_ALIASED
    model->config.norm_epsilon = json_float(metadata, "norm_eps");
    if (!isfinite(model->config.norm_epsilon) ||
        model->config.hidden_size !=
            model->config.num_heads * model->config.head_dim) {
        goto invalid;
    }

    const char *tensors = strstr(metadata, "\"tensors\":[");
    if (!tensors) goto invalid;
    const char *cursor = tensors + strlen("\"tensors\":[");
    size_t capacity = 0;
    while ((cursor = strstr(cursor, "{\"name\":\"")) != NULL) {
        if (capacity == model->tensor_count) {
            capacity = capacity ? capacity * 2 : 1024;
            Rwkv7Tensor *expanded = realloc(
                model->tensors, capacity * sizeof(*model->tensors)
            );
            if (!expanded) goto invalid;
            model->tensors = expanded;
        }
        const char *name = cursor + strlen("{\"name\":\"");
        const char *name_end = strchr(name, '"');
        const char *offset = strstr(name_end, "\"offset\":");
        const char *type = strstr(name_end, "\"type\":\"");
        const char *end = strchr(offset, '}');
        if (!name_end || !offset || !type || !end || type > end ||
            (size_t)(name_end - name) >=
                sizeof(model->tensors[0].name)) {
            goto invalid;
        }
        Rwkv7Tensor *entry = &model->tensors[model->tensor_count++];
        memcpy(entry->name, name, (size_t)(name_end - name));
        entry->name[name_end - name] = 0;
        entry->offset = strtoull(offset + strlen("\"offset\":"), NULL, 10);
        entry->type = strncmp(type + strlen("\"type\":\""), "q8_0", 4) == 0
            ? 8 : 1;
        if (entry->offset >= model->size) goto invalid;
        cursor = end + 1;
    }
    if (model->tensor_count == 0) goto invalid;
    free(metadata);
    return model;

invalid:
    fprintf(stderr, "[RWKV7] Invalid RWKVAOT7 metadata\n");
    free(metadata);
    rwkv7_model_close(model);
    return NULL;
}

void rwkv7_model_close(Rwkv7Model *model) {
    if (!model) return;
    free(model->tensors);
    if (model->mapping) munmap(model->mapping, model->size);
    if (model->descriptor >= 0) close(model->descriptor);
    free(model);
}

const Rwkv7ModelConfig *rwkv7_model_config(const Rwkv7Model *model) {
    return model ? &model->config : NULL;
}

Rwkv7ModelState *rwkv7_model_state_create(const Rwkv7Model *model) {
    if (!model) return NULL;
    const Rwkv7ModelConfig *config = &model->config;
    Rwkv7ModelState *state = calloc(1, sizeof(*state));
    if (!state) return NULL;
    size_t shift_count = (size_t)config->num_layers *
                         config->hidden_size;
    size_t wkv_count = shift_count * config->head_dim;
    state->channel = calloc(shift_count, sizeof(float));
    state->time = calloc(shift_count, sizeof(float));
    state->wkv = calloc(wkv_count, sizeof(float));
    state->first_value = calloc(config->hidden_size, sizeof(float));
    if (!state->channel || !state->time || !state->wkv ||
        !state->first_value) {
        rwkv7_model_state_release(state);
        return NULL;
    }
    return state;
}

void rwkv7_model_state_release(Rwkv7ModelState *state) {
    if (!state) return;
    free(state->channel);
    free(state->time);
    free(state->wkv);
    free(state->first_value);
    free(state);
}

int rwkv7_model_step(
    Rwkv7Model *model,
    Rwkv7ModelState *state,
    uint32_t token_id,
    float *logits
) {
    const Rwkv7ModelConfig *config = model ? &model->config : NULL;
    if (!config || !state || !logits || token_id >= config->vocab_size)
        return -1;
    const uint32_t hidden = config->hidden_size;
    const uint16_t *embedding = tensor(model, "token_embd.weight");
    const uint16_t *pre_weight = tensor(model, "blk.0.pre_norm.weight");
    const uint16_t *pre_bias = tensor(model, "blk.0.pre_norm.bias");
    const uint16_t *output_weight = tensor(model, "output.weight");
    const uint16_t *output_norm_weight =
        tensor(model, "output_norm.weight");
    const uint16_t *output_norm_bias =
        tensor(model, "output_norm.bias");
    if (!embedding || !pre_weight || !pre_bias || !output_weight ||
        !output_norm_weight || !output_norm_bias) return -1;
    float *residual = malloc((size_t)hidden * 2 * sizeof(float));
    if (!residual) return -1;
    float *pre_normalized = residual + hidden;
    for (uint32_t index = 0; index < hidden; ++index)
        residual[index] = half_to_float(
            embedding[(size_t)token_id * hidden + index]
        );
    layer_norm_public(
        residual, pre_weight, pre_bias, pre_normalized,
        hidden, config->norm_epsilon
    );
    memcpy(residual, pre_normalized, (size_t)hidden * sizeof(float));
    memset(state->first_value, 0,
           (size_t)hidden * sizeof(float));
    size_t matrix_layer = (size_t)hidden * config->head_dim;
    for (uint32_t layer = 0; layer < config->num_layers; ++layer) {
        Rwkv7BlockWeights weights = {0};
        if (fill_block_weights(model, layer, &weights) != 0) {
            free(residual);
            return -1;
        }
        if (rwkv7_metal_block(
            model->metal, &weights, residual, state->first_value,
            state->time + (size_t)layer * hidden,
            state->channel + (size_t)layer * hidden,
            state->wkv + (size_t)layer * matrix_layer,
            pre_normalized, state->first_value,
            state->time + (size_t)layer * hidden,
            state->channel + (size_t)layer * hidden,
            state->wkv + (size_t)layer * matrix_layer,
            hidden, config->num_heads, config->head_dim,
            config->intermediate_size, config->decay_rank,
            config->a_rank, config->gate_rank, config->value_rank,
            config->norm_epsilon, layer != 0
        ) != 0) {
            free(residual);
            return -1;
        }
        memcpy(residual, pre_normalized, (size_t)hidden * sizeof(float));
    }
    layer_norm_public(
        residual, output_norm_weight, output_norm_bias, pre_normalized,
        hidden, config->norm_epsilon
    );
    if (projection_float(
        model->metal, output_weight, 1, pre_normalized, logits,
        config->vocab_size, hidden
    ) != 0) {
        free(residual);
        return -1;
    }
    state->seen_tokens += 1;
    free(residual);
    return 0;
}
