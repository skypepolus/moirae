#import <Foundation/Foundation.h>

#include "moirae_memory.h"
#include "rwkv7_metal.h"

#include <CommonCrypto/CommonDigest.h>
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
    /* Fixed capacity; pages a smaller model never writes cost nothing. */
    Rwkv7Tensor tensors[RWKV7_MAX_TENSORS];
    size_t tensor_count;
    /* The weights of every layer, looked up once by the first forward pass. */
    Rwkv7BlockWeights blocks[RWKV7_MAX_LAYERS];
    int blocks_ready;
    char metadata[RWKV7_MAX_METADATA + 1];
    struct stat file_stat;
    char aot_fingerprint_storage[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    /* Memoization is logically const; the model owns the pointed-to storage. */
    char *aot_fingerprint;
};

static int aot_unchanged(const Rwkv7Model *model) {
    struct stat current;
    if (fstat(model->descriptor, &current) != 0) {
        fprintf(stderr, "[RWKV7] Cannot stat AOT weights: %s\n", strerror(errno));
        return 0;
    }
    const struct stat *original = &model->file_stat;
    if (current.st_dev != original->st_dev ||
        current.st_ino != original->st_ino ||
        current.st_size != original->st_size ||
        current.st_mtimespec.tv_sec != original->st_mtimespec.tv_sec ||
        current.st_mtimespec.tv_nsec != original->st_mtimespec.tv_nsec ||
        current.st_ctimespec.tv_sec != original->st_ctimespec.tv_sec ||
        current.st_ctimespec.tv_nsec != original->st_ctimespec.tv_nsec) {
        fprintf(stderr, "[RWKV7] AOT weights changed while the model was open.\n");
        return 0;
    }
    return 1;
}

const char *rwkv7_model_fingerprint(const Rwkv7Model *model) {
    if (!model) return NULL;
    if (!aot_unchanged(model)) return NULL;
    if (model->aot_fingerprint[0]) return model->aot_fingerprint;

    CC_SHA256_CTX hash;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    if (CC_SHA256_Init(&hash) != 1) {
        fprintf(stderr, "[RWKV7] Cannot initialize AOT fingerprint.\n");
        return NULL;
    }
    unsigned char buffer[16 * 1024];
    const size_t buffer_size = sizeof(buffer);
    size_t offset = 0;
    while (offset < model->size) {
        size_t remaining = model->size - offset;
        size_t length = remaining < buffer_size ? remaining : buffer_size;
        ssize_t received = pread(model->descriptor, buffer, length, (off_t)offset);
        if (received < 0 && errno == EINTR) continue;
        if (received <= 0 ||
            CC_SHA256_Update(&hash, buffer, (CC_LONG)received) != 1) {
            fprintf(stderr, "[RWKV7] Cannot hash AOT weights: %s\n",
                    received < 0 ? strerror(errno) : "unexpected EOF or hash error");
            return NULL;
        }
        offset += (size_t)received;
    }
    if (CC_SHA256_Final(digest, &hash) != 1) {
        fprintf(stderr, "[RWKV7] Cannot finalize AOT fingerprint.\n");
        return NULL;
    }
    if (!aot_unchanged(model)) return NULL;
    static const char hex[] = "0123456789abcdef";
    for (size_t index = 0; index < sizeof(digest); ++index) {
        model->aot_fingerprint[index * 2] = hex[digest[index] >> 4];
        model->aot_fingerprint[index * 2 + 1] = hex[digest[index] & 15];
    }
    model->aot_fingerprint[sizeof(digest) * 2] = '\0';
    return model->aot_fingerprint;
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

static int prepare_blocks(Rwkv7Model *model);

Rwkv7Model *rwkv7_model_open(Rwkv7Metal *metal, const char *aot_path) {
    if (!metal || !aot_path) return NULL;
    Rwkv7Model *model = moirae_reserve(sizeof(*model));
    if (!model) return NULL;
    model->aot_fingerprint = model->aot_fingerprint_storage;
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
    model->file_stat = info;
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
        metadata_size > model->size - metadata_offset ||
        metadata_size > RWKV7_MAX_METADATA) {
        rwkv7_model_close(model);
        return NULL;
    }
    char *metadata = model->metadata;
    memcpy(metadata, model->mapping + metadata_offset,
           (size_t)metadata_size);
    metadata[metadata_size] = 0;
    const char *fingerprint = strstr(metadata, "\"source_model_sha256\":\"");
    if (!fingerprint) goto invalid;
    fingerprint += strlen("\"source_model_sha256\":\"");
    if (strlen(fingerprint) < 64 || fingerprint[64] != '"') goto invalid;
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
    if (model->config.hidden_size == 0 ||
        model->config.hidden_size > RWKV7_MAX_HIDDEN ||
        model->config.intermediate_size > RWKV7_MAX_INTERMEDIATE ||
        model->config.vocab_size > RWKV7_MAX_VOCAB ||
        model->config.num_layers == 0 ||
        model->config.num_layers > RWKV7_MAX_LAYERS ||
        model->config.decay_rank > RWKV7_MAX_RANK ||
        model->config.a_rank > RWKV7_MAX_RANK ||
        model->config.gate_rank > RWKV7_MAX_RANK ||
        model->config.value_rank > RWKV7_MAX_RANK) {
        fprintf(stderr, "[RWKV7] The model exceeds the fixed memory limits.\n");
        goto invalid;
    }

    const char *tensors = strstr(metadata, "\"tensors\":[");
    if (!tensors) goto invalid;
    const char *cursor = tensors + strlen("\"tensors\":[");
    while ((cursor = strstr(cursor, "{\"name\":\"")) != NULL) {
        if (model->tensor_count == RWKV7_MAX_TENSORS) {
            fprintf(stderr, "[RWKV7] The model has too many tensors.\n");
            goto invalid;
        }
        const char *name = cursor + strlen("{\"name\":\"");
        const char *name_end = strchr(name, '"');
        if (!name_end) goto invalid;
        const char *offset = strstr(name_end, "\"offset\":");
        const char *type = strstr(name_end, "\"type\":\"");
        if (!offset || !type) goto invalid;
        const char *end = strchr(name_end, '}');
        if (!end || offset > end || type > end ||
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
    if (rwkv7_metal_reserve(
            metal, model->config.hidden_size, model->config.intermediate_size,
            model->config.num_heads, model->config.head_dim,
            model->config.vocab_size
        ) != 0 ||
        rwkv7_metal_reserve_forward(metal, &model->config) != 0) {
        rwkv7_model_close(model);
        return NULL;
    }
    /* A real model gets its layers' weights now, so that running it allocates nothing; a file that
     * only carries metadata (the tests') is refused when something runs it. */
    for (size_t index = 0; index < model->tensor_count; ++index) {
        if (strcmp(model->tensors[index].name, "blk.0.attn.x_r") == 0) {
            if (prepare_blocks(model) != 0) {
                rwkv7_model_close(model);
                return NULL;
            }
            break;
        }
    }
    return model;

invalid:
    fprintf(stderr, "[RWKV7] Invalid RWKVAOT7 metadata\n");
    rwkv7_model_close(model);
    return NULL;
}

void rwkv7_model_close(Rwkv7Model *model) {
    if (!model) return;
    if (model->mapping) {
        rwkv7_metal_unbind_file(model->metal, model->mapping);
        munmap(model->mapping, model->size);
    }
    if (model->descriptor >= 0) close(model->descriptor);
    moirae_unreserve(model, sizeof(*model));
}

const Rwkv7ModelConfig *rwkv7_model_config(const Rwkv7Model *model) {
    return model ? &model->config : NULL;
}

/*
 * One reservation holds the state struct and its four arrays. The arrays the GPU updates start on a
 * page and fill whole pages, so that Metal can share them; the padding is never read or saved.
 */
static int state_layout(
    const Rwkv7ModelConfig *config, size_t *shift_bytes, size_t *wkv_bytes,
    size_t *first_bytes, size_t *total
) {
    size_t shift_count, wkv_count, shift_raw, wkv_raw;
    if (__builtin_mul_overflow((size_t)config->num_layers,
                               (size_t)config->hidden_size, &shift_count) ||
        __builtin_mul_overflow(shift_count, (size_t)config->head_dim, &wkv_count) ||
        __builtin_mul_overflow(shift_count, sizeof(float), &shift_raw) ||
        __builtin_mul_overflow(wkv_count, sizeof(float), &wkv_raw)) {
        return -1;
    }
    *shift_bytes = moirae_page_round(shift_raw);
    *wkv_bytes = moirae_page_round(wkv_raw);
    *first_bytes = (size_t)config->hidden_size * sizeof(float);
    *total = moirae_page_round(sizeof(Rwkv7ModelState)) + 2 * *shift_bytes + *wkv_bytes + *first_bytes;
    return *total < *wkv_bytes ? -1 : 0;
}

int rwkv7_model_budget(
    const Rwkv7Model *model, uint64_t *mapped_bytes, uint64_t *reserved_bytes
) {
    size_t shift, wkv, first, total;
    if (!model || !mapped_bytes || !reserved_bytes ||
        state_layout(&model->config, &shift, &wkv, &first, &total) != 0) {
        return -1;
    }
    *mapped_bytes = model->size;
    *reserved_bytes = moirae_page_round(sizeof(*model)) +
        moirae_page_round(total) +
        (uint64_t)model->config.vocab_size * sizeof(float) +
        rwkv7_metal_reserved_bytes(model->metal);
    return 0;
}

Rwkv7ModelState *rwkv7_model_state_create(const Rwkv7Model *model) {
    if (!model) return NULL;
    size_t shift, wkv, first, total;
    if (state_layout(&model->config, &shift, &wkv, &first, &total) != 0)
        return NULL;
    uint8_t *memory = moirae_reserve(total);
    if (!memory) return NULL;
    Rwkv7ModelState *state = (Rwkv7ModelState *)memory;
    uint8_t *cursor = memory + moirae_page_round(sizeof(*state));
    state->channel = (float *)cursor;
    cursor += shift;
    state->time = (float *)cursor;
    cursor += shift;
    state->wkv = (float *)cursor;
    cursor += wkv;
    state->first_value = (float *)cursor;
    state->reserved_bytes = total;
    state->gpu = rwkv7_metal_wrap_state(model->metal, state, shift, wkv);
    if (!state->gpu) {
        moirae_unreserve(state, total);
        return NULL;
    }
    return state;
}

void rwkv7_model_state_release(Rwkv7ModelState *state) {
    if (!state) return;
    rwkv7_metal_unwrap_state(state->gpu);
    moirae_unreserve(state, state->reserved_bytes);
}

static int prepare_blocks(Rwkv7Model *model) {
    if (model->blocks_ready) return 0;
    for (uint32_t layer = 0; layer < model->config.num_layers; ++layer)
        if (fill_block_weights(model, layer, &model->blocks[layer]) != 0) return -1;
    if (rwkv7_metal_prepare_lowrank(model->metal, &model->config, model->blocks) != 0) return -1;
    model->blocks_ready = 1;
    return 0;
}

int rwkv7_model_prefill(
    Rwkv7Model *model,
    Rwkv7ModelState *state,
    const uint32_t *tokens,
    size_t count,
    float *logits
) {
    if (!model || !state || !tokens || count == 0 || prepare_blocks(model) != 0) return -1;
    Rwkv7ForwardWeights weights = {
        .config = &model->config,
        .embedding = tensor(model, "token_embd.weight"),
        .pre_norm_weight = tensor(model, "blk.0.pre_norm.weight"),
        .pre_norm_bias = tensor(model, "blk.0.pre_norm.bias"),
        .output_norm_weight = tensor(model, "output_norm.weight"),
        .output_norm_bias = tensor(model, "output_norm.bias"),
        .output = tensor(model, "output.weight"),
        .blocks = model->blocks,
    };
    if (!weights.embedding || !weights.pre_norm_weight || !weights.pre_norm_bias ||
        !weights.output_norm_weight || !weights.output_norm_bias || !weights.output) return -1;
    @autoreleasepool {
        for (size_t done = 0; done < count;) {
            size_t chunk = count - done;
            if (chunk > RWKV7_FORWARD_BATCH) chunk = RWKV7_FORWARD_BATCH;
            const int last = done + chunk == count;
            if (rwkv7_metal_forward(model->metal, &weights, state, tokens + done, (uint32_t)chunk,
                                    last ? logits : NULL) != 0) return -1;
            state->seen_tokens += chunk;
            done += chunk;
        }
    }
    return 0;
}

int rwkv7_model_step(
    Rwkv7Model *model,
    Rwkv7ModelState *state,
    uint32_t token_id,
    float *logits
) {
    return rwkv7_model_prefill(model, state, &token_id, 1, logits);
}
