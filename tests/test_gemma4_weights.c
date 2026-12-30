/* Tests for the Gemma 4 31B FP16 weight mapper
 * (engines/gemma-4-31b/backend/gemma4_weights.c). Builds a synthetic
 * 832-tensor AOTW manifest in memory with independently derived geometry
 * and checks mapping, completeness, and rejection of malformed inputs.
 * The backing buffer is only the header + entries; map_size is passed as
 * the manifest's total_size and host_ptr arithmetic is never dereferenced. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemma4_config.h"
#include "gemma4_weights.h"
#include "shm_ipc_protocol.h"

static int failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                    \
        }                                                                  \
    } while (0)

#define EXPECT_MAP_FAIL(map, size, model)                                  \
    do {                                                                   \
        if (gemma4_map_weights((map), (size), (model)) == 0) {             \
            fprintf(stderr, "FAIL %s:%d: map unexpectedly succeeded\n",    \
                    __FILE__, __LINE__);                                   \
            failures++;                                                    \
        }                                                                  \
    } while (0)

static uint64_t align16(uint64_t off) { return (off + 16383u) & ~(uint64_t)16383u; }

static int find_entry(AOTTensorEntry *entries, const char *name) {
    for (int i = 0; i < 832; i++)
        if (strcmp(entries[i].name, name) == 0) return i;
    return -1;
}

/* Build a valid manifest. Returns the header+entries buffer (caller frees)
 * and sets *out_total_size to the manifest's total_size. */
static uint8_t *build_manifest(uint64_t *out_total_size) {
    uint8_t *buf = (uint8_t *)calloc(1, sizeof(AOTWeightHeader) + 832u * sizeof(AOTTensorEntry));
    if (!buf) return NULL;
    AOTWeightHeader *header = (AOTWeightHeader *)buf;
    memcpy(header->magic, "AOTW", 4);
    header->version = 1;
    header->num_tensors = 832;

    AOTTensorEntry *entries = (AOTTensorEntry *)(buf + sizeof(AOTWeightHeader));
    int idx = 0;
    uint64_t offset = align16(sizeof(AOTWeightHeader) + 832u * sizeof(AOTTensorEntry));

    /* Independent geometry (from SPEC.md, not from the mapper). */
    struct { const char *suffix; uint64_t elems; uint32_t type; } base[] = {
        {"attn_norm.weight", GEMMA4_HIDDEN, 0},
        {"post_attn_norm.weight", GEMMA4_HIDDEN, 0},
        {"pre_ffn_norm.weight", GEMMA4_HIDDEN, 0},
        {"post_ffn_norm.weight", GEMMA4_HIDDEN, 0},
        {"layer_scalar", 1, 0},
        {"attn_q.weight", 0, 1},        /* filled per layer */
        {"attn_k.weight", 0, 1},
        {"attn_output.weight", 0, 1},
        {"q_norm.weight", 0, 0},        /* filled per layer */
        {"k_norm.weight", 0, 0},
        {"ffn_gate.weight", (uint64_t)GEMMA4_MLP * GEMMA4_HIDDEN, 1},
        {"ffn_up.weight", (uint64_t)GEMMA4_MLP * GEMMA4_HIDDEN, 1},
        {"ffn_down.weight", (uint64_t)GEMMA4_HIDDEN * GEMMA4_MLP, 1},
    };

    #define ADD(tensor_name, elems, type)                                 \
        do {                                                              \
            AOTTensorEntry *e = &entries[idx++];                          \
            strncpy(e->name, (tensor_name), sizeof(e->name) - 1);         \
            e->ggml_type = (type);                                        \
            e->rank = 1;                                                  \
            e->offset = offset;                                           \
            e->size_bytes = (elems) * ((type) == 0 ? 4u : 2u);            \
            offset = align16(offset + e->size_bytes);                     \
        } while (0)

    ADD("token_embd.weight", (uint64_t)GEMMA4_VOCAB * GEMMA4_HIDDEN, 1);
    ADD("output_norm.weight", GEMMA4_HIDDEN, 0);

    for (int layer = 0; layer < GEMMA4_LAYERS; layer++) {
        int is_full = GEMMA4_IS_FULL(layer);
        int head_dim = is_full ? GEMMA4_FULL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM;
        int kv_heads = is_full ? GEMMA4_FULL_KV_HEADS : GEMMA4_SLIDING_KV_HEADS;
        int q_dim = GEMMA4_HEADS * head_dim;
        int k_dim = kv_heads * head_dim;
        char name[64];
        for (size_t s = 0; s < sizeof(base) / sizeof(base[0]); s++) {
            uint64_t elems = base[s].elems;
            if (strcmp(base[s].suffix, "attn_q.weight") == 0) elems = (uint64_t)q_dim * GEMMA4_HIDDEN;
            if (strcmp(base[s].suffix, "attn_k.weight") == 0) elems = (uint64_t)k_dim * GEMMA4_HIDDEN;
            if (strcmp(base[s].suffix, "attn_output.weight") == 0) elems = (uint64_t)GEMMA4_HIDDEN * q_dim;
            if (strcmp(base[s].suffix, "q_norm.weight") == 0 || strcmp(base[s].suffix, "k_norm.weight") == 0)
                elems = (uint64_t)head_dim;
            snprintf(name, sizeof(name), "blk.%d.%s", layer, base[s].suffix);
            ADD(name, elems, base[s].type);
        }
        if (!is_full) {
            snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
            ADD(name, (uint64_t)k_dim * GEMMA4_HIDDEN, 1);
        }
    }
    #undef ADD

    CHECK(idx == 832);
    header->total_size = offset;
    *out_total_size = offset;
    return buf;
}

static void test_geometry(void) {
    uint64_t elems;
    uint32_t type;
    int is_matrix;
    CHECK(gemma4_tensor_geometry("token_embd.weight", &elems, &type, &is_matrix) == 0);
    CHECK(elems == (uint64_t)GEMMA4_VOCAB * GEMMA4_HIDDEN && type == 1 && is_matrix == 1);
    CHECK(gemma4_tensor_geometry("output_norm.weight", &elems, &type, &is_matrix) == 0);
    CHECK(elems == GEMMA4_HIDDEN && type == 0 && is_matrix == 0);
    CHECK(gemma4_tensor_geometry("blk.0.q_norm.weight", &elems, &type, &is_matrix) == 0);
    CHECK(elems == GEMMA4_SLIDING_HEAD_DIM);
    CHECK(gemma4_tensor_geometry("blk.5.q_norm.weight", &elems, &type, &is_matrix) == 0);
    CHECK(elems == GEMMA4_FULL_HEAD_DIM);
    CHECK(gemma4_tensor_geometry("blk.4.attn_v.weight", &elems, &type, &is_matrix) == 0);
    CHECK(gemma4_tensor_geometry("blk.5.attn_v.weight", &elems, &type, &is_matrix) == -1);
    CHECK(gemma4_tensor_geometry("blk.0.bogus.weight", &elems, &type, &is_matrix) == -1);
    CHECK(gemma4_tensor_geometry("output.weight", &elems, &type, &is_matrix) == -1);
    CHECK(gemma4_tensor_geometry("blk.60.attn_q.weight", &elems, &type, &is_matrix) == -1);
}

static void test_q4_k_m_policy(void) {
    uint32_t type;
    /* Tied embedding is Q6_K (has_output=False); norms are not matrices. */
    CHECK(gemma4_q4_k_m_expected_type("token_embd.weight", &type) == 0 && type == 14);
    CHECK(gemma4_q4_k_m_expected_type("output_norm.weight", &type) == -1);
    CHECK(gemma4_q4_k_m_expected_type("blk.0.attn_norm.weight", &type) == -1);
    /* Ordinary matrices are Q4_K. */
    CHECK(gemma4_q4_k_m_expected_type("blk.0.attn_q.weight", &type) == 0 && type == 12);
    CHECK(gemma4_q4_k_m_expected_type("blk.30.ffn_gate.weight", &type) == 0 && type == 12);
    /* Wide tensors (ffn_down, attn_v) in more-bits layers are Q6_K:
     * layers 0..6, 52..59, and layers with (layer - 7) % 3 == 2. */
    CHECK(gemma4_q4_k_m_expected_type("blk.0.ffn_down.weight", &type) == 0 && type == 14);
    CHECK(gemma4_q4_k_m_expected_type("blk.4.attn_v.weight", &type) == 0 && type == 14);
    CHECK(gemma4_q4_k_m_expected_type("blk.9.ffn_down.weight", &type) == 0 && type == 14);
    CHECK(gemma4_q4_k_m_expected_type("blk.52.attn_v.weight", &type) == 0 && type == 14);
    /* attn_output is not wide under the policy as applied to Gemma
     * target names (it does not end in ".out.weight"). */
    CHECK(gemma4_q4_k_m_expected_type("blk.0.attn_output.weight", &type) == 0 && type == 12);
    /* Outside more-bits layers, wide tensors stay Q4_K. */
    CHECK(gemma4_q4_k_m_expected_type("blk.7.attn_v.weight", &type) == 0 && type == 12);
    CHECK(gemma4_q4_k_m_expected_type("blk.8.ffn_down.weight", &type) == 0 && type == 12);
    /* Full layers have no v_proj. */
    CHECK(gemma4_q4_k_m_expected_type("blk.5.attn_v.weight", &type) == -1);
    CHECK(gemma4_q4_k_m_expected_type("blk.5.ffn_down.weight", &type) == 0 && type == 14);

    /* The policy must reproduce the real Q4_K_M artifact's histogram:
     * 353 Q4_K, 58 Q6_K (1 embedding + 30 ffn_down + 27 attn_v). */
    int q4 = 0, q6 = 0;
    for (int layer = 0; layer < GEMMA4_LAYERS; layer++) {
        char name[64];
        const char *suffixes[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                  "attn_output.weight", "ffn_gate.weight",
                                  "ffn_up.weight", "ffn_down.weight"};
        for (size_t s = 0; s < sizeof(suffixes) / sizeof(suffixes[0]); s++) {
            if (GEMMA4_IS_FULL(layer) && strcmp(suffixes[s], "attn_v.weight") == 0) continue;
            snprintf(name, sizeof(name), "blk.%d.%s", layer, suffixes[s]);
            CHECK(gemma4_q4_k_m_expected_type(name, &type) == 0);
            if (type == 12) q4++;
            else if (type == 14) q6++;
        }
    }
    CHECK(gemma4_q4_k_m_expected_type("token_embd.weight", &type) == 0);
    q6++; /* token_embd */
    CHECK(q4 == 353);
    CHECK(q6 == 58);
}

static void test_valid_manifest(void) {
    uint64_t total = 0;
    uint8_t *buf = build_manifest(&total);
    CHECK(buf != NULL);
    AOTTensorEntry *entries = (AOTTensorEntry *)(buf + sizeof(AOTWeightHeader));
    Gemma4ModelWeights model;
    CHECK(gemma4_map_weights(buf, (size_t)total, &model) == 0);
    int emb = find_entry(entries, "token_embd.weight");
    CHECK(emb >= 0);
    CHECK(model.token_embd.host_ptr == (void *)(buf + entries[emb].offset));
    CHECK(model.lm_head.host_ptr == model.token_embd.host_ptr); /* tied */
    CHECK(model.layers[0].wv.host_ptr != NULL);                 /* sliding */
    CHECK(model.layers[5].wv.host_ptr == NULL);                 /* full: no v_proj */
    CHECK(model.layers[59].w_down.size_bytes == (uint64_t)GEMMA4_HIDDEN * GEMMA4_MLP * 2);
    CHECK(model.layers[5].wq.size_bytes == (uint64_t)GEMMA4_HEADS * GEMMA4_FULL_HEAD_DIM * GEMMA4_HIDDEN * 2);
    free(buf);
}

static void test_rejections(void) {
    uint64_t total = 0;
    uint8_t *buf = build_manifest(&total);
    CHECK(buf != NULL);
    AOTWeightHeader *header = (AOTWeightHeader *)buf;
    AOTTensorEntry *entries = (AOTTensorEntry *)(buf + sizeof(AOTWeightHeader));
    Gemma4ModelWeights model;

    /* Bad magic. */
    header->magic[0] = 'X';
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    header->magic[0] = 'A';

    /* Wrong tensor count. */
    header->num_tensors = 831;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    header->num_tensors = 832;

    /* Matrix stored as F32. */
    int q = find_entry(entries, "blk.0.attn_q.weight");
    entries[q].ggml_type = 0;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    entries[q].ggml_type = 1;

    /* Norm stored as F16. */
    int norm = find_entry(entries, "blk.0.attn_norm.weight");
    entries[norm].ggml_type = 1;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    entries[norm].ggml_type = 0;

    /* Wrong payload size. */
    entries[q].size_bytes -= 2;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    entries[q].size_bytes += 2;

    /* Misaligned offset. */
    entries[q].offset += 1;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    entries[q].offset -= 1;

    /* Out of bounds. */
    entries[q].offset = total;
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    /* Rebuild cleanly for the remaining checks. */
    free(buf);
    buf = build_manifest(&total);
    CHECK(buf != NULL);
    entries = (AOTTensorEntry *)(buf + sizeof(AOTWeightHeader));

    /* Duplicate name (also leaves the original tensor missing). */
    int v = find_entry(entries, "blk.1.attn_v.weight");
    strncpy(entries[v].name, "blk.0.attn_v.weight", sizeof(entries[v].name) - 1);
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    free(buf);
    buf = build_manifest(&total);
    CHECK(buf != NULL);
    entries = (AOTTensorEntry *)(buf + sizeof(AOTWeightHeader));

    /* attn_v smuggled onto a full layer. */
    int any_v = find_entry(entries, "blk.0.attn_v.weight");
    strncpy(entries[any_v].name, "blk.5.attn_v.weight", sizeof(entries[any_v].name) - 1);
    EXPECT_MAP_FAIL(buf, (size_t)total, &model);
    free(buf);
}

int main(void) {
    test_geometry();
    test_q4_k_m_policy();
    test_valid_manifest();
    test_rejections();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_gemma4_weights: all checks passed\n");
    return 0;
}