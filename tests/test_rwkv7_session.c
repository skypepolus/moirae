#include "rwkv7_session.h"
#include "qwen_session.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t argmax(const float *logits, uint32_t count) {
    uint32_t result = 0;
    for (uint32_t index = 1; index < count; ++index)
        if (logits[index] > logits[result]) result = index;
    return result;
}

static void state_equal(
    const Rwkv7ModelState *left, const Rwkv7ModelState *right,
    const Rwkv7ModelConfig *config
) {
    size_t vectors =
        (size_t)config->num_layers * config->hidden_size;
    size_t matrices =
        vectors * config->head_dim;
    assert(left->seen_tokens == right->seen_tokens);
    assert(memcmp(left->channel, right->channel,
                  vectors * sizeof(float)) == 0);
    assert(memcmp(left->time, right->time,
                  vectors * sizeof(float)) == 0);
    assert(memcmp(left->wkv, right->wkv,
                  matrices * sizeof(float)) == 0);
    assert(memcmp(left->first_value, right->first_value,
                  (size_t)config->hidden_size * sizeof(float)) == 0);
}

static void write_test_aot(const char *path, unsigned char weight) {
    const char metadata[] =
        "{\"source_model_sha256\":\""
        "0000000000000000000000000000000000000000000000000000000000000000\","
        "\"hidden_size\":4,\"intermediate_size\":8,\"num_heads\":1,"
        "\"head_dim\":4,\"vocab_size\":16,\"num_hidden_layers\":1,"
        "\"decay_low_rank_dim\":1,\"a_low_rank_dim\":1,"
        "\"gate_low_rank_dim\":1,\"v_low_rank_dim\":1,\"norm_eps\":0.00001,"
        "\"tensors\":[{\"name\":\"example\",\"offset\":2048,\"type\":\"fp16\"}]}";
    unsigned char bytes[4096] = {0};
    uint64_t offset = 64, size = sizeof(metadata) - 1;
    memcpy(bytes, "RWKVAOT7", 8);
    memcpy(bytes + 16, &offset, sizeof(offset));
    memcpy(bytes + 24, &size, sizeof(size));
    memcpy(bytes + offset, metadata, size);
    bytes[2048] = weight;
    FILE *file = fopen(path, "wb");
    assert(file);
    assert(fwrite(bytes, sizeof(bytes), 1, file) == 1);
    memset(bytes, 0, sizeof(bytes));
    bytes[sizeof(bytes) - 1] = weight;
    for (size_t index = 0; index < 128; ++index)
        assert(fwrite(bytes, sizeof(bytes), 1, file) == 1);
    assert(fclose(file) == 0);
}

static void test_aot_identity(Rwkv7Metal *metal, uint64_t session_id,
                              const char *home) {
    char first_path[4096], same_path[4096], different_path[4096];
    assert(snprintf(first_path, sizeof(first_path), "%s/first.aot", home) > 0);
    assert(snprintf(same_path, sizeof(same_path), "%s/same.aot", home) > 0);
    assert(snprintf(different_path, sizeof(different_path),
                    "%s/different.aot", home) > 0);
    write_test_aot(first_path, 1);
    write_test_aot(same_path, 1);
    write_test_aot(different_path, 2);
    Rwkv7Model *first = rwkv7_model_open(metal, first_path);
    Rwkv7Model *same = rwkv7_model_open(metal, same_path);
    Rwkv7Model *different = rwkv7_model_open(metal, different_path);
    assert(first && same && different);
    const char *digest = rwkv7_model_fingerprint(first);
    assert(digest && strcmp(
        digest, "7ce2a3670e1fd6a0ebb49ed55741d749"
                "8cd27a8f868483b705d5e95ae9eca84d"
    ) == 0);
    assert(truncate(different_path, 2049) == 0);
    assert(rwkv7_model_fingerprint(different) == NULL);
    rwkv7_model_close(different);
    write_test_aot(different_path, 2);
    different = rwkv7_model_open(metal, different_path);
    assert(different);
    Rwkv7ModelState *state = rwkv7_model_state_create(first);
    Rwkv7ModelState *loaded = rwkv7_model_state_create(same);
    assert(state && loaded);
    state->seen_tokens = 7;
    state->channel[0] = 42.0f;
    assert(rwkv7_session_state_save(session_id, first, state) == 0);
    assert(rwkv7_session_state_load(session_id, same, loaded) == 0);
    state_equal(state, loaded, rwkv7_model_config(first));
    assert(rwkv7_session_state_load(session_id, different, loaded) < 0);
    state_equal(state, loaded, rwkv7_model_config(first));
    assert(truncate(first_path, 2049) == 0);
    assert(rwkv7_session_state_save(session_id, first, state) < 0);
    assert(rwkv7_session_state_load(session_id, same, loaded) == 0);
    state_equal(state, loaded, rwkv7_model_config(first));
    assert(rwkv7_session_state_remove(session_id) == 0);
    rwkv7_model_state_release(state);
    rwkv7_model_state_release(loaded);
    rwkv7_model_close(first);
    rwkv7_model_close(same);
    rwkv7_model_close(different);
    assert(unlink(first_path) == 0);
    assert(unlink(same_path) == 0);
    assert(unlink(different_path) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 3 || argc == 4);
    char home[] = "/tmp/moirae-rwkv-session.XXXXXX";
    assert(mkdtemp(home));
    assert(setenv("HOME", home, 1) == 0);

    Rwkv7Metal *metal = rwkv7_metal_init(argv[1]);
    assert(metal);
    Rwkv7Model *model = rwkv7_model_open(metal, argv[2]);
    assert(model);
    const Rwkv7ModelConfig *config = rwkv7_model_config(model);
    Rwkv7ModelState *continued = rwkv7_model_state_create(model);
    Rwkv7ModelState *restored = rwkv7_model_state_create(model);
    Rwkv7ModelState *mismatch = rwkv7_model_state_create(model);
    float *logits = malloc((size_t)config->vocab_size * sizeof(float));
    assert(continued && restored && mismatch && logits);

    QwenSession session;
    uint64_t session_id = 0;
    assert(qwen_session_create_unique(&session_id, &session) == 0);
    qwen_session_close(&session);
    assert(rwkv7_session_state_load(session_id, model, restored) == 1);

    assert(rwkv7_model_step(model, continued, 33155, logits) == 0);
    assert(rwkv7_model_step(model, continued, 40213, logits) == 0);
    assert(argmax(logits, config->vocab_size) == 45);
    assert(rwkv7_session_state_save(session_id, model, continued) == 0);
    assert(rwkv7_session_state_load(session_id, model, restored) == 0);
    state_equal(continued, restored, config);

    assert(rwkv7_model_step(model, continued, 45, logits) == 0);
    assert(argmax(logits, config->vocab_size) == 40213);
    assert(rwkv7_model_step(model, restored, 45, logits) == 0);
    assert(argmax(logits, config->vocab_size) == 40213);
    state_equal(continued, restored, config);

    if (argc == 4) {
        Rwkv7Metal *other_metal = rwkv7_metal_init(argv[1]);
        assert(other_metal);
        Rwkv7Model *other = rwkv7_model_open(other_metal, argv[3]);
        assert(other);
        Rwkv7ModelState *other_state = rwkv7_model_state_create(other);
        assert(other_state);
        other_state->seen_tokens = 99;
        other_state->channel[0] = 123.0f;
        assert(rwkv7_session_state_load(session_id, other, other_state) < 0);
        assert(other_state->seen_tokens == 99);
        assert(other_state->channel[0] == 123.0f);
        assert(rwkv7_session_state_save(session_id, other, other_state) == 0);
        assert(rwkv7_session_state_load(session_id, model, restored) < 0);
        state_equal(continued, restored, config);
        assert(rwkv7_session_state_save(session_id, model, continued) == 0);
        rwkv7_model_state_release(other_state);
        rwkv7_model_close(other);
        rwkv7_metal_release(other_metal);
    }

    char state_path[4096];
    assert(rwkv7_session_state_path(
        session_id, state_path, sizeof(state_path)
    ) == 0);
    struct stat state_stat;
    assert(stat(state_path, &state_stat) == 0);
    assert(truncate(state_path, state_stat.st_size - 1) == 0);
    assert(rwkv7_session_state_load(session_id, model, restored) < 0);
    state_equal(continued, restored, config);
    assert(rwkv7_session_state_save(session_id, model, continued) == 0);
    FILE *extra_file = fopen(state_path, "ab");
    assert(extra_file);
    assert(fputc(1, extra_file) != EOF);
    assert(fclose(extra_file) == 0);
    assert(rwkv7_session_state_load(session_id, model, restored) < 0);
    state_equal(continued, restored, config);
    assert(rwkv7_session_state_save(session_id, model, continued) == 0);
    FILE *state_file = fopen(state_path, "r+b");
    assert(state_file);
    Rwkv7StateHeader header;
    assert(fread(&header, sizeof(header), 1, state_file) == 1);
    header.aot_fingerprint[0] ^= 1;
    rewind(state_file);
    assert(fwrite(&header, sizeof(header), 1, state_file) == 1);
    assert(fclose(state_file) == 0);
    assert(rwkv7_session_state_load(session_id, model, mismatch) < 0);
    assert(rwkv7_session_state_save(session_id, model, continued) == 0);
    state_file = fopen(state_path, "r+b");
    assert(state_file);
    assert(fread(&header, sizeof(header), 1, state_file) == 1);
    memcpy(header.magic, "RWKVST01", 8);
    header.version = 1;
    rewind(state_file);
    assert(fwrite(&header, sizeof(header), 1, state_file) == 1);
    assert(fclose(state_file) == 0);
    assert(rwkv7_session_state_load(session_id, model, restored) < 0);
    state_equal(continued, restored, config);
    assert(rwkv7_session_state_remove(session_id) == 0);

    free(logits);
    rwkv7_model_state_release(continued);
    rwkv7_model_state_release(restored);
    rwkv7_model_state_release(mismatch);
    rwkv7_model_close(model);
    test_aot_identity(metal, session_id, home);
    rwkv7_metal_release(metal);
    puts("RWKV-7 session continuation and fingerprint checks passed");
    return 0;
}
