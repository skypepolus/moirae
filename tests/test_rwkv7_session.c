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

int main(int argc, char **argv) {
    assert(argc == 3);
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

    char state_path[4096];
    assert(rwkv7_session_state_path(
        session_id, state_path, sizeof(state_path)
    ) == 0);
    FILE *state_file = fopen(state_path, "r+b");
    assert(state_file);
    Rwkv7StateHeader header;
    assert(fread(&header, sizeof(header), 1, state_file) == 1);
    header.source_fingerprint[0] ^= 1;
    rewind(state_file);
    assert(fwrite(&header, sizeof(header), 1, state_file) == 1);
    assert(fclose(state_file) == 0);
    assert(rwkv7_session_state_load(session_id, model, mismatch) < 0);
    assert(rwkv7_session_state_remove(session_id) == 0);

    free(logits);
    rwkv7_model_state_release(continued);
    rwkv7_model_state_release(restored);
    rwkv7_model_state_release(mismatch);
    rwkv7_model_close(model);
    rwkv7_metal_release(metal);
    puts("RWKV-7 session continuation and fingerprint checks passed");
    return 0;
}
