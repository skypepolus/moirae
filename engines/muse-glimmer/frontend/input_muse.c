#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "ananke_tokenizer.h"
#include "input_protocol.h"
#include "moirae_chat_templates.h"
#include "muse_tokens.h"
#include "qwen_model_config.h"

void *map_readonly_aot_file(const char *filepath, size_t *out_size);

#include "muse_input_images.h"

typedef struct {
    void *map;
    size_t size;
    void *work;
    size_t work_size;
} MuseVocabulary;

enum {
    MUSE_AOT_TEXT_VOCAB = 200000,
    MUSE_MODEL_VOCAB = 202048,
};

static int append_control(const MuseVocabulary *vocabulary, uint32_t *out, size_t capacity,
                          size_t *count, const char *name) {
    (void)vocabulary;
    uint32_t token = control_tokenize(name, (int)strlen(name));
    if (!token) {
        fprintf(stderr, "[Muse Input] Unknown control token: %s\n", name);
        return -1;
    }
    if (*count >= capacity) return -1;
    out[(*count)++] = token;
    return 0;
}

static int append_text(const MuseVocabulary *vocabulary, uint32_t *out, size_t capacity,
                       size_t *count, const char *text, size_t length) {
    int added = ananke_bpe_tokenize(
        vocabulary->map, vocabulary->size, text, (int)length,
        out + *count, (uint32_t)(capacity - *count),
        vocabulary->work, vocabulary->work_size);
    if (added < 0) return -1;
    *count += (size_t)added;
    return 0;
}

static int append_user_text(const MuseVocabulary *vocabulary, uint32_t *out, size_t capacity,
                            size_t *count, const char *text, size_t length) {
    size_t from = 0;
    for (size_t i = 0; i < length;) {
        size_t matched = 0;
        const char *replacement = NULL;
        if (i + 2 <= length && !memcmp(text + i, "<|", 2)) {
            matched = 2;
            replacement = "< |";
        } else if (i + 7 <= length && !memcmp(text + i, "<image>", 7)) {
            matched = 7;
            replacement = "< image>";
        } else if (i + 7 <= length && !memcmp(text + i, "<video>", 7)) {
            matched = 7;
            replacement = "< video>";
        }
        if (!matched) {
            i++;
            continue;
        }
        if (append_text(vocabulary, out, capacity, count, text + from, i - from) ||
            append_text(vocabulary, out, capacity, count, replacement, strlen(replacement)))
            return -1;
        i += matched;
        from = i;
    }
    return append_text(vocabulary, out, capacity, count, text + from, length - from);
}

static SubmitResult submit_prompt(const InputModel *model, uint64_t session_id,
                                  const char *user_text, size_t user_length) {
    const MuseVocabulary *vocabulary = model->data;
    static uint32_t token_ids[MOIRAE_ACTIVE_CONTEXT_LIMIT];
    size_t count = 0;

#define CONTROL(name) \
    do { \
        if (append_control(vocabulary, token_ids, MOIRAE_ACTIVE_CONTEXT_LIMIT, &count, name)) \
            return SUBMIT_REJECTED; \
    } while (0)
#define TEXT(value) \
    do { \
        static const char text[] = value; \
        if (append_text(vocabulary, token_ids, MOIRAE_ACTIVE_CONTEXT_LIMIT, &count, \
                        text, sizeof(text) - 1)) \
            return SUBMIT_REJECTED; \
    } while (0)

    CONTROL("<|begin_of_text|>");
    CONTROL("<|start|>");
    TEXT("system");
    CONTROL("<|message|>");
    TEXT(MOIRAE_MUSE_DEFAULT_SYSTEM);
    CONTROL("<|eot|>");
    CONTROL("<|start|>");
    TEXT("user");
    CONTROL("<|message|>");
    if (append_user_text(vocabulary, token_ids, MOIRAE_ACTIVE_CONTEXT_LIMIT, &count,
                         user_text, user_length))
        return SUBMIT_REJECTED;
    CONTROL("<|eot|>");
    CONTROL("<|start|>");
    TEXT("assistant");

#undef TEXT
#undef CONTROL
    return submit_tokens(model, session_id, token_ids, (int)count, -1);
}

static int muse_tokenize(const InputModel *model, const char *text, size_t n,
                         uint32_t *out, size_t room) {
    const MuseVocabulary *vocabulary = model->data;
    return ananke_bpe_tokenize(
        vocabulary->map, vocabulary->size, text, (int)n, out, (uint32_t)room,
        vocabulary->work, vocabulary->work_size);
}

static int muse_control(const InputModel *model, const char *name, size_t n,
                        uint32_t *out, size_t room) {
    (void)model;
    uint32_t token = control_tokenize(name, (int)n);
    if (!token || !room) return 0;
    out[0] = token;
    return 1;
}

static int muse_open(InputModel *model) {
    static MuseVocabulary vocabulary;
    char root[4096], path[4096];
    if (moirae_path(root, sizeof(root))) return 1;
    int length = snprintf(
        path, sizeof(path), "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/muse_vocab_aot.bin", root);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "[Muse Input] AOT vocabulary path is too long.\n");
        return 1;
    }
    vocabulary.map = map_readonly_aot_file(path, &vocabulary.size);
    if (!vocabulary.map) return 1;
    const AOTVocabHeader *header = vocabulary.map;
    if (header->vocab_size != MUSE_AOT_TEXT_VOCAB) {
        fprintf(stderr, "[Muse Input] %s has %u text tokens, expected %u.\n",
                path, header->vocab_size, MUSE_AOT_TEXT_VOCAB);
        munmap(vocabulary.map, vocabulary.size);
        vocabulary.map = NULL;
        return 1;
    }
    vocabulary.work_size = ANANKE_BPE_WORK_SIZE(INPUT_MAX_TEXT);
    vocabulary.work = mmap(
        NULL, vocabulary.work_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (vocabulary.work == MAP_FAILED) {
        fprintf(stderr, "[Muse Input] Cannot map tokenizer work memory.\n");
        munmap(vocabulary.map, vocabulary.size);
        vocabulary.map = NULL;
        return 1;
    }
    model->data = &vocabulary;
    model->vocab_size = MUSE_MODEL_VOCAB;
    model->max_text = INPUT_MAX_TEXT;
    return 0;
}

int main(int argc, char **argv) {
    InputModel model = {
        .tokenize = muse_tokenize,
        .control = muse_control,
        .submit_text = submit_prompt,
        .image = muse_input_image,
        .commit_images = muse_commit_images,
        .begin_message = muse_forget_images,
        .open = muse_open,
    };
    return input_protocol_main(argc, argv, &model);
}
