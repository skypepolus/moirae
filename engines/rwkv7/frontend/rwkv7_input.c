#include "ananke_rwkv_tokenizer.h"
#include "input_protocol.h"

#include <sys/mman.h>

/*
 * The RWKV-7 input frontend. The protocol is in input_protocol.h; this file holds the model's
 * tokenizer, its chat framing and its history policy.
 */

void *map_readonly_aot_file(const char *filepath, size_t *out_size);

typedef struct {
    const char *tokenizer_path;
    void *map;
    size_t size;
} RwkvTokenizer;

static int rwkv_tokenize(const InputModel *model, const char *text, size_t n,
                         uint32_t *out, size_t room) {
    const RwkvTokenizer *tokenizer = model->data;
    if (n > ananke_rwkv_max_text()) return -1;
    return ananke_rwkv_tokenize(tokenizer->map, tokenizer->size, text, (int)n, out, (uint32_t)room);
}

/*
 * RWKV has one special token, <|endoftext|> (0). The tool-call markers are ordinary text to the
 * model, but the output frontend reports them as control tokens, so they are accepted by name here.
 */
static int rwkv_control(const InputModel *model, const char *name, size_t n,
                        uint32_t *out, size_t room) {
    if (n == 13 && memcmp(name, "<|endoftext|>", 13) == 0) {
        if (room == 0) return 0;
        out[0] = 0;
        return 1;
    }
    if ((n == 11 && memcmp(name, "<tool_call>", 11) == 0) ||
        (n == 12 && memcmp(name, "</tool_call>", 12) == 0)) {
        int count = rwkv_tokenize(model, name, n, out, room);
        return count > 0 ? count : 0;
    }
    return 0;
}

/* The history is reset when it holds this many tokens at the next prompt. */
static uint64_t reset_threshold(uint64_t capacity) {
    const char *configured = getenv("MOIRAE_RWKV7_HISTORY_RESET_TOKENS");
    char *rest = NULL;
    unsigned long long value = configured ? strtoull(configured, &rest, 10) : 0;
    if (configured && rest != configured && *rest == '\0' && value > 0)
        return value < capacity ? value : capacity;
    return capacity / 2 ? capacity / 2 : 1;
}

/*
 * The backend saves its state after every reply, so once the history is half full its tokens are
 * only a transcript: the state already covers all of them. The backend sees the new epoch and
 * keeps the state it has.
 */
static int rwkv_rebase(const InputModel *model, uint64_t session_id, const QwenSession *session,
                       uint64_t start, uint64_t end) {
    (void)model;
    (void)session_id;
    return start == 0 &&
           end >= reset_threshold(atomic_load(&session->metadata->history_capacity));
}

static SubmitResult rwkv_submit_text(const InputModel *model, uint64_t session_id,
                                     const char *text, size_t n) {
    static uint32_t tokens[QWEN_SESSION_CONTEXT_LIMIT + 1];
    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) return SUBMIT_REJECTED;
    int fresh = atomic_load(&session.metadata->end_offset) == 0;
    qwen_session_close(&session);

    /* The previous reply's end-of-text token is not kept in history, so a later turn starts with a gap. */
    static char* framed;
    const size_t framed_capacity = (size_t)ananke_rwkv_max_text() + 1;
    if (!framed && !(framed = malloc(framed_capacity))) return SUBMIT_REJECTED;
    int length = snprintf(framed, framed_capacity, "%sUser: %.*s\n\nAssistant: <think></think",
                          fresh ? "" : "\n\n", (int)n, text);
    if (length < 0 || (size_t)length >= framed_capacity) {
        fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
        return SUBMIT_REJECTED;
    }
    int prefix = fresh ? 1 : 0;  /* a new history starts with <|endoftext|> */
    tokens[0] = 0;
    int count = rwkv_tokenize(model, framed, (size_t)length, tokens + prefix,
                              QWEN_SESSION_CONTEXT_LIMIT - (size_t)prefix);
    if (count < 0) return SUBMIT_REJECTED;
    fprintf(stderr, "[Input Frontend] Tokenized %d tokens.\n", prefix + count);
    return submit_tokens(model, session_id, tokens, prefix + count, fresh);
}

static int rwkv_option(InputModel *model, int argc, char **argv, int *i) {
    RwkvTokenizer *tokenizer = model->data;
    if (strcmp(argv[*i], "--tokenizer") == 0 && *i + 1 < argc) {
        tokenizer->tokenizer_path = argv[++*i];
        return 1;
    }
    return 0;
}

static int rwkv_open(InputModel *model) {
    RwkvTokenizer *tokenizer = model->data;
    if (!tokenizer->tokenizer_path) {
        fprintf(stderr, "[Input Frontend] --tokenizer <aot> is required.\n");
        return 1;
    }
    tokenizer->map = map_readonly_aot_file(tokenizer->tokenizer_path, &tokenizer->size);
    if (!tokenizer->map) return 1;
    model->vocab_size = ananke_rwkv_vocab_size(tokenizer->map, tokenizer->size);
    /* The tokenizer also takes the template around the text. */
    model->max_text = (size_t)ananke_rwkv_max_text() - ANANKE_RWKV_TEMPLATE_ROOM;
    if (!model->vocab_size) {
        fprintf(stderr, "[Input Frontend] %s is not an RWKV tokenizer.\n", tokenizer->tokenizer_path);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    RwkvTokenizer tokenizer = {0};
    InputModel model = {
        .tokenize = rwkv_tokenize,
        .control = rwkv_control,
        .submit_text = rwkv_submit_text,
        .rebase = rwkv_rebase,
        .option = rwkv_option,
        .options_usage = " --tokenizer <aot>",
        .open = rwkv_open,
        .data = &tokenizer,
    };
    return input_protocol_main(argc, argv, &model);
}
