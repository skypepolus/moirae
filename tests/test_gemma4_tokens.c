/* Unit tests for the Gemma 4 31B control-token table
 * (engines/gemma-4-31b/frontend/gemma_tokens.c): the turn/channel
 * markers the chat template emits, plus print_token framing. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "qwen_tokens.h"
#include "ananke_vocab.h"

static int failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                    \
        }                                                                  \
    } while (0)

#define CHECK_ID(text, want)                                               \
    do {                                                                   \
        uint32_t got = control_tokenize((text), (int)strlen(text));        \
        if (got != (uint32_t)(want)) {                                     \
            fprintf(stderr, "FAIL %s:%d: control_tokenize(%s) = %u, want %u\n", \
                    __FILE__, __LINE__, (text), got, (uint32_t)(want));    \
            failures++;                                                    \
        }                                                                  \
    } while (0)

static void test_control_tokenize(void) {
    CHECK_ID("<bos>", 2);
    CHECK_ID("<eos>", 1);
    CHECK_ID("<pad>", 0);
    CHECK_ID("<unk>", 3);
    CHECK_ID("<|turn>", 105);
    CHECK_ID("<turn|>", 106);
    CHECK_ID("<|channel>", 100);
    CHECK_ID("<channel|>", 101);
    CHECK_ID("<|think|>", 98);
    CHECK_ID("<|tool>", 46);
    CHECK_ID("<tool|>", 47);
    /* Ordinary text and near-misses are not control tokens. */
    CHECK(control_tokenize("user", 4) == 0);
    CHECK(control_tokenize("<turn>", 6) == 0);
    CHECK(control_tokenize("<|turn>", 8) == 0);
    CHECK(control_tokenize("< |turn", 7) == 0);
    CHECK(control_tokenize("<bos> ", 6) == 0);
}

/* Capture print_token's output on stdout via a pipe. */
static void capture_print_token(uint32_t token_id, AOTVocabHeader *header,
                                const uint32_t *offsets, const uint8_t *pool,
                                int color, char *out, size_t out_size) {
    int fds[2];
    if (pipe(fds) != 0) {
        fprintf(stderr, "pipe failed\n");
        exit(1);
    }
    fflush(stdout);
    int saved = dup(fileno(stdout));
    dup2(fds[1], fileno(stdout));
    close(fds[1]);
    print_token(token_id, header, offsets, pool, color);
    fflush(stdout);
    dup2(saved, fileno(stdout));
    close(saved);
    ssize_t n = read(fds[0], out, out_size - 1);
    close(fds[0]);
    out[n < 0 ? 0 : n] = '\0';
}

static void test_print_token(void) {
    /* Ordinary tokens 200 = "ab", 201 = "c"; pool entries are
     * NUL-terminated, as print_token drops the last byte. */
    AOTVocabHeader header;
    memset(&header, 0, sizeof(header));
    header.vocab_size = 202;
    header.string_pool_size = 5; /* "ab\0" + "c\0" */
    uint32_t offsets[202];
    for (uint32_t i = 0; i < 200; i++) offsets[i] = 0;
    offsets[200] = 0;
    offsets[201] = 3;
    const uint8_t pool[] = {'a', 'b', 0, 'c', 0};
    char out[64];

    capture_print_token(105, &header, offsets, pool, 0, out, sizeof(out));
    CHECK(strcmp(out, "\x1D" "<|turn>" "\x1A") == 0);

    capture_print_token(200, &header, offsets, pool, 0, out, sizeof(out));
    CHECK(strcmp(out, "\x1E" "ab" "\x1A") == 0);

    capture_print_token(201, &header, offsets, pool, 0, out, sizeof(out));
    CHECK(strcmp(out, "\x1E" "c" "\x1A") == 0);
}

int main(void) {
    test_control_tokenize();
    test_print_token();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_gemma4_tokens: all checks passed\n");
    return 0;
}