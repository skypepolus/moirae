/*
 * Test helper: tokenizes NUL-separated UTF-8 records from stdin with an AOT
 * vocabulary and prints one line of token IDs per record ("ERROR" on failure).
 * Used by tests/test_bpe_tokenizer.py to compare against the reference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "moirae_bpe.h"

void *map_readonly_aot_file(const char *filepath, size_t *out_size);

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <vocab-aot> [work-bytes] < records\n", argv[0]);
        return 2;
    }
    size_t vocab_size = 0;
    void *vocab = map_readonly_aot_file(argv[1], &vocab_size);
    if (!vocab) return 1;

    size_t capacity = 1 << 20, length = 0;
    char *input = malloc(capacity);
    for (size_t got; input && (got = fread(input + length, 1, capacity - length, stdin)) > 0;) {
        length += got;
        if (length == capacity) input = realloc(input, capacity *= 2);
    }
    if (!input) return 1;

    static uint32_t tokens[4 * MOIRAE_BPE_MAX_TEXT];
    static unsigned char work[ANANKE_BPE_WORK_SIZE(MOIRAE_BPE_MAX_TEXT)];
    /* A smaller working buffer than the build allows, to check that long text fails and never overruns. */
    size_t work_size = argc == 3 ? (size_t)strtoull(argv[2], NULL, 10) : sizeof(work);
    if (work_size > sizeof(work)) work_size = sizeof(work);
    for (size_t start = 0; start < length;) {
        const char *end = memchr(input + start, 0, length - start);
        size_t record = end ? (size_t)(end - (input + start)) : length - start;
        int count = record > MOIRAE_BPE_MAX_TEXT ? -1 :
            moirae_bpe_tokenize(vocab, vocab_size, input + start, (int)record, tokens,
                                sizeof(tokens) / sizeof(tokens[0]), work, work_size);
        if (count < 0) {
            puts("ERROR");
        } else {
            for (int i = 0; i < count; ++i) printf(i ? " %u" : "%u", tokens[i]);
            putchar('\n');
        }
        start += record + 1;
    }
    return 0;
}
