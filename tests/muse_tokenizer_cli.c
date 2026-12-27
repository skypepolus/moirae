/*
 * Tokenizer/de-tokenizer probe for Muse Glimmer's AOT vocabulary.
 *
 * encode: NUL-separated UTF-8 records in, one line of token IDs out.
 * decode: whitespace-separated token IDs in, decoded text out (control IDs
 *         are ANSI-coloured so a test can distinguish them from ordinary text).
 * control: newline-separated names in, one token ID per line out.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ananke_tokenizer.h"
#include "muse_tokens.h"

void *map_readonly_aot_file(const char *filepath, size_t *out_size);

static char *read_stdin(size_t *out_length) {
    size_t capacity = 1 << 16, length = 0;
    char *input = malloc(capacity);
    if (!input) return NULL;
    for (;;) {
        if (length == capacity) {
            capacity *= 2;
            char *larger = realloc(input, capacity);
            if (!larger) {
                free(input);
                return NULL;
            }
            input = larger;
        }
        size_t got = fread(input + length, 1, capacity - length, stdin);
        length += got;
        if (!got) break;
    }
    input[length] = 0;
    *out_length = length;
    return input;
}

static int encode(void *map, size_t map_size, char *input, size_t input_size) {
    static uint32_t tokens[4 * 1048576];
    static unsigned char work[ANANKE_BPE_WORK_SIZE(1048576)];
    for (size_t start = 0; start < input_size;) {
        const char *end = memchr(input + start, 0, input_size - start);
        size_t length = end ? (size_t)(end - (input + start)) : input_size - start;
        int count = ananke_bpe_tokenize(
            map, map_size, input + start, (int)length, tokens,
            sizeof(tokens) / sizeof(tokens[0]), work, sizeof(work));
        if (count < 0) return 1;
        for (int i = 0; i < count; ++i) printf(i ? " %u" : "%u", tokens[i]);
        putchar('\n');
        start += length + 1;
    }
    return 0;
}

static int controls(char *input) {
    const char *at = input;
    for (;;) {
        const char *end = strchr(at, '\n');
        size_t length = end ? (size_t)(end - at) : strlen(at);
        if (!length && !end) break;
        printf("%u\n", control_tokenize(at, (int)length));
        if (!end) break;
        at = end + 1;
    }
    return 0;
}

static int decode(void *map, size_t map_size, const char *input) {
    const AOTVocabHeader *header = map;
    const uint32_t *offsets = (const uint32_t *)((const uint8_t *)map + header->off_offset_table);
    const uint8_t *pool = (const uint8_t *)map + header->off_string_pool;
    uint32_t token;
    while (sscanf(input, " %u", &token) == 1) {
        print_token(token, header, offsets, pool, 1);
        while (*input && (*input < '0' || *input > '9')) ++input;
        while (*input >= '0' && *input <= '9') ++input;
    }
    print_flush();
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "encode") &&
                      strcmp(argv[1], "decode") &&
                      strcmp(argv[1], "control"))) {
        fprintf(stderr, "usage: %s encode|decode|control <muse-vocab-aot>\n", argv[0]);
        return 2;
    }
    size_t size = 0;
    void *map = map_readonly_aot_file(argv[2], &size);
    if (!map) return 1;
    size_t input_size;
    char *input = read_stdin(&input_size);
    if (!input) return 1;
    int result = !strcmp(argv[1], "encode") ? encode(map, size, input, input_size) :
        !strcmp(argv[1], "control") ? controls(input) : decode(map, size, input);
    free(input);
    return result;
}
