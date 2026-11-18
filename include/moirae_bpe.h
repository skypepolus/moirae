#ifndef MOIRAE_BPE_H
#define MOIRAE_BPE_H

#include <stddef.h>
#include <stdint.h>

/* Longest text, in bytes, accepted by one call. */
#define MOIRAE_BPE_MAX_TEXT 16384

/*
 * Tokenizes UTF-8 text with the pre-tokenizer rules and BPE merges stored in a
 * version 2 AOT vocabulary (see ../ananke/tools/qwen_export/bpe_tokenizer_aot.py).
 * Returns the number of tokens written, or -1 after printing an error.
 * Uses static working memory: not reentrant.
 */
int moirae_bpe_tokenize(const void *vocab_map, size_t vocab_size, const char *text,
                        int text_len, uint32_t *token_out, uint32_t max_tokens);

#endif
