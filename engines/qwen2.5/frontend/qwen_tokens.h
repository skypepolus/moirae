#ifndef QWEN_TOKENS_H
#define QWEN_TOKENS_H

#include <stdint.h>

#include "shm_ipc_protocol.h"

uint32_t control_tokenize(const char* text, int text_len);
/* Writes a token's text to standard output. A control token is written as
 * GS name SUB, or as coloured text when `color` is set. Ordinary text is
 * written RS text SUB (bare when `color` is set) and a byte that is not text
 * as US \xXX SUB; the end of a token can hold back an incomplete UTF-8
 * character until the next call. */
void print_token(uint32_t token_id, const AOTVocabHeader* header,
                 const uint32_t* offset_table, const uint8_t* string_pool, int color);
/* Writes any held incomplete character as bytes. Call before a reply delimiter. */
void print_flush(void);

#endif
