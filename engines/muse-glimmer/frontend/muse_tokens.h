#ifndef MUSE_TOKENS_H
#define MUSE_TOKENS_H

#include <stdint.h>

#include "ananke_vocab.h"

uint32_t control_tokenize(const char* text, int text_len);
/* Decodes ordinary token bytes and emits a control/special token by name. */
void print_token(uint32_t token_id, const AOTVocabHeader* header,
                 const uint32_t* offset_table, const uint8_t* string_pool, int color);
void print_flush(void);

#endif
