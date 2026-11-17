#ifndef QWEN_TOKENS_H
#define QWEN_TOKENS_H

#include <stdint.h>

#include "shm_ipc_protocol.h"

uint32_t control_tokenize(const char* text, int text_len);
/* Writes a token's text to standard output. A control token is written as
 * GS name SUB, or as coloured text when `color` is set. A byte of ordinary
 * text that the protocol reserves is written as RS byte SUB. */
void print_token(uint32_t token_id, const AOTVocabHeader* header,
                 const uint32_t* offset_table, const uint8_t* string_pool, int color);

#endif
