#ifndef QWEN_TOKENS_H
#define QWEN_TOKENS_H

#include <stdint.h>

#include "shm_ipc_protocol.h"

uint32_t control_tokenize(const char* text, int text_len);
void print_token(uint32_t token_id, const AOTVocabHeader* header,
                 const uint32_t* offset_table, const uint8_t* string_pool);

#endif
