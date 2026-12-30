#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <stdatomic.h>
#include <ctype.h>
#include <sys/mman.h>
#include "input_protocol.h"
#include "qwen_tokens.h"
#include "qwen_model_config.h"
#include "moirae_bpe.h"
#include "moirae_chat_templates.h"
#ifdef MOIRAE_HISTORY_CHECKPOINT
#include "mamba_checkpoint.h"
#endif

/*
 * The input frontend of every BPE model (Qwen, Granite, DeepSeek, Kanana, BitNet, Falcon3, Jamba,
 * Zamba2, Mamba-Codestral). The protocol is in input_protocol.h; this file holds what differs per
 * model: the vocabulary, the control tokens (qwen_tokens.h), the chat template, and the history
 * policy.
 */

void* map_readonly_aot_file(const char* filepath, size_t* out_size);

typedef struct {
    void* map;
    size_t size;
    void* work;       /* the tokenizer's working memory: an anonymous mapping, untouched until used */
    size_t work_size;
} QwenVocabulary;

uint32_t decimal_tokenize(const char* text, int text_len) {
	uint32_t token_id = 0;
	for(int i = 0; i < text_len && '0' <= text[i] && text[i] <= '9'; i++) {
		token_id *= 10;
		token_id += text[i] - '0';
	}
	return token_id;
}

/* Appends the token of a template segment; an unknown name (0) adds nothing. False when the array is full. */
static int add_template_token(uint32_t* ids, int* count, uint32_t id) {
    if (id == 0) return 1;
    if (*count >= MOIRAE_ACTIVE_CONTEXT_LIMIT) return 0;
    ids[(*count)++] = id;
    return 1;
}

#if MOIRAE_QWEN3_5_CHAT_TEMPLATE
#include "qwen3_5_input_images.h"
#endif

static SubmitResult too_long(void) {
    fprintf(stderr, "[Input Frontend] Prompt exceeds the context window.\n");
    return SUBMIT_REJECTED;
}

/* Applies the chat template to the user's text, tokenizes it, appends it to
 * the session history and notifies the backend. */
static SubmitResult submit_prompt(const InputModel* model, uint64_t session_id,
                                  const char* user_text, size_t user_length) {
    const QwenVocabulary* vocabulary = model->data;
    void* vocab_map = vocabulary->map;
    size_t vocab_size = vocabulary->size;
    // Format prompts with control tokens kept out of user-provided text. The
    // templates are filled with a lone STX where the user's text belongs, and
    // the text, which may hold any byte, is spliced in afterwards.
    const char* prompt = "\x02";
    /* The template around the user's text takes less than 4 KB. */
    static char formatted_prompt[INPUT_MAX_TEXT + 4096];
    const size_t formatted_capacity = sizeof(formatted_prompt);
#if MOIRAE_FALCON3_CHAT_TEMPLATE
    /* Falcon3's role markers are ordinary text, not control tokens, and it has no BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_FALCON3, prompt);
#elif MOIRAE_BITNET_CHAT_TEMPLATE
    /* BitNet's template has no role tokens; BOS is added as in the model card's usage. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_BITNET, prompt);
#elif MOIRAE_JAMBA_CHAT_TEMPLATE
    /* Jamba v0.1 is a base model with no chat template: the text is continued after BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_JAMBA, prompt);
#elif MOIRAE_ZAMBA2_CHAT_TEMPLATE
    /* ChatML without a system turn; <|im_start|> is also the model's BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_ZAMBA2, prompt);
#elif MOIRAE_QWEN3_5_CHAT_TEMPLATE
    /* Qwen3.8: the reasoning-effort system turn, then the user turn and an opened <think> block. Qwen3.5 (2)
     * has no system turn. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
#if MOIRAE_QWEN3_5_CHAT_TEMPLATE == 2
            MOIRAE_CHAT_TEMPLATE_QWEN3_5_V35, prompt);
#else
            MOIRAE_CHAT_TEMPLATE_QWEN3_5, prompt);
#endif
#elif MOIRAE_DEVSTRAL_CHAT_TEMPLATE
    /* Devstral 2 (Tekken): the chat template's default system prompt, then [INST] user text [/INST]. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_DEVSTRAL, prompt);
#elif MOIRAE_MISTRAL_CHAT_TEMPLATE
    /* Mistral v3 instruct layout: <s>[INST] user text [/INST]. The tokenizer puts
     * the space before the text; none follows it. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_MISTRAL, prompt);
#elif MOIRAE_GRANITE_H_CHAT_TEMPLATE
    /* Granite 4.0 role markers with the default system message from the model's chat template. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_GRANITE_H, prompt);
#elif MOIRAE_GRANITE_CHAT_TEMPLATE
    /* ChatML with the empty system block the model's chat template always emits. */
#if MOIRAE_GRANITE_THINKING
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_GRANITE_THINKING, prompt);
#else
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_GRANITE "\x1D""</think>""\x1A" "\x03", prompt);
#endif
#elif MOIRAE_KANANA_CHAT_TEMPLATE
    /* ChatML without a default system message, as in the model's chat template. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_KANANA, prompt);
#elif MOIRAE_GEMMA_CHAT_TEMPLATE
    /* Gemma 4 canonical template, thinking off: BOS, user turn, model turn
     * opening with an empty thought channel. */
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_GEMMA, prompt);
#elif MOIRAE_DEEPSEEK_V2_CHAT_TEMPLATE
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_DEEPSEEK_V2, prompt);
#elif MOIRAE_DEEPSEEK_CHAT_TEMPLATE
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_DEEPSEEK, prompt);
#else
    int formatted_prompt_len = snprintf(formatted_prompt, formatted_capacity,
            MOIRAE_CHAT_TEMPLATE_QWEN, prompt);
#endif
    if (formatted_prompt_len < 0 || (size_t)formatted_prompt_len >= formatted_capacity) {
        fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
        return SUBMIT_REJECTED;
    }
    char* slot = memchr(formatted_prompt + 1, STX, (size_t)formatted_prompt_len - 1);
    if (!slot || (size_t)formatted_prompt_len - 1 + user_length >= formatted_capacity) {
        fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
        return SUBMIT_REJECTED;
    }
    /* The user's text occupies [user_begin, user_end) and is never parsed for framing. */
    int user_begin = (int)(slot - formatted_prompt), user_end = user_begin + (int)user_length;
    memmove(slot + user_length, slot + 1, (size_t)(formatted_prompt_len - user_begin - 1));
    memcpy(slot, user_text, user_length);
    formatted_prompt_len += (int)user_length - 1;

    // 3. Tokenize Formatted Prompt
    static uint32_t token_ids[MOIRAE_ACTIVE_CONTEXT_LIMIT];
	char state = SOH;
	int token_count = 0;
	int i;
	for(i = 0; i < formatted_prompt_len && STX != formatted_prompt[i]; i++); 
	for(int text_len = 0; ETX != state && i < formatted_prompt_len; i++) {
		char* text;
		if (i >= user_begin && i < user_end) {
			text_len++;
			continue;
		}
		switch(formatted_prompt[i]) {
		case STX:
			state = STX;
			break;
		case ETX:
			if (0 < text_len) {
				text = formatted_prompt + i - text_len;
				switch (state) {
				case STX:
				case RS:
					{
						int added = moirae_bpe_tokenize(vocab_map, vocab_size, text, text_len,
						                                token_ids + token_count,
						                                MOIRAE_ACTIVE_CONTEXT_LIMIT - token_count,
						                                vocabulary->work, vocabulary->work_size);
						if (added < 0) return SUBMIT_REJECTED;
						token_count += added;
					}
					break;
				case GS:
					if (!add_template_token(token_ids, &token_count, control_tokenize(text, text_len))) return too_long();
					break;
				case US:
					if (!add_template_token(token_ids, &token_count, decimal_tokenize(text, text_len))) return too_long();
					break;
				default:
					break;
				}
			}
			state = ETX;
			break;
		case SUB:
			text = formatted_prompt + i - text_len;
			switch(state) {
			case GS:
				if (!add_template_token(token_ids, &token_count, control_tokenize(text, text_len))) return too_long();
				break;
			case RS:
				{
						int added = moirae_bpe_tokenize(vocab_map, vocab_size, text, text_len,
						                                token_ids + token_count,
						                                MOIRAE_ACTIVE_CONTEXT_LIMIT - token_count,
						                                vocabulary->work, vocabulary->work_size);
						if (added < 0) return SUBMIT_REJECTED;
						token_count += added;
					}
				break;
			case US:
				if (!add_template_token(token_ids, &token_count, decimal_tokenize(text, text_len))) return too_long();
				break;
			}
			state = STX;
			text_len = 0;
			break;
		case GS: 
			state = GS; 
			text_len = 0;
			break;
		case RS: 
			state = RS; 
			text_len = 0;
			break;
		case US: 
			state = US; 
			text_len = 0; 
			break;
		default: 
			text_len++; 
			break;
		}
	}

    fprintf(stderr, "[Input Frontend] Tokenized %d tokens.\n", token_count);
    return submit_tokens(model, session_id, token_ids, token_count, -1);
}

static int qwen_tokenize(const InputModel* model, const char* text, size_t n, uint32_t* out, size_t room) {
    const QwenVocabulary* vocabulary = model->data;
    return moirae_bpe_tokenize(vocabulary->map, vocabulary->size, text, (int)n, out, (uint32_t)room,
                               vocabulary->work, vocabulary->work_size);
}

static int qwen_control(const InputModel* model, const char* name, size_t n, uint32_t* out, size_t room) {
    (void)model;
    uint32_t id = control_tokenize(name, (int)n);
    if (id == 0 || room == 0) return 0;
    out[0] = id;
    return 1;
}

#ifdef MOIRAE_HISTORY_CHECKPOINT
/* Mamba-Codestral: once the backend saved its state covering the whole history, start over. */
static int qwen_rebase(const InputModel* model, uint64_t session_id, const QwenSession* session,
                       uint64_t start, uint64_t end) {
    (void)model;
    return start == 0 && mamba_checkpoint_covers(session_id, atomic_load(&session->metadata->history_epoch), end);
}
#endif

static int qwen_open(InputModel* model) {
    static QwenVocabulary vocabulary;
    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;
    char vocab_path[4096];
#ifndef MOIRAE_VOCAB_AOT_FILE
#define MOIRAE_VOCAB_AOT_FILE "qwen_vocab_aot.bin"
#endif
    int length = snprintf(vocab_path, sizeof(vocab_path),
                          "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/" MOIRAE_VOCAB_AOT_FILE, moirae_root);
    if (length < 0 || (size_t)length >= sizeof(vocab_path)) {
        fprintf(stderr, "[Input Frontend] AOT vocabulary path is too long.\n");
        return 1;
    }
    vocabulary.map = map_readonly_aot_file(vocab_path, &vocabulary.size);
    if (!vocabulary.map) {
        fprintf(stderr, "[Input Frontend] Failed to map AOT vocab from %s.\n", vocab_path);
        return 1;
    }
    /* Room for the longest text a message may hold; the pages cost nothing until a prompt uses them. */
    vocabulary.work_size = ANANKE_BPE_WORK_SIZE(INPUT_MAX_TEXT);
    vocabulary.work = mmap(NULL, vocabulary.work_size, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANON, -1, 0);
    if (vocabulary.work == MAP_FAILED) {
        fprintf(stderr, "[Input Frontend] Cannot map %zu bytes of tokenizer memory.\n", vocabulary.work_size);
        return 1;
    }
    model->data = &vocabulary;
    model->vocab_size = ((const AOTVocabHeader*)vocabulary.map)->vocab_size;
    model->max_text = INPUT_MAX_TEXT;
    return 0;
}

int main(int argc, char** argv) {
    InputModel model = {
        .tokenize = qwen_tokenize,
        .control = qwen_control,
        .submit_text = submit_prompt,
#if MOIRAE_QWEN3_5_CHAT_TEMPLATE
        .image = q35_input_image,
        .commit_images = q35_input_commit,
        .begin_message = q35_forget_images,
#endif
#ifdef MOIRAE_HISTORY_CHECKPOINT
        .rebase = qwen_rebase,
#endif
        .open = qwen_open,
    };
    return input_protocol_main(argc, argv, &model);
}
