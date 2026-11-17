#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <stdatomic.h>
#include <ctype.h>
#include "shm_ipc_protocol.h"
#include "qwen_session.h"
#include "qwen_tokens.h"
#include "qwen_model_config.h"
#include "moirae_bpe.h"

// External declarations from shared utilities
void* map_readonly_aot_file(const char* filepath, size_t* out_size);
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);

/*
 * Control characters of the prompt transport.
 *
 * Inside the frontend a prompt is a message STX ... ETX whose segments start
 * with GS (a control token by name), RS (plain text) or US (a token ID in
 * decimal) and end with SUB. The frontend builds that message from the user's
 * text and the model's chat template, so user text must not contain any of
 * these bytes as such: it could otherwise insert control tokens or end the
 * message. A byte the user does want in the text is written RS byte SUB, the
 * escape the output frontend uses, and reaches the tokenizer as that byte.
 *
 * On standard input the user's text arrives as STX text ETX. A leading SOH
 * announces several such messages, ended by EOT. Each message is answered on
 * standard output with ACK (appended and submitted), NAK (the session history
 * is in use by the backend; try again) or CAN (rejected). A --prompt is
 * answered the same way.
 *
 * Standard output carries only those reply bytes; every message for a person,
 * progress and errors alike, goes to standard error.
 */
enum {
	SOH = 0x01,
	STX = 0x02,
	ETX = 0x03,
	EOT = 0x04,
	ACK = 0x06,
	NAK = 0x15,
	CAN = 0x18,
	SUB = 0x1A,
	GS = 0x1D,
	RS = 0x1E,
	US = 0x1F
};

typedef enum { SUBMIT_ACCEPTED, SUBMIT_EMPTY, SUBMIT_BUSY, SUBMIT_REJECTED } SubmitResult;

static int is_framing_byte(int c) {
	return c == SOH || c == STX || c == ETX || c == EOT || c == SUB || c == GS || c == RS || c == US;
}

uint32_t decimal_tokenize(const char* text, int text_len) {
	uint32_t token_id = 0;
	for(int i = 0; i < text_len && '0' <= text[i] && text[i] <= '9'; i++) {
		token_id *= 10;
		token_id += text[i] - '0';
	}
	return token_id;
}

/* Applies the chat template to the user's text, tokenizes it, appends it to
 * the session history and notifies the backend. */
static SubmitResult submit_prompt(uint64_t session_id, void* vocab_map, size_t vocab_size,
                                  const char* user_text, size_t user_length) {
    // Format prompts with control tokens kept out of user-provided text. The
    // templates are filled with a lone STX where the user's text belongs, and
    // the text, which may hold any byte, is spliced in afterwards.
    const char* prompt = "\x02";
    char formatted_prompt[16384];
#if MOIRAE_FALCON3_CHAT_TEMPLATE
    /* Falcon3's role markers are ordinary text, not control tokens, and it has no BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1E""<|user|>\n%s\n<|assistant|>\n""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_BITNET_CHAT_TEMPLATE
    /* BitNet's template has no role tokens; BOS is added as in the model card's usage. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|begin_of_text|>""\x1A"
            "\x1E""User: %s""\x1A" "\x1D""<|eot_id|>""\x1A"
            "\x1E""Assistant: ""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_JAMBA_CHAT_TEMPLATE
    /* Jamba v0.1 is a base model with no chat template: the text is continued after BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|startoftext|>""\x1A" "\x1E""%s""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_ZAMBA2_CHAT_TEMPLATE
    /* ChatML without a system turn; <|im_start|> is also the model's BOS. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_MISTRAL_CHAT_TEMPLATE
    /* Mistral v3 instruct layout: <s>[INST] user text [/INST]. The tokenizer puts
     * the space before the text; none follows it. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<s>""\x1A" "\x1D""[INST]""\x1A" "\x1E""%s""\x1A" "\x1D""[/INST]""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_GRANITE_H_CHAT_TEMPLATE
    /* Granite 4.0 role markers with the default system message from the model's chat template. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|start_of_role|>""\x1A" "\x1E""system""\x1A" "\x1D""<|end_of_role|>""\x1A"
            "\x1E""You are a helpful assistant. Please ensure responses are professional, accurate, and safe.""\x1A"
            "\x1D""<|end_of_text|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|start_of_role|>""\x1A" "\x1E""user""\x1A" "\x1D""<|end_of_role|>""\x1A"
            "\x1E""%s""\x1A" "\x1D""<|end_of_text|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|start_of_role|>""\x1A" "\x1E""assistant""\x1A" "\x1D""<|end_of_role|>""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_GRANITE_CHAT_TEMPLATE
    /* ChatML with the empty system block the model's chat template always emits. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|im_start|>""\x1A" "\x1E""system\n""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"
#if MOIRAE_GRANITE_THINKING
            "\x1D""<think>""\x1A" "\x1E""\n""\x1A"
#else
            "\x1D""<think>""\x1A" "\x1D""</think>""\x1A"
#endif
            "\x03",
            prompt);
#elif MOIRAE_KANANA_CHAT_TEMPLATE
    /* ChatML without a default system message, as in the model's chat template. */
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A"
            "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_DEEPSEEK_V2_CHAT_TEMPLATE
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<｜begin▁of▁sentence｜>""\x1A"
            "\x1E""User: %s\n\n""\x1A"
            "\x1E""Assistant:""\x1A"
            "\x03",
            prompt);
#elif MOIRAE_DEEPSEEK_CHAT_TEMPLATE
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
            "\x02"
            "\x1D""<｜begin▁of▁sentence｜>""\x1A"
            "\x1D""<｜User｜>""\x1A" "\x1E""%s""\x1A"
            "\x1D""<｜Assistant｜>""\x1A"
            "\x1D""<think>""\x1A" "\x1E""\n"
            "\x03",
            prompt);
#else
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
			"\x02"
			"\x1D""<|im_start|>""\x1A" "\x1E""system\nYou are a helpful assistant.""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" 
			"\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" 
			"\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"
			"\x03",
			prompt);
#endif
    if (formatted_prompt_len < 0 || (size_t)formatted_prompt_len >= sizeof(formatted_prompt)) {
        fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
        return SUBMIT_REJECTED;
    }
    char* slot = memchr(formatted_prompt + 1, STX, (size_t)formatted_prompt_len - 1);
    if (!slot || (size_t)formatted_prompt_len - 1 + user_length >= sizeof(formatted_prompt)) {
        fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
        return SUBMIT_REJECTED;
    }
    /* The user's text occupies [user_begin, user_end) and is never parsed for framing. */
    int user_begin = (int)(slot - formatted_prompt), user_end = user_begin + (int)user_length;
    memmove(slot + user_length, slot + 1, (size_t)(formatted_prompt_len - user_begin - 1));
    memcpy(slot, user_text, user_length);
    formatted_prompt_len += (int)user_length - 1;

    // 3. Tokenize Formatted Prompt
    static uint32_t token_ids[QWEN_SESSION_CONTEXT_LIMIT];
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
						                                QWEN_SESSION_CONTEXT_LIMIT - token_count);
						if (added < 0) return SUBMIT_REJECTED;
						token_count += added;
					}
					break;
				case GS:
					if (0 < (token_ids[token_count] = control_tokenize(text, text_len))) {
						token_count++;
					}
					break;
				case US:
					if (0 < (token_ids[token_count] = decimal_tokenize(text, text_len))) {
						token_count++;
					}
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
				if(0 < (token_ids[token_count] = control_tokenize(text, text_len))) {
					token_count++;
				}
				break;
			case RS:
				{
						int added = moirae_bpe_tokenize(vocab_map, vocab_size, text, text_len,
						                                token_ids + token_count,
						                                QWEN_SESSION_CONTEXT_LIMIT - token_count);
						if (added < 0) return SUBMIT_REJECTED;
						token_count += added;
					}
				break;
			case US:
				if(0 < (token_ids[token_count] = decimal_tokenize(text, text_len))) {
					token_count++;
				}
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

	if(0 >= token_count)
		return SUBMIT_EMPTY;

    if ((uint32_t)token_count > QWEN_SESSION_CONTEXT_LIMIT) {
        fprintf(stderr, "[Input Frontend] Prompt exceeds the context window.\n");
        return SUBMIT_REJECTED;
    }

    QwenSession session;
    if (qwen_session_open(session_id, 1, &session) != 0) return SUBMIT_REJECTED;
    if (qwen_session_require_model(&session, QWEN_SESSION_MODEL) != 0) {
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }

    uint64_t input_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_INPUT, (uint32_t)getpid());
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    uint64_t observed_owner = no_owner;
    if (!atomic_compare_exchange_strong_explicit(
            &session.metadata->owner, &observed_owner, input_owner,
            memory_order_acq_rel, memory_order_acquire)) {
        QwenSessionOwnerRole role = qwen_session_owner_role(observed_owner);
        if (role == QWEN_SESSION_OWNER_BACKEND) {
            fprintf(stderr, "[Input Frontend] Backend process %u currently owns this session history; prompt not appended.\n",
                    qwen_session_owner_pid(observed_owner));
        } else if (role == QWEN_SESSION_OWNER_INPUT) {
            fprintf(stderr, "[Input Frontend] Input process %u currently owns this session history; prompt not appended.\n",
                    qwen_session_owner_pid(observed_owner));
        } else {
            fprintf(stderr, "[Input Frontend] Session history has an unknown owner; prompt not appended.\n");
        }
        qwen_session_close(&session);
        /* Busy: the backend is generating, or an earlier prompt is waiting for it. */
        return role == QWEN_SESSION_OWNER_BACKEND || role == QWEN_SESSION_OWNER_INPUT
                   ? SUBMIT_BUSY : SUBMIT_REJECTED;
    }

    uint32_t status =
        atomic_load_explicit(&session.metadata->status, memory_order_acquire);
    if (status == QWEN_SESSION_CONTEXT_FULL || status == QWEN_SESSION_HISTORY_FULL) {
        uint64_t old_start =
            atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
        uint64_t old_end =
            atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
        uint64_t old_capacity =
            atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
        if (old_start <= old_end && old_end - old_start < session.metadata->context_limit &&
            old_end < old_capacity) {
            atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &status, QWEN_SESSION_READY,
                memory_order_acq_rel, memory_order_acquire);
        }
    }

    uint32_t expected_status = QWEN_SESSION_READY;
    if (!atomic_compare_exchange_strong_explicit(
            &session.metadata->status, &expected_status, QWEN_SESSION_INPUT_WRITING,
            memory_order_acq_rel, memory_order_acquire)) {
        fprintf(stderr, "[Input Frontend] Session is not ready (status %u).\n",
                expected_status);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }

    uint64_t start_offset =
        atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
    uint64_t context_start =
        atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
    uint64_t capacity =
        atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
    if (start_offset < context_start || start_offset - context_start > session.metadata->context_limit ||
        (uint64_t)token_count > capacity - start_offset ||
        (uint64_t)token_count >
            session.metadata->context_limit - (start_offset - context_start)) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        fprintf(stderr, "[Input Frontend] Prompt exceeds available session history or context capacity.\n");
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(session_id, backend_path, sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(session_id, output_path, sizeof(output_path)) != 0) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }

    int output_sock = connect_uds(output_path);
    int uds_sock = output_sock >= 0 ? connect_uds(backend_path) : -1;
    if (output_sock >= 0) close(output_sock);
    if (uds_sock < 0) {
        fprintf(stderr, "[Input Frontend] Session backend and output frontend must be running.\n");
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }

    memcpy(session.tokens + start_offset, token_ids,
           (size_t)token_count * sizeof(uint32_t));
    atomic_store_explicit(&session.metadata->end_offset, start_offset + token_count,
                          memory_order_release);
    atomic_store_explicit(&session.metadata->status, QWEN_SESSION_PROMPT_READY,
                          memory_order_release);

    UDSControlFrame frame;
    frame.cmd = UDS_CMD_SUBMIT_PROMPT;
    frame.session_id = session_id;
    frame.token_count = token_count;
    frame.history_offset = start_offset;

    if (send_control_frame(uds_sock, &frame) != (int)sizeof(frame)) {
        perror("[Input Frontend] Failed to send control frame");
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        close(uds_sock);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }
    fprintf(stderr, "[Input Frontend] Appended prompt at token offset %llu for session %016llX.\n",
           (unsigned long long)start_offset, (unsigned long long)session_id);

    close(uds_sock);
    qwen_session_close(&session);
    return SUBMIT_ACCEPTED;
}

static void reply(SubmitResult result) {
    putchar(result == SUBMIT_ACCEPTED ? ACK : result == SUBMIT_BUSY ? NAK : CAN);
    fflush(stdout);
}

static char text[16384];  /* the user's text, with escapes resolved */

/* Reads STX text ETX messages from standard input and answers each with ACK,
 * NAK or CAN. Without a leading SOH only the first message is read. Bytes
 * outside a message are ignored. */
static int read_standard_input(uint64_t session_id, void* vocab_map, size_t vocab_size) {
    int c = getchar();
    int many = c == SOH;
    if (many) c = getchar();
    for (; c != EOF && c != EOT; c = getchar()) {
        if (c != STX) continue;
        size_t length = 0;
        const char* problem = NULL;
        while ((c = getchar()) != EOF && c != ETX) {
            if (c == RS) {
                /* RS byte SUB: the byte is text, whatever its value. */
                int byte = getchar(), end = byte == EOF ? EOF : getchar();
                if (end != SUB) {
                    problem = "has a malformed RS byte SUB escape";
                    if (end == EOF || end == ETX) { c = end; break; }
                    continue;
                }
                c = byte;
            } else if (is_framing_byte(c)) {
                problem = "contains a control byte reserved for framing";
                continue;
            }
            if (c == 0) problem = "contains a NUL byte";
            else if (length + 1 >= sizeof(text)) problem = "is too long";
            else text[length++] = (char)c;
        }
        if (c == EOF) problem = "ended before ETX";
        SubmitResult result = SUBMIT_REJECTED;
        if (problem) fprintf(stderr, "[Input Frontend] Message rejected: it %s.\n", problem);
        else result = submit_prompt(session_id, vocab_map, vocab_size, text, length);
        reply(result);
        if (c == EOF) return 1;
        if (!many) return result == SUBMIT_ACCEPTED ? 0 : 1;
    }
    if (many) return 0;
    fprintf(stderr, "[Input Frontend] No STX ... ETX message on standard input.\n");
    reply(SUBMIT_REJECTED);
    return 1;
}

int main(int argc, char** argv) {
    uint64_t session_id = QWEN_SESSION_DEFAULT_ID;
    const char* prompt = NULL;
    int usage = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc) {
            if (qwen_session_parse_id(argv[++i], &session_id) != 0) {
                fprintf(stderr, "[Input Frontend] Session ID must contain 16 hexadecimal digits.\n");
                return 1;
            }
        } else {
            usage = 1;
            break;
        }
    }
    /* Without --prompt, messages come from standard input; a terminal gets the usage text instead. */
    if (usage || (!prompt && isatty(STDIN_FILENO))) {
        fprintf(stderr, "Usage: %s [--session-id <16-hex-digits>] [--prompt \"<text>\"]\n"
               "Without --prompt, reads STX text ETX messages from standard input (SOH first for\n"
               "several, ended by EOT). Each prompt is answered with ACK, NAK or CAN on standard\n"
               "output. A framing byte meant as text is written RS byte SUB.\n",
               argv[0]);
        return 1;
    }
    size_t length = 0;
    if (prompt) {
        /* Framing bytes are rejected unless escaped as RS byte SUB. */
        for (const unsigned char* c = (const unsigned char*)prompt; *c; c++) {
            unsigned char byte = *c;
            if (byte == RS && c[1] && c[2] == SUB) {
                byte = c[1];
                c += 2;
            } else if (is_framing_byte(byte)) {
                fprintf(stderr, "[Input Frontend] Prompt rejected: it contains the control byte 0x%02X, "
                                "which is reserved for framing; write it as RS byte SUB.\n", byte);
                reply(SUBMIT_REJECTED);
                return 1;
            }
            if (length + 1 >= sizeof(text)) {
                fprintf(stderr, "[Input Frontend] Prompt is too long.\n");
                reply(SUBMIT_REJECTED);
                return 1;
            }
            text[length++] = (char)byte;
        }
    }

    // 1. Map AOT Vocabulary File
    const char* home_dir = getenv("HOME");
    if (!home_dir) {
        fprintf(stderr, "[Input Frontend] HOME environment variable not set.\n");
        return 1;
    }

    char vocab_path[4096];
    int vocab_path_length = snprintf(vocab_path, sizeof(vocab_path),
                                     "%s/.moirae/bin/" MOIRAE_MODEL_AOT_ROOT "/qwen_vocab_aot.bin",
                                     home_dir);
    if (vocab_path_length < 0 || (size_t)vocab_path_length >= sizeof(vocab_path)) {
        fprintf(stderr, "[Input Frontend] AOT vocabulary path is too long.\n");
        return 1;
    }

    size_t vocab_size = 0;
    void* vocab_map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!vocab_map) {
        fprintf(stderr, "[Input Frontend] Failed to map AOT vocab from %s.\n", vocab_path);
        return 1;
    }

    if (!prompt) return read_standard_input(session_id, vocab_map, vocab_size);
    SubmitResult result = submit_prompt(session_id, vocab_map, vocab_size, text, length);
    reply(result);
    return result == SUBMIT_ACCEPTED || result == SUBMIT_EMPTY ? 0 : 1;
}
