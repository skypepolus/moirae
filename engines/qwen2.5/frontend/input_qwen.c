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
#include "moirae_wire.h"

// External declarations from shared utilities
void* map_readonly_aot_file(const char* filepath, size_t* out_size);
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);

/*
 * Control characters of the prompt transport (ananke/docs/PROTOCOL.md).
 *
 * Inside the frontend a prompt is a message STX ... ETX whose segments start
 * with GS (a control token by name), RS (plain text) or US (a token ID in
 * decimal, or one byte as \xXX) and end with SUB. By default the frontend
 * builds that message from the user's text and the model's chat template, and
 * the user's text may hold only text: valid UTF-8 without the bytes that
 * frame the protocol, either bare or in RS ... SUB segments, and any other
 * byte as US \xXX SUB. A control token or token ID would let the user insert
 * control tokens, so GS and US-with-decimal are rejected unless --raw is given,
 * in which case the message is the whole prompt and no template is added.
 * RS byte SUB, the older escape for one byte, is still accepted.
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

static SubmitResult submit_tokens(uint64_t session_id, const uint32_t* token_ids, int token_count);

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
    return submit_tokens(session_id, token_ids, token_count);
}

/* Appends tokens to the session history and notifies the backend. */
static SubmitResult submit_tokens(uint64_t session_id, const uint32_t* token_ids, int token_count) {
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

typedef struct {
    int raw;                /* the message is the whole prompt, in tokens */
    void* vocab_map;
    size_t vocab_size;
    const char* problem;    /* why the message is rejected, if it is */
    size_t length;          /* default: bytes of user text in `text` */
    int token_count;        /* raw: tokens in `raw_ids` */
} Message;

typedef struct {
    FILE* file;                  /* standard input, or NULL */
    const unsigned char* bytes;  /* a --prompt, or NULL */
    int peeked;                  /* a byte given back, or -2 for none */
} Source;

static char text[16384];                                /* the user's text */
static uint32_t raw_ids[QWEN_SESSION_CONTEXT_LIMIT];    /* tokens of a raw message */
static uint8_t segment[sizeof(text)];                   /* the segment being read */
static char reason[96];

static int source_get(Source* src) {
    if (src->peeked != -2) {
        int c = src->peeked;
        src->peeked = -2;
        return c;
    }
    if (src->file) return getc(src->file);
    return *src->bytes ? *src->bytes++ : EOF;
}

static void source_unget(Source* src, int c) { src->peeked = c; }

static void reject(Message* m, const char* why) {
    if (!m->problem) m->problem = why;
}

static void add_token(Message* m, uint32_t id) {
    if (m->token_count >= QWEN_SESSION_CONTEXT_LIMIT) reject(m, "exceeds the context window");
    else raw_ids[m->token_count++] = id;
}

/* One run of text: appended to the user's text, or tokenized by itself in a raw message. */
static void add_text(Message* m, const uint8_t* bytes, size_t n) {
    if (m->problem || n == 0) return;
    if (!m->raw) {
        if (m->length + n >= sizeof(text)) {
            reject(m, "is too long");
        } else {
            memcpy(text + m->length, bytes, n);
            m->length += n;
        }
        return;
    }
    int added = moirae_bpe_tokenize(m->vocab_map, m->vocab_size, (const char*)bytes, (int)n,
                                    raw_ids + m->token_count,
                                    QWEN_SESSION_CONTEXT_LIMIT - m->token_count);
    if (added < 0) reject(m, "could not be tokenized");
    else m->token_count += added;
}

static void add_control(Message* m, const char* name, size_t n) {
    if (m->problem) return;
    if (!m->raw) {
        reject(m, "contains a control token, which needs --raw");
        return;
    }
    uint32_t id = control_tokenize(name, (int)n);
    if (id == 0) reject(m, "names a control token the model does not have");
    else add_token(m, id);
}

static void add_id(Message* m, uint64_t id) {
    if (m->problem) return;
    if (!m->raw) {
        reject(m, "contains a token ID, which needs --raw");
        return;
    }
    const AOTVocabHeader* header = m->vocab_map;
    if (id >= header->vocab_size) reject(m, "has a token ID outside the vocabulary");
    else add_token(m, (uint32_t)id);
}

static int hex_value(int c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
         : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

/* Reads a segment up to its SUB into `segment`. Returns SUB when it ended
 * there, or ETX (when `stop_at_etx`) or EOF if the message ended first. With
 * `legacy_etx`, RS ETX SUB is read as the byte ETX. */
static int read_segment(Source* src, int stop_at_etx, int legacy_etx, size_t* n, int* overflow) {
    *n = 0;
    *overflow = 0;
    for (;;) {
        int c = source_get(src);
        if (c == SUB || c == EOF) return c;
        if (c == ETX && stop_at_etx) {
            int escaped = 0;
            if (legacy_etx && *n == 0) {
                int next = source_get(src);
                source_unget(src, next);
                escaped = next == SUB;
            }
            if (!escaped) return ETX;
        }
        if (*n < sizeof(segment)) segment[(*n)++] = (uint8_t)c;
        else *overflow = 1;
    }
}

/* Each parse_* reads the rest of one segment. It returns 0 to go on, or ETX or
 * EOF when the message ended inside the segment. */
static int parse_rs(Source* src, Message* m, int stop_at_etx) {
    size_t n;
    int overflow;
    int end = read_segment(src, stop_at_etx, 1, &n, &overflow);
    if (end != SUB) {
        reject(m, "has an RS segment that does not end with SUB");
        return end;
    }
    if (overflow) {
        reject(m, "is too long");
    } else if (n == 0) {
        /* RS SUB is empty text; RS SUB SUB is the older escape for the byte SUB. */
        int next = source_get(src);
        if (next != SUB) {
            source_unget(src, next);
            return 0;
        }
        segment[0] = SUB;
        add_text(m, segment, 1);
    } else if (n == 1 && segment[0] == 0) {
        reject(m, "contains a NUL byte");
    } else if (n > 1 && !moirae_wire_valid_text(segment, n)) {
        reject(m, "has an RS segment that is not valid UTF-8 text; write other bytes as US \\xXX SUB");
    } else {
        add_text(m, segment, n);   /* one byte is accepted whatever its value, as before */
    }
    return 0;
}

static int parse_gs(Source* src, Message* m, int stop_at_etx) {
    size_t n;
    int overflow;
    int end = read_segment(src, stop_at_etx, 0, &n, &overflow);
    if (end != SUB) {
        reject(m, "has a GS segment that does not end with SUB");
        return end;
    }
    if (overflow || n == 0) reject(m, "has an empty or too long control-token name");
    else add_control(m, (const char*)segment, n);
    return 0;
}

static int parse_us(Source* src, Message* m, int stop_at_etx) {
    size_t n;
    int overflow;
    int end = read_segment(src, stop_at_etx, 0, &n, &overflow);
    if (end != SUB) {
        reject(m, "has a US segment that does not end with SUB");
        return end;
    }
    if (!overflow && n == 4 && segment[0] == '\\' && segment[1] == 'x' &&
        hex_value(segment[2]) >= 0 && hex_value(segment[3]) >= 0) {
        uint8_t byte = (uint8_t)(hex_value(segment[2]) * 16 + hex_value(segment[3]));
        add_text(m, &byte, 1);
        return 0;
    }
    uint64_t id = 0;
    int digits = !overflow && n >= 1 && n <= 10;
    for (size_t i = 0; digits && i < n; i++) {
        digits = segment[i] >= '0' && segment[i] <= '9';
        id = id * 10 + (uint64_t)(segment[i] - '0');
    }
    if (digits) add_id(m, id);
    else reject(m, "has a malformed US segment");
    return 0;
}

/* Reads one message body: bare text and RS, GS and US segments, up to ETX
 * (`stop_at_etx`) or the end of the source. Returns ETX or EOF, whichever ended
 * it. The first problem is kept in the message; reading goes on to the end so
 * that the stream stays in step. */
static int parse_body(Source* src, Message* m, int stop_at_etx) {
    int c;
    while ((c = source_get(src)) != EOF) {
        int end = 0;
        if (c == ETX && stop_at_etx) return ETX;
        if (c == RS) {
            end = parse_rs(src, m, stop_at_etx);
        } else if (c == GS) {
            end = parse_gs(src, m, stop_at_etx);
        } else if (c == US) {
            end = parse_us(src, m, stop_at_etx);
        } else if (c == SOH || c == STX || c == ETX || c == EOT || c == SUB) {
            reject(m, "contains a control byte reserved for framing");
        } else if (c < 0x80 && !moirae_wire_ascii_text((uint8_t)c)) {
            snprintf(reason, sizeof(reason),
                     "contains the control byte 0x%02X, which is not text; write it as US \\xXX SUB", c);
            reject(m, reason);
        } else {
            size_t n = 0;
            int overflow = 0;
            do {
                if (n < sizeof(segment)) segment[n++] = (uint8_t)c;
                else overflow = 1;
                c = source_get(src);
            } while (c != EOF && (c >= 0x80 || moirae_wire_ascii_text((uint8_t)c)));
            source_unget(src, c);
            if (overflow) reject(m, "is too long");
            else if (!moirae_wire_valid_text(segment, n))
                reject(m, "is not valid UTF-8; write a stray byte as US \\xXX SUB");
            else add_text(m, segment, n);
        }
        if (end != 0) return end;
    }
    return EOF;
}

static SubmitResult submit_message(uint64_t session_id, Message* m) {
    if (!m->raw) return submit_prompt(session_id, m->vocab_map, m->vocab_size, text, m->length);
    fprintf(stderr, "[Input Frontend] Tokenized %d tokens.\n", m->token_count);
    return submit_tokens(session_id, raw_ids, m->token_count);
}

/* Reads STX text ETX messages from standard input and answers each with ACK,
 * NAK or CAN. Without a leading SOH only the first message is read. Bytes
 * outside a message are ignored. */
static int read_standard_input(uint64_t session_id, void* vocab_map, size_t vocab_size, int raw) {
    Source src = {.file = stdin, .peeked = -2};
    int c = source_get(&src);
    int many = c == SOH;
    if (many) c = source_get(&src);
    for (; c != EOF && c != EOT; c = source_get(&src)) {
        if (c != STX) continue;
        Message m = {.raw = raw, .vocab_map = vocab_map, .vocab_size = vocab_size};
        int end = parse_body(&src, &m, 1);
        if (end == EOF) m.problem = "ended before ETX";
        SubmitResult result = SUBMIT_REJECTED;
        if (m.problem) fprintf(stderr, "[Input Frontend] Message rejected: it %s.\n", m.problem);
        else result = submit_message(session_id, &m);
        reply(result);
        if (end == EOF) return 1;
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
    int usage = 0, raw = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--raw") == 0) {
            raw = 1;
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
        fprintf(stderr, "Usage: %s [--session-id <16-hex-digits>] [--raw] [--prompt \"<text>\"]\n"
               "Without --prompt, reads STX text ETX messages from standard input (SOH first for\n"
               "several, ended by EOT). Each prompt is answered with ACK, NAK or CAN on standard\n"
               "output. A byte that is not text is written US \\xXX SUB. With --raw the message\n"
               "is the whole prompt (GS name SUB, US digits SUB allowed) and no chat template\n"
               "is added.\n",
               argv[0]);
        return 1;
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

    if (!prompt) return read_standard_input(session_id, vocab_map, vocab_size, raw);
    Source src = {.bytes = (const unsigned char*)prompt, .peeked = -2};
    Message m = {.raw = raw, .vocab_map = vocab_map, .vocab_size = vocab_size};
    parse_body(&src, &m, 0);
    SubmitResult result = SUBMIT_REJECTED;
    if (m.problem) fprintf(stderr, "[Input Frontend] Prompt rejected: it %s.\n", m.problem);
    else result = submit_message(session_id, &m);
    reply(result);
    return result == SUBMIT_ACCEPTED || result == SUBMIT_EMPTY ? 0 : 1;
}
