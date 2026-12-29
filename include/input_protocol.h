#ifndef MOIRAE_INPUT_PROTOCOL_H
#define MOIRAE_INPUT_PROTOCOL_H

/*
 * The input side of the prompt transport, shared by every model's input frontend so that all of
 * them follow ananke/docs/PROTOCOL.md the same way: parsing messages from standard input or
 * --prompt, answering ACK, NAK or CAN, and appending tokens to the session history. A model
 * supplies only what differs: its tokenizer, its control tokens, its chat template and its
 * history policy (see InputModel). It is a header of static functions, so each frontend is still
 * one translation unit.
 */

#include <ctype.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "moirae_wire.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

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
	FS = 0x1C,
	GS = 0x1D,
	RS = 0x1E,
	US = 0x1F
};

typedef enum { SUBMIT_ACCEPTED, SUBMIT_EMPTY, SUBMIT_BUSY, SUBMIT_REJECTED } SubmitResult;
static int rollback_checkpoint;

typedef struct InputModel {
    /* Tokenizes one run of text for a raw message: the tokens written to out (at most room), or -1. */
    int (*tokenize)(const struct InputModel*, const char* text, size_t n, uint32_t* out, size_t room);
    /* Writes the tokens of the control token `name` to out: their number, or 0 when there is none. */
    int (*control)(const struct InputModel*, const char* name, size_t n, uint32_t* out, size_t room);
    uint64_t vocab_size;  /* a token ID in a raw message must be below this */
    size_t max_text;      /* bytes of text the model's tokenizer takes in one call; set by open */
    /* A message of user text: adds the chat template, tokenizes and calls submit_tokens. */
    SubmitResult (*submit_text)(const struct InputModel*, uint64_t session_id, const char* text, size_t n);
    /*
     * Optional. True when the history [start, end) is only a transcript because the model's saved
     * state already covers it, so the next prompt may be written at offset 0 instead of after it.
     */
    int (*rebase)(const struct InputModel*, uint64_t session_id, const QwenSession*, uint64_t start, uint64_t end);
    /* Optional: a model-specific option at argv[*i]; true if it was consumed (advance *i past a value). */
    int (*option)(struct InputModel*, int argc, char** argv, int* i);
    const char* options_usage;  /* the model's options, for the usage text */
    int (*open)(struct InputModel*);  /* optional: called once the arguments are valid */
    /*
     * Optional, for a model that takes pictures. A raw message may hold FS name SUB: a picture the gateway
     * left in the session's images directory under that name. `image` decodes it and writes the tokens that
     * stand for it to out (at most `room`); `first` is the index in this message of the first of them. It
     * returns their number, or -1 with a reason in *why. The model keeps what the backend will need until
     * `commit_images`, which submit_tokens calls once it knows the history offset the message's tokens will
     * have (and the backend is there to be told), so that the model can write it under that offset; -1
     * refuses the message. `begin_message` starts a message: whatever an earlier one left is dropped.
     */
    int (*image)(const struct InputModel*, uint64_t session_id, const char* name, size_t n, uint32_t first,
                 uint32_t* out, size_t room, const char** why);
    int (*commit_images)(const struct InputModel*, uint64_t session_id, uint64_t history_offset);
    void (*begin_message)(const struct InputModel*);
    void* data;
} InputModel;

/*
 * Appends tokens to the session history and notifies the backend. `assumed_empty` is 1 or 0 when
 * the tokens were built knowing whether the history was empty (a first prompt may differ), and -1
 * when that does not matter; if another prompt got in first the answer is NAK, and the caller
 * builds the tokens again.
 */
static SubmitResult submit_tokens(const InputModel* model, uint64_t session_id,
                                  const uint32_t* token_ids, int token_count, int assumed_empty) {
	if(0 >= token_count)
		return SUBMIT_EMPTY;

    if ((uint32_t)token_count > MOIRAE_ACTIVE_CONTEXT_LIMIT) {
        fprintf(stderr, "[Input Frontend] Prompt exceeds the active context window.\n");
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
        int rebase_possible = model->rebase && model->rebase(model, session_id, &session, old_start, old_end);
        if (rebase_possible ||
            (old_start <= old_end && old_end - old_start < MOIRAE_ACTIVE_CONTEXT_LIMIT &&
             old_end < old_capacity)) {
            atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &status, QWEN_SESSION_READY,
                memory_order_acq_rel, memory_order_acquire);
        }
    }

    uint32_t expected_status = QWEN_SESSION_READY;
    if (!atomic_compare_exchange_strong_explicit(
            &session.metadata->status, &expected_status, QWEN_SESSION_INPUT_WRITING,
            memory_order_acq_rel, memory_order_acquire)) {
        if (expected_status == QWEN_SESSION_CONTEXT_FULL || expected_status == QWEN_SESSION_HISTORY_FULL)
            fprintf(stderr, "[Input Frontend] Prompt exceeds the context window: the session's %s is full "
                            "(status %u).\n",
                    expected_status == QWEN_SESSION_CONTEXT_FULL ? "context" : "history", expected_status);
        else
            fprintf(stderr, "[Input Frontend] Session is not ready (status %u).\n", expected_status);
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
    if (assumed_empty >= 0 && (start_offset == 0) != (assumed_empty != 0)) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY, memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return SUBMIT_BUSY;
    }
    uint64_t old_end = start_offset;
    /*
     * A model whose saved state already covers the whole history (RWKV-7, Mamba-Codestral) has no
     * use for its tokens: write this prompt at the beginning instead of after them.
     */
    int rebase = start_offset > 0 && model->rebase &&
                 model->rebase(model, session_id, &session, context_start, start_offset);
    if (rebase) start_offset = 0;
    if (start_offset < context_start || start_offset - context_start > MOIRAE_ACTIVE_CONTEXT_LIMIT ||
        (uint64_t)token_count > capacity - start_offset ||
        (uint64_t)token_count >
            MOIRAE_ACTIVE_CONTEXT_LIMIT - (start_offset - context_start)) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        fprintf(stderr, "[Input Frontend] Prompt exceeds available active session context capacity.\n");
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

    if (model->commit_images && model->commit_images(model, session_id, start_offset) != 0) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY, memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        close(uds_sock);
        qwen_session_close(&session);
        return SUBMIT_REJECTED;
    }
    memcpy(session.tokens + start_offset, token_ids,
           (size_t)token_count * sizeof(uint32_t));
    atomic_store_explicit(&session.metadata->end_offset, start_offset + token_count,
                          memory_order_release);
    if (rebase) {
        /* The end moves first: a crash between the two leaves an epoch the backend refuses to start on. */
        atomic_fetch_add_explicit(&session.metadata->history_epoch, 1u, memory_order_release);
        if (old_end > start_offset + token_count)
            memset(session.tokens + start_offset + token_count, 0,
                   (size_t)(old_end - start_offset - token_count) * sizeof(uint32_t));
    }
    atomic_store_explicit(&session.metadata->status, QWEN_SESSION_PROMPT_READY,
                          memory_order_release);

    UDSControlFrame frame;
    frame.cmd = rollback_checkpoint ? UDS_CMD_SUBMIT_ROLLBACK : UDS_CMD_SUBMIT_PROMPT;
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
    uint64_t session_id;
    const InputModel* model;
    const char* problem;    /* why the message is rejected, if it is */
    size_t length;          /* default: bytes of user text in `text` */
    int token_count;        /* raw: tokens in `raw_ids` */
} Message;

typedef struct {
    FILE* file;                  /* standard input, or NULL */
    const unsigned char* bytes;  /* a --prompt, or NULL */
    int peeked;                  /* a byte given back, or -2 for none */
} Source;

/*
 * A model's limit on one message's text, and on any one segment of it, is about four bytes for
 * each token of its context window, from 16 KB to 4 MB (ananke_tokenizer.h has the same rule for
 * the tokenizer). The buffers are static, sized for that at build time; the limit in force is the
 * smaller of this and what the model's tokenizer takes (InputModel.max_text), so the two can
 * never disagree in a way that overruns a buffer.
 */
#define INPUT_MAX_TEXT \
    ((size_t)(4u * QWEN_SESSION_CONTEXT_LIMIT < 16384u ? 16384u \
              : 4u * QWEN_SESSION_CONTEXT_LIMIT > 4194304u ? 4194304u : 4u * QWEN_SESSION_CONTEXT_LIMIT))
static char text[INPUT_MAX_TEXT + 1];                   /* the user's text */
static size_t text_capacity;
static uint32_t raw_ids[MOIRAE_ACTIVE_CONTEXT_LIMIT];    /* tokens of a raw message */
static uint8_t segment[INPUT_MAX_TEXT + 1];             /* the segment being read */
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
    if (m->token_count >= MOIRAE_ACTIVE_CONTEXT_LIMIT) reject(m, "is too long for the active context window");
    else raw_ids[m->token_count++] = id;
}

/* One run of text: appended to the user's text, or tokenized by itself in a raw message. */
static void add_text(Message* m, const uint8_t* bytes, size_t n) {
    if (m->problem || n == 0) return;
    if (!m->raw) {
        if (m->length + n >= text_capacity) {
            reject(m, "is too long");
        } else {
            memcpy(text + m->length, bytes, n);
            m->length += n;
        }
        return;
    }
    int added = m->model->tokenize(m->model, (const char*)bytes, n, raw_ids + m->token_count,
                                   MOIRAE_ACTIVE_CONTEXT_LIMIT - (size_t)m->token_count);
    if (added < 0) reject(m, "could not be tokenized");
    else m->token_count += added;
}

static void add_control(Message* m, const char* name, size_t n) {
    if (m->problem) return;
    if (m->raw && m->token_count >= MOIRAE_ACTIVE_CONTEXT_LIMIT) {
        reject(m, "is too long for the context window");
        return;
    }
    if (!m->raw) {
        reject(m, "contains a control token, which needs --raw");
        return;
    }
    int added = m->model->control(m->model, name, n, raw_ids + m->token_count,
                                  MOIRAE_ACTIVE_CONTEXT_LIMIT - (size_t)m->token_count);
    if (added <= 0) reject(m, "names a control token the model does not have");
    else m->token_count += added;
}

static void add_id(Message* m, uint64_t id) {
    if (m->problem) return;
    if (!m->raw) {
        reject(m, "contains a token ID, which needs --raw");
        return;
    }
    if (id >= m->model->vocab_size) reject(m, "has a token ID outside the vocabulary");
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
        if (*n < text_capacity) segment[(*n)++] = (uint8_t)c;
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

static void add_image(Message* m, const char* name, size_t n) {
    if (m->problem) return;
    if (!m->raw || !m->model->image) {
        reject(m, !m->raw ? "contains a picture, which needs --raw" : "contains a picture, which this model cannot take");
        return;
    }
    const char* why = "has a picture that could not be read";
    int added = m->model->image(m->model, m->session_id, name, n, (uint32_t)m->token_count, raw_ids + m->token_count,
                                MOIRAE_ACTIVE_CONTEXT_LIMIT - (size_t)m->token_count, &why);
    if (added <= 0) reject(m, why);
    else m->token_count += added;
}

static int parse_fs(Source* src, Message* m, int stop_at_etx) {
    size_t n;
    int overflow;
    int end = read_segment(src, stop_at_etx, 0, &n, &overflow);
    if (end != SUB) {
        reject(m, "has an FS segment that does not end with SUB");
        return end;
    }
    if (overflow || n == 0 || n > 64) reject(m, "has an empty or too long picture name");
    else add_image(m, (const char*)segment, n);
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
        } else if (c == FS) {
            end = parse_fs(src, m, stop_at_etx);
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
                if (n < text_capacity) segment[n++] = (uint8_t)c;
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
    if (!m->raw) return m->model->submit_text(m->model, session_id, text, m->length);
    fprintf(stderr, "[Input Frontend] Tokenized %d tokens.\n", m->token_count);
    return submit_tokens(m->model, session_id, raw_ids, m->token_count, -1);
}

/* Reads STX text ETX messages from standard input and answers each with ACK,
 * NAK or CAN. Without a leading SOH only the first message is read. Bytes
 * outside a message are ignored. */
static int read_standard_input(uint64_t session_id, const InputModel* model, int raw) {
    Source src = {.file = stdin, .peeked = -2};
    int c = source_get(&src);
    int many = c == SOH;
    if (many) c = source_get(&src);
    for (; c != EOF && c != EOT; c = source_get(&src)) {
        if (c != STX) continue;
        Message m = {.raw = raw, .session_id = session_id, .model = model};
        if (model->begin_message) model->begin_message(model);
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

/* Runs the input frontend for `model`: standard input or --prompt in, ACK, NAK or CAN out. */
static int input_protocol_main(int argc, char** argv, InputModel* model) {
    uint64_t session_id = QWEN_SESSION_DEFAULT_ID;
    const char* prompt = NULL;
    int usage = 0, raw = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--raw") == 0) {
            raw = 1;
#if defined(QWEN35_27B) || defined(MOIRAE_ROLLBACK_CHECKPOINT)
        } else if (strcmp(argv[i], "--rollback-checkpoint") == 0) {
            rollback_checkpoint = 1;
#endif
        } else if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc) {
            if (qwen_session_parse_id(argv[++i], &session_id) != 0) {
                fprintf(stderr, "[Input Frontend] Session ID must contain 16 hexadecimal digits.\n");
                return 1;
            }
        } else if (!model->option || !model->option(model, argc, argv, &i)) {
            usage = 1;
            break;
        }
    }
    /* Without --prompt, messages come from standard input; a terminal gets the usage text instead. */
    if (usage || (!prompt && isatty(STDIN_FILENO))) {
#if defined(QWEN35_27B) || defined(MOIRAE_ROLLBACK_CHECKPOINT)
        const char* rollback_usage = " [--rollback-checkpoint]";
#else
        const char* rollback_usage = "";
#endif
        fprintf(stderr, "Usage: %s [--session-id <16-hex-digits>]%s [--raw]%s "
               "[--prompt \"<text>\"]\n"
               "Without --prompt, reads STX text ETX messages from standard input (SOH first for\n"
               "several, ended by EOT). Each prompt is answered with ACK, NAK or CAN on standard\n"
               "output. A byte that is not text is written US \\xXX SUB. With --raw the message\n"
               "is the whole prompt (GS name SUB, US digits SUB allowed; FS name SUB for a\n"
               "picture of a model that takes them) and no chat template is added.\n",
               argv[0], model->options_usage ? model->options_usage : "", rollback_usage);
        return 1;
    }
    if (model->open && model->open(model) != 0) return 1;
    text_capacity = model->max_text < INPUT_MAX_TEXT ? model->max_text : INPUT_MAX_TEXT;

    if (!prompt) return read_standard_input(session_id, model, raw);
    Source src = {.bytes = (const unsigned char*)prompt, .peeked = -2};
    Message m = {.raw = raw, .session_id = session_id, .model = model};
    if (model->begin_message) model->begin_message(model);
    parse_body(&src, &m, 0);
    SubmitResult result = SUBMIT_REJECTED;
    if (m.problem) fprintf(stderr, "[Input Frontend] Prompt rejected: it %s.\n", m.problem);
    else result = submit_message(session_id, &m);
    reply(result);
    return result == SUBMIT_ACCEPTED ? 0 : 1;
}

#endif
