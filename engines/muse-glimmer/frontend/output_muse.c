#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "muse_tokens.h"
#include "moirae_wire.h"
#include "qwen_model_config.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

void *map_readonly_aot_file(const char *filepath, size_t *out_size);
int setup_uds_server(const char *socket_path);
int server_receive_frame(int sock, UDSControlFrame *frame);

enum {
    MUSE_AOT_TEXT_VOCAB = 200000,
    MUSE_TOKEN_EOM = 200007,
    MUSE_TOKEN_EOT = 200008,
    MUSE_TOKEN_END_OF_TEXT = 200001,
    MUSE_TOKEN_START = 200022,
    MUSE_TOKEN_MESSAGE = 200023,
};

typedef enum {
    MUSE_HEADER,
    MUSE_TEXT,
    MUSE_REASONING,
    MUSE_TOOL,
} MuseOutputState;

typedef struct {
    MuseOutputState state;
    char header[256];
    size_t header_n;
    int color;
    int reasoning_open;
    int tool_open;
} MuseOutput;

static void synthetic_control(const char *name, int color) {
    moirae_wire_flush();
    if (color) printf("%s%s\033[0m", "\033[32m", name);
    else printf("\x1d%s\x1a", name);
    fflush(stdout);
}

static void close_reasoning(MuseOutput *out) {
    if (!out->reasoning_open) return;
    synthetic_control("</think>", out->color);
    out->reasoning_open = 0;
}

static void close_tool(MuseOutput *out) {
    if (!out->tool_open) return;
    synthetic_control("</tool_call>", out->color);
    out->tool_open = 0;
}

static void reset_reply(MuseOutput *out) {
    close_reasoning(out);
    close_tool(out);
    memcpy(out->header, "assistant", 9);
    out->header_n = 9;
    out->state = MUSE_HEADER;
}

static int token_bytes(const AOTVocabHeader *header, const uint32_t *offsets,
                       const uint8_t *strings, uint32_t token, const uint8_t **bytes,
                       size_t *length) {
    if (token >= header->vocab_size) return -1;
    uint64_t begin = offsets[token];
    uint64_t end = token + 1 < header->vocab_size
        ? offsets[token + 1] : header->string_pool_size;
    if (begin >= end || end > header->string_pool_size ||
        strings[end - 1] != 0)
        return -1;
    *bytes = strings + begin;
    *length = (size_t)(end - begin - 1);
    return 0;
}

static void begin_message(MuseOutput *out) {
    if (out->header_n == strlen("assistant to=self") &&
        !memcmp(out->header, "assistant to=self", out->header_n)) {
        out->state = MUSE_REASONING;
        synthetic_control("<think>", out->color);
        out->reasoning_open = 1;
    } else if (out->header_n >= 13 &&
               !memcmp(out->header, "assistant to=", 13)) {
        size_t recipient_n = out->header_n - 13;
        const char *recipient = out->header + 13;
        if ((recipient_n == 10 && !memcmp(recipient, "commentary", 10)) ||
            (recipient_n == 4 && !memcmp(recipient, "user", 4))) {
            out->state = MUSE_TEXT;
        } else {
            out->state = MUSE_TOOL;
            synthetic_control("<tool_call>", out->color);
            out->tool_open = 1;
        }
    } else {
        out->state = MUSE_TEXT;
    }
    out->header_n = 0;
}

static int print_muse_token(MuseOutput *out, uint32_t token,
                            const AOTVocabHeader *header, const uint32_t *offsets,
                            const uint8_t *strings) {
    if (token == MUSE_TOKEN_START) {
        close_reasoning(out);
        close_tool(out);
        out->header_n = 0;
        out->state = MUSE_HEADER;
        return 0;
    }
    if (token == MUSE_TOKEN_MESSAGE) {
        begin_message(out);
        return 0;
    }
    if (token == MUSE_TOKEN_EOM) {
        close_reasoning(out);
        close_tool(out);
        out->state = MUSE_TEXT;
        return 0;
    }
    if (token == MUSE_TOKEN_EOT || token == MUSE_TOKEN_END_OF_TEXT) {
        close_reasoning(out);
        close_tool(out);
        out->state = MUSE_TEXT;
        return 0;
    }

    const uint8_t *bytes;
    size_t length;
    if (out->state == MUSE_HEADER) {
        if (token_bytes(header, offsets, strings, token, &bytes, &length) ||
            out->header_n + length >= sizeof(out->header)) {
            fprintf(stderr, "[Muse Output] Invalid or oversized assistant header token %u.\n", token);
            return -1;
        }
        memcpy(out->header + out->header_n, bytes, length);
        out->header_n += length;
        return 0;
    }
    print_token(token, header, offsets, strings, out->color);
    return 0;
}

static void delimiter(int value) {
    putchar(value);
    fflush(stdout);
}

static void replay_progress(
    uint32_t current, uint64_t total, int color) {
    moirae_wire_flush();
    if (color) {
        printf(
            "\n[replaying %u/%llu tokens]\n",
            current, (unsigned long long)total);
    } else {
        printf(
            "%c%u/%llu%c", MOIRAE_WIRE_PROGRESS, current,
            (unsigned long long)total, MOIRAE_WIRE_SUB);
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    uint64_t session_id;
    int color = -1, have_id = 0, usage = 0, stream = 0, once = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--color")) color = 1;
        else if (!strcmp(argv[i], "--no-color")) color = 0;
        else if (!strcmp(argv[i], "--stream")) stream = 1;
        else if (!strcmp(argv[i], "--once")) once = 1;
        else if (!strcmp(argv[i], "--session-id") && i + 1 < argc && !have_id &&
                 !qwen_session_parse_id(argv[++i], &session_id)) have_id = 1;
        else usage = 1;
    }
    if (usage || !have_id || (stream && once)) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits> [--color | --no-color] "
                        "[--stream | --once]\n", argv[0]);
        return 1;
    }
    if (color < 0) color = isatty(STDOUT_FILENO);

    char root[4096], vocab_path[4096], socket_path[4096];
    if (moirae_path(root, sizeof(root))) return 1;
    int n = snprintf(vocab_path, sizeof(vocab_path),
                     "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/muse_vocab_aot.bin", root);
    if (n < 0 || (size_t)n >= sizeof(vocab_path) ||
        qwen_session_output_socket_path(session_id, socket_path, sizeof(socket_path))) {
        fprintf(stderr, "[Muse Output] Path is invalid or too long.\n");
        return 1;
    }
    size_t vocab_size = 0;
    void *map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!map) return 1;
    const AOTVocabHeader *header = map;
    if (header->vocab_size != MUSE_AOT_TEXT_VOCAB) {
        fprintf(stderr, "[Muse Output] %s has %u text tokens, expected %u.\n",
                vocab_path, header->vocab_size, MUSE_AOT_TEXT_VOCAB);
        munmap(map, vocab_size);
        return 1;
    }
    QwenSession session;
    if (qwen_session_open(session_id, 0, &session)) {
        munmap(map, vocab_size);
        return 1;
    }
    if (qwen_session_require_model(&session, QWEN_SESSION_MODEL)) {
        qwen_session_close(&session);
        munmap(map, vocab_size);
        return 1;
    }
    int sock = setup_uds_server(socket_path);
    if (sock < 0) {
        qwen_session_close(&session);
        munmap(map, vocab_size);
        return 1;
    }
    const uint32_t *offsets =
        (const uint32_t *)((const uint8_t *)map + header->off_offset_table);
    const uint8_t *strings = (const uint8_t *)map + header->off_string_pool;
    MuseOutput output = {.state = MUSE_HEADER, .color = color};
    fprintf(stderr, "[Muse Output] Listening for session %016llX on %s.\n",
            (unsigned long long)session_id, socket_path);
    if (stream) delimiter(0x01);

    int status = 0, shutting_down = 0;
    for (;;) {
        struct pollfd pfd = {.fd = sock, .events = POLLIN};
        int ready = poll(&pfd, 1, shutting_down ? 0 : -1);
        if (!ready) break;
        if (ready < 0) {
            if (errno == EINTR) continue;
            perror("[Muse Output] Failed waiting for UDS frames");
            status = 1;
            break;
        }
        UDSControlFrame frame;
        if (server_receive_frame(sock, &frame) != (int)sizeof(frame) ||
            frame.session_id != session_id)
            continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) {
            shutting_down = 1;
        } else if (frame.cmd == UDS_CMD_ECHO_PROGRESS) {
            replay_progress(
                frame.token_count, frame.history_offset, color);
        } else if (frame.cmd == UDS_CMD_ECHO_BEGIN) {
            reset_reply(&output);
            delimiter(0x02);
        } else if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            if (frame.history_offset >= session.history_size / sizeof(uint32_t)) {
                QwenSession resized;
                if (qwen_session_open(session_id, 0, &resized)) {
                    status = 1;
                    continue;
                }
                qwen_session_close(&session);
                session = resized;
            }
            uint64_t end = atomic_load_explicit(
                &session.metadata->end_offset, memory_order_acquire);
            if (frame.history_offset >= end ||
                frame.history_offset >= session.history_size / sizeof(uint32_t)) {
                fprintf(stderr, "[Muse Output] Invalid history offset %llu.\n",
                        (unsigned long long)frame.history_offset);
                status = 1;
                continue;
            }
            if (print_muse_token(&output, session.tokens[frame.history_offset],
                                 header, offsets, strings)) {
                status = 1;
                continue;
            }
        } else if (frame.cmd == UDS_CMD_ECHO_EOS) {
            if (frame.token_id != MUSE_TOKEN_EOT &&
                frame.token_id != MUSE_TOKEN_END_OF_TEXT) {
                fprintf(stderr, "[Muse Output] Invalid EOS token %u.\n", frame.token_id);
                status = 1;
                continue;
            }
            close_reasoning(&output);
            close_tool(&output);
            print_flush();
            delimiter(0x03);
            if (once) break;
        } else if (frame.cmd == UDS_CMD_ECHO_TRUNCATED ||
                   frame.cmd == UDS_CMD_ECHO_ERROR) {
            close_reasoning(&output);
            /* Abandon an incomplete call without emitting a successful close. */
            output.tool_open = 0;
            print_flush();
            delimiter(frame.cmd == UDS_CMD_ECHO_TRUNCATED ? 0x17 : 0x18);
            if (once) break;
        }
    }
    if (stream && !status) delimiter(0x04);
    if (qwen_session_sync(&session)) status = 1;
    qwen_session_close(&session);
    close(sock);
    if (unlink(socket_path)) status = 1;
    if (munmap(map, vocab_size)) status = 1;
    return status;
}
