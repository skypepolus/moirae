#include "ananke_rwkv_tokenizer.h"
#include "moirae_wire.h"
#include "qwen_session.h"
#include "rwkv7_protocol.h"
#include "shm_ipc_protocol.h"

#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

void *map_readonly_aot_file(const char *filepath, size_t *out_size);
int setup_uds_server(const char *socket_path);
int server_receive_frame(int sock, UDSControlFrame *frame);
int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);

static unsigned char pending[4096];
static size_t pending_length;
/*
 * The official prompt ends in "<think></think"; the model emits ">" and
 * usually a newline before the reply, which clients must not see.
 */
static int reply_start;
static int reply_bracket_checked;
/* A completed tool call ends the reply: anything after it is the model
 * inventing the tool's result and the rest of the conversation. */
static int call_open;
static int call_closed;
static int reply_stopped;

/*
 * Control tokens are written as GS name SUB for a program and as coloured text for a person, and
 * text as RS text SUB or bare (PROTOCOL.md). Bytes that are not text, and a UTF-8 character split
 * between tokens, are handled by moirae_wire_text.
 */
static int color;

static int write_text(const unsigned char *bytes, size_t length) {
    moirae_wire_text(bytes, length, color);
    return 1;
}

static int write_control(const unsigned char *bytes, size_t length) {
    moirae_wire_flush();
    if (color) {
        /* "<tool_call>" and the like are green; <|...|> tokens are red, as in the other frontends. */
        printf("%s%.*s\033[0m", length > 1 && bytes[1] == '|' ? "\033[31m" : "\033[32m",
               (int)length, (const char *)bytes);
        return 1;
    }
    return putchar(0x1d) != EOF &&
        fwrite(bytes, 1, length, stdout) == length &&
        putchar(0x1a) != EOF;
}

/* A reply delimiter: a held incomplete character is written first. */
static void write_delimiter(int delimiter) {
    moirae_wire_flush();
    putchar(delimiter);
    fflush(stdout);
}

static size_t longest_marker_prefix(void) {
    static const char *markers[] = {"<tool_call>", "</tool_call>"};
    size_t longest = 0;
    for (size_t marker_index = 0; marker_index < 2; ++marker_index) {
        size_t marker_length = strlen(markers[marker_index]);
        for (size_t length = 1;
             length < marker_length && length <= pending_length; ++length) {
            if (memcmp(pending + pending_length - length,
                       markers[marker_index], length) == 0 &&
                length > longest) longest = length;
        }
    }
    return longest;
}

static const unsigned char *find_bytes(
    const unsigned char *data, size_t data_length,
    const char *needle, size_t needle_length
) {
    if (needle_length == 0 || needle_length > data_length) return NULL;
    for (size_t offset = 0; offset <= data_length - needle_length; ++offset) {
        if (memcmp(data + offset, needle, needle_length) == 0)
            return data + offset;
    }
    return NULL;
}

static int flush_pending(int all) {
    static const char *markers[] = {"<tool_call>", "</tool_call>"};
    while (pending_length) {
        size_t marker_index = 0;
        size_t marker_length = 0;
        size_t marker_offset = SIZE_MAX;
        for (size_t index = 0; index < 2; ++index) {
            const unsigned char *match = find_bytes(
                pending, pending_length, markers[index],
                strlen(markers[index])
            );
            if (match && (size_t)(match - pending) < marker_offset) {
                marker_index = index;
                marker_length = strlen(markers[index]);
                marker_offset = (size_t)(match - pending);
            }
        }
        if (marker_offset != SIZE_MAX) {
            if (!write_text(pending, marker_offset) ||
                !write_control(
                    (const unsigned char *)markers[marker_index],
                    marker_length
                )) return -1;
            if (marker_index == 0) {
                call_open = 1;
            } else if (call_open) {
                call_closed = 1;
                pending_length = 0;
                return 0;
            }
            pending_length -= marker_offset + marker_length;
            memmove(
                pending, pending + marker_offset + marker_length,
                pending_length
            );
            continue;
        }
        size_t keep = all ? 0 : longest_marker_prefix();
        size_t emit = pending_length - keep;
        if (!write_text(pending, emit)) return -1;
        memmove(pending, pending + emit, keep);
        pending_length = keep;
        return 0;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *session_text = NULL;
    const char *tokenizer_path = NULL;
    int stream = 0, once = 0, usage = 0;
    color = -1;
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--session-id") == 0 && index + 1 < argc && !session_text)
            session_text = argv[++index];
        else if (strcmp(argv[index], "--tokenizer") == 0 && index + 1 < argc)
            tokenizer_path = argv[++index];
        else if (strcmp(argv[index], "--stream") == 0)
            stream = 1;
        else if (strcmp(argv[index], "--once") == 0)
            once = 1;
        else if (strcmp(argv[index], "--no-color") == 0)
            color = 0;
        else if (strcmp(argv[index], "--color") == 0)
            color = 1;
        else
            usage = 1;
    }
    if (usage || !session_text || !tokenizer_path || (stream && once)) {
        fprintf(stderr,
                "Usage: %s --session-id <16-hex-digits> --tokenizer <aot> [--color | --no-color] "
                "[--stream | --once]\n", argv[0]);
        return 1;
    }
    if (color < 0) color = isatty(STDOUT_FILENO);
    uint64_t session_id;
    if (qwen_session_parse_id(session_text, &session_id) != 0) return 1;
    size_t tokenizer_size;
    void *tokenizer = map_readonly_aot_file(tokenizer_path, &tokenizer_size);
    if (!tokenizer) return 1;
    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) return 1;
    char path[4096];
    if (qwen_session_output_socket_path(session_id, path, sizeof(path)) != 0)
        return 1;
    char backend_path[4096];
    if (qwen_session_backend_socket_path(
            session_id, backend_path, sizeof(backend_path)
        ) != 0) return 1;
    int server = setup_uds_server(path);
    if (server < 0) return 1;
    /* SOH announces that several replies follow; EOT ends the stream. */
    if (stream) {
        putchar(0x01);
        fflush(stdout);
    }
    int result = 0;
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) !=
                (int)sizeof(frame) ||
            frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            if (reply_stopped) continue;
            const uint8_t *bytes;
            size_t length;
            if (frame.history_offset >= atomic_load(
                    &session.metadata->end_offset) ||
                ananke_rwkv_token_bytes(
                    tokenizer, tokenizer_size,
                    session.tokens[frame.history_offset],
                    &bytes, &length
                ) != 0) {
                result = 1;
                break;
            }
            if (reply_start && length > 0) {
                size_t skip = 0;
                if (!reply_bracket_checked) {
                    reply_bracket_checked = 1;
                    if (bytes[0] == '>') skip = 1;
                }
                while (skip < length &&
                       (bytes[skip] == ' ' || bytes[skip] == '\n' ||
                        bytes[skip] == '\r' || bytes[skip] == '\t')) ++skip;
                if (skip < length) reply_start = 0;
                bytes += skip;
                length -= skip;
            }
            if (length > sizeof(pending) - pending_length ||
                (memcpy(pending + pending_length, bytes, length),
                 pending_length += length, flush_pending(0) != 0)) {
                result = 1;
                break;
            }
            fflush(stdout);
            if (call_closed && !reply_stopped) {
                reply_stopped = 1;
                int backend = connect_uds(backend_path);
                if (backend >= 0) {
                    UDSControlFrame stop = {
                        .cmd = RWKV7_CMD_STOP_REPLY,
                        .session_id = session_id
                    };
                    send_control_frame(backend, &stop);
                    close(backend);
                }
            }
        } else if (frame.cmd == UDS_CMD_ECHO_PROGRESS || frame.cmd == UDS_CMD_ECHO_PREFILL) {
            moirae_wire_progress(frame.token_count, frame.history_offset,
                                 frame.cmd == UDS_CMD_ECHO_PROGRESS, color);
        } else if (frame.cmd == UDS_CMD_ECHO_BEGIN) {
            reply_start = 1;
            reply_bracket_checked = 0;
            call_open = call_closed = reply_stopped = 0;
            write_delimiter(0x02);
        } else if (frame.cmd == UDS_CMD_ECHO_EOS ||
                   frame.cmd == UDS_CMD_ECHO_TRUNCATED ||
                   frame.cmd == UDS_CMD_ECHO_ERROR) {
            if (flush_pending(1) != 0) result = 1;
            write_delimiter(frame.cmd == UDS_CMD_ECHO_EOS ? 0x03 :
                            frame.cmd == UDS_CMD_ECHO_TRUNCATED ? 0x17 : 0x18);
            /* Every reply is served until shutdown, unless --once. */
            if (once || result) break;
        } else if (frame.cmd == UDS_CMD_SHUTDOWN) {
            break;
        }
    }
    close(server);
    unlink(path);
    qwen_session_close(&session);
    munmap(tokenizer, tokenizer_size);
    if (stream && result == 0) write_delimiter(0x04);
    return result;
}
