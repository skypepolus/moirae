#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "shm_ipc_protocol.h"
#include "moirae_wire.h"
#include "qwen_session.h"
#include "qwen_tokens.h"
#include "qwen_model_config.h"

void* map_readonly_aot_file(const char* filepath, size_t* out_size);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);

/* Writes a reply delimiter: STX at the start, then ETX (the model ended the
 * reply), ETB (it was cut off) or CAN (the backend failed). EOT and SOH only
 * frame a --stream. A held incomplete character is written first. */
static void write_delimiter(int delimiter) {
    print_flush();
    putchar(delimiter);
    fflush(stdout);
}

int main(int argc, char** argv) {
    uint64_t session_id;
    /* Control tokens the model generates are written as coloured text for a
     * person and as GS name SUB for a program: coloured when standard output
     * is a terminal, unless --color or --no-color says otherwise. */
    int color = -1, have_id = 0, usage = 0, stream = 0, once = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--color") == 0) color = 1;
        else if (strcmp(argv[i], "--no-color") == 0) color = 0;
        else if (strcmp(argv[i], "--stream") == 0) stream = 1;
        else if (strcmp(argv[i], "--once") == 0) once = 1;
        else if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc && !have_id &&
                 qwen_session_parse_id(argv[++i], &session_id) == 0) have_id = 1;
        else usage = 1;
    }
    if (usage || !have_id || (stream && once)) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits> [--color | --no-color] "
                        "[--stream | --once]\n", argv[0]);
        return 1;
    }
    if (color < 0) color = isatty(STDOUT_FILENO);
    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;
    char vocab_path[4096], socket_path[4096];
#ifndef MOIRAE_VOCAB_AOT_FILE
#define MOIRAE_VOCAB_AOT_FILE "qwen_vocab_aot.bin"
#endif
    int n = snprintf(vocab_path, sizeof(vocab_path),
                     "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/" MOIRAE_VOCAB_AOT_FILE, moirae_root);
    if (n < 0 || (size_t)n >= sizeof(vocab_path) ||
        qwen_session_output_socket_path(session_id, socket_path, sizeof(socket_path)) != 0) {
        fprintf(stderr, "[Output Frontend] Path is invalid or too long.\n");
        return 1;
    }
    size_t vocab_size = 0;
    void* vocab_map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!vocab_map) return 1;
    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) {
        munmap(vocab_map, vocab_size);
        return 1;
    }
    if (qwen_session_require_model(&session, QWEN_SESSION_MODEL) != 0) {
        qwen_session_close(&session);
        munmap(vocab_map, vocab_size);
        return 1;
    }
    int sock = setup_uds_server(socket_path);
    if (sock < 0) {
        qwen_session_close(&session);
        munmap(vocab_map, vocab_size);
        return 1;
    }
    AOTVocabHeader* header = vocab_map;
    uint32_t* offsets = (uint32_t*)((uint8_t*)vocab_map + header->off_offset_table);
    uint8_t* strings = (uint8_t*)vocab_map + header->off_string_pool;
    /* Standard output carries only replies; messages for a person go to standard error. */
    fprintf(stderr, "[Output Frontend] Listening for session %016llX on %s.\n",
           (unsigned long long)session_id, socket_path);
    /* SOH announces that several replies follow; EOT ends the stream. */
    if (stream) {
        putchar(0x01);
        fflush(stdout);
    }

    int status = 0, shutting_down = 0;
    while (1) {
        struct pollfd pfd = {.fd = sock, .events = POLLIN};
        int ready = poll(&pfd, 1, shutting_down ? 0 : -1);
        if (ready == 0) break;
        if (ready < 0) {
            if (errno == EINTR) continue;
            perror("[Output Frontend] Failed waiting for UDS frames");
            status = 1;
            break;
        }
        UDSControlFrame frame;
        if (server_receive_frame(sock, &frame) != (int)sizeof(frame) ||
            frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) {
            shutting_down = 1;
        } else if (frame.cmd == UDS_CMD_ECHO_PROGRESS || frame.cmd == UDS_CMD_ECHO_PREFILL) {
            moirae_wire_progress(frame.token_count, frame.history_offset,
                                 frame.cmd == UDS_CMD_ECHO_PROGRESS, color);
        } else if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            if (frame.history_offset >= session.history_size / sizeof(uint32_t)) {
                QwenSession resized;
                if (qwen_session_open(session_id, 0, &resized) != 0) {
                    status = 1;
                    continue;
                }
                qwen_session_close(&session);
                session = resized;
            }
            uint64_t end = atomic_load_explicit(&session.metadata->end_offset,
                                                 memory_order_acquire);
            if (frame.history_offset >= end ||
                frame.history_offset >= session.history_size / sizeof(uint32_t)) {
                fprintf(stderr, "[Output Frontend] Invalid history offset %llu.\n",
                        (unsigned long long)frame.history_offset);
                status = 1;
                continue;
            }
            print_token(session.tokens[frame.history_offset], header, offsets, strings, color);
        } else if (frame.cmd == UDS_CMD_ECHO_EOS) {
            if (frame.token_id != QWEN_TOKEN_ENDOFTEXT &&
                frame.token_id != QWEN_TOKEN_IM_END) {
                fprintf(stderr, "[Output Frontend] Invalid EOS token %u.\n", frame.token_id);
                status = 1;
                continue;
            }
            write_delimiter(0x03);
            if (once) break;
        } else if (frame.cmd == UDS_CMD_ECHO_BEGIN) {
            write_delimiter(0x02);
        } else if (frame.cmd == UDS_CMD_ECHO_TRUNCATED) {
            write_delimiter(0x17);
            if (once) break;
        } else if (frame.cmd == UDS_CMD_ECHO_ERROR) {
            write_delimiter(0x18);
            if (once) break;
        }
    }
    if (stream && status == 0) write_delimiter(0x04);
    uint64_t end = atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
    if (end > session.history_size / sizeof(uint32_t)) {
        QwenSession resized;
        if (qwen_session_open(session_id, 0, &resized) != 0) {
            status = 1;
        } else {
            qwen_session_close(&session);
            session = resized;
        }
    }
    if (qwen_session_sync(&session) != 0) status = 1;
    qwen_session_close(&session);
    close(sock);
    if (unlink(socket_path) != 0) {
        perror("[Output Frontend] Failed to remove socket");
        status = 1;
    }
    if (munmap(vocab_map, vocab_size) != 0) {
        perror("[Output Frontend] Failed to unmap vocabulary");
        status = 1;
    }
    return status;
}
