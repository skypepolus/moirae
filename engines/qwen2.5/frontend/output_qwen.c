#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "shm_ipc_protocol.h"
#include "qwen_session.h"

void* map_readonly_aot_file(const char* filepath, size_t* out_size);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);

static void print_token(uint32_t token_id, const AOTVocabHeader* header,
                        const uint32_t* offset_table, const uint8_t* string_pool) {
    switch (token_id) {
        case QWEN_TOKEN_ENDOFTEXT: printf("\033[31m<|%s|>\033[0m", "endoftext"); break;
        case 151644: printf("\033[31m<|%s|>\033[0m", "im_start"); break;
        case QWEN_TOKEN_IM_END: printf("\033[31m<|%s|>\033[0m", "im_end"); break;
        case 151646: printf("\033[31m<|%s|>\033[0m", "object_ref_start"); break;
        case 151647: printf("\033[31m<|%s|>\033[0m", "object_ref_end"); break;
        case 151648: printf("\033[31m<|%s|>\033[0m", "box_start"); break;
        case 151649: printf("\033[31m<|%s|>\033[0m", "box_end"); break;
        case 151650: printf("\033[31m<|%s|>\033[0m", "quad_start"); break;
        case 151651: printf("\033[31m<|%s|>\033[0m", "quad_end"); break;
        case 151652: printf("\033[31m<|%s|>\033[0m", "vision_start"); break;
        case 151653: printf("\033[31m<|%s|>\033[0m", "vision_end"); break;
        case 151654: printf("\033[31m<|%s|>\033[0m", "vision_pad"); break;
        case 151655: printf("\033[31m<|%s|>\033[0m", "image_pad"); break;
        case 151656: printf("\033[31m<|%s|>\033[0m", "video_pad"); break;
        case 151657: printf("\033[32m%s\033[0m", "<tool_call>"); break;
        case 151658: printf("\033[32m%s\033[0m", "</tool_call>"); break;
        case 151659: printf("\033[31m<|%s|>\033[0m", "fim_prefix"); break;
        case 151660: printf("\033[31m<|%s|>\033[0m", "fim_middle"); break;
        case 151661: printf("\033[31m<|%s|>\033[0m", "fim_suffix"); break;
        case 151662: printf("\033[31m<|%s|>\033[0m", "fim_pad"); break;
        case 151663: printf("\033[31m<|%s|>\033[0m", "repo_name"); break;
        case 151664: printf("\033[31m<|%s|>\033[0m", "file_sep"); break;
        default:
            if (token_id < header->vocab_size) {
                uint64_t start = offset_table[token_id];
                uint64_t end = token_id + 1 < header->vocab_size
                                   ? offset_table[token_id + 1]
                                   : header->string_pool_size;
                if (end <= start || end > header->string_pool_size) {
                    fprintf(stderr, "[Output Frontend] Invalid AOT string offset for token %u.\n",
                            token_id);
                    break;
                }
                fwrite(string_pool + start, 1, (size_t)(end - start - 1), stdout);
            }
    }
    fflush(stdout);
}

int main(int argc, char** argv) {
    uint64_t session_id;
    if (argc != 3 || strcmp(argv[1], "--session-id") != 0 ||
        qwen_session_parse_id(argv[2], &session_id) != 0) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits>\n", argv[0]);
        return 1;
    }
    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Output Frontend] HOME environment variable not set.\n");
        return 1;
    }
    char vocab_path[4096], socket_path[4096];
    int n = snprintf(vocab_path, sizeof(vocab_path),
                     "%s/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin", home);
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
    printf("[Output Frontend] Listening for session %016llX on %s.\n",
           (unsigned long long)session_id, socket_path);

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
            print_token(session.tokens[frame.history_offset], header, offsets, strings);
        } else if (frame.cmd == UDS_CMD_ECHO_EOS) {
            if (frame.token_id != QWEN_TOKEN_ENDOFTEXT &&
                frame.token_id != QWEN_TOKEN_IM_END) {
                fprintf(stderr, "[Output Frontend] Invalid EOS token %u.\n", frame.token_id);
                status = 1;
                continue;
            }
            print_token(frame.token_id, header, offsets, strings);
        }
    }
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
