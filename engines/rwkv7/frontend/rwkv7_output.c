#include "ananke_rwkv_tokenizer.h"
#include "qwen_session.h"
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

int main(int argc, char **argv) {
    const char *session_text = NULL;
    const char *tokenizer_path = NULL;
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--session-id") == 0 && ++index < argc)
            session_text = argv[index];
        else if (strcmp(argv[index], "--tokenizer") == 0 && ++index < argc)
            tokenizer_path = argv[index];
        else if (strcmp(argv[index], "--stream") == 0 ||
                 strcmp(argv[index], "--no-color") == 0 ||
                 strcmp(argv[index], "--color") == 0) {
        } else {
            fprintf(stderr, "[RWKV7] Unknown output frontend argument.\n");
            return 1;
        }
    }
    if (!session_text || !tokenizer_path) {
        fprintf(stderr,
                "Usage: %s --session-id <id> --tokenizer <aot>\n",
                argv[0]);
        return 1;
    }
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
    int server = setup_uds_server(path);
    if (server < 0) return 1;
    putchar(0x01);
    fflush(stdout);
    int result = 0;
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) !=
                (int)sizeof(frame) ||
            frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            const uint8_t *bytes;
            size_t length;
            if (frame.history_offset >= atomic_load(
                    &session.metadata->end_offset) ||
                ananke_rwkv_token_bytes(
                    tokenizer, tokenizer_size,
                    session.tokens[frame.history_offset],
                    &bytes, &length
                ) != 0 ||
                putchar(0x1e) == EOF ||
                fwrite(bytes, 1, length, stdout) != length ||
                putchar(0x1a) == EOF) {
                result = 1;
                break;
            }
            fflush(stdout);
        } else if (frame.cmd == UDS_CMD_ECHO_BEGIN) {
            putchar(0x02);
            fflush(stdout);
        } else if (frame.cmd == UDS_CMD_ECHO_EOS ||
                   frame.cmd == UDS_CMD_ECHO_TRUNCATED ||
                   frame.cmd == UDS_CMD_ECHO_ERROR) {
            if (frame.cmd == UDS_CMD_ECHO_ERROR) result = 1;
            putchar(frame.cmd == UDS_CMD_ECHO_EOS ? 0x03 :
                    frame.cmd == UDS_CMD_ECHO_TRUNCATED ? 0x17 : 0x18);
            fflush(stdout);
            break;
        } else if (frame.cmd == UDS_CMD_SHUTDOWN) {
            break;
        }
    }
    close(server);
    unlink(path);
    qwen_session_close(&session);
    munmap(tokenizer, tokenizer_size);
    putchar(0x04);
    fflush(stdout);
    return result;
}
