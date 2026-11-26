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
    if (argc != 5 || strcmp(argv[1], "--session-id") != 0 ||
        strcmp(argv[3], "--tokenizer") != 0) {
        fprintf(stderr,
                "Usage: %s --session-id <id> --tokenizer <aot>\n",
                argv[0]);
        return 1;
    }
    uint64_t session_id;
    if (qwen_session_parse_id(argv[2], &session_id) != 0) return 1;
    size_t tokenizer_size;
    void *tokenizer = map_readonly_aot_file(argv[4], &tokenizer_size);
    if (!tokenizer) return 1;
    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) return 1;
    char path[4096];
    if (qwen_session_output_socket_path(session_id, path, sizeof(path)) != 0)
        return 1;
    int server = setup_uds_server(path);
    if (server < 0) return 1;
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
                fwrite(bytes, 1, length, stdout) != length) {
                result = 1;
                break;
            }
            fflush(stdout);
        } else if (frame.cmd == UDS_CMD_ECHO_EOS ||
                   frame.cmd == UDS_CMD_ECHO_TRUNCATED ||
                   frame.cmd == UDS_CMD_ECHO_ERROR) {
            if (frame.cmd == UDS_CMD_ECHO_ERROR) result = 1;
            break;
        } else if (frame.cmd == UDS_CMD_SHUTDOWN) {
            break;
        }
    }
    close(server);
    unlink(path);
    qwen_session_close(&session);
    munmap(tokenizer, tokenizer_size);
    return result;
}
