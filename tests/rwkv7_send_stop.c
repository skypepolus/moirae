#include "qwen_session.h"
#include "rwkv7_protocol.h"
#include "shm_ipc_protocol.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);

/* Test helper: asks the backend of a session to end its current reply. */
int main(int argc, char **argv) {
    uint64_t session_id;
    char path[4096];
    if (argc != 3 || strcmp(argv[1], "--session-id") != 0 ||
        qwen_session_parse_id(argv[2], &session_id) != 0 ||
        qwen_session_backend_socket_path(session_id, path, sizeof(path)) != 0)
        return 2;
    int socket = connect_uds(path);
    if (socket < 0) return 1;
    UDSControlFrame frame = {
        .cmd = RWKV7_CMD_STOP_REPLY, .session_id = session_id
    };
    int sent = send_control_frame(socket, &frame);
    close(socket);
    return sent == (int)sizeof(frame) ? 0 : 1;
}
