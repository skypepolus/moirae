#include "shm_ipc_protocol.h"
#include "qwen_session.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);

#define SHUTDOWN_TIMEOUT_SECONDS 600

static int socket_path_exists(const char* path) {
    struct stat st;
    if (lstat(path, &st) == 0) return 1;
    if (errno == ENOENT) return 0;
    perror("[Shutdown] Failed to inspect UDS socket");
    return -1;
}

static int wait_for_socket_shutdown(const char* path) {
    const struct timespec delay = {.tv_sec = 0, .tv_nsec = 100000000};
    for (unsigned int attempt = 0; attempt < SHUTDOWN_TIMEOUT_SECONDS * 10; ++attempt) {
        int exists = socket_path_exists(path);
        if (exists <= 0) return exists;
        nanosleep(&delay, NULL);
    }
    fprintf(stderr, "[Shutdown] Timed out waiting for %s to stop.\n", path);
    return -1;
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Signal the Qwen backend to sync active session files and shut down "
             "the output frontend.");
        return 0;
    }
    uint64_t session_id;
    if (argc != 3 || strcmp(argv[1], "--session-id") != 0 ||
        qwen_session_parse_id(argv[2], &session_id) != 0) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits>\n", argv[0]);
        return 2;
    }

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(session_id, backend_path, sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(session_id, output_path, sizeof(output_path)) != 0) {
        return 1;
    }
    int output_was_running = socket_path_exists(output_path);
    if (output_was_running < 0) return 1;

    int sock = connect_uds(backend_path);
    if (sock < 0) {
        fprintf(stderr, "[Shutdown] Could not connect to the Qwen backend.\n");
        return 1;
    }

    UDSControlFrame frame = {.cmd = UDS_CMD_SHUTDOWN, .session_id = session_id};
    int send_result = send_control_frame(sock, &frame);
    close(sock);
    if (send_result != (int)sizeof(frame)) {
        perror("[Shutdown] Failed to send shutdown signal");
        return 1;
    }

    puts("[Shutdown] Waiting for session files to sync and processes to exit...");
    if (wait_for_socket_shutdown(backend_path) != 0) return 1;
    if (output_was_running &&
        wait_for_socket_shutdown(output_path) != 0) {
        return 1;
    }
    puts("[Shutdown] Backend and active output frontend have shut down.");
    return 0;
}
