#include "shm_ipc_protocol.h"
#include "qwen_session.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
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

static int wait_for_rollback(uint64_t session_id, uint64_t target) {
    const struct timespec delay = {.tv_sec = 0, .tv_nsec = 100000000};
    for (unsigned int attempt = 0; attempt < 300; ++attempt) {
        QwenSession session;
        if (qwen_session_open(session_id, 0, &session) == 0) {
            uint64_t end = atomic_load_explicit(
                &session.metadata->end_offset, memory_order_acquire);
            uint32_t status = atomic_load_explicit(
                &session.metadata->status, memory_order_acquire);
            uint64_t owner = atomic_load_explicit(
                &session.metadata->owner, memory_order_acquire);
            qwen_session_close(&session);
            if (end == target && status == QWEN_SESSION_READY &&
                qwen_session_owner_role(owner) == QWEN_SESSION_OWNER_NONE)
                return 0;
            if (status == QWEN_SESSION_ERROR) {
                fprintf(stderr, "[Shutdown] The backend could not roll back this turn.\n");
                return -1;
            }
        }
        nanosleep(&delay, NULL);
    }
    fprintf(stderr, "[Shutdown] Timed out waiting for the session to roll back to %llu.\n",
            (unsigned long long)target);
    return -1;
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Signal the active model backend to sync session files and shut down "
             "the output frontend, or roll back one checkpointed turn.");
        return 0;
    }
    uint64_t session_id = 0, rollback_to = 0;
    int have_session = 0, rollback = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc &&
            !have_session && qwen_session_parse_id(argv[i + 1], &session_id) == 0) {
            have_session = 1;
            i++;
        } else if (strcmp(argv[i], "--rollback-to") == 0 && i + 1 < argc && !rollback) {
            char* end = NULL;
            errno = 0;
            rollback_to = strtoull(argv[++i], &end, 10);
            if (errno || !end || *end) rollback_to = UINT64_MAX;
            rollback = 1;
        } else {
            have_session = 0;
            break;
        }
    }
    if (!have_session || (rollback && rollback_to == UINT64_MAX)) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits> "
                        "[--rollback-to <token-offset>]\n", argv[0]);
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
        fprintf(stderr, "[Shutdown] Could not connect to the model backend.\n");
        return 1;
    }

    UDSControlFrame frame = {
        .cmd = rollback ? UDS_CMD_ROLLBACK : UDS_CMD_SHUTDOWN,
        .session_id = session_id,
        .history_offset = rollback ? rollback_to : 0,
    };
    int send_result = send_control_frame(sock, &frame);
    close(sock);
    if (send_result != (int)sizeof(frame)) {
        perror("[Shutdown] Failed to send shutdown signal");
        return 1;
    }

    if (rollback) {
        puts("[Shutdown] Waiting for the rejected turn to be rolled back...");
        if (wait_for_rollback(session_id, rollback_to) != 0) return 1;
        puts("[Shutdown] Session checkpoint restored; the backend remains active.");
        return 0;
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
