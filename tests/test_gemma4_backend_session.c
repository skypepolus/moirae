/* End-to-end session test for the Gemma 4 31B backend (Step 3a).
 *
 * Drives a greedy backend binary through the real QwenSession/UDS
 * protocol: create a session, start the backend, submit the 13-token
 * prompt used by the parity tests (claiming the history exactly like
 * the input frontend does), and collect the generated tokens from the
 * output socket. The first six greedy tokens are known from the CLI
 * parity runs: 1174, 563, 496, 1594, 529, 506.
 *
 * Usage: test_gemma4_backend_session <backend-binary> <q4_k_m-aot>
 */

#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdatomic.h>

#include "gemma4_model_config.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

extern int setup_uds_server(const char* socket_path);
extern int server_receive_frame(int sock, UDSControlFrame* frame);
extern int connect_uds(const char* socket_path);
extern int send_control_frame(int sock, const UDSControlFrame* frame);

static const int32_t PROMPT[] = {9259, 236764, 1902, 236888, 1174, 563, 496,
                                 1594, 529, 506, 147224, 3958, 236761};
static const uint32_t EXPECTED[] = {1174, 563, 496, 1594, 529, 506};
#define N_EXPECTED 6

static int failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                    \
        }                                                                  \
    } while (0)

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <backend-binary> <q4_k_m-aot>\n", argv[0]);
        return 2;
    }
    const char* backend_binary = argv[1];
    const char* aot_path = argv[2];

    uint64_t session_id = 0;
    QwenSession session;
    if (qwen_session_create_unique(&session_id, &session) != 0) {
        fprintf(stderr, "Failed to create session.\n");
        return 1;
    }
    qwen_session_close(&session);
    printf("Session %016llX\n", (unsigned long long)session_id);

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(session_id, backend_path,
                                         sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(session_id, output_path,
                                        sizeof(output_path)) != 0) {
        return 1;
    }

    /* Output socket first: the backend connects to it when it starts
     * generating, so it must be listening before the prompt is sent. */
    int out_sock = setup_uds_server(output_path);
    if (out_sock < 0) {
        fprintf(stderr, "Failed to bind output socket.\n");
        return 1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        setenv("MOIRAE_GEMMA4_WEIGHTS", aot_path, 1);
        setenv("MOIRAE_GEMMA4_MAX_GEN_TOKENS", "6", 1);
        char id_text[32];
        snprintf(id_text, sizeof(id_text), "%016llX", (unsigned long long)session_id);
        execl(backend_binary, backend_binary, "--session-id", id_text,
              "--shutdown-on-complete", (char*)NULL);
        perror("exec backend");
        _exit(127);
    }

    /* Wait for the backend to claim the session and bind its socket. */
    int ready = 0;
    for (int i = 0; i < 300 && !ready; i++) {
        ready = access(backend_path, F_OK) == 0;
        if (!ready) usleep(100000);
    }
    CHECK(ready);
    if (!ready) {
        kill(pid, 9);
        waitpid(pid, NULL, 0);
        return 1;
    }
    usleep(500000);

    /* Submit the prompt exactly like input_protocol.h's submit_tokens. */
    if (qwen_session_open(session_id, 0, &session) != 0) {
        fprintf(stderr, "Failed to reopen session.\n");
        kill(pid, 9);
        waitpid(pid, NULL, 0);
        return 1;
    }
    uint64_t input_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_INPUT, (uint32_t)getpid());
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    uint64_t observed_owner = no_owner;
    CHECK(atomic_compare_exchange_strong_explicit(
        &session.metadata->owner, &observed_owner, input_owner,
        memory_order_acq_rel, memory_order_acquire));
    uint32_t expected_status = QWEN_SESSION_READY;
    CHECK(atomic_compare_exchange_strong_explicit(
        &session.metadata->status, &expected_status, QWEN_SESSION_INPUT_WRITING,
        memory_order_acq_rel, memory_order_acquire));
    memcpy(session.tokens, PROMPT, sizeof(PROMPT));
    atomic_store_explicit(&session.metadata->end_offset, sizeof(PROMPT) / sizeof(PROMPT[0]),
                          memory_order_release);
    atomic_store_explicit(&session.metadata->status, QWEN_SESSION_PROMPT_READY,
                          memory_order_release);

    int uds_sock = connect_uds(backend_path);
    CHECK(uds_sock >= 0);
    if (uds_sock >= 0) {
        UDSControlFrame frame = {.cmd = UDS_CMD_SUBMIT_PROMPT,
                                 .session_id = session_id,
                                 .token_count = sizeof(PROMPT) / sizeof(PROMPT[0]),
                                 .history_offset = 0};
        CHECK(send_control_frame(uds_sock, &frame) == (int)sizeof(frame));
        close(uds_sock);
    }
    qwen_session_close(&session);

    /* Collect generated tokens from the output socket. */
    uint32_t got[N_EXPECTED];
    int got_count = 0;
    int saw_end = 0;
    for (int guard = 0; guard < 120 && !saw_end; guard++) {
        struct pollfd pfd = {.fd = out_sock, .events = POLLIN};
        if (poll(&pfd, 1, 5000) <= 0) break;
        UDSControlFrame frame;
        if (server_receive_frame(out_sock, &frame) != (int)sizeof(frame)) break;
        if (frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            if (got_count < N_EXPECTED) got[got_count] = frame.history_offset;
            got_count++;
        } else if (frame.cmd == UDS_CMD_ECHO_EOS ||
                   frame.cmd == UDS_CMD_ECHO_TRUNCATED ||
                   frame.cmd == UDS_CMD_ECHO_ERROR) {
            saw_end = 1;
            printf("Reply ended with cmd 0x%02x\n", frame.cmd);
        }
    }
    CHECK(got_count == N_EXPECTED);
    CHECK(saw_end);
    for (int i = 0; i < N_EXPECTED && i < got_count; i++) {
        /* The output frontend turns history_offset into the token; the
         * backend wrote it into the session history. Read it back. */
        if (qwen_session_open(session_id, 0, &session) == 0) {
            uint32_t token = session.tokens[i + sizeof(PROMPT) / sizeof(PROMPT[0])];
            printf("generated %d: token %u (expected %u)\n", i, token, EXPECTED[i]);
            CHECK(token == EXPECTED[i]);
            qwen_session_close(&session);
        }
    }

    /* Shut the backend down through the protocol. */
    int shutdown_sock = connect_uds(backend_path);
    if (shutdown_sock >= 0) {
        UDSControlFrame shutdown_frame = {.cmd = UDS_CMD_SHUTDOWN,
                                          .session_id = session_id};
        send_control_frame(shutdown_sock, &shutdown_frame);
        close(shutdown_sock);
    }
    close(out_sock);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "Backend exited abnormally (status %d).\n", status);
        failures++;
    }

    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_gemma4_backend_session: all checks passed\n");
    return 0;
}