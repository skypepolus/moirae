#include "moirae_memory.h"
#include "qwen_session.h"
#include "rwkv7_metal.h"
#include "rwkv7_protocol.h"
#include "rwkv7_session.h"
#include "shm_ipc_protocol.h"
#include "prefill_progress.h"

#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <mach-o/dyld.h>

int setup_uds_server(const char *socket_path);
int server_receive_frame(int sock, UDSControlFrame *frame);
int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);

static void release_owner(QwenSession *session, uint64_t owner) {
    uint64_t expected = owner;
    uint64_t none = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    atomic_compare_exchange_strong_explicit(
        &session->metadata->owner, &expected, none,
        memory_order_release, memory_order_relaxed
    );
}

/* Drains queued control frames between tokens; returns 1 to end the reply. */
static int reply_stop_requested(
    int server, uint64_t session_id, int *shutdown_requested
) {
    UDSControlFrame frame;
    int stop = 0;
    while (recv(server, &frame, sizeof(frame), MSG_DONTWAIT) ==
           (ssize_t)sizeof(frame)) {
        if (frame.session_id != session_id) continue;
        if (frame.cmd == RWKV7_CMD_STOP_REPLY) stop = 1;
        else if (frame.cmd == UDS_CMD_SHUTDOWN) *shutdown_requested = 1;
    }
    return stop;
}

static uint32_t greedy(const float *logits, uint32_t count) {
    uint32_t result = 0;
    for (uint32_t index = 1; index < count; ++index)
        if (logits[index] > logits[result]) result = index;
    return result;
}

int main(int argc, char **argv) {
    uint64_t session_id = 0;
    int shutdown_complete = 0;
    if (argc < 3 || strcmp(argv[1], "--session-id") != 0 ||
        qwen_session_parse_id(argv[2], &session_id) != 0) {
        fprintf(stderr,
                "Usage: %s --session-id <16-hex-digits> "
                "[--shutdown-on-complete]\n", argv[0]);
        return 1;
    }
    for (int index = 3; index < argc; ++index) {
        if (strcmp(argv[index], "--shutdown-on-complete") == 0)
            shutdown_complete = 1;
        else return 1;
    }
    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;
    const char *metallib = getenv("MOIRAE_RWKV7_METALLIB");
    char default_metallib[4096];
    if (!metallib || !metallib[0]) {
        uint32_t size = sizeof(default_metallib);
        if (_NSGetExecutablePath(default_metallib, &size) != 0) return 1;
        char *slash = strrchr(default_metallib, '/');
        if (!slash) return 1;
        int length = snprintf(
            slash + 1, sizeof(default_metallib) -
                (size_t)(slash + 1 - default_metallib),
            "rwkv7_state.metallib"
        );
        if (length < 0 ||
            (size_t)length >= sizeof(default_metallib) -
                (size_t)(slash + 1 - default_metallib)) return 1;
        metallib = default_metallib;
    }
    const char *aot = getenv("MOIRAE_RWKV7_WEIGHTS");
    char default_aot[4096];
    if (!aot || !aot[0]) {
        int length = snprintf(
            default_aot, sizeof(default_aot),
            "%s/weights/rwkv7-1.5b-20260805-fp16.aot", moirae_root
        );
        if (length < 0 || (size_t)length >= sizeof(default_aot)) return 1;
        aot = default_aot;
    }

    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) return 1;
    int lock = qwen_session_claim_backend(
        session_id, &session, (uint32_t)getpid(), QWEN_SESSION_MODEL
    );
    if (lock < 0) return 1;

    Rwkv7Metal *metal = rwkv7_metal_init(metallib);
    Rwkv7Model *model = metal ? rwkv7_model_open(metal, aot) : NULL;
    uint64_t mapped_bytes = 0, reserved_bytes = 0;
    if (!model ||
        rwkv7_model_budget(model, &mapped_bytes, &reserved_bytes) != 0 ||
        moirae_budget_check("RWKV7", mapped_bytes, reserved_bytes) != 0) {
        return 1;
    }
    Rwkv7ModelState *state = rwkv7_model_state_create(model);
    if (!state) return 1;
    const Rwkv7ModelConfig *config = rwkv7_model_config(model);
    int loaded = rwkv7_session_state_load(session_id, model, state);
    if (loaded < 0) return 1;
    /* Reserved by the static array; only the pages in use are touched. */
    static float logits[RWKV7_MAX_VOCAB];
    if (qwen_session_record_precision(
            &session, QWEN_SESSION_MODEL,
            strstr(aot, "q8") ? "q8_0" : "fp16"
        ) != 0) return 1;
    if (qwen_session_set_backend_info(
            &session, (uint32_t)getpid(), ""
        ) != 0) return 1;

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(
            session_id, backend_path, sizeof(backend_path)
        ) != 0 ||
        qwen_session_output_socket_path(
            session_id, output_path, sizeof(output_path)
        ) != 0) return 1;
    int server = setup_uds_server(backend_path);
    if (server < 0) return 1;
    fprintf(stderr, "[RWKV7] Ready for session %016llX.\n",
            (unsigned long long)session_id);

    uint64_t processed = 0;
    if (rwkv7_session_position(
            state, loaded == 0,
            atomic_load_explicit(&session.metadata->start_offset,
                                 memory_order_acquire),
            atomic_load_explicit(&session.metadata->end_offset,
                                 memory_order_acquire),
            atomic_load_explicit(&session.metadata->history_epoch,
                                 memory_order_acquire),
            &processed
        ) == RWKV7_POSITION_INCONSISTENT) {
        fprintf(stderr, "[RWKV7] Saved state does not match the session history.\n");
        return 1;
    }
    int result = 0;
    int shutdown_requested = 0;
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) !=
                (int)sizeof(frame) ||
            frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;

        uint64_t input_owner = atomic_load_explicit(
            &session.metadata->owner, memory_order_acquire
        );
        uint64_t backend_owner = qwen_session_owner_value(
            QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid()
        );
        uint64_t expected_owner = input_owner;
        if (qwen_session_owner_role(input_owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(
                &session.metadata->owner, &expected_owner, backend_owner,
                memory_order_acq_rel, memory_order_acquire
            )) continue;
        uint32_t status = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &status,
                QWEN_SESSION_PROCESSING,
                memory_order_acq_rel, memory_order_acquire
            )) {
            release_owner(&session, backend_owner);
            continue;
        }
        uint64_t end = atomic_load_explicit(
            &session.metadata->end_offset, memory_order_acquire
        );
        /* The input frontend may have reset the history to this prompt. */
        if (rwkv7_session_position(
                state, 1,
                atomic_load_explicit(&session.metadata->start_offset,
                                     memory_order_acquire),
                end,
                atomic_load_explicit(&session.metadata->history_epoch,
                                     memory_order_acquire),
                &processed
            ) == RWKV7_POSITION_INCONSISTENT) {
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            release_owner(&session, backend_owner);
            continue;
        }
        if (frame.history_offset != processed ||
            frame.history_offset > UINT64_MAX - frame.token_count ||
            frame.history_offset + frame.token_count != end ||
            end > session.history_size / sizeof(uint32_t)) {
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            release_owner(&session, backend_owner);
            continue;
        }
        uint32_t next = 0;
        int have_next = 0;
        if (processed < end) {
            PrefillProgress progress = prefill_begin(output_path, &frame, end - processed, 1);
            while (processed < end) {
                size_t rows = end - processed;
                if (rows > RWKV7_FORWARD_BATCH) rows = RWKV7_FORWARD_BATCH;
                if (rwkv7_model_prefill(model, state, session.tokens + processed, rows,
                                        processed + rows == end ? logits : NULL) != 0) {
                    result = 1;
                    break;
                }
                processed += rows;
                if (prefill_report(&progress, progress.total - (end - processed))) {
                    result = 1;
                    break;
                }
            }
            if (!result) {
                next = greedy(logits, config->vocab_size);
                have_next = 1;
            }
        }
        int output = connect_uds(output_path);
        uint32_t final_status = QWEN_SESSION_READY;
        if (result || output < 0) final_status = QWEN_SESSION_ERROR;
        if (output >= 0) {
            UDSControlFrame begin = {
                .cmd = UDS_CMD_ECHO_BEGIN,
                .session_id = session_id
            };
            send_control_frame(output, &begin);
            uint32_t maximum = 512;
            const char *configured = getenv("MOIRAE_RWKV7_MAX_GEN_TOKENS");
            if (configured) maximum = (uint32_t)strtoul(configured, NULL, 10);
            uint32_t generated = 0;
            int stopped = 0;
            while (!result && have_next && next != 0 && generated < maximum) {
                uint64_t output_offset = atomic_load(
                    &session.metadata->end_offset
                );
                uint64_t capacity = atomic_load(
                    &session.metadata->history_capacity
                );
                if (output_offset >= capacity) {
                    final_status = QWEN_SESSION_HISTORY_FULL;
                    break;
                }
                session.tokens[output_offset] = next;
                atomic_store(
                    &session.metadata->end_offset, output_offset + 1
                );
                UDSControlFrame token = {
                    .cmd = UDS_CMD_ECHO_TOKEN,
                    .session_id = session_id,
                    .token_count = 1,
                    .history_offset = output_offset
                };
                if (send_control_frame(output, &token) !=
                        (int)sizeof(token)) {
                    final_status = QWEN_SESSION_ERROR;
                    break;
                }
                if (rwkv7_model_step(model, state, next, logits) != 0) {
                    final_status = QWEN_SESSION_ERROR;
                    result = 1;
                    break;
                }
                processed = output_offset + 1;
                next = greedy(logits, config->vocab_size);
                ++generated;
                if (reply_stop_requested(
                        server, session_id, &shutdown_requested
                    )) {
                    stopped = 1;
                    break;
                }
            }
            UDSControlFrame finish = {
                .cmd = final_status == QWEN_SESSION_ERROR
                    ? UDS_CMD_ECHO_ERROR
                    : !stopped && (generated >= maximum ||
                                   final_status == QWEN_SESSION_HISTORY_FULL)
                        ? UDS_CMD_ECHO_TRUNCATED
                        : UDS_CMD_ECHO_EOS,
                .session_id = session_id,
                .token_id = next
            };
            send_control_frame(output, &finish);
            close(output);
        }
        if (!result && rwkv7_session_state_save(session_id, model, state) != 0) {
            final_status = QWEN_SESSION_ERROR;
            result = 1;
        }
        if (qwen_session_sync(&session) != 0) final_status =
            QWEN_SESSION_ERROR;
        atomic_store(&session.metadata->status, final_status);
        release_owner(&session, backend_owner);
        if (result || shutdown_complete || shutdown_requested) break;
    }
    if (access(output_path, F_OK) == 0) {
        int output = connect_uds(output_path);
        if (output >= 0) {
            UDSControlFrame shutdown_frame = {
                .cmd = UDS_CMD_SHUTDOWN, .session_id = session_id
            };
            send_control_frame(output, &shutdown_frame);
            close(output);
        }
    }
    rwkv7_model_state_release(state);
    rwkv7_model_close(model);
    rwkv7_metal_release(metal);
    close(server);
    close(lock);
    unlink(backend_path);
    qwen_session_set_backend_info(&session, 0, "");
    qwen_session_close(&session);
    return result;
}
