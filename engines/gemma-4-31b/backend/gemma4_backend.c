/* Gemma 4 31B session backend (Step 3a).
 *
 * Serves the shared QwenSession/UDS protocol on top of the Gemma Metal
 * engine: incremental chunked prefill, sampling from raw logits, and
 * single-token decode through per-layer KV caches. Modeled on
 * engines/qwen2.5/backend/qwen_engine.c, minus the file-backed KV
 * cache (the Gemma caches live in GPU buffers) and the fused
 * residual-norm passes (the engine handles those internally).
 */

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <sys/time.h>

#include "gemma4_model_config.h"
#include "gemma4_metal_engine.h"
#include "gemma4_precision.h"
#include "shm_ipc_protocol.h"
#include "qwen_session.h"
#include "moirae_generation_limit.h"
#include "moirae_sampler.h"

extern int setup_uds_server(const char* socket_path);
extern int server_receive_frame(int sock, UDSControlFrame* frame);
extern int connect_uds(const char* socket_path);
extern int send_control_frame(int sock, const UDSControlFrame* frame);
extern void* gemma4_metal_buffer_contents(void* buffer);
extern void gemma4_metal_commit_and_wait(void);

static double get_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static MoiraeSampler sampler;
static Gemma4MetalSession* engine;
static QwenSession session;
static QwenSessionBackendLink backend_link;
static int backend_lock_fd = -1;
static int metadata_owned;
static int session_opened;

static void release_session_owner(QwenSession* session, uint64_t owner) {
    uint64_t expected = owner;
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    if (!atomic_compare_exchange_strong_explicit(
            &session->metadata->owner, &expected, no_owner,
            memory_order_release, memory_order_relaxed)) {
        fprintf(stderr, "[Backend] Failed to release session history owner.\n");
    }
}

/* Sample (or argmax, for greedy builds) the next token from the session
 * logits buffer. `history` is the context so far, for the repetition
 * penalty. */
static uint32_t pick_token(void* logits, const uint32_t* history, uint64_t history_count) {
    if (MOIRAE_SAMPLING) {
        return moirae_sampler_pick_penalized(&sampler,
                                             (const uint16_t*)gemma4_metal_buffer_contents(logits),
                                             GEMMA4_VOCAB, history, history_count);
    }
    int32_t token = 0;
    if (gemma4_metal_argmax_logits(engine, &token) != 0) return (uint32_t)-1;
    return (uint32_t)token;
}

static int cleanup_done;

static void cleanup_on_exit(void) {
    if (cleanup_done) return;
    cleanup_done = 1;
    if (engine) gemma4_metal_commit_and_wait();
    if (metadata_owned) {
        if (qwen_session_remove_backend_link(&backend_link) != 0) {
            fprintf(stderr, "[Backend] Failed to remove backend PID link on exit.\n");
        }
        if (qwen_session_set_backend_info(&session, 0, "") != 0) {
            fprintf(stderr, "[Backend] Failed to clear backend metadata on exit.\n");
        }
        metadata_owned = 0;
    }
    if (session_opened) qwen_session_close(&session);
    if (backend_lock_fd >= 0) close(backend_lock_fd);
    if (engine) gemma4_metal_free(engine);
}

int main(int argc, char** argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0) != 0) {
        fprintf(stderr, "[Backend] Failed to enable line-buffered stdout.\n");
        return 1;
    }
    uint64_t active_session_id = 0;
    int have_session_id = 0;
    int shutdown_on_eos = 0;
    int shutdown_on_complete = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc) {
            if (have_session_id || qwen_session_parse_id(argv[++i], &active_session_id) != 0) {
                have_session_id = 0;
                break;
            }
            have_session_id = 1;
        } else if (strcmp(argv[i], "--shutdown-on-eos") == 0) {
            shutdown_on_eos = 1;
        } else if (strcmp(argv[i], "--shutdown-on-complete") == 0) {
            shutdown_on_complete = 1;
        } else {
            have_session_id = 0;
            break;
        }
    }
    if (!have_session_id) {
        fprintf(stderr,
                "Usage: %s --session-id <16-hex-digits> "
                "[--shutdown-on-eos] [--shutdown-on-complete]\n",
                argv[0]);
        return 1;
    }
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, "[Backend]");

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(active_session_id, backend_path,
                                         sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(active_session_id, output_path,
                                        sizeof(output_path)) != 0) {
        return 1;
    }
    if (qwen_session_open(active_session_id, 0, &session) != 0) return 1;
    session_opened = 1;
    backend_lock_fd = qwen_session_claim_backend(active_session_id, &session,
                                                 (uint32_t)getpid(), QWEN_SESSION_MODEL);
    if (backend_lock_fd < 0) return 1;
    metadata_owned = 1;
    if (qwen_session_create_backend_link(active_session_id, (uint32_t)getpid(),
                                         gemma4_weight_format, &backend_link) != 0) {
        return 1;
    }
    if (atexit(cleanup_on_exit) != 0) {
        fprintf(stderr, "[Backend] Failed to register backend cleanup.\n");
        return 1;
    }

    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;
    char default_weights_path[4096];
    int weights_path_length = snprintf(default_weights_path, sizeof(default_weights_path),
                                       "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/%s/gemma_weights_aot.bin",
                                       moirae_root, gemma4_weight_format);
    if (weights_path_length < 0 ||
        (size_t)weights_path_length >= sizeof(default_weights_path)) {
        fprintf(stderr, "[Backend] Default AOT weights path is too long.\n");
        return 1;
    }
    const char* weights_path = getenv(MOIRAE_WEIGHTS_ENV);
    if (!weights_path || !weights_path[0]) weights_path = default_weights_path;

    engine = gemma4_metal_create(weights_path, MOIRAE_METALLIB_PATH, GEMMA4_LAYERS,
                                 gemma4_weight_format);
    if (!engine) {
        fprintf(stderr, "[Backend] Failed to initialize the %s engine.\n",
                gemma4_weight_format);
        return 1;
    }
    printf("[Backend] Linked precision provider: %s\n", gemma4_weight_format);

    int server_sock = setup_uds_server(backend_path);
    if (server_sock < 0) {
        fprintf(stderr, "[Backend] Failed to bind UDS server socket.\n");
        return 1;
    }
    if (qwen_session_record_precision(&session, QWEN_SESSION_MODEL,
                                      gemma4_weight_format) != 0) {
        close(server_sock);
        if (unlink(backend_path) != 0) perror("[Backend] Failed to remove UDS socket");
        return 1;
    }
    printf("[Backend] Active. Listening for POD control frames on %s...\n",
           backend_path);

    uint64_t context_start_offset =
        atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
    uint64_t processed_history_end = context_start_offset;
    uint32_t current_seq_len = 0;
    int exit_status = 0;

    while (1) {
        UDSControlFrame frame;
        int frame_size = server_receive_frame(server_sock, &frame);
        if (frame_size != (int)sizeof(frame)) continue;
        if (frame.session_id != active_session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) {
            printf("[Backend] Shutdown requested.\n");
            fflush(stdout);
            break;
        }
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;

        uint64_t input_owner =
            atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t backend_owner =
            qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
        uint64_t expected_owner = input_owner;
        if (qwen_session_owner_role(input_owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(
                &session.metadata->owner, &expected_owner, backend_owner,
                memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, "[Backend] Cannot claim session history (owner role %u, PID %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner),
                    qwen_session_owner_pid(expected_owner));
            continue;
        }

        uint32_t expected_status = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &expected_status, QWEN_SESSION_PROCESSING,
                memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, "[Backend] Session is not ready to process a prompt (status %u).\n",
                    expected_status);
            release_session_owner(&session, backend_owner);
            continue;
        }

        uint64_t metadata_start =
            atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
        uint64_t history_end =
            atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
        if (frame.token_count == 0 ||
            context_start_offset > UINT64_MAX - session.metadata->context_limit ||
            metadata_start != context_start_offset ||
            frame.history_offset > UINT64_MAX - frame.token_count ||
            frame.history_offset < processed_history_end ||
            frame.history_offset + frame.token_count != history_end ||
            history_end > session.history_size / sizeof(uint32_t) ||
            processed_history_end < context_start_offset ||
            processed_history_end > history_end ||
            current_seq_len != processed_history_end - context_start_offset ||
            gemma4_metal_seq_len(engine) != current_seq_len) {
            fprintf(stderr, "[Backend] Session history metadata is inconsistent; restart required.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }

        uint64_t context_limit_end =
            context_start_offset + session.metadata->context_limit;
        uint64_t prefill_end = history_end < context_limit_end ? history_end : context_limit_end;
        uint64_t prefill_start = processed_history_end;
        uint64_t prefill_token_count = prefill_end - prefill_start;
        uint32_t next_token = 0;
        int has_next_token = 0;
        double prefill_start_time = get_time_sec();

        while (processed_history_end < prefill_end) {
            uint32_t chunk_tokens = (uint32_t)(prefill_end - processed_history_end);
            if (chunk_tokens > MOIRAE_PREFILL_CHUNK_LIMIT) {
                chunk_tokens = MOIRAE_PREFILL_CHUNK_LIMIT;
            }
            if (gemma4_metal_prefill_chunk(engine,
                                           (const int32_t *)&session.tokens[processed_history_end],
                                           chunk_tokens, current_seq_len) != 0) {
                fprintf(stderr, "[Backend] Prefill chunk at offset %llu failed.\n",
                        (unsigned long long)processed_history_end);
                atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                      memory_order_release);
                release_session_owner(&session, backend_owner);
                exit_status = 1;
                goto backend_cleanup;
            }
            current_seq_len += chunk_tokens;
            processed_history_end += chunk_tokens;
        }

        if (prefill_token_count > 0 && current_seq_len < session.metadata->context_limit) {
            void* logits = NULL;
            if (gemma4_metal_last_logits_raw(engine, &logits) != 0) {
                fprintf(stderr, "[Backend] Failed to compute prefill logits.\n");
                atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                      memory_order_release);
                release_session_owner(&session, backend_owner);
                exit_status = 1;
                goto backend_cleanup;
            }
            next_token = pick_token(logits, &session.tokens[context_start_offset],
                                    processed_history_end - context_start_offset);
            has_next_token = next_token != (uint32_t)-1;
        }

        double prefill_elapsed = get_time_sec() - prefill_start_time;
        printf("[Backend] Pre-fill complete: %llu tokens from offset %llu in %.3f s "
               "(%.2f tok/s | context: %u/%u tokens)\n",
               (unsigned long long)prefill_token_count,
               (unsigned long long)prefill_start, prefill_elapsed,
               prefill_elapsed > 0 ? prefill_token_count / prefill_elapsed : 0.0,
               current_seq_len, session.metadata->context_limit);
        fflush(stdout);

        uint32_t max_gen_tokens = 0;
        const char* max_gen_tokens_env = getenv("MOIRAE_GEMMA4_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit_with_default(max_gen_tokens_env,
                                                       session.metadata->context_limit,
                                                       &max_gen_tokens) != 0) {
            fprintf(stderr, "[Backend] Invalid MOIRAE_GEMMA4_MAX_GEN_TOKENS; "
                            "expected a positive 32-bit integer.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            exit_status = 1;
            goto backend_cleanup;
        }
        uint64_t history_capacity =
            atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
        uint64_t context_remaining = session.metadata->context_limit > current_seq_len
            ? session.metadata->context_limit - current_seq_len : 0;
        uint64_t history_remaining = history_capacity > history_end
            ? history_capacity - history_end : 0;
        max_gen_tokens = moirae_effective_generation_limit(
            max_gen_tokens, context_remaining, history_remaining);

        int out_sock = connect_uds(output_path);
        if (out_sock < 0) {
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }

        double decode_start = get_time_sec();
        uint32_t final_status = QWEN_SESSION_READY;
        if (current_seq_len >= session.metadata->context_limit ||
            history_end > context_limit_end) {
            final_status = QWEN_SESSION_CONTEXT_FULL;
            has_next_token = 0;
        }
        UDSControlFrame begin_frame = {.cmd = UDS_CMD_ECHO_BEGIN,
                                       .session_id = active_session_id};
        if (send_control_frame(out_sock, &begin_frame) != (int)sizeof(begin_frame)) {
            perror("[Backend] Failed to notify output frontend of the start of the reply");
            final_status = QWEN_SESSION_ERROR;
            has_next_token = 0;
        }

        uint32_t generated_tokens = 0;
        while (has_next_token && next_token != MOIRAE_EOS_TOKEN &&
               generated_tokens < max_gen_tokens) {
            uint64_t output_offset =
                atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
            uint64_t capacity =
                atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
            if (current_seq_len >= session.metadata->context_limit) {
                final_status = QWEN_SESSION_CONTEXT_FULL;
                break;
            }
            if (output_offset >= capacity ||
                output_offset - context_start_offset >= session.metadata->context_limit) {
                final_status = output_offset >= capacity ? QWEN_SESSION_HISTORY_FULL
                                                         : QWEN_SESSION_CONTEXT_FULL;
                break;
            }

            session.tokens[output_offset] = next_token;
            atomic_store_explicit(&session.metadata->end_offset, output_offset + 1,
                                  memory_order_release);
            UDSControlFrame out_frame = {.cmd = UDS_CMD_ECHO_TOKEN,
                                         .session_id = active_session_id,
                                         .token_count = 1,
                                         .history_offset = output_offset};
            if (send_control_frame(out_sock, &out_frame) != (int)sizeof(out_frame)) {
                perror("[Backend] Failed to notify output frontend");
                final_status = QWEN_SESSION_ERROR;
                break;
            }

            void* logits = NULL;
            if (gemma4_metal_step_logits(engine, (int32_t)next_token, &logits) != 0) {
                fprintf(stderr, "[Backend] Decode step failed.\n");
                final_status = QWEN_SESSION_ERROR;
                break;
            }
            next_token = pick_token(logits, &session.tokens[context_start_offset],
                                    output_offset + 1 - context_start_offset);
            current_seq_len++;
            processed_history_end = output_offset + 1;
            generated_tokens++;
            if (next_token == (uint32_t)-1) {
                final_status = QWEN_SESSION_ERROR;
                break;
            }
            if (current_seq_len >= session.metadata->context_limit) {
                final_status = QWEN_SESSION_CONTEXT_FULL;
                break;
            }
        }

        int ended_with_eos = has_next_token && next_token == MOIRAE_EOS_TOKEN;
        UDSControlFrame end_frame = {
            .cmd = final_status == QWEN_SESSION_ERROR ? UDS_CMD_ECHO_ERROR :
                   ended_with_eos ? UDS_CMD_ECHO_EOS : UDS_CMD_ECHO_TRUNCATED,
            .session_id = active_session_id,
            .token_id = ended_with_eos ? next_token : 0
        };
        if (send_control_frame(out_sock, &end_frame) != (int)sizeof(end_frame) &&
            final_status != QWEN_SESSION_ERROR) {
            perror("[Backend] Failed to notify output frontend of the end of the reply");
            final_status = QWEN_SESSION_ERROR;
        }

        double elapsed = get_time_sec() - decode_start;
        printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | "
               "context: %u/%u tokens)%s\n",
               generated_tokens, elapsed,
               elapsed > 0 ? generated_tokens / elapsed : 0.0,
               current_seq_len, session.metadata->context_limit,
               final_status == QWEN_SESSION_CONTEXT_FULL ? " [context full]" :
               final_status == QWEN_SESSION_HISTORY_FULL ? " [history storage full]" : "");
        fflush(stdout);
        atomic_store_explicit(&session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, backend_owner);
        close(out_sock);
        if (final_status == QWEN_SESSION_CONTEXT_FULL ||
            final_status == QWEN_SESSION_HISTORY_FULL) {
            break;
        }
        if (final_status == QWEN_SESSION_ERROR) {
            exit_status = 1;
            break;
        }
        if (shutdown_on_complete || (shutdown_on_eos && ended_with_eos)) break;
    }

backend_cleanup:
    gemma4_metal_commit_and_wait();
    if (qwen_session_sync(&session) != 0) exit_status = 1;
    int output_sock = connect_uds(output_path);
    if (output_sock < 0) {
        fprintf(stderr, "[Backend] Could not signal output frontend to shut down.\n");
        exit_status = 1;
    } else {
        UDSControlFrame shutdown_frame = {.cmd = UDS_CMD_SHUTDOWN,
                                          .session_id = active_session_id};
        if (send_control_frame(output_sock, &shutdown_frame) != (int)sizeof(shutdown_frame)) {
            perror("[Backend] Failed to signal output frontend shutdown");
            exit_status = 1;
        }
        close(output_sock);
    }
    close(server_sock);
    if (qwen_session_remove_backend_link(&backend_link) != 0) exit_status = 1;
    if (qwen_session_set_backend_info(&session, 0, "") != 0) exit_status = 1;
    else metadata_owned = 0;
    if (unlink(backend_path) != 0) {
        perror("[Backend] Failed to remove UDS socket");
        exit_status = 1;
    }
    return exit_status;
}