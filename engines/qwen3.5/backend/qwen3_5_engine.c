#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"
#include "moirae_memory.h"
#include "qwen_weights.h"
#include "qwen_precision.h"
#include "qwen_session.h"
#include "qwen_model_config.h"
#include "qwen3_5_config.h"
#include "qwen3_5_forward.h"
#include "qwen3_5_images.h"
#include "qwen3_5_positions.h"
#include "qwen3_5_weights.h"
/* Sampling defaults of the model's generation_config.json (thinking mode). Override with -D; temperature 0 is greedy. */
#ifndef MOIRAE_TEMPERATURE
#ifdef QWEN35_DEFAULT_TEMPERATURE
#define MOIRAE_TEMPERATURE QWEN35_DEFAULT_TEMPERATURE  /* Qwen3.5-27B's generation_config.json says 0.6 */
#else
#define MOIRAE_TEMPERATURE 1.0
#endif
#endif
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 0.95
#endif
#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K 20
#endif
#include "moirae_sampler.h"
#include <sys/time.h>

/*
 * The backend of Qwen3.8 (Qwen3.5 architecture): Gated DeltaNet and gated-attention layers
 * (qwen3_5_forward.c) behind the dense engine's session protocol. The recurrent state lives in this process,
 * so a restarted backend re-reads the whole history, as the dense engine does for its KV cache.
 */

static double get_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void release_session_owner(QwenSession* session, uint64_t owner) {
    uint64_t expected = owner;
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    if (!atomic_compare_exchange_strong_explicit(
            &session->metadata->owner, &expected, no_owner,
            memory_order_release, memory_order_relaxed)) {
        fprintf(stderr, "[Backend] Failed to release session history owner.\n");
    }
}

// External declarations from shared utilities
int prepare_temp_kv_cache_path(uint64_t session_id, char* path, size_t path_size);
void* create_temp_kv_cache(const char* path, size_t size, int* created);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

static MoiraeSampler sampler;

/* Reads the argmax the GPU left in out_token_id, or samples from the logits. `history` is the context so far,
 * for the repetition penalty. */
static uint32_t pick_token(void* logits, void* out_token_id, const uint32_t* history, uint64_t history_count) {
    uint32_t* token = (uint32_t*)metal_buffer_contents(out_token_id);
    /* The next embedding reads this buffer, so a sampled token replaces the argmax. */
    if (MOIRAE_SAMPLING) {
        *token = moirae_sampler_pick_penalized(&sampler, metal_buffer_contents(logits), Q35_VOCAB,
                                               history, history_count);
    }
    return *token;
}

/* The logits of one row of the final-norm output, and the token chosen from them. */
static uint32_t next_token_from_row(Q35Forward* f, const Q35Weights* weights, void* weights_buffer, uint32_t row,
                                    void* logits, void* out_token_id, const uint32_t* history,
                                    uint64_t history_count) {
    metal_dispatch_gemv_offset(logits, q35_norm(f), (uint64_t)row * Q35_HIDDEN * sizeof(uint16_t), weights_buffer,
                               weights->lm_head.offset, Q35_HIDDEN, Q35_VOCAB, 0, 0, weights->lm_head.ggml_type);
    metal_dispatch_argmax(out_token_id, logits, Q35_VOCAB);
    metal_commit_and_wait();
    return pick_token(logits, out_token_id, history, history_count);
}

static char kv_path[QWEN_SESSION_KV_PATH_SIZE];
static int kv_created;
static int backend_lock_fd = -1;
static int metadata_owned;
static int session_opened;
static QwenSession session;
static QwenSessionBackendLink backend_link;

static int discard_kv_cache(void) {
    if (kv_created) {
        if (unlink(kv_path) != 0) {
            perror("[Backend] Failed to remove temporary KV cache");
            return -1;
        }
        kv_created = 0;
    }
    return 0;
}

static void discard_kv_cache_on_exit(void) {
    (void)discard_kv_cache();
    if (qwen_session_remove_backend_link(&backend_link) != 0) {
        fprintf(stderr, "[Backend] Failed to remove backend PID link on exit.\n");
    }
    if (metadata_owned &&
        qwen_session_set_backend_info(&session, 0, kv_created ? kv_path : "") != 0) {
        fprintf(stderr, "[Backend] Failed to clear backend metadata on exit.\n");
    }
    if (session_opened) qwen_session_close(&session);
    if (backend_lock_fd >= 0) close(backend_lock_fd);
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
    if (qwen_session_backend_socket_path(active_session_id, backend_path, sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(active_session_id, output_path, sizeof(output_path)) != 0) {
        return 1;
    }
    if (qwen_session_open(active_session_id, 0, &session) != 0) return 1;
    session_opened = 1;
    if (atexit(discard_kv_cache_on_exit) != 0) {
        fprintf(stderr, "[Backend] Failed to register backend cleanup.\n");
        qwen_session_close(&session);
        return 1;
    }
    backend_lock_fd = qwen_session_claim_backend(active_session_id, &session,
                                                  (uint32_t)getpid(), QWEN_SESSION_MODEL);
    if (backend_lock_fd < 0) return 1;
    metadata_owned = 1;
    if (qwen_session_create_backend_link(active_session_id, (uint32_t)getpid(),
                                         qwen_weight_format, &backend_link) != 0) {
        return 1;
    }
    // 1. Initialize Metal Compute Device
    if (metal_init() < 0) {
        fprintf(stderr, "[Backend] Failed to initialize Metal device.\n");
        return 1;
    }

    // 2. Build Compute Pipelines
    printf("[Backend] Compiling Metal Shaders (AIR -> Apple Silicon Machine Code)...\n");
    if (metal_build_pipelines(qwen_metallib_path) < 0) {
        fprintf(stderr, "[Backend] Failed to initialize Metal compute pipelines.\n");
        return 1;
    }
    printf("[Backend] Loaded and compiled all Metal compute pipelines.\n");

    // 3. Map AOT Weights File
    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;
    char default_weights_path[4096];
    int weights_path_length = snprintf(default_weights_path, sizeof(default_weights_path),
                                       "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/%s/qwen3_5_weights_aot.bin",
                                       moirae_root, qwen_weight_format);
    if (weights_path_length < 0 || (size_t)weights_path_length >= sizeof(default_weights_path)) {
        fprintf(stderr, "[Backend] Default AOT weights path is too long.\n");
        return 1;
    }
    const char* weights_path = getenv(MOIRAE_WEIGHTS_ENV);
    if (!weights_path || !weights_path[0]) weights_path = default_weights_path;

    size_t weights_size = 0;
    void* weights_map = map_readonly_aot_file(weights_path, &weights_size);
    if (!weights_map) {
        fprintf(stderr, "[Backend] Failed to mmap AOT weights from %s.\n", weights_path);
        return 1;
    }
    printf("[Backend] Linked precision provider: %s\n", qwen_weight_format);
    void* weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!weights_buffer) {
        fprintf(stderr, "[Backend] Failed to bind weights Metal buffer.\n");
        return 1;
    }
    static Q35Weights model_weights;
    if (q35_map_weights(weights_map, weights_size, &model_weights) < 0) {
        fprintf(stderr, "[Backend] Failed to parse model weight topology.\n");
        return 1;
    }

    // 4. Map the KV cache of the full-attention layers. Session token history is file-backed.
    size_t kv_pool_size = q35_kv_bytes(MOIRAE_CONTEXT_LIMIT);
    if (prepare_temp_kv_cache_path(active_session_id, kv_path, sizeof(kv_path)) != 0 ||
        qwen_session_set_backend_info(&session, (uint32_t)getpid(), kv_path) != 0) {
        return 1;
    }
    void* shm_kv_ptr = create_temp_kv_cache(kv_path, kv_pool_size, &kv_created);
    if (!shm_kv_ptr) {
        fprintf(stderr, "[Backend] Failed to map SHM KV Cache.\n");
        return 1;
    }
    void* kv_buffer = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_size);
    if (!kv_buffer) {
        fprintf(stderr, "[Backend] Failed to bind KV Metal buffer.\n");
        return 1;
    }
    printf("[Backend] Bound %.2f GB KV cache of %d attention layers to Metal.\n",
           (double)kv_pool_size / (1024 * 1024 * 1024), Q35_ATTENTION_LAYERS);

    // 5. Activation buffers and the recurrent state of the Gated DeltaNet layers
    Q35Forward* forward = q35_create(&model_weights, weights_buffer, kv_buffer, MOIRAE_CONTEXT_LIMIT);
    void* logits = metal_allocate_buffer((size_t)Q35_VOCAB * sizeof(uint16_t));
    void* out_token_id = metal_allocate_buffer(sizeof(uint32_t));
    void* prompt_ids_buf = metal_allocate_buffer(Q35_MAX_TOKENS * sizeof(uint32_t));
    if (!forward || !logits || !out_token_id || !prompt_ids_buf) {
        fprintf(stderr, "[Backend] Failed to allocate Metal activation buffers.\n");
        return 1;
    }
    if (moirae_budget_check("Backend", weights_size, kv_pool_size + metal_reserved_bytes()) != 0) return 1;

    // 6. Active session state; absolute history positions are separate from local KV slots.
    uint64_t context_start_offset =
        atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
    uint64_t processed_history_end = context_start_offset;
    uint32_t current_seq_len = 0;
    int exit_status = 0;
    /* Images in the history: their positions, and the features that replace the embeddings of their tokens. */
    Q35Images* images = q35_images_create(active_session_id);
    Q35Cursor cursor;
    q35_cursor_init(&cursor, NULL, 0);
    cursor.index = context_start_offset;
    uint64_t scanned_end = context_start_offset;
    static int32_t positions[Q35_MAX_TOKENS * 3];
    if (!images) {
        fprintf(stderr, "[Backend] Failed to allocate the image registry.\n");
        return 1;
    }

    // 7. Setup UDS Server
    int server_sock = setup_uds_server(backend_path);
    if (server_sock < 0) {
        fprintf(stderr, "[Backend] Failed to bind UDS server socket.\n");
        return 1;
    }
    if (qwen_session_record_precision(&session, QWEN_SESSION_MODEL,
                                      qwen_weight_format) != 0) {
        close(server_sock);
        if (unlink(backend_path) != 0) perror("[Backend] Failed to remove UDS socket");
        return 1;
    }
    printf("[Backend] Active. Listening for POD control frames on %s...\n",
           backend_path);

    // 8. Main Execution Loop
    while (1) {
        UDSControlFrame frame;
        int frame_size = server_receive_frame(server_sock, &frame);
        if (frame_size != (int)sizeof(frame)) {
            continue;
        }

        if (frame.session_id != active_session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) {
            printf("[Backend] Shutdown requested; syncing active session.\n");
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
            current_seq_len != processed_history_end - context_start_offset) {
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

        if (q35_images_scan(images, session.tokens, scanned_end, prefill_end) != 0) {
            fprintf(stderr, "[Backend] The images of the prompt could not be read.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR, memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }
        scanned_end = prefill_end;
        cursor.images = q35_images_list(images, &cursor.count);

        while (processed_history_end < prefill_end) {
            uint32_t chunk_tokens = (uint32_t)(prefill_end - processed_history_end);
            if (chunk_tokens > Q35_MAX_TOKENS) chunk_tokens = Q35_MAX_TOKENS;

            if (chunk_tokens == 1) {
                *(uint32_t*)metal_buffer_contents(out_token_id) = session.tokens[processed_history_end];
                metal_dispatch_embed(q35_hidden(forward), weights_buffer, model_weights.token_embd.offset,
                                     out_token_id, Q35_HIDDEN, model_weights.token_embd.ggml_type);
            } else {
                uint32_t* prompt_ids = (uint32_t*)metal_buffer_contents(prompt_ids_buf);
                for (uint32_t i = 0; i < chunk_tokens; i++) prompt_ids[i] = session.tokens[processed_history_end + i];
                metal_dispatch_embed_batched(q35_hidden(forward), weights_buffer, model_weights.token_embd.offset,
                                             prompt_ids_buf, 0, chunk_tokens, Q35_HIDDEN,
                                             model_weights.token_embd.ggml_type);
            }
            metal_barrier();
            /* Where the chunk holds image tokens, their features replace the embeddings. */
            const uint32_t image_count = cursor.count;
            for (uint32_t i = 0; i < image_count; i++) {
                const uint64_t first = cursor.images[i].first, end = first + Q35_IMAGE_TOKENS(&cursor.images[i]);
                const uint64_t low = first > processed_history_end ? first : processed_history_end;
                const uint64_t chunk_end = processed_history_end + chunk_tokens;
                const uint64_t high = end < chunk_end ? end : chunk_end;
                if (low < high)
                    q35_copy_rows(forward, q35_images_features(images, i),
                                  (low - first) * Q35_HIDDEN * sizeof(uint16_t),
                                  (uint32_t)(low - processed_history_end), (uint32_t)(high - low));
            }
            metal_barrier();
            q35_cursor_next(&cursor, chunk_tokens, positions);
            q35_forward(forward, chunk_tokens, current_seq_len, positions);
            current_seq_len += chunk_tokens;
            processed_history_end += chunk_tokens;

            if (processed_history_end == prefill_end &&
                current_seq_len < session.metadata->context_limit) {
                next_token = next_token_from_row(forward, &model_weights, weights_buffer, chunk_tokens - 1, logits,
                                                 out_token_id, &session.tokens[context_start_offset],
                                                 processed_history_end - context_start_offset);
                has_next_token = 1;
            } else {
                metal_commit_and_wait();
            }
        }

        double prefill_elapsed = get_time_sec() - prefill_start_time;
        double prefill_tok_per_sec =
            prefill_elapsed > 0 ? prefill_token_count / prefill_elapsed : 0.0;
        printf("[Backend] Pre-fill complete: %llu tokens from offset %llu in %.3f s "
               "(%.2f tok/s | TTFT: %.2f ms)\n",
               (unsigned long long)prefill_token_count,
               (unsigned long long)prefill_start, prefill_elapsed,
               prefill_tok_per_sec, prefill_elapsed * 1000.0);
        fflush(stdout);

        uint32_t generated_tokens = 0;
        uint32_t max_gen_tokens = 512;
        const char* max_gen_tokens_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (max_gen_tokens_env && max_gen_tokens_env[0]) {
            char* end = NULL;
            unsigned long parsed = strtoul(max_gen_tokens_env, &end, 10);
            if (!end || *end || parsed == 0 || parsed > 512) {
                fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; expected 1-512.\n");
                atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                      memory_order_release);
                release_session_owner(&session, backend_owner);
                exit_status = 1;
                goto backend_cleanup;
            }
            max_gen_tokens = (uint32_t)parsed;
        }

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
        UDSControlFrame begin_frame = {.cmd = UDS_CMD_ECHO_BEGIN, .session_id = active_session_id};
        if (send_control_frame(out_sock, &begin_frame) != (int)sizeof(begin_frame)) {
            perror("[Backend] Failed to notify output frontend of the start of the reply");
            final_status = QWEN_SESSION_ERROR;
            has_next_token = 0;
        }

        while (has_next_token && next_token != QWEN_TOKEN_ENDOFTEXT &&
               next_token != QWEN_TOKEN_IM_END && generated_tokens < max_gen_tokens) {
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
            UDSControlFrame out_frame = {
                .cmd = UDS_CMD_ECHO_TOKEN,
                .session_id = active_session_id,
                .token_count = 1,
                .history_offset = output_offset
            };
            if (send_control_frame(out_sock, &out_frame) != (int)sizeof(out_frame)) {
                perror("[Backend] Failed to notify output frontend");
                final_status = QWEN_SESSION_ERROR;
                break;
            }

            metal_dispatch_embed(q35_hidden(forward), weights_buffer, model_weights.token_embd.offset,
                                 out_token_id, Q35_HIDDEN, model_weights.token_embd.ggml_type);
            metal_barrier();
            int32_t position[3];
            q35_cursor_next(&cursor, 1, position);
            q35_forward(forward, 1, current_seq_len, position);
            next_token = next_token_from_row(forward, &model_weights, weights_buffer, 0, logits, out_token_id,
                                             &session.tokens[context_start_offset],
                                             output_offset + 1 - context_start_offset);
            current_seq_len++;
            processed_history_end = output_offset + 1;
            generated_tokens++;

            if (current_seq_len >= session.metadata->context_limit) {
                final_status = QWEN_SESSION_CONTEXT_FULL;
                break;
            }
        }

        scanned_end = processed_history_end; /* what the model wrote is not searched for images */

        /* Tell the output frontend how the reply ended. */
        int ended_with_eos = has_next_token &&
            (next_token == QWEN_TOKEN_ENDOFTEXT || next_token == QWEN_TOKEN_IM_END);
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
        double tok_per_sec = elapsed > 0 ? generated_tokens / elapsed : 0.0;
        double model_size_gb = (double)weights_size / (1024.0 * 1024.0 * 1024.0);
        printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | "
               "~%.1f GB/s DRAM BW)%s\n",
               generated_tokens, elapsed, tok_per_sec, tok_per_sec * model_size_gb,
               final_status == QWEN_SESSION_CONTEXT_FULL ? " [context full]" :
               final_status == QWEN_SESSION_HISTORY_FULL ? " [history storage full]" : "");
        fflush(stdout);
        atomic_store_explicit(&session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, backend_owner);
        close(out_sock);
        int generated_eos = has_next_token &&
            (next_token == QWEN_TOKEN_ENDOFTEXT || next_token == QWEN_TOKEN_IM_END);
        if (final_status == QWEN_SESSION_CONTEXT_FULL ||
            final_status == QWEN_SESSION_HISTORY_FULL) {
            break;
        }
        if (final_status == QWEN_SESSION_ERROR) {
            exit_status = 1;
            break;
        }
        if (shutdown_on_complete || (shutdown_on_eos && generated_eos)) break;
    }

backend_cleanup:
    metal_commit_and_wait();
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
    if (discard_kv_cache() != 0) exit_status = 1;
    if (qwen_session_remove_backend_link(&backend_link) != 0) exit_status = 1;
    if (qwen_session_set_backend_info(&session, 0, kv_created ? kv_path : "") != 0) {
        exit_status = 1;
    } else {
        metadata_owned = 0;
    }
    if (unlink(backend_path) != 0) {
        perror("[Backend] Failed to remove UDS socket");
        exit_status = 1;
    }
    return exit_status;
}
