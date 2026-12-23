#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>

#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE 1.0
#endif
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 0.95
#endif
#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K 64
#endif

#include "metal_bridge.h"
#include "moirae_generation_limit.h"
#include "moirae_memory.h"
#include "moirae_sampler.h"
#include "muse_images.h"
#include "muse_forward.h"
#include "muse_weights.h"
#include "qwen_model_config.h"
#include "qwen_precision.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

int prepare_temp_kv_cache_path(
    uint64_t session_id, char *path, size_t path_size);
void *create_temp_kv_cache(
    const char *path, size_t size, int *created);
int setup_uds_server(const char *socket_path);
int server_receive_frame(int sock, UDSControlFrame *frame);
int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);
void *map_readonly_aot_file(
    const char *filepath, size_t *out_size);

static MoiraeSampler sampler;
static char kv_path[QWEN_SESSION_KV_PATH_SIZE];
static int kv_created;
static int backend_lock_fd = -1;
static int metadata_owned;
static int session_opened;
static QwenSession session;
static QwenSessionBackendLink backend_link;
static MuseImages *images;

static double monotonic_seconds(void) {
    struct timeval now;
    gettimeofday(&now, NULL);
    return (double)now.tv_sec + (double)now.tv_usec / 1e6;
}

static void release_session_owner(
    QwenSession *live, uint64_t owner) {
    uint64_t expected = owner;
    uint64_t nobody =
        qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    if (!atomic_compare_exchange_strong_explicit(
            &live->metadata->owner, &expected, nobody,
            memory_order_release, memory_order_relaxed)) {
        fprintf(stderr, "[Backend] Failed to release session owner.\n");
    }
}

static int discard_kv_cache(void) {
    if (kv_created && unlink(kv_path)) {
        perror("[Backend] Failed to remove temporary KV cache");
        return -1;
    }
    kv_created = 0;
    return 0;
}

static void discard_kv_cache_on_exit(void) {
    (void)discard_kv_cache();
    if (qwen_session_remove_backend_link(&backend_link)) {
        fprintf(stderr, "[Backend] Failed to remove backend PID link.\n");
    }
    if (metadata_owned &&
        qwen_session_set_backend_info(&session, 0, "")) {
        fprintf(stderr, "[Backend] Failed to clear backend metadata.\n");
    }
    if (session_opened) qwen_session_close(&session);
    if (backend_lock_fd >= 0) close(backend_lock_fd);
}

static uint32_t pick_token(
    void *logits, void *out_token_id, const uint32_t *history,
    uint64_t history_count) {
    uint32_t *token = metal_buffer_contents(out_token_id);
    if (MOIRAE_SAMPLING) {
        *token = moirae_sampler_pick_penalized(
            &sampler, metal_buffer_contents(logits), MUSE_VOCAB,
            history, history_count);
    }
    return *token;
}

static uint32_t next_token_from_row(
    MuseForward *forward, uint32_t row, void *logits, void *out_token_id,
    const uint32_t *history, uint64_t history_count) {
    muse_lm_head(forward, logits, row);
    muse_softcap_logits(forward, logits);
    if (!MOIRAE_SAMPLING)
        metal_dispatch_argmax(out_token_id, logits, MUSE_VOCAB);
    metal_commit_and_wait();
    return pick_token(logits, out_token_id, history, history_count);
}

static int parse_prefill_limit(uint32_t *limit) {
    const char *configured = getenv("MOIRAE_MUSE_PREFILL_CHUNK");
    if (!configured || !configured[0]) {
        *limit = MUSE_MAX_TOKENS;
        return 0;
    }
    char *end = NULL;
    unsigned long value = strtoul(configured, &end, 10);
    if (!end || *end || value == 0 || value > MUSE_MAX_TOKENS) {
        fprintf(stderr,
                "[Backend] Invalid MOIRAE_MUSE_PREFILL_CHUNK; expected 1-%u.\n",
                MUSE_MAX_TOKENS);
        return -1;
    }
    *limit = (uint32_t)value;
    return 0;
}

static void inject_images(
    MuseForward *forward, uint64_t chunk_first, uint64_t chunk_end) {
    uint32_t image_count = 0;
    const MuseImage *list = muse_images_list(images, &image_count);
    for (uint32_t index = 0; index < image_count; index++) {
        const uint64_t image_first = list[index].first;
        const uint64_t image_end =
            image_first + list[index].length;
        const uint64_t overlap_first =
            image_first > chunk_first ? image_first : chunk_first;
        const uint64_t overlap_end =
            image_end < chunk_end ? image_end : chunk_end;
        if (overlap_first >= overlap_end) continue;
        muse_copy_rows(
            forward, (uint32_t)(overlap_first - chunk_first),
            muse_images_features(images, index),
            (overlap_first - image_first) * MUSE_HIDDEN * 2,
            (uint32_t)(overlap_end - overlap_first));
    }
}

int main(int argc, char **argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0)) {
        fprintf(stderr, "[Backend] Failed to configure stdout.\n");
        return 1;
    }
    uint64_t session_id = 0;
    int have_session = 0, shutdown_on_eos = 0, shutdown_on_complete = 0;
    for (int index = 1; index < argc; index++) {
        if (!strcmp(argv[index], "--session-id") && index + 1 < argc &&
            !have_session &&
            !qwen_session_parse_id(argv[++index], &session_id)) {
            have_session = 1;
        } else if (!strcmp(argv[index], "--shutdown-on-eos")) {
            shutdown_on_eos = 1;
        } else if (!strcmp(argv[index], "--shutdown-on-complete")) {
            shutdown_on_complete = 1;
        } else {
            have_session = 0;
            break;
        }
    }
    if (!have_session) {
        fprintf(stderr,
                "Usage: %s --session-id <16-hex-digits> "
                "[--shutdown-on-eos] [--shutdown-on-complete]\n",
                argv[0]);
        return 1;
    }
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, "[Backend]");

    char backend_socket[4096], output_socket[4096];
    if (qwen_session_backend_socket_path(
            session_id, backend_socket, sizeof backend_socket) ||
        qwen_session_output_socket_path(
            session_id, output_socket, sizeof output_socket) ||
        qwen_session_open(session_id, 0, &session)) return 1;
    session_opened = 1;
    if (atexit(discard_kv_cache_on_exit)) return 1;
    backend_lock_fd = qwen_session_claim_backend(
        session_id, &session, (uint32_t)getpid(), QWEN_SESSION_MODEL);
    if (backend_lock_fd < 0) return 1;
    metadata_owned = 1;
    if (qwen_session_create_backend_link(
            session_id, (uint32_t)getpid(),
            qwen_weight_format, &backend_link)) return 1;

    if (metal_init()) {
        fprintf(stderr, "[Backend] Failed to initialize Metal.\n");
        return 1;
    }
    printf("[Backend] Building Muse Glimmer Metal pipelines...\n");
    if (metal_build_pipelines(qwen_metallib_path)) {
        fprintf(stderr, "[Backend] Failed to build Metal pipelines.\n");
        return 1;
    }

    char root[4096], default_weights[4096];
    if (moirae_path(root, sizeof root)) return 1;
    int length = snprintf(
        default_weights, sizeof default_weights,
        "%s/bin/" MOIRAE_MODEL_AOT_ROOT
        "/q4_k/muse_glimmer_weights_aot.bin", root);
    if (length < 0 || (size_t)length >= sizeof(default_weights)) {
        fprintf(stderr, "[Backend] Weights path is too long.\n");
        return 1;
    }
    const char *weights_path = getenv(MOIRAE_WEIGHTS_ENV);
    if (!weights_path || !weights_path[0])
        weights_path = default_weights;

    size_t weights_size = 0;
    void *weights_map =
        map_readonly_aot_file(weights_path, &weights_size);
    if (!weights_map) {
        fprintf(stderr, "[Backend] Cannot map weights from %s.\n",
                weights_path);
        return 1;
    }
    MuseWeights weights;
    if (muse_map_weights(weights_map, weights_size, &weights)) return 1;
    void *weights_buffer =
        metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!weights_buffer) return 1;

    const size_t kv_bytes =
        muse_kv_bytes(MOIRAE_ACTIVE_CONTEXT_LIMIT);
    if (prepare_temp_kv_cache_path(
            session_id, kv_path, sizeof kv_path) ||
        qwen_session_set_backend_info(
            &session, (uint32_t)getpid(), kv_path)) return 1;
    void *kv_map =
        create_temp_kv_cache(kv_path, kv_bytes, &kv_created);
    void *kv_buffer = kv_map
        ? metal_bind_buffer_no_copy(kv_map, kv_bytes) : NULL;
    if (!kv_buffer) {
        fprintf(stderr, "[Backend] Cannot map the Muse KV cache.\n");
        return 1;
    }
    printf(
        "[Backend] Bound %.2f GiB of mixed Muse KV cache "
        "(13 global layers and 39 sliding layers).\n",
        (double)kv_bytes / (1024.0 * 1024.0 * 1024.0));

    MuseForward *forward = muse_create(
        &weights, weights_buffer, kv_buffer,
        MOIRAE_ACTIVE_CONTEXT_LIMIT);
    void *logits = metal_allocate_buffer(MUSE_VOCAB * sizeof(uint16_t));
    void *out_token_id = metal_allocate_buffer(sizeof(uint32_t));
    void *prompt_ids = metal_allocate_buffer(
        MUSE_MAX_TOKENS * sizeof(uint32_t));
    if (!forward || !logits || !out_token_id || !prompt_ids) {
        fprintf(stderr, "[Backend] Failed to allocate Muse buffers.\n");
        return 1;
    }
    images = muse_images_create(session_id);
    if (!images) return 1;
    if (metal_reserve(MOIRAE_ACTIVE_CONTEXT_LIMIT) ||
        moirae_budget_check(
            "Muse Backend", weights_size,
            kv_bytes + metal_reserved_bytes())) return 1;

    uint32_t prefill_limit;
    if (parse_prefill_limit(&prefill_limit)) return 1;
    uint64_t context_start = atomic_load_explicit(
        &session.metadata->start_offset, memory_order_acquire);
    uint64_t processed_end = context_start;
    uint32_t sequence_length = 0;
    int exit_status = 0;

    int server = setup_uds_server(backend_socket);
    if (server < 0) return 1;
    if (qwen_session_record_precision(
            &session, QWEN_SESSION_MODEL, qwen_weight_format)) {
        close(server);
        unlink(backend_socket);
        return 1;
    }
    printf("[Backend] Active on %s.\n", backend_socket);

    for (;;) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) != (int)sizeof frame)
            continue;
        if (frame.session_id != session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;

        uint64_t owner = qwen_session_owner_value(
            QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
        uint64_t expected_owner = atomic_load_explicit(
            &session.metadata->owner, memory_order_acquire);
        if (qwen_session_owner_role(expected_owner) !=
                QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(
                &session.metadata->owner, &expected_owner, owner,
                memory_order_acq_rel, memory_order_acquire)) {
            continue;
        }
        uint32_t status = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &status,
                QWEN_SESSION_PROCESSING,
                memory_order_acq_rel, memory_order_acquire)) {
            release_session_owner(&session, owner);
            continue;
        }

        uint64_t metadata_start = atomic_load_explicit(
            &session.metadata->start_offset, memory_order_acquire);
        uint64_t history_end = atomic_load_explicit(
            &session.metadata->end_offset, memory_order_acquire);
        if (!frame.token_count ||
            metadata_start != context_start ||
            frame.history_offset < processed_end ||
            frame.history_offset > UINT64_MAX - frame.token_count ||
            frame.history_offset + frame.token_count != history_end ||
            sequence_length != processed_end - context_start ||
            history_end > session.history_size / sizeof(uint32_t)) {
            fprintf(stderr, "[Backend] Session history is inconsistent.\n");
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            continue;
        }

        const uint64_t context_limit =
            context_start + MOIRAE_ACTIVE_CONTEXT_LIMIT;
        const uint64_t prefill_end =
            history_end < context_limit ? history_end : context_limit;
        const uint64_t prefill_start = processed_end;
        const double prefill_began = monotonic_seconds();
        uint32_t next_token = 0;
        int have_next = 0;

        if (muse_images_scan(
                images, session.tokens,
                prefill_start, prefill_end)) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            exit_status = 1;
            break;
        }
        const size_t visual_weights =
            muse_images_weight_bytes(images);
        if (visual_weights &&
            moirae_budget_check(
                "Muse Backend with visual prompt",
                weights_size + visual_weights,
                kv_bytes + metal_reserved_bytes())) {
            muse_images_reset(images);
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            exit_status = 1;
            break;
        }
        while (processed_end < prefill_end) {
            uint32_t count =
                (uint32_t)(prefill_end - processed_end);
            if (count > prefill_limit) count = prefill_limit;
            if (count == 1) {
                *(uint32_t *)metal_buffer_contents(out_token_id) =
                    session.tokens[processed_end];
                metal_dispatch_embed(
                    muse_hidden(forward), weights_buffer,
                    weights.token_embd.offset, out_token_id,
                    MUSE_HIDDEN, weights.token_embd.ggml_type);
            } else {
                uint32_t *ids = metal_buffer_contents(prompt_ids);
                for (uint32_t i = 0; i < count; i++)
                    ids[i] = session.tokens[processed_end + i];
                metal_dispatch_embed_batched(
                    muse_hidden(forward), weights_buffer,
                    weights.token_embd.offset, prompt_ids, 0, count,
                    MUSE_HIDDEN, weights.token_embd.ggml_type);
            }
            metal_barrier();
            muse_normalize_embeddings(forward, count);
            metal_barrier();
            inject_images(
                forward, processed_end, processed_end + count);
            metal_barrier();
            muse_forward(forward, count, sequence_length);
            processed_end += count;
            sequence_length += count;

            if (processed_end == prefill_end &&
                sequence_length < MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                next_token = next_token_from_row(
                    forward, count - 1, logits, out_token_id,
                    &session.tokens[context_start],
                    processed_end - context_start);
                have_next = 1;
            } else {
                /* The next chunk reuses the GPU's input token buffer. */
                metal_commit_and_wait();
            }
        }
        muse_images_reset(images);
        const double prefill_elapsed =
            monotonic_seconds() - prefill_began;
        printf(
            "[Backend] Prefill complete: %llu tokens in %.3f s "
            "(%.2f tok/s, context %u/%u).\n",
            (unsigned long long)(prefill_end - prefill_start),
            prefill_elapsed,
            prefill_elapsed
                ? (double)(prefill_end - prefill_start) / prefill_elapsed
                : 0.0,
            sequence_length, MOIRAE_ACTIVE_CONTEXT_LIMIT);

        uint32_t maximum = 0;
        const char *generation = getenv("MOIRAE_MUSE_MAX_GEN_TOKENS");
        if (!generation || !generation[0])
            generation = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(generation, &maximum)) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            exit_status = 1;
            break;
        }
        uint64_t capacity = atomic_load_explicit(
            &session.metadata->history_capacity, memory_order_acquire);
        uint64_t context_remaining =
            MOIRAE_ACTIVE_CONTEXT_LIMIT > sequence_length
                ? MOIRAE_ACTIVE_CONTEXT_LIMIT - sequence_length : 0;
        uint64_t history_remaining =
            capacity > history_end ? capacity - history_end : 0;
        maximum = moirae_effective_generation_limit(
            maximum, context_remaining, history_remaining);

        int output = connect_uds(output_socket);
        if (output < 0) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            continue;
        }
        int final_status = QWEN_SESSION_READY;
        if (sequence_length >= MOIRAE_ACTIVE_CONTEXT_LIMIT ||
            history_end > context_limit) {
            final_status = QWEN_SESSION_CONTEXT_FULL;
            have_next = 0;
        }
        UDSControlFrame begin = {
            .cmd = UDS_CMD_ECHO_BEGIN, .session_id = session_id
        };
        if (send_control_frame(output, &begin) != (int)sizeof begin) {
            final_status = QWEN_SESSION_ERROR;
            have_next = 0;
        }

        uint32_t generated = 0;
        double decode_began = monotonic_seconds();
        while (have_next &&
               next_token != MOIRAE_EOS_TOKEN &&
               next_token != MOIRAE_ALT_EOS_TOKEN &&
               generated < maximum) {
            uint64_t offset = atomic_load_explicit(
                &session.metadata->end_offset, memory_order_acquire);
            uint64_t room = atomic_load_explicit(
                &session.metadata->history_capacity, memory_order_acquire);
            if (offset >= room ||
                sequence_length >= MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                final_status = offset >= room
                    ? QWEN_SESSION_HISTORY_FULL
                    : QWEN_SESSION_CONTEXT_FULL;
                break;
            }
            session.tokens[offset] = next_token;
            atomic_store_explicit(
                &session.metadata->end_offset, offset + 1,
                memory_order_release);
            UDSControlFrame token = {
                .cmd = UDS_CMD_ECHO_TOKEN,
                .session_id = session_id,
                .token_count = 1,
                .history_offset = offset
            };
            if (send_control_frame(output, &token) !=
                (int)sizeof token) {
                final_status = QWEN_SESSION_ERROR;
                break;
            }
            *(uint32_t *)metal_buffer_contents(out_token_id) = next_token;
            metal_dispatch_embed(
                muse_hidden(forward), weights_buffer,
                weights.token_embd.offset, out_token_id,
                MUSE_HIDDEN, weights.token_embd.ggml_type);
            metal_barrier();
            muse_normalize_embeddings(forward, 1);
            metal_barrier();
            muse_forward(forward, 1, sequence_length);
            next_token = next_token_from_row(
                forward, 0, logits, out_token_id,
                &session.tokens[context_start],
                offset + 1 - context_start);
            sequence_length++;
            processed_end = offset + 1;
            generated++;
        }

        const int ended_with_eos =
            have_next &&
            (next_token == MOIRAE_EOS_TOKEN ||
             next_token == MOIRAE_ALT_EOS_TOKEN);
        UDSControlFrame end = {
            .cmd = final_status == QWEN_SESSION_ERROR
                ? UDS_CMD_ECHO_ERROR
                : ended_with_eos ? UDS_CMD_ECHO_EOS
                                 : UDS_CMD_ECHO_TRUNCATED,
            .session_id = session_id,
            .token_id = ended_with_eos ? next_token : 0
        };
        if (send_control_frame(output, &end) != (int)sizeof end &&
            final_status != QWEN_SESSION_ERROR)
            final_status = QWEN_SESSION_ERROR;
        atomic_store_explicit(
            &session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, owner);
        close(output);

        double elapsed = monotonic_seconds() - decode_began;
        double rate = elapsed ? generated / elapsed : 0.0;
        double bytes_per_token =
            (double)weights_size +
            (double)sequence_length * MUSE_GLOBAL_LAYERS *
            MUSE_KV_WIDTH * sizeof(uint16_t) * 2 +
            (double)MUSE_SLIDING_LAYERS * MUSE_SLIDING_WINDOW *
            MUSE_KV_WIDTH * sizeof(uint16_t) * 2;
        printf(
            "[Backend] Generation complete: %u tokens in %.3f s "
            "(%.2f tok/s, ~%.1f GB/s aggregate, context %u/%u).\n",
            generated, elapsed, rate,
            rate * bytes_per_token / (1024.0 * 1024.0 * 1024.0),
            sequence_length, MOIRAE_ACTIVE_CONTEXT_LIMIT);
        if (final_status == QWEN_SESSION_ERROR) {
            exit_status = 1;
            break;
        }
        if (final_status == QWEN_SESSION_CONTEXT_FULL ||
            final_status == QWEN_SESSION_HISTORY_FULL) break;
        if (shutdown_on_complete ||
            (shutdown_on_eos && ended_with_eos)) break;
    }

    metal_commit_and_wait();
    if (qwen_session_sync(&session)) exit_status = 1;
    /* A --once output frontend may already have left after its terminal frame. */
    if (!access(output_socket, F_OK)) {
        int output = connect_uds(output_socket);
        if (output >= 0) {
            UDSControlFrame shutdown = {
                .cmd = UDS_CMD_SHUTDOWN, .session_id = session_id
            };
            (void)send_control_frame(output, &shutdown);
            close(output);
        }
    }
    close(server);
    if (discard_kv_cache()) exit_status = 1;
    if (qwen_session_remove_backend_link(&backend_link))
        exit_status = 1;
    if (qwen_session_set_backend_info(&session, 0, "")) {
        exit_status = 1;
    } else {
        metadata_owned = 0;
    }
    if (unlink(backend_socket)) exit_status = 1;
    return exit_status;
}
