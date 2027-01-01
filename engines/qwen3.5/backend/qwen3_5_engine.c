#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <CommonCrypto/CommonDigest.h>
#include "shm_ipc_protocol.h"
#include "prefill_progress.h"
#include "metal_bridge.h"
#include "moirae_generation_limit.h"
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
#include "mamba_checkpoint.h"
#include "kv_cache_limit.h"
#ifdef Q35_KIVI
#include "qwen3_5_kivi.h"
#endif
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
 *
 * Unless MOIRAE_QWEN_CHECKPOINT=0 it does not: the KV cache is kept in <session>/attention.kv and, every few thousand
 * tokens and when the backend stops, the recurrent state is written to <session>/mamba.state once the cache is on
 * disk (include/mamba_checkpoint.h, the same files the hybrid Mamba engines keep). A restarted backend that finds both,
 * and finds that they belong to this history, resumes where the state ends and reads only what came after. Only
 * conversations without pictures are checkpointed: where the rotary positions come from a picture's grid, the walk
 * that finds the position of the next token needs the pictures.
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
void* map_unnamed_kv_cache(uint64_t session_id, size_t size);
void* map_persistent_kv_cache(const char* path, size_t size, int* reused);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

static MoiraeSampler sampler;

typedef struct {
    CC_SHA256_CTX model;
#ifdef Q35_KIVI
    CC_SHA256_CTX packed;
    uint32_t groups;
#endif
} CheckpointHash;

typedef struct {
    int valid;
    uint64_t history_end;
    uint64_t scanned_end;
    uint32_t sequence_len;
    uint32_t image_count;
    Q35Cursor cursor;
    MoiraeSampler sampler;
    void* delta;
    void* conv;
    size_t delta_bytes;
    size_t conv_bytes;
#ifdef Q35_KIVI
    void* tails;
    size_t tail_bytes;
    CheckpointHash hash;
#endif
} TurnCheckpoint;

static TurnCheckpoint turn_checkpoint;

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
    /* A sampling build draws from the logits and never reads the GPU's argmax. */
    if (!MOIRAE_SAMPLING) metal_dispatch_argmax(out_token_id, logits, Q35_VOCAB);
    metal_commit_and_wait();
    return pick_token(logits, out_token_id, history, history_count);
}

/* ---- Checkpoints of the recurrent state, beside a persistent KV cache ---- */

/* On unless MOIRAE_QWEN_CHECKPOINT=0. The caches it keeps are only a backup, and are removed least recently used first
 * when they take more disk than MOIRAE_KV_CACHE_LIMIT_BYTES (include/kv_cache_limit.h). */
static int checkpoint_enabled(void) {
    const char* value = getenv("MOIRAE_QWEN_CHECKPOINT");
    return !(value && strcmp(value, "0") == 0);
}

/* How much history may pass between checkpoints: a restart then replays at most this much, seconds of prefill, against
 * 150 MB of state to write. */
static uint64_t checkpoint_threshold(void) {
    const char* configured = getenv("MOIRAE_HISTORY_CHECKPOINT_TOKENS");
    char* rest = NULL;
    unsigned long long value = configured ? strtoull(configured, &rest, 10) : 0;
    if (configured && rest != configured && !*rest && value > 0) return value;
    return 8192;
}

static uint64_t q4_prefill_scratch_bytes(void) {
    return strcmp(qwen_weight_format, "q4_k_m") == 0
        ? (uint64_t)Q35_HIDDEN * Q35_MLP * sizeof(uint16_t)
        : 0;
}

/* What a state belongs to: the model, precision and weights (without reading them all), the context limit, and the
 * history the state has absorbed, so that a state is used only with that history. `base` holds everything but the
 * history, which is added for each `covers_end`. */
static void checkpoint_base(CheckpointHash* base, const void* map, size_t size, const char* precision) {
    memset(base, 0, sizeof *base);
    CC_SHA256_CTX* hash = &base->model;
    CC_SHA256_Init(hash);
    CC_SHA256_Update(hash, MOIRAE_MODEL_ID, sizeof(MOIRAE_MODEL_ID));
    CC_SHA256_Update(hash, precision, (CC_LONG)strlen(precision) + 1);
    uint64_t total = size;
    CC_SHA256_Update(hash, &total, sizeof(total));
    uint32_t limit = MOIRAE_CONTEXT_LIMIT;
    CC_SHA256_Update(hash, &limit, sizeof(limit));
    const AOTWeightHeader* header = map;
    size_t table = sizeof(*header) + (size_t)header->num_tensors * sizeof(AOTTensorEntry);
    CC_SHA256_Update(hash, map, (CC_LONG)(table < size ? table : size));
    const size_t sample = 4096, offsets[] = {(table + sample - 1) / sample * sample, size / 2 / sample * sample,
                                            size > sample ? size - sample : 0};
    for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i)
        if (offsets[i] < size)
            CC_SHA256_Update(hash, (const uint8_t*)map + offsets[i],
                             (CC_LONG)(size - offsets[i] < sample ? size - offsets[i] : sample));
}

static void checkpoint_fingerprint(const CheckpointHash* base, const uint32_t* tokens, uint64_t start,
                                   uint64_t covers_end, const Q35Forward* f, const void* tails, size_t tail_bytes,
                                   uint8_t out[MAMBA_CHECKPOINT_FINGERPRINT_SIZE]) {
    CC_SHA256_CTX hash = base->model;
#ifdef Q35_KIVI
    if (base->groups) hash = base->packed;
    CC_SHA256_Update(&hash, q35_delta_state(f), (CC_LONG)q35_delta_state_bytes());
    CC_SHA256_Update(&hash, q35_conv_state(f), (CC_LONG)q35_conv_state_bytes());
    if (tail_bytes) CC_SHA256_Update(&hash, tails, (CC_LONG)tail_bytes);
#else
    (void)f; (void)tails; (void)tail_bytes;
#endif
    CC_SHA256_Update(&hash, &start, sizeof(start));
    CC_SHA256_Update(&hash, &covers_end, sizeof(covers_end));
    CC_SHA256_Update(&hash, tokens + start, (CC_LONG)((covers_end - start) * sizeof(uint32_t)));
    CC_SHA256_Final(out, &hash);
}

static int write_all(int descriptor, const void* data, size_t size) {
    const uint8_t* cursor = data;
    while (size) {
        ssize_t written = write(descriptor, cursor, size > (8u << 20) ? (8u << 20) : size);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        cursor += written;
        size -= (size_t)written;
    }
    return 0;
}

static int read_all(int descriptor, void* data, size_t size) {
    uint8_t* cursor = data;
    while (size) {
        ssize_t received = read(descriptor, cursor, size);
        if (received < 0 && errno == EINTR) continue;
        if (received <= 0) return -1;
        cursor += received;
        size -= (size_t)received;
    }
    return 0;
}

/* Replaces <session>/mamba.state atomically, so a reader sees a whole checkpoint or the old one. */
static int checkpoint_save(uint64_t id, uint64_t covers_end, const uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE],
                           const void* delta, size_t delta_bytes, const void* conv, size_t conv_bytes,
                           const void* tails, size_t tail_bytes) {
    char path[4096], temporary[4112];
    if (mamba_checkpoint_path(id, path, sizeof(path)) != 0 ||
        snprintf(temporary, sizeof(temporary), "%s.tmp.%ld", path, (long)getpid()) >= (int)sizeof(temporary)) return -1;
    MambaCheckpointHeader header = {.version = MAMBA_CHECKPOINT_VERSION, .header_size = sizeof(header), .epoch = 0,
                                    .flags = MAMBA_CHECKPOINT_HAS_KV, .covers_end = covers_end,
                                    .ssm_bytes = delta_bytes + tail_bytes, .conv_bytes = conv_bytes};
    memcpy(header.magic, "MAMBAST1", 8);
    memcpy(header.fingerprint, fingerprint, sizeof(header.fingerprint));
    int descriptor = open(temporary, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (descriptor < 0) return -1;
    int result = write_all(descriptor, &header, sizeof(header)) || write_all(descriptor, delta, delta_bytes) ||
                 write_all(descriptor, conv, conv_bytes) || write_all(descriptor, tails, tail_bytes) ||
                 fsync(descriptor);
    if (close(descriptor) != 0) result = -1;
    if (result == 0 && rename(temporary, path) != 0) result = -1;
    if (result != 0) unlink(temporary);
    return result;
}

/* Loads the state a checkpoint holds. Returns 0, or -1 with the buffers possibly half written. */
static int checkpoint_load(uint64_t id, const MambaCheckpointHeader* header, void* delta, size_t delta_bytes,
                           void* conv, size_t conv_bytes, void* tails, size_t tail_bytes) {
    char path[4096];
    if (mamba_checkpoint_path(id, path, sizeof(path)) != 0) return -1;
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) return -1;
    struct stat info;
    int result = fstat(descriptor, &info) || (size_t)info.st_size != sizeof(*header) + delta_bytes + conv_bytes + tail_bytes ||
                 header->ssm_bytes != delta_bytes + tail_bytes || header->conv_bytes != conv_bytes ||
                 lseek(descriptor, (off_t)sizeof(*header), SEEK_SET) < 0 ||
                 read_all(descriptor, delta, delta_bytes) || read_all(descriptor, conv, conv_bytes) ||
                 read_all(descriptor, tails, tail_bytes);
    close(descriptor);
    return result ? -1 : 0;
}

#ifdef Q35_KIVI
/* Only sealed K[g] and V[g-1] groups enter the compact file. The mutable
 * tails and partial V group belong to the atomically published state marker. */
static int packed_io(CheckpointHash* state, const char* path, void* kv, uint32_t rows, int saving) {
    static const char magic[8] = "Q35KV801";
    const uint32_t groups = rows / KIVI_GROUP;
    if (state->groups > groups) return -1;
    int flags = saving ? O_WRONLY : O_RDONLY;
    if (saving && !state->groups) flags |= O_CREAT;
    int fd = open(path, flags, 0600);
    if (fd < 0) return -1;
    int failed = 0;
    if (!state->groups) {
        char header[sizeof magic];
        failed = saving ? write_all(fd, magic, sizeof magic)
                        : read_all(fd, header, sizeof header) || memcmp(header, magic, sizeof magic);
        state->packed = state->model;
    } else {
        off_t offset = sizeof magic + (2ull * state->groups - 1) *
            Q35_ATTENTION_LAYERS * Q35_KIVI_GROUP_BYTES;
        struct stat info;
        failed = fstat(fd, &info) || info.st_size < offset || lseek(fd, offset, SEEK_SET) != offset;
    }
    for (uint32_t group = state->groups; !failed && group < groups; ++group) {
        for (uint32_t layer = 0; !failed && layer < Q35_ATTENTION_LAYERS; ++layer) {
            for (uint32_t value = 0; value < (group ? 2u : 1u); ++value) {
                size_t offset = q35_kivi_offset(layer, value, MOIRAE_CONTEXT_LIMIT) + Q35_KIVI_TAIL_BYTES +
                    (group - value) * Q35_KIVI_GROUP_BYTES;
                void* block = (uint8_t*)kv + offset;
                failed = saving ? write_all(fd, block, Q35_KIVI_GROUP_BYTES)
                                : read_all(fd, block, Q35_KIVI_GROUP_BYTES);
                if (failed) break;
                CC_SHA256_Update(&state->packed, block, Q35_KIVI_GROUP_BYTES);
            }
        }
    }
    if (!failed && saving) {
        off_t end = lseek(fd, 0, SEEK_CUR);
        failed = end < 0 || ftruncate(fd, end) || fsync(fd);
    }
    if (close(fd)) failed = 1;
    if (!failed) state->groups = groups;
    return failed ? -1 : 0;
}
#else
/*
 * Writes the rows [from_row, to_row) of every key and value block of the KV cache to the file that is mapped, with
 * write calls and then fsync. msync is not enough: the GPU wrote these pages and the kernel does not see them as
 * dirty, so msync wrote nothing (the file stayed empty on disk and was only as good as the page cache). A write call
 * makes the kernel copy the rows into its own pages, which it does write out. The layout is that of gated_attention
 * in qwen3_5_forward.c: per attention layer a block of keys and a block of values, a row per position.
 */
static int kv_flush_rows(const char* path, const void* kv, uint64_t from_row, uint64_t to_row) {
    if (to_row <= from_row) return 0;
    const uint64_t row_bytes = (uint64_t)Q35_KV_WIDTH * 2, block_bytes = (uint64_t)MOIRAE_CONTEXT_LIMIT * row_bytes;
    int descriptor = open(path, O_RDWR);
    if (descriptor < 0) return -1;
    enum { BOUNCE_BYTES = 4 << 20 };
    uint8_t* bounce = malloc(BOUNCE_BYTES);
    int result = bounce ? 0 : -1;
    for (uint64_t block = 0; result == 0 && block < (uint64_t)Q35_ATTENTION_LAYERS * 2; block++) {
        uint64_t offset = block * block_bytes + from_row * row_bytes, remaining = (to_row - from_row) * row_bytes;
        while (result == 0 && remaining) {
            size_t n = remaining < BOUNCE_BYTES ? (size_t)remaining : (size_t)BOUNCE_BYTES;
            memcpy(bounce, (const uint8_t*)kv + offset, n);
            ssize_t written = pwrite(descriptor, bounce, n, (off_t)offset);
            if (written != (ssize_t)n) result = -1;
            offset += n;
            remaining -= n;
        }
    }
    free(bounce);
    if (result == 0 && fsync(descriptor) != 0) result = -1;
    if (close(descriptor) != 0) result = -1;
    return result;
}

/* The cache file is sparse and takes about 64 KiB a position on disk; when something allocated more (a file system that
 * allocated ahead of its writes), the unused tail of every block is given back, so that the disk limit counts what the
 * conversation needs and a cache that was fully allocated does not push its neighbours out. */
static void release_unused_cache(const char* kv_file, uint64_t valid_rows) {
    const uint64_t row_bytes = (uint64_t)Q35_KV_WIDTH * 2, block_bytes = (uint64_t)MOIRAE_CONTEXT_LIMIT * row_bytes;
    int64_t given = moirae_kv_release_tail(kv_file, valid_rows, row_bytes, block_bytes, (unsigned)Q35_ATTENTION_LAYERS * 2,
                                           256ull << 20);
    if (given > 0) {
        printf("[Backend] Gave back %.0f MiB of the cache file that lay beyond its %llu positions.\n",
               (double)given / (1 << 20), (unsigned long long)valid_rows);
        fflush(stdout);
    }
}
#endif

/* Writes a checkpoint of the state after `covers_end` tokens of the history. The cache rows since the last checkpoint
 * (`from_row` on) reach the disk before the state that names them. Returns 0, or -1 (and the history is kept: a
 * restart replays it). */
static int checkpoint_now(Q35Forward* f, void* kv, const char* kv_file, uint64_t id, CheckpointHash* base,
                          const uint32_t* tokens, uint64_t start, uint64_t from_end, uint64_t covers_end) {
    double began = get_time_sec();
    metal_commit_and_wait();
    uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
    CheckpointHash next = *base;
    void* tails = NULL;
    size_t tail_bytes = 0;
#ifdef Q35_KIVI
    const uint32_t rows = (uint32_t)(covers_end - start);
    (void)from_end;
    tail_bytes = q35_kivi_snapshot_bytes(rows);
    tails = malloc(tail_bytes);
    if (!tails) {
        fprintf(stderr, "[Backend] Cannot allocate the Qwen KIVI checkpoint tails.\n");
        return -1;
    }
    q35_kivi_snapshot(tails, kv, MOIRAE_CONTEXT_LIMIT, rows);
    if (packed_io(&next, kv_file, kv, rows, 1)) {
        fprintf(stderr, "[Backend] Cannot write the Qwen KIVI checkpoint; restarts will replay.\n");
        free(tails);
        return -1;
    }
#else
    if (kv_flush_rows(kv_file, kv, from_end - start, covers_end - start) != 0) {
        perror("[Backend] Cannot write the KV cache to disk; the history is kept and a restart replays it");
        return -1;
    }
    release_unused_cache(kv_file, covers_end - start);
#endif
    checkpoint_fingerprint(&next, tokens, start, covers_end, f, tails, tail_bytes, fingerprint);
    if (checkpoint_save(id, covers_end, fingerprint, q35_delta_state(f), q35_delta_state_bytes(), q35_conv_state(f),
                        q35_conv_state_bytes(), tails, tail_bytes) != 0) {
        fprintf(stderr, "[Backend] Cannot save the recurrent state; the history is kept and a restart replays it.\n");
        free(tails);
        return -1;
    }
    free(tails);
    *base = next;
    printf("[Backend] Saved a checkpoint covering %llu tokens in %.3f s.\n", (unsigned long long)covers_end,
           get_time_sec() - began);
    fflush(stdout);
    (void)moirae_trim_kv_caches(moirae_kv_cache_limit(), id);
    return 0;
}

static int restore_checkpoint(
    Q35Forward* f, void* kv, const char* kv_file, uint64_t id, CheckpointHash* base,
    const uint32_t* tokens, uint64_t start, const MambaCheckpointHeader* header) {
    CheckpointHash loaded = *base;
    void* tails = NULL;
    size_t tail_bytes = 0;
#ifdef Q35_KIVI
    const uint32_t rows = (uint32_t)(header->covers_end - start);
    tail_bytes = q35_kivi_snapshot_bytes(rows);
    tails = malloc(tail_bytes);
    if (!tails) return -1;
    if (packed_io(&loaded, kv_file, kv, rows, 0)) {
        free(tails);
        return -1;
    }
#else
    (void)kv; (void)kv_file;
#endif
    int failed = checkpoint_load(id, header, q35_delta_state(f), q35_delta_state_bytes(),
                                 q35_conv_state(f), q35_conv_state_bytes(), tails, tail_bytes);
    if (!failed) {
        uint8_t expected[MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
        checkpoint_fingerprint(&loaded, tokens, start, header->covers_end, f, tails, tail_bytes, expected);
        failed = memcmp(expected, header->fingerprint, sizeof expected) != 0;
    }
#ifdef Q35_KIVI
    if (!failed) q35_kivi_restore(kv, tails, MOIRAE_CONTEXT_LIMIT, rows);
#endif
    free(tails);
    if (!failed) *base = loaded;
    return failed ? -1 : 0;
}

static int turn_checkpoint_now(Q35Forward* f, const Q35Images* images,
                               uint64_t history_end, uint64_t scanned_end,
                               uint32_t sequence_len, const Q35Cursor* cursor,
                               const void* kv, const CheckpointHash* hash) {
    metal_commit_and_wait();
    size_t delta_bytes = q35_delta_state_bytes();
    size_t conv_bytes = q35_conv_state_bytes();
    if (!turn_checkpoint.delta || turn_checkpoint.delta_bytes != delta_bytes) {
        void* replacement = realloc(turn_checkpoint.delta, delta_bytes);
        if (!replacement) return -1;
        turn_checkpoint.delta = replacement;
        turn_checkpoint.delta_bytes = delta_bytes;
    }
    if (!turn_checkpoint.conv || turn_checkpoint.conv_bytes != conv_bytes) {
        void* replacement = realloc(turn_checkpoint.conv, conv_bytes);
        if (!replacement) return -1;
        turn_checkpoint.conv = replacement;
        turn_checkpoint.conv_bytes = conv_bytes;
    }
    memcpy(turn_checkpoint.delta, q35_delta_state(f), delta_bytes);
    memcpy(turn_checkpoint.conv, q35_conv_state(f), conv_bytes);
#ifdef Q35_KIVI
    const size_t tail_bytes = q35_kivi_snapshot_bytes(sequence_len);
    if (tail_bytes > turn_checkpoint.tail_bytes) {
        void* replacement = realloc(turn_checkpoint.tails, tail_bytes);
        if (!replacement) return -1;
        turn_checkpoint.tails = replacement;
    }
    turn_checkpoint.tail_bytes = tail_bytes;
    q35_kivi_snapshot(turn_checkpoint.tails, kv, MOIRAE_CONTEXT_LIMIT, sequence_len);
    turn_checkpoint.hash = *hash;
#else
    (void)kv; (void)hash;
#endif
    turn_checkpoint.history_end = history_end;
    turn_checkpoint.scanned_end = scanned_end;
    turn_checkpoint.sequence_len = sequence_len;
    turn_checkpoint.image_count = q35_images_count(images);
    turn_checkpoint.cursor = *cursor;
    turn_checkpoint.sampler = sampler;
    turn_checkpoint.valid = 1;
    return 0;
}

static int rollback_turn(QwenSession* live, Q35Forward* f, Q35Images* images,
                         uint64_t target, uint64_t context_start,
                         uint64_t* processed_history_end, uint64_t* scanned_end,
                         uint32_t* sequence_len, Q35Cursor* cursor,
                         uint64_t* saved_end, int* checkpoint_kept, void* kv, CheckpointHash* hash) {
    if (!turn_checkpoint.valid || target != turn_checkpoint.history_end ||
        q35_images_count(images) != turn_checkpoint.image_count) {
        fprintf(stderr, "[Backend] The pre-prompt rollback checkpoint is unavailable.\n");
        return -1;
    }
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    uint64_t owner = qwen_session_owner_value(
        QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    uint64_t expected_owner = no_owner;
    if (!atomic_compare_exchange_strong_explicit(
            &live->metadata->owner, &expected_owner, owner,
            memory_order_acq_rel, memory_order_acquire)) {
        fprintf(stderr, "[Backend] Cannot claim the session for rollback.\n");
        return -1;
    }
    uint32_t ready = QWEN_SESSION_READY;
    if (!atomic_compare_exchange_strong_explicit(
            &live->metadata->status, &ready, QWEN_SESSION_PROCESSING,
            memory_order_acq_rel, memory_order_acquire)) {
        release_session_owner(live, owner);
        fprintf(stderr, "[Backend] Session is not idle for rollback.\n");
        return -1;
    }

    uint64_t end = atomic_load_explicit(&live->metadata->end_offset, memory_order_acquire);
    int ok = target <= end && end <= live->history_size / sizeof(uint32_t);
    if (ok) {
        metal_commit_and_wait();
        memcpy(q35_delta_state(f), turn_checkpoint.delta, turn_checkpoint.delta_bytes);
        memcpy(q35_conv_state(f), turn_checkpoint.conv, turn_checkpoint.conv_bytes);
#ifdef Q35_KIVI
        q35_kivi_restore(kv, turn_checkpoint.tails, MOIRAE_CONTEXT_LIMIT, turn_checkpoint.sequence_len);
        *hash = turn_checkpoint.hash;
#else
        (void)kv; (void)hash;
#endif
        memset(live->tokens + target, 0,
               (size_t)(end - target) * sizeof(*live->tokens));
        atomic_store_explicit(&live->metadata->end_offset, target, memory_order_release);
        ok = qwen_session_sync(live) == 0;
        *processed_history_end = turn_checkpoint.history_end;
        *scanned_end = turn_checkpoint.scanned_end;
        *sequence_len = turn_checkpoint.sequence_len;
        *cursor = turn_checkpoint.cursor;
        sampler = turn_checkpoint.sampler;
        if (*saved_end > target) {
            char checkpoint_path[4096];
            if (mamba_checkpoint_path((uint64_t)live->metadata->session_id,
                                      checkpoint_path, sizeof checkpoint_path) == 0) {
                unlink(checkpoint_path);
            }
            *saved_end = context_start;
            *checkpoint_kept = 0;
#ifdef Q35_KIVI
            hash->groups = 0;
#endif
        }
    }
    if (ok) {
        atomic_store_explicit(&live->metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        release_session_owner(live, owner);
        turn_checkpoint.valid = 0;
        printf("[Backend] Rolled back the rejected turn to token %llu.\n",
               (unsigned long long)target);
        fflush(stdout);
        return 0;
    }
    atomic_store_explicit(&live->metadata->status, QWEN_SESSION_ERROR,
                          memory_order_release);
    release_session_owner(live, owner);
    return -1;
}

static char kv_path[QWEN_SESSION_KV_PATH_SIZE];
static int kv_created;
static int kv_persistent;     /* the cache is <session>/attention.kv, and stays while a checkpoint is worth keeping */
static int checkpoint_kept;   /* a checkpoint that names the cache is on disk */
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
    /* Without a checkpoint the file is useless to a restart, and it may be gigabytes. */
    if (kv_persistent && !checkpoint_kept) unlink(kv_path);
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
    void* shm_kv_ptr = NULL;
    int kv_reused = 0;
    if (checkpoint_enabled()) {
        /* Room first: the caches of the sessions that were used longest ago go, not this one's. */
        (void)moirae_trim_kv_caches(moirae_kv_cache_limit(), active_session_id);
        /* The cache is kept in the session directory, so that a checkpoint can name it. */
        char session_kv[4096];
        if (mamba_checkpoint_kv_path(active_session_id, session_kv, sizeof(session_kv)) == 0 &&
            strlen(session_kv) < sizeof(kv_path)) {
            snprintf(kv_path, sizeof(kv_path), "%s", session_kv);
            if (qwen_session_set_backend_info(&session, (uint32_t)getpid(), kv_path) != 0) return 1;
#ifdef Q35_KIVI
            /* The session's file holds the packed groups of a checkpoint; the live cache is scratch. */
            shm_kv_ptr = map_unnamed_kv_cache(active_session_id, kv_pool_size);
            if (!shm_kv_ptr) {
                fprintf(stderr, "[Backend] Cannot map the Qwen KIVI cache.\n");
                return 1;
            }
            kv_reused = 1;
#else
            shm_kv_ptr = map_persistent_kv_cache(kv_path, kv_pool_size, &kv_reused);
#endif
            kv_persistent = shm_kv_ptr != NULL;
        } else {
            fprintf(stderr, "[Backend] The session path is too long to keep the cache there; restarts will replay the history.\n");
        }
    }
    if (!shm_kv_ptr) {
        if (prepare_temp_kv_cache_path(active_session_id, kv_path, sizeof(kv_path)) != 0 ||
            qwen_session_set_backend_info(&session, (uint32_t)getpid(), kv_path) != 0) {
            return 1;
        }
        shm_kv_ptr = create_temp_kv_cache(kv_path, kv_pool_size, &kv_created);
    }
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
#ifdef Q35_KIVI
    printf("[Backend] Qwen KIVI-8 G128: %zu bytes including FP16 tails; DeltaNet remains FP32.\n", kv_pool_size);
#endif

    // 5. Activation buffers and the recurrent state of the Gated DeltaNet layers
    Q35Forward* forward = q35_create(&model_weights, weights_buffer, kv_buffer, MOIRAE_CONTEXT_LIMIT);
    void* logits = metal_allocate_buffer((size_t)Q35_VOCAB * sizeof(uint16_t));
    void* out_token_id = metal_allocate_buffer(sizeof(uint32_t));
    void* prompt_ids_buf = metal_allocate_buffer(Q35_MAX_TOKENS * sizeof(uint32_t));
    if (!forward || !logits || !out_token_id || !prompt_ids_buf) {
        fprintf(stderr, "[Backend] Failed to allocate Metal activation buffers.\n");
        return 1;
    }
    const uint64_t reserved = kv_pool_size + metal_reserved_bytes() + q4_prefill_scratch_bytes();
    /* The dense copy of prefill attention is kept only where its worst case fits as well. */
    if (q35_mapped_bytes(forward) && !moirae_fits_in_memory(weights_size + reserved + q35_mapped_bytes(forward))) {
        printf("[Backend] No room for %.2f GiB of dense K/V.\n",
               (double)q35_mapped_bytes(forward) / (1024 * 1024 * 1024));
        q35_release_mapped(forward);
    }
#ifdef Q35_KIVI
    printf("[Backend] KIVI prefill attention: %s.\n",
           q35_mapped_bytes(forward) ? "Metal 4 tensor products over a file-backed dense copy of the layer's K/V"
                                     : "SIMD-group matrices over the packed cache");
#endif
    if (moirae_budget_check("Backend", weights_size, reserved + q35_mapped_bytes(forward)) != 0) return 1;
    uint32_t prefill_chunk_limit = Q35_DEFAULT_PREFILL_TOKENS;
#ifdef Q35_KIVI
    int prefill_chunk_configured = 0;
#endif
    const char *prefill_chunk = getenv("MOIRAE_QWEN_PREFILL_CHUNK");
    if (prefill_chunk && *prefill_chunk) {
        char *end = NULL;
        unsigned long parsed = strtoul(prefill_chunk, &end, 10);
        if (!*end && parsed >= 1 && parsed <= Q35_MAX_TOKENS) {
            prefill_chunk_limit = (uint32_t)parsed;
#ifdef Q35_KIVI
            prefill_chunk_configured = 1;
#endif
        } else {
            fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_PREFILL_CHUNK; expected 1-%u.\n",
                    (unsigned)Q35_MAX_TOKENS);
            return 1;
        }
    }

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

    /* Resume from a checkpoint instead of reading the whole history again: its state and the cache beside it, if
     * they belong to this history. */
    CheckpointHash checkpoint_hash;
    checkpoint_base(&checkpoint_hash, weights_map, weights_size, qwen_weight_format);
    uint64_t saved_end = 0;
    if (kv_persistent && kv_reused) {
        MambaCheckpointHeader saved;
        const uint64_t end = atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
        int found = mamba_checkpoint_read_header(active_session_id, &saved) == 0;
        int usable = found && (saved.flags & MAMBA_CHECKPOINT_HAS_KV) && saved.epoch == 0 &&
                     saved.covers_end > context_start_offset && saved.covers_end <= end &&
                     saved.covers_end - context_start_offset < session.metadata->context_limit &&
                     saved.conv_bytes == q35_conv_state_bytes();
        if (usable) {
            size_t state_bytes = q35_delta_state_bytes();
#ifdef Q35_KIVI
            state_bytes += q35_kivi_snapshot_bytes((uint32_t)(saved.covers_end - context_start_offset));
#endif
            usable = saved.ssm_bytes == state_bytes;
        }
        if (usable) {
            if (restore_checkpoint(forward, shm_kv_ptr, kv_path, active_session_id, &checkpoint_hash,
                                   session.tokens, context_start_offset, &saved) == 0) {
                processed_history_end = saved.covers_end;
                current_seq_len = (uint32_t)(saved.covers_end - context_start_offset);
                scanned_end = saved.covers_end;
                saved_end = saved.covers_end;
                checkpoint_kept = 1;
#ifndef Q35_KIVI
                release_unused_cache(kv_path, saved.covers_end - context_start_offset);
#endif
                /* No pictures before this point, so the positions are plain: walk the cursor to where the state ends. */
                for (uint64_t at = context_start_offset; at < saved.covers_end;) {
                    uint64_t count = saved.covers_end - at < Q35_MAX_TOKENS ? saved.covers_end - at : Q35_MAX_TOKENS;
                    q35_cursor_next(&cursor, (uint32_t)count, positions);
                    at += count;
                }
                printf("[Backend] Resumed from a saved state covering %llu tokens.\n",
                       (unsigned long long)saved.covers_end);
                fflush(stdout);
            } else {
                fprintf(stderr, "[Backend] The saved state could not be read; the history is read again.\n");
                q35_reset(forward);   /* a load that failed may have written part of it */
            }
        } else if (found) {
            fprintf(stderr, "[Backend] The saved state does not belong to this history; the history is read again.\n");
        }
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
        if (frame.cmd == UDS_CMD_ROLLBACK) {
            if (rollback_turn(&session, forward, images, frame.history_offset, context_start_offset,
                              &processed_history_end, &scanned_end, &current_seq_len, &cursor,
                              &saved_end, &checkpoint_kept, shm_kv_ptr, &checkpoint_hash) != 0) {
                atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                      memory_order_release);
            }
            continue;
        }
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT &&
            frame.cmd != UDS_CMD_SUBMIT_ROLLBACK) continue;
        turn_checkpoint.valid = 0;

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
        uint32_t turn_prefill_chunk_limit = prefill_chunk_limit;
#ifdef Q35_KIVI
        if (!prefill_chunk_configured && prefill_end - prefill_start >= Q35_MAX_TOKENS)
            turn_prefill_chunk_limit = Q35_MAX_TOKENS;
#endif
        uint64_t prefill_token_count = prefill_end - prefill_start;
        uint32_t next_token = 0;
        int has_next_token = 0;
        double prefill_start_time = get_time_sec();
        PrefillProgress progress = prefill_begin(output_path, &frame, prefill_token_count, Q35_LAYERS);

        if (frame.cmd == UDS_CMD_SUBMIT_ROLLBACK &&
            turn_checkpoint_now(forward, images, processed_history_end, scanned_end,
                                current_seq_len, &cursor, shm_kv_ptr, &checkpoint_hash) != 0) {
            turn_checkpoint.valid = 0;
            fprintf(stderr, "[Backend] Could not keep a pre-prompt rollback checkpoint; a rejected turn will replay.\n");
        }
        if (q35_images_scan(images, session.tokens, scanned_end, prefill_end) != 0) {
            fprintf(stderr, "[Backend] The images of the prompt could not be read.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR, memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }
        if (turn_checkpoint.valid &&
            q35_images_count(images) != turn_checkpoint.image_count)
            turn_checkpoint.valid = 0;
        scanned_end = prefill_end;
        cursor.images = q35_images_list(images, &cursor.count);

        int progress_failed = 0;
        while (processed_history_end < prefill_end) {
            uint32_t chunk_tokens = (uint32_t)(prefill_end - processed_history_end);
            if (chunk_tokens > turn_prefill_chunk_limit) chunk_tokens = turn_prefill_chunk_limit;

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
            progress.first = processed_history_end - prefill_start;
            progress.count = chunk_tokens;
            if (q35_forward_with_progress(forward, chunk_tokens, current_seq_len, positions,
                                          chunk_tokens > 1 ? prefill_layer : NULL, &progress)) {
                progress_failed = 1;
                break;
            }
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
            if (prefill_report(&progress, processed_history_end - prefill_start)) {
                progress_failed = 1;
                break;
            }
        }
        if (progress_failed) {
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR, memory_order_release);
            release_session_owner(&session, backend_owner);
            exit_status = 1;
            goto backend_cleanup;
        }

        double prefill_elapsed = get_time_sec() - prefill_start_time;
        double prefill_tok_per_sec =
            prefill_elapsed > 0 ? prefill_token_count / prefill_elapsed : 0.0;
        printf("[Backend] Pre-fill complete: %llu tokens from offset %llu in %.3f s "
               "(%.2f tok/s | TTFT: %.2f ms | context: %u/%u tokens)\n",
               (unsigned long long)prefill_token_count,
               (unsigned long long)prefill_start, prefill_elapsed,
               prefill_tok_per_sec, prefill_elapsed * 1000.0,
               current_seq_len, session.metadata->context_limit);
        fflush(stdout);

        uint32_t generated_tokens = 0;
        uint32_t max_gen_tokens = 0;
        const char* max_gen_tokens_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(max_gen_tokens_env, &max_gen_tokens) != 0) {
            fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; "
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
        /* Before the session is released, so a prompt that finds the checkpoint may rely on it. */
        if (kv_persistent && final_status == QWEN_SESSION_READY && cursor.count == 0 &&
            processed_history_end == atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire) &&
            processed_history_end >= saved_end + checkpoint_threshold() &&
            checkpoint_now(forward, shm_kv_ptr, kv_path, active_session_id, &checkpoint_hash, session.tokens,
                           context_start_offset, saved_end > context_start_offset ? saved_end : context_start_offset,
                           processed_history_end) == 0) {
            saved_end = processed_history_end;
            checkpoint_kept = 1;
        }
        atomic_store_explicit(&session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, backend_owner);
        close(out_sock);
        /* After the session is released (and a checkpoint written): what a log reader sees last is a turn that is over. */
        printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | "
               "~%.1f GB/s DRAM BW | context: %u/%u tokens)%s\n",
               generated_tokens, elapsed, tok_per_sec, tok_per_sec * model_size_gb,
               current_seq_len, session.metadata->context_limit,
               final_status == QWEN_SESSION_CONTEXT_FULL ? " [context full]" :
               final_status == QWEN_SESSION_HISTORY_FULL ? " [history storage full]" : "");
        fflush(stdout);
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
    free(turn_checkpoint.delta);
    free(turn_checkpoint.conv);
#ifdef Q35_KIVI
    free(turn_checkpoint.tails);
#endif
    /* Stopping keeps what a restart would otherwise read again, if that is worth a pass over the state. */
    if (kv_persistent && exit_status == 0 && cursor.count == 0 &&
        atomic_load_explicit(&session.metadata->status, memory_order_acquire) == QWEN_SESSION_READY &&
        processed_history_end == atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire) &&
        processed_history_end >= saved_end + 256 &&
        checkpoint_now(forward, shm_kv_ptr, kv_path, active_session_id, &checkpoint_hash, session.tokens,
                       context_start_offset, saved_end > context_start_offset ? saved_end : context_start_offset,
                       processed_history_end) == 0) {
        saved_end = processed_history_end;
        checkpoint_kept = 1;
    }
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
