#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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

#include "kv_cache_limit.h"
#include "mamba_checkpoint.h"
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
void *map_persistent_kv_cache(
    const char *path, size_t size, int *reused);
int setup_uds_server(const char *socket_path);
int server_receive_frame(int sock, UDSControlFrame *frame);
int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);
void *map_readonly_aot_file(
    const char *filepath, size_t *out_size);

static MoiraeSampler sampler;
static char kv_path[QWEN_SESSION_KV_PATH_SIZE];
static int kv_created;
static int kv_persistent;
static int checkpoint_kept;
static int backend_lock_fd = -1;
static int metadata_owned;
static int session_opened;
static QwenSession session;
static QwenSessionBackendLink backend_link;
static MuseImages *images;

typedef struct {
    CC_SHA256_CTX model;
#ifdef MUSE_KIVI
    CC_SHA256_CTX packed;
    uint32_t groups;
#endif
} CheckpointHash;

typedef struct {
    int valid;
    uint64_t history_end;
    uint32_t sequence_length;
    uint32_t image_count;
    MoiraeSampler sampler;
    void *rings;
    size_t ring_bytes;
    uint64_t ring_rows;
#ifdef MUSE_KIVI
    CheckpointHash hash;
#endif
} TurnCheckpoint;

static TurnCheckpoint turn_checkpoint;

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
    if (kv_persistent && !checkpoint_kept) {
        char checkpoint_path[4096];
        if (mamba_checkpoint_path(
                (uint64_t)session.metadata->session_id,
                checkpoint_path, sizeof checkpoint_path) == 0)
            (void)unlink(checkpoint_path);
        if (unlink(kv_path) && errno != ENOENT) {
            perror("[Backend] Failed to remove uncheckpointed KV cache");
            return -1;
        }
    }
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

static int checkpoint_enabled(void) {
    const char *value = getenv("MOIRAE_MUSE_CHECKPOINT");
    return !(value && strcmp(value, "0") == 0);
}

static uint64_t checkpoint_threshold(void) {
    const char *configured =
        getenv("MOIRAE_HISTORY_CHECKPOINT_TOKENS");
    char *rest = NULL;
    unsigned long long value =
        configured ? strtoull(configured, &rest, 10) : 0;
    if (configured && rest != configured && !*rest && value > 0)
        return value;
    return 8192;
}

static void checkpoint_base(
    CC_SHA256_CTX *hash, const void *map, size_t size,
    const char *precision) {
    CC_SHA256_Init(hash);
    CC_SHA256_Update(hash, MOIRAE_MODEL_ID, sizeof(MOIRAE_MODEL_ID));
    CC_SHA256_Update(
        hash, precision, (CC_LONG)strlen(precision) + 1);
    uint64_t total = size;
    CC_SHA256_Update(hash, &total, sizeof total);
    uint32_t context = MOIRAE_ACTIVE_CONTEXT_LIMIT;
    CC_SHA256_Update(hash, &context, sizeof context);
    const AOTWeightHeader *header = map;
    size_t table =
        sizeof(*header) +
        (size_t)header->num_tensors * sizeof(AOTTensorEntry);
    CC_SHA256_Update(
        hash, map, (CC_LONG)(table < size ? table : size));
    const size_t sample = 4096;
    const size_t offsets[] = {
        (table + sample - 1) / sample * sample,
        size / 2 / sample * sample,
        size > sample ? size - sample : 0
    };
    for (size_t index = 0;
         index < sizeof offsets / sizeof offsets[0]; index++) {
        if (offsets[index] < size) {
            size_t remaining = size - offsets[index];
            CC_SHA256_Update(
                hash, (const uint8_t *)map + offsets[index],
                (CC_LONG)(remaining < sample ? remaining : sample));
        }
    }
}

static size_t ring_plane_bytes(uint32_t layer, uint64_t rows) {
    size_t capacity = MUSE_SLIDING_WINDOW;
    if (MUSE_IS_GLOBAL(layer)) {
#ifdef MUSE_KIVI
        capacity = KIVI_GROUP;
#else
        return 0;
#endif
    }
    return (rows < capacity ? (size_t)rows : capacity) *
        MUSE_KV_WIDTH * sizeof(uint16_t);
}

static size_t checkpoint_ring_bytes(uint64_t rows) {
    size_t bytes = 0;
    for (uint32_t layer = 0; layer < MUSE_LAYERS; layer++)
        bytes += 2 * ring_plane_bytes(layer, rows);
#ifdef MUSE_KIVI
    if (rows >= KIVI_GROUP && rows % KIVI_GROUP)
        bytes += MUSE_GLOBAL_LAYERS * MUSE_KIVI_GROUP_BYTES;
#endif
    return bytes;
}

static void checkpoint_fingerprint(
    const CheckpointHash *base, const uint32_t *tokens,
    uint64_t start, uint64_t covers_end, const void *rings,
    size_t ring_bytes,
    uint8_t out[MAMBA_CHECKPOINT_FINGERPRINT_SIZE]) {
    CC_SHA256_CTX hash = base->model;
#ifdef MUSE_KIVI
    if (base->groups) hash = base->packed;
#endif
    CC_SHA256_Update(&hash, &start, sizeof start);
    CC_SHA256_Update(&hash, &covers_end, sizeof covers_end);
    CC_SHA256_Update(
        &hash, tokens + start,
        (CC_LONG)((covers_end - start) * sizeof(uint32_t)));
    CC_SHA256_Update(&hash, rings, (CC_LONG)ring_bytes);
    CC_SHA256_Final(out, &hash);
}

static int write_all_fd(
    int descriptor, const void *data, size_t size) {
    const uint8_t *cursor = data;
    while (size) {
        ssize_t written = write(
            descriptor, cursor, size > (8u << 20)
                ? (8u << 20) : size);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        cursor += written;
        size -= (size_t)written;
    }
    return 0;
}

static int read_all_fd(int descriptor, void *data, size_t size) {
    uint8_t *cursor = data;
    while (size) {
        ssize_t received = read(
            descriptor, cursor, size > (8u << 20)
                ? (8u << 20) : size);
        if (received < 0 && errno == EINTR) continue;
        if (received <= 0) return -1;
        cursor += received;
        size -= (size_t)received;
    }
    return 0;
}

#ifdef MUSE_KIVI
/* The compact file is never GPU scratch. At boundary g+1, K[g] and
 * (if g > 0) V[g-1] are immutable. Only append these groups; a crash
 * before the marker rename leaves its previous prefix readable. */
static int packed_io(CheckpointHash *state, void *kv, uint64_t rows, int saving) {
    static const char magic[8] = "MUSKV801";
    const uint32_t groups = (uint32_t)(rows / KIVI_GROUP);
    if (state->groups > groups) return -1;
    int flags = saving ? O_WRONLY : O_RDONLY;
    if (saving && !state->groups) flags |= O_CREAT;
    int fd = open(kv_path, flags, 0600);
    if (fd < 0) return -1;
    int failed = 0;
    if (!state->groups) {
        char header[sizeof magic];
        failed = saving ? write_all_fd(fd, magic, sizeof magic)
                        : read_all_fd(fd, header, sizeof header) || memcmp(header, magic, sizeof magic);
        state->packed = state->model;
    } else {
        off_t offset = sizeof magic + (2ull * state->groups - 1) *
            MUSE_GLOBAL_LAYERS * MUSE_KIVI_GROUP_BYTES;
        struct stat info;
        failed = fstat(fd, &info) || info.st_size < offset || lseek(fd, offset, SEEK_SET) != offset;
    }
    uint8_t *blocks = (uint8_t *)kv + MUSE_KIVI_TAIL_BYTES;
    for (uint32_t g = state->groups; !failed && g < groups; ++g) {
        const size_t at = (size_t)g * MUSE_KIVI_GROUP_BYTES;
        for (uint32_t l = 0; !failed && l < MUSE_LAYERS; ++l) {
            if (!MUSE_IS_GLOBAL(l)) continue;
            const unsigned planes = g ? 2 : 1;
            for (unsigned v = 0; v < planes; ++v) {
                const size_t offset = v ? muse_layer_value_offset(l, MOIRAE_ACTIVE_CONTEXT_LIMIT)
                                        : muse_layer_key_offset(l, MOIRAE_ACTIVE_CONTEXT_LIMIT);
                uint8_t *group = blocks + offset + at - v * MUSE_KIVI_GROUP_BYTES;
                if (saving ? write_all_fd(fd, group, MUSE_KIVI_GROUP_BYTES)
                           : read_all_fd(fd, group, MUSE_KIVI_GROUP_BYTES)) {
                    failed = 1;
                    break;
                }
                CC_SHA256_Update(&state->packed, group, MUSE_KIVI_GROUP_BYTES);
            }
        }
    }
    if (!failed && saving) {
        const off_t end = lseek(fd, 0, SEEK_CUR);
        failed = end < 0 || ftruncate(fd, end) || fsync(fd);
    }
    if (close(fd)) failed = 1;
    if (!failed) state->groups = groups;
    return failed ? -1 : 0;
}
#endif

static int pwrite_all_fd(
    int descriptor, const void *data, size_t size, off_t offset) {
    const uint8_t *cursor = data;
    while (size) {
        ssize_t written = pwrite(
            descriptor, cursor, size > (8u << 20)
                ? (8u << 20) : size, offset);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        cursor += written;
        size -= (size_t)written;
        offset += written;
    }
    return 0;
}

static int checkpoint_save(
    uint64_t id, uint32_t epoch, uint64_t covers_end,
    const uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE],
    const void *rings, size_t ring_bytes) {
    char path[4096], temporary[4112];
    if (mamba_checkpoint_path(id, path, sizeof path) ||
        snprintf(
            temporary, sizeof temporary, "%s.tmp.%ld",
            path, (long)getpid()) >= (int)sizeof temporary)
        return -1;
    MambaCheckpointHeader header = {
        .version = MAMBA_CHECKPOINT_VERSION,
        .header_size = sizeof header,
        .epoch = epoch,
        .flags = MAMBA_CHECKPOINT_HAS_KV,
        .covers_end = covers_end,
        .ssm_bytes = ring_bytes
    };
    memcpy(header.magic, "MAMBAST1", 8);
    memcpy(
        header.fingerprint, fingerprint,
        sizeof header.fingerprint);
    int descriptor = open(
        temporary, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (descriptor < 0) return -1;
    int result =
        write_all_fd(descriptor, &header, sizeof header) ||
        write_all_fd(descriptor, rings, ring_bytes) ||
        fsync(descriptor);
    if (close(descriptor)) result = -1;
    if (!result && rename(temporary, path)) result = -1;
    if (result) (void)unlink(temporary);
    return result;
}

static int checkpoint_load_snapshot(
    uint64_t id, const MambaCheckpointHeader *header,
    void **rings) {
    *rings = NULL;
    char path[4096];
    if (mamba_checkpoint_path(id, path, sizeof path)) return -1;
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) return -1;
    struct stat info;
    size_t ring_bytes = (size_t)header->ssm_bytes;
    int result = fstat(descriptor, &info) ||
        (size_t)info.st_size != sizeof(*header) + ring_bytes;
    void *snapshot = NULL;
    if (!result && ring_bytes) {
        snapshot = malloc(ring_bytes);
        result = snapshot ? 0 : -1;
    }
    if (!result &&
        (lseek(descriptor, (off_t)sizeof(*header), SEEK_SET) < 0 ||
         read_all_fd(descriptor, snapshot, ring_bytes)))
        result = -1;
    close(descriptor);
    if (result) {
        free(snapshot);
        return -1;
    }
    *rings = snapshot;
    return 0;
}

static void copy_ring_snapshot(
    void *rings, const void *kv, uint64_t rows) {
    uint8_t *cursor = rings;
    for (uint32_t layer = 0; layer < MUSE_LAYERS; layer++) {
        const size_t block_bytes = ring_plane_bytes(layer, rows);
        if (!block_bytes) continue;
        memcpy(
            cursor,
            (const uint8_t *)kv +
                muse_layer_key_offset(
                    layer, MOIRAE_ACTIVE_CONTEXT_LIMIT),
            block_bytes);
        cursor += block_bytes;
        memcpy(
            cursor,
            (const uint8_t *)kv +
                muse_layer_value_offset(
                    layer, MOIRAE_ACTIVE_CONTEXT_LIMIT),
            block_bytes);
        cursor += block_bytes;
#ifdef MUSE_KIVI
        /* V can have one partially filled packed group. Its live rows
         * belong to the marker, not to the append-only stream. */
        if (MUSE_IS_GLOBAL(layer) && rows >= KIVI_GROUP && rows % KIVI_GROUP) {
            const size_t offset = muse_layer_value_offset(layer, MOIRAE_ACTIVE_CONTEXT_LIMIT) +
                MUSE_KIVI_TAIL_BYTES + (rows / KIVI_GROUP - 1) * MUSE_KIVI_GROUP_BYTES;
            const size_t partial = rows % KIVI_GROUP;
            for (uint32_t head = 0; head < MUSE_KV_HEADS; head++) {
                const uint8_t *src = (const uint8_t *)kv + offset + head * KIVI_BLOCK_BYTES;
                memset(cursor, 0, KIVI_BLOCK_BYTES);
                memcpy(cursor, src, partial * 4);
                memcpy(cursor + KIVI_GROUP * 4, src + KIVI_GROUP * 4, partial * KIVI_GROUP);
                cursor += KIVI_BLOCK_BYTES;
            }
        }
#endif
    }
}

static int restore_ring_snapshot(
    void *kv, const char *kv_file, const void *rings,
    uint64_t rows) {
#ifdef MUSE_KIVI
    (void)kv_file;
    const int descriptor = -1;
#else
    int descriptor = open(kv_file, O_RDWR);
    if (descriptor < 0) return -1;
#endif
    const uint8_t *cursor = rings;
    int result = 0;
    for (uint32_t layer = 0;
         !result && layer < MUSE_LAYERS; layer++) {
        const size_t block_bytes = ring_plane_bytes(layer, rows);
        if (!block_bytes) continue;
        size_t key_offset = muse_layer_key_offset(
            layer, MOIRAE_ACTIVE_CONTEXT_LIMIT);
        memcpy((uint8_t *)kv + key_offset, cursor, block_bytes);
        if (descriptor >= 0 && pwrite_all_fd(
                descriptor, cursor, block_bytes,
                (off_t)key_offset)) result = -1;
        cursor += block_bytes;
        size_t value_offset = muse_layer_value_offset(
            layer, MOIRAE_ACTIVE_CONTEXT_LIMIT);
        memcpy((uint8_t *)kv + value_offset, cursor, block_bytes);
        if (descriptor >= 0 && !result && pwrite_all_fd(
                descriptor, cursor, block_bytes,
                (off_t)value_offset)) result = -1;
        cursor += block_bytes;
#ifdef MUSE_KIVI
        if (MUSE_IS_GLOBAL(layer) && rows >= KIVI_GROUP && rows % KIVI_GROUP) {
            const size_t offset = value_offset + MUSE_KIVI_TAIL_BYTES +
                (rows / KIVI_GROUP - 1) * MUSE_KIVI_GROUP_BYTES;
            memcpy((uint8_t *)kv + offset, cursor, MUSE_KIVI_GROUP_BYTES);
            cursor += MUSE_KIVI_GROUP_BYTES;
        }
#endif
    }
    if (descriptor >= 0) {
        if (!result && fsync(descriptor)) result = -1;
        if (close(descriptor)) result = -1;
    }
    return result;
}

static uint32_t current_image_count(void) {
    uint32_t count = 0;
    (void)muse_images_list(images, &count);
    return count;
}

static int turn_checkpoint_now(
    const void *kv, uint64_t context_start,
    uint64_t history_end, uint32_t sequence_length) {
    metal_commit_and_wait();
    uint64_t rows = history_end - context_start;
    size_t ring_bytes = checkpoint_ring_bytes(rows);
    if (!ring_bytes) {
        free(turn_checkpoint.rings);
        turn_checkpoint.rings = NULL;
    } else if (!turn_checkpoint.rings ||
               turn_checkpoint.ring_bytes != ring_bytes) {
        void *replacement = realloc(
            turn_checkpoint.rings, ring_bytes);
        if (!replacement) return -1;
        turn_checkpoint.rings = replacement;
    }
    if (ring_bytes)
        copy_ring_snapshot(turn_checkpoint.rings, kv, rows);
    turn_checkpoint.history_end = history_end;
    turn_checkpoint.sequence_length = sequence_length;
    turn_checkpoint.image_count = current_image_count();
    turn_checkpoint.sampler = sampler;
    turn_checkpoint.ring_bytes = ring_bytes;
    turn_checkpoint.ring_rows = rows;
    turn_checkpoint.valid = 1;
    return 0;
}

static int publish_checkpoint(
    CheckpointHash *base, void *kv, uint64_t id, uint32_t epoch,
    const uint32_t *tokens, uint64_t start, uint64_t end,
    const void *rings, size_t ring_bytes) {
    CheckpointHash next = *base;
#ifdef MUSE_KIVI
    if (packed_io(&next, kv, end - start, 1)) return -1;
#else
    (void)kv;
#endif
    uint8_t fingerprint[MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
    checkpoint_fingerprint(&next, tokens, start, end, rings, ring_bytes, fingerprint);
    if (checkpoint_save(id, epoch, end, fingerprint, rings, ring_bytes)) return -1;
    *base = next;
    return 0;
}

static int rollback_turn(
    QwenSession *live, void *kv, uint64_t target,
    uint64_t context_start, uint64_t *processed_end,
    uint32_t *sequence_length, uint64_t *saved_end,
    int *kept_checkpoint, CheckpointHash *checkpoint_hash) {
    if (!turn_checkpoint.valid ||
        target != turn_checkpoint.history_end ||
        current_image_count() != turn_checkpoint.image_count) {
        fprintf(stderr,
                "[Backend] The pre-prompt rollback checkpoint "
                "is unavailable.\n");
        return -1;
    }
    uint64_t nobody =
        qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    uint64_t owner = qwen_session_owner_value(
        QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    uint64_t expected_owner = nobody;
    if (!atomic_compare_exchange_strong_explicit(
            &live->metadata->owner, &expected_owner, owner,
            memory_order_acq_rel, memory_order_acquire)) {
        fprintf(stderr,
                "[Backend] Cannot claim the session for rollback.\n");
        return -1;
    }
    uint32_t ready = QWEN_SESSION_READY;
    if (!atomic_compare_exchange_strong_explicit(
            &live->metadata->status, &ready,
            QWEN_SESSION_PROCESSING,
            memory_order_acq_rel, memory_order_acquire)) {
        release_session_owner(live, owner);
        fprintf(stderr, "[Backend] Session is not idle for rollback.\n");
        return -1;
    }

    uint64_t end = atomic_load_explicit(
        &live->metadata->end_offset, memory_order_acquire);
    int ok = target <= end &&
             end <= live->history_size / sizeof(uint32_t);
    if (ok) {
        metal_commit_and_wait();
        if (turn_checkpoint.ring_bytes &&
            restore_ring_snapshot(
                kv, kv_path, turn_checkpoint.rings,
                turn_checkpoint.ring_rows)) ok = 0;
        if (ok) {
            memset(
                live->tokens + target, 0,
                (size_t)(end - target) * sizeof(*live->tokens));
            atomic_store_explicit(
                &live->metadata->end_offset, target,
                memory_order_release);
            ok = qwen_session_sync(live) == 0;
        }
    }
    if (ok) {
        *processed_end = turn_checkpoint.history_end;
        *sequence_length = turn_checkpoint.sequence_length;
        sampler = turn_checkpoint.sampler;
        if (*saved_end > target) {
#ifdef MUSE_KIVI
            *checkpoint_hash = turn_checkpoint.hash;
#endif
            int replaced = 0;
            if (kv_persistent && target > context_start) {
                uint32_t epoch = atomic_load_explicit(
                    &live->metadata->history_epoch,
                    memory_order_acquire);
                if (publish_checkpoint(
                        checkpoint_hash, kv, live->metadata->session_id, epoch,
                        live->tokens, context_start, target, turn_checkpoint.rings,
                        turn_checkpoint.ring_bytes) == 0) {
                    *saved_end = target;
                    *kept_checkpoint = 1;
                    replaced = 1;
                } else {
                    fprintf(stderr,
                            "[Backend] Cannot replace the "
                            "post-turn Muse checkpoint at rollback; "
                            "a restart will replay safely.\n");
                }
            }
            if (!replaced) {
                char checkpoint_path[4096];
                if (!mamba_checkpoint_path(
                        (uint64_t)live->metadata->session_id,
                        checkpoint_path,
                        sizeof checkpoint_path) &&
                    unlink(checkpoint_path) && errno != ENOENT) {
                    fprintf(stderr,
                            "[Backend] Cannot remove the stale Muse "
                            "checkpoint: %s\n", strerror(errno));
                }
                *saved_end = context_start;
                *kept_checkpoint = 0;
#ifdef MUSE_KIVI
                checkpoint_hash->groups = 0;
#endif
            }
        }
    }
    if (ok) {
        atomic_store_explicit(
            &live->metadata->status, QWEN_SESSION_READY,
            memory_order_release);
        release_session_owner(live, owner);
        turn_checkpoint.valid = 0;
        printf(
            "[Backend] Rolled back the rejected turn to token %llu.\n",
            (unsigned long long)target);
        fflush(stdout);
        return 0;
    }
    atomic_store_explicit(
        &live->metadata->status, QWEN_SESSION_ERROR,
        memory_order_release);
    release_session_owner(live, owner);
    return -1;
}

#ifndef MUSE_KIVI
static int flush_global_rows(
    void *kv, const char *kv_file, uint64_t from_row,
    uint64_t to_row) {
    if (to_row <= from_row) return 0;
    const size_t row_bytes =
        (size_t)MUSE_KV_WIDTH * sizeof(uint16_t);
    const size_t byte_count =
        (size_t)(to_row - from_row) * row_bytes;
    enum { BOUNCE_BYTES = 4 << 20 };
    uint8_t *bounce = malloc(BOUNCE_BYTES);
    if (!bounce) return -1;
    int descriptor = open(kv_file, O_RDWR);
    int result = descriptor < 0 ? -1 : 0;
    for (uint32_t layer = 0;
         !result && layer < MUSE_LAYERS; layer++) {
        if (!MUSE_IS_GLOBAL(layer)) continue;
        const size_t offsets[] = {
            muse_layer_key_offset(
                layer, MOIRAE_ACTIVE_CONTEXT_LIMIT),
            muse_layer_value_offset(
                layer, MOIRAE_ACTIVE_CONTEXT_LIMIT)
        };
        for (size_t block = 0;
             !result && block < sizeof offsets / sizeof offsets[0];
             block++) {
            size_t offset =
                offsets[block] + (size_t)from_row * row_bytes;
            size_t remaining = byte_count;
            while (!result && remaining) {
                size_t count = remaining < BOUNCE_BYTES
                    ? remaining : (size_t)BOUNCE_BYTES;
                memcpy(bounce, (const uint8_t *)kv + offset, count);
                if (pwrite_all_fd(
                        descriptor, bounce, count,
                        (off_t)offset)) result = -1;
                offset += count;
                remaining -= count;
            }
        }
    }
    free(bounce);
    if (!result && fsync(descriptor)) result = -1;
    if (descriptor >= 0 && close(descriptor)) result = -1;
    return result;
}
#endif

static int checkpoint_now(
    void *kv, const char *kv_file, uint64_t id,
    CheckpointHash *base, const uint32_t *tokens,
    uint32_t epoch, uint64_t start, uint64_t from_end,
    uint64_t covers_end) {
    double began = monotonic_seconds();
    metal_commit_and_wait();
    uint64_t rows = covers_end - start;
    size_t ring_bytes = checkpoint_ring_bytes(rows);
    void *rings = malloc(ring_bytes);
    if (!rings) return -1;
    copy_ring_snapshot(rings, kv, rows);
#ifdef MUSE_KIVI
    (void)kv_file;
    (void)from_end;
#else
    if (flush_global_rows(
            kv, kv_file, from_end - start, rows)) {
        free(rings);
        fprintf(stderr,
                "[Backend] Cannot write the Muse global KV cache; "
                "the history is kept and a restart replays it.\n");
        return -1;
    }
#endif
    int result = publish_checkpoint(
        base, kv, id, epoch, tokens, start, covers_end, rings, ring_bytes);
    free(rings);
    if (result) {
        fprintf(stderr,
                "[Backend] Cannot save the Muse KV checkpoint; "
                "the history is kept and a restart replays it.\n");
        return -1;
    }
    printf(
        "[Backend] Saved a Muse KV checkpoint covering "
        "%llu tokens in %.3f s.\n",
        (unsigned long long)covers_end,
        monotonic_seconds() - began);
    fflush(stdout);
    (void)moirae_trim_kv_caches(
        moirae_kv_cache_limit(), id);
    return 0;
}

static int emit_replay_progress(
    int output, uint64_t session_id, uint64_t current,
    uint64_t total) {
    UDSControlFrame progress = {
        .cmd = UDS_CMD_ECHO_PROGRESS,
        .session_id = session_id,
        .token_count = current > UINT32_MAX
            ? UINT32_MAX : (uint32_t)current,
        .history_offset = total
    };
    return send_control_frame(output, &progress) ==
        (int)sizeof progress ? 0 : -1;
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
    void *kv_map = NULL;
    int check_saved = 0;
    if (checkpoint_enabled()) {
        (void)moirae_trim_kv_caches(
            moirae_kv_cache_limit(), session_id);
        char persistent_path[4096];
        if (mamba_checkpoint_kv_path(
                session_id, persistent_path,
                sizeof persistent_path) == 0 &&
            strlen(persistent_path) < sizeof kv_path) {
            snprintf(
                kv_path, sizeof kv_path, "%s",
                persistent_path);
            if (qwen_session_set_backend_info(
                    &session, (uint32_t)getpid(), kv_path))
                return 1;
#ifdef MUSE_KIVI
            kv_map = moirae_reserve(kv_bytes);
            if (!kv_map) {
                perror("[Backend] Cannot allocate Muse KIVI cache");
                return 1;
            }
            kv_persistent = 1;
            check_saved = 1;
#else
            kv_map = map_persistent_kv_cache(
                kv_path, kv_bytes, &check_saved);
            kv_persistent = kv_map != NULL;
#endif
        } else {
            fprintf(stderr,
                    "[Backend] The session path is too long "
                    "to keep the Muse KV cache there; restarts "
                    "will replay the history.\n");
        }
    }
    if (!kv_map) {
        if (prepare_temp_kv_cache_path(
                session_id, kv_path, sizeof kv_path) ||
            qwen_session_set_backend_info(
                &session, (uint32_t)getpid(), kv_path))
            return 1;
        kv_map = create_temp_kv_cache(
            kv_path, kv_bytes, &kv_created);
    }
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
#ifdef MUSE_KIVI
    printf("[Backend] Muse KIVI-8 G128: %zu bytes including FP16 tails and sliding rings.\n",
           kv_bytes);
#endif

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
    uint64_t saved_end = context_start;
    int exit_status = 0;

    CheckpointHash checkpoint_hash = {0};
    checkpoint_base(
        &checkpoint_hash.model, weights_map, weights_size,
        qwen_weight_format);
    if (kv_persistent && check_saved) {
        MambaCheckpointHeader saved;
        uint64_t history_end = atomic_load_explicit(
            &session.metadata->end_offset, memory_order_acquire);
        uint32_t epoch = atomic_load_explicit(
            &session.metadata->history_epoch,
            memory_order_acquire);
        int found =
            mamba_checkpoint_read_header(
                session_id, &saved) == 0;
        int usable =
            found &&
            (saved.flags & MAMBA_CHECKPOINT_HAS_KV) &&
            saved.epoch == epoch &&
            saved.covers_end > context_start &&
            saved.covers_end <= history_end &&
            saved.covers_end - context_start <=
                MOIRAE_ACTIVE_CONTEXT_LIMIT &&
            saved.conv_bytes == 0 &&
            saved.ssm_bytes ==
                checkpoint_ring_bytes(
                    saved.covers_end - context_start);
        uint8_t expected[
            MAMBA_CHECKPOINT_FINGERPRINT_SIZE];
        void *rings = NULL;
        if (usable) {
            usable = checkpoint_load_snapshot(
                session_id, &saved, &rings) == 0;
#ifdef MUSE_KIVI
            if (usable)
                usable = packed_io(&checkpoint_hash, kv_map, saved.covers_end - context_start, 0) == 0;
#endif
            if (usable) {
                checkpoint_fingerprint(
                    &checkpoint_hash, session.tokens,
                    context_start, saved.covers_end,
                    rings, (size_t)saved.ssm_bytes,
                    expected);
                usable = memcmp(
                    saved.fingerprint, expected,
                    sizeof expected) == 0;
            }
        }
        if (usable &&
            restore_ring_snapshot(
                kv_map, kv_path, rings,
                saved.covers_end - context_start) == 0) {
            processed_end = saved.covers_end;
            sequence_length = (uint32_t)(
                saved.covers_end - context_start);
            saved_end = saved.covers_end;
            checkpoint_kept = 1;
            printf(
                "[Backend] Resumed Muse K/V checkpoint at "
                "%llu tokens.\n",
                (unsigned long long)saved.covers_end);
            fflush(stdout);
        } else if (found) {
#ifdef MUSE_KIVI
            checkpoint_hash.groups = 0;
#endif
            fprintf(stderr,
                    "[Backend] The saved Muse KV checkpoint "
                    "does not belong to this history; the "
                    "history is replayed.\n");
        }
        free(rings);
    }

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
        if (frame.cmd == UDS_CMD_ROLLBACK) {
            if (rollback_turn(
                    &session, kv_map, frame.history_offset,
                    context_start, &processed_end,
                    &sequence_length, &saved_end,
                    &checkpoint_kept, &checkpoint_hash)) {
                atomic_store_explicit(
                    &session.metadata->status,
                    QWEN_SESSION_ERROR, memory_order_release);
            }
            continue;
        }
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT &&
            frame.cmd != UDS_CMD_SUBMIT_ROLLBACK) continue;
        turn_checkpoint.valid = 0;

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

        int output = connect_uds(output_socket);
        if (output < 0) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            continue;
        }
        int replaying =
            frame.history_offset > prefill_start;
        const uint64_t replay_total =
            frame.history_offset - context_start;
        uint64_t replay_reported =
            prefill_start - context_start;
        double replay_reported_at = prefill_began;
        if (replaying &&
            emit_replay_progress(
                output, session_id, replay_reported,
                replay_total)) {
            fprintf(stderr,
                    "[Backend] Cannot send Muse replay progress.\n");
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            close(output);
            exit_status = 1;
            break;
        }
        int progress_failed = 0;

        if (muse_images_scan(
                images, session.tokens,
                prefill_start, prefill_end)) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            close(output);
            exit_status = 1;
            break;
        }
        const int rollback = frame.cmd == UDS_CMD_SUBMIT_ROLLBACK &&
            current_image_count() == 0;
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
            close(output);
            exit_status = 1;
            break;
        }
        while (processed_end < prefill_end) {
            uint32_t count =
                (uint32_t)(prefill_end - processed_end);
            if (count > prefill_limit) count = prefill_limit;
            /* A resumed checkpoint may cover only a prefix. Finish that
             * replay before copying the rings at the actual turn boundary. */
            if (rollback && processed_end < frame.history_offset &&
                frame.history_offset - processed_end < count)
                count = (uint32_t)(frame.history_offset - processed_end);
            if (rollback && processed_end == frame.history_offset) {
#ifdef MUSE_KIVI
                turn_checkpoint.hash = checkpoint_hash;
#endif
                if (turn_checkpoint_now(kv_map, context_start, processed_end, sequence_length))
                    fprintf(stderr,
                            "[Backend] Could not keep a pre-prompt Muse "
                            "rollback checkpoint; a rejected turn will replay.\n");
            }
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

            if (replaying) {
                uint64_t replayed_end =
                    processed_end < frame.history_offset
                        ? processed_end : frame.history_offset;
                uint64_t replayed =
                    replayed_end - context_start;
                double now = monotonic_seconds();
                if ((replayed > replay_reported &&
                     now - replay_reported_at >= 1.0) ||
                    replayed_end == frame.history_offset) {
                    if (emit_replay_progress(
                            output, session_id, replayed,
                            replay_total)) {
                        progress_failed = 1;
                        break;
                    }
                    replay_reported = replayed;
                    replay_reported_at = now;
                    if (replayed_end == frame.history_offset)
                        replaying = 0;
                }
            }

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
        if (progress_failed) {
            fprintf(stderr,
                    "[Backend] Cannot send Muse replay progress.\n");
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            close(output);
            exit_status = 1;
            break;
        }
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
        /* Unset means a quarter of the system-imposed context limit
         * (1M positions for this build, so 262144); an explicit value
         * still wins, and moirae_effective_generation_limit() below
         * keeps any reply inside three quarters of the headroom left. */
        uint32_t default_limit = MOIRAE_ACTIVE_CONTEXT_LIMIT / 4u;
        if (!default_limit) default_limit = 1;
        if (moirae_parse_generation_limit_with_default(
                generation, default_limit, &maximum)) {
            atomic_store_explicit(
                &session.metadata->status, QWEN_SESSION_ERROR,
                memory_order_release);
            release_session_owner(&session, owner);
            close(output);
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
        uint64_t committed_end = atomic_load_explicit(
            &session.metadata->end_offset, memory_order_acquire);
        if (kv_persistent &&
            final_status == QWEN_SESSION_READY &&
            processed_end == committed_end &&
            processed_end >= saved_end + checkpoint_threshold() &&
            checkpoint_now(
                kv_map, kv_path, session_id, &checkpoint_hash,
                session.tokens,
                atomic_load_explicit(
                    &session.metadata->history_epoch,
                    memory_order_acquire),
                context_start, saved_end, processed_end) == 0) {
            saved_end = processed_end;
            checkpoint_kept = 1;
        }
        atomic_store_explicit(
            &session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, owner);
        close(output);

        double elapsed = monotonic_seconds() - decode_began;
        double rate = elapsed ? generated / elapsed : 0.0;
#ifdef MUSE_KIVI
        uint64_t traffic = 0;
        for (uint32_t i = 0; i < generated; i++) {
            const uint32_t prior = sequence_length - generated + i;
            const uint32_t local = prior < MUSE_SLIDING_WINDOW ? prior : MUSE_SLIDING_WINDOW;
            traffic += MUSE_GLOBAL_LAYERS * kivi_layer_live_bytes(prior, MUSE_KV_WIDTH) +
                MUSE_SLIDING_LAYERS * (uint64_t)local * MUSE_KV_WIDTH * sizeof(uint16_t) * 2;
        }
        double bytes_per_token = weights_size + (generated ? (double)traffic / generated : 0);
#else
        double bytes_per_token =
            (double)weights_size +
            (double)sequence_length * MUSE_GLOBAL_LAYERS *
            MUSE_KV_WIDTH * sizeof(uint16_t) * 2 +
            (double)MUSE_SLIDING_LAYERS * MUSE_SLIDING_WINDOW *
            MUSE_KV_WIDTH * sizeof(uint16_t) * 2;
#endif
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
    free(turn_checkpoint.rings);
    uint64_t final_history_end = atomic_load_explicit(
        &session.metadata->end_offset, memory_order_acquire);
    if (kv_persistent && exit_status == 0 &&
        atomic_load_explicit(
            &session.metadata->status, memory_order_acquire) ==
            QWEN_SESSION_READY &&
        processed_end == final_history_end &&
        processed_end >= saved_end + 256 &&
        checkpoint_now(
            kv_map, kv_path, session_id, &checkpoint_hash,
            session.tokens,
            atomic_load_explicit(
                &session.metadata->history_epoch,
                memory_order_acquire),
            context_start, saved_end, processed_end) == 0) {
        saved_end = processed_end;
        checkpoint_kept = 1;
    }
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
