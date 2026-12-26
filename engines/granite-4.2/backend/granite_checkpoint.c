#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "granite_checkpoint.h"
#include "granite_config.h"
#if GRANITE_KIVI
#include "granite_kivi.h"
#endif
#include "kv_cache_limit.h"
#include "mamba_checkpoint.h"
#include "qwen_precision.h"

/* One atomic attention.kv: pending reply, live layer prefixes of K then V,
 * and a digest. The mutable GPU mapping is never the saved copy. */
typedef struct {
    char magic[8];
    uint64_t start, end, rng;
    uint32_t next_token, limit;
} PendingReply;

static size_t layer_prefix(uint32_t rows, int values) {
#if GRANITE_KIVI
    if (rows >= KIVI_GROUP) {
        /* V may end partway through an interleaved block. Include that
         * whole block and the FP16 ring; only complete K blocks are live. */
        uint32_t packed = values ? rows - KIVI_GROUP : rows / KIVI_GROUP * KIVI_GROUP;
        return granite_kivi_layer_bytes(packed);
    }
#endif
    return (size_t)rows * GRANITE_KV_WIDTH * sizeof(uint16_t);
}

static int transfer(int fd, void *data, size_t bytes, int saving, CC_SHA256_CTX *hash) {
    uint8_t *p = data;
    while (bytes) {
        size_t n = bytes < (8u << 20) ? bytes : (8u << 20);
        ssize_t done = saving ? write(fd, p, n) : read(fd, p, n);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) {
            if (!done) errno = EIO;
            return -1;
        }
        if (hash) CC_SHA256_Update(hash, p, (CC_LONG)done);
        bytes -= (size_t)done;
        p += done;
    }
    return 0;
}

static int checkpoint_io(const GraniteCheckpoint *cache, int fd, PendingReply *reply, int saving) {
    QwenSessionMetadata *meta = cache->session->metadata;
    uint64_t start = atomic_load(&meta->start_offset), end = atomic_load(&meta->end_offset);
    if (end <= start || end - start >= MOIRAE_ACTIVE_CONTEXT_LIMIT ||
        end > cache->session->history_size / sizeof(uint32_t)) {
        errno = EINVAL;
        return -1;
    }
    uint32_t rows = (uint32_t)(end - start);
    size_t k_bytes = layer_prefix(rows, 0), v_bytes = layer_prefix(rows, 1);
    size_t stride = cache->kv_bytes / (2 * GRANITE_LAYERS);
    size_t size = sizeof(*reply) + GRANITE_LAYERS * (k_bytes + v_bytes) + CC_SHA256_DIGEST_LENGTH;
    struct stat file, weights;
    if (fstat(fd, &file) || stat(cache->weights_path, &weights)) return -1;
    if (!S_ISREG(file.st_mode) || (!saving && file.st_size != (off_t)size) ||
        k_bytes > stride || v_bytes > stride) {
        errno = EINVAL;
        return -1;
    }

    /* Bind the snapshot to this local AOT revision and the exact history.
     * Only the RNG position, not a newly selected seed, comes from disk. */
    const MoiraeSampler *s = cache->sampler;
    uint64_t identity[] = {
        meta->session_id, atomic_load(&meta->history_epoch), MOIRAE_CONTEXT_LIMIT,
        MOIRAE_ACTIVE_CONTEXT_LIMIT, cache->kv_bytes, s->top_k,
        weights.st_dev, weights.st_ino, weights.st_size,
        weights.st_mtimespec.tv_sec, weights.st_mtimespec.tv_nsec
    };
    float sampling[] = {s->temperature, s->top_p, s->repetition_penalty};
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    CC_SHA256_Update(&hash, MOIRAE_MODEL_ID, sizeof(MOIRAE_MODEL_ID));
    CC_SHA256_Update(&hash, qwen_weight_format, (CC_LONG)strlen(qwen_weight_format) + 1);
    CC_SHA256_Update(&hash, identity, sizeof identity);
    CC_SHA256_Update(&hash, sampling, sizeof sampling);
    CC_SHA256_Update(&hash, cache->session->tokens + start, (CC_LONG)(rows * sizeof(uint32_t)));
    if (transfer(fd, reply, sizeof(*reply), saving, &hash)) return -1;
    if (memcmp(reply->magic, "GRNPFL01", 8) || reply->start != start || reply->end != end ||
        reply->next_token >= GRANITE_VOCAB || !reply->limit ||
        reply->limit > MOIRAE_ACTIVE_CONTEXT_LIMIT - rows) {
        errno = EINVAL;
        return -1;
    }
    for (unsigned i = 0; i < GRANITE_LAYERS * 2; ++i) {
        uint8_t *layer = (uint8_t *)cache->kv + i * stride;
        if (transfer(fd, layer, i < GRANITE_LAYERS ? k_bytes : v_bytes, saving, &hash)) return -1;
    }
    uint8_t digest[CC_SHA256_DIGEST_LENGTH], stored[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &hash);
    if (saving) return transfer(fd, digest, sizeof digest, 1, NULL);
    if (transfer(fd, stored, sizeof stored, 0, NULL)) return -1;
    if (memcmp(digest, stored, sizeof digest)) {
        errno = EBADMSG;
        return -1;
    }
    return 0;
}

int granite_checkpoint_save(const GraniteCheckpoint *cache, uint32_t next_token, uint32_t limit) {
    QwenSessionMetadata *meta = cache->session->metadata;
    char path[4096], tmp[4112];
    if (mamba_checkpoint_kv_path(meta->session_id, path, sizeof path)) {
        fprintf(stderr, "[Backend] Granite checkpoint path is too long.\n");
        return -1;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(tmp);
    if (fd < 0) {
        perror("[Backend] Cannot create Granite prefill checkpoint");
        return -1;
    }
    PendingReply reply = {
        .magic = "GRNPFL01", .start = atomic_load(&meta->start_offset),
        .end = atomic_load(&meta->end_offset), .rng = cache->sampler->state,
        .next_token = next_token, .limit = limit
    };
    int failed = checkpoint_io(cache, fd, &reply, 1) || fsync(fd);
    if (close(fd)) failed = 1;
    if (failed || rename(tmp, path)) {
        perror("[Backend] Cannot publish Granite prefill checkpoint");
        if (unlink(tmp)) perror("[Backend] Cannot remove incomplete Granite checkpoint");
        return -1;
    }
    if (moirae_trim_kv_caches(moirae_kv_cache_limit(), meta->session_id) < 0)
        fprintf(stderr, "[Backend] Could not trim older KV caches.\n");
    return 0;
}

int granite_checkpoint_restore(const GraniteCheckpoint *cache, uint32_t *next_token, uint32_t *limit) {
    char path[4096];
    if (mamba_checkpoint_kv_path(cache->session->metadata->session_id, path, sizeof path)) {
        fprintf(stderr, "[Backend] Granite checkpoint path is too long.\n");
        return -1;
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        perror("[Backend] Cannot open Granite prefill checkpoint");
        return -1;
    }
    PendingReply reply;
    int failed = checkpoint_io(cache, fd, &reply, 0);
    if (close(fd)) failed = 1;
    if (failed) {
        perror("[Backend] Cannot restore invalid or incompatible Granite prefill checkpoint");
        return -1;
    }
    cache->sampler->state = reply.rng;
    *next_token = reply.next_token;
    *limit = reply.limit;
    return 0;
}

int granite_checkpoint_remove(uint64_t session_id) {
    char path[4096];
    if (mamba_checkpoint_kv_path(session_id, path, sizeof path) || unlink(path)) {
        perror("[Backend] Cannot remove consumed Granite checkpoint");
        return -1;
    }
    return 0;
}
