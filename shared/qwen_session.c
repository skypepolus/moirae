#include "qwen_session.h"

#include <errno.h>
#include <ctype.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#define QWEN_SESSION_MAGIC "MOIRAE01"
#define SESSION_PATH_SIZE 4096

_Static_assert(offsetof(QwenSessionMetadata, backend_pid) == 64, "version 2 metadata layout changed");
_Static_assert(offsetof(QwenSessionMetadata, model) == 200, "version 3 metadata layout changed");

static int ensure_directory(const char* path) {
    if (mkdir(path, 0700) == 0 || errno == EEXIST) {
        struct stat st;
        if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
    }
    return -1;
}

static int open_backend_lock(uint64_t session_id);

static int upgrade_metadata(int fd, uint64_t session_id, off_t file_size,
                            const char* session_dir) {
    const size_t v2_size = offsetof(QwenSessionMetadata, backend_pid);
    const size_t v3_size = offsetof(QwenSessionMetadata, model);
    uint32_t version;
    if (file_size < (off_t)(offsetof(QwenSessionMetadata, version) + sizeof(version))) return 0;
    if (pread(fd, &version, sizeof(version), offsetof(QwenSessionMetadata, version)) !=
        (ssize_t)sizeof(version)) {
        perror("[Session] Failed to read metadata version");
        return -1;
    }
    if (version != 2u && version != 3u) return 0;
    size_t old_size = version == 2u ? v2_size : v3_size;
    if (file_size != (off_t)old_size &&
        !(version == 2u && file_size == (off_t)v3_size) &&
        file_size != (off_t)sizeof(QwenSessionMetadata)) {
        fprintf(stderr, "[Session] Old metadata has an invalid size; upgrade refused.\n");
        return -1;
    }
    QwenSessionMetadata old = {0};
    if (pread(fd, &old, old_size, 0) != (ssize_t)old_size) {
        perror("[Session] Failed to read metadata for upgrade");
        return -1;
    }
    if (memcmp(old.magic, QWEN_SESSION_MAGIC, sizeof(old.magic)) != 0 ||
        old.struct_size != old_size || old.session_id != session_id ||
        old.context_limit != QWEN_SESSION_CONTEXT_LIMIT) {
        fprintf(stderr, "[Session] Old metadata is invalid; upgrade refused.\n");
        return -1;
    }

    int backend_lock = open_backend_lock(session_id);
    if (backend_lock < 0) return -1;
    if (flock(backend_lock, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "[Session] Stop the session backend before upgrading metadata.\n");
        close(backend_lock);
        return -1;
    }
    char backend[SESSION_PATH_SIZE], output[SESSION_PATH_SIZE];
    int a = snprintf(backend, sizeof(backend), "%s/backend.sock", session_dir);
    int b = snprintf(output, sizeof(output), "%s/output.sock", session_dir);
    if (a < 0 || (size_t)a >= sizeof(backend) ||
        b < 0 || (size_t)b >= sizeof(output)) {
        fprintf(stderr, "[Session] Socket path is too long for metadata upgrade.\n");
        goto fail;
    }
    const char* sockets[] = {backend, output, "/tmp/moirae_qwen.sock",
                             "/tmp/moirae_qwen_out.sock"};
    for (size_t i = 0; i < sizeof(sockets) / sizeof(sockets[0]); ++i) {
        struct stat st;
        if (lstat(sockets[i], &st) == 0) {
            fprintf(stderr, "[Session] Stop old processes and remove stale socket %s before upgrading.\n",
                    sockets[i]);
            goto fail;
        }
        if (errno != ENOENT) {
            perror("[Session] Failed to check socket before metadata upgrade");
            goto fail;
        }
    }
    uint64_t owner = atomic_load_explicit(&old.owner, memory_order_relaxed);
    uint32_t owner_pid = qwen_session_owner_pid(owner);
    if (owner_pid) {
        if (kill((pid_t)owner_pid, 0) == 0 || errno == EPERM) {
            fprintf(stderr, "[Session] History owner %u is still alive; upgrade refused.\n",
                    owner_pid);
            goto fail;
        }
        if (errno != ESRCH) {
            perror("[Session] Failed to check history owner before upgrade");
            goto fail;
        }
    }
    if (file_size != (off_t)sizeof(QwenSessionMetadata) &&
        ftruncate(fd, sizeof(QwenSessionMetadata)) != 0) {
        perror("[Session] Failed to extend metadata for upgrade");
        goto fail;
    }
    char new_fields[sizeof(QwenSessionMetadata)] = {0};
    memcpy(new_fields + offsetof(QwenSessionMetadata, model) - old_size,
           QWEN_SESSION_MODEL, sizeof(QWEN_SESSION_MODEL));
    uint32_t header[2] = {QWEN_SESSION_METADATA_VERSION, sizeof(QwenSessionMetadata)};
    size_t new_size = sizeof(QwenSessionMetadata) - old_size;
    if (pwrite(fd, new_fields, new_size, old_size) != (ssize_t)new_size ||
        pwrite(fd, header, sizeof(header), offsetof(QwenSessionMetadata, version)) !=
        (ssize_t)sizeof(header) || fsync(fd) != 0) {
        perror("[Session] Failed to finish metadata upgrade");
        goto fail;
    }
    close(backend_lock);
    return 1;
fail:
    close(backend_lock);
    return -1;
}

int qwen_session_open(uint64_t session_id, int create, QwenSession* session) {
    if (!session) return -1;
    memset(session, 0, sizeof(*session));
    session->metadata_fd = -1;
    session->history_fd = -1;

    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Session] HOME environment variable is not set.\n");
        return -1;
    }

    char moirae_dir[SESSION_PATH_SIZE];
    char sessions_dir[SESSION_PATH_SIZE];
    char session_dir[SESSION_PATH_SIZE];
    char metadata_path[SESSION_PATH_SIZE];
    char history_path[SESSION_PATH_SIZE];
    int n = snprintf(moirae_dir, sizeof(moirae_dir), "%s/.moirae", home);
    if (n < 0 || (size_t)n >= sizeof(moirae_dir)) goto path_error;
    n = snprintf(sessions_dir, sizeof(sessions_dir), "%s/session", moirae_dir);
    if (n < 0 || (size_t)n >= sizeof(sessions_dir)) goto path_error;
    n = snprintf(session_dir, sizeof(session_dir), "%s/%016llX", sessions_dir,
                 (unsigned long long)session_id);
    if (n < 0 || (size_t)n >= sizeof(session_dir)) goto path_error;
    n = snprintf(metadata_path, sizeof(metadata_path), "%s/context.meta", session_dir);
    if (n < 0 || (size_t)n >= sizeof(metadata_path)) goto path_error;
    n = snprintf(history_path, sizeof(history_path), "%s/history.tokens", session_dir);
    if (n < 0 || (size_t)n >= sizeof(history_path)) goto path_error;

    if (create && (ensure_directory(moirae_dir) != 0 ||
                   ensure_directory(sessions_dir) != 0 ||
                   ensure_directory(session_dir) != 0)) {
        perror("[Session] Failed to create session directory");
        return -1;
    }

    int flags = O_RDWR | (create ? O_CREAT : 0);
    session->history_fd = open(history_path, flags, 0600);
    if (session->history_fd < 0) {
        perror("[Session] Failed to open history file");
        goto fail;
    }
    session->metadata_fd = open(metadata_path, flags, 0600);
    if (session->metadata_fd < 0) {
        perror("[Session] Failed to open metadata file");
        goto fail;
    }

    if (flock(session->metadata_fd, LOCK_EX) != 0) {
        perror("[Session] Failed to lock metadata");
        goto fail;
    }

    struct stat history_stat;
    struct stat metadata_stat;
    if (fstat(session->history_fd, &history_stat) != 0 ||
        fstat(session->metadata_fd, &metadata_stat) != 0) {
        perror("[Session] Failed to stat session files");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    if (history_stat.st_size == 0 && create) {
        off_t initial_size =
            (off_t)QWEN_SESSION_INITIAL_HISTORY_CAPACITY * sizeof(uint32_t);
        if (ftruncate(session->history_fd, initial_size) != 0 ||
            fstat(session->history_fd, &history_stat) != 0) {
            perror("[Session] Failed to size history file");
            flock(session->metadata_fd, LOCK_UN);
            goto fail;
        }
    }
    if (history_stat.st_size <= 0 ||
        (uint64_t)history_stat.st_size % sizeof(uint32_t) != 0) {
        fprintf(stderr, "[Session] History file has invalid size.\n");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    if (metadata_stat.st_size == 0 && create &&
        ftruncate(session->metadata_fd, sizeof(QwenSessionMetadata)) != 0) {
        perror("[Session] Failed to size metadata file");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }
    if (fstat(session->metadata_fd, &metadata_stat) != 0) {
        perror("[Session] Failed to stat metadata file");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }
    int upgraded = upgrade_metadata(session->metadata_fd, session_id,
                                    metadata_stat.st_size, session_dir);
    if (upgraded < 0) {
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }
    if (upgraded > 0) metadata_stat.st_size = sizeof(QwenSessionMetadata);
    if (metadata_stat.st_size != (off_t)sizeof(QwenSessionMetadata)) {
        fprintf(stderr, "[Session] Metadata file has invalid size.\n");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    session->metadata_size = sizeof(QwenSessionMetadata);
    session->history_size = (size_t)history_stat.st_size;
    session->metadata = mmap(NULL, session->metadata_size, PROT_READ | PROT_WRITE,
                             MAP_SHARED, session->metadata_fd, 0);
    if (session->metadata == MAP_FAILED) {
        session->metadata = NULL;
        perror("[Session] Failed to map metadata file");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }
    session->tokens = mmap(NULL, session->history_size, PROT_READ | PROT_WRITE,
                           MAP_SHARED, session->history_fd, 0);
    if (session->tokens == MAP_FAILED) {
        session->tokens = NULL;
        perror("[Session] Failed to map history file");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    uint64_t capacity = session->history_size / sizeof(uint32_t);
    if (session->metadata->magic[0] == '\0' && create) {
        memcpy(session->metadata->magic, QWEN_SESSION_MAGIC,
               sizeof(session->metadata->magic));
        session->metadata->version = QWEN_SESSION_METADATA_VERSION;
        session->metadata->struct_size = sizeof(QwenSessionMetadata);
        session->metadata->session_id = session_id;
        atomic_init(&session->metadata->start_offset, 0);
        atomic_init(&session->metadata->end_offset, 0);
        atomic_init(&session->metadata->history_capacity, capacity);
        session->metadata->context_limit = QWEN_SESSION_CONTEXT_LIMIT;
        atomic_init(&session->metadata->status, QWEN_SESSION_READY);
        atomic_init(&session->metadata->owner, qwen_session_owner_value(
                    QWEN_SESSION_OWNER_NONE, 0));
        memcpy(session->metadata->model, QWEN_SESSION_MODEL, sizeof(QWEN_SESSION_MODEL));
        if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
            perror("[Session] Failed to initialize metadata");
            flock(session->metadata_fd, LOCK_UN);
            goto fail;
        }
    } else if (memcmp(session->metadata->magic, QWEN_SESSION_MAGIC,
                      sizeof(session->metadata->magic)) != 0 ||
               session->metadata->version != QWEN_SESSION_METADATA_VERSION ||
               session->metadata->struct_size != sizeof(QwenSessionMetadata) ||
               session->metadata->session_id != session_id ||
               session->metadata->context_limit != QWEN_SESSION_CONTEXT_LIMIT) {
        fprintf(stderr, "[Session] Metadata format or session ID is invalid.\n");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    uint64_t end_offset = atomic_load_explicit(&session->metadata->end_offset,
                                               memory_order_acquire);
    uint64_t start_offset = atomic_load_explicit(&session->metadata->start_offset,
                                                 memory_order_acquire);
    uint64_t declared_capacity =
        atomic_load_explicit(&session->metadata->history_capacity,
                             memory_order_acquire);
    if (start_offset > end_offset ||
        start_offset > UINT64_MAX - QWEN_SESSION_CONTEXT_LIMIT ||
        end_offset > capacity ||
        declared_capacity > capacity) {
        fprintf(stderr, "[Session] Metadata offsets exceed history capacity.\n");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }
    if (declared_capacity != capacity) {
        atomic_store_explicit(&session->metadata->history_capacity, capacity,
                              memory_order_release);
    }

    if (!atomic_is_lock_free(&session->metadata->status) ||
        !atomic_is_lock_free(&session->metadata->owner) ||
        !atomic_is_lock_free(&session->metadata->end_offset)) {
        fprintf(stderr, "[Session] Shared metadata atomics are not lock-free.\n");
        flock(session->metadata_fd, LOCK_UN);
        goto fail;
    }

    flock(session->metadata_fd, LOCK_UN);
    return 0;

path_error:
    fprintf(stderr, "[Session] Session path is too long.\n");
    return -1;

fail:
    qwen_session_close(session);
    return -1;
}

int qwen_session_create_unique(uint64_t* session_id, QwenSession* session) {
    if (!session_id || !session) return -1;

    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Session] HOME environment variable is not set.\n");
        return -1;
    }

    char moirae_dir[SESSION_PATH_SIZE];
    char sessions_dir[SESSION_PATH_SIZE];
    char session_dir[SESSION_PATH_SIZE];
    int n = snprintf(moirae_dir, sizeof(moirae_dir), "%s/.moirae", home);
    if (n < 0 || (size_t)n >= sizeof(moirae_dir)) goto path_error;
    n = snprintf(sessions_dir, sizeof(sessions_dir), "%s/session", moirae_dir);
    if (n < 0 || (size_t)n >= sizeof(sessions_dir)) goto path_error;
    if (ensure_directory(moirae_dir) != 0 || ensure_directory(sessions_dir) != 0) {
        perror("[Session] Failed to create session root directory");
        return -1;
    }

    for (unsigned int attempt = 0; attempt < 128; ++attempt) {
        uint64_t candidate = 0;
        arc4random_buf(&candidate, sizeof(candidate));
        if (candidate == 0) continue;

        n = snprintf(session_dir, sizeof(session_dir), "%s/%016llX", sessions_dir,
                     (unsigned long long)candidate);
        if (n < 0 || (size_t)n >= sizeof(session_dir)) goto path_error;
        if (mkdir(session_dir, 0700) != 0) {
            if (errno == EEXIST) continue;
            perror("[Session] Failed to reserve unique session directory");
            return -1;
        }

        if (qwen_session_open(candidate, 1, session) != 0) return -1;
        *session_id = candidate;
        return 0;
    }

    fprintf(stderr, "[Session] Could not allocate a unique session ID.\n");
    return -1;

path_error:
    fprintf(stderr, "[Session] Session path is too long.\n");
    return -1;
}

int qwen_session_sync(QwenSession* session) {
    if (!session || !session->tokens || !session->metadata ||
        session->history_size == 0 || session->metadata_size == 0) {
        fprintf(stderr, "[Session] Cannot sync an unmapped session.\n");
        return -1;
    }

    int result = 0;
    uint64_t end_offset =
        atomic_load_explicit(&session->metadata->end_offset, memory_order_acquire);
    uint64_t history_capacity = session->history_size / sizeof(uint32_t);
    if (end_offset > history_capacity) {
        fprintf(stderr, "[Session] Cannot sync history beyond mapped capacity.\n");
        result = -1;
    } else if (end_offset > 0 &&
               msync(session->tokens, (size_t)end_offset * sizeof(uint32_t),
                     MS_SYNC) != 0) {
        perror("[Session] Failed to sync token history");
        result = -1;
    }
    if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
        perror("[Session] Failed to sync metadata");
        result = -1;
    }
    return result;
}

int qwen_session_parse_id(const char* text, uint64_t* session_id) {
    if (!text || !session_id || strlen(text) != 16) return -1;
    for (size_t i = 0; i < 16; ++i) {
        if (!isxdigit((unsigned char)text[i])) return -1;
    }
    *session_id = strtoull(text, NULL, 16);
    return 0;
}

static int session_socket_path(uint64_t session_id, const char* name,
                               char* path, size_t path_size) {
    if (!path || path_size == 0) return -1;
    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Session] HOME environment variable is not set.\n");
        return -1;
    }

    int n = snprintf(path, path_size, "%s/.moirae/session/%016llX/%s",
                     home, (unsigned long long)session_id, name);
    if (n < 0 || (size_t)n >= path_size) {
        fprintf(stderr, "[Session] Socket path is too long.\n");
        return -1;
    }
    if ((size_t)n >= sizeof(((struct sockaddr_un*)0)->sun_path)) {
        fprintf(stderr, "[Session] Socket path exceeds the UDS path limit.\n");
        return -1;
    }
    return 0;
}

int qwen_session_backend_socket_path(uint64_t session_id, char* path, size_t path_size) {
    return session_socket_path(session_id, "backend.sock", path, path_size);
}

int qwen_session_output_socket_path(uint64_t session_id, char* path, size_t path_size) {
    return session_socket_path(session_id, "output.sock", path, path_size);
}

static int open_backend_lock(uint64_t session_id) {
    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Session] HOME environment variable is not set.\n");
        return -1;
    }
    char path[SESSION_PATH_SIZE];
    int n = snprintf(path, sizeof(path), "%s/.moirae/session/%016llX/backend.lock",
                     home, (unsigned long long)session_id);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        fprintf(stderr, "[Session] Backend lock path is too long.\n");
        return -1;
    }
    int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (fd < 0) perror("[Session] Failed to open backend lock");
    return fd;
}

int qwen_session_claim_backend(uint64_t session_id, QwenSession* session, uint32_t pid,
                               const char* model) {
    if (!session || !session->metadata || !pid || !model || !model[0] ||
        strlen(model) >= QWEN_SESSION_MODEL_SIZE ||
        session->metadata->session_id != session_id) return -1;
    if (flock(session->metadata_fd, LOCK_EX) != 0) {
        perror("[Session] Failed to lock backend metadata");
        return -1;
    }
    int fd = open_backend_lock(session_id);
    if (fd < 0) {
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK || errno == EAGAIN) {
            fprintf(stderr, "[Session] A backend is already running for this session.\n");
        } else {
            perror("[Session] Failed to lock backend");
        }
        close(fd);
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    if (!memchr(session->metadata->model, '\0', sizeof(session->metadata->model)) ||
        strcmp(session->metadata->model, model) != 0) {
        fprintf(stderr, "[Session] Session model does not match backend model %s; conversion is required.\n",
                model);
        close(fd);
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    const char* old_path = session->metadata->backend_kv_path;
    if (!memchr(old_path, '\0', sizeof(session->metadata->backend_kv_path))) {
        fprintf(stderr, "[Session] Backend KV path in metadata is invalid.\n");
        close(fd);
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    if (old_path[0]) {
        struct stat st;
        if (lstat(old_path, &st) == 0) {
            /* A backend that died left a persistent cache on purpose; a checkpoint may still name it. */
            const char* name = strrchr(old_path, '/');
            if (name && strcmp(name + 1, QWEN_SESSION_PERSISTENT_KV_NAME) == 0) {
                fprintf(stderr, "[Session] Keeping the key/value cache of a backend that did not exit cleanly.\n");
            } else {
                fprintf(stderr, "[Backend] Previous KV cache remains at %s; remove it before restarting.\n",
                        old_path);
                close(fd);
                flock(session->metadata_fd, LOCK_UN);
                return -1;
            }
        } else if (errno != ENOENT) {
            perror("[Session] Failed to inspect previous KV cache");
            close(fd);
            flock(session->metadata_fd, LOCK_UN);
            return -1;
        }
    }
    session->metadata->backend_pid = pid;
    memset(session->metadata->backend_kv_path, 0,
           sizeof(session->metadata->backend_kv_path));
    if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
        perror("[Session] Failed to sync backend metadata");
        close(fd);
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    if (flock(session->metadata_fd, LOCK_UN) != 0) {
        perror("[Session] Failed to unlock backend metadata");
        close(fd);
        return -1;
    }
    return fd;
}

int qwen_session_set_backend_info(QwenSession* session, uint32_t pid,
                                  const char* kv_path) {
    if (!session || !session->metadata || !kv_path ||
        strlen(kv_path) >= QWEN_SESSION_KV_PATH_SIZE) {
        fprintf(stderr, "[Session] Invalid backend metadata.\n");
        return -1;
    }
    if (flock(session->metadata_fd, LOCK_EX) != 0) {
        perror("[Session] Failed to lock backend metadata");
        return -1;
    }
    session->metadata->backend_pid = pid;
    memset(session->metadata->backend_kv_path, 0,
           sizeof(session->metadata->backend_kv_path));
    memcpy(session->metadata->backend_kv_path, kv_path, strlen(kv_path));
    int result = 0;
    if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
        perror("[Session] Failed to sync backend metadata");
        result = -1;
    }
    if (flock(session->metadata_fd, LOCK_UN) != 0) {
        perror("[Session] Failed to unlock backend metadata");
        result = -1;
    }
    return result;
}

int qwen_session_get_backend_info(uint64_t session_id, QwenSession* session,
                                  QwenSessionBackendInfo* info) {
    if (!session || !session->metadata || !info ||
        session->metadata->session_id != session_id) return -1;
    if (flock(session->metadata_fd, LOCK_SH) != 0) {
        perror("[Session] Failed to lock backend metadata");
        return -1;
    }
    int fd = open_backend_lock(session_id);
    if (fd < 0) {
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    int lock_result = flock(fd, LOCK_EX | LOCK_NB);
    if (lock_result != 0 && errno != EWOULDBLOCK && errno != EAGAIN) {
        perror("[Session] Failed to inspect backend lock");
        close(fd);
        flock(session->metadata_fd, LOCK_UN);
        return -1;
    }
    info->running = lock_result != 0;
    info->pid = session->metadata->backend_pid;
    memcpy(info->kv_path, session->metadata->backend_kv_path, sizeof(info->kv_path));
    int result = 0;
    if (!memchr(info->kv_path, '\0', sizeof(info->kv_path))) {
        fprintf(stderr, "[Session] Backend KV path in metadata is invalid.\n");
        result = -1;
    }
    close(fd);
    if (flock(session->metadata_fd, LOCK_UN) != 0) {
        perror("[Session] Failed to unlock backend metadata");
        result = -1;
    }
    return result;
}

int qwen_session_get_model_info(QwenSession* session, QwenSessionModelInfo* info) {
    if (!session || !session->metadata || !info) return -1;
    if (flock(session->metadata_fd, LOCK_SH) != 0) {
        perror("[Session] Failed to lock model metadata");
        return -1;
    }
    memcpy(info->model, session->metadata->model, sizeof(info->model));
    memcpy(info->precision, session->metadata->precision, sizeof(info->precision));
    int result = 0;
    if (!info->model[0] || !memchr(info->model, '\0', sizeof(info->model)) ||
        !memchr(info->precision, '\0', sizeof(info->precision))) {
        fprintf(stderr, "[Session] Model or precision metadata is invalid.\n");
        result = -1;
    }
    if (flock(session->metadata_fd, LOCK_UN) != 0) {
        perror("[Session] Failed to unlock model metadata");
        result = -1;
    }
    return result;
}

int qwen_session_require_model(QwenSession* session, const char* model) {
    QwenSessionModelInfo info;
    if (!model || qwen_session_get_model_info(session, &info) != 0) return -1;
    if (strcmp(info.model, model) != 0) {
        fprintf(stderr, "[Session] Session model %s does not match %s; conversion is required.\n",
                info.model, model);
        return -1;
    }
    return 0;
}

int qwen_session_record_precision(QwenSession* session, const char* model,
                                  const char* precision) {
    if (!session || !session->metadata || !model || !model[0] ||
        !precision || !precision[0] || strlen(precision) >= QWEN_SESSION_PRECISION_SIZE) {
        fprintf(stderr, "[Session] Invalid model or precision.\n");
        return -1;
    }
    if (flock(session->metadata_fd, LOCK_EX) != 0) {
        perror("[Session] Failed to lock model metadata");
        return -1;
    }
    int result = 0;
    if (!memchr(session->metadata->model, '\0', sizeof(session->metadata->model)) ||
        strcmp(session->metadata->model, model) != 0) {
        fprintf(stderr, "[Session] Session model does not match backend model; conversion is required.\n");
        result = -1;
    } else {
        char previous[QWEN_SESSION_PRECISION_SIZE];
        memcpy(previous, session->metadata->precision, sizeof(previous));
        memset(session->metadata->precision, 0, sizeof(session->metadata->precision));
        memcpy(session->metadata->precision, precision, strlen(precision));
        if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
            perror("[Session] Failed to sync precision metadata");
            memcpy(session->metadata->precision, previous, sizeof(previous));
            if (msync(session->metadata, session->metadata_size, MS_SYNC) != 0) {
                perror("[Session] Failed to sync restored precision metadata");
            }
            result = -1;
        }
    }
    if (flock(session->metadata_fd, LOCK_UN) != 0) {
        perror("[Session] Failed to unlock model metadata");
        result = -1;
    }
    return result;
}

int qwen_session_create_backend_link(uint64_t session_id, uint32_t pid,
                                     const char* format, QwenSessionBackendLink* link) {
    if (!link || !pid || !format || !format[0]) {
        fprintf(stderr, "[Session] Invalid backend link parameters.\n");
        return -1;
    }
    memset(link, 0, sizeof(*link));
    for (const char* c = format; *c; ++c) {
        if (!((*c >= 'a' && *c <= 'z') || (*c >= '0' && *c <= '9') || *c == '_')) {
            fprintf(stderr, "[Session] Invalid backend precision name.\n");
            return -1;
        }
    }
    const char* home = getenv("HOME");
    if (!home || !home[0]) {
        fprintf(stderr, "[Session] HOME environment variable is not set.\n");
        return -1;
    }
    char dir[SESSION_PATH_SIZE];
    int n = snprintf(dir, sizeof(dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY, home);
    if (n < 0 || (size_t)n >= sizeof(dir)) goto path_error;
    if (ensure_directory(dir) != 0) goto directory_error;
    n = snprintf(dir, sizeof(dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY
                 "/" MOIRAE_SESSION_LINK_SIZE, home);
    if (n < 0 || (size_t)n >= sizeof(dir)) goto path_error;
    if (ensure_directory(dir) != 0) goto directory_error;
    n = snprintf(dir, sizeof(dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY
                 "/" MOIRAE_SESSION_LINK_SIZE "/%s", home, format);
    if (n < 0 || (size_t)n >= sizeof(dir)) goto path_error;
    if (ensure_directory(dir) != 0) goto directory_error;
    n = snprintf(link->path, sizeof(link->path), "%s/%u", dir, pid);
    if (n < 0 || (size_t)n >= sizeof(link->path)) goto path_error;
    char target[32];
    n = snprintf(target, sizeof(target), "../../../%016llX",
                 (unsigned long long)session_id);
    if (n < 0 || (size_t)n >= sizeof(target)) goto path_error;
    if (symlink(target, link->path) != 0) {
        if (errno == EEXIST) {
            fprintf(stderr, "[Session] Backend PID link already exists: %s; "
                    "verify it is stale before removing it.\n", link->path);
        } else {
            perror("[Session] Failed to create backend PID link");
        }
        return -1;
    }
    struct stat st;
    if (lstat(link->path, &st) != 0 || !S_ISLNK(st.st_mode)) {
        fprintf(stderr, "[Session] Failed to verify backend PID link %s.\n", link->path);
        return -1;
    }
    char actual_target[sizeof(target)];
    ssize_t target_len = readlink(link->path, actual_target, sizeof(actual_target));
    if (target_len != (ssize_t)strlen(target) ||
        memcmp(actual_target, target, (size_t)target_len) != 0) {
        fprintf(stderr, "[Session] Backend PID link target changed; leaving %s untouched.\n",
                link->path);
        return -1;
    }
    link->device = st.st_dev;
    link->inode = st.st_ino;
    link->active = 1;
    return 0;

path_error:
    fprintf(stderr, "[Session] Backend PID link path is too long.\n");
    return -1;
directory_error:
    perror("[Session] Failed to create backend PID directory");
    return -1;
}

int qwen_session_remove_backend_link(QwenSessionBackendLink* link) {
    if (!link || !link->active) return 0;
    struct stat st;
    if (lstat(link->path, &st) != 0) {
        if (errno == ENOENT) {
            link->active = 0;
            return 0;
        }
        perror("[Session] Failed to inspect backend PID link");
        return -1;
    }
    if (!S_ISLNK(st.st_mode) || st.st_dev != link->device || st.st_ino != link->inode) {
        fprintf(stderr, "[Session] Backend PID link was replaced; leaving %s untouched.\n",
                link->path);
        return -1;
    }
    if (unlink(link->path) != 0) {
        perror("[Session] Failed to remove backend PID link");
        return -1;
    }
    link->active = 0;
    return 0;
}

void qwen_session_close(QwenSession* session) {
    if (!session) return;
    if (session->tokens) munmap(session->tokens, session->history_size);
    if (session->metadata) munmap(session->metadata, session->metadata_size);
    if (session->history_fd >= 0) close(session->history_fd);
    if (session->metadata_fd >= 0) close(session->metadata_fd);
    memset(session, 0, sizeof(*session));
    session->metadata_fd = -1;
    session->history_fd = -1;
}
