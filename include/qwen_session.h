#ifndef QWEN_SESSION_H
#define QWEN_SESSION_H

#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include <sys/types.h>
#include "moirae_paths.h"
#include "qwen_model_config.h"

#define QWEN_SESSION_CONTEXT_LIMIT MOIRAE_CONTEXT_LIMIT
#define QWEN_SESSION_INITIAL_HISTORY_CAPACITY QWEN_SESSION_CONTEXT_LIMIT
#define QWEN_SESSION_DEFAULT_ID UINT64_C(1001)
#define QWEN_SESSION_METADATA_VERSION 4u
#define QWEN_SESSION_KV_PATH_SIZE 128
/* A key/value cache with this file name is kept after a backend exits; see mamba_checkpoint.h. */
#define QWEN_SESSION_PERSISTENT_KV_NAME "attention.kv"
#define QWEN_SESSION_MODEL_SIZE 64
#define QWEN_SESSION_PRECISION_SIZE 32
#define QWEN_SESSION_MODEL MOIRAE_MODEL_ID
#define QWEN_TOKEN_ENDOFTEXT MOIRAE_EOS_TOKEN
#define QWEN_TOKEN_IM_END MOIRAE_ALT_EOS_TOKEN

typedef enum {
    QWEN_SESSION_READY = 0,
    QWEN_SESSION_INPUT_WRITING = 1,
    QWEN_SESSION_PROMPT_READY = 2,
    QWEN_SESSION_PROCESSING = 3,
    QWEN_SESSION_CONTEXT_FULL = 4,
    QWEN_SESSION_HISTORY_FULL = 5,
    QWEN_SESSION_ERROR = 6
} QwenSessionStatus;

typedef enum {
    QWEN_SESSION_OWNER_NONE = 0,
    QWEN_SESSION_OWNER_INPUT = 1,
    QWEN_SESSION_OWNER_BACKEND = 2
} QwenSessionOwnerRole;

static inline uint64_t qwen_session_owner_value(QwenSessionOwnerRole role, uint32_t pid) {
    return ((uint64_t)(uint32_t)role << 32) | pid;
}

static inline QwenSessionOwnerRole qwen_session_owner_role(uint64_t owner) {
    return (QwenSessionOwnerRole)(uint32_t)(owner >> 32);
}

static inline uint32_t qwen_session_owner_pid(uint64_t owner) {
    return (uint32_t)owner;
}

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t struct_size;
    uint64_t session_id;
    _Atomic uint64_t start_offset;
    _Atomic uint64_t end_offset;
    _Atomic uint64_t history_capacity;
    uint32_t context_limit;
    _Atomic uint32_t status;
    _Atomic uint64_t owner;
    /* Access these fields through session helpers, under metadata flock. */
    uint32_t backend_pid;
    char backend_kv_path[QWEN_SESSION_KV_PATH_SIZE];
    /*
     * Counts history resets of a recurrent session. A reset rewinds the history
     * to the new prompt once the engine's saved state already covers everything
     * before it. It occupies the padding of the version 3 layout, which older
     * writers leave zero, so the metadata version is unchanged.
     */
    _Atomic uint32_t history_epoch;
    char model[QWEN_SESSION_MODEL_SIZE];
    char precision[QWEN_SESSION_PRECISION_SIZE];
} QwenSessionMetadata;

typedef struct {
    int metadata_fd;
    int history_fd;
    QwenSessionMetadata* metadata;
    uint32_t* tokens;
    size_t metadata_size;
    size_t history_size;
} QwenSession;

typedef struct {
    uint32_t pid;
    char kv_path[QWEN_SESSION_KV_PATH_SIZE];
    int running;
} QwenSessionBackendInfo;

typedef struct {
    char model[QWEN_SESSION_MODEL_SIZE];
    char precision[QWEN_SESSION_PRECISION_SIZE];
} QwenSessionModelInfo;

typedef struct {
    char path[4096];
    dev_t device;
    ino_t inode;
    int active;
} QwenSessionBackendLink;

int qwen_session_open(uint64_t session_id, int create, QwenSession* session);
int qwen_session_create_unique(uint64_t* session_id, QwenSession* session);
int qwen_session_parse_id(const char* text, uint64_t* session_id);
int qwen_session_backend_socket_path(uint64_t session_id, char* path,
                                    size_t path_size);
int qwen_session_output_socket_path(uint64_t session_id, char* path,
                                    size_t path_size);
int qwen_session_claim_backend(uint64_t session_id, QwenSession* session, uint32_t pid,
                               const char* model);
int qwen_session_set_backend_info(QwenSession* session, uint32_t pid,
                                  const char* kv_path);
int qwen_session_get_backend_info(uint64_t session_id, QwenSession* session,
                                  QwenSessionBackendInfo* info);
int qwen_session_get_model_info(QwenSession* session, QwenSessionModelInfo* info);
int qwen_session_require_model(QwenSession* session, const char* model);
int qwen_session_record_precision(QwenSession* session, const char* model,
                                  const char* precision);
int qwen_session_create_backend_link(uint64_t session_id, uint32_t pid,
                                     const char* format, QwenSessionBackendLink* link);
int qwen_session_remove_backend_link(QwenSessionBackendLink* link);
int qwen_session_sync(QwenSession* session);
void qwen_session_close(QwenSession* session);

#endif
