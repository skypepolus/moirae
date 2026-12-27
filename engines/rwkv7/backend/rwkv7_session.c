#include "rwkv7_session.h"

#include "moirae_paths.h"
#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SESSION_DIR_SIZE 4096

_Static_assert(offsetof(Rwkv7StateHeader, history_base) == RWKV7_STATE_HEADER_V2_SIZE,
               "version 2 header size");

int rwkv7_session_state_path(
    uint64_t session_id, char *path, size_t path_size
) {
    char root[4096];
    if (!path || moirae_path(root, sizeof root) != 0) return -1;
    int length = snprintf(
        path, path_size, "%s/session/%016llX/rwkv.state",
        root, (unsigned long long)session_id
    );
    return length >= 0 && (size_t)length < path_size ? 0 : -1;
}

static int state_header(
    const Rwkv7Model *model, const Rwkv7ModelState *state,
    Rwkv7StateHeader *header
) {
    const Rwkv7ModelConfig *config = rwkv7_model_config(model);
    const char *fingerprint = rwkv7_model_fingerprint(model);
    if (!config || !state || !fingerprint ||
        strlen(fingerprint) != RWKV7_FINGERPRINT_SIZE) {
        return -1;
    }
    memset(header, 0, sizeof(*header));
    memcpy(header->magic, "RWKVST03", 8);
    header->version = RWKV7_SESSION_STATE_VERSION;
    header->header_size = sizeof(*header);
    header->seen_tokens = state->seen_tokens;
    header->history_epoch = state->history_epoch;
    header->history_base = state->history_base;
    header->hidden_size = config->hidden_size;
    header->num_heads = config->num_heads;
    header->head_dim = config->head_dim;
    header->num_layers = config->num_layers;
    header->float_bytes = sizeof(float);
    memcpy(header->aot_fingerprint, fingerprint,
           RWKV7_FINGERPRINT_SIZE);
    header->channel_bytes =
        (uint64_t)config->num_layers * config->hidden_size * sizeof(float);
    header->time_bytes = header->channel_bytes;
    header->wkv_bytes =
        (uint64_t)config->num_layers * config->num_heads *
        config->head_dim * config->head_dim * sizeof(float);
    header->first_value_bytes = (uint64_t)config->hidden_size * sizeof(float);
    return 0;
}

static int write_all(int descriptor, const void *data, size_t size) {
    const uint8_t *cursor = data;
    while (size) {
        ssize_t written = write(descriptor, cursor, size);
        if (written < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (written == 0) return -1;
        cursor += (size_t)written;
        size -= (size_t)written;
    }
    return 0;
}

static int read_all(int descriptor, void *data, size_t size) {
    uint8_t *cursor = data;
    while (size) {
        ssize_t received = read(descriptor, cursor, size);
        if (received < 0 && errno == EINTR) continue;
        if (received <= 0) return -1;
        cursor += (size_t)received;
        size -= (size_t)received;
    }
    return 0;
}

int rwkv7_session_state_save(
    uint64_t session_id,
    const Rwkv7Model *model,
    const Rwkv7ModelState *state
) {
    Rwkv7StateHeader header;
    if (state_header(model, state, &header) != 0) return -1;
    char path[SESSION_DIR_SIZE], temporary[SESSION_DIR_SIZE + 16];
    if (rwkv7_session_state_path(
            session_id, path, sizeof(path)
        ) != 0) return -1;
    int length = snprintf(
        temporary, sizeof(temporary), "%s.tmp.%ld", path, (long)getpid()
    );
    if (length < 0 || (size_t)length >= sizeof(temporary)) return -1;
    int descriptor = open(
        temporary, O_WRONLY | O_CREAT | O_EXCL, 0600
    );
    if (descriptor < 0) return -1;
    int result = write_all(descriptor, &header, sizeof(header)) ||
                 write_all(descriptor, state->channel,
                           (size_t)header.channel_bytes) ||
                 write_all(descriptor, state->time,
                           (size_t)header.time_bytes) ||
                 write_all(descriptor, state->wkv,
                           (size_t)header.wkv_bytes) ||
                 write_all(descriptor, state->first_value,
                           (size_t)header.first_value_bytes);
    if (result == 0) result = fsync(descriptor);
    if (close(descriptor) != 0) result = -1;
    if (result == 0 && rename(temporary, path) != 0) result = -1;
    if (result != 0) unlink(temporary);
    return result;
}

int rwkv7_session_state_load(
    uint64_t session_id,
    const Rwkv7Model *model,
    Rwkv7ModelState *state
) {
    char path[SESSION_DIR_SIZE];
    if (rwkv7_session_state_path(
            session_id, path, sizeof(path)
        ) != 0) return -1;
    int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) {
        if (errno == ENOENT) return 1;
        return -1;
    }
    Rwkv7StateHeader expected, actual;
    memset(&actual, 0, sizeof(actual));
    if (read_all(descriptor, &actual, RWKV7_STATE_HEADER_V2_SIZE) != 0) {
        close(descriptor);
        return -1;
    }
    if (memcmp(actual.magic, "RWKVST01", 8) == 0 && actual.version == 1) {
        close(descriptor);
        fprintf(stderr, "[RWKV7] Legacy session state has no AOT fingerprint; "
                "start a new session.\n");
        return -1;
    }
    /* Version 2 ends before history_base; it never reset a history, so the base is zero. */
    int version2 = memcmp(actual.magic, "RWKVST02", 8) == 0 &&
                   actual.version == 2 &&
                   actual.header_size == RWKV7_STATE_HEADER_V2_SIZE;
    if (!version2 &&
        !(memcmp(actual.magic, "RWKVST03", 8) == 0 && actual.version == 3 &&
          actual.header_size == sizeof(actual) &&
          read_all(descriptor, &actual.history_base,
                   sizeof(actual) - RWKV7_STATE_HEADER_V2_SIZE) == 0)) {
        close(descriptor);
        fprintf(stderr, "[RWKV7] Session state has an unknown format.\n");
        return -1;
    }
    if (version2 && actual.history_epoch != 0) {
        close(descriptor);
        return -1;
    }
    if (state_header(model, state, &expected) != 0) {
        close(descriptor);
        return -1;
    }
    if (actual.hidden_size != expected.hidden_size ||
        actual.num_heads != expected.num_heads ||
        actual.head_dim != expected.head_dim ||
        actual.num_layers != expected.num_layers ||
        actual.float_bytes != expected.float_bytes ||
        actual.channel_bytes != expected.channel_bytes ||
        actual.time_bytes != expected.time_bytes ||
        actual.wkv_bytes != expected.wkv_bytes ||
        actual.first_value_bytes != expected.first_value_bytes ||
        actual.history_base > actual.seen_tokens ||
        memcmp(actual.aot_fingerprint, expected.aot_fingerprint,
               RWKV7_FINGERPRINT_SIZE) != 0) {
        close(descriptor);
        fprintf(stderr, "[RWKV7] Session state does not match model fingerprint.\n");
        return -1;
    }
    /* Size is checked first so a short or long file never reaches the state. */
    const size_t header_bytes =
        version2 ? RWKV7_STATE_HEADER_V2_SIZE : sizeof(actual);
    struct stat file_info;
    if (fstat(descriptor, &file_info) != 0 ||
        (uint64_t)file_info.st_size != header_bytes + expected.channel_bytes +
            expected.time_bytes + expected.wkv_bytes +
            expected.first_value_bytes) {
        close(descriptor);
        fprintf(stderr, "[RWKV7] Session state has the wrong size.\n");
        return -1;
    }
    /* A read error after this point leaves the arrays zeroed. */
    int result = 0;
    const struct { void *destination; uint64_t bytes; } parts[] = {
        { state->channel, expected.channel_bytes },
        { state->time, expected.time_bytes },
        { state->wkv, expected.wkv_bytes },
        { state->first_value, expected.first_value_bytes },
    };
    for (size_t index = 0; index < sizeof(parts) / sizeof(parts[0]); ++index) {
        if (result == 0)
            result = read_all(descriptor, parts[index].destination,
                              (size_t)parts[index].bytes);
    }
    uint8_t extra;
    if (result == 0) {
        ssize_t received;
        do {
            received = read(descriptor, &extra, 1);
        } while (received < 0 && errno == EINTR);
        if (received != 0) result = -1;
    }
    if (close(descriptor) != 0) result = -1;
    if (result == 0) {
        state->seen_tokens = actual.seen_tokens;
        state->history_base = actual.history_base;
        state->history_epoch = actual.history_epoch;
    } else {
        for (size_t index = 0; index < sizeof(parts) / sizeof(parts[0]); ++index)
            memset(parts[index].destination, 0, (size_t)parts[index].bytes);
        fprintf(stderr, "[RWKV7] Cannot read complete session state.\n");
    }
    return result;
}

int rwkv7_session_state_remove(uint64_t session_id) {
    char path[SESSION_DIR_SIZE];
    if (rwkv7_session_state_path(
            session_id, path, sizeof(path)
        ) != 0) return -1;
    return unlink(path) == 0 || errno == ENOENT ? 0 : -1;
}

Rwkv7PositionResult rwkv7_session_position(
    Rwkv7ModelState *state, int has_state,
    uint64_t start_offset, uint64_t end_offset, uint32_t metadata_epoch,
    uint64_t *processed
) {
    if (!state || !processed || start_offset > end_offset)
        return RWKV7_POSITION_INCONSISTENT;
    Rwkv7PositionResult result = RWKV7_POSITION_OK;
    if (!has_state) {
        /* A reset needs the state it was made from; a new session has neither. */
        if (metadata_epoch != 0 || state->seen_tokens != 0)
            return RWKV7_POSITION_INCONSISTENT;
    } else if (state->history_epoch + 1u == metadata_epoch &&
               state->history_epoch != UINT32_MAX) {
        /* The frontend rewound the history; the state covered all of the old one. */
        if (start_offset != 0) return RWKV7_POSITION_INCONSISTENT;
        state->history_base = state->seen_tokens;
        state->history_epoch = metadata_epoch;
        result = RWKV7_POSITION_RESET_ADOPTED;
    } else if (state->history_epoch != metadata_epoch) {
        return RWKV7_POSITION_INCONSISTENT;
    }
    if (state->seen_tokens < state->history_base ||
        state->seen_tokens - state->history_base > end_offset - start_offset)
        return RWKV7_POSITION_INCONSISTENT;
    *processed = start_offset + (state->seen_tokens - state->history_base);
    return result;
}
