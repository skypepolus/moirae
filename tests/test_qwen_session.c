#include "qwen_session.h"

#include <stdio.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(const char* message) {
    fprintf(stderr, "test_qwen_session: %s\n", message);
    return 1;
}

static int remove_session_files(const char* home, uint64_t session_id) {
    char session_dir[4096];
    char metadata_path[4096];
    char history_path[4096];
    char lock_path[4096];
    snprintf(session_dir, sizeof(session_dir), "%s/.moirae/session/%016llX",
             home, (unsigned long long)session_id);
    snprintf(metadata_path, sizeof(metadata_path), "%s/context.meta", session_dir);
    snprintf(history_path, sizeof(history_path), "%s/history.tokens", session_dir);
    snprintf(lock_path, sizeof(lock_path), "%s/backend.lock", session_dir);
    if (unlink(lock_path) != 0 && errno != ENOENT) return -1;
    return unlink(metadata_path) == 0 && unlink(history_path) == 0 &&
           rmdir(session_dir) == 0 ? 0 : -1;
}

/* MOIRAE_PATH moves the whole tree, parents that do not exist yet included, and wins over HOME. */
static int check_moirae_path(const char* home) {
    char root[4096], padded[4096], expected[4096], other[4096];
    snprintf(root, sizeof root, "%s/sandbox/nested/moirae", home);
    snprintf(padded, sizeof padded, "%s//", root);
    if (setenv("MOIRAE_PATH", padded, 1) != 0) return fail("could not set MOIRAE_PATH");

    char found[4096];
    if (moirae_path(found, sizeof found) != 0 || strcmp(found, root) != 0)
        return fail("MOIRAE_PATH was not used as given, without its trailing slashes");

    QwenSession session;
    uint64_t id = 0;
    if (qwen_session_create_unique(&id, &session) != 0) return fail("no session under MOIRAE_PATH");
    qwen_session_close(&session);
    snprintf(expected, sizeof expected, "%s/session/%016llX/context.meta", root, (unsigned long long)id);
    snprintf(other, sizeof other, "%s/.moirae", home);
    struct stat info;
    if (stat(expected, &info) != 0) return fail("the session is not under MOIRAE_PATH");
    if (stat(other, &info) == 0) return fail("a session was also made under HOME");

    char socket_path[4096];
    snprintf(expected, sizeof expected, "%s/session/%016llX/backend.sock", root, (unsigned long long)id);
    if (qwen_session_backend_socket_path(id, socket_path, sizeof socket_path) != 0 ||
        strcmp(socket_path, expected) != 0)
        return fail("the socket path is not under MOIRAE_PATH");

    char command[4200];
    snprintf(command, sizeof command, "rm -rf '%s/sandbox'", home);
    if (system(command) != 0) return fail("could not remove the MOIRAE_PATH tree");

    /* A path that is not absolute is refused, and never replaced by the default under HOME. */
    setenv("MOIRAE_PATH", "relative/moirae", 1);
    if (moirae_path(found, sizeof found) == 0) return fail("a relative MOIRAE_PATH was accepted");
    if (qwen_session_create_unique(&id, &session) == 0) return fail("a session was made for a relative MOIRAE_PATH");
    if (stat(other, &info) == 0) return fail("a relative MOIRAE_PATH fell back to HOME");

    /* Empty is the same as unset. */
    setenv("MOIRAE_PATH", "", 1);
    snprintf(expected, sizeof expected, "%s/.moirae", home);
    if (moirae_path(found, sizeof found) != 0 || strcmp(found, expected) != 0)
        return fail("an empty MOIRAE_PATH did not give $HOME/.moirae");
    unsetenv("MOIRAE_PATH");
    return 0;
}

/* MYTH_OF_ER_HOME stands in for HOME for the suite's tree, loses to MOIRAE_PATH, and is refused when not absolute. */
static int check_suite_home(const char* home) {
    char suite[4096], expected[4096], found[4096], real[4096];
    snprintf(suite, sizeof suite, "%s/suite//", home);
    setenv("MYTH_OF_ER_HOME", suite, 1);
    snprintf(expected, sizeof expected, "%s/suite/.moirae", home);
    if (moirae_path(found, sizeof found) != 0 || strcmp(found, expected) != 0)
        return fail("MYTH_OF_ER_HOME did not give $MYTH_OF_ER_HOME/.moirae");

    QwenSession session;
    uint64_t id = 0;
    if (qwen_session_create_unique(&id, &session) != 0) return fail("no session under MYTH_OF_ER_HOME");
    qwen_session_close(&session);
    snprintf(expected, sizeof expected, "%s/suite/.moirae/session/%016llX/context.meta", home, (unsigned long long)id);
    struct stat info;
    if (stat(expected, &info) != 0) return fail("the session is not under MYTH_OF_ER_HOME");
    snprintf(real, sizeof real, "%s/.moirae", home);
    if (stat(real, &info) == 0) return fail("a session was also made under HOME");

    snprintf(expected, sizeof expected, "%s/elsewhere", home);
    setenv("MOIRAE_PATH", expected, 1);
    if (moirae_path(found, sizeof found) != 0 || strcmp(found, expected) != 0)
        return fail("MOIRAE_PATH did not win over MYTH_OF_ER_HOME");
    unsetenv("MOIRAE_PATH");

    setenv("MYTH_OF_ER_HOME", "relative/suite", 1);
    if (moirae_path(found, sizeof found) == 0) return fail("a relative MYTH_OF_ER_HOME was accepted");
    if (stat(real, &info) == 0) return fail("a relative MYTH_OF_ER_HOME fell back to HOME");

    setenv("MYTH_OF_ER_HOME", "", 1);
    snprintf(expected, sizeof expected, "%s/.moirae", home);
    if (moirae_path(found, sizeof found) != 0 || strcmp(found, expected) != 0)
        return fail("an empty MYTH_OF_ER_HOME did not give $HOME/.moirae");
    unsetenv("MYTH_OF_ER_HOME");
    snprintf(real, sizeof real, "rm -rf '%s/suite'", home);
    return system(real) == 0 ? 0 : fail("could not remove the MYTH_OF_ER_HOME tree");
}

int main(void) {
    char home[] = "/tmp/moirae-session-test.XXXXXX";
    if (!mkdtemp(home) || setenv("HOME", home, 1) != 0) {
        return fail("could not create isolated HOME");
    }
    unsetenv("MOIRAE_PATH");
    unsetenv("MYTH_OF_ER_HOME");
    if (check_moirae_path(home) != 0) return 1;
    if (check_suite_home(home) != 0) return 1;

    const uint64_t session_id = UINT64_C(0x0123456789ABCDEF);
    QwenSession writer;
    if (qwen_session_open(session_id, 1, &writer) != 0) {
        return fail("could not create session files");
    }

    uint64_t capacity = atomic_load_explicit(&writer.metadata->history_capacity,
                                             memory_order_acquire);
    if (capacity != QWEN_SESSION_INITIAL_HISTORY_CAPACITY ||
        atomic_load_explicit(&writer.metadata->status, memory_order_acquire) !=
            QWEN_SESSION_READY ||
        qwen_session_owner_role(atomic_load_explicit(&writer.metadata->owner,
                                                     memory_order_acquire)) !=
            QWEN_SESSION_OWNER_NONE) {
        return fail("new session metadata was not initialized");
    }
    QwenSessionModelInfo model_info;
    if (qwen_session_get_model_info(&writer, &model_info) != 0 ||
        strcmp(model_info.model, QWEN_SESSION_MODEL) != 0 || model_info.precision[0]) {
        return fail("new session model or precision was not initialized");
    }
    if (qwen_session_record_precision(&writer, QWEN_SESSION_MODEL, "fp16") != 0 ||
        qwen_session_record_precision(&writer, "another-model", "q8_0") == 0 ||
        qwen_session_record_precision(&writer, QWEN_SESSION_MODEL, "") == 0 ||
        qwen_session_get_model_info(&writer, &model_info) != 0 ||
        strcmp(model_info.precision, "fp16") != 0) {
        return fail("precision update or model mismatch handling failed");
    }
    size_t metadata_size = writer.metadata_size;
    writer.metadata_size = SIZE_MAX;
    int failed_sync = qwen_session_record_precision(&writer, QWEN_SESSION_MODEL, "q8_0");
    writer.metadata_size = metadata_size;
    if (failed_sync == 0 || qwen_session_get_model_info(&writer, &model_info) != 0 ||
        strcmp(model_info.precision, "fp16") != 0) {
        return fail("failed precision sync did not restore the previous precision");
    }
    if (qwen_session_record_precision(&writer, QWEN_SESSION_MODEL, "q8_0") != 0 ||
        qwen_session_get_model_info(&writer, &model_info) != 0 ||
        strcmp(model_info.precision, "q8_0") != 0) {
        return fail("same-model precision change failed");
    }

    writer.tokens[0] = 42;
    writer.tokens[1] = 99;
    atomic_store_explicit(&writer.metadata->start_offset, 0, memory_order_release);
    atomic_store_explicit(&writer.metadata->end_offset, 2, memory_order_release);

    QwenSession reader;
    if (qwen_session_open(session_id, 0, &reader) != 0) {
        return fail("could not reopen session files");
    }
    if (qwen_session_get_model_info(&reader, &model_info) != 0 ||
        strcmp(model_info.precision, "q8_0") != 0 ||
        reader.tokens[0] != 42 || reader.tokens[1] != 99 ||
        atomic_load_explicit(&reader.metadata->end_offset, memory_order_acquire) != 2) {
        return fail("mapped token history was not shared");
    }
    uint64_t backend_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, 1234);
    atomic_store_explicit(&writer.metadata->owner, backend_owner, memory_order_release);
    uint64_t observed_owner =
        atomic_load_explicit(&reader.metadata->owner, memory_order_acquire);
    if (qwen_session_owner_role(observed_owner) != QWEN_SESSION_OWNER_BACKEND ||
        qwen_session_owner_pid(observed_owner) != 1234) {
        return fail("owner metadata was not shared atomically");
    }
    atomic_store_explicit(&writer.metadata->owner,
                          qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0),
                          memory_order_release);
    qwen_session_close(&reader);
    if (qwen_session_sync(&writer) != 0) {
        return fail("could not synchronously persist session files");
    }

    if (ftruncate(writer.history_fd,
                  (off_t)(capacity + 64) * sizeof(uint32_t)) != 0) {
        return fail("could not extend history file");
    }
    qwen_session_close(&writer);

    QwenSession resized;
    if (qwen_session_open(session_id, 0, &resized) != 0) {
        return fail("could not reopen extended history");
    }
    if (atomic_load_explicit(&resized.metadata->history_capacity,
                             memory_order_acquire) != capacity + 64) {
        return fail("extended file capacity was not reflected in metadata");
    }
    atomic_store_explicit(&resized.metadata->start_offset, 1, memory_order_release);
    qwen_session_close(&resized);

    char metadata_path[4096];
    snprintf(metadata_path, sizeof(metadata_path),
             "%s/.moirae/session/%016llX/context.meta", home,
             (unsigned long long)session_id);
    FILE* legacy = fopen(metadata_path, "r+b");
    if (!legacy) return fail("could not open metadata to simulate version 2");
    uint32_t legacy_header[2] = {2, (uint32_t)offsetof(QwenSessionMetadata, backend_pid)};
    if (fseek(legacy, 8, SEEK_SET) != 0 ||
        fwrite(legacy_header, sizeof(legacy_header), 1, legacy) != 1 ||
        fflush(legacy) != 0 ||
        fclose(legacy) != 0) {
        return fail("could not simulate version 2 metadata");
    }
    char stale_socket[4096];
    snprintf(stale_socket, sizeof(stale_socket),
             "%s/.moirae/session/%016llX/backend.sock", home,
             (unsigned long long)session_id);
    FILE* socket_marker = fopen(stale_socket, "w");
    if (!socket_marker || fclose(socket_marker) != 0) {
        return fail("could not create stale socket marker");
    }
    QwenSession blocked;
    if (qwen_session_open(session_id, 0, &blocked) == 0) {
        qwen_session_close(&blocked);
        return fail("metadata was upgraded while a socket still existed");
    }
    if (unlink(stale_socket) != 0) return fail("could not remove socket marker");
    if (qwen_session_open(session_id, 0, &resized) != 0 ||
        resized.metadata->version != QWEN_SESSION_METADATA_VERSION ||
        atomic_load(&resized.metadata->start_offset) != 1 ||
        atomic_load(&resized.metadata->end_offset) != 2 ||
        qwen_session_get_model_info(&resized, &model_info) != 0 ||
        strcmp(model_info.model, QWEN_SESSION_MODEL) != 0 || model_info.precision[0] ||
        resized.tokens[0] != 42 || resized.tokens[1] != 99) {
        return fail("metadata upgrade did not preserve session history");
    }
    char stale_kv[QWEN_SESSION_KV_PATH_SIZE];
    snprintf(stale_kv, sizeof(stale_kv), "%s/stale-kv", home);
    FILE* stale_file = fopen(stale_kv, "w");
    if (!stale_file || fclose(stale_file) != 0) return fail("could not create stale KV file");
    if (qwen_session_claim_backend(session_id, &resized, 1234, "another-model") >= 0 ||
        qwen_session_require_model(&resized, "another-model") == 0) {
        return fail("mismatched model was accepted");
    }
    int backend_lock = qwen_session_claim_backend(session_id, &resized, 1234,
                                                   QWEN_SESSION_MODEL);
    if (backend_lock < 0 ||
        qwen_session_set_backend_info(&resized, 1234, stale_kv) != 0) {
        return fail("could not publish backend metadata");
    }
    int duplicate_lock = qwen_session_claim_backend(session_id, &resized, 5678,
                                                     QWEN_SESSION_MODEL);
    if (duplicate_lock >= 0) {
        close(duplicate_lock);
        return fail("second backend acquired the same session");
    }
    QwenSessionBackendInfo backend_info;
    if (qwen_session_get_backend_info(session_id, &resized, &backend_info) != 0 ||
        !backend_info.running || backend_info.pid != 1234 ||
        strcmp(backend_info.kv_path, stale_kv) != 0) {
        return fail("running backend was not reported");
    }
    qwen_session_close(&resized);
    legacy = fopen(metadata_path, "r+b");
    uint32_t v3_header[2] = {3, (uint32_t)offsetof(QwenSessionMetadata, model)};
    if (!legacy || fseek(legacy, 8, SEEK_SET) != 0 ||
        fwrite(v3_header, sizeof(v3_header), 1, legacy) != 1 ||
        fflush(legacy) != 0 || fclose(legacy) != 0) {
        return fail("could not simulate interrupted version 3 upgrade");
    }
    if (qwen_session_open(session_id, 0, &blocked) == 0) {
        qwen_session_close(&blocked);
        return fail("metadata was upgraded while backend lock was held");
    }
    close(backend_lock);
    if (qwen_session_open(session_id, 0, &resized) != 0 ||
        resized.metadata->version != QWEN_SESSION_METADATA_VERSION ||
        atomic_load(&resized.metadata->start_offset) != 1 ||
        atomic_load(&resized.metadata->end_offset) != 2 ||
        resized.tokens[0] != 42 || resized.tokens[1] != 99 ||
        qwen_session_get_model_info(&resized, &model_info) != 0 ||
        strcmp(model_info.model, QWEN_SESSION_MODEL) != 0 || model_info.precision[0]) {
        return fail("version 3 upgrade did not preserve history and initialize model");
    }
    if (qwen_session_get_backend_info(session_id, &resized, &backend_info) != 0 ||
        backend_info.running || backend_info.pid != 1234 ||
        strcmp(backend_info.kv_path, stale_kv) != 0) {
        return fail("stale backend metadata was not detected");
    }
    int blocked_lock = qwen_session_claim_backend(session_id, &resized, 5678,
                                                   QWEN_SESSION_MODEL);
    if (blocked_lock >= 0) {
        close(blocked_lock);
        return fail("backend overwrote a remaining stale cache");
    }
    if (unlink(stale_kv) != 0) return fail("could not remove stale KV file");
    backend_lock = qwen_session_claim_backend(session_id, &resized, 5678,
                                               QWEN_SESSION_MODEL);
    if (backend_lock < 0 ||
        qwen_session_set_backend_info(&resized, 0, "") != 0) {
        return fail("could not clear backend metadata");
    }
    close(backend_lock);
    qwen_session_close(&resized);

    for (uint32_t version = 2; version <= 3; ++version) {
        size_t old_size = version == 2 ? offsetof(QwenSessionMetadata, backend_pid)
                                       : offsetof(QwenSessionMetadata, model);
        legacy = fopen(metadata_path, "r+b");
        uint32_t header[2] = {version, (uint32_t)old_size};
        if (!legacy || fseek(legacy, 8, SEEK_SET) != 0 ||
            fwrite(header, sizeof(header), 1, legacy) != 1 || fflush(legacy) != 0 ||
            ftruncate(fileno(legacy), old_size) != 0 || fclose(legacy) != 0 ||
            qwen_session_open(session_id, 0, &resized) != 0 ||
            qwen_session_get_model_info(&resized, &model_info) != 0 ||
            strcmp(model_info.model, QWEN_SESSION_MODEL) != 0 || model_info.precision[0] ||
            atomic_load(&resized.metadata->start_offset) != 1 ||
            atomic_load(&resized.metadata->end_offset) != 2 ||
            resized.tokens[0] != 42 || resized.tokens[1] != 99) {
            return fail("legacy metadata upgrade failed");
        }
        qwen_session_close(&resized);
    }

    uint64_t generated_id;
    uint64_t second_generated_id;
    QwenSession generated;
    QwenSession second_generated;
    if (qwen_session_create_unique(&generated_id, &generated) != 0) {
        return fail("could not create a unique session");
    }
    char output_socket_path[4096];
    char expected_output_socket_path[4096];
    snprintf(expected_output_socket_path, sizeof(expected_output_socket_path),
             "%s/.moirae/session/%016llX/output.sock", home,
             (unsigned long long)generated_id);
    if (qwen_session_output_socket_path(generated_id, output_socket_path,
                                        sizeof(output_socket_path)) != 0 ||
        strcmp(output_socket_path, expected_output_socket_path) != 0) {
        return fail("session output socket path was not generated correctly");
    }
    if (qwen_session_create_unique(&second_generated_id, &second_generated) != 0) {
        return fail("could not create a second unique session");
    }
    if (generated_id == 0 || generated_id == session_id ||
        generated_id == second_generated_id ||
        second_generated_id == session_id ||
        atomic_load_explicit(&generated.metadata->history_capacity,
                             memory_order_acquire) !=
            QWEN_SESSION_INITIAL_HISTORY_CAPACITY ||
        atomic_load_explicit(&generated.metadata->end_offset,
                             memory_order_acquire) != 0 ||
        atomic_load_explicit(&generated.metadata->owner,
                             memory_order_acquire) !=
            qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0)) {
        return fail("unique session files were not initialized");
    }
    qwen_session_close(&generated);
    qwen_session_close(&second_generated);

    QwenSessionBackendLink first_link, second_link, collision;
    if (qwen_session_create_backend_link(generated_id, 1234, "fp16", &first_link) != 0 ||
        qwen_session_create_backend_link(second_generated_id, 5678, "q4_k_m", &second_link) != 0) {
        return fail("could not create backend PID links");
    }
    char expected_session[4096];
    snprintf(expected_session, sizeof(expected_session), "%s/.moirae/session/%016llX",
             home, (unsigned long long)generated_id);
    struct stat expected_stat, link_stat;
    if (stat(expected_session, &expected_stat) != 0 ||
        stat(first_link.path, &link_stat) != 0 ||
        expected_stat.st_dev != link_stat.st_dev || expected_stat.st_ino != link_stat.st_ino) {
        return fail("backend PID link points to the wrong session");
    }
    if (qwen_session_create_backend_link(second_generated_id, 1234, "fp16", &collision) == 0) {
        return fail("existing backend PID link was overwritten");
    }
    char moved_link[4096];
    snprintf(moved_link, sizeof(moved_link), "%s/moved-link", home);
    if (rename(first_link.path, moved_link) != 0 ||
        symlink(expected_session, first_link.path) != 0) {
        return fail("could not simulate backend PID link replacement");
    }
    if (qwen_session_remove_backend_link(&first_link) == 0 ||
        lstat(first_link.path, &link_stat) != 0 || !S_ISLNK(link_stat.st_mode)) {
        return fail("replacement backend PID link was removed");
    }
    if (unlink(first_link.path) != 0 || unlink(moved_link) != 0 ||
        qwen_session_remove_backend_link(&second_link) != 0) {
        return fail("could not remove test PID links");
    }

    if (remove_session_files(home, session_id) != 0 ||
        remove_session_files(home, generated_id) != 0 ||
        remove_session_files(home, second_generated_id) != 0) {
        return fail("could not remove test session files");
    }

    char sessions_dir[4096];
    char moirae_dir[4096];
    snprintf(sessions_dir, sizeof(sessions_dir), "%s/.moirae/session", home);
    snprintf(moirae_dir, sizeof(moirae_dir), "%s/.moirae", home);
    char fp16_dir[4096], q4_dir[4096], model_dir[4096], family_dir[4096];
    snprintf(fp16_dir, sizeof(fp16_dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY
             "/" MOIRAE_SESSION_LINK_SIZE "/fp16", home);
    snprintf(q4_dir, sizeof(q4_dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY
             "/" MOIRAE_SESSION_LINK_SIZE "/q4_k_m", home);
    snprintf(model_dir, sizeof(model_dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY
             "/" MOIRAE_SESSION_LINK_SIZE, home);
    snprintf(family_dir, sizeof(family_dir), "%s/.moirae/session/" MOIRAE_SESSION_LINK_FAMILY,
             home);
    if (rmdir(fp16_dir) != 0 || rmdir(q4_dir) != 0 ||
        rmdir(model_dir) != 0 || rmdir(family_dir) != 0) {
        return fail("could not remove PID link directories");
    }
    if (rmdir(sessions_dir) != 0 || rmdir(moirae_dir) != 0 || rmdir(home) != 0) {
        return fail("could not remove temporary directories");
    }

    puts("test_qwen_session: passed");
    return 0;
}
