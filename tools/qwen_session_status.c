#include "qwen_session.h"

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char** argv) {
    uint64_t session_id;
    if (argc != 3 || strcmp(argv[1], "--session-id") != 0 ||
        qwen_session_parse_id(argv[2], &session_id) != 0) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits>\n", argv[0]);
        return 2;
    }

    QwenSession session;
    if (qwen_session_open(session_id, 0, &session) != 0) return 1;
    QwenSessionBackendInfo info;
    int result = qwen_session_get_backend_info(session_id, &session, &info);
    QwenSessionModelInfo model_info;
    if (result == 0) result = qwen_session_get_model_info(&session, &model_info);
    uint64_t start = atomic_load(&session.metadata->start_offset);
    uint64_t end = atomic_load(&session.metadata->end_offset);
    uint64_t capacity = atomic_load(&session.metadata->history_capacity);
    uint32_t epoch = atomic_load(&session.metadata->history_epoch);
    qwen_session_close(&session);
    if (result != 0) return 1;

    printf("Backend: %s\n", info.running ? "running" : "stopped");
    printf("Model: %s\n", model_info.model);
    printf("Precision: %s\n", model_info.precision[0] ? model_info.precision : "(unset)");
    printf("History: %llu tokens of %llu, reset %u time(s)\n",
           (unsigned long long)(end - start), (unsigned long long)capacity, epoch);
    if (info.pid) printf("PID: %u%s\n", info.pid, info.running ? "" : " (stale)");
    if (info.kv_path[0]) {
        printf("KV cache: %s%s\n", info.kv_path, info.running ? "" : " (stale)");
    }
    return 0;
}
