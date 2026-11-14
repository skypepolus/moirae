#include "qwen_session.h"

#include <stdio.h>
#include <string.h>

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Create a unique Qwen session and print its 16-digit hexadecimal ID.");
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [--help]\n", argv[0]);
        return 2;
    }

    uint64_t session_id;
    QwenSession session;
    if (qwen_session_create_unique(&session_id, &session) != 0) return 1;
    qwen_session_close(&session);

    if (printf("%016llX\n", (unsigned long long)session_id) < 0 ||
        fflush(stdout) == EOF) {
        fprintf(stderr, "[Session] Failed to print session ID.\n");
        return 1;
    }
    return 0;
}
