#include "ananke_rwkv_tokenizer.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

void *map_readonly_aot_file(const char *filepath, size_t *out_size);
int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);

int main(int argc, char **argv) {
    const char *session_text = NULL;
    const char *tokenizer_path = NULL;
    const char *direct_prompt = NULL;
    int raw = 0;
    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--session-id") == 0 && ++index < argc)
            session_text = argv[index];
        else if (strcmp(argv[index], "--tokenizer") == 0 && ++index < argc)
            tokenizer_path = argv[index];
        else if (strcmp(argv[index], "--raw") == 0)
            raw = 1;
        else if (!direct_prompt)
            direct_prompt = argv[index];
        else {
            fprintf(stderr, "[RWKV7] Unknown input frontend argument.\n");
            return 1;
        }
    }
    if (!session_text || !tokenizer_path) {
        fprintf(stderr,
                "Usage: %s --session-id <id> --tokenizer <aot> [prompt] [--raw]\n",
                argv[0]);
        return 1;
    }
    uint64_t session_id;
    if (qwen_session_parse_id(session_text, &session_id) != 0) return 1;
    size_t tokenizer_size;
    void *tokenizer = map_readonly_aot_file(tokenizer_path, &tokenizer_size);
    if (!tokenizer) return 1;
    uint32_t tokens[QWEN_SESSION_CONTEXT_LIMIT];
    char prompt[ANANKE_RWKV_MAX_TEXT];
    int length = 0;
    if (direct_prompt && !raw) {
        length = snprintf(
            prompt, sizeof(prompt), "User: %s\n\nAssistant: <think></think",
            direct_prompt
        );
    } else {
        unsigned char frame;
        if (fread(&frame, 1, 1, stdin) != 1 || frame != 0x02) return 1;
        uint8_t state = 0;
        int input;
        while ((input = fgetc(stdin)) != EOF && input != 0x03) {
            if (input == 0x1d || input == 0x1e || input == 0x1f) {
                state = (uint8_t)input;
                continue;
            }
            if (input == 0x1a) {
                state = 0;
                continue;
            }
            if ((state == 0x1e || state == 0x1d) &&
                length + 1 < (int)sizeof(prompt)) {
                prompt[length++] = (char)input;
            } else if (state == 0x1f && input == '\\' ) {
                int prefix = fgetc(stdin);
                int high = fgetc(stdin);
                int low = fgetc(stdin);
                const char hex_high =
                    high >= '0' && high <= '9' ? high - '0' :
                    high >= 'a' && high <= 'f' ? high - 'a' + 10 :
                    high >= 'A' && high <= 'F' ? high - 'A' + 10 : -1;
                const char hex_low =
                    low >= '0' && low <= '9' ? low - '0' :
                    low >= 'a' && low <= 'f' ? low - 'a' + 10 :
                    low >= 'A' && low <= 'F' ? low - 'A' + 10 : -1;
                if (prefix != 'x' || hex_high < 0 || hex_low < 0 ||
                    length + 1 >= (int)sizeof(prompt)) return 1;
                prompt[length++] = (char)((hex_high << 4) | hex_low);
            }
        }
        if (input != 0x03) return 1;
    }
    if (length < 0 || (size_t)length >= sizeof(prompt)) return 1;
    int count = ananke_rwkv_tokenize(
        tokenizer, tokenizer_size, prompt, length,
        tokens, QWEN_SESSION_CONTEXT_LIMIT
    );
    if (count <= 0) return 1;
    QwenSession session;
    if (qwen_session_open(session_id, 1, &session) != 0) return 1;
    if (qwen_session_require_model(&session, QWEN_SESSION_MODEL) != 0)
        return 1;
    uint64_t owner = qwen_session_owner_value(
        QWEN_SESSION_OWNER_INPUT, (uint32_t)getpid()
    );
    uint64_t expected = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    if (!atomic_compare_exchange_strong(
            &session.metadata->owner, &expected, owner
        )) return 1;
    uint64_t end = atomic_load(&session.metadata->end_offset);
    uint64_t start = end;
    uint64_t capacity = atomic_load(&session.metadata->history_capacity);
    uint64_t prefix = end == 0 ? 1 : 0;
    if (prefix + (uint64_t)count > capacity - end) return 1;
    if (prefix) session.tokens[end++] = 0;
    for (int index = 0; index < count; ++index)
        session.tokens[end++] = tokens[index];
    atomic_store(&session.metadata->end_offset, end);
    atomic_store(&session.metadata->status, QWEN_SESSION_PROMPT_READY);
    char socket[4096];
    if (qwen_session_backend_socket_path(
            session_id, socket, sizeof(socket)
        ) != 0) return 1;
    int descriptor = connect_uds(socket);
    UDSControlFrame frame = {
        .cmd = UDS_CMD_SUBMIT_PROMPT,
        .session_id = session_id,
        .token_count = (uint32_t)(end - start),
        .history_offset = start
    };
    int result = descriptor >= 0 &&
        send_control_frame(descriptor, &frame) == (int)sizeof(frame) ? 0 : 1;
    if (descriptor >= 0) close(descriptor);
    qwen_session_sync(&session);
    qwen_session_close(&session);
    munmap(tokenizer, tokenizer_size);
    if (result == 0) {
        putchar(0x06);
        fflush(stdout);
    } else {
        putchar(0x18);
        fflush(stdout);
    }
    return result;
}
