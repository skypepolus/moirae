#ifndef MOIRAE_PREFILL_PROGRESS_H
#define MOIRAE_PREFILL_PROGRESS_H

#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#include "shm_ipc_protocol.h"

int connect_uds(const char *socket_path);
int send_control_frame(int sock, const UDSControlFrame *frame);

typedef struct {
    const char *output_path;
    uint64_t session_id;
    uint32_t command, total, reported;
    uint32_t first, count, layers;
    int announced;
    double next;
} PrefillProgress;

static inline double moirae_monotonic_seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

static inline PrefillProgress prefill_begin(
    const char *path, const UDSControlFrame *prompt, uint32_t total, uint32_t layers) {
    return (PrefillProgress){
        .output_path = path, .session_id = prompt->session_id, .total = total,
        .command = total > prompt->token_count ? UDS_CMD_ECHO_PROGRESS : UDS_CMD_ECHO_PREFILL,
        .layers = layers, .next = moirae_monotonic_seconds() + 1.0
    };
}

/* Call only after the work completed. Short prompts need no lone 100% frame. */
static inline int prefill_report(PrefillProgress *p, uint32_t current) {
    if (!p->total || !p->output_path || (p->announced && current <= p->reported)) return 0;
    if (current == p->total) {
        if (!p->announced) return 0;
    } else if (current) {
        double now = moirae_monotonic_seconds();
        if (now < p->next) return 0;
        p->next += 1 + (uint32_t)(now - p->next);
    }
    UDSControlFrame frame = {
        .cmd = p->command, .session_id = p->session_id,
        .token_count = current, .history_offset = p->total
    };
    int output = connect_uds(p->output_path);
    if (output < 0) return -1;
    int sent = send_control_frame(output, &frame);
    close(output);
    if (sent != (int)sizeof frame) {
        fprintf(stderr, "[Backend] Cannot send prefill progress.\n");
        return -1;
    }
    p->reported = current;
    p->announced = 1;
    return 0;
}

/* Token-equivalents of completed layers in the current batch. */
static inline int prefill_layer(void *context, uint32_t layers) {
    PrefillProgress *p = context;
    uint32_t current = p->first + (uint64_t)p->count * layers / p->layers;
    return current > p->reported ? prefill_report(p, current) : 0;
}

#endif
