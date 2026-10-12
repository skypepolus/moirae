#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include "shm_ipc_protocol.h"

// External declarations from shared utilities
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);

int main() {
    // 1. Map Zero-Copy SHM Ring Buffers
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    SHMTokenSlot* output_ring = (SHMTokenSlot*)create_shared_memory("/moirae_output_ring", ring_buffer_size, NULL);

    if (!input_ring || !output_ring) {
        fprintf(stderr, "[Echo Backend] Failed to map SHM rings.\n");
        return 1;
    }

    // 2. Setup Primary UDS Datagram Server[cite: 1]
    int server_sock = setup_uds_server("/tmp/moirae_qwen.sock");
    if (server_sock < 0) {
        fprintf(stderr, "[Echo Backend] Failed to bind UDS socket.\n");
        return 1;
    }

    printf("[Echo Backend] Active. Listening for POD control frames on /tmp/moirae_qwen.sock...\n");

    // 3. Main Execution Loop
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server_sock, &frame) <= 0) continue;

        if (frame.cmd == UDS_CMD_SUBMIT_PROMPT) {
            printf("[Echo Backend] Received prompt: %u tokens for session %u\n", frame.token_count, frame.session_id);

            // Establish transient datagram connection to the Output Frontend
            int out_sock = connect_uds("/tmp/moirae_qwen_out.sock");
            if (out_sock < 0) {
                fprintf(stderr, "[Echo Backend] Warning: Output frontend not listening on /tmp/moirae_qwen_out.sock\n");
                continue;
            }

            // Simulate autoregressive linear generation (Echo Mode)
            for (uint32_t i = 0; i < frame.token_count; i++) {
                // Read from Input SHM and write to Output SHM[cite: 1]
                output_ring[i].session_id = input_ring[i].session_id;
                output_ring[i].seq_index = input_ring[i].seq_index;
                output_ring[i].token_id = input_ring[i].token_id;

                // Fire UDS Control Signal to Output Frontend[cite: 1]
                UDSControlFrame out_frame;
                out_frame.cmd = UDS_CMD_ECHO_TOKEN;
                out_frame.session_id = output_ring[i].session_id;
                out_frame.token_count = 1;
                out_frame.shm_offset = i; 

                send_control_frame(out_sock, &out_frame);
                
                // Throttle to ~15 tokens/sec to simulate hardware MSL execution timing
                usleep(66000); 
            }
            close(out_sock);
            printf("[Echo Backend] Sequence generation complete.\n");
        }
    }

    close(server_sock);
    return 0;
}
