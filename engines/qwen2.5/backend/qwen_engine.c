#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h> // Add this line
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"

// External declarations from shared utilities
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

int main() {
    // 1. Initialize Metal Compute Device
    if (metal_init() < 0) {
        return 1;
    }

	// 2. Map 34.8 GB AOT Weights File (Zero Host Allocation)
    const char* home_dir = getenv("HOME");
    if (!home_dir) {
        fprintf(stderr, "[Echo Backend] Fatal: HOME environment variable not set.\n");
        return 1;
    }

    char weights_path[512];
    snprintf(weights_path, sizeof(weights_path), 
             "%s/Models/compiled/moirae/Qwen2.5-Coder-32B-Instruct/qwen_weights_aot.bin", 
             home_dir);

    size_t weights_size = 0;
    void* weights_map = map_readonly_aot_file(weights_path, &weights_size);
    
    if (!weights_map) {
        fprintf(stderr, "[Echo Backend] Failed to mmap AOT weights.\n");
        return 1;
    }

    // --- NEW: Parse AOTW Header and Metadata ---
    AOTWeightHeader* weight_header = (AOTWeightHeader*)weights_map;
    
    // Verify Magic Bytes
    if (strncmp(weight_header->magic, "AOTW", 4) != 0) {
        fprintf(stderr, "[Echo Backend] Invalid AOT weights format: Magic 'AOTW' not found.\n");
        return 1;
    }

    printf("[Echo Backend] Mapped %.2f GB AOT Weights (Version %u, %u tensors)\n", 
           (double)weight_header->total_size / (1024*1024*1024), 
           weight_header->version, 
           weight_header->num_tensors);

    // Get pointer to the start of the tensor metadata array
    AOTTensorEntry* tensor_metadata = (AOTTensorEntry*)((uint8_t*)weights_map + sizeof(AOTWeightHeader));

    // Optional: Print the first tensor to verify correct pointer arithmetic
    if (weight_header->num_tensors > 0) {
        printf("[Echo Backend] First Tensor: %s (Type: %u, Offset: 0x%llx)\n", 
               tensor_metadata[0].name, 
               tensor_metadata[0].ggml_type, 
               tensor_metadata[0].offset);
    }
    // -------------------------------------------

    // 3. Bind to Metal GPU Buffer (Zero-Copy)[cite: 1]
    void* mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!mtl_weights_buffer) {
        fprintf(stderr, "[Echo Backend] Failed to bind Metal buffer.\n");
        return 1;
    }
    printf("[Echo Backend] Successfully bound weights to unified GPU memory.\n");

    // 4. Map Zero-Copy SHM Ring Buffers[cite: 1]
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    SHMTokenSlot* output_ring = (SHMTokenSlot*)create_shared_memory("/moirae_output_ring", ring_buffer_size, NULL);

    if (!input_ring || !output_ring) {
        fprintf(stderr, "[Echo Backend] Failed to map SHM rings.\n");
        return 1;
    }

	// --- Phase 3: Monolithic Linear KV Allocator ---
    // Qwen 2.5 32B Geometry: 64 layers, 8 KV heads, 128 head dim, FP16 (2 bytes per element)
    // 64 * 8 * 128 * 2 = 131,072 bytes per token for K and V.
    // For a max sequence of 32,768 tokens: ~4.29 GB
    size_t kv_pool_size = 32768ULL * 131072ULL; 
    void* shm_kv_ptr = create_shared_memory("/moirae_kv_pool", kv_pool_size, NULL);
    
    if (!shm_kv_ptr) {
        fprintf(stderr, "[Echo Backend] Failed to map SHM KV Cache.\n");
        return 1;
    }
    printf("[Echo Backend] Mapped %.2f GB POSIX SHM KV Cache.\n", (double)kv_pool_size / (1024*1024*1024));

    // Zero-Copy Binding on Apple Silicon UMA
    void* kv_metal_buffer = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_size);
    if (!kv_metal_buffer) {
        fprintf(stderr, "[Echo Backend] Failed to bind KV Metal buffer.\n");
        return 1;
    }
    printf("[Echo Backend] Successfully bound KV cache to unified GPU memory.\n");

    // --- Phase 3: MRU (Size 1) Session Tracking State ---
    uint32_t active_session_id = 0xFFFFFFFF; // Invalid/Empty initial session
    uint32_t current_seq_len = 0;

    // 5. Setup Primary UDS Datagram Server[cite: 1]
    int server_sock = setup_uds_server("/tmp/moirae_qwen.sock");
    if (server_sock < 0) {
        fprintf(stderr, "[Echo Backend] Failed to bind UDS socket.\n");
        return 1;
    }

    printf("[Echo Backend] Active. Listening for POD control frames on /tmp/moirae_qwen.sock...\n");

    // 6. Main Execution Loop
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server_sock, &frame) <= 0) continue;

        if (frame.cmd == UDS_CMD_SUBMIT_PROMPT) {
            printf("[Echo Backend] Received prompt: %u tokens for session %u\n", frame.token_count, frame.session_id);

			// Phase 3: Session-Aware Linear Execution
            if (frame.session_id != active_session_id) {
                printf("[Echo Backend] Context Switch: Session %u -> %u. Wiping logical sequence index.\n", 
                       active_session_id, frame.session_id);
                active_session_id = frame.session_id;
                current_seq_len = 0; // O(1) Logical Wipe
            } else {
                printf("[Echo Backend] Continuous Interaction: Session %u. Bypassing pre-fill for existing context (Length: %u).\n", 
                       active_session_id, current_seq_len);
            }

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

				// Track KV sequence progression
                current_seq_len++;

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
