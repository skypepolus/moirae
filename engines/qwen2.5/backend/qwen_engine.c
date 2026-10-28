#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"

// External declarations from shared utilities
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

typedef struct {
    void* attn_norm;
    void* wq;
    void* wk;
    void* wv;
    void* wo;
    void* mlp_norm;
    void* w_gate;
    void* w_up;
    void* w_down;
} QwenLayerWeights;

int main(void) {
    // 1. Initialize Metal Compute Device
    if (metal_init() < 0) {
        fprintf(stderr, "[Backend] Failed to initialize Metal device.\n");
        return 1;
    }

    // 2. Build Compute Pipelines (Compiled once outside the inference loop)
    printf("[Backend] Compiling Metal Shaders (AIR -> Apple Silicon Machine Code)...\n");
    if (metal_build_pipelines("build/qwen2.5/qwen_kernels.metallib") < 0) {
        fprintf(stderr, "[Backend] Failed to initialize Metal compute pipelines.\n");
        return 1;
    }
    printf("[Backend] Loaded and compiled all Metal compute pipelines.\n");

    // 3. Map AOT Weights File
    const char* home_dir = getenv("HOME");
    if (!home_dir) {
        fprintf(stderr, "[Backend] Fatal: HOME environment variable not set.\n");
        return 1;
    }

    char weights_path[512];
    snprintf(weights_path, sizeof(weights_path),
             "%s/Models/compiled/moirae/Qwen2.5-Coder-32B-Instruct/qwen_weights_aot.bin",
             home_dir);

    size_t weights_size = 0;
    void* weights_map = map_readonly_aot_file(weights_path, &weights_size);
    if (!weights_map) {
        fprintf(stderr, "[Backend] Failed to mmap AOT weights.\n");
        return 1;
    }

	void* mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);[cite: 1]
    if (!mtl_weights_buffer) return 1;[cite: 1]

    // 3. Map AOT Tensor Offsets into Model Struct
    QwenModelWeights model_weights;
    if (map_qwen_weights(weights_map, weights_size, &model_weights) < 0) {
        fprintf(stderr, "[Backend] Failed to parse model weight topology.\n");
        return 1;
    }

    // Verify first and last layer alignment
    printf("[Backend] Layer 0  Attn Q Offset: 0x%llx (Aligned: %s)\n",
           model_weights.layers[0].wq.offset,
           (model_weights.layers[0].wq.offset % 16384 == 0) ? "YES" : "NO");
    printf("[Backend] Layer 63 FFN Down Offset: 0x%llx (Aligned: %s)\n",
           model_weights.layers[63].w_down.offset,
           (model_weights.layers[63].w_down.offset % 16384 == 0) ? "YES" : "NO");

    void* mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!mtl_weights_buffer) {
        fprintf(stderr, "[Backend] Failed to bind weights Metal buffer.\n");
        return 1;
    }

    // 4. Map POSIX SHM IPC Rings & Monolithic KV Cache Pool
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring  = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    SHMTokenSlot* output_ring = (SHMTokenSlot*)create_shared_memory("/moirae_output_ring", ring_buffer_size, NULL);
    if (!input_ring || !output_ring) {
        fprintf(stderr, "[Backend] Failed to map SHM ring buffers.\n");
        return 1;
    }

    // Monolithic Linear KV Cache: 64 layers * 8 heads * 128 dim * 2 bytes * 32768 tokens * 2 (K and V)
    size_t kv_pool_size = 32768ULL * 131072ULL; // 4.29 GB
    void* shm_kv_ptr = create_shared_memory("/moirae_kv_pool", kv_pool_size, NULL);
    if (!shm_kv_ptr) {
        fprintf(stderr, "[Backend] Failed to map SHM KV Cache.\n");
        return 1;
    }

    void* kv_metal_buffer = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_size);
    if (!kv_metal_buffer) {
        fprintf(stderr, "[Backend] Failed to bind KV Metal buffer.\n");
        return 1;
    }
    printf("[Backend] Bound %.2f GB Monolithic KV cache to Metal.\n", (double)kv_pool_size / (1024 * 1024 * 1024));

    // 5. Allocate Dynamic Activation Buffers in Metal Device Memory
    void* hidden_state = metal_allocate_buffer(5120 * sizeof(uint16_t));
    void* norm_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
    void* q_buf        = metal_allocate_buffer(5120 * sizeof(uint16_t));  // 40 * 128
    void* k_buf        = metal_allocate_buffer(1024 * sizeof(uint16_t));  // 8 * 128
    void* v_buf        = metal_allocate_buffer(1024 * sizeof(uint16_t));  // 8 * 128
    void* attn_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
    void* proj_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
    void* gate_buf     = metal_allocate_buffer(27648 * sizeof(uint16_t));
    void* up_buf       = metal_allocate_buffer(27648 * sizeof(uint16_t));
    void* mlp_inter    = metal_allocate_buffer(27648 * sizeof(uint16_t));
    void* down_buf     = metal_allocate_buffer(5120 * sizeof(uint16_t));
    void* logits       = metal_allocate_buffer(152064 * sizeof(uint16_t));
    void* out_token_id = metal_allocate_buffer(sizeof(uint32_t));

    // Tensor weight pointers mapped into AOT mapped binary (placeholders for live tensor resolution)
    QwenLayerWeights layers[64];
    memset(layers, 0, sizeof(layers));
    void* final_norm_weight = mtl_weights_buffer;
    void* lm_head_weight    = mtl_weights_buffer;

    // 6. MRU Session Tracking State
    uint32_t active_session_id = 0xFFFFFFFF;
    uint32_t current_seq_len = 0;

    // 7. Setup UDS Server
    int server_sock = setup_uds_server("/tmp/moirae_qwen.sock");
    if (server_sock < 0) {
        fprintf(stderr, "[Backend] Failed to bind UDS server socket.\n");
        return 1;
    }
    printf("[Backend] Active. Listening for POD control frames on /tmp/moirae_qwen.sock...\n");

    // 8. Main Execution Loop
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server_sock, &frame) <= 0) continue;

		if (frame.cmd == UDS_CMD_SUBMIT_PROMPT) {
            int out_sock = connect_uds("/tmp/moirae_qwen_out.sock");
            if (out_sock < 0) continue;

            uint32_t prompt_tokens = frame.token_count;

            // =====================================================================
            // 1. SESSION TRACKING & PRE-FILL PREPARATION
            // =====================================================================
            uint32_t prefill_start_idx = 0;

            if (frame.session_id != active_session_id) {
                // Context Switch: Wipe sequence index to slot 0
                printf("[Backend] Context Switch: Session %u -> %u. Wiping sequence.\n", 
                       active_session_id, frame.session_id);
                active_session_id = frame.session_id;
                current_seq_len = 0; 
                prefill_start_idx = 0;
            } else {
                // Continuous Session: Skip pre-filling already cached tokens
                printf("[Backend] Continuous Session %u. Reusing existing context (Length: %u).\n", 
                       active_session_id, current_seq_len);
                prefill_start_idx = current_seq_len;
            }

            // =====================================================================
            // 2. PRE-FILL CODE BLOCK (Batched / Parallel Prompt Ingestion)
            // =====================================================================
            // Ingest all prompt tokens to write their K and V representations into 
            // the monolithic SHM KV pool up to prompt_tokens.
            
            for (uint32_t p = prefill_start_idx; p < prompt_tokens; p++) {
                uint32_t prompt_token_id = input_ring[p].token_id;

                // 2a. Embedding Lookup -> hidden_state
                // (metal_dispatch_embed(hidden_state, prompt_token_id, embedding_weights))

                for (uint32_t l = 0; l < 64; l++) {
                    // Pre-Attention RMSNorm
                    metal_dispatch_rmsnorm(norm_out, hidden_state, layers[l].attn_norm, 1e-6f, 5120);

                    // Q, K, V Projections
					metal_dispatch_gemv_offset(q_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wq.offset, 5120, 5120);
					metal_dispatch_gemv_offset(k_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wk.offset, 5120, 1024);
					metal_dispatch_gemv_offset(v_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wv.offset, 5120, 1024);

                    // RoPE on Q and K
                    metal_dispatch_rope(q_buf, k_buf, current_seq_len, 40, 8, 1000000.0f);

                    // WRITE TO MONOLITHIC KV CACHE POOL
                    // Appends K and V into kv_metal_buffer at [l, current_seq_len]
                    // (metal_dispatch_kv_append(kv_metal_buffer, k_buf, v_buf, l, current_seq_len))

                    // Attention + Output Projection
                    metal_dispatch_linear_gqa(attn_out, q_buf, kv_metal_buffer, l, current_seq_len + 1, 32768);
                    metal_dispatch_gemv(proj_out, attn_out, layers[l].wo, 5120, 5120);
                    metal_dispatch_residual_add(hidden_state, proj_out, 5120);

                    // MLP Block (SwiGLU)
                    metal_dispatch_rmsnorm(norm_out, hidden_state, layers[l].mlp_norm, 1e-6f, 5120);
                    metal_dispatch_gemv(gate_buf, norm_out, layers[l].w_gate, 5120, 27648);
                    metal_dispatch_gemv(up_buf,   norm_out, layers[l].w_up,   5120, 27648);
                    metal_dispatch_swiglu(mlp_inter, gate_buf, up_buf, 27648);
                    metal_dispatch_gemv(down_buf, mlp_inter, layers[l].w_down, 27648, 5120);
                    metal_dispatch_residual_add(hidden_state, down_buf, 5120);
                }

                current_seq_len++;
            }

            // Sample the very first generated token from the last prompt position
            metal_dispatch_rmsnorm(norm_out, hidden_state, final_norm_weight, 1e-6f, 5120);
            metal_dispatch_gemv(logits, norm_out, lm_head_weight, 5120, 152064);
            metal_dispatch_argmax(out_token_id, logits, 152064);
            metal_commit_and_wait();

            uint32_t next_token = *(uint32_t*)out_token_id;

            // =====================================================================
            // 3. DECODE CODE BLOCK (Autoregressive Single-Token Loop)
            // =====================================================================
            // Generates subsequent tokens one by one (M = 1) until an EOS token
            // is hit or max_tokens is reached.
            
            const uint32_t EOS_TOKEN_ID = 151643; // Qwen 2.5 <|endoftext|>
            uint32_t generated_tokens = 0;
            const uint32_t MAX_GEN_TOKENS = 512;

            while (next_token != EOS_TOKEN_ID && generated_tokens < MAX_GEN_TOKENS) {
                // Stream the generated token out via SHM Output Ring & UDS
                output_ring[generated_tokens].session_id = active_session_id;
                output_ring[generated_tokens].seq_index  = current_seq_len;
                output_ring[generated_tokens].token_id   = next_token;

                UDSControlFrame out_frame = {
                    .cmd         = UDS_CMD_ECHO_TOKEN,
                    .session_id  = active_session_id,
                    .token_count = 1,
                    .shm_offset  = generated_tokens
                };
                send_control_frame(out_sock, &out_frame); // Streams token instantly[cite: 1]

                // --- Single-Token Forward Pass (M = 1) ---
                // 3a. Embed `next_token` -> hidden_state

                // 3b. Run 64 Transformer Layers
                for (uint32_t l = 0; l < 64; l++) {
                    metal_dispatch_rmsnorm(norm_out, hidden_state, layers[l].attn_norm, 1e-6f, 5120);

					metal_dispatch_gemv_offset(q_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wq.offset, 5120, 5120);
					metal_dispatch_gemv_offset(k_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wk.offset, 5120, 1024);
					metal_dispatch_gemv_offset(v_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wv.offset, 5120, 1024);

                    metal_dispatch_rope(q_buf, k_buf, current_seq_len, 40, 8, 1000000.0f);

                    // Append current single token K & V to KV cache pool
                    // metal_dispatch_kv_append(kv_metal_buffer, k_buf, v_buf, l, current_seq_len);

                    // Attention attends over all accumulated context tokens
                    metal_dispatch_linear_gqa(attn_out, q_buf, kv_metal_buffer, l, current_seq_len + 1, 32768);
                    metal_dispatch_gemv(proj_out, attn_out, layers[l].wo, 5120, 5120);
                    metal_dispatch_residual_add(hidden_state, proj_out, 5120);

                    // SwiGLU MLP Block
                    metal_dispatch_rmsnorm(norm_out, hidden_state, layers[l].mlp_norm, 1e-6f, 5120);
                    metal_dispatch_gemv(gate_buf, norm_out, layers[l].w_gate, 5120, 27648);
                    metal_dispatch_gemv(up_buf,   norm_out, layers[l].w_up,   5120, 27648);
                    metal_dispatch_swiglu(mlp_inter, gate_buf, up_buf, 27648);
                    metal_dispatch_gemv(down_buf, mlp_inter, layers[l].w_down, 27648, 5120);
                    metal_dispatch_residual_add(hidden_state, down_buf, 5120);
                }

                // 3c. Final LM Head Projection & Argmax
                metal_dispatch_rmsnorm(norm_out, hidden_state, final_norm_weight, 1e-6f, 5120);
                metal_dispatch_gemv(logits, norm_out, lm_head_weight, 5120, 152064);
                metal_dispatch_argmax(out_token_id, logits, 152064);

                metal_commit_and_wait();

                // Advance state for next iteration
                next_token = *(uint32_t*)out_token_id;
                current_seq_len++;
                generated_tokens++;
            }

            close(out_sock);
            printf("[Backend] Generation complete (%u tokens generated).\n", generated_tokens);
        }
    }

    close(server_sock);
    return 0;
}
