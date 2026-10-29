#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"
#include "qwen_weights.h"
#include <sys/time.h>

static double get_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}


// External declarations from shared utilities
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

typedef struct {
    uint16_t d;      // FP16 scale
    int8_t   qs[32]; // 32 quantized weights
} Q8_0Block;

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp  = (h & 0x7C00) >> 10;
    uint32_t mant = (h & 0x03FF) << 13;
    if (exp == 0x1F) {
        exp = 0xFF;
    } else if (exp > 0) {
        exp += (127 - 15);
    }
    uint32_t f = sign | (exp << 23) | mant;
    float result;
    memcpy(&result, &f, sizeof(float));
    return result;
}

static void embed_token(uint16_t* dst, const void* weights_map, const TensorRef* embd_ref, uint32_t token_id) {
    const uint8_t* base = (const uint8_t*)weights_map + embd_ref->offset;

    if (embd_ref->ggml_type == 8) { // GGML_TYPE_Q8_0
        const uint32_t blocks_per_row = 5120 / 32; // 160 blocks
        const size_t row_bytes = blocks_per_row * sizeof(Q8_0Block); // 5440 bytes
        const Q8_0Block* row = (const Q8_0Block*)(base + (uint64_t)token_id * row_bytes);

        for (uint32_t b = 0; b < blocks_per_row; b++) {
            float scale = fp16_to_fp32(row[b].d);
            for (uint32_t j = 0; j < 32; j++) {
                float val = (float)row[b].qs[j] * scale;
                uint32_t f;
                memcpy(&f, &val, sizeof(float));
                uint32_t sign = (f >> 16) & 0x8000;
                int32_t exp = ((f >> 23) & 0xFF) - 127 + 15;
                uint32_t mant = (f >> 13) & 0x03FF;
                if (exp <= 0) {
                    dst[b * 32 + j] = 0;
                } else if (exp >= 31) {
                    dst[b * 32 + j] = sign | 0x7C00;
                } else {
                    dst[b * 32 + j] = (uint16_t)(sign | (exp << 10) | mant);
                }
            }
        }
    } else if (embd_ref->ggml_type == 1) { // GGML_TYPE_F16
        const uint16_t* row = (const uint16_t*)(base + (uint64_t)token_id * 5120 * sizeof(uint16_t));
        memcpy(dst, row, 5120 * sizeof(uint16_t));
    }
}

int main(void) {
    // 1. Initialize Metal Compute Device
    if (metal_init() < 0) {
        fprintf(stderr, "[Backend] Failed to initialize Metal device.\n");
        return 1;
    }

    // 2. Build Compute Pipelines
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

    void* mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!mtl_weights_buffer) {
        fprintf(stderr, "[Backend] Failed to bind weights Metal buffer.\n");
        return 1;
    }

    // Map AOT Tensor Offsets into Model Struct
    QwenModelWeights model_weights;
    if (map_qwen_weights(weights_map, weights_size, &model_weights) < 0) {
        fprintf(stderr, "[Backend] Failed to parse model weight topology.\n");
        return 1;
    }

    printf("[Backend] Layer 0  Attn Q Offset: 0x%llx (Aligned: %s)\n",
           model_weights.layers[0].wq.offset,
           (model_weights.layers[0].wq.offset % 16384 == 0) ? "YES" : "NO");
    printf("[Backend] Layer 63 FFN Down Offset: 0x%llx (Aligned: %s)\n",
           model_weights.layers[63].w_down.offset,
           (model_weights.layers[63].w_down.offset % 16384 == 0) ? "YES" : "NO");

    // 4. Map POSIX SHM IPC Rings & Monolithic KV Cache Pool
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring  = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    SHMTokenSlot* output_ring = (SHMTokenSlot*)create_shared_memory("/moirae_output_ring", ring_buffer_size, NULL);
    if (!input_ring || !output_ring) {
        fprintf(stderr, "[Backend] Failed to map SHM ring buffers.\n");
        return 1;
    }

    // Monolithic Linear KV Cache: 64 layers * 8 heads * 128 dim * 2 bytes * 32768 tokens * 2 (K and V) = 8.59 GB
    size_t kv_pool_size = 32768ULL * 131072ULL * 2ULL;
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

            printf("[Backend] Received %u prompt tokens: ", prompt_tokens);
            for (uint32_t i = 0; i < prompt_tokens; i++) {
                printf("%u ", input_ring[frame.shm_offset + i].token_id);
            }
            printf("\n");

            if (frame.session_id != active_session_id) {
                printf("[Backend] Context Switch: Session %u -> %u. Wiping sequence.\n", 
                       active_session_id, frame.session_id);
                active_session_id = frame.session_id;
                current_seq_len = 0; 
            } else {
                printf("[Backend] Continuous Session %u. Reusing existing context (Length: %u).\n", 
                       active_session_id, current_seq_len);
            }

            // =====================================================================
            // PRE-FILL PHASE
            // =====================================================================
            for (uint32_t i = 0; i < prompt_tokens; i++) {
                uint32_t prompt_token_id = input_ring[frame.shm_offset + i].token_id;

                embed_token((uint16_t*)metal_buffer_contents(hidden_state), weights_map, &model_weights.token_embd, prompt_token_id);

                for (uint32_t l = 0; l < 64; l++) {
                    metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.layers[l].attn_norm.offset, 1e-6f, 5120);

                    // Q Projection & Optional Bias
                    metal_dispatch_gemv_offset(q_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wq.offset, 5120, 5120);
                    if (model_weights.layers[l].bq.size_bytes > 0) {
                        metal_dispatch_bias_add(q_buf, mtl_weights_buffer, model_weights.layers[l].bq.offset, 5120, model_weights.layers[l].bq.ggml_type);
                    }

                    // K Projection & Optional Bias
                    metal_dispatch_gemv_offset(k_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wk.offset, 5120, 1024);
                    if (model_weights.layers[l].bk.size_bytes > 0) {
                        metal_dispatch_bias_add(k_buf, mtl_weights_buffer, model_weights.layers[l].bk.offset, 1024, model_weights.layers[l].bk.ggml_type);
                    }

                    // V Projection & Optional Bias
                    metal_dispatch_gemv_offset(v_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wv.offset, 5120, 1024);
                    if (model_weights.layers[l].bv.size_bytes > 0) {
                        metal_dispatch_bias_add(v_buf, mtl_weights_buffer, model_weights.layers[l].bv.offset, 1024, model_weights.layers[l].bv.ggml_type);
                    }

                    metal_dispatch_rope(q_buf, k_buf, current_seq_len, 40, 8, 1000000.0f);

                    metal_dispatch_kv_append(kv_metal_buffer, k_buf, v_buf, l, current_seq_len, 32768, 8);

                    metal_dispatch_linear_gqa(attn_out, q_buf, kv_metal_buffer, l, current_seq_len + 1, 32768);
                    metal_dispatch_gemv_offset(proj_out, attn_out, mtl_weights_buffer, model_weights.layers[l].wo.offset, 5120, 5120);
                    metal_dispatch_residual_add(hidden_state, proj_out, 5120);

                    metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.layers[l].mlp_norm.offset, 1e-6f, 5120);
                    metal_dispatch_gemv_offset(gate_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].w_gate.offset, 5120, 27648);
                    metal_dispatch_gemv_offset(up_buf,   norm_out, mtl_weights_buffer, model_weights.layers[l].w_up.offset,   5120, 27648);
                    metal_dispatch_swiglu(mlp_inter, gate_buf, up_buf, 27648);
                    metal_dispatch_gemv_offset(down_buf, mlp_inter, mtl_weights_buffer, model_weights.layers[l].w_down.offset, 27648, 5120);
                    metal_dispatch_residual_add(hidden_state, down_buf, 5120);
                }

                // If this is the last prompt token, compute logits and sample token 0
                if (i == prompt_tokens - 1) {
                    metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.output_norm.offset, 1e-6f, 5120);
                    metal_dispatch_gemv_offset(logits, norm_out, mtl_weights_buffer, model_weights.lm_head.offset, 5120, 152064);
                    metal_dispatch_argmax(out_token_id, logits, 152064);
                }

                metal_commit_and_wait();
                current_seq_len++;
            }

            uint32_t next_token = *(uint32_t*)metal_buffer_contents(out_token_id);

            // =====================================================================
            // AUTOREGRESSIVE DECODE PHASE (M = 1)
            // =====================================================================
            const uint32_t EOS_ENDOFTEXT = 151643;
            const uint32_t EOS_IM_END    = 151645;
            uint32_t generated_tokens = 0;
            const uint32_t MAX_GEN_TOKENS = 512;

			// Inside the execution block before while (next_token != ...):
			double decode_start = get_time_sec();

            while (next_token != EOS_ENDOFTEXT && next_token != EOS_IM_END && generated_tokens < MAX_GEN_TOKENS) {
                output_ring[generated_tokens].session_id = active_session_id;
                output_ring[generated_tokens].seq_index  = current_seq_len;
                output_ring[generated_tokens].token_id   = next_token;

                UDSControlFrame out_frame = {
                    .cmd         = UDS_CMD_ECHO_TOKEN,
                    .session_id  = active_session_id,
                    .token_count = 1,
                    .shm_offset  = generated_tokens
                };
                send_control_frame(out_sock, &out_frame);

                embed_token((uint16_t*)metal_buffer_contents(hidden_state), weights_map, &model_weights.token_embd, next_token);

                for (uint32_t l = 0; l < 64; l++) {
                    metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.layers[l].attn_norm.offset, 1e-6f, 5120);

                    metal_dispatch_gemv_offset(q_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wq.offset, 5120, 5120);
                    if (model_weights.layers[l].bq.size_bytes > 0) {
                        metal_dispatch_bias_add(q_buf, mtl_weights_buffer, model_weights.layers[l].bq.offset, 5120, model_weights.layers[l].bq.ggml_type);
                    }

                    metal_dispatch_gemv_offset(k_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wk.offset, 5120, 1024);
                    if (model_weights.layers[l].bk.size_bytes > 0) {
                        metal_dispatch_bias_add(k_buf, mtl_weights_buffer, model_weights.layers[l].bk.offset, 1024, model_weights.layers[l].bk.ggml_type);
                    }

                    metal_dispatch_gemv_offset(v_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].wv.offset, 5120, 1024);
                    if (model_weights.layers[l].bv.size_bytes > 0) {
                        metal_dispatch_bias_add(v_buf, mtl_weights_buffer, model_weights.layers[l].bv.offset, 1024, model_weights.layers[l].bv.ggml_type);
                    }

                    metal_dispatch_rope(q_buf, k_buf, current_seq_len, 40, 8, 1000000.0f);

                    metal_dispatch_kv_append(kv_metal_buffer, k_buf, v_buf, l, current_seq_len, 32768, 8);

                    metal_dispatch_linear_gqa(attn_out, q_buf, kv_metal_buffer, l, current_seq_len + 1, 32768);
                    metal_dispatch_gemv_offset(proj_out, attn_out, mtl_weights_buffer, model_weights.layers[l].wo.offset, 5120, 5120);
                    metal_dispatch_residual_add(hidden_state, proj_out, 5120);

                    metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.layers[l].mlp_norm.offset, 1e-6f, 5120);
                    metal_dispatch_gemv_offset(gate_buf, norm_out, mtl_weights_buffer, model_weights.layers[l].w_gate.offset, 5120, 27648);
                    metal_dispatch_gemv_offset(up_buf,   norm_out, mtl_weights_buffer, model_weights.layers[l].w_up.offset,   5120, 27648);
                    metal_dispatch_swiglu(mlp_inter, gate_buf, up_buf, 27648);
                    metal_dispatch_gemv_offset(down_buf, mlp_inter, mtl_weights_buffer, model_weights.layers[l].w_down.offset, 27648, 5120);
                    metal_dispatch_residual_add(hidden_state, down_buf, 5120);
                }

                metal_dispatch_rmsnorm(norm_out, hidden_state, mtl_weights_buffer, model_weights.output_norm.offset, 1e-6f, 5120);
                metal_dispatch_gemv_offset(logits, norm_out, mtl_weights_buffer, model_weights.lm_head.offset, 5120, 152064);
                metal_dispatch_argmax(out_token_id, logits, 152064);

                metal_commit_and_wait();

                next_token = *(uint32_t*)metal_buffer_contents(out_token_id);
                current_seq_len++;
                generated_tokens++;
            }

			// After while loop finishes:
			double decode_end = get_time_sec();
			double elapsed = decode_end - decode_start;
			double tok_per_sec = (generated_tokens > 0) ? (generated_tokens / elapsed) : 0.0;
			double bw_gb_s = tok_per_sec * 32.43; // GB/s read from DRAM per second

            close(out_sock);

			printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | ~%.1f GB/s DRAM BW)\n",
				   generated_tokens, elapsed, tok_per_sec, bw_gb_s);
        }
    }

    close(server_sock);
    return 0;
}
