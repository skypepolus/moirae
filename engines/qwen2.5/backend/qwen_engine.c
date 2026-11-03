#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"
#include "qwen_weights.h"
#include <sys/time.h>
#include <stdalign.h>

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
    void* hidden_state;
    void* norm_out;
    void* q_buf;
    void* k_buf;
    void* v_buf;
    void* attn_out;
    void* proj_out;
    void* gate_buf;
    void* up_buf;
    void* mlp_inter;
    void* down_buf;
    void* mtl_weights_buffer;
    void* kv_metal_buffer;
    const QwenModelWeights* model_weights;
} QwenForwardState;

static void forward_transformer_layers(QwenForwardState* s, uint32_t current_seq_len) {
    // 0. Initial Pre-Attention RMSNorm for Layer 0 on fresh token embedding
    metal_dispatch_rmsnorm(s->norm_out, s->hidden_state, s->mtl_weights_buffer,
                           s->model_weights->layers[0].attn_norm.offset, 1e-6f, 5120);
    metal_barrier();

    for (uint32_t l = 0; l < 64; l++) {
        const QwenLayerWeights* lw = &s->model_weights->layers[l];

        // 1. Concurrently dispatch Q, K, V projections (all read norm_out)
        metal_dispatch_gemv_offset(s->q_buf, s->norm_out, s->mtl_weights_buffer, lw->wq.offset, 5120, 5120,
                                   lw->bq.offset, lw->bq.size_bytes > 0 ? 1 : 0);
        metal_dispatch_gemv_offset(s->k_buf, s->norm_out, s->mtl_weights_buffer, lw->wk.offset, 5120, 1024,
                                   lw->bk.offset, lw->bk.size_bytes > 0 ? 1 : 0);
        metal_dispatch_gemv_offset(s->v_buf, s->norm_out, s->mtl_weights_buffer, lw->wv.offset, 5120, 1024,
                                   lw->bv.offset, lw->bv.size_bytes > 0 ? 1 : 0);

        metal_barrier();

        metal_dispatch_rope(s->q_buf, s->k_buf, current_seq_len, 40, 8, 1000000.0f);
        metal_dispatch_kv_append(s->kv_metal_buffer, s->k_buf, s->v_buf, l, current_seq_len, 32768, 8);

        metal_barrier();

        // 2. Attention and Out Projection
        metal_dispatch_linear_gqa(s->attn_out, s->q_buf, s->kv_metal_buffer, l, current_seq_len + 1, 32768);
        metal_barrier();

        metal_dispatch_gemv_offset(s->proj_out, s->attn_out, s->mtl_weights_buffer, lw->wo.offset, 5120, 5120, 0, 0);
        metal_barrier();

        // 3. Fused Residual Addition + MLP RMSNorm
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->proj_out, s->mtl_weights_buffer,
                                              lw->mlp_norm.offset, 1e-6f, 5120);
        metal_barrier();

        // 4. Concurrently dispatch Gate and Up projections (both read norm_out)
        metal_dispatch_gemv_offset(s->gate_buf, s->norm_out, s->mtl_weights_buffer, lw->w_gate.offset, 5120, 27648, 0, 0);
        metal_dispatch_gemv_offset(s->up_buf,   s->norm_out, s->mtl_weights_buffer, lw->w_up.offset,   5120, 27648, 0, 0);

        metal_barrier();

        metal_dispatch_swiglu(s->mlp_inter, s->gate_buf, s->up_buf, 27648);
        metal_barrier();

        metal_dispatch_gemv_offset(s->down_buf, s->mlp_inter, s->mtl_weights_buffer, lw->w_down.offset, 27648, 5120, 0, 0);
        metal_barrier();

        // 5. Fused Residual Addition + Next Layer RMSNorm (or Final Output Norm on Layer 63)
        uint64_t next_norm_offset = (l + 1 < 64) ? s->model_weights->layers[l + 1].attn_norm.offset
                                                 : s->model_weights->output_norm.offset;
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->down_buf, s->mtl_weights_buffer,
                                              next_norm_offset, 1e-6f, 5120);
        metal_barrier();
    }
}

static uint32_t sample_next_token(QwenForwardState* s, void* logits, void* out_token_id) {
    // s->norm_out was already normalized with output_norm at the end of Layer 63
    metal_dispatch_gemv_offset(logits, s->norm_out, s->mtl_weights_buffer,
                               s->model_weights->lm_head.offset, 5120, 152064, 0, 0);
    metal_dispatch_argmax(out_token_id, logits, 152064);

    metal_commit_and_wait();

    return *(uint32_t*)metal_buffer_contents(out_token_id);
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

	struct {
		void* mtl_weights_buffer;
	} fstate_base = { .mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size) };
    if (!fstate_base.mtl_weights_buffer) {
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

    void* shm_kv_metal_buf = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_size);
    if (!shm_kv_metal_buf) {
        fprintf(stderr, "[Backend] Failed to bind KV Metal buffer.\n");
        return 1;
    }
    printf("[Backend] Bound %.2f GB Monolithic KV cache to Metal.\n", (double)kv_pool_size / (1024 * 1024 * 1024));
#if 0
    // 5. Allocate Dynamic Activation Buffers in Metal Device Memory
	alignas(16384) static uint16_t static_hidden_state[5120];
    fstate.hidden_state = metal_static_buffer(static_hidden_state, sizeof(static_hidden_state));
	alignas(16384) static uint16_t static_norm_out[5120];
    fstate.norm_out = metal_static_buffer(static_norm_out, sizeof(static_norm_out));
	alignas(16384) static uint16_t static_q_buf[5120];
    fstate.q_buf = metal_static_buffer(static_q_buf, sizeof(static_q_buf)); // 40 * 128
	alignas(16384) static uint16_t static_k_buf[1024];
    fstate.k_buf = metal_static_buffer(static_k_buf, sizeof(static_k_buf)); // 8 * 128
	alignas(16384) static uint16_t static_v_buf[1024];
    fstate.v_buf = metal_static_buffer(static_v_buf, sizeof(static_v_buf)); // 8 * 128
	alignas(16384) static uint16_t static_attn_out[5120];
    fstate.attn_out = metal_static_buffer(static_attn_out, sizeof(static_attn_out));
	alignas(16384) static uint16_t static_proj_out[5120];
    fstate.proj_out = metal_static_buffer(static_proj_out, sizeof(static_proj_out));
	alignas(16384) static uint16_t static_gate_buf[27648];
    fstate.gate_buf = metal_static_buffer(static_gate_buf, sizeof(static_gate_buf));
	alignas(16384) static uint16_t static_up_buf[27648];
    fstate.up_buf = metal_static_buffer(static_up_buf, sizeof(static_up_buf));
	alignas(16384) static uint16_t static_mlp_inter[27648];
    fstate.mlp_inter = metal_static_buffer(static_mlp_inter, sizeof(static_mlp_inter));
	alignas(16384) static uint16_t static_down_buf[5120];
    fstate.down_buf = metal_static_buffer(static_down_buf, sizeof(static_down_buf));
	alignas(16384) static uint16_t static_logits[152064];
    void* logits = metal_static_buffer(static_logits, sizeof(static_logits));
	alignas(16384) static uint32_t static_out_token_id[1];
    void* out_token_id = metal_static_buffer(static_out_token_id, sizeof(static_out_token_id));
#else
// 5. Allocate Dynamic Activation Buffers in Metal Device Memory (Ping-Pong Slots 0 and 1)
    QwenForwardState fstate[2];
    void* logits[2];
    void* out_token_id[2];

    for (int s = 0; s < 2; s++) {
        fstate[s].hidden_state = metal_allocate_buffer(5120 * sizeof(uint16_t));
        fstate[s].norm_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
        fstate[s].q_buf        = metal_allocate_buffer(5120 * sizeof(uint16_t));
        fstate[s].k_buf        = metal_allocate_buffer(1024 * sizeof(uint16_t));
        fstate[s].v_buf        = metal_allocate_buffer(1024 * sizeof(uint16_t));
        fstate[s].attn_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
        fstate[s].proj_out     = metal_allocate_buffer(5120 * sizeof(uint16_t));
        fstate[s].gate_buf     = metal_allocate_buffer(27648 * sizeof(uint16_t));
        fstate[s].up_buf       = metal_allocate_buffer(27648 * sizeof(uint16_t));
        fstate[s].mlp_inter    = metal_allocate_buffer(27648 * sizeof(uint16_t));
        fstate[s].down_buf     = metal_allocate_buffer(5120 * sizeof(uint16_t));
        
        fstate[s].mtl_weights_buffer = fstate_base.mtl_weights_buffer;
        fstate[s].kv_metal_buffer    = shm_kv_metal_buf;
        fstate[s].model_weights      = &model_weights;

        logits[s]       = metal_allocate_buffer(152064 * sizeof(uint16_t));
        out_token_id[s] = metal_allocate_buffer(sizeof(uint32_t));
    }
#endif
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
				metal_reset_pipeline_events();
            } else {
                printf("[Backend] Continuous Session %u. Reusing existing context (Length: %u).\n", 
                       active_session_id, current_seq_len);
            }

            // =====================================================================
            // PRE-FILL PHASE
            // =====================================================================
#if 0
            uint32_t next_token = 0;

            for (uint32_t i = 0; i < prompt_tokens; i++) {
                uint32_t prompt_token_id = input_ring[frame.shm_offset + i].token_id;

				// Write prompt token to out_token_id in unified memory
                *(uint32_t*)metal_buffer_contents(out_token_id) = prompt_token_id;

				// GPU Embedding Lookup & Dequantization directly from out_token_id
				metal_dispatch_embed(fstate.hidden_state, fstate.mtl_weights_buffer,
									model_weights.token_embd.offset, out_token_id, 5120,
									model_weights.token_embd.ggml_type);
				metal_barrier();

				forward_transformer_layers(&fstate, current_seq_len);

                // If this is the last prompt token, compute logits and sample token 0
				if (i == prompt_tokens - 1) {
                    // Sample first output token from the last prompt position
                    next_token = sample_next_token(&fstate, logits, out_token_id);
                } else {
                    metal_commit_and_wait();
                }
                current_seq_len++;
            }
#else
			uint32_t next_token = 0;

			for (uint32_t i = 0; i < prompt_tokens; i++) {
				uint32_t prompt_token_id = input_ring[frame.shm_offset + i].token_id;
				*(uint32_t*)metal_buffer_contents(out_token_id[0]) = prompt_token_id;

				metal_dispatch_embed(fstate[0].hidden_state, fstate[0].mtl_weights_buffer,
									 model_weights.token_embd.offset, out_token_id[0], 5120,
									 model_weights.token_embd.ggml_type);
				metal_barrier();

				forward_transformer_layers(&fstate[0], current_seq_len);

				if (i == prompt_tokens - 1) {
					next_token = sample_next_token(&fstate[0], logits[0], out_token_id[0]);
				} else {
					metal_commit_and_wait();
				}
				current_seq_len++;
			}
#endif
#if 0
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

				// Embed next token directly from the out_token_id GPU buffer
				metal_dispatch_embed(fstate.hidden_state, fstate.mtl_weights_buffer,
									model_weights.token_embd.offset, out_token_id, 5120,
									model_weights.token_embd.ggml_type);
				metal_barrier();

				// Forward 64 layers
				forward_transformer_layers(&fstate, current_seq_len);

				// Predict subsequent token
                next_token = sample_next_token(&fstate, logits, out_token_id);

                current_seq_len++;
                generated_tokens++;
            }

			// After while loop finishes:
			double decode_end = get_time_sec();
			double elapsed = decode_end - decode_start;
			double tok_per_sec = (generated_tokens > 0) ? (generated_tokens / elapsed) : 0.0;
			double bw_gb_s = tok_per_sec * 32.43; // GB/s read from DRAM per second

			printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | ~%.1f GB/s DRAM BW)\n",
				   generated_tokens, elapsed, tok_per_sec, bw_gb_s);
#else
			// =====================================================================
			// AUTOREGRESSIVE DECODE PHASE (M = 1) - ASYNC PING-PONG PIPELINE
			// =====================================================================
			const uint32_t EOS_ENDOFTEXT = 151643;
			const uint32_t EOS_IM_END    = 151645;
			uint32_t generated_tokens = 0;
			const uint32_t MAX_GEN_TOKENS = 512;

			double decode_start = get_time_sec();

			// 1. Emit the prompt-sampled token (Token 0) if valid
			if (next_token != EOS_ENDOFTEXT && next_token != EOS_IM_END && generated_tokens < MAX_GEN_TOKENS) {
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
				generated_tokens++;
			}

			if (next_token != EOS_ENDOFTEXT && next_token != EOS_IM_END) {
				// 2. Prime the pipeline: Encode and commit Token 1 using slot 1 (consuming out_token_id[0])
				int curr_slot = 1;
				int prev_slot = 0;

				metal_dispatch_embed(fstate[curr_slot].hidden_state, fstate[curr_slot].mtl_weights_buffer,
									 model_weights.token_embd.offset, out_token_id[prev_slot], 5120,
									 model_weights.token_embd.ggml_type);
				metal_barrier();

				forward_transformer_layers(&fstate[curr_slot], current_seq_len);

				metal_dispatch_gemv_offset(logits[curr_slot], fstate[curr_slot].norm_out, fstate[curr_slot].mtl_weights_buffer,
										   model_weights.lm_head.offset, 5120, 152064, 0, 0);
				metal_dispatch_argmax(out_token_id[curr_slot], logits[curr_slot], 152064);

				// Commit Token 1 asynchronously; GPU execution starts immediately
				metal_commit(curr_slot);
				current_seq_len++;

				// 3. Steady-State Pipelining
				while (generated_tokens < MAX_GEN_TOKENS) {
					prev_slot = curr_slot;
					curr_slot = 1 - curr_slot;

					// Step A: CPU encodes Token K+1 while the GPU is executing Token K
					metal_dispatch_embed(fstate[curr_slot].hidden_state, fstate[curr_slot].mtl_weights_buffer,
										 model_weights.token_embd.offset, out_token_id[prev_slot], 5120,
										 model_weights.token_embd.ggml_type);
					metal_barrier();

					forward_transformer_layers(&fstate[curr_slot], current_seq_len);

					metal_dispatch_gemv_offset(logits[curr_slot], fstate[curr_slot].norm_out, fstate[curr_slot].mtl_weights_buffer,
											   model_weights.lm_head.offset, 5120, 152064, 0, 0);
					metal_dispatch_argmax(out_token_id[curr_slot], logits[curr_slot], 152064);

					// Step B: Submit Token K+1 to the GPU queue (ordered after Token K by MTLEvent)
					metal_commit(curr_slot);

					// Step C: Await Token K completion on the host
					metal_wait(prev_slot);

					// Token K is now complete on host, while GPU immediately transitions to Token K+1
					next_token = *(uint32_t*)metal_buffer_contents(out_token_id[prev_slot]);

					if (next_token == EOS_ENDOFTEXT || next_token == EOS_IM_END) {
						// Await speculative Token K+1 to finish GPU execution cleanly before exiting
						metal_wait(curr_slot);
						break;
					}

					// Step D: Transmit Token K over UDS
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

					current_seq_len++;
					generated_tokens++;
				}
			}

			double decode_end = get_time_sec();
			double elapsed = decode_end - decode_start;
			double tok_per_sec = (generated_tokens > 0) ? (generated_tokens / elapsed) : 0.0;
			double bw_gb_s = tok_per_sec * 32.43;

			printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | ~%.1f GB/s DRAM BW)\n",
				   generated_tokens, elapsed, tok_per_sec, bw_gb_s);
#endif
            close(out_sock);
        }
    }

    close(server_sock);
    return 0;
}
