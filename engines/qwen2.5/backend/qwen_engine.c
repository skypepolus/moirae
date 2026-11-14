#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"
#include "qwen_weights.h"
#include "qwen_precision.h"
#include <sys/time.h>
#include <stdalign.h>

static double get_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

#if defined(QWEN_Q4_K64_VALIDATION)
static int qwen_validation_dump(const char* suffix, const void* data, size_t size) {
    const char* prefix = getenv("MOIRAE_QWEN_VALIDATION_PREFIX");
    if (!prefix || !prefix[0]) return 0;

    char path[4096];
    int path_length = snprintf(path, sizeof(path), "%s.%s", prefix, suffix);
    if (path_length < 0 || (size_t)path_length >= sizeof(path)) {
        fprintf(stderr, "[Validation] Output path is too long.\n");
        return -1;
    }

    FILE* file = fopen(path, "wb");
    if (!file) {
        perror("[Validation] Failed to open output");
        return -1;
    }
    size_t written = fwrite(data, 1, size, file);
    int close_status = fclose(file);
    if (written != size || close_status != 0) {
        fprintf(stderr, "[Validation] Failed to write %s.\n", path);
        return -1;
    }
    return 0;
}
#endif

// External declarations from shared utilities
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);
void* map_readonly_aot_file(const char* filepath, size_t* out_size);

#define MAX_PREFILL_TOKENS 2048

typedef struct {
    // Single-token decode buffers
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

    // Batched pre-fill buffers (M <= MAX_PREFILL_TOKENS)
    void* prompt_ids_buf;
    void* batched_hidden;
    void* batched_norm;
    void* batched_q;
    void* batched_k;
    void* batched_v;
    void* batched_attn_out;
    void* batched_proj_out;
    void* batched_gate;
    void* batched_up;
    void* batched_mlp_inter;
    void* batched_down;

    void* mtl_weights_buffer;
    void* kv_metal_buffer;
    const QwenModelWeights* model_weights;
} QwenForwardState;

static void forward_transformer_layers_batched(QwenForwardState* s, uint32_t M, uint32_t start_seq_len) {
    // 0. Pre-Attention RMSNorm across all M prompt tokens
    metal_dispatch_rmsnorm_batched(s->batched_norm, s->batched_hidden, s->mtl_weights_buffer,
                                   s->model_weights->layers[0].attn_norm.offset, 1e-6f, 5120, M);

    for (uint32_t l = 0; l < 64; l++) {
        const QwenLayerWeights* lw = &s->model_weights->layers[l];

        // 1. Q, K, V Projections: read batched_norm concurrently into separate buffers
        metal_dispatch_gemm_batched(s->batched_q, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wq.offset, M, 5120, 5120,
                                    lw->bq.offset, lw->bq.size_bytes > 0, lw->wq.ggml_type);
#if defined(QWEN_Q4_K64_VALIDATION)
        if (l == 0 && getenv("MOIRAE_QWEN_VALIDATION_PREFIX")) {
            metal_commit_and_wait();
            fprintf(stderr, "[Validation] Layer 0 Q weight type: %u\n", lw->wq.ggml_type);
            if (qwen_validation_dump(
                    "qproj",
                    metal_buffer_contents(s->batched_q),
                    (size_t)M * 5120 * sizeof(uint16_t)) != 0) {
                exit(1);
            }
        }
#endif
        metal_dispatch_gemm_batched(s->batched_k, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wk.offset, M, 1024, 5120,
                                    lw->bk.offset, lw->bk.size_bytes > 0, lw->wk.ggml_type);
        metal_dispatch_gemm_batched(s->batched_v, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wv.offset, M, 1024, 5120,
                                    lw->bv.offset, lw->bv.size_bytes > 0, lw->wv.ggml_type);

        // 2. RoPE & KV Cache Appending: operates in-place on Q/K and appends to KV pool
        metal_dispatch_rope_batched(s->batched_q, s->batched_k, start_seq_len, 40, 8, 1000000.0f, M);
        metal_dispatch_kv_append_batched(s->kv_metal_buffer, s->batched_k, s->batched_v,
                                         l, start_seq_len, 32768, 8, M);

        // 3. Batched Causal Attention: reads Q and KV pool, writes batched_attn_out
        metal_dispatch_causal_gqa_batched(s->batched_attn_out, s->batched_q, s->kv_metal_buffer,
                                          l, start_seq_len, 32768, M);

        // 4. Output Projection: M x 5120 -> M x 5120
        metal_dispatch_gemm_batched(s->batched_proj_out, s->batched_attn_out, s->mtl_weights_buffer,
                                    lw->wo.offset, M, 5120, 5120, 0, 0, lw->wo.ggml_type);

        // 5. Fused Residual Addition + MLP RMSNorm: updates batched_hidden and writes batched_norm
        metal_dispatch_fused_residual_rmsnorm_batched(s->batched_hidden, s->batched_norm, s->batched_proj_out,
                                                      s->mtl_weights_buffer, lw->mlp_norm.offset, 1e-6f, 5120, M);

        // 6. MLP Gate & Up Projections: read batched_norm concurrently
        metal_dispatch_gemm_batched(s->batched_gate, s->batched_norm, s->mtl_weights_buffer,
                                    lw->w_gate.offset, M, 27648, 5120, 0, 0, lw->w_gate.ggml_type);
        metal_dispatch_gemm_batched(s->batched_up, s->batched_norm, s->mtl_weights_buffer,
                                    lw->w_up.offset, M, 27648, 5120, 0, 0, lw->w_up.ggml_type);

        // 7. SwiGLU activation: elementwise merge into batched_mlp_inter
        metal_dispatch_swiglu(s->batched_mlp_inter, s->batched_gate, s->batched_up, M * 27648);

        // 8. MLP Down Projection: M x 27648 -> M x 5120
        metal_dispatch_gemm_batched(s->batched_down, s->batched_mlp_inter, s->mtl_weights_buffer,
                                    lw->w_down.offset, M, 5120, 27648, 0, 0, lw->w_down.ggml_type);

        // 9. Fused Residual Addition + Next Layer RMSNorm
        uint64_t next_norm_offset = (l + 1 < 64) ? s->model_weights->layers[l + 1].attn_norm.offset
                                                 : s->model_weights->output_norm.offset;
        metal_dispatch_fused_residual_rmsnorm_batched(s->batched_hidden, s->batched_norm, s->batched_down,
                                                      s->mtl_weights_buffer, next_norm_offset, 1e-6f, 5120, M);
    }

    // Single pipeline synchronization before logits projection
    metal_barrier();
}

static void forward_transformer_layers(QwenForwardState* s, uint32_t current_seq_len) {
    metal_dispatch_rmsnorm(s->norm_out, s->hidden_state, s->mtl_weights_buffer,
                           s->model_weights->layers[0].attn_norm.offset, 1e-6f, 5120);
    metal_barrier();

    for (uint32_t l = 0; l < 64; l++) {
        const QwenLayerWeights* lw = &s->model_weights->layers[l];

        // 1. Q, K, V projections use the precision provider linked into this backend.
        metal_dispatch_gemv_offset(s->q_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wq.offset, 5120, 5120,
                                   lw->bq.offset, lw->bq.size_bytes > 0 ? 1 : 0, lw->wq.ggml_type);
        metal_dispatch_gemv_offset(s->k_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wk.offset, 5120, 1024,
                                   lw->bk.offset, lw->bk.size_bytes > 0 ? 1 : 0, lw->wk.ggml_type);
        metal_dispatch_gemv_offset(s->v_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wv.offset, 5120, 1024,
                                   lw->bv.offset, lw->bv.size_bytes > 0 ? 1 : 0, lw->wv.ggml_type);
        metal_barrier();

        metal_dispatch_rope(s->q_buf, s->k_buf, current_seq_len, 40, 8, 1000000.0f);
        metal_dispatch_kv_append(s->kv_metal_buffer, s->k_buf, s->v_buf, l, current_seq_len, 32768, 8);
        metal_barrier();

        // 2. Attention and Out Projection
        metal_dispatch_linear_gqa(s->attn_out, s->q_buf, s->kv_metal_buffer, l, current_seq_len + 1, 32768);
        metal_barrier();

        metal_dispatch_gemv_offset(s->proj_out, s->attn_out, 0, s->mtl_weights_buffer, lw->wo.offset, 5120, 5120, 
                                   0, 0, lw->wo.ggml_type);
        metal_barrier();

        // 3. Fused Residual Addition + MLP RMSNorm
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->proj_out, s->mtl_weights_buffer,
                                              lw->mlp_norm.offset, 1e-6f, 5120);
        metal_barrier();

        // 4. MLP Gate and Up projections
        metal_dispatch_gemv_offset(s->gate_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->w_gate.offset, 5120, 27648, 
                                   0, 0, lw->w_gate.ggml_type);
        metal_dispatch_gemv_offset(s->up_buf,   s->norm_out, 0, s->mtl_weights_buffer, lw->w_up.offset,   5120, 27648, 
                                   0, 0, lw->w_up.ggml_type);
        metal_barrier();

        metal_dispatch_swiglu(s->mlp_inter, s->gate_buf, s->up_buf, 27648);
        metal_barrier();

        metal_dispatch_gemv_offset(s->down_buf, s->mlp_inter, 0, s->mtl_weights_buffer, lw->w_down.offset, 27648, 5120, 
                                   0, 0, lw->w_down.ggml_type);
        metal_barrier();

        // 5. Next layer or final RMSNorm
        uint64_t next_norm_offset = (l + 1 < 64) ? s->model_weights->layers[l + 1].attn_norm.offset
                                                 : s->model_weights->output_norm.offset;
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->down_buf, s->mtl_weights_buffer,
                                              next_norm_offset, 1e-6f, 5120);
        metal_barrier();
    }
}

static uint32_t sample_next_token(QwenForwardState* s, void* logits, void* out_token_id) {
    metal_dispatch_gemv_offset(logits, s->norm_out, 0, s->mtl_weights_buffer,
                               s->model_weights->lm_head.offset, 5120, 152064, 
                               0, 0, s->model_weights->lm_head.ggml_type);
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
    if (metal_build_pipelines(qwen_metallib_path) < 0) {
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

    char default_weights_path[4096];
    int weights_path_length = snprintf(default_weights_path, sizeof(default_weights_path),
                                       "%s/.moirae/bin/qwen2.5/32b/%s/qwen_weights_aot.bin",
                                       home_dir, qwen_weight_format);
    if (weights_path_length < 0 || (size_t)weights_path_length >= sizeof(default_weights_path)) {
        fprintf(stderr, "[Backend] Default AOT weights path is too long.\n");
        return 1;
    }
    const char* weights_path = getenv("MOIRAE_QWEN_WEIGHTS");
    if (!weights_path || !weights_path[0]) {
        weights_path = default_weights_path;
    }

    size_t weights_size = 0;
    void* weights_map = map_readonly_aot_file(weights_path, &weights_size);
    if (!weights_map) {
        fprintf(stderr, "[Backend] Failed to mmap AOT weights from %s.\n", weights_path);
        return 1;
    }
    printf("[Backend] Linked precision provider: %s\n", qwen_weight_format);

    QwenForwardState fstate;	
    fstate.mtl_weights_buffer = metal_bind_buffer_no_copy(weights_map, weights_size);
    if (!fstate.mtl_weights_buffer) {
        fprintf(stderr, "[Backend] Failed to bind weights Metal buffer.\n");
        return 1;
    }

    // Map AOT Tensor Offsets into Model Struct
    QwenModelWeights model_weights;
    if (map_qwen_weights(weights_map, weights_size, &model_weights) < 0) {
        fprintf(stderr, "[Backend] Failed to parse model weight topology.\n");
        return 1;
    }
	fstate.model_weights = &model_weights;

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

    fstate.kv_metal_buffer = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_size);
    if (!fstate.kv_metal_buffer) {
        fprintf(stderr, "[Backend] Failed to bind KV Metal buffer.\n");
        return 1;
    }
    printf("[Backend] Bound %.2f GB Monolithic KV cache to Metal.\n", (double)kv_pool_size / (1024 * 1024 * 1024));

	// 5. Allocate Dynamic Activation Buffers in Metal Device Memory
	fstate.hidden_state     = metal_allocate_buffer(5120 * sizeof(uint16_t));
	fstate.norm_out         = metal_allocate_buffer(5120 * sizeof(uint16_t));
	fstate.q_buf            = metal_allocate_buffer(5120 * sizeof(uint16_t));
	fstate.k_buf            = metal_allocate_buffer(1024 * sizeof(uint16_t));
	fstate.v_buf            = metal_allocate_buffer(1024 * sizeof(uint16_t));
	fstate.attn_out         = metal_allocate_buffer(5120 * sizeof(uint16_t));
	fstate.proj_out         = metal_allocate_buffer(5120 * sizeof(uint16_t));
	fstate.gate_buf         = metal_allocate_buffer(27648 * sizeof(uint16_t));
	fstate.up_buf           = metal_allocate_buffer(27648 * sizeof(uint16_t));
	fstate.mlp_inter        = metal_allocate_buffer(27648 * sizeof(uint16_t));
	fstate.down_buf         = metal_allocate_buffer(5120 * sizeof(uint16_t));
	void* logits            = metal_allocate_buffer(152064 * sizeof(uint16_t));
	void* out_token_id      = metal_allocate_buffer(sizeof(uint32_t));

	// Batched pre-fill buffers
	fstate.prompt_ids_buf   = metal_allocate_buffer(MAX_PREFILL_TOKENS * sizeof(uint32_t));
	fstate.batched_hidden   = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));
	fstate.batched_norm     = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));
	fstate.batched_q        = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));
	fstate.batched_k        = metal_allocate_buffer(MAX_PREFILL_TOKENS * 1024 * sizeof(uint16_t));
	fstate.batched_v        = metal_allocate_buffer(MAX_PREFILL_TOKENS * 1024 * sizeof(uint16_t));
	fstate.batched_attn_out = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));
	fstate.batched_proj_out = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));
	fstate.batched_gate     = metal_allocate_buffer(MAX_PREFILL_TOKENS * 27648 * sizeof(uint16_t));
	fstate.batched_up       = metal_allocate_buffer(MAX_PREFILL_TOKENS * 27648 * sizeof(uint16_t));
	fstate.batched_mlp_inter= metal_allocate_buffer(MAX_PREFILL_TOKENS * 27648 * sizeof(uint16_t));
	fstate.batched_down     = metal_allocate_buffer(MAX_PREFILL_TOKENS * 5120 * sizeof(uint16_t));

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
            // PRE-FILL PHASE (Batched M = prompt_tokens)
            // =====================================================================
            uint32_t next_token = 0;
			double prefill_start = get_time_sec();

            if (prompt_tokens == 1) {
                // Fast-path: single prompt token uses standard M = 1 GEMV
                uint32_t prompt_token_id = input_ring[frame.shm_offset].token_id;
                *(uint32_t*)metal_buffer_contents(out_token_id) = prompt_token_id;

                metal_dispatch_embed(fstate.hidden_state, fstate.mtl_weights_buffer,
                                    model_weights.token_embd.offset, out_token_id, 5120,
                                    model_weights.token_embd.ggml_type);
                metal_barrier();

                forward_transformer_layers(&fstate, current_seq_len);
                next_token = sample_next_token(&fstate, logits, out_token_id);
                current_seq_len++;
            } else {
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
                metal_enable_cpu_weight_pipeline(prompt_tokens);
#endif
                // 1. Copy batch token IDs to shared GPU staging memory
                uint32_t* prompt_ids_ptr = (uint32_t*)metal_buffer_contents(fstate.prompt_ids_buf);
                for (uint32_t i = 0; i < prompt_tokens; i++) {
                    prompt_ids_ptr[i] = input_ring[frame.shm_offset + i].token_id;
                }

                // 2. Parallel Embedding Lookup: M tokens x 5120 hidden dimension
                metal_dispatch_embed_batched(fstate.batched_hidden, fstate.mtl_weights_buffer,
                                            model_weights.token_embd.offset, fstate.prompt_ids_buf,
                                            prompt_tokens, 5120, model_weights.token_embd.ggml_type);
                metal_barrier();

                // 3. Batched 64-layer Transformer Forward Pass (loads weights only ONCE)
                forward_transformer_layers_batched(&fstate, prompt_tokens, current_seq_len);

				// Sample token 0 from the final prompt position (row M - 1)
				uint64_t final_norm_byte_offset = (uint64_t)(prompt_tokens - 1) * 5120 * sizeof(uint16_t);

				metal_dispatch_gemv_offset(logits, 
										   fstate.batched_norm, 
										   final_norm_byte_offset,
										   fstate.mtl_weights_buffer,
										   model_weights.lm_head.offset, 
										   5120, 
										   152064, 
										   0, 0, model_weights.lm_head.ggml_type);

                metal_dispatch_argmax(out_token_id, logits, 152064);
                metal_commit_and_wait();
#if defined(QWEN_Q4_K64_VALIDATION)
                if (qwen_validation_dump(
                        "logits",
                        metal_buffer_contents(logits),
                        152064 * sizeof(uint16_t)) != 0) {
                    return 1;
                }
#endif

                next_token = *(uint32_t*)metal_buffer_contents(out_token_id);
                current_seq_len += prompt_tokens;
            }

			double prefill_end = get_time_sec();
            double prefill_elapsed = prefill_end - prefill_start;
            double prefill_tok_per_sec = (prefill_elapsed > 0) ? (prompt_tokens / prefill_elapsed) : 0.0;
            double ttft_ms = prefill_elapsed * 1000.0;

            printf("[Backend] Pre-fill complete: %u tokens in %.3f s (%.2f tok/s | TTFT: %.2f ms)\n",
                   prompt_tokens, prefill_elapsed, prefill_tok_per_sec, ttft_ms);
            fflush(stdout);

            // =====================================================================
            // AUTOREGRESSIVE DECODE PHASE (M = 1)
            // =====================================================================
            const uint32_t EOS_ENDOFTEXT = 151643;
            const uint32_t EOS_IM_END    = 151645;
            uint32_t generated_tokens = 0;
            uint32_t max_gen_tokens = 512;
            const char* max_gen_tokens_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
            if (max_gen_tokens_env && max_gen_tokens_env[0]) {
                char* end = NULL;
                unsigned long parsed = strtoul(max_gen_tokens_env, &end, 10);
                if (!end || *end || parsed == 0 || parsed > 512) {
                    fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; expected 1-512.\n");
                    return 1;
                }
                max_gen_tokens = (uint32_t)parsed;
            }

			// Inside the execution block before while (next_token != ...):
			double decode_start = get_time_sec();

            while (next_token != EOS_ENDOFTEXT && next_token != EOS_IM_END && generated_tokens < max_gen_tokens) {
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
			double model_size_gb = (double)weights_size / (1024.0 * 1024.0 * 1024.0);
			double bw_gb_s = tok_per_sec * model_size_gb;

			printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | ~%.1f GB/s DRAM BW)\n",
				   generated_tokens, elapsed, tok_per_sec, bw_gb_s);
            fflush(stdout);

            close(out_sock);
        }
    }

    close(server_sock);
    return 0;
}
