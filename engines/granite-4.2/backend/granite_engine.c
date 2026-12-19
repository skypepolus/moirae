#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include "shm_ipc_protocol.h"
#include "metal_bridge.h"
#include "moirae_generation_limit.h"
#include "moirae_memory.h"
#include "qwen_weights.h"
#include "qwen_precision.h"
#include "qwen_session.h"
#include "qwen_model_config.h"
#include "granite_config.h"
/* Sampling defaults recommended for each model. Override with -D; temperature 0 is greedy. */
#if defined(GRANITE_R1_LLAMA_70B)
#define DEFAULT_TEMPERATURE 0.6
#define DEFAULT_TOP_P 0.95
#define DEFAULT_TOP_K 0
#elif defined(GRANITE_DEVSTRAL_123B)
/* generation_config.json: temperature 0.15, no truncation. */
#define DEFAULT_TEMPERATURE 0.15
#define DEFAULT_TOP_P 1.0
#define DEFAULT_TOP_K 0
#elif defined(GRANITE_QWEN_72B)
#define DEFAULT_TEMPERATURE 0.7
#define DEFAULT_TOP_P 0.8
#define DEFAULT_TOP_K 20
#ifndef MOIRAE_REPETITION_PENALTY
#define MOIRAE_REPETITION_PENALTY 1.05
#endif
#else
#define DEFAULT_TEMPERATURE 1.0
#define DEFAULT_TOP_P 0.95
#define DEFAULT_TOP_K 0
#endif
#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE DEFAULT_TEMPERATURE
#endif
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P DEFAULT_TOP_P
#endif
#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K DEFAULT_TOP_K
#endif
#include "moirae_sampler.h"
#include <sys/time.h>
#include <stdalign.h>

static double get_time_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void release_session_owner(QwenSession* session, uint64_t owner) {
    uint64_t expected = owner;
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    if (!atomic_compare_exchange_strong_explicit(
            &session->metadata->owner, &expected, no_owner,
            memory_order_release, memory_order_relaxed)) {
        fprintf(stderr, "[Backend] Failed to release session history owner.\n");
    }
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
int prepare_temp_kv_cache_path(uint64_t session_id, char* path, size_t path_size);
void* create_temp_kv_cache(const char* path, size_t size, int* created);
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
    void* key_metal_buffer;
    void* value_metal_buffer;
    const QwenModelWeights* model_weights;
} QwenForwardState;

static void forward_transformer_layers_batched(QwenForwardState* s, uint32_t M,
                                               uint32_t kv_start_seq_len,
                                               uint64_t rope_start_pos) {
    // 0. Pre-Attention RMSNorm across all M prompt tokens
    metal_dispatch_rmsnorm_batched(s->batched_norm, s->batched_hidden, s->mtl_weights_buffer,
                                   s->model_weights->layers[0].attn_norm.offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN, M);

    for (uint32_t l = 0; l < GRANITE_LAYERS; l++) {
        const QwenLayerWeights* lw = &s->model_weights->layers[l];

        // 1. Q, K, V Projections: read batched_norm concurrently into separate buffers
        metal_dispatch_gemm_batched(s->batched_q, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wq.offset, M, GRANITE_HIDDEN, GRANITE_HIDDEN,
                                    lw->bq.offset, lw->bq.size_bytes > 0, lw->wq.ggml_type);
#if defined(QWEN_Q4_K64_VALIDATION)
        if (l == 0 && getenv("MOIRAE_QWEN_VALIDATION_PREFIX")) {
            metal_commit_and_wait();
            fprintf(stderr, "[Validation] Layer 0 Q weight type: %u\n", lw->wq.ggml_type);
            if (qwen_validation_dump(
                    "qproj",
                    metal_buffer_contents(s->batched_q),
                    (size_t)M * GRANITE_HIDDEN * sizeof(uint16_t)) != 0) {
                exit(1);
            }
        }
#endif
        metal_dispatch_gemm_batched(s->batched_k, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wk.offset, M, GRANITE_KV_WIDTH, GRANITE_HIDDEN,
                                    lw->bk.offset, lw->bk.size_bytes > 0, lw->wk.ggml_type);
        metal_dispatch_gemm_batched(s->batched_v, s->batched_norm, s->mtl_weights_buffer,
                                    lw->wv.offset, M, GRANITE_KV_WIDTH, GRANITE_HIDDEN,
                                    lw->bv.offset, lw->bv.size_bytes > 0, lw->wv.ggml_type);

        // 2. RoPE & KV Cache Appending: operates in-place on Q/K and appends to KV pool
        metal_dispatch_rope_batched(s->batched_q, s->batched_k, rope_start_pos, GRANITE_HEADS, GRANITE_KV_HEADS, GRANITE_ROPE_THETA, M);
        metal_dispatch_kv_append_batched_split(
            s->key_metal_buffer, s->value_metal_buffer, s->batched_k, s->batched_v,
            l, kv_start_seq_len, MOIRAE_ACTIVE_CONTEXT_LIMIT, GRANITE_KV_HEADS, M);

        // 3. Batched Causal Attention: reads Q and KV pool, writes batched_attn_out
        metal_dispatch_causal_gqa_batched_split(
            s->batched_attn_out, s->batched_q, s->key_metal_buffer, s->value_metal_buffer,
            l, kv_start_seq_len, MOIRAE_ACTIVE_CONTEXT_LIMIT, M);

        // 4. Output Projection: M x GRANITE_HIDDEN -> M x GRANITE_HIDDEN
        metal_dispatch_gemm_batched(s->batched_proj_out, s->batched_attn_out, s->mtl_weights_buffer,
                                    lw->wo.offset, M, GRANITE_HIDDEN, GRANITE_HIDDEN, 0, 0, lw->wo.ggml_type);

        // 5. Fused Residual Addition + MLP RMSNorm: updates batched_hidden and writes batched_norm
        metal_dispatch_fused_residual_rmsnorm_batched(s->batched_hidden, s->batched_norm, s->batched_proj_out,
                                                      s->mtl_weights_buffer, lw->mlp_norm.offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN, M);

        // 6. MLP Gate & Up Projections: read batched_norm concurrently
        metal_dispatch_gemm_batched(s->batched_gate, s->batched_norm, s->mtl_weights_buffer,
                                    lw->w_gate.offset, M, GRANITE_MLP, GRANITE_HIDDEN, 0, 0, lw->w_gate.ggml_type);
        metal_dispatch_gemm_batched(s->batched_up, s->batched_norm, s->mtl_weights_buffer,
                                    lw->w_up.offset, M, GRANITE_MLP, GRANITE_HIDDEN, 0, 0, lw->w_up.ggml_type);

        // 7. SwiGLU activation: elementwise merge into batched_mlp_inter
        metal_dispatch_swiglu(s->batched_mlp_inter, s->batched_gate, s->batched_up, M * GRANITE_MLP);

        // 8. MLP Down Projection: M x GRANITE_MLP -> M x GRANITE_HIDDEN
        metal_dispatch_gemm_batched(s->batched_down, s->batched_mlp_inter, s->mtl_weights_buffer,
                                    lw->w_down.offset, M, GRANITE_HIDDEN, GRANITE_MLP, 0, 0, lw->w_down.ggml_type);

        // 9. Fused Residual Addition + Next Layer RMSNorm
        uint64_t next_norm_offset = (l + 1 < GRANITE_LAYERS) ? s->model_weights->layers[l + 1].attn_norm.offset
                                                 : s->model_weights->output_norm.offset;
        metal_dispatch_fused_residual_rmsnorm_batched(s->batched_hidden, s->batched_norm, s->batched_down,
                                                      s->mtl_weights_buffer, next_norm_offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN, M);
    }

    // Single pipeline synchronization before logits projection
    metal_barrier();
}

static void forward_transformer_layers(QwenForwardState* s, uint32_t current_seq_len,
                                      uint64_t rope_position) {
    metal_dispatch_rmsnorm(s->norm_out, s->hidden_state, s->mtl_weights_buffer,
                           s->model_weights->layers[0].attn_norm.offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN);
    metal_barrier();

    for (uint32_t l = 0; l < GRANITE_LAYERS; l++) {
        const QwenLayerWeights* lw = &s->model_weights->layers[l];

        // 1. Q, K, V projections use the precision provider linked into this backend.
        metal_dispatch_gemv_offset(s->q_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wq.offset, GRANITE_HIDDEN, GRANITE_HIDDEN,
                                   lw->bq.offset, lw->bq.size_bytes > 0 ? 1 : 0, lw->wq.ggml_type);
        metal_dispatch_gemv_offset(s->k_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wk.offset, GRANITE_HIDDEN, GRANITE_KV_WIDTH,
                                   lw->bk.offset, lw->bk.size_bytes > 0 ? 1 : 0, lw->wk.ggml_type);
        metal_dispatch_gemv_offset(s->v_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->wv.offset, GRANITE_HIDDEN, GRANITE_KV_WIDTH,
                                   lw->bv.offset, lw->bv.size_bytes > 0 ? 1 : 0, lw->wv.ggml_type);
        metal_barrier();

        metal_dispatch_rope(s->q_buf, s->k_buf, rope_position, GRANITE_HEADS, GRANITE_KV_HEADS, GRANITE_ROPE_THETA);
        metal_dispatch_kv_append_split(
            s->key_metal_buffer, s->value_metal_buffer, s->k_buf, s->v_buf,
            l, current_seq_len, MOIRAE_ACTIVE_CONTEXT_LIMIT, GRANITE_KV_HEADS);
        metal_barrier();

        // 2. Attention and Out Projection
        metal_dispatch_linear_gqa_split(
            s->attn_out, s->q_buf, s->key_metal_buffer, s->value_metal_buffer,
            l, current_seq_len + 1, MOIRAE_ACTIVE_CONTEXT_LIMIT);
        metal_barrier();

        metal_dispatch_gemv_offset(s->proj_out, s->attn_out, 0, s->mtl_weights_buffer, lw->wo.offset, GRANITE_HIDDEN, GRANITE_HIDDEN, 
                                   0, 0, lw->wo.ggml_type);
        metal_barrier();

        // 3. Fused Residual Addition + MLP RMSNorm
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->proj_out, s->mtl_weights_buffer,
                                              lw->mlp_norm.offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN);
        metal_barrier();

        // 4. MLP Gate and Up projections
        metal_dispatch_gemv_offset(s->gate_buf, s->norm_out, 0, s->mtl_weights_buffer, lw->w_gate.offset, GRANITE_HIDDEN, GRANITE_MLP, 
                                   0, 0, lw->w_gate.ggml_type);
        metal_dispatch_gemv_offset(s->up_buf,   s->norm_out, 0, s->mtl_weights_buffer, lw->w_up.offset,   GRANITE_HIDDEN, GRANITE_MLP, 
                                   0, 0, lw->w_up.ggml_type);
        metal_barrier();

        metal_dispatch_swiglu(s->mlp_inter, s->gate_buf, s->up_buf, GRANITE_MLP);
        metal_barrier();

        metal_dispatch_gemv_offset(s->down_buf, s->mlp_inter, 0, s->mtl_weights_buffer, lw->w_down.offset, GRANITE_MLP, GRANITE_HIDDEN, 
                                   0, 0, lw->w_down.ggml_type);
        metal_barrier();

        // 5. Next layer or final RMSNorm
        uint64_t next_norm_offset = (l + 1 < GRANITE_LAYERS) ? s->model_weights->layers[l + 1].attn_norm.offset
                                                 : s->model_weights->output_norm.offset;
        metal_dispatch_fused_residual_rmsnorm(s->hidden_state, s->norm_out, s->down_buf, s->mtl_weights_buffer,
                                              next_norm_offset, MOIRAE_RMS_NORM_EPS, GRANITE_HIDDEN);
        metal_barrier();
    }
}

static MoiraeSampler sampler;

/* Reads the argmax the GPU left in out_token_id, or samples from the logits.
 * `history` is the context so far, for the repetition penalty. */
static uint32_t pick_token(void* logits, void* out_token_id, const uint32_t* history, uint64_t history_count) {
    uint32_t* token = (uint32_t*)metal_buffer_contents(out_token_id);
    /* The next embedding reads this buffer, so a sampled token replaces the argmax. */
    if (MOIRAE_SAMPLING) {
        *token = moirae_sampler_pick_penalized(&sampler, metal_buffer_contents(logits), GRANITE_VOCAB,
                                               history, history_count);
    }
    return *token;
}

static uint32_t sample_next_token(QwenForwardState* s, void* logits, void* out_token_id,
                                  const uint32_t* history, uint64_t history_count) {
    metal_dispatch_gemv_offset(logits, s->norm_out, 0, s->mtl_weights_buffer,
                               s->model_weights->lm_head.offset, GRANITE_HIDDEN, GRANITE_VOCAB, 
                               0, 0, s->model_weights->lm_head.ggml_type);
    metal_dispatch_argmax(out_token_id, logits, GRANITE_VOCAB);
    metal_commit_and_wait();
    return pick_token(logits, out_token_id, history, history_count);
}

static char kv_path[QWEN_SESSION_KV_PATH_SIZE];
static int kv_created;
static int backend_lock_fd = -1;
static int metadata_owned;
static int session_opened;
static QwenSession session;
static QwenSessionBackendLink backend_link;

static int discard_kv_cache(void) {
    if (kv_created) {
        if (unlink(kv_path) != 0) {
            perror("[Backend] Failed to remove temporary KV cache");
            return -1;
        }
        kv_created = 0;
    }
    return 0;
}

static void discard_kv_cache_on_exit(void) {
    (void)discard_kv_cache();
    if (qwen_session_remove_backend_link(&backend_link) != 0) {
        fprintf(stderr, "[Backend] Failed to remove backend PID link on exit.\n");
    }
    if (metadata_owned &&
        qwen_session_set_backend_info(&session, 0, kv_created ? kv_path : "") != 0) {
        fprintf(stderr, "[Backend] Failed to clear backend metadata on exit.\n");
    }
    if (session_opened) qwen_session_close(&session);
    if (backend_lock_fd >= 0) close(backend_lock_fd);
}

int main(int argc, char** argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0) != 0) {
        fprintf(stderr, "[Backend] Failed to enable line-buffered stdout.\n");
        return 1;
    }
    uint64_t active_session_id = 0;
    int have_session_id = 0;
    int shutdown_on_eos = 0;
    int shutdown_on_complete = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc) {
            if (have_session_id || qwen_session_parse_id(argv[++i], &active_session_id) != 0) {
                have_session_id = 0;
                break;
            }
            have_session_id = 1;
        } else if (strcmp(argv[i], "--shutdown-on-eos") == 0) {
            shutdown_on_eos = 1;
        } else if (strcmp(argv[i], "--shutdown-on-complete") == 0) {
            shutdown_on_complete = 1;
        } else {
            have_session_id = 0;
            break;
        }
    }
    if (!have_session_id) {
        fprintf(stderr,
                "Usage: %s --session-id <16-hex-digits> "
                "[--shutdown-on-eos] [--shutdown-on-complete]\n",
                argv[0]);
        return 1;
    }
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, "[Backend]");
    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(active_session_id, backend_path, sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(active_session_id, output_path, sizeof(output_path)) != 0) {
        return 1;
    }
    if (qwen_session_open(active_session_id, 0, &session) != 0) return 1;
    session_opened = 1;
    if (atexit(discard_kv_cache_on_exit) != 0) {
        fprintf(stderr, "[Backend] Failed to register backend cleanup.\n");
        qwen_session_close(&session);
        return 1;
    }
    backend_lock_fd = qwen_session_claim_backend(active_session_id, &session,
                                                  (uint32_t)getpid(), QWEN_SESSION_MODEL);
    if (backend_lock_fd < 0) return 1;
    metadata_owned = 1;
    if (qwen_session_create_backend_link(active_session_id, (uint32_t)getpid(),
                                         qwen_weight_format, &backend_link) != 0) {
        return 1;
    }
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
    char moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0) return 1;

    char default_weights_path[4096];
    int weights_path_length = snprintf(default_weights_path, sizeof(default_weights_path),
                                       "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/%s/qwen_weights_aot.bin",
                                       moirae_root, qwen_weight_format);
    if (weights_path_length < 0 || (size_t)weights_path_length >= sizeof(default_weights_path)) {
        fprintf(stderr, "[Backend] Default AOT weights path is too long.\n");
        return 1;
    }
    const char* weights_path = getenv(MOIRAE_WEIGHTS_ENV);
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
    printf("[Backend] Last layer FFN Down Offset: 0x%llx (Aligned: %s)\n",
           model_weights.layers[GRANITE_LAYERS - 1].w_down.offset,
           (model_weights.layers[GRANITE_LAYERS - 1].w_down.offset % 16384 == 0) ? "YES" : "NO");

    // 4. Map one sparse file as separate key and value buffers.
    size_t kv_pool_size =
        (size_t)MOIRAE_ACTIVE_CONTEXT_LIMIT * GRANITE_LAYERS * GRANITE_KV_WIDTH *
        sizeof(uint16_t) * 2;
    size_t kv_pool_half_size = kv_pool_size / 2;
    if (prepare_temp_kv_cache_path(active_session_id, kv_path, sizeof(kv_path)) != 0 ||
        qwen_session_set_backend_info(&session, (uint32_t)getpid(), kv_path) != 0) {
        return 1;
    }
    void* shm_kv_ptr = create_temp_kv_cache(kv_path, kv_pool_size, &kv_created);
    if (!shm_kv_ptr) {
        fprintf(stderr, "[Backend] Failed to map SHM KV Cache.\n");
        return 1;
    }

    fstate.key_metal_buffer = metal_bind_buffer_no_copy(shm_kv_ptr, kv_pool_half_size);
    fstate.value_metal_buffer =
        metal_bind_buffer_no_copy((uint8_t*)shm_kv_ptr + kv_pool_half_size, kv_pool_half_size);
    if (!fstate.key_metal_buffer || !fstate.value_metal_buffer) {
        fprintf(stderr, "[Backend] Failed to bind split key/value Metal buffers.\n");
        return 1;
    }
    printf("[Backend] Bound split key/value cache to Metal: %.2f GB each, %.2f GB total; "
           "%u tokens may be active of a %u-token managed context.\n",
           (double)kv_pool_half_size / (1024 * 1024 * 1024),
           (double)kv_pool_size / (1024 * 1024 * 1024),
           (unsigned)MOIRAE_ACTIVE_CONTEXT_LIMIT,
           (unsigned)MOIRAE_CONTEXT_LIMIT);

	// 5. Allocate Dynamic Activation Buffers in Metal Device Memory
	fstate.hidden_state     = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.norm_out         = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.q_buf            = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.k_buf            = metal_allocate_buffer(GRANITE_KV_WIDTH * sizeof(uint16_t));
	fstate.v_buf            = metal_allocate_buffer(GRANITE_KV_WIDTH * sizeof(uint16_t));
	fstate.attn_out         = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.proj_out         = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.gate_buf         = metal_allocate_buffer(GRANITE_MLP * sizeof(uint16_t));
	fstate.up_buf           = metal_allocate_buffer(GRANITE_MLP * sizeof(uint16_t));
	fstate.mlp_inter        = metal_allocate_buffer(GRANITE_MLP * sizeof(uint16_t));
	fstate.down_buf         = metal_allocate_buffer(GRANITE_HIDDEN * sizeof(uint16_t));
	void* logits            = metal_allocate_buffer(GRANITE_VOCAB * sizeof(uint16_t));
	void* out_token_id      = metal_allocate_buffer(sizeof(uint32_t));

	// Batched pre-fill buffers
	fstate.prompt_ids_buf   = metal_allocate_buffer(MAX_PREFILL_TOKENS * sizeof(uint32_t));
	fstate.batched_hidden   = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.batched_norm     = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.batched_q        = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.batched_k        = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_KV_WIDTH * sizeof(uint16_t));
	fstate.batched_v        = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_KV_WIDTH * sizeof(uint16_t));
	fstate.batched_attn_out = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.batched_proj_out = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));
	fstate.batched_gate     = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_MLP * sizeof(uint16_t));
	fstate.batched_up       = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_MLP * sizeof(uint16_t));
	fstate.batched_mlp_inter= metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_MLP * sizeof(uint16_t));
	fstate.batched_down     = metal_allocate_buffer(MAX_PREFILL_TOKENS * GRANITE_HIDDEN * sizeof(uint16_t));

    if (!fstate.hidden_state || !fstate.norm_out || !fstate.q_buf || !fstate.k_buf ||
        !fstate.v_buf || !fstate.attn_out || !fstate.proj_out || !fstate.gate_buf ||
        !fstate.up_buf || !fstate.mlp_inter || !fstate.down_buf || !logits ||
        !out_token_id || !fstate.prompt_ids_buf || !fstate.batched_hidden ||
        !fstate.batched_norm || !fstate.batched_q || !fstate.batched_k ||
        !fstate.batched_v || !fstate.batched_attn_out || !fstate.batched_proj_out ||
        !fstate.batched_gate || !fstate.batched_up || !fstate.batched_mlp_inter ||
        !fstate.batched_down) {
        fprintf(stderr, "[Backend] Failed to allocate Metal activation buffers.\n");
        return 1;
    }
    if (metal_reserve(MOIRAE_ACTIVE_CONTEXT_LIMIT) != 0 ||
        moirae_budget_check("Backend", weights_size,
                            kv_pool_size + metal_reserved_bytes()) != 0) {
        return 1;
    }
    uint32_t prefill_chunk_limit = MOIRAE_PREFILL_CHUNK_LIMIT;
    const char* prefill_chunk = getenv("MOIRAE_GRANITE_PREFILL_CHUNK");
    if (prefill_chunk && *prefill_chunk) {
        char* end = NULL;
        unsigned long parsed = strtoul(prefill_chunk, &end, 10);
        if (!*end && parsed >= 1 && parsed <= MOIRAE_PREFILL_CHUNK_LIMIT)
            prefill_chunk_limit = (uint32_t)parsed;
        else {
            fprintf(stderr, "[Backend] Invalid MOIRAE_GRANITE_PREFILL_CHUNK; expected 1-%u.\n",
                    (unsigned)MOIRAE_PREFILL_CHUNK_LIMIT);
            return 1;
        }
    }

    // 6. Active session state; absolute history positions are separate from local KV slots.
    uint64_t context_start_offset =
        atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
    uint64_t processed_history_end = context_start_offset;
    uint32_t current_seq_len = 0;
    int exit_status = 0;

    // 7. Setup UDS Server
    int server_sock = setup_uds_server(backend_path);
    if (server_sock < 0) {
        fprintf(stderr, "[Backend] Failed to bind UDS server socket.\n");
        return 1;
    }
    if (qwen_session_record_precision(&session, QWEN_SESSION_MODEL,
                                      qwen_weight_format) != 0) {
        close(server_sock);
        if (unlink(backend_path) != 0) perror("[Backend] Failed to remove UDS socket");
        return 1;
    }
    printf("[Backend] Active. Listening for POD control frames on %s...\n",
           backend_path);

    // 8. Main Execution Loop
    while (1) {
        UDSControlFrame frame;
        int frame_size = server_receive_frame(server_sock, &frame);
        if (frame_size != (int)sizeof(frame)) {
            continue;
        }

        if (frame.session_id != active_session_id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) {
            printf("[Backend] Shutdown requested; syncing active session.\n");
            fflush(stdout);
            break;
        }
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;

        uint64_t input_owner =
            atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t backend_owner =
            qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
        uint64_t expected_owner = input_owner;
        if (qwen_session_owner_role(input_owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(
                &session.metadata->owner, &expected_owner, backend_owner,
                memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, "[Backend] Cannot claim session history (owner role %u, PID %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner),
                    qwen_session_owner_pid(expected_owner));
            continue;
        }

        uint32_t expected_status = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &expected_status, QWEN_SESSION_PROCESSING,
                memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, "[Backend] Session is not ready to process a prompt (status %u).\n",
                    expected_status);
            release_session_owner(&session, backend_owner);
            continue;
        }

        uint64_t metadata_start =
            atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
        uint64_t history_end =
            atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
        if (frame.token_count == 0 ||
            context_start_offset > UINT64_MAX - MOIRAE_ACTIVE_CONTEXT_LIMIT ||
            metadata_start != context_start_offset ||
            frame.history_offset > UINT64_MAX - frame.token_count ||
            frame.history_offset < processed_history_end ||
            frame.history_offset + frame.token_count != history_end ||
            history_end > session.history_size / sizeof(uint32_t) ||
            processed_history_end < context_start_offset ||
            processed_history_end > history_end ||
            current_seq_len != processed_history_end - context_start_offset) {
            fprintf(stderr, "[Backend] Session history metadata is inconsistent; restart required.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }

        uint64_t context_limit_end =
            context_start_offset + MOIRAE_ACTIVE_CONTEXT_LIMIT;
        uint64_t prefill_end = history_end < context_limit_end ? history_end : context_limit_end;
        uint64_t prefill_start = processed_history_end;
        uint64_t prefill_token_count = prefill_end - prefill_start;
        uint32_t next_token = 0;
        int has_next_token = 0;
        double prefill_start_time = get_time_sec();

        while (processed_history_end < prefill_end) {
            uint32_t chunk_tokens = (uint32_t)(prefill_end - processed_history_end);
            if (chunk_tokens > prefill_chunk_limit) {
                chunk_tokens = prefill_chunk_limit;
            }
            uint64_t absolute_position = processed_history_end;

            if (chunk_tokens == 1) {
                *(uint32_t*)metal_buffer_contents(out_token_id) =
                    session.tokens[processed_history_end];
                metal_dispatch_embed(fstate.hidden_state, fstate.mtl_weights_buffer,
                                     model_weights.token_embd.offset, out_token_id, GRANITE_HIDDEN,
                                     model_weights.token_embd.ggml_type);
                metal_barrier();
                forward_transformer_layers(&fstate, current_seq_len,
                                           absolute_position);
                current_seq_len++;
                processed_history_end++;
            } else {
#if defined(QWEN_Q4_CPU_WEIGHT_PIPELINE)
                metal_enable_cpu_weight_pipeline(chunk_tokens);
#endif
                uint32_t* prompt_ids =
                    (uint32_t*)metal_buffer_contents(fstate.prompt_ids_buf);
                for (uint32_t i = 0; i < chunk_tokens; i++) {
                    prompt_ids[i] = session.tokens[processed_history_end + i];
                }

                metal_dispatch_embed_batched(fstate.batched_hidden, fstate.mtl_weights_buffer,
                                             model_weights.token_embd.offset, fstate.prompt_ids_buf, 0,
                                             chunk_tokens, GRANITE_HIDDEN, model_weights.token_embd.ggml_type);
                metal_barrier();
                forward_transformer_layers_batched(&fstate, chunk_tokens, current_seq_len,
                                                   absolute_position);
                current_seq_len += chunk_tokens;
                processed_history_end += chunk_tokens;
            }

            if (processed_history_end == prefill_end &&
                current_seq_len < MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                if (chunk_tokens == 1) {
                    next_token = sample_next_token(&fstate, logits, out_token_id,
                                                   &session.tokens[context_start_offset],
                                                   processed_history_end - context_start_offset);
                } else {
                    uint64_t final_norm_offset =
                        (uint64_t)(chunk_tokens - 1) * GRANITE_HIDDEN * sizeof(uint16_t);
                    metal_dispatch_gemv_offset(logits, fstate.batched_norm,
                                               final_norm_offset, fstate.mtl_weights_buffer,
                                               model_weights.lm_head.offset, GRANITE_HIDDEN, GRANITE_VOCAB,
                                               0, 0, model_weights.lm_head.ggml_type);
                    metal_dispatch_argmax(out_token_id, logits, GRANITE_VOCAB);
                    metal_commit_and_wait();
#if defined(QWEN_Q4_K64_VALIDATION)
                    if (qwen_validation_dump("logits", metal_buffer_contents(logits),
                                             GRANITE_VOCAB * sizeof(uint16_t)) != 0) {
                        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                              memory_order_release);
                        release_session_owner(&session, backend_owner);
                        exit_status = 1;
                        goto backend_cleanup;
                    }
#endif
                    next_token = pick_token(logits, out_token_id, &session.tokens[context_start_offset],
                                            processed_history_end - context_start_offset);
                }
                has_next_token = 1;
            }
        }

        double prefill_elapsed = get_time_sec() - prefill_start_time;
        double prefill_tok_per_sec =
            prefill_elapsed > 0 ? prefill_token_count / prefill_elapsed : 0.0;
        printf("[Backend] Pre-fill complete: %llu tokens from offset %llu in %.3f s "
               "(%.2f tok/s | TTFT: %.2f ms | context: %u/%u tokens)\n",
               (unsigned long long)prefill_token_count,
               (unsigned long long)prefill_start, prefill_elapsed,
               prefill_tok_per_sec, prefill_elapsed * 1000.0,
               current_seq_len, MOIRAE_ACTIVE_CONTEXT_LIMIT);
        fflush(stdout);

        uint32_t generated_tokens = 0;
        uint32_t max_gen_tokens = 0;
        const char* max_gen_tokens_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(max_gen_tokens_env, &max_gen_tokens) != 0) {
            fprintf(stderr, "[Backend] Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; "
                            "expected a positive 32-bit integer.\n");
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            exit_status = 1;
            goto backend_cleanup;
        }
        uint64_t history_capacity =
            atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
        uint64_t context_remaining = MOIRAE_ACTIVE_CONTEXT_LIMIT > current_seq_len
            ? MOIRAE_ACTIVE_CONTEXT_LIMIT - current_seq_len : 0;
        uint64_t history_remaining = history_capacity > history_end
            ? history_capacity - history_end : 0;
        max_gen_tokens = moirae_effective_generation_limit(
            max_gen_tokens, context_remaining, history_remaining);

        int out_sock = connect_uds(output_path);
        if (out_sock < 0) {
            atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                                  memory_order_release);
            release_session_owner(&session, backend_owner);
            continue;
        }

        double decode_start = get_time_sec();
        uint32_t final_status = QWEN_SESSION_READY;
        if (current_seq_len >= MOIRAE_ACTIVE_CONTEXT_LIMIT ||
            history_end > context_limit_end) {
            final_status = QWEN_SESSION_CONTEXT_FULL;
            has_next_token = 0;
        }
        UDSControlFrame begin_frame = {.cmd = UDS_CMD_ECHO_BEGIN, .session_id = active_session_id};
        if (send_control_frame(out_sock, &begin_frame) != (int)sizeof(begin_frame)) {
            perror("[Backend] Failed to notify output frontend of the start of the reply");
            final_status = QWEN_SESSION_ERROR;
            has_next_token = 0;
        }

        while (has_next_token && next_token != QWEN_TOKEN_ENDOFTEXT &&
               next_token != QWEN_TOKEN_IM_END && generated_tokens < max_gen_tokens) {
            uint64_t output_offset =
                atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
            uint64_t capacity =
                atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
            if (current_seq_len >= MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                final_status = QWEN_SESSION_CONTEXT_FULL;
                break;
            }
            if (output_offset >= capacity ||
                output_offset - context_start_offset >= MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                final_status = output_offset >= capacity ? QWEN_SESSION_HISTORY_FULL
                                                         : QWEN_SESSION_CONTEXT_FULL;
                break;
            }

            session.tokens[output_offset] = next_token;
            atomic_store_explicit(&session.metadata->end_offset, output_offset + 1,
                                  memory_order_release);
            UDSControlFrame out_frame = {
                .cmd = UDS_CMD_ECHO_TOKEN,
                .session_id = active_session_id,
                .token_count = 1,
                .history_offset = output_offset
            };
            if (send_control_frame(out_sock, &out_frame) != (int)sizeof(out_frame)) {
                perror("[Backend] Failed to notify output frontend");
                final_status = QWEN_SESSION_ERROR;
                break;
            }

            metal_dispatch_embed(fstate.hidden_state, fstate.mtl_weights_buffer,
                                 model_weights.token_embd.offset, out_token_id, GRANITE_HIDDEN,
                                 model_weights.token_embd.ggml_type);
            metal_barrier();
            forward_transformer_layers(&fstate, current_seq_len,
                                       output_offset);
            next_token = sample_next_token(&fstate, logits, out_token_id,
                                           &session.tokens[context_start_offset],
                                           output_offset + 1 - context_start_offset);
            current_seq_len++;
            processed_history_end = output_offset + 1;
            generated_tokens++;

            if (current_seq_len >= MOIRAE_ACTIVE_CONTEXT_LIMIT) {
                final_status = QWEN_SESSION_CONTEXT_FULL;
                break;
            }
        }

        /* Tell the output frontend how the reply ended. */
        int ended_with_eos = has_next_token &&
            (next_token == QWEN_TOKEN_ENDOFTEXT || next_token == QWEN_TOKEN_IM_END);
        UDSControlFrame end_frame = {
            .cmd = final_status == QWEN_SESSION_ERROR ? UDS_CMD_ECHO_ERROR :
                   ended_with_eos ? UDS_CMD_ECHO_EOS : UDS_CMD_ECHO_TRUNCATED,
            .session_id = active_session_id,
            .token_id = ended_with_eos ? next_token : 0
        };
        if (send_control_frame(out_sock, &end_frame) != (int)sizeof(end_frame) &&
            final_status != QWEN_SESSION_ERROR) {
            perror("[Backend] Failed to notify output frontend of the end of the reply");
            final_status = QWEN_SESSION_ERROR;
        }

        double elapsed = get_time_sec() - decode_start;
        double tok_per_sec = elapsed > 0 ? generated_tokens / elapsed : 0.0;
        double model_size_gb = (double)weights_size / (1024.0 * 1024.0 * 1024.0);
        printf("[Backend] Generation complete: %u tokens in %.3f s (%.2f tok/s | "
               "~%.1f GB/s DRAM BW | context: %u/%u tokens)%s\n",
               generated_tokens, elapsed, tok_per_sec, tok_per_sec * model_size_gb,
               current_seq_len, MOIRAE_ACTIVE_CONTEXT_LIMIT,
               final_status == QWEN_SESSION_CONTEXT_FULL ? " [context full]" :
               final_status == QWEN_SESSION_HISTORY_FULL ? " [history storage full]" : "");
        fflush(stdout);
        atomic_store_explicit(&session.metadata->status, final_status, memory_order_release);
        release_session_owner(&session, backend_owner);
        close(out_sock);
        int generated_eos = has_next_token &&
            (next_token == QWEN_TOKEN_ENDOFTEXT || next_token == QWEN_TOKEN_IM_END);
        if (final_status == QWEN_SESSION_CONTEXT_FULL ||
            final_status == QWEN_SESSION_HISTORY_FULL) {
            break;
        }
        if (final_status == QWEN_SESSION_ERROR) {
            exit_status = 1;
            break;
        }
        if (shutdown_on_complete || (shutdown_on_eos && generated_eos)) break;
    }

backend_cleanup:
    metal_commit_and_wait();
    if (qwen_session_sync(&session) != 0) exit_status = 1;
    int output_sock = connect_uds(output_path);
    if (output_sock < 0) {
        fprintf(stderr, "[Backend] Could not signal output frontend to shut down.\n");
        exit_status = 1;
    } else {
        UDSControlFrame shutdown_frame = {.cmd = UDS_CMD_SHUTDOWN,
                                          .session_id = active_session_id};
        if (send_control_frame(output_sock, &shutdown_frame) != (int)sizeof(shutdown_frame)) {
            perror("[Backend] Failed to signal output frontend shutdown");
            exit_status = 1;
        }
        close(output_sock);
    }
    close(server_sock);
    if (discard_kv_cache() != 0) exit_status = 1;
    if (qwen_session_remove_backend_link(&backend_link) != 0) exit_status = 1;
    if (qwen_session_set_backend_info(&session, 0, kv_created ? kv_path : "") != 0) {
        exit_status = 1;
    } else {
        metadata_owned = 0;
    }
    if (unlink(backend_path) != 0) {
        perror("[Backend] Failed to remove UDS socket");
        exit_status = 1;
    }
    return exit_status;
}
