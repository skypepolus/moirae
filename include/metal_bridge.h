#ifndef METAL_BRIDGE_H
#define METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Device & Memory Lifecycle
int   metal_init(void);
int   metal_build_pipelines(const char* metallib_path);
/* Metal wires the whole range, and so makes every page of it physical, when a dispatch first takes the
 * buffer: bind what is in use, not what is reserved. */
void* metal_bind_buffer_no_copy(void* host_ptr, size_t length);
/* Gives up a completed buffer returned by metal_bind_buffer_no_copy. The memory stays the caller's. */
void  metal_unbind_buffer(void* buffer);
void* metal_allocate_buffer(size_t length);
/* Releases a completed buffer returned by metal_allocate_buffer. */
void  metal_release_buffer(void* buffer);
uint64_t metal_reserved_bytes(void);
/* Creates the buffers a run would otherwise grow on demand. */
int   metal_reserve(uint32_t max_seq_len);
void* metal_buffer_contents(void* buffer);

// Execution Synchronization & Barriers
void  metal_barrier(void);
void  metal_commit_and_wait(void);
void  metal_enable_cpu_weight_pipeline(uint32_t prompt_tokens);

void metal_dispatch_embed(
    void* dst_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    void* token_id_buf, 
    uint32_t dim,
    uint32_t weight_type
);
// Kernel Dispatches
void metal_dispatch_rmsnorm(void* out_buf, void* in_buf, void* weights_metal_buf, uint64_t w_offset, float eps, uint32_t dim);
void metal_dispatch_fused_residual_rmsnorm(void* residual, void* out_norm, void* in_buf, void* weights_metal_buf, uint64_t w_offset, float eps, uint32_t dim);
void metal_dispatch_rope(void* q_buf, void* k_buf, uint64_t pos, uint32_t H_q, uint32_t H_kv, float theta_base);
void metal_dispatch_kv_append(void* kv_pool, void* k_buf, void* v_buf, uint32_t layer_idx, uint32_t seq_pos, uint32_t max_seq_len, uint32_t H_kv);
void metal_dispatch_linear_gqa(void* attn_out, void* q_heads, void* kv_pool, uint32_t layer_idx, uint32_t seq_len, uint32_t max_seq_len);
void metal_dispatch_kv_append_split(void* key_pool, void* value_pool, void* k_buf, void* v_buf,
                                    uint32_t layer_idx, uint32_t seq_pos, uint32_t max_seq_len,
                                    uint32_t H_kv);
void metal_dispatch_linear_gqa_split(void* attn_out, void* q_heads, void* key_pool, void* value_pool,
                                     uint32_t layer_idx, uint32_t seq_len, uint32_t max_seq_len);
void metal_dispatch_gemv(void* y, void* x, void* W, uint32_t K, uint32_t N);

void metal_dispatch_gemv_offset(
    void* y, 
    void* x, 
    uint64_t x_offset,
    void* weights_metal_buf, 
    uint64_t w_offset, 
    uint32_t K, 
    uint32_t N, 
    uint64_t bias_offset, 
    uint32_t has_bias,
    uint32_t weight_type
);

void metal_dispatch_swiglu(void* out, void* gate, void* up, uint32_t dim);

/*
 * Runs a kernel of the loaded metallib that the bridge has no dispatcher for, so an engine can add its own.
 * The buffers bind at indices 0.. in order and the parameter bytes, when there are any, at the next index.
 * Only the dense bridge (engines/granite-4.2) implements it.
 */
typedef struct {
    void* buffer;
    uint64_t offset;
} MetalBinding;
void metal_dispatch_custom(const char* kernel, const MetalBinding* bindings, uint32_t binding_count,
                           const void* params, uint32_t params_size, const uint32_t groups[3],
                           const uint32_t threads[3]);
/* Builds the pipeline of a kernel metal_dispatch_custom will take, so that its first dispatch does not
 * compile it. Returns 0 where the library the pipelines came from lacks the kernel: its Metal 4 build may
 * have more. */
int metal_prepare_kernel(const char* kernel);
void metal_dispatch_residual_add(void* a, void* b, uint32_t dim);
void metal_dispatch_argmax(void* out_token, void* logits, uint32_t vocab_size);

// Batched Kernel Dispatches for Prompt Pre-fill (M > 1)
void metal_dispatch_embed_batched(
    void* dst_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    void* prompt_ids_buf, 
    uint64_t ids_offset,
    uint32_t prompt_tokens, 
    uint32_t dim,
    uint32_t weight_type
);

void metal_dispatch_rmsnorm_batched(
    void* out_buf, 
    void* in_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    float eps, 
    uint32_t dim, 
    uint32_t M
);

void metal_dispatch_fused_residual_rmsnorm_batched(
    void* residual, 
    void* out_norm, 
    void* in_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    float eps, 
    uint32_t dim, 
    uint32_t M
);

void metal_dispatch_rope_batched(
    void* q_buf, 
    void* k_buf, 
    uint64_t pos,
    uint32_t H_q, 
    uint32_t H_kv, 
    float theta_base, 
    uint32_t M
);

void metal_dispatch_kv_append_batched(
    void* kv_pool, 
    void* k_buf, 
    void* v_buf, 
    uint32_t layer_idx, 
    uint32_t seq_pos, 
    uint32_t max_seq_len, 
    uint32_t H_kv, 
    uint32_t M
);

void metal_dispatch_causal_gqa_batched(
    void* attn_out, 
    void* q_heads, 
    void* kv_pool, 
    uint32_t layer_idx, 
    uint32_t seq_len, 
    uint32_t max_seq_len, 
    uint32_t M
);

void metal_dispatch_kv_append_batched_split(
    void* key_pool,
    void* value_pool,
    void* k_buf,
    void* v_buf,
    uint32_t layer_idx,
    uint32_t seq_pos,
    uint32_t max_seq_len,
    uint32_t H_kv,
    uint32_t M
);

void metal_dispatch_causal_gqa_batched_split(
    void* attn_out,
    void* q_heads,
    void* key_pool,
    void* value_pool,
    uint32_t layer_idx,
    uint32_t seq_len,
    uint32_t max_seq_len,
    uint32_t M
);

void metal_dispatch_gemm_batched(
    void* C,
    void* A,
    void* weights_metal_buf,
    uint64_t w_offset,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t bias_offset,
    uint32_t has_bias,
    uint32_t weight_type
);

#ifdef __cplusplus
}
#endif

#endif // METAL_BRIDGE_H
