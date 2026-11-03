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
void* metal_bind_buffer_no_copy(void* host_ptr, size_t length);
void* metal_static_buffer(void* buffer, size_t length);
void* metal_allocate_buffer(size_t length);
void* metal_buffer_contents(void* buffer);

// Execution Synchronization & Barriers
void  metal_barrier(void);
void  metal_commit_and_wait(void);

// Asynchronous Double-Buffered Pipelining
void  metal_commit(int slot);
void  metal_wait(int slot);
void  metal_reset_pipeline_events(void);

void metal_dispatch_embed(
    void* dst_buf, 
    void* weights_metal_buf, 
    uint64_t w_offset, 
    void* token_id_buf, 
    uint32_t dim, 
    uint32_t ggml_type
);
// Kernel Dispatches
void metal_dispatch_rmsnorm(void* out_buf, void* in_buf, void* weights_metal_buf, uint64_t w_offset, float eps, uint32_t dim);
void metal_dispatch_fused_residual_rmsnorm(void* residual, void* out_norm, void* in_buf, void* weights_metal_buf, uint64_t w_offset, float eps, uint32_t dim);
void metal_dispatch_rope(void* q_buf, void* k_buf, uint32_t pos, uint32_t H_q, uint32_t H_kv, float theta_base);
void metal_dispatch_kv_append(void* kv_pool, void* k_buf, void* v_buf, uint32_t layer_idx, uint32_t seq_pos, uint32_t max_seq_len, uint32_t H_kv);
void metal_dispatch_linear_gqa(void* attn_out, void* q_heads, void* kv_pool, uint32_t layer_idx, uint32_t seq_len, uint32_t max_seq_len);
void metal_dispatch_gemv(void* y, void* x, void* W, uint32_t K, uint32_t N);
void metal_dispatch_gemv_offset(void* y, void* x, void* weights_metal_buf, uint64_t w_offset, uint32_t K, uint32_t N, uint64_t bias_offset, uint32_t has_bias);
void metal_dispatch_swiglu(void* out, void* gate, void* up, uint32_t dim);
void metal_dispatch_residual_add(void* a, void* b, uint32_t dim);
void metal_dispatch_argmax(void* out_token, void* logits, uint32_t vocab_size);

#ifdef __cplusplus
}
#endif

#endif // METAL_BRIDGE_H
