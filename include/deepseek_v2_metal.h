#ifndef DEEPSEEK_V2_METAL_H
#define DEEPSEEK_V2_METAL_H

#include <stddef.h>
#include <stdint.h>

int deepseek_v2_metal_init(const char *metallib_path);
void *deepseek_v2_metal_bind(void *pointer, size_t length);
void *deepseek_v2_metal_allocate(size_t length);
void *deepseek_v2_metal_contents(void *buffer);
void deepseek_v2_metal_wait(void);
void deepseek_v2_embed(void *, void *, uint64_t, uint32_t);
void deepseek_v2_gemv(void *, void *, void *, uint64_t, uint32_t, uint32_t);
void deepseek_v2_rmsnorm(void *, void *, void *, uint64_t, uint32_t);
void deepseek_v2_residual(void *, void *, uint32_t);
void deepseek_v2_swiglu(void *, void *, void *, uint32_t);
void deepseek_v2_rope(void *, void *, void *, void *, uint64_t);
void deepseek_v2_cache_append(void *, void *, void *, uint32_t, uint64_t);
void deepseek_v2_attention(void *, void *, void *, void *, void *, void *, void *, uint64_t, uint32_t, uint64_t);
void deepseek_v2_route(void *, void *, void *);
void deepseek_v2_moe(void *, void *, void *, void *, void *, void *, void *, uint32_t);
void deepseek_v2_argmax(void *, void *, uint32_t);

#endif
