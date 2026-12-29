#ifndef GEMMA4_WEIGHTS_H
#define GEMMA4_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#include "gemma4_config.h"

/*
 * FP16-only AOT weight registry for the Gemma 4 31B text engine
 * (Step 2a oracle path). The AOT manifest produced by
 * ananke/tools/gemma4_export/convert_safetensors_aot.py is the source of
 * truth for tensor names and shapes; gemma4_map_weights() validates every
 * entry against the frozen geometry in gemma4_config.h and rejects any
 * manifest that does not match the 832-tensor FP16 contract exactly.
 * Q8_0 / Q4_K_M mapping lands in Step 2b/2c.
 */

typedef struct {
    char name[40];        /* AOT entry name, NUL-terminated */
    uint64_t offset;      /* Absolute byte offset in the mapped file (16 KB aligned) */
    uint64_t size_bytes;  /* Tensor payload size in bytes */
    uint32_t ggml_type;   /* GGML_TYPE_F32 (0) for norms/scalar, GGML_TYPE_F16 (1) for matrices */
    void *host_ptr;       /* Direct pointer into the mapped file: (map + offset) */
} Gemma4Tensor;

/* One decoder layer. `wv` is present only on sliding-attention layers:
 * full layers have no v_proj (attention_k_eq_v, V comes from the raw
 * k_proj output through the weightless v_norm). */
typedef struct {
    Gemma4Tensor attn_norm;      /* blk.{i}.attn_norm.weight      */
    Gemma4Tensor post_attn_norm; /* blk.{i}.post_attn_norm.weight */
    Gemma4Tensor pre_ffn_norm;   /* blk.{i}.pre_ffn_norm.weight   */
    Gemma4Tensor post_ffn_norm;  /* blk.{i}.post_ffn_norm.weight  */
    Gemma4Tensor layer_scalar;   /* blk.{i}.layer_scalar (FP32, 1 element) */
    Gemma4Tensor wq;             /* blk.{i}.attn_q.weight         */
    Gemma4Tensor wk;             /* blk.{i}.attn_k.weight         */
    Gemma4Tensor wv;             /* blk.{i}.attn_v.weight (sliding only) */
    Gemma4Tensor wo;             /* blk.{i}.attn_output.weight    */
    Gemma4Tensor q_norm;         /* blk.{i}.q_norm.weight         */
    Gemma4Tensor k_norm;         /* blk.{i}.k_norm.weight         */
    Gemma4Tensor w_gate;         /* blk.{i}.ffn_gate.weight       */
    Gemma4Tensor w_up;           /* blk.{i}.ffn_up.weight         */
    Gemma4Tensor w_down;         /* blk.{i}.ffn_down.weight       */
} Gemma4LayerWeights;

typedef struct {
    Gemma4Tensor token_embd;   /* token_embd.weight (tied: also the lm_head) */
    Gemma4Tensor output_norm;  /* output_norm.weight */
    Gemma4Tensor lm_head;      /* Alias of token_embd (tie_word_embeddings) */
    Gemma4LayerWeights layers[GEMMA4_LAYERS];
} Gemma4ModelWeights;

/* Derive the expected geometry of an AOT tensor name. Returns 0 and fills
 * *num_elements, *ggml_type and *is_matrix when `name` is one of the 832
 * manifest names; returns -1 for any other name. Matrices are GGML_TYPE_F16
 * (1) in the FP16 oracle build; norms and layer_scalar are GGML_TYPE_F32 (0). */
int gemma4_tensor_geometry(const char *name, uint64_t *num_elements,
                           uint32_t *ggml_type, int *is_matrix);

/* Map an AOTW v1 FP16 file (already mapped into memory) into `model`.
 * Returns 0 on success, -1 on any contract violation. On success every one
 * of the 832 tensors has been found exactly once, with the expected
 * ggml_type, element count, 16 KB page alignment, and in-bounds payload. */
int gemma4_map_weights(void *weights_map, size_t map_size, Gemma4ModelWeights *model);

/* Same contract as gemma4_map_weights(), but matrices must be Q8_0
 * (GGML type 8, 34 bytes per 32 values) instead of FP16 (Step 2b). */
int gemma4_map_weights_q8_0(void *weights_map, size_t map_size, Gemma4ModelWeights *model);

/* Same contract as gemma4_map_weights(), but matrices must be Q4_K
 * (GGML type 12, 144 bytes per 256 values) or Q6_K (GGML type 14,
 * 210 bytes per 256 values) per the Q4_K_M tensor-type policy
 * (Step 2c). */
int gemma4_map_weights_q4_k_m(void *weights_map, size_t map_size, Gemma4ModelWeights *model);

/* The Q4_K_M tensor-type policy for one matrix tensor name: 0 and the
 * expected GGML type (12 or 14) on success, -1 for non-matrix or
 * unknown names. Mirrors ananke's kquant.tensor_type for Gemma names. */
int gemma4_q4_k_m_expected_type(const char *name, uint32_t *ggml_type);

#endif /* GEMMA4_WEIGHTS_H */