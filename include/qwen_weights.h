#ifndef QWEN_WEIGHTS_H
#define QWEN_WEIGHTS_H

#include <stdint.h>
#include <stddef.h>

// Individual tensor descriptor
typedef struct {
    char        name[40];       // Truncated/padded GGUF tensor name
    uint64_t    offset;         // Absolute byte offset in mapped file (16 KB aligned)
    uint64_t    size_bytes;     // Size of tensor payload
    uint32_t    ggml_type;      // e.g., GGML_TYPE_Q8_0 (8) or GGML_TYPE_F16 (1)[cite: 1]
    void*       host_ptr;       // Direct virtual memory pointer: (weights_map + offset)
} TensorRef;

// Weights required for a single Transformer layer (64 layers total)[cite: 1]
typedef struct {
    TensorRef attn_norm;        // blk.{i}.attn_norm.weight
    TensorRef wq;               // blk.{i}.attn_q.weight
	TensorRef bq;          		// blk.{i}.attn_q.bias
    TensorRef wk;               // blk.{i}.attn_k.weight
	TensorRef bk;          		// blk.{i}.attn_k.bias
    TensorRef wv;               // blk.{i}.attn_v.weight
	TensorRef bv;          		// blk.{i}.attn_v.bias
    TensorRef wo;               // blk.{i}.attn_output.weight
    TensorRef wkv_b_k;          // blk.{i}.attn_kv_b_k.weight
    TensorRef wkv_b_v;          // blk.{i}.attn_kv_b_v.weight
    TensorRef mlp_norm;         // blk.{i}.ffn_norm.weight
    TensorRef w_gate;           // blk.{i}.ffn_gate.weight
    TensorRef w_up;             // blk.{i}.ffn_up.weight
    TensorRef w_down;           // blk.{i}.ffn_down.weight
} QwenLayerWeights;

// Complete model weight registry
#define QWEN_MAX_LAYERS 96
typedef struct {
    TensorRef        token_embd;   // token_embd.weight
    TensorRef        output_norm;  // output_norm.weight
    TensorRef        lm_head;      // output.weight (or fallback to token_embd)
    QwenLayerWeights layers[QWEN_MAX_LAYERS];  /* the largest model on these engines (Devstral 2: 88) */
} QwenModelWeights;

// Metadata parser and offset resolver
int map_qwen_weights(void* weights_map, size_t total_size, QwenModelWeights* model);

#endif // QWEN_WEIGHTS_H
