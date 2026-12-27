#ifndef RWKV7_METAL_PRIVATE_H
#define RWKV7_METAL_PRIVATE_H

/* The Metal context, shared by the bridge (which owns it) and the whole-model forward pass. */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "rwkv7_metal.h"

/* Where each activation lives in the forward pass's one scratch buffer, in bytes. */
typedef struct Rwkv7ForwardArena {
    size_t x, normalized, mixed, receptance, key, value;
    size_t rank_decay, rank_a, rank_gate, rank_value;
    size_t decay, gate_a, gate_g, value_gate, normalized_key;
    size_t recurrent, attention_input, combined, channel_normalized, channel_mixed;
    size_t ffn, first_value, last, logits, tokens, total;
} Rwkv7ForwardArena;

typedef struct Rwkv7Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> update;
    id<MTLComputePipelineState> gemv;
    id<MTLComputePipelineState> float_gemv;
    id<MTLComputePipelineState> transposed_gemv;
    id<MTLComputePipelineState> q8_gemv;
    id<MTLBuffer> file_buffer;
    id<MTLBuffer> projection_input;
    id<MTLBuffer> projection_output;
    id<MTLBuffer> state_buffers[7];
    size_t state_buffer_lengths[7];
    void *file_mapping;
    size_t file_length;
    size_t projection_input_length;
    size_t projection_output_length;
    Rwkv7MetalMetrics metrics;

    /* Whole-model forward pass; see rwkv7_forward.m. [0] is one token, [1] a batch. */
    id<MTLComputePipelineState> layer_norm;
    id<MTLComputePipelineState> embed_layer_norm;
    id<MTLComputePipelineState> mix6;
    id<MTLComputePipelineState> mix1;
    id<MTLComputePipelineState> prepare;
    id<MTLComputePipelineState> wkv_batch;
    id<MTLComputePipelineState> gate_output;
    id<MTLComputePipelineState> forward_f16[2];
    id<MTLComputePipelineState> forward_f16_blocked;
    id<MTLComputePipelineState> forward_f16_matrix;
    id<MTLComputePipelineState> forward_q8_matrix;
    id<MTLComputePipelineState> forward_q8[2];
    id<MTLComputePipelineState> forward_transposed[2];
    id<MTLBuffer> arena;
    /* The first-stage low-rank matrices, transposed so that each output is a contiguous row. */
    id<MTLBuffer> lowrank;
    size_t lowrank_offset[RWKV7_MAX_LAYERS][4];
    Rwkv7ForwardArena arena_layout;
    int forward_ready;

    /* Sized for the limits in rwkv7_metal.h; only the pages in use are touched. */
    float time_workspace[RWKV7_MAX_HIDDEN * 14 + RWKV7_MAX_RANK * 4];
    float block_workspace[RWKV7_MAX_HIDDEN * 5 + RWKV7_MAX_INTERMEDIATE];
} Rwkv7Metal;

#endif
