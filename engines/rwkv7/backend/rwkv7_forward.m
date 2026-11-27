/*
 * RWKV-7 forward pass on the GPU. A call takes one command buffer for a whole batch of tokens, so
 * decoding costs no CPU work between layers, and prefill reads each weight once for up to
 * RWKV7_FORWARD_BATCH tokens. The recurrent state stays in shared memory that the host also sees,
 * which is what snapshots read and write.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moirae_memory.h"
#include "rwkv7_metal_private.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

@interface Rwkv7GpuState : NSObject
@property(nonatomic, strong) id<MTLBuffer> channel;
@property(nonatomic, strong) id<MTLBuffer> time;
@property(nonatomic, strong) id<MTLBuffer> wkv;
@end

@implementation Rwkv7GpuState
@end

static int fail(const char *message) {
    NSLog(@"[RWKV7] %s", message);
    return -1;
}

static id<MTLComputePipelineState> make_pipeline(Rwkv7Metal *context, NSString *name) {
    id<MTLFunction> function = [context->library newFunctionWithName:name];
    if (!function) {
        NSLog(@"[RWKV7] Missing kernel %@", name);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline =
        [context->device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) NSLog(@"[RWKV7] Cannot create pipeline %@: %@", name, error.localizedDescription);
    return pipeline;
}

static size_t arena_take(size_t *cursor, size_t floats) {
    const size_t start = *cursor;
    *cursor += ((floats * sizeof(float)) + 255u) & ~(size_t)255u;
    return start;
}

int rwkv7_metal_reserve_forward(Rwkv7Metal *context, const Rwkv7ModelConfig *config) {
    if (!context || !config || !context->library) return fail("Invalid RWKV-7 forward reservation");
    if (!context->layer_norm) {
        context->layer_norm = make_pipeline(context, @"rwkv7_layer_norm");
        context->embed_layer_norm = make_pipeline(context, @"rwkv7_embed_layer_norm");
        context->mix6 = make_pipeline(context, @"rwkv7_mix6");
        context->mix1 = make_pipeline(context, @"rwkv7_mix1");
        context->prepare = make_pipeline(context, @"rwkv7_prepare");
        context->wkv_batch = make_pipeline(context, @"rwkv7_wkv_batch");
        context->gate_output = make_pipeline(context, @"rwkv7_gate_output");
        context->forward_f16[0] = make_pipeline(context, @"rwkv7_gemv_f16_t1");
        context->forward_f16[1] = make_pipeline(context, @"rwkv7_gemv_f16_t16");
        context->forward_f16_blocked = make_pipeline(context, @"rwkv7_gemv_f16_b16");
        context->forward_f16_matrix = make_pipeline(context, @"rwkv7_gemm_f16");
        context->forward_q8_matrix = make_pipeline(context, @"rwkv7_gemm_q8");
        context->forward_q8[0] = make_pipeline(context, @"rwkv7_gemv_q8_t1");
        context->forward_q8[1] = make_pipeline(context, @"rwkv7_gemv_q8_t16");
        context->forward_transposed[0] = make_pipeline(context, @"rwkv7_gemv_tr_t1");
        context->forward_transposed[1] = make_pipeline(context, @"rwkv7_gemv_tr_t16");
        if (!context->layer_norm || !context->embed_layer_norm || !context->mix6 || !context->mix1 ||
            !context->prepare || !context->wkv_batch || !context->gate_output || !context->forward_f16[0] ||
            !context->forward_f16[1] || !context->forward_f16_blocked || !context->forward_f16_matrix || !context->forward_q8_matrix || !context->forward_q8[0] || !context->forward_q8[1] ||
            !context->forward_transposed[0] || !context->forward_transposed[1]) {
            context->layer_norm = nil;
            return -1;
        }
    }
    const size_t hidden = config->hidden_size, tokens = RWKV7_FORWARD_BATCH;
    size_t rank = config->decay_rank;
    if (config->a_rank > rank) rank = config->a_rank;
    if (config->gate_rank > rank) rank = config->gate_rank;
    if (config->value_rank > rank) rank = config->value_rank;
    Rwkv7ForwardArena layout = {0};
    size_t cursor = 0;
    layout.x = arena_take(&cursor, tokens * hidden);
    layout.normalized = arena_take(&cursor, tokens * hidden);
    layout.mixed = arena_take(&cursor, 6 * tokens * hidden);
    layout.receptance = arena_take(&cursor, tokens * hidden);
    layout.key = arena_take(&cursor, tokens * hidden);
    layout.value = arena_take(&cursor, tokens * hidden);
    layout.rank_decay = arena_take(&cursor, tokens * rank);
    layout.rank_a = arena_take(&cursor, tokens * rank);
    layout.rank_gate = arena_take(&cursor, tokens * rank);
    layout.rank_value = arena_take(&cursor, tokens * rank);
    layout.decay = arena_take(&cursor, tokens * hidden);
    layout.gate_a = arena_take(&cursor, tokens * hidden);
    layout.gate_g = arena_take(&cursor, tokens * hidden);
    layout.value_gate = arena_take(&cursor, tokens * hidden);
    layout.normalized_key = arena_take(&cursor, tokens * hidden);
    layout.recurrent = arena_take(&cursor, tokens * hidden);
    layout.attention_input = arena_take(&cursor, tokens * hidden);
    layout.combined = arena_take(&cursor, tokens * hidden);
    layout.channel_normalized = arena_take(&cursor, tokens * hidden);
    layout.channel_mixed = arena_take(&cursor, tokens * hidden);
    layout.ffn = arena_take(&cursor, tokens * config->intermediate_size);
    layout.first_value = arena_take(&cursor, tokens * hidden);
    layout.last = arena_take(&cursor, hidden);
    layout.logits = arena_take(&cursor, config->vocab_size);
    layout.tokens = arena_take(&cursor, tokens);
    layout.total = cursor;
    if (!context->arena || context->arena.length < layout.total) {
        context->arena = [context->device newBufferWithLength:layout.total
                                                      options:MTLResourceStorageModeShared];
        if (!context->arena) return fail("Cannot reserve the RWKV-7 forward buffer");
    }
    context->arena_layout = layout;
    context->forward_ready = 1;
    context->metrics.allocated_buffers = 0;
    return 0;
}

void *rwkv7_metal_wrap_state(
    Rwkv7Metal *context, Rwkv7ModelState *state, size_t shift_bytes, size_t wkv_bytes
) {
    if (!context || !state || !context->device) return NULL;
    Rwkv7GpuState *gpu = [Rwkv7GpuState new];
    gpu.channel = [context->device newBufferWithBytesNoCopy:state->channel length:shift_bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    gpu.time = [context->device newBufferWithBytesNoCopy:state->time length:shift_bytes
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    gpu.wkv = [context->device newBufferWithBytesNoCopy:state->wkv length:wkv_bytes
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!gpu.channel || !gpu.time || !gpu.wkv) {
        fail("Cannot share the RWKV-7 state with the GPU");
        return NULL;
    }
    return (__bridge_retained void *)gpu;
}

void rwkv7_metal_unwrap_state(void *handle) {
    if (!handle) return;
    CFBridgingRelease(handle);
}

int rwkv7_metal_prepare_lowrank(
    Rwkv7Metal *context, const Rwkv7ModelConfig *config, const Rwkv7BlockWeights *blocks
) {
    if (!context || !config || !blocks || config->num_layers > RWKV7_MAX_LAYERS)
        return fail("Invalid RWKV-7 low-rank preparation");
    const size_t hidden = config->hidden_size;
    const uint32_t ranks[4] = {config->decay_rank, config->a_rank, config->gate_rank, config->value_rank};
    size_t total = 0;
    for (uint32_t layer = 0; layer < config->num_layers; ++layer) {
        for (size_t matrix = 0; matrix < 4; ++matrix) {
            context->lowrank_offset[layer][matrix] = total;
            if (matrix == 3 && layer == 0) continue;
            total += (size_t)ranks[matrix] * hidden * sizeof(uint16_t);
            total = (total + 255u) & ~(size_t)255u;
        }
    }
    if (total == 0) return 0;
    context->lowrank = [context->device newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!context->lowrank) return fail("Cannot reserve the RWKV-7 low-rank buffer");
    uint8_t *base = (uint8_t *)[context->lowrank contents];
    for (uint32_t layer = 0; layer < config->num_layers; ++layer) {
        const Rwkv7TimeMixWeights *mix = &blocks[layer].time_mix;
        const uint16_t *sources[4] = {mix->w1, mix->a1, mix->g1, mix->v1};
        for (size_t matrix = 0; matrix < 4; ++matrix) {
            if (matrix == 3 && layer == 0) continue;
            const size_t rank = ranks[matrix];
            uint16_t *target = (uint16_t *)(base + context->lowrank_offset[layer][matrix]);
            /* The file holds [input][output]; the copy holds [output][input]. */
            for (size_t input = 0; input < hidden; ++input)
                for (size_t output = 0; output < rank; ++output)
                    target[output * hidden + input] = sources[matrix][input * rank + output];
        }
    }
    context->metrics.allocated_buffers = 0;
    return 0;
}

#define BYTES(count) ((size_t)(count) * sizeof(float))

typedef struct {
    uint32_t rows, columns, tokens, input_stride, output_stride, epilogue, add;
} GemvParams;

typedef enum { GEMV_F16 = 0, GEMV_Q8 = 1, GEMV_TRANSPOSED = 2 } GemvKind;

enum { EPILOGUE_NONE = 0, EPILOGUE_RELU_SQUARED = 1, EPILOGUE_TANH = 2, EPILOGUE_SIGMOID = 3 };

#define NO_ADD SIZE_MAX

static int bind_weight(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, const void *weight, NSUInteger index
) {
    const uintptr_t base = (uintptr_t)context->file_mapping, at = (uintptr_t)weight;
    if (!context->file_buffer || at < base || at - base >= context->file_length) return -1;
    [encoder setBuffer:context->file_buffer offset:at - base atIndex:index];
    return 0;
}

static void dispatch(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
    NSUInteger groups_x, NSUInteger groups_y, NSUInteger width
) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    context->metrics.dispatches++;
}

static void barrier(id<MTLComputeCommandEncoder> encoder) {
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static int encode_gemv_in(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, GemvKind kind, id<MTLBuffer> buffer,
    NSUInteger offset, uint32_t rows, uint32_t columns, size_t input, uint32_t input_stride, size_t output,
    uint32_t output_stride, size_t added, uint32_t epilogue, uint32_t tokens
) {
    const int batch = tokens > 1;
    if (kind == GEMV_F16 && ((offset & 7u) || (columns & 7u))) return fail("Misaligned RWKV-7 weights");
    if (kind == GEMV_Q8 && (columns & 31u)) return fail("Misaligned RWKV-7 Q8_0 weights");
    [encoder setBuffer:buffer offset:offset atIndex:0];
    [encoder setBuffer:context->arena offset:input atIndex:1];
    [encoder setBuffer:context->arena offset:output atIndex:2];
    [encoder setBuffer:context->arena offset:added == NO_ADD ? 0 : added atIndex:3];
    GemvParams params = {rows, columns, tokens, input_stride, output_stride, epilogue, added != NO_ADD};
    [encoder setBytes:&params length:sizeof(params) atIndex:7];
    id<MTLComputePipelineState> pipeline = kind == GEMV_F16 ? context->forward_f16[batch]
        : kind == GEMV_Q8 ? context->forward_q8[batch] : context->forward_transposed[batch];
    if (kind == GEMV_Q8 && batch && (rows & 7u) == 0 && (columns & 63u) == 0) {
        dispatch(context, encoder, context->forward_q8_matrix, (rows + 15u) / 16u, 1, 64);
        return 0;
    }
    if (kind == GEMV_F16 && batch) {
        if ((rows & 7u) == 0 && (columns & 63u) == 0)
            dispatch(context, encoder, context->forward_f16_matrix, (rows + 15u) / 16u, 1, 64);
        else
            dispatch(context, encoder, context->forward_f16_blocked, (rows + 15u) / 16u, 1, 128);
        return 0;
    }
    dispatch(context, encoder, pipeline, kind == GEMV_TRANSPOSED ? (rows + 31u) / 32u : (rows + 7u) / 8u, 1, 256);
    return 0;
}

static int encode_gemv(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, GemvKind kind, const void *weights,
    uint32_t rows, uint32_t columns, size_t input, uint32_t input_stride, size_t output,
    uint32_t output_stride, size_t added, uint32_t epilogue, uint32_t tokens
) {
    const uintptr_t base = (uintptr_t)context->file_mapping, at = (uintptr_t)weights;
    if (!context->file_buffer || at < base || at - base >= context->file_length)
        return fail("An RWKV-7 weight is outside the bound file");
    return encode_gemv_in(context, encoder, kind, context->file_buffer, at - base, rows, columns, input,
                          input_stride, output, output_stride, added, epilogue, tokens);
}

typedef struct {
    uint32_t hidden, tokens, input_offset;
    float epsilon;
} NormParams;

typedef struct {
    uint32_t hidden, tokens;
} MixParams;

typedef struct {
    uint32_t hidden, head_size, tokens, value_mix;
} PrepareParams;

typedef struct {
    uint32_t hidden, head_size, tokens;
} WkvParams;

typedef struct {
    uint32_t hidden, head_size;
    float epsilon;
} GateParams;

static int encode_norm(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, size_t input, const uint16_t *weight,
    const uint16_t *bias, size_t output, uint32_t hidden, uint32_t tokens, float epsilon
) {
    [encoder setBuffer:context->arena offset:input atIndex:0];
    if (bind_weight(context, encoder, weight, 1) != 0 || bind_weight(context, encoder, bias, 2) != 0)
        return fail("An RWKV-7 norm weight is outside the bound file");
    [encoder setBuffer:context->arena offset:output atIndex:3];
    NormParams params = {hidden, tokens, 0, epsilon};
    [encoder setBytes:&params length:sizeof(params) atIndex:7];
    dispatch(context, encoder, context->layer_norm, tokens, 1, 256);
    return 0;
}

static int encode_layer(
    Rwkv7Metal *context, id<MTLComputeCommandEncoder> encoder, const Rwkv7ForwardWeights *model,
    Rwkv7GpuState *gpu, uint32_t layer, uint32_t tokens
) {
    const Rwkv7ModelConfig *config = model->config;
    const Rwkv7BlockWeights *block = &model->blocks[layer];
    const Rwkv7TimeMixWeights *mix = &block->time_mix;
    const Rwkv7ForwardArena *arena = &context->arena_layout;
    const uint32_t hidden = config->hidden_size, heads = config->num_heads, head_size = config->head_dim;
    const uint32_t intermediate = config->intermediate_size;
    const int value_mix = layer != 0;
    const size_t plane = BYTES((size_t)tokens * hidden);
    const size_t mixed_r = arena->mixed, mixed_w = arena->mixed + plane, mixed_k = arena->mixed + 2 * plane;
    const size_t mixed_v = arena->mixed + 3 * plane, mixed_a = arena->mixed + 4 * plane;
    const size_t mixed_g = arena->mixed + 5 * plane;

    if (encode_norm(context, encoder, arena->x, block->attention_norm_weight, block->attention_norm_bias,
                    arena->normalized, hidden, tokens, config->norm_epsilon) != 0) return -1;
    barrier(encoder);

    const uint16_t *mix_weights[6] = {mix->x_r, mix->x_w, mix->x_k, mix->x_v, mix->x_a, mix->x_g};
    for (NSUInteger index = 0; index < 6; ++index)
        if (bind_weight(context, encoder, mix_weights[index], index) != 0) return fail("An RWKV-7 mix is outside the file");
    [encoder setBuffer:context->arena offset:arena->normalized atIndex:6];
    MixParams mix_params = {hidden, tokens};
    [encoder setBytes:&mix_params length:sizeof(mix_params) atIndex:7];
    [encoder setBuffer:context->arena offset:arena->mixed atIndex:8];
    [encoder setBuffer:gpu.time offset:BYTES((size_t)layer * hidden) atIndex:9];
    dispatch(context, encoder, context->mix6, (hidden + 255u) / 256u, 1, 256);
    barrier(encoder);

    /* Independent first-stage projections. */
    id<MTLBuffer> lowrank = context->lowrank;
    const size_t *copies = context->lowrank_offset[layer];
    if (encode_gemv_in(context, encoder, GEMV_F16, lowrank, copies[0], config->decay_rank, hidden, mixed_w,
                       hidden, arena->rank_decay, config->decay_rank, NO_ADD, EPILOGUE_TANH, tokens) ||
        encode_gemv_in(context, encoder, GEMV_F16, lowrank, copies[1], config->a_rank, hidden, mixed_a, hidden,
                       arena->rank_a, config->a_rank, NO_ADD, EPILOGUE_NONE, tokens) ||
        encode_gemv_in(context, encoder, GEMV_F16, lowrank, copies[2], config->gate_rank, hidden, mixed_g,
                       hidden, arena->rank_gate, config->gate_rank, NO_ADD, EPILOGUE_SIGMOID, tokens) ||
        (value_mix &&
         encode_gemv_in(context, encoder, GEMV_F16, lowrank, copies[3], config->value_rank, hidden, mixed_v,
                        hidden, arena->rank_value, config->value_rank, NO_ADD, EPILOGUE_NONE, tokens)) ||
        encode_gemv(context, encoder, mix->receptance_type == 8 ? GEMV_Q8 : GEMV_F16, mix->receptance, hidden,
                    hidden, mixed_r, hidden, arena->receptance, hidden, NO_ADD, EPILOGUE_NONE, tokens) ||
        encode_gemv(context, encoder, mix->key_type == 8 ? GEMV_Q8 : GEMV_F16, mix->key, hidden, hidden,
                    mixed_k, hidden, arena->key, hidden, NO_ADD, EPILOGUE_NONE, tokens) ||
        encode_gemv(context, encoder, mix->value_type == 8 ? GEMV_Q8 : GEMV_F16, mix->value, hidden, hidden,
                    mixed_v, hidden, arena->value, hidden, NO_ADD, EPILOGUE_NONE, tokens))
        return -1;
    barrier(encoder);

    if (encode_gemv(context, encoder, GEMV_TRANSPOSED, mix->w2, hidden, config->decay_rank, arena->rank_decay,
                    config->decay_rank, arena->decay, hidden, NO_ADD, EPILOGUE_NONE, tokens) ||
        encode_gemv(context, encoder, GEMV_TRANSPOSED, mix->a2, hidden, config->a_rank, arena->rank_a,
                    config->a_rank, arena->gate_a, hidden, NO_ADD, EPILOGUE_NONE, tokens) ||
        encode_gemv(context, encoder, GEMV_TRANSPOSED, mix->g2, hidden, config->gate_rank, arena->rank_gate,
                    config->gate_rank, arena->gate_g, hidden, NO_ADD, EPILOGUE_NONE, tokens) ||
        (value_mix &&
         encode_gemv(context, encoder, GEMV_TRANSPOSED, mix->v2, hidden, config->value_rank, arena->rank_value,
                     config->value_rank, arena->value_gate, hidden, NO_ADD, EPILOGUE_NONE, tokens)))
        return -1;
    barrier(encoder);

    [encoder setBuffer:context->arena offset:arena->decay atIndex:0];
    [encoder setBuffer:context->arena offset:arena->gate_a atIndex:1];
    [encoder setBuffer:context->arena offset:arena->value_gate atIndex:2];
    [encoder setBuffer:context->arena offset:arena->value atIndex:3];
    [encoder setBuffer:context->arena offset:arena->key atIndex:4];
    [encoder setBuffer:context->arena offset:arena->normalized_key atIndex:5];
    [encoder setBuffer:context->arena offset:arena->first_value atIndex:6];
    PrepareParams prepare = {hidden, head_size, tokens, (uint32_t)value_mix};
    [encoder setBytes:&prepare length:sizeof(prepare) atIndex:7];
    const uint16_t *vectors[5] = {mix->w0, mix->a0, mix->v0, mix->k_k, mix->k_a};
    for (NSUInteger index = 0; index < 5; ++index)
        if (bind_weight(context, encoder, vectors[index], 8 + index) != 0) return fail("An RWKV-7 vector is outside the file");
    dispatch(context, encoder, context->prepare, heads, tokens, head_size);
    barrier(encoder);

    [encoder setBuffer:gpu.wkv offset:BYTES((size_t)layer * hidden * head_size) atIndex:0];
    [encoder setBuffer:context->arena offset:arena->decay atIndex:1];
    [encoder setBuffer:context->arena offset:arena->normalized_key atIndex:2];
    [encoder setBuffer:context->arena offset:arena->gate_a atIndex:3];
    [encoder setBuffer:context->arena offset:arena->value atIndex:4];
    [encoder setBuffer:context->arena offset:arena->key atIndex:5];
    [encoder setBuffer:context->arena offset:arena->receptance atIndex:6];
    WkvParams wkv = {hidden, head_size, tokens};
    [encoder setBytes:&wkv length:sizeof(wkv) atIndex:7];
    [encoder setBuffer:context->arena offset:arena->recurrent atIndex:8];
    dispatch(context, encoder, context->wkv_batch, (NSUInteger)heads * head_size, 1, head_size);
    barrier(encoder);

    [encoder setBuffer:context->arena offset:arena->recurrent atIndex:0];
    [encoder setBuffer:context->arena offset:arena->receptance atIndex:1];
    [encoder setBuffer:context->arena offset:arena->key atIndex:2];
    [encoder setBuffer:context->arena offset:arena->value atIndex:3];
    [encoder setBuffer:context->arena offset:arena->gate_g atIndex:4];
    if (bind_weight(context, encoder, mix->group_norm_weight, 5) != 0 ||
        bind_weight(context, encoder, mix->group_norm_bias, 6) != 0 ||
        bind_weight(context, encoder, mix->r_k, 8) != 0)
        return fail("An RWKV-7 group norm weight is outside the file");
    GateParams gate = {hidden, head_size, config->norm_epsilon};
    [encoder setBytes:&gate length:sizeof(gate) atIndex:7];
    [encoder setBuffer:context->arena offset:arena->attention_input atIndex:9];
    dispatch(context, encoder, context->gate_output, heads, tokens, head_size);
    barrier(encoder);

    /* The attention output joins the residual stream. */
    if (encode_gemv(context, encoder, mix->output_type == 8 ? GEMV_Q8 : GEMV_F16, mix->output, hidden, hidden,
                    arena->attention_input, hidden, arena->combined, hidden, arena->x, EPILOGUE_NONE, tokens))
        return -1;
    barrier(encoder);
    if (encode_norm(context, encoder, arena->combined, block->ffn_norm_weight, block->ffn_norm_bias,
                    arena->channel_normalized, hidden, tokens, config->norm_epsilon) != 0) return -1;
    barrier(encoder);

    if (bind_weight(context, encoder, block->ffn_x_k, 0) != 0) return fail("An RWKV-7 mix is outside the file");
    [encoder setBuffer:context->arena offset:arena->channel_normalized atIndex:6];
    [encoder setBytes:&mix_params length:sizeof(mix_params) atIndex:7];
    [encoder setBuffer:context->arena offset:arena->channel_mixed atIndex:8];
    [encoder setBuffer:gpu.channel offset:BYTES((size_t)layer * hidden) atIndex:9];
    dispatch(context, encoder, context->mix1, (hidden + 255u) / 256u, 1, 256);
    barrier(encoder);

    if (encode_gemv(context, encoder, block->ffn_key_type == 8 ? GEMV_Q8 : GEMV_F16, block->ffn_key, intermediate,
                    hidden, arena->channel_mixed, hidden, arena->ffn, intermediate, NO_ADD,
                    EPILOGUE_RELU_SQUARED, tokens))
        return -1;
    barrier(encoder);
    if (encode_gemv(context, encoder, block->ffn_value_type == 8 ? GEMV_Q8 : GEMV_F16, block->ffn_value, hidden,
                    intermediate, arena->ffn, intermediate, arena->x, hidden, arena->combined, EPILOGUE_NONE,
                    tokens))
        return -1;
    barrier(encoder);
    return 0;
}

int rwkv7_metal_forward(
    Rwkv7Metal *context, const Rwkv7ForwardWeights *model, Rwkv7ModelState *state,
    const uint32_t *tokens, uint32_t count, float *logits
) {
    if (!context || !context->forward_ready || !model || !model->config || !model->blocks || !state ||
        !state->gpu || !tokens || count == 0 || count > RWKV7_FORWARD_BATCH)
        return fail("Invalid RWKV-7 forward call");
    const Rwkv7ModelConfig *config = model->config;
    if (config->num_layers > RWKV7_MAX_LAYERS) return fail("The RWKV-7 model has too many layers");
    for (uint32_t index = 0; index < count; ++index)
        if (tokens[index] >= config->vocab_size) return fail("An RWKV-7 token is outside the vocabulary");
    Rwkv7GpuState *gpu = (__bridge Rwkv7GpuState *)state->gpu;
    const Rwkv7ForwardArena *arena = &context->arena_layout;
    uint8_t *scratch = (uint8_t *)[context->arena contents];
    memcpy(scratch + arena->tokens, tokens, (size_t)count * sizeof(uint32_t));

    id<MTLCommandBuffer> command = [context->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        command ? [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
    if (!encoder) return fail("Cannot encode the RWKV-7 forward pass");
    context->metrics.command_buffers++;

    const uint32_t hidden = config->hidden_size;
    int result = 0;
    if (bind_weight(context, encoder, model->embedding, 0) != 0 ||
        bind_weight(context, encoder, model->pre_norm_weight, 1) != 0 ||
        bind_weight(context, encoder, model->pre_norm_bias, 2) != 0) {
        result = fail("An RWKV-7 embedding weight is outside the bound file");
    } else {
        [encoder setBuffer:context->arena offset:arena->x atIndex:3];
        [encoder setBuffer:context->arena offset:arena->tokens atIndex:4];
        NormParams params = {hidden, count, 0, config->norm_epsilon};
        [encoder setBytes:&params length:sizeof(params) atIndex:7];
        dispatch(context, encoder, context->embed_layer_norm, count, 1, 256);
        barrier(encoder);
        for (uint32_t layer = 0; layer < config->num_layers && result == 0; ++layer)
            result = encode_layer(context, encoder, model, gpu, layer, count);
    }
    if (result == 0 && logits) {
        result = encode_norm(context, encoder, arena->x + BYTES((size_t)(count - 1) * hidden),
                             model->output_norm_weight, model->output_norm_bias, arena->last, hidden, 1,
                             config->norm_epsilon);
        if (result == 0) {
            barrier(encoder);
            result = encode_gemv(context, encoder, GEMV_F16, model->output, config->vocab_size, hidden,
                                 arena->last, hidden, arena->logits, config->vocab_size, NO_ADD, EPILOGUE_NONE, 1);
        }
    }
    [encoder endEncoding];
    if (result != 0) {
        [command commit];
        [command waitUntilCompleted];
        return -1;
    }
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        NSLog(@"[RWKV7] The forward pass failed: %@", command.error.localizedDescription);
        return -1;
    }
    if (logits) {
        memcpy(logits, scratch + arena->logits, BYTES(config->vocab_size));
        /* A NaN would pick token 0, the end of the reply, and look like a model that has nothing to say. */
        for (uint32_t index = 0; index < config->vocab_size; ++index)
            if (!isfinite(logits[index])) return fail("The RWKV-7 forward pass produced a non-finite logit");
    }
    memcpy(state->first_value, scratch + arena->first_value + BYTES((size_t)(count - 1) * hidden),
           BYTES(hidden));
    return 0;
}
