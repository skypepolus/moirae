#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moirae_memory.h"
#include "rwkv7_metal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct Rwkv7Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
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
    /* Sized for the limits in rwkv7_metal.h; only the pages in use are touched. */
    float time_workspace[RWKV7_MAX_HIDDEN * 14 + RWKV7_MAX_RANK * 4];
    float block_workspace[RWKV7_MAX_HIDDEN * 5 + RWKV7_MAX_INTERMEDIATE];
} Rwkv7Metal;

static int failed(const char *message, NSError *error) {
    if (error) {
        NSLog(@"[RWKV7] %s: %@", message, error.localizedDescription);
    } else {
        NSLog(@"[RWKV7] %s", message);
    }
    return -1;
}

int rwkv7_metal_bind_file(
    Rwkv7Metal *context, void *mapping, size_t length
) {
    if (!context || !mapping || length == 0) {
        return failed("Invalid RWKV-7 mmap binding", nil);
    }
    id<MTLBuffer> buffer = [context->device
        newBufferWithBytesNoCopy:mapping length:length
        options:MTLResourceStorageModeShared deallocator:nil];
    if (!buffer) return failed("Cannot bind RWKV-7 mmap to Metal", nil);
    context->file_buffer = buffer;
    context->file_mapping = mapping;
    context->file_length = length;
    return 0;
}

void rwkv7_metal_unbind_file(Rwkv7Metal *context, const void *mapping) {
    if (context && context->file_mapping == mapping) {
        context->file_buffer = nil;
        context->file_mapping = NULL;
        context->file_length = 0;
    }
}

static int multiply_size(size_t count, size_t item_size, size_t *result) {
    if (count > SIZE_MAX / item_size) return -1;
    *result = count * item_size;
    return 0;
}

Rwkv7Metal *rwkv7_metal_init(const char *metallib_path) {
    if (!metallib_path) return NULL;
    Rwkv7Metal *context = moirae_reserve(sizeof(*context));
    if (!context) return NULL;
    context->device = MTLCreateSystemDefaultDevice();
    if (!context->device) {
        failed("No Metal device is available", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    context->queue = [context->device newCommandQueue];
    if (!context->queue) {
        failed("Cannot create Metal command queue", nil);
        rwkv7_metal_release(context);
        return NULL;
    }

    NSError *error = nil;
    NSString *path = [NSString stringWithUTF8String:metallib_path];
    id<MTLLibrary> library = [context->device
        newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!library) {
        failed("Cannot load RWKV-7 Metal library", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    id<MTLFunction> function = [
        library newFunctionWithName:@"rwkv7_wkv_update"
    ];
    if (!function) {
        failed("Missing rwkv7_wkv_update kernel", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    error = nil;
    context->update = [context->device
        newComputePipelineStateWithFunction:function error:&error];
    if (!context->update) {
        failed("Cannot create RWKV-7 state pipeline", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    function = [library newFunctionWithName:@"rwkv7_fp16_gemv"];
    if (!function) {
        failed("Missing rwkv7_fp16_gemv kernel", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    error = nil;
    context->gemv = [context->device
        newComputePipelineStateWithFunction:function error:&error];
    if (!context->gemv) {
        failed("Cannot create RWKV-7 GEMV pipeline", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    function = [
        library newFunctionWithName:@"rwkv7_fp16_weights_float_gemv"
    ];
    if (!function) {
        failed("Missing rwkv7_fp16_weights_float_gemv kernel", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    error = nil;
    context->float_gemv = [context->device
        newComputePipelineStateWithFunction:function error:&error];
    if (!context->float_gemv) {
        failed("Cannot create RWKV-7 float-input GEMV pipeline", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    function = [library newFunctionWithName:@"rwkv7_fp16_transposed_float_gemv"];
    if (!function) {
        failed("Missing rwkv7_fp16_transposed_float_gemv kernel", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    error = nil;
    context->transposed_gemv = [context->device
        newComputePipelineStateWithFunction:function error:&error];
    if (!context->transposed_gemv) {
        failed("Cannot create RWKV-7 transposed GEMV pipeline", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    function = [library newFunctionWithName:@"rwkv7_q8_gemv"];
    if (!function) {
        failed("Missing rwkv7_q8_gemv kernel", nil);
        rwkv7_metal_release(context);
        return NULL;
    }
    error = nil;
    context->q8_gemv = [context->device
        newComputePipelineStateWithFunction:function error:&error];
    if (!context->q8_gemv) {
        failed("Cannot create RWKV-7 Q8 GEMV pipeline", error);
        rwkv7_metal_release(context);
        return NULL;
    }
    return context;
}

int rwkv7_metal_wkv_update(
    Rwkv7Metal *context,
    const float *state,
    const float *decay,
    const float *normalized_key,
    const float *gate_a,
    const float *value,
    const float *key,
    float *next_state,
    uint32_t heads,
    uint32_t head_size
) {
    if (!context || !state || !decay || !normalized_key || !gate_a ||
        !value || !key || !next_state || heads == 0 || head_size == 0) {
        return failed("Invalid RWKV-7 state update arguments", nil);
    }
    size_t matrix_count = 0;
    size_t vector_count = 0;
    if ((size_t)heads > SIZE_MAX / (size_t)head_size ||
        (size_t)heads * (size_t)head_size >
            SIZE_MAX / (size_t)head_size ||
        multiply_size((size_t)heads * (size_t)head_size, head_size,
                      &matrix_count) < 0 ||
        multiply_size(heads, head_size, &vector_count) < 0) {
        return failed("RWKV-7 state dimensions overflow", nil);
    }
    size_t matrix_bytes = 0;
    size_t vector_bytes = 0;
    if (multiply_size(matrix_count, sizeof(float), &matrix_bytes) < 0 ||
        multiply_size(vector_count, sizeof(float), &vector_bytes) < 0) {
        return failed("RWKV-7 state byte sizes overflow", nil);
    }

    const float *inputs[] = {
        state, decay, normalized_key, gate_a, value, key
    };
    const size_t sizes[] = {
        matrix_bytes, vector_bytes, vector_bytes,
        vector_bytes, vector_bytes, vector_bytes, matrix_bytes
    };
    id<MTLBuffer> buffers[7] = {nil};
    for (NSUInteger index = 0; index < 7; ++index) {
        if (!context->state_buffers[index] ||
            context->state_buffer_lengths[index] < sizes[index]) {
            id<MTLBuffer> buffer = [context->device
                newBufferWithLength:sizes[index]
                options:MTLResourceStorageModeShared];
            if (!buffer)
                return failed("Cannot allocate RWKV-7 state buffer", nil);
            context->state_buffers[index] = buffer;
            context->state_buffer_lengths[index] = sizes[index];
            context->metrics.allocated_buffers++;
        }
        buffers[index] = context->state_buffers[index];
        if (index < 6) memcpy([buffers[index] contents], inputs[index], sizes[index]);
    }

    id<MTLCommandBuffer> command = [context->queue commandBuffer];
    if (!command) {
        return failed("Cannot create RWKV-7 command buffer", nil);
    }
    id<MTLComputeCommandEncoder> encoder =
        [command computeCommandEncoder];
    if (!encoder) {
        return failed("Cannot create RWKV-7 compute encoder", nil);
    }
    context->metrics.command_buffers++;
    for (NSUInteger index = 0; index < 7; ++index) {
        [encoder setBuffer:buffers[index] offset:0 atIndex:index];
    }
    struct {
        uint32_t heads;
        uint32_t head_size;
    } params = {heads, head_size};
    [encoder setBytes:&params length:sizeof(params) atIndex:7];
    [encoder setComputePipelineState:context->update];
    [encoder dispatchThreads:MTLSizeMake(head_size, head_size, heads)
        threadsPerThreadgroup:MTLSizeMake(
            head_size <= 32 ? head_size : 32,
            1, 1
        )];
    [encoder endEncoding];
    context->metrics.dispatches++;
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        return failed("RWKV-7 state command failed", command.error);
    }
    memcpy(next_state, [buffers[6] contents], matrix_bytes);
    return 0;
}

int rwkv7_metal_fp16_gemv(
    Rwkv7Metal *context,
    const uint16_t *weights,
    const uint16_t *input,
    float *output,
    uint32_t rows,
    uint32_t columns
) {
    if (!context || !weights || !input || !output ||
        rows == 0 || columns == 0) {
        return failed("Invalid RWKV-7 GEMV arguments", nil);
    }
    size_t weight_count = 0;
    size_t input_bytes = 0;
    size_t weight_bytes = 0;
    size_t output_bytes = 0;
    if (multiply_size(rows, columns, &weight_count) < 0 ||
        multiply_size(weight_count, sizeof(uint16_t), &weight_bytes) < 0 ||
        multiply_size(columns, sizeof(uint16_t), &input_bytes) < 0 ||
        multiply_size(rows, sizeof(float), &output_bytes) < 0) {
        return failed("RWKV-7 GEMV dimensions overflow", nil);
    }
    id<MTLBuffer> matrix = [context->device
        newBufferWithBytes:weights length:weight_bytes
        options:MTLResourceStorageModeShared];
    id<MTLBuffer> vector = [context->device
        newBufferWithBytes:input length:input_bytes
        options:MTLResourceStorageModeShared];
    id<MTLBuffer> result = [context->device newBufferWithLength:output_bytes
        options:MTLResourceStorageModeShared];
    if (!matrix || !vector || !result) {
        return failed("Cannot allocate RWKV-7 GEMV buffers", nil);
    }
    id<MTLCommandBuffer> command = [context->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        command ? [command computeCommandEncoder] : nil;
    if (!encoder) {
        return failed("Cannot encode RWKV-7 GEMV", nil);
    }
    context->metrics.command_buffers++;
    [encoder setBuffer:matrix offset:0 atIndex:0];
    [encoder setBuffer:vector offset:0 atIndex:1];
    [encoder setBuffer:result offset:0 atIndex:2];
    struct {
        uint32_t rows;
        uint32_t columns;
    } params = {rows, columns};
    [encoder setBytes:&params length:sizeof(params) atIndex:7];
    [encoder setComputePipelineState:context->gemv];
    NSUInteger width = MIN((NSUInteger)256,
        context->gemv.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    context->metrics.dispatches++;
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        return failed("RWKV-7 GEMV command failed", command.error);
    }
    memcpy(output, [result contents], output_bytes);
    return 0;
}

float half_to_float(uint16_t value) {
    uint32_t sign = (value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t fraction = value & 0x3ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((fraction & 0x400u) == 0) {
                fraction <<= 1;
                ++shift;
            }
            fraction &= 0x3ffu;
            bits = sign | ((uint32_t)(113 - shift) << 23) |
                   (fraction << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + 112) << 23) | (fraction << 13);
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}



static float sigmoid(float value) {
    if (value >= 0.0f) {
        float inverse = expf(-value);
        return 1.0f / (1.0f + inverse);
    }
    float exponential = expf(value);
    return exponential / (1.0f + exponential);
}

typedef struct {
    const void *weights;
    uint32_t type;
    int transpose;
    const float *input;
    float *output;
    uint32_t rows;
    uint32_t columns;
    /* Reads the previous job's output on the GPU, squaring its ReLU. */
    int chained_relu_square;
} ProjectionJob;

#define PROJECTION_BATCH_LIMIT 8
#define ARENA_ALIGNMENT 16u

static size_t align_up(size_t value) {
    return (value + ARENA_ALIGNMENT - 1) & ~(size_t)(ARENA_ALIGNMENT - 1);
}

static int reserve_arena(
    Rwkv7Metal *context, id<MTLBuffer> __strong *buffer, size_t *length,
    size_t required
) {
    if (*buffer && *length >= required) return 0;
    id<MTLBuffer> created = [context->device
        newBufferWithLength:required options:MTLResourceStorageModeShared];
    if (!created) return -1;
    *buffer = created;
    *length = required;
    context->metrics.allocated_buffers++;
    return 0;
}

/*
 * Runs independent projections in one command buffer: every job reads its own
 * input slice and writes its own output slice of shared scratch buffers, so
 * the GPU executes them concurrently with a single CPU wait.
 */
static int projection_batch(
    Rwkv7Metal *context, const ProjectionJob *jobs, size_t count
) {
    if (!context || !jobs || count == 0 || count > PROJECTION_BATCH_LIMIT) {
        return failed("Invalid RWKV-7 projection batch", nil);
    }
    size_t input_offsets[PROJECTION_BATCH_LIMIT];
    size_t output_offsets[PROJECTION_BATCH_LIMIT];
    size_t input_total = 0;
    size_t output_total = 0;
    for (size_t index = 0; index < count; ++index) {
        const ProjectionJob *job = &jobs[index];
        size_t input_bytes = 0, output_bytes = 0;
        if (!job->weights || !job->output ||
            (!job->input && !job->chained_relu_square) ||
            job->rows == 0 || job->columns == 0 ||
            multiply_size(job->columns, sizeof(float), &input_bytes) < 0 ||
            multiply_size(job->rows, sizeof(float), &output_bytes) < 0) {
            return failed("RWKV-7 float projection dimensions overflow", nil);
        }
        output_offsets[index] = output_total;
        if (job->chained_relu_square) {
            if (index == 0 || jobs[index - 1].rows != job->columns) {
                return failed("Invalid chained RWKV-7 projection", nil);
            }
            input_offsets[index] = output_offsets[index - 1];
        } else {
            input_offsets[index] = input_total;
            input_total += align_up(input_bytes);
        }
        output_total += align_up(output_bytes);
    }
    if (reserve_arena(context, &context->projection_input,
                      &context->projection_input_length, input_total) != 0 ||
        reserve_arena(context, &context->projection_output,
                      &context->projection_output_length, output_total) != 0) {
        return failed("Cannot allocate RWKV-7 float projection buffers", nil);
    }

    id<MTLCommandBuffer> command = [context->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = command
        ? [command computeCommandEncoderWithDispatchType:
              MTLDispatchTypeConcurrent]
        : nil;
    if (!encoder) return failed("Cannot encode RWKV-7 float projection", nil);
    context->metrics.command_buffers++;
    for (size_t index = 0; index < count; ++index) {
        const ProjectionJob *job = &jobs[index];
        size_t weight_count = 0, weight_bytes = 0;
        if (multiply_size(job->rows, job->columns, &weight_count) < 0 ||
            (job->type == 8
                ? multiply_size(weight_count / 32, 34, &weight_bytes)
                : multiply_size(weight_count, sizeof(uint16_t),
                                &weight_bytes)) < 0) {
            [encoder endEncoding];
            return failed("RWKV-7 float projection dimensions overflow", nil);
        }
        id<MTLBuffer> matrix = nil;
        NSUInteger matrix_offset = 0;
        uintptr_t mapping = (uintptr_t)context->file_mapping;
        uintptr_t address = (uintptr_t)job->weights;
        if (context->file_buffer && address >= mapping &&
            address - mapping <= context->file_length &&
            weight_bytes <= context->file_length - (address - mapping)) {
            matrix = context->file_buffer;
            matrix_offset = (NSUInteger)(address - mapping);
        } else {
            matrix = [context->device
                newBufferWithBytes:job->weights length:weight_bytes
                options:MTLResourceStorageModeShared];
            context->metrics.allocated_buffers++;
        }
        if (!matrix) {
            [encoder endEncoding];
            return failed("Cannot allocate RWKV-7 weight buffer", nil);
        }
        [encoder setBuffer:matrix offset:matrix_offset atIndex:0];
        if (job->chained_relu_square) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setBuffer:context->projection_output
                        offset:input_offsets[index] atIndex:1];
        } else {
            memcpy((uint8_t *)[context->projection_input contents] +
                       input_offsets[index],
                   job->input, (size_t)job->columns * sizeof(float));
            [encoder setBuffer:context->projection_input
                        offset:input_offsets[index] atIndex:1];
        }
        [encoder setBuffer:context->projection_output
                    offset:output_offsets[index] atIndex:2];
        struct {
            uint32_t rows;
            uint32_t columns;
            uint32_t square_relu_input;
        } params = {job->rows, job->columns,
                    (uint32_t)(job->chained_relu_square != 0)};
        [encoder setBytes:&params length:sizeof(params) atIndex:7];
        id<MTLComputePipelineState> pipeline =
            job->transpose ? context->transposed_gemv :
            job->type == 8 ? context->q8_gemv : context->float_gemv;
        [encoder setComputePipelineState:pipeline];
        NSUInteger width = MIN((NSUInteger)256,
            pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreadgroups:MTLSizeMake(job->rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        context->metrics.dispatches++;
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        return failed("RWKV-7 float projection command failed",
                      command.error);
    }
    for (size_t index = 0; index < count; ++index) {
        memcpy(jobs[index].output,
               (const uint8_t *)[context->projection_output contents] +
                   output_offsets[index],
               (size_t)jobs[index].rows * sizeof(float));
    }
    return 0;
}

int projection_float(
    Rwkv7Metal *context, const void *weights, uint32_t type,
    const float *input, float *output, uint32_t rows, uint32_t columns
) {
    ProjectionJob job = {weights, type, 0, input, output, rows, columns, 0};
    return projection_batch(context, &job, 1);
}

/* A low-rank projection stores its matrix as [input][output]. */
static ProjectionJob low_rank_job(
    const uint16_t *weights, const float *input, float *output,
    uint32_t input_size, uint32_t output_size
) {
    ProjectionJob job = {weights, 1, 1, input, output, output_size,
                         input_size, 0};
    return job;
}

static float *workspace_of(float *storage, size_t capacity, size_t count) {
    return count <= capacity ? storage : NULL;
}

static void combine_mix(
    const float *x, const float *previous, const uint16_t *weight,
    float *output, uint32_t hidden_size
) {
    for (uint32_t index = 0; index < hidden_size; ++index) {
        output[index] = x[index] +
            (previous[index] - x[index]) * half_to_float(weight[index]);
    }
}

static int group_norm(
    float *value, const uint16_t *weight, const uint16_t *bias,
    uint32_t heads, uint32_t head_size, float epsilon
) {
    for (uint32_t head = 0; head < heads; ++head) {
        uint32_t offset = head * head_size;
        float mean = 0.0f;
        for (uint32_t index = 0; index < head_size; ++index) {
            mean += value[offset + index];
        }
        mean /= (float)head_size;
        float variance = 0.0f;
        for (uint32_t index = 0; index < head_size; ++index) {
            float difference = value[offset + index] - mean;
            variance += difference * difference;
        }
        variance /= (float)head_size;
        float scale = 1.0f / sqrtf(variance + epsilon * head_size);
        for (uint32_t index = 0; index < head_size; ++index) {
            value[offset + index] =
                (value[offset + index] - mean) * scale *
                half_to_float(weight[offset + index]) +
                half_to_float(bias[offset + index]);
        }
    }
    return 0;
}

int rwkv7_metal_time_mix(
    Rwkv7Metal *context,
    const Rwkv7TimeMixWeights *weights,
    const float *x,
    const float *first_value,
    const float *previous,
    const float *state,
    float *attention_output,
    float *next_first_value,
    float *next_state,
    uint32_t hidden_size,
    uint32_t heads,
    uint32_t head_size,
    uint32_t decay_rank,
    uint32_t a_rank,
    uint32_t gate_rank,
    uint32_t value_rank,
    float norm_epsilon,
    int use_value_mix
) {
    if (!context || !weights || !x || !first_value || !previous ||
        !state || !attention_output || !next_first_value || !next_state ||
        hidden_size != heads * head_size) {
        return failed("Invalid RWKV-7 time-mix arguments", nil);
    }
    float *storage = workspace_of(
        context->time_workspace,
        sizeof(context->time_workspace) / sizeof(float),
        (size_t)hidden_size * 14 +
        (size_t)decay_rank + (size_t)a_rank +
        (size_t)gate_rank + (size_t)value_rank
    );
    if (!storage) return failed("Cannot allocate RWKV-7 time-mix workspace",
                                nil);
    float *xr = storage;
    float *xw = xr + hidden_size;
    float *xk = xw + hidden_size;
    float *xv = xk + hidden_size;
    float *xa = xv + hidden_size;
    float *xg = xa + hidden_size;
    float *decay = xg + hidden_size;
    float *receptance = decay + hidden_size;
    float *key = receptance + hidden_size;
    float *value = key + hidden_size;
    float *gate_a = value + hidden_size;
    float *gate_g = gate_a + hidden_size;
    float *normalized_key = gate_g + hidden_size;
    float *value_gate = normalized_key + hidden_size;
    float *rank_w = value_gate + hidden_size;
    float *rank_a = rank_w + decay_rank;
    float *rank_g = rank_a + a_rank;
    float *rank_v = rank_g + gate_rank;

    combine_mix(x, previous, weights->x_r, xr, hidden_size);
    combine_mix(x, previous, weights->x_w, xw, hidden_size);
    combine_mix(x, previous, weights->x_k, xk, hidden_size);
    combine_mix(x, previous, weights->x_v, xv, hidden_size);
    combine_mix(x, previous, weights->x_a, xa, hidden_size);
    combine_mix(x, previous, weights->x_g, xg, hidden_size);

    /* Independent first-stage projections share one GPU submission. */
    ProjectionJob first[PROJECTION_BATCH_LIMIT];
    size_t first_count = 0;
    first[first_count++] = low_rank_job(
        weights->w1, xw, rank_w, hidden_size, decay_rank);
    first[first_count++] = low_rank_job(
        weights->a1, xa, rank_a, hidden_size, a_rank);
    first[first_count++] = low_rank_job(
        weights->g1, xg, rank_g, hidden_size, gate_rank);
    if (use_value_mix)
        first[first_count++] = low_rank_job(
            weights->v1, xv, rank_v, hidden_size, value_rank);
    first[first_count++] = (ProjectionJob){
        weights->receptance, weights->receptance_type, 0, xr, receptance,
        hidden_size, hidden_size, 0};
    first[first_count++] = (ProjectionJob){
        weights->key, weights->key_type, 0, xk, key,
        hidden_size, hidden_size, 0};
    first[first_count++] = (ProjectionJob){
        weights->value, weights->value_type, 0, xv, value,
        hidden_size, hidden_size, 0};
    int result = projection_batch(context, first, first_count);
    if (result == 0) {
        for (uint32_t index = 0; index < decay_rank; ++index)
            rank_w[index] = tanhf(rank_w[index]);
        for (uint32_t index = 0; index < gate_rank; ++index)
            rank_g[index] = sigmoid(rank_g[index]);
        ProjectionJob second[4];
        size_t second_count = 0;
        second[second_count++] = low_rank_job(
            weights->w2, rank_w, decay, decay_rank, hidden_size);
        second[second_count++] = low_rank_job(
            weights->a2, rank_a, gate_a, a_rank, hidden_size);
        second[second_count++] = low_rank_job(
            weights->g2, rank_g, gate_g, gate_rank, hidden_size);
        if (use_value_mix)
            second[second_count++] = low_rank_job(
                weights->v2, rank_v, value_gate, value_rank, hidden_size);
        result = projection_batch(context, second, second_count);
    }
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index)
            decay[index] = expf(-0.606531f *
                sigmoid(decay[index] + half_to_float(weights->w0[index])));
        if (!use_value_mix) {
            memcpy(next_first_value, value,
                   (size_t)hidden_size * sizeof(float));
        } else {
            memcpy(next_first_value, first_value,
                   (size_t)hidden_size * sizeof(float));
            for (uint32_t index = 0; index < hidden_size; ++index) {
                float mix = sigmoid(
                    half_to_float(weights->v0[index]) + value_gate[index]
                );
                value[index] += (first_value[index] - value[index]) * mix;
            }
        }
    }
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index) {
            gate_a[index] = sigmoid(
                half_to_float(weights->a0[index]) + gate_a[index]
            );
        }
        for (uint32_t head = 0; head < heads; ++head) {
            float norm = 0.0f;
            uint32_t offset = head * head_size;
            for (uint32_t column = 0; column < head_size; ++column) {
                float scaled = key[offset + column] *
                    half_to_float(weights->k_k[offset + column]);
                norm += scaled * scaled;
            }
            norm = fmaxf(sqrtf(norm), 1.0e-12f);
            for (uint32_t column = 0; column < head_size; ++column) {
                uint32_t index = offset + column;
                float normalized = key[index] *
                    half_to_float(weights->k_k[index]) / norm;
                key[index] *= 1.0f +
                    (gate_a[index] - 1.0f) *
                    half_to_float(weights->k_a[index]);
                normalized_key[index] = normalized;
            }
        }
        result = rwkv7_metal_wkv_update(
            context, state, decay, normalized_key, gate_a, value, key,
            next_state,
            heads, head_size
        );
    }
    if (result == 0) {
        for (uint32_t head = 0; head < heads; ++head) {
            for (uint32_t row = 0; row < head_size; ++row) {
                uint32_t vector = head * head_size + row;
                float projected = 0.0f;
                for (uint32_t column = 0; column < head_size; ++column)
                    projected += next_state[
                        (head * head_size + row) * head_size + column
                    ] * receptance[head * head_size + column];
                decay[vector] = projected;
            }
        }
        group_norm(
            decay, weights->group_norm_weight,
            weights->group_norm_bias, heads, head_size, norm_epsilon
        );
        for (uint32_t head = 0; head < heads; ++head) {
            uint32_t offset = head * head_size;
            float sum = 0.0f;
            for (uint32_t k = 0; k < head_size; ++k)
                sum += receptance[offset + k] *
                    key[offset + k] *
                    half_to_float(weights->r_k[offset + k]);
            for (uint32_t column = 0; column < head_size; ++column) {
                uint32_t index = offset + column;
                decay[index] = (decay[index] + sum * value[index]) *
                    gate_g[index];
            }
        }
        result = projection_float(context, weights->output,
                            weights->output_type, decay,
                            attention_output, hidden_size, hidden_size);
    }
    return result;
}

void layer_norm_public(
    const float *input, const uint16_t *weight, const uint16_t *bias,
    float *output, uint32_t size, float epsilon
) {
    float mean = 0.0f;
    for (uint32_t index = 0; index < size; ++index)
        mean += input[index];
    mean /= (float)size;
    float variance = 0.0f;
    for (uint32_t index = 0; index < size; ++index) {
        float difference = input[index] - mean;
        variance += difference * difference;
    }
    variance /= (float)size;
    float inverse = 1.0f / sqrtf(variance + epsilon);
    for (uint32_t index = 0; index < size; ++index) {
        output[index] =
            (input[index] - mean) * inverse *
            half_to_float(weight[index]) +
            half_to_float(bias[index]);
    }
}

int rwkv7_metal_block(
    Rwkv7Metal *context,
    const Rwkv7BlockWeights *weights,
    const float *residual,
    const float *first_value,
    const float *previous_time,
    const float *previous_channel,
    const float *state,
    float *next_residual,
    float *next_first_value,
    float *next_time,
    float *next_channel,
    float *next_state,
    uint32_t hidden_size,
    uint32_t heads,
    uint32_t head_size,
    uint32_t intermediate_size,
    uint32_t decay_rank,
    uint32_t a_rank,
    uint32_t gate_rank,
    uint32_t value_rank,
    float norm_epsilon,
    int use_value_mix
) {
    if (!context || !weights || !residual || !first_value ||
        !previous_time || !previous_channel || !state || !next_residual ||
        !next_first_value || !next_time || !next_channel || !next_state ||
        hidden_size == 0 || intermediate_size == 0) {
        return failed("Invalid RWKV-7 block arguments", nil);
    }
    float *workspace = workspace_of(
        context->block_workspace,
        sizeof(context->block_workspace) / sizeof(float),
        (size_t)hidden_size * 5 + (size_t)intermediate_size
    );
    if (!workspace) return failed("Cannot allocate RWKV-7 block workspace",
                                  nil);
    float *normalized = workspace;
    float *attention_output = normalized + hidden_size;
    float *combined = attention_output + hidden_size;
    float *channel_normalized = combined + hidden_size;
    float *channel_mixed = channel_normalized + hidden_size;
    float *intermediate = channel_mixed + hidden_size;

    layer_norm_public(
        residual, weights->attention_norm_weight,
        weights->attention_norm_bias, normalized,
        hidden_size, norm_epsilon
    );
    int result = rwkv7_metal_time_mix(
        context, &weights->time_mix, normalized, first_value,
        previous_time, state, attention_output, next_first_value, next_state,
        hidden_size, heads, head_size, decay_rank, a_rank, gate_rank,
        value_rank, norm_epsilon, use_value_mix
    );
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index)
            combined[index] = residual[index] + attention_output[index];
        layer_norm_public(
            combined, weights->ffn_norm_weight, weights->ffn_norm_bias,
            channel_normalized, hidden_size, norm_epsilon
        );
        combine_mix(
            channel_normalized, previous_channel, weights->ffn_x_k,
            channel_mixed, hidden_size
        );
        ProjectionJob ffn[2] = {
            {weights->ffn_key, weights->ffn_key_type, 0, channel_mixed,
             intermediate, intermediate_size, hidden_size, 0},
            {weights->ffn_value, weights->ffn_value_type, 0, NULL,
             next_residual, hidden_size, intermediate_size, 1},
        };
        result = projection_batch(context, ffn, 2);
    }
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index)
            next_residual[index] += combined[index];
        memcpy(next_time, normalized,
               (size_t)hidden_size * sizeof(float));
        memcpy(next_channel, channel_normalized,
               (size_t)hidden_size * sizeof(float));
    }
    return result;
}

void rwkv7_metal_release(Rwkv7Metal *context) {
    if (!context) return;
    for (size_t index = 0; index < 7; ++index)
        context->state_buffers[index] = nil;
    context->projection_input = nil;
    context->projection_output = nil;
    context->file_buffer = nil;
    context->update = nil;
    context->gemv = nil;
    context->float_gemv = nil;
    context->transposed_gemv = nil;
    context->q8_gemv = nil;
    context->queue = nil;
    context->device = nil;
    moirae_unreserve(context, sizeof(*context));
}

uint64_t rwkv7_metal_reserved_bytes(const Rwkv7Metal *context) {
    if (!context) return 0;
    uint64_t total = moirae_page_round(sizeof(*context));
    for (size_t index = 0; index < 7; ++index)
        total += context->state_buffers[index].allocatedSize;
    return total + context->projection_input.allocatedSize +
           context->projection_output.allocatedSize;
}

int rwkv7_metal_reserve(
    Rwkv7Metal *context, uint32_t hidden_size, uint32_t intermediate_size,
    uint32_t heads, uint32_t head_size, uint32_t vocab_size
) {
    if (!context || hidden_size == 0 || heads == 0 || head_size == 0 ||
        hidden_size != heads * head_size ||
        hidden_size > RWKV7_MAX_HIDDEN ||
        intermediate_size > RWKV7_MAX_INTERMEDIATE ||
        vocab_size > RWKV7_MAX_VOCAB) {
        return failed("Invalid RWKV-7 reservation", nil);
    }
    const size_t matrix_bytes =
        (size_t)heads * head_size * head_size * sizeof(float);
    const size_t vector_bytes = (size_t)hidden_size * sizeof(float);
    const size_t sizes[7] = {
        matrix_bytes, vector_bytes, vector_bytes, vector_bytes,
        vector_bytes, vector_bytes, matrix_bytes
    };
    for (size_t index = 0; index < 7; ++index) {
        id<MTLBuffer> buffer = [context->device
            newBufferWithLength:sizes[index]
            options:MTLResourceStorageModeShared];
        if (!buffer) return failed("Cannot reserve RWKV-7 state buffer", nil);
        context->state_buffers[index] = buffer;
        context->state_buffer_lengths[index] = sizes[index];
    }
    /* A batch holds up to PROJECTION_BATCH_LIMIT jobs of the widest vector. */
    size_t widest = MAX(hidden_size, intermediate_size);
    size_t input = PROJECTION_BATCH_LIMIT * align_up(widest * sizeof(float));
    size_t output = PROJECTION_BATCH_LIMIT *
        align_up(MAX(widest, (size_t)vocab_size) * sizeof(float));
    if (reserve_arena(context, &context->projection_input,
                      &context->projection_input_length, input) != 0 ||
        reserve_arena(context, &context->projection_output,
                      &context->projection_output_length, output) != 0) {
        return failed("Cannot reserve RWKV-7 projection buffers", nil);
    }
    context->metrics.allocated_buffers = 0;
    return 0;
}

void rwkv7_metal_reset_metrics(Rwkv7Metal *context) {
    if (context) memset(&context->metrics, 0, sizeof(context->metrics));
}

Rwkv7MetalMetrics rwkv7_metal_metrics(const Rwkv7Metal *context) {
    Rwkv7MetalMetrics empty = {0};
    return context ? context->metrics : empty;
}
