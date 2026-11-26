#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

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
    id<MTLComputePipelineState> q8_gemv;
    id<MTLBuffer> file_buffer;
    id<MTLBuffer> projection_input;
    id<MTLBuffer> projection_output;
    void *file_mapping;
    size_t file_length;
    size_t projection_input_length;
    size_t projection_output_length;
    Rwkv7MetalMetrics metrics;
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

static int multiply_size(size_t count, size_t item_size, size_t *result) {
    if (count > SIZE_MAX / item_size) return -1;
    *result = count * item_size;
    return 0;
}

Rwkv7Metal *rwkv7_metal_init(const char *metallib_path) {
    if (!metallib_path) return NULL;
    Rwkv7Metal *context = calloc(1, sizeof(*context));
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
        vector_bytes, vector_bytes, vector_bytes
    };
    id<MTLBuffer> buffers[7] = {nil};
    for (NSUInteger index = 0; index < 6; ++index) {
        buffers[index] = [context->device
            newBufferWithBytes:inputs[index] length:sizes[index]
            options:MTLResourceStorageModeShared];
        if (!buffers[index]) {
            return failed("Cannot allocate RWKV-7 state input", nil);
        }
    }
    buffers[6] = [context->device newBufferWithLength:matrix_bytes
        options:MTLResourceStorageModeShared];
    if (!buffers[6]) {
        return failed("Cannot allocate RWKV-7 state output", nil);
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
    context->metrics.allocated_buffers += 7;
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

int projection_float(
    Rwkv7Metal *context, const void *weights, uint32_t type,
    const float *input, float *output, uint32_t rows, uint32_t columns
) {
    size_t weight_bytes = 0;
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    size_t weight_count = 0;
    if (multiply_size(rows, columns, &weight_count) < 0 ||
        (type == 1
            ? multiply_size(weight_count, sizeof(uint16_t), &weight_bytes)
            : multiply_size(weight_count / 32, 34, &weight_bytes)) < 0 ||
        multiply_size(columns, sizeof(float), &input_bytes) < 0 ||
        multiply_size(rows, sizeof(float), &output_bytes) < 0) {
        return failed("RWKV-7 float projection dimensions overflow", nil);
    }
    id<MTLBuffer> matrix = nil;
    NSUInteger matrix_offset = 0;
    uintptr_t mapping = (uintptr_t)context->file_mapping;
    uintptr_t weight_address = (uintptr_t)weights;
    if (context->file_buffer && weight_address >= mapping &&
        weight_address - mapping <= context->file_length &&
        weight_bytes <= context->file_length - (weight_address - mapping)) {
        matrix = context->file_buffer;
        matrix_offset = (NSUInteger)(weight_address - mapping);
    } else {
        matrix = [context->device
            newBufferWithBytes:weights length:weight_bytes
            options:MTLResourceStorageModeShared];
        context->metrics.allocated_buffers++;
    }
    if (!context->projection_input ||
        context->projection_input_length < input_bytes) {
        context->projection_input = [context->device
            newBufferWithLength:input_bytes
            options:MTLResourceStorageModeShared];
        context->projection_input_length = input_bytes;
        context->metrics.allocated_buffers++;
    }
    if (!context->projection_output ||
        context->projection_output_length < output_bytes) {
        context->projection_output = [context->device
            newBufferWithLength:output_bytes
            options:MTLResourceStorageModeShared];
        context->projection_output_length = output_bytes;
        context->metrics.allocated_buffers++;
    }
    id<MTLBuffer> vector = context->projection_input;
    id<MTLBuffer> result_buffer = context->projection_output;
    if (!matrix || !vector || !result_buffer) {
        return failed("Cannot allocate RWKV-7 float projection buffers", nil);
    }
    memcpy([vector contents], input, input_bytes);
    id<MTLCommandBuffer> command = [context->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        command ? [command computeCommandEncoder] : nil;
    if (!encoder) return failed("Cannot encode RWKV-7 float projection", nil);
    context->metrics.command_buffers++;
    [encoder setBuffer:matrix offset:matrix_offset atIndex:0];
    [encoder setBuffer:vector offset:0 atIndex:1];
    [encoder setBuffer:result_buffer offset:0 atIndex:2];
    struct {
        uint32_t rows;
        uint32_t columns;
    } params = {rows, columns};
    [encoder setBytes:&params length:sizeof(params) atIndex:7];
    id<MTLComputePipelineState> pipeline =
        type == 8 ? context->q8_gemv : context->float_gemv;
    [encoder setComputePipelineState:pipeline];
    NSUInteger width = MIN((NSUInteger)256,
        pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    context->metrics.dispatches++;
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        return failed("RWKV-7 float projection command failed",
                      command.error);
    }
    memcpy(output, [result_buffer contents], output_bytes);
    return 0;
}

static int transposed_projection(
    Rwkv7Metal *context, const uint16_t *weights, const float *input,
    float *output, uint32_t rows, uint32_t columns
) {
    size_t count = 0;
    if (multiply_size(rows, columns, &count) < 0) {
        return failed("RWKV-7 transposed projection dimensions overflow", nil);
    }
    uint16_t *transposed = malloc(count * sizeof(*transposed));
    if (!transposed) {
        return failed("Cannot allocate RWKV-7 transposed weights", nil);
    }
    for (uint32_t row = 0; row < columns; ++row) {
        for (uint32_t column = 0; column < rows; ++column) {
            transposed[(size_t)row * rows + column] =
                weights[(size_t)column * columns + row];
        }
    }
    int result = projection_float(
        context, transposed, 1, input, output, columns, rows
    );
    free(transposed);
    return result;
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
    float *storage = calloc(
        (size_t)hidden_size * 13 +
        (size_t)decay_rank + (size_t)a_rank +
        (size_t)gate_rank + (size_t)value_rank,
        sizeof(float)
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
    float *rank = normalized_key + hidden_size;

    combine_mix(x, previous, weights->x_r, xr, hidden_size);
    combine_mix(x, previous, weights->x_w, xw, hidden_size);
    combine_mix(x, previous, weights->x_k, xk, hidden_size);
    combine_mix(x, previous, weights->x_v, xv, hidden_size);
    combine_mix(x, previous, weights->x_a, xa, hidden_size);
    combine_mix(x, previous, weights->x_g, xg, hidden_size);
    int result = transposed_projection(
        context, weights->w1, xw, rank, hidden_size, decay_rank
    );
    if (result == 0) {
        for (uint32_t index = 0; index < decay_rank; ++index)
            rank[index] = tanhf(rank[index]);
        result = transposed_projection(
            context, weights->w2, rank, decay, decay_rank, hidden_size
        );
    }
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index)
            decay[index] = expf(-0.606531f *
                sigmoid(decay[index] + half_to_float(weights->w0[index])));
        result = projection_float(context, weights->receptance,
                            weights->receptance_type, xr, receptance,
                            hidden_size, hidden_size);
    }
    if (result == 0)
        result = projection_float(context, weights->key, weights->key_type,
                            xk, key,
                            hidden_size, hidden_size);
    if (result == 0)
        result = projection_float(context, weights->value,
                            weights->value_type, xv, value,
                            hidden_size, hidden_size);
    if (result == 0) {
        if (!use_value_mix) {
            memcpy(next_first_value, value,
                   (size_t)hidden_size * sizeof(float));
        } else {
            memcpy(next_first_value, first_value,
                   (size_t)hidden_size * sizeof(float));
            result = transposed_projection(
                context, weights->v1, xv, rank, hidden_size, value_rank
            );
            if (result == 0)
                result = transposed_projection(
                    context, weights->v2, rank, gate_g,
                    value_rank, hidden_size
                );
            for (uint32_t index = 0; result == 0 && index < hidden_size;
                 ++index) {
                float mix = sigmoid(
                    half_to_float(weights->v0[index]) + gate_g[index]
                );
                value[index] += (first_value[index] - value[index]) * mix;
            }
        }
    }
    if (result == 0)
        result = transposed_projection(
            context, weights->a1, xa, rank, hidden_size, a_rank
        );
    if (result == 0)
        result = transposed_projection(
            context, weights->a2, rank, gate_a, a_rank, hidden_size
        );
    if (result == 0)
        result = transposed_projection(
            context, weights->g1, xg, rank, hidden_size, gate_rank
        );
    if (result == 0) {
        for (uint32_t index = 0; index < gate_rank; ++index)
            rank[index] = sigmoid(rank[index]);
    }
    if (result == 0)
        result = transposed_projection(
            context, weights->g2, rank, gate_g, gate_rank, hidden_size
        );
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
            for (uint32_t column = 0; column < head_size; ++column) {
                uint32_t index = offset + column;
                float sum = 0.0f;
                for (uint32_t k = 0; k < head_size; ++k)
                    sum += receptance[offset + k] *
                        key[offset + k] *
                        half_to_float(weights->r_k[offset + k]);
                decay[index] = (decay[index] + sum * value[index]) *
                    gate_g[index];
            }
        }
        result = projection_float(context, weights->output,
                            weights->output_type, decay,
                            attention_output, hidden_size, hidden_size);
    }
    free(storage);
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
    float *workspace = calloc(
        (size_t)hidden_size * 5 + (size_t)intermediate_size, sizeof(float)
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
        result = projection_float(
            context, weights->ffn_key, weights->ffn_key_type,
            channel_mixed, intermediate,
            intermediate_size, hidden_size
        );
    }
    if (result == 0) {
        for (uint32_t index = 0; index < intermediate_size; ++index) {
            float value = fmaxf(intermediate[index], 0.0f);
            intermediate[index] = value * value;
        }
        result = projection_float(
            context, weights->ffn_value, weights->ffn_value_type,
            intermediate, next_residual,
            hidden_size, intermediate_size
        );
    }
    if (result == 0) {
        for (uint32_t index = 0; index < hidden_size; ++index)
            next_residual[index] += combined[index];
        memcpy(next_time, normalized,
               (size_t)hidden_size * sizeof(float));
        memcpy(next_channel, channel_normalized,
               (size_t)hidden_size * sizeof(float));
    }
    free(workspace);
    return result;
}

void rwkv7_metal_release(Rwkv7Metal *context) {
    free(context);
}

void rwkv7_metal_reset_metrics(Rwkv7Metal *context) {
    if (context) memset(&context->metrics, 0, sizeof(context->metrics));
}

Rwkv7MetalMetrics rwkv7_metal_metrics(const Rwkv7Metal *context) {
    Rwkv7MetalMetrics empty = {0};
    return context ? context->metrics : empty;
}
