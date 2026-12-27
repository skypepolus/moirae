#include "rwkv7_metal.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>

#define HEADS 2
#define HEAD_SIZE 4
#define MATRIX_SIZE (HEADS * HEAD_SIZE * HEAD_SIZE)
#define VECTOR_SIZE (HEADS * HEAD_SIZE)

static void *read_fixture(
    const char *directory, const char *name, size_t expected_bytes
) {
    char path[PATH_MAX];
    assert(snprintf(path, sizeof(path), "%s/%s.bin",
                    directory, name) > 0);
    FILE *file = fopen(path, "rb");
    assert(file);
    void *data = malloc(expected_bytes);
    assert(data);
    assert(fread(data, 1, expected_bytes, file) == expected_bytes);
    assert(fgetc(file) == EOF);
    assert(fclose(file) == 0);
    return data;
}

static void run_time_mix_fixture(Rwkv7Metal *metal, const char *directory) {
    typedef struct {
        uint32_t hidden_size;
        uint32_t intermediate_size;
        uint32_t heads;
        uint32_t head_size;
        uint32_t decay_rank;
        uint32_t a_rank;
        uint32_t gate_rank;
        uint32_t value_rank;
        uint32_t use_value_mix;
        float norm_epsilon;
    } FixtureDimensions;
    FixtureDimensions dimensions;
    FILE *file = NULL;
    char path[PATH_MAX];
    assert(snprintf(path, sizeof(path), "%s/dimensions.bin",
                    directory) > 0);
    file = fopen(path, "rb");
    assert(file);
    assert(fread(&dimensions, sizeof(dimensions), 1, file) == 1);
    assert(fgetc(file) == EOF);
    assert(fclose(file) == 0);
    assert(dimensions.hidden_size ==
           dimensions.heads * dimensions.head_size);
    const size_t hidden_bytes =
        (size_t)dimensions.hidden_size * sizeof(float);
    const size_t matrix_bytes =
        (size_t)dimensions.heads * dimensions.head_size *
        dimensions.head_size * sizeof(float);

    float *x = read_fixture(directory, "x", hidden_bytes);
    float *first_value = read_fixture(directory, "first_value",
                                     hidden_bytes);
    float *previous = read_fixture(directory, "previous", hidden_bytes);
    float *state = read_fixture(directory, "state", matrix_bytes);
    float *expected_output = read_fixture(directory, "output", hidden_bytes);
    float *expected_next_first = read_fixture(directory, "next_first",
                                             hidden_bytes);
    float *expected_next_state = read_fixture(directory, "next_state",
                                              matrix_bytes);
    float *output = calloc(1, hidden_bytes);
    float *next_first = calloc(1, hidden_bytes);
    float *next_state = calloc(1, matrix_bytes);
    assert(output && next_first && next_state);

    #define FP16_WEIGHT(name, count) \
        uint16_t *name = read_fixture( \
            directory, #name, (size_t)(count) * sizeof(uint16_t))
    const uint32_t hidden = dimensions.hidden_size;
    const uint32_t decay_rank = dimensions.decay_rank;
    const uint32_t a_rank = dimensions.a_rank;
    const uint32_t gate_rank = dimensions.gate_rank;
    const uint32_t value_rank = dimensions.value_rank;
    FP16_WEIGHT(x_r, hidden);
    FP16_WEIGHT(x_w, hidden);
    FP16_WEIGHT(x_k, hidden);
    FP16_WEIGHT(x_v, hidden);
    FP16_WEIGHT(x_a, hidden);
    FP16_WEIGHT(x_g, hidden);
    FP16_WEIGHT(w0, hidden);
    FP16_WEIGHT(w1, hidden * decay_rank);
    FP16_WEIGHT(w2, decay_rank * hidden);
    FP16_WEIGHT(a0, hidden);
    FP16_WEIGHT(a1, hidden * a_rank);
    FP16_WEIGHT(a2, a_rank * hidden);
    FP16_WEIGHT(g1, hidden * gate_rank);
    FP16_WEIGHT(g2, gate_rank * hidden);
    FP16_WEIGHT(v0, hidden);
    FP16_WEIGHT(v1, hidden * value_rank);
    FP16_WEIGHT(v2, value_rank * hidden);
    FP16_WEIGHT(k_k, hidden);
    FP16_WEIGHT(k_a, hidden);
    FP16_WEIGHT(r_k, hidden);
    FP16_WEIGHT(receptance_weight, hidden * hidden);
    FP16_WEIGHT(key_weight, hidden * hidden);
    FP16_WEIGHT(value_weight, hidden * hidden);
    FP16_WEIGHT(ln_x_weight, hidden);
    FP16_WEIGHT(ln_x_bias, hidden);
    FP16_WEIGHT(output_weight, hidden * hidden);
    Rwkv7TimeMixWeights weights = {
        .x_r = x_r, .x_w = x_w, .x_k = x_k, .x_v = x_v,
        .x_a = x_a, .x_g = x_g, .w0 = w0, .w1 = w1, .w2 = w2,
        .a0 = a0, .a1 = a1, .a2 = a2,
        .g1 = g1, .g2 = g2, .v0 = v0, .v1 = v1, .v2 = v2,
        .k_k = k_k, .k_a = k_a, .r_k = r_k,
        .receptance = receptance_weight, .key = key_weight,
        .value = value_weight, .group_norm_weight = ln_x_weight,
        .group_norm_bias = ln_x_bias, .output = output_weight,
    };
    assert(rwkv7_metal_time_mix(
        metal, &weights, x, first_value, previous, state, output,
        next_first, next_state, hidden, dimensions.heads,
        dimensions.head_size, decay_rank, a_rank, gate_rank, value_rank,
        dimensions.norm_epsilon, (int)dimensions.use_value_mix
    ) == 0);
    for (size_t index = 0; index < hidden; ++index) {
        assert(fabsf(output[index] - expected_output[index]) <= 2.0e-3f);
        assert(fabsf(next_first[index] - expected_next_first[index]) <=
               2.0e-3f);
    }
    float state_max_difference = 0.0f;
    size_t state_max_index = 0;
    for (size_t index = 0;
         index < matrix_bytes / sizeof(float); ++index) {
        float difference =
            fabsf(next_state[index] - expected_next_state[index]);
        if (difference > state_max_difference) {
            state_max_difference = difference;
            state_max_index = index;
        }
    }
    if (state_max_difference > 2.0e-3f) {
        fprintf(stderr, "RWKV-7 state mismatch index=%zu max_diff=%g "
                "actual=%g expected=%g\n", state_max_index,
                state_max_difference, next_state[state_max_index],
                expected_next_state[state_max_index]);
    }
    assert(state_max_difference <= 2.0e-3f);
    #undef FP16_WEIGHT
    if (access(directory, F_OK) == 0) {
        float *block_residual = read_fixture(
            directory, "block_input", hidden_bytes
        );
        float *previous_channel = read_fixture(
            directory, "previous_channel", hidden_bytes
        );
        float *expected_block_output = read_fixture(
            directory, "block_output", hidden_bytes
        );
        float *expected_next_channel = read_fixture(
            directory, "next_channel", hidden_bytes
        );
        float *block_output = calloc(1, hidden_bytes);
        float *next_channel = calloc(1, hidden_bytes);
        float *next_time = calloc(1, hidden_bytes);
        assert(block_output && next_channel && next_time);
        #define LOAD_BLOCK_WEIGHT(name, count) \
            uint16_t *name = read_fixture( \
                directory, #name, (size_t)(count) * sizeof(uint16_t))
        LOAD_BLOCK_WEIGHT(attn_norm_weight, hidden);
        LOAD_BLOCK_WEIGHT(attn_norm_bias, hidden);
        LOAD_BLOCK_WEIGHT(ffn_norm_weight, hidden);
        LOAD_BLOCK_WEIGHT(ffn_norm_bias, hidden);
        LOAD_BLOCK_WEIGHT(ffn_x_k, hidden);
        LOAD_BLOCK_WEIGHT(ffn_key_weight, hidden * dimensions.intermediate_size);
        LOAD_BLOCK_WEIGHT(ffn_value_weight, hidden * dimensions.intermediate_size);
        Rwkv7BlockWeights block_weights = {
            .time_mix = weights,
            .attention_norm_weight = attn_norm_weight,
            .attention_norm_bias = attn_norm_bias,
            .ffn_norm_weight = ffn_norm_weight,
            .ffn_norm_bias = ffn_norm_bias,
            .ffn_x_k = ffn_x_k,
            .ffn_key = ffn_key_weight,
            .ffn_value = ffn_value_weight,
        };
        assert(rwkv7_metal_block(
            metal, &block_weights, block_residual, first_value, previous,
            previous_channel, state, block_output, next_first, next_time,
            next_channel, next_state, hidden, dimensions.heads,
            dimensions.head_size, dimensions.intermediate_size,
            decay_rank, a_rank, gate_rank, value_rank,
            dimensions.norm_epsilon, (int)dimensions.use_value_mix
        ) == 0);
        for (size_t index = 0; index < hidden; ++index) {
            assert(fabsf(block_output[index] -
                         expected_block_output[index]) <= 2.0e-3f);
            assert(fabsf(next_channel[index] -
                         expected_next_channel[index]) <= 2.0e-3f);
        }
        puts("RWKV-7 full-block channel-mix parity passed");
        #undef LOAD_BLOCK_WEIGHT
    }
}

static void reference(
    const float *state,
    const float *decay,
    const float *normalized_key,
    const float *gate_a,
    const float *value,
    const float *key,
    float *output
) {
    for (int h = 0; h < HEADS; ++h) {
        for (int row = 0; row < HEAD_SIZE; ++row) {
            for (int column = 0; column < HEAD_SIZE; ++column) {
                const int matrix_offset =
                    h * HEAD_SIZE * HEAD_SIZE;
                const int vector_offset = h * HEAD_SIZE;
                float anti_update = 0.0f;
                for (int k = 0; k < HEAD_SIZE; ++k) {
                    anti_update +=
                        state[matrix_offset + row * HEAD_SIZE + k] *
                        (-normalized_key[vector_offset + k]) *
                        normalized_key[vector_offset + column] *
                        gate_a[vector_offset + column];
                }
                const int cell =
                    matrix_offset + row * HEAD_SIZE + column;
                output[cell] =
                    state[cell] * decay[vector_offset + column] +
                    anti_update +
                    value[vector_offset + row] *
                    key[vector_offset + column];
            }
        }
    }
}

static void compare(
    const float *actual, const float *expected, size_t count
) {
    for (size_t index = 0; index < count; ++index) {
        assert(isfinite(actual[index]));
        const float difference = fabsf(actual[index] - expected[index]);
        assert(difference <= 2.0e-5f);
    }
}

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    Rwkv7Metal *metal = rwkv7_metal_init(argv[1]);
    assert(metal);

    float state[MATRIX_SIZE];
    float decay[VECTOR_SIZE];
    float normalized_key[VECTOR_SIZE];
    float gate_a[VECTOR_SIZE];
    float value[VECTOR_SIZE];
    float key[VECTOR_SIZE];
    float expected[MATRIX_SIZE];
    float actual[MATRIX_SIZE];
    for (int i = 0; i < MATRIX_SIZE; ++i) {
        state[i] = (float)(i - 16) * 0.03125f;
    }
    for (int i = 0; i < VECTOR_SIZE; ++i) {
        decay[i] = 0.45f + 0.03125f * (float)i;
        normalized_key[i] = -0.3f + 0.08f * (float)i;
        gate_a[i] = 0.1f + 0.07f * (float)i;
        value[i] = (float)(i % 3) - 0.75f;
        key[i] = 0.125f * (float)(i - 2);
    }

    for (int step = 0; step < 8; ++step) {
        reference(
            state, decay, normalized_key, gate_a, value, key, expected
        );
        assert(rwkv7_metal_wkv_update(
            metal, state, decay, normalized_key, gate_a, value, key,
            actual, HEADS, HEAD_SIZE
        ) == 0);
        compare(actual, expected, MATRIX_SIZE);
        memcpy(state, actual, sizeof(state));
    }

    memset(state, 0, sizeof(state));
    reference(state, decay, normalized_key, gate_a, value, key, expected);
    assert(rwkv7_metal_wkv_update(
        metal, state, decay, normalized_key, gate_a, value, key,
        actual, HEADS, HEAD_SIZE
    ) == 0);
    compare(actual, expected, MATRIX_SIZE);

    float serialized[MATRIX_SIZE];
    memcpy(serialized, actual, sizeof(serialized));
    float resumed[MATRIX_SIZE];
    assert(rwkv7_metal_wkv_update(
        metal, serialized, decay, normalized_key, gate_a, value, key,
        resumed, HEADS, HEAD_SIZE
    ) == 0);
    reference(
        actual, decay, normalized_key, gate_a, value, key, expected
    );
    compare(resumed, expected, MATRIX_SIZE);

    const uint16_t one = 0x3c00;
    const uint16_t two = 0x4000;
    uint16_t weights[] = {
        one, two, one, two,
        two, one, two, one,
        one, one, two, two,
    };
    uint16_t input[] = {one, one, two, two};
    float projected[3];
    assert(rwkv7_metal_fp16_gemv(
        metal, weights, input, projected, 3, 4
    ) == 0);
    const float expected_projection[] = {9.0f, 9.0f, 10.0f};
    compare(projected, expected_projection, 3);

    const uint64_t benchmark_start = mach_absolute_time();
    for (int iteration = 0; iteration < 100; ++iteration) {
        assert(rwkv7_metal_wkv_update(
            metal, state, decay, normalized_key, gate_a, value, key,
            actual, HEADS, HEAD_SIZE
        ) == 0);
        memcpy(state, actual, sizeof(state));
    }
    const uint64_t benchmark_stop = mach_absolute_time();
    mach_timebase_info_data_t timebase = {0};
    mach_timebase_info(&timebase);
    const double nanoseconds =
        (double)(benchmark_stop - benchmark_start) *
        (double)timebase.numer / (double)timebase.denom;
    printf("RWKV-7 100 state updates: %.3f ms\n",
           nanoseconds / 1.0e6);

    if (argc == 3) {
        run_time_mix_fixture(metal, argv[2]);
        puts("RWKV-7 real-block time-mix parity passed");
    }

    rwkv7_metal_release(metal);
    puts("RWKV-7 Metal state and GEMV parity passed");
    return 0;
}
