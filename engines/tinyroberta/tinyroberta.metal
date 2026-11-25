#include <metal_stdlib>
using namespace metal;

struct Shape { uint tokens; uint input; uint output; uint residual; };

kernel void embed(device const uint *ids [[buffer(0)]],
                  device const float *word [[buffer(1)]],
                  device const float *position [[buffer(2)]],
                  device const float *type [[buffer(3)]],
                  device float *out [[buffer(4)]],
                  constant uint &tokens [[buffer(5)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= tokens * 768) return;
    uint t = i / 768, d = i % 768;
    out[i] = word[ids[t] * 768 + d] + position[(t + 2) * 768 + d] + type[d];
}

kernel void dense(device const float *input [[buffer(0)]],
                  device const float *weight [[buffer(1)]],
                  device const float *bias [[buffer(2)]],
                  device float *out [[buffer(3)]],
                  constant Shape &shape [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= shape.tokens * shape.output) return;
    uint token = i / shape.output, col = i % shape.output;
    float sum = bias[col];
    for (uint j = 0; j < shape.input; ++j)
        sum += input[token * shape.input + j] * weight[col * shape.input + j];
    out[i] = sum;
}

kernel void norm(device const float *input [[buffer(0)]],
                 device const float *residual [[buffer(1)]],
                 device const float *gain [[buffer(2)]],
                 device const float *bias [[buffer(3)]],
                 device float *out [[buffer(4)]],
                 constant Shape &shape [[buffer(5)]],
                 uint token [[thread_position_in_grid]]) {
    if (token >= shape.tokens) return;
    uint base = token * 768;
    float mean = 0.0f;
    for (uint i = 0; i < 768; ++i)
        mean += input[base + i] + (shape.residual ? residual[base + i] : 0.0f);
    mean /= 768.0f;
    float variance = 0.0f;
    for (uint i = 0; i < 768; ++i) {
        float x = input[base + i] + (shape.residual ? residual[base + i] : 0.0f) - mean;
        variance += x * x;
    }
    float inv = rsqrt(variance / 768.0f + 1e-5f);
    for (uint i = 0; i < 768; ++i) {
        float x = input[base + i] + (shape.residual ? residual[base + i] : 0.0f);
        out[base + i] = (x - mean) * inv * gain[i] + bias[i];
    }
}

kernel void attention(device const float *q [[buffer(0)]],
                      device const float *k [[buffer(1)]],
                      device const float *v [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      constant uint &tokens [[buffer(4)]],
                      uint index [[thread_position_in_grid]]) {
    if (index >= tokens * 12) return;
    uint t = index / 12, head = index % 12;
    float scores[384];
    float maximum = -INFINITY;
    for (uint j = 0; j < tokens; ++j) {
        float value = 0.0f;
        for (uint d = 0; d < 64; ++d)
            value += q[t * 768 + head * 64 + d] * k[j * 768 + head * 64 + d];
        scores[j] = value * 0.125f;
        maximum = max(maximum, scores[j]);
    }
    float total = 0.0f;
    for (uint j = 0; j < tokens; ++j) {
        scores[j] = exp(scores[j] - maximum);
        total += scores[j];
    }
    for (uint d = 0; d < 64; ++d) {
        float value = 0.0f;
        for (uint j = 0; j < tokens; ++j)
            value += scores[j] * v[j * 768 + head * 64 + d];
        out[t * 768 + head * 64 + d] = value / total;
    }
}

kernel void gelu(device float *values [[buffer(0)]],
                 constant uint &count [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float x = values[i];
    values[i] = 0.5f * x * (1.0f + tanh(0.7978845608028654f *
                                       (x + 0.044715f * x * x * x)));
}
