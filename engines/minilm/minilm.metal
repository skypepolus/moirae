#include <metal_stdlib>
using namespace metal;

struct Shape { uint tokens; uint input; uint output; uint residual; uint stride; uint batch; };

kernel void embed(device const uint *ids [[buffer(0)]],
                  device const float *word [[buffer(1)]],
                  device const float *position [[buffer(2)]],
                  device const float *type [[buffer(3)]],
                  device float *out [[buffer(4)]],
                  constant uint &tokens [[buffer(5)]],
                  constant uint &stride [[buffer(6)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= tokens * 384) return;
    uint t = i / 384, d = i % 384, position_id = t % stride;
    out[i] = word[ids[t] * 384 + d] + position[position_id * 384 + d] + type[d];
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
    uint base = token * 384;
    float mean = 0.0f;
    for (uint i = 0; i < 384; ++i)
        mean += input[base + i] + (shape.residual ? residual[base + i] : 0.0f);
    mean /= 384.0f;
    float variance = 0.0f;
    for (uint i = 0; i < 384; ++i) {
        float x = input[base + i] + (shape.residual ? residual[base + i] : 0.0f) - mean;
        variance += x * x;
    }
    float inv = rsqrt(variance / 384.0f + 1e-12f);
    for (uint i = 0; i < 384; ++i) {
        float x = input[base + i] + (shape.residual ? residual[base + i] : 0.0f);
        out[base + i] = (x - mean) * inv * gain[i] + bias[i];
    }
}

kernel void attention(device const float *q [[buffer(0)]],
                      device const float *k [[buffer(1)]],
                      device const float *v [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      device const uint *lengths [[buffer(4)]],
                      constant Shape &shape [[buffer(5)]],
                      uint index [[thread_position_in_grid]]) {
    if (index >= shape.tokens * 12) return;
    uint t = index / 12, head = index % 12;
    uint batch = t / shape.stride, position = t % shape.stride;
    if (position >= lengths[batch] || batch >= shape.batch) return;
    float scores[256];
    float maximum = -INFINITY;
    for (uint j = 0; j < lengths[batch]; ++j) {
        float value = 0.0f;
        for (uint d = 0; d < 32; ++d)
            value += q[t * 384 + head * 32 + d] *
                     k[(batch * shape.stride + j) * 384 + head * 32 + d];
        scores[j] = value * 0.1767766952966369f;
        maximum = max(maximum, scores[j]);
    }
    float total = 0.0f;
    for (uint j = 0; j < lengths[batch]; ++j) {
        scores[j] = exp(scores[j] - maximum);
        total += scores[j];
    }
    for (uint d = 0; d < 32; ++d) {
        float value = 0.0f;
        for (uint j = 0; j < lengths[batch]; ++j)
            value += scores[j] *
                     v[(batch * shape.stride + j) * 384 + head * 32 + d];
        out[t * 384 + head * 32 + d] = value / total;
    }
}

kernel void gelu(device float *values [[buffer(0)]],
                 constant uint &count [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float x = values[i];
    float z = x * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * abs(z));
    float polynomial = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                          - 0.284496736f) * t + 0.254829592f) * t);
    float error_function = sign(z) * (1.0f - polynomial * exp(-z * z));
    values[i] = 0.5f * x * (1.0f + error_function);
}

kernel void mean_pool(device const float *input [[buffer(0)]],
                      device float *out [[buffer(1)]],
                      device const uint *lengths [[buffer(2)]],
                      constant Shape &shape [[buffer(3)]],
                      uint index [[thread_position_in_grid]]) {
    if (index >= shape.batch * 384) return;
    uint batch = index / 384, d = index % 384;
    float sum = 0.0f;
    for (uint t = 0; t < lengths[batch]; ++t)
        sum += input[(batch * shape.stride + t) * 384 + d];
    out[index] = sum / float(lengths[batch]);
}
