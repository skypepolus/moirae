#ifndef GEMMA4_FORWARD_H
#define GEMMA4_FORWARD_H

#include <math.h>
#include <stdint.h>

#include "gemma4_config.h"
#include "gemma4_layer.h"

/*
 * Pure math helpers for the Gemma 4 31B text forward pass, shared by the
 * Step 2a CPU oracle (engines/gemma-4-31b/backend/gemma4_forward_cpu.c)
 * and the unit tests. All norms run in fp32 per Gemma4RMSNorm; matrices
 * are FP16 in the AOT and decoded through gemma4_half_to_float().
 */

/* Decode one IEEE-754 binary16 value to float. Handles normals,
 * subnormals, infinities and NaNs. */
static inline float gemma4_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign; /* signed zero */
        } else {
            /* Subnormal: normalize into a normal float. */
            exp = 1;
            while ((frac & 0x400u) == 0) {
                frac <<= 1;
                exp--;
            }
            frac &= ~0x400u;
            bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13); /* inf or NaN */
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

/* RMSNorm over the last dimension: x * rsqrt(mean(x^2) + eps) * weight,
 * in fp32. `weight` may be NULL for the weightless v_norm. */
static inline void gemma4_rmsnorm(const float *x, const float *weight, int n,
                                  float eps, float *out) {
    double sum_sq = 0.0;
    for (int i = 0; i < n; i++) sum_sq += (double)x[i] * (double)x[i];
    float scale = (float)(1.0 / sqrt(sum_sq / (double)n + (double)eps));
    for (int i = 0; i < n; i++)
        out[i] = x[i] * scale * (weight ? weight[i] : 1.0f);
}

/* gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3))). */
static inline float gemma4_gelu_tanh(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2 / pi) */
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

/* cos/sin for one position of one layer, laid out as HF does:
 * emb = cat((freqs, freqs)) with freqs[i] = pos * inv_freq[i]. The NoPE
 * tail of full layers has inv_freq 0, so cos = 1 and sin = 0 there. */
static inline void gemma4_rope_cos_sin(int layer, int pos, float *cos, float *sin) {
    int half = gemma4_rope_inv_freq_count(layer);
    for (int i = 0; i < half; i++) {
        float angle = (float)pos * gemma4_rope_inv_freq(layer, i);
        float c = cosf(angle);
        float s = sinf(angle);
        cos[i] = c;
        cos[i + half] = c;
        sin[i] = s;
        sin[i + half] = s;
    }
}

/* Apply RoPE to one head vector in place, HF rotate_half convention:
 * out = x * cos + rotate_half(x) * sin, where rotate_half swaps the two
 * halves with a sign flip on the second. */
static inline void gemma4_apply_rope(float *head, const float *cos, const float *sin,
                                     int head_dim) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float x0 = head[i];
        float x1 = head[i + half];
        head[i] = x0 * cos[i] - x1 * sin[i];
        head[i + half] = x1 * cos[i + half] + x0 * sin[i + half];
    }
}

/* Causal mask plus the sliding-window overlay, pinned against HF's
 * `sliding_window_overlay`: kv_idx > q_idx - sliding_window (exclusive
 * lower bound, so a sliding query sees exactly `sliding_window` keys:
 * q_idx - window + 1 .. q_idx). Full layers see every kv_idx <= q_idx. */
static inline int gemma4_attention_allowed(int layer, int q_pos, int kv_pos) {
    if (kv_pos > q_pos) return 0;
    if (!GEMMA4_IS_FULL(layer) && kv_pos <= q_pos - GEMMA4_SLIDING_WINDOW) return 0;
    return 1;
}

/* Final-logit softcap: tanh(logit / 30) * 30. */
static inline float gemma4_softcap(float logit) {
    return tanhf(logit / GEMMA4_FINAL_LOGIT_SOFCAP) * GEMMA4_FINAL_LOGIT_SOFCAP;
}

#endif /* GEMMA4_FORWARD_H */