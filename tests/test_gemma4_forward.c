/* Unit tests for the Gemma 4 31B forward-pass math helpers
 * (include/gemma4_forward.h). No model files needed. */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gemma4_forward.h"

static int failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                    \
        }                                                                  \
    } while (0)

#define CHECK_CLOSE(got, want, tol)                                        \
    do {                                                                   \
        double _g = (got), _w = (want);                                    \
        if (fabs(_g - _w) > (tol)) {                                       \
            fprintf(stderr, "FAIL %s:%d: got %.9g want %.9g (tol %.3g)\n", \
                    __FILE__, __LINE__, _g, _w, (double)(tol));            \
            failures++;                                                    \
        }                                                                  \
    } while (0)

static void test_half_to_float(void) {
    CHECK(gemma4_half_to_float(0x3c00) == 1.0f);
    CHECK(gemma4_half_to_float(0xbc00) == -1.0f);
    CHECK(gemma4_half_to_float(0x4000) == 2.0f);
    CHECK_CLOSE(gemma4_half_to_float(0x3555), 0.333251953125, 1e-7);
    CHECK_CLOSE(gemma4_half_to_float(0x0001), 5.96046448e-08, 1e-12); /* 2^-24 */
    CHECK_CLOSE(gemma4_half_to_float(0x0400), 6.103515625e-05, 1e-10); /* 2^-14, smallest normal */
    CHECK(gemma4_half_to_float(0x0000) == 0.0f);
    CHECK(isinf(gemma4_half_to_float(0x7c00)));
    CHECK(isnan(gemma4_half_to_float(0x7e00)));
    CHECK(signbit(gemma4_half_to_float(0x8000)));
}

static void test_rmsnorm(void) {
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float w[4] = {2.0f, 1.0f, 0.5f, 1.0f};
    float out[4];
    float scale = 1.0f / sqrtf(7.5f + 1e-6f); /* mean(x^2) = 30/4 */
    gemma4_rmsnorm(x, w, 4, 1e-6f, out);
    CHECK_CLOSE(out[0], 1.0f * scale * 2.0f, 1e-6);
    CHECK_CLOSE(out[1], 2.0f * scale * 1.0f, 1e-6);
    CHECK_CLOSE(out[2], 3.0f * scale * 0.5f, 1e-6);
    CHECK_CLOSE(out[3], 4.0f * scale * 1.0f, 1e-6);

    /* Weightless v_norm: identical to an all-ones weight. */
    float ones[4] = {1, 1, 1, 1};
    float out_weightless[4], out_ones[4];
    gemma4_rmsnorm(x, NULL, 4, 1e-6f, out_weightless);
    gemma4_rmsnorm(x, ones, 4, 1e-6f, out_ones);
    CHECK(memcmp(out_weightless, out_ones, sizeof(out_ones)) == 0);
}

static void test_gelu_tanh(void) {
    CHECK(gemma4_gelu_tanh(0.0f) == 0.0f);
    CHECK_CLOSE(gemma4_gelu_tanh(1.0f), 0.84119199, 1e-6);
    CHECK_CLOSE(gemma4_gelu_tanh(-1.0f), -0.15880801, 1e-6);
    CHECK_CLOSE(gemma4_gelu_tanh(10.0f), 10.0f, 1e-4);
}

static void test_rope(void) {
    float cos[512], sin[512];
    float head[512];

    /* Position 0: identity for both layer types. */
    gemma4_rope_cos_sin(0, 0, cos, sin);
    gemma4_rope_cos_sin(5, 0, cos, sin);
    for (int i = 0; i < 512; i++) {
        CHECK(cos[i] == 1.0f);
        CHECK(sin[i] == 0.0f);
    }

    /* Sliding layer at position 1: every pair rotates. */
    gemma4_rope_cos_sin(0, 1, cos, sin);
    CHECK(sin[0] != 0.0f);          /* pair 0 rotates */
    CHECK_CLOSE(cos[0], cos[128], 0.0); /* duplicated halves */
    CHECK_CLOSE(sin[0], sin[128], 0.0);
    for (int i = 0; i < 256; i++) {
        head[i] = 1.0f;
        head[i + 256] = 0.0f;
    }
    gemma4_apply_rope(head, cos, sin, 256);
    CHECK(head[0] != 1.0f); /* rotated */

    /* Full layer at position 1: first 64 pairs rotate, last 192 pairs
     * (NoPE) pass through unchanged. */
    gemma4_rope_cos_sin(5, 1, cos, sin);
    for (int i = 64; i < 256; i++) {
        CHECK(cos[i] == 1.0f);
        CHECK(sin[i] == 0.0f);
    }
    CHECK(sin[0] != 0.0f);
    for (int i = 0; i < 512; i++) {
        head[i] = (float)(i % 7) - 3.0f;
    }
    float before[512];
    memcpy(before, head, sizeof(before));
    gemma4_apply_rope(head, cos, sin, 512);
    for (int i = 128; i < 256; i++) CHECK(head[i] == before[i]);      /* NoPE tail, first half */
    for (int i = 384; i < 512; i++) CHECK(head[i] == before[i]);      /* NoPE tail, second half */
    CHECK(head[0] != before[0]); /* rotated half changes */
}

static void test_attention_allowed(void) {
    /* Full layer: plain causal. */
    CHECK(gemma4_attention_allowed(5, 0, 0) == 1);
    CHECK(gemma4_attention_allowed(5, 0, 1) == 0);
    CHECK(gemma4_attention_allowed(5, 10, 10) == 1);
    CHECK(gemma4_attention_allowed(5, 10, 11) == 0);
    /* Sliding window: HF overlay kv_idx > q_idx - window (exclusive), so
     * query 1024 sees keys 1..1024 (1024 keys), not key 0. */
    CHECK(gemma4_attention_allowed(0, 1023, 0) == 1);
    CHECK(gemma4_attention_allowed(0, 1024, 0) == 0);
    CHECK(gemma4_attention_allowed(0, 1024, 1) == 1);
    CHECK(gemma4_attention_allowed(0, 2048, 1025) == 1);
    CHECK(gemma4_attention_allowed(0, 2048, 1024) == 0);
    CHECK(gemma4_attention_allowed(0, 3, 4) == 0);
}

static void test_softcap(void) {
    CHECK(gemma4_softcap(0.0f) == 0.0f);
    CHECK_CLOSE(gemma4_softcap(30.0f), 30.0f * tanhf(1.0f), 1e-5);
    CHECK(gemma4_softcap(1e6f) <= 30.0f); /* tanhf saturates to exactly 1.0 */
    CHECK(gemma4_softcap(1e6f) > 29.0f);
    CHECK(gemma4_softcap(-1e6f) >= -30.0f);
    CHECK(gemma4_softcap(-1e6f) < -29.0f);
    CHECK(gemma4_softcap(2.0f) > gemma4_softcap(1.0f));
}

int main(void) {
    test_half_to_float();
    test_rmsnorm();
    test_gelu_tanh();
    test_rope();
    test_attention_allowed();
    test_softcap();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_gemma4_forward: all checks passed\n");
    return 0;
}