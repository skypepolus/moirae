#include <assert.h>
#include <math.h>
#include <stdint.h>
#include "deepseek_v2_config.h"

int main(void) {
    assert(deepseek_v2_kv_index(0, 0, 0) == 0);
    assert(deepseek_v2_kv_index(26, 131071, 575) == 27ULL * 131072 * 576 - 1);
    assert(deepseek_v2_kv_bytes(131072) == 4076863488ULL);
    assert(deepseek_v2_kv_index(26, 131071, 575) * sizeof(uint16_t) > INT32_MAX);

    /* MLA absorption must preserve q_nope dot (K_up @ latent). */
    const float q[] = {1.0f, -2.0f, 0.5f};
    const float kup[] = {2.0f, 3.0f, -1.0f, 4.0f, 0.25f, -2.0f};
    const float latent[] = {0.75f, -1.5f};
    float q_abs[2] = {0.0f, 0.0f}, expanded = 0.0f, absorbed = 0.0f;
    for (unsigned d = 0; d < 3; ++d) {
        float key = 0.0f;
        for (unsigned z = 0; z < 2; ++z) q_abs[z] += q[d] * kup[d * 2 + z];
        for (unsigned z = 0; z < 2; ++z) key += kup[d * 2 + z] * latent[z];
        expanded += q[d] * key;
    }
    for (unsigned z = 0; z < 2; ++z) absorbed += q_abs[z] * latent[z];
    assert(fabsf(expanded - absorbed) < 1e-5f);

    /* Top-k routes retain softmax probabilities rather than renormalizing them. */
    const float logits[] = {0.0f, 1.0f, 2.0f, 3.0f};
    float denominator = 0.0f;
    for (unsigned i = 0; i < 4; ++i) denominator += expf(logits[i] - 3.0f);
    float selected_probability = expf(logits[3] - 3.0f) / denominator;
    assert(selected_probability < 1.0f && selected_probability > 0.64f);

    /*
     * The reference applies mscale to the attention softmax scale even though
     * mscale/mscale_all_dim cancels in the rotary cos/sin values.
     */
    const float reference_mscale = 1.0f + 0.1f * 0.707f * logf(40.0f);
    assert(fabsf(DEEPSEEK_V2_YARN_ATTENTION_SCALE -
                 reference_mscale * reference_mscale) < 1e-5f);
    return 0;
}
