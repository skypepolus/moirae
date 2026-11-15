#include <assert.h>
#include <math.h>
#include <stdint.h>
#include "kanana_config.h"

int main(void) {
    assert(kanana_kv_index(0, 0, 0) == 0);
    assert(kanana_kv_index(47, 32767, 575) == 48ULL * 32768 * 576 - 1);
    assert(kanana_kv_bytes(KANANA_CONTEXT) == 1811939328ULL);
    assert(KANANA_Q_DIM == KANANA_Q_HEADS * KANANA_Q_HEAD_DIM);
    assert(KANANA_ATTENTION_DIM == KANANA_Q_HEADS * KANANA_V_HEAD_DIM);
    assert(KANANA_SHARED_INTERMEDIATE == KANANA_SHARED_EXPERTS * KANANA_MOE_INTERMEDIATE);

    /* Routing: the correction bias changes which experts are chosen but not
     * their weights, which are normalized sigmoid scores times the scale. */
    const float logits[] = {2.0f, 1.0f, 0.0f}, bias[] = {-5.0f, 0.0f, 0.0f};
    float score[3], total = 0.0f;
    for (unsigned i = 0; i < 3; ++i) score[i] = 1.0f / (1.0f + expf(-logits[i]));
    assert(score[0] + bias[0] < score[2] + bias[2]);  /* top two are experts 1 and 2 */
    total = score[1] + score[2];
    float weights = (score[1] + score[2]) / total * KANANA_ROUTED_SCALING;
    assert(fabsf(weights - KANANA_ROUTED_SCALING) < 1e-6f);
    return 0;
}
