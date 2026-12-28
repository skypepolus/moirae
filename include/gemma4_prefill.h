#ifndef GEMMA4_PREFILL_H
#define GEMMA4_PREFILL_H

#include <stdint.h>

#include "gemma4_config.h"
#include "gemma4_weights.h"

/*
 * Step 2a CPU oracle: FP16 prefill forward pass for the Gemma 4 31B text
 * tower. Single sequence, no KV cache, no decode loop. Weights come from
 * the FP16 AOT via gemma4_map_weights(); activations accumulate in fp32
 * (norms in fp32 per Gemma4RMSNorm). `num_layers` may be < GEMMA4_LAYERS
 * for partial parity checks (layers 0..5 include one full layer), but
 * logits are only meaningful when all 60 layers run. Full-cap prefill
 * and decode are the Metal engine's job (Step 2b).
 */

typedef struct {
    int n_tokens;
    int num_layers;   /* layers actually run, 1..GEMMA4_LAYERS */
    /* (num_layers + 1) * n_tokens * GEMMA4_HIDDEN fp32 values:
     * [0] = scaled embedding output, [l + 1] = hidden state after layer l. */
    float *hidden_states;
    /* GEMMA4_VOCAB fp32 values for the last position, final softcap applied. */
    float *logits;
} Gemma4PrefillOutput;

int gemma4_prefill_fp16(const Gemma4ModelWeights *model, const int32_t *tokens,
                        int n_tokens, int num_layers, Gemma4PrefillOutput *out);
void gemma4_prefill_free(Gemma4PrefillOutput *out);

#endif /* GEMMA4_PREFILL_H */