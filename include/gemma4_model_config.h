#ifndef GEMMA4_MODEL_CONFIG_H
#define GEMMA4_MODEL_CONFIG_H

#include <stdint.h>

/*
 * Compile-time configuration for the Gemma 4 31B backend
 * (engines/gemma-4-31b/backend/gemma4_backend.c). Included before
 * qwen_session.h so these definitions win over qwen_model_config.h's
 * defaults. The session protocol itself is shared; only the model
 * identity, context cap and stop tokens are Gemma's.
 */

#ifndef MOIRAE_MODEL_ID
#define MOIRAE_MODEL_ID "gemma-4-31b"
#endif

#ifndef MOIRAE_MODEL_AOT_ROOT
#define MOIRAE_MODEL_AOT_ROOT "gemma-4/31b"
#endif

/* Step 1 policy: the engine starts with an 8192-token cap (native is
 * 262144) until KV-cache tests pass. */
#ifndef MOIRAE_CONTEXT_LIMIT
#define MOIRAE_CONTEXT_LIMIT 8192u
#endif

#ifndef MOIRAE_ACTIVE_CONTEXT_LIMIT
#define MOIRAE_ACTIVE_CONTEXT_LIMIT MOIRAE_CONTEXT_LIMIT
#endif

#ifndef MOIRAE_RMS_NORM_EPS
#define MOIRAE_RMS_NORM_EPS 1e-6f
#endif

/* Gemma 4 text: eos = 1, bos = 2, pad = 0. <end_of_turn> is the eos
 * token, so there is no separate alt EOS; both stop checks use 1. */
#ifndef MOIRAE_EOS_TOKEN
#define MOIRAE_EOS_TOKEN 1u
#endif

#ifndef MOIRAE_ALT_EOS_TOKEN
#define MOIRAE_ALT_EOS_TOKEN 1u
#endif

#ifndef MOIRAE_PREFILL_CHUNK_LIMIT
#define MOIRAE_PREFILL_CHUNK_LIMIT 2048u
#endif

#ifndef MOIRAE_METALLIB_PATH
#define MOIRAE_METALLIB_PATH "build/gemma-4-31b/q8_0/gemma4_kernels.metallib"
#endif

#ifndef MOIRAE_WEIGHTS_ENV
#define MOIRAE_WEIGHTS_ENV "MOIRAE_GEMMA4_WEIGHTS"
#endif

/* Sampling defaults for gemma-4-31B-it; override with -D (the Makefile
 * SAMPLING variable) exactly as for the other engines. */
#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE 1.0
#endif

#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 0.95
#endif

#ifndef MOIRAE_TOP_K
#define MOIRAE_TOP_K 0
#endif

#ifndef MOIRAE_REPETITION_PENALTY
#define MOIRAE_REPETITION_PENALTY 1.0
#endif

#endif /* GEMMA4_MODEL_CONFIG_H */