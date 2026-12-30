#ifndef GEMMA4_CONFIG_H
#define GEMMA4_CONFIG_H

/*
 * Frozen text-only dimensions of google/gemma-4-31B-it
 * (revision 842da3794eaa0b77d5f08bae87a17459d91ff475), shared by the C
 * backend and the Metal kernels of engines/gemma-4-31b. See
 * engines/gemma-4-31b/SPEC.md for the formula-level freeze this header
 * encodes. The AOT manifest produced by
 * ananke/tools/gemma4_export/convert_safetensors_aot.py is the source of
 * truth for tensor names and shapes; this header must agree with it.
 *
 * Layer pattern: layers 5, 11, ..., 59 (every sixth, 0-based) are
 * full_attention; the other 50 are sliding_attention with a 1024-token
 * window. GEMMA4_IS_FULL encodes exactly that pattern for this pinned
 * checkpoint; tests/test_gemma4_config.py asserts the pattern against
 * the upstream config.json so a pattern change cannot slip in silently.
 */

#define GEMMA4_LAYERS 60
#define GEMMA4_HIDDEN 5376
#define GEMMA4_MLP 21504
#define GEMMA4_VOCAB 262144
#define GEMMA4_HEADS 32

#define GEMMA4_SLIDING_HEAD_DIM 256
#define GEMMA4_FULL_HEAD_DIM 512
#define GEMMA4_SLIDING_KV_HEADS 16
#define GEMMA4_FULL_KV_HEADS 4

#define GEMMA4_SLIDING_WINDOW 1024
#define GEMMA4_RMS_EPS 1e-6f
#define GEMMA4_FINAL_LOGIT_SOFCAP 30.0f
/* Attention scores are scaled by 1.0, not 1/sqrt(head_dim). */
#define GEMMA4_ATTENTION_SCALE 1.0f

/* Embeddings are scaled by sqrt(hidden_size) at lookup time. */
#define GEMMA4_EMBED_SCALE 73.32121111929344f

/* Native max_position_embeddings; the engine starts with a smaller cap
 * (see GEMMA4_INITIAL_CONTEXT_CAP) until KV-cache tests pass. */
#define GEMMA4_NATIVE_MAX_POSITION 262144
#define GEMMA4_INITIAL_CONTEXT_CAP 8192

#define GEMMA4_SLIDING_ROPE_THETA 10000.0f
#define GEMMA4_FULL_ROPE_THETA 1000000.0f
#define GEMMA4_FULL_PARTIAL_ROTARY_FACTOR 0.25f
/* Full-attention RoPE rotates only the first 64 of 256 head pairs;
 * the remaining 192 pairs have zero inverse frequency (NoPE). */
#define GEMMA4_FULL_ROTATED_PAIRS 64
#define GEMMA4_FULL_NOPE_PAIRS 192

#define GEMMA4_IS_FULL(layer) (((layer) % 6) == 5)
#define GEMMA4_HEAD_DIM(layer) (GEMMA4_IS_FULL(layer) ? GEMMA4_FULL_HEAD_DIM : GEMMA4_SLIDING_HEAD_DIM)
#define GEMMA4_KV_HEADS(layer) (GEMMA4_IS_FULL(layer) ? GEMMA4_FULL_KV_HEADS : GEMMA4_SLIDING_KV_HEADS)
#define GEMMA4_Q_DIM(layer) (GEMMA4_HEADS * GEMMA4_HEAD_DIM(layer))
#define GEMMA4_K_DIM(layer) (GEMMA4_KV_HEADS(layer) * GEMMA4_HEAD_DIM(layer))
/* Full-attention layers have no v_proj: attention_k_eq_v, so V is the
 * weightless RMSNorm of the (pre-RoPE, pre-norm) K projection output. */
#define GEMMA4_HAS_V_PROJ(layer) (!GEMMA4_IS_FULL(layer))

#endif /* GEMMA4_CONFIG_H */