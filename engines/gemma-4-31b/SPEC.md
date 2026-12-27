# Gemma 4 31B text-only — spec freeze (step 1)

Frozen against the AOT manifest produced by
`ananke/tools/gemma4_export/convert_safetensors_aot.py` and the reference
implementation at Hugging Face `transformers` commit
`f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (2026-12-24):
`src/transformers/models/gemma4/modeling_gemma4.py`,
`modeling_rope_utils.py`, `configuration_gemma4.py`.
Model: `google/gemma-4-31B-it`, revision
`842da3794eaa0b77d5f08bae87a17459d91ff475`. Text tower only; vision and
audio are out of scope.

This document is the contract for the engine. Where the reference and the
converter disagree, the converter manifest wins for tensor names/shapes and
this document records the discrepancy.

## Configuration (text_config)

| Field | Value |
|---|---|
| hidden_size / intermediate_size | 5376 / 21504 |
| num_hidden_layers | 60 |
| num_attention_heads | 32 |
| num_key_value_heads (sliding) | 16, head_dim 256 |
| num_global_key_value_heads (full) | 4, global_head_dim 512 |
| layer_types | sliding except layers 5, 11, …, 59 (10 full, 50 sliding) |
| sliding_window | 1024 |
| vocab_size | 262144, tie_word_embeddings |
| rms_norm_eps | 1e-6 |
| hidden_activation | gelu_pytorch_tanh |
| final_logit_softcapping | 30.0 |
| attention_k_eq_v | true |
| enable_moe_block / num_kv_shared_layers / hidden_size_per_layer_input | false / 0 / 0 |
| max_position_embeddings | 262144 (native) |
| eos / bos / pad | 1 / 2 / 0 |

## Formulas (reference: Gemma4Text*)

- **RMSNorm** (`Gemma4RMSNorm`): `x * rsqrt(mean(x^2) + eps) * weight` in
  fp32, cast back. Plain `weight` — *not* Gemma 3's `1 + weight`.
  `q_norm`/`k_norm` and all block norms carry a weight; **`v_norm` is
  weightless** (`with_scale=False`), which is why the converter emits no
  `v_norm.weight`.
- **Embedding**: `token_embd[id] * sqrt(5376)` (73.32121111929344).
- **Decoder layer**: `residual + post_attention_layernorm(attn(input_layernorm(x)))`,
  then `residual + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))`,
  then multiply by scalar `layer_scalar`. No biases anywhere.
- **MLP**: `down(gelu_pytorch_tanh(gate(x)) * up(x))`.
- **Attention**: q/k/v projections, then **per-head q_norm / k_norm**
  (over head_dim), then RoPE on q and k only. Scores scaled by **1.0**,
  not `1/sqrt(head_dim)`. Causal; sliding layers masked to the window.
- **k_eq_v (full layers)**: no `v_proj`. `value = v_norm(k_proj(x))` —
  the weightless norm of the **raw** projection output, before `k_norm`
  and before RoPE. Sliding layers use their own `v_proj` + `v_norm`.
- **RoPE sliding** (`default`, theta 10000): full rotation, 128 pairs,
  `inv_freq[i] = theta^(-2i/256)`.
- **RoPE full** (`proportional`, theta 1e6, partial_rotary_factor 0.25):
  256 pairs; first 64 rotated, `inv_freq[i] = theta^(-2i/512)`; last 192
  pairs have inv_freq 0 (NoPE half passes through unchanged). Application
  is the HF `rotate_half` convention: `x*cos + rotate_half(x)*sin`, with
  cos/sin duplicated across the two halves.
- **Head output**: concat heads, `attn_output` projection.
- **Final**: `norm(x)` → tied `token_embd` as lm_head → softcap:
  `tanh(logits / 30) * 30`.

## AOT manifest (converter output)

Header `AOTW` v1, 64-byte entries, sorted by name, 16 KiB page-aligned.
832 tensors: `2 + 50*14 + 10*13` (sliding layers have `attn_v`, full
layers do not). Norms and `layer_scalar` are FP32; matrices are FP16 /
Q8_0 / Q4_K_M. Under Q4_K_M the tied `token_embd.weight` is Q6_K
(`has_output=False`). Names: `token_embd.weight`, `output_norm.weight`,
`blk.<i>.{attn_norm,post_attn_norm,pre_ffn_norm,post_ffn_norm}.weight`,
`blk.<i>.layer_scalar`, `blk.<i>.attn_{q,k,v,output}.weight`,
`blk.<i>.{q_norm,k_norm}.weight`, `blk.<i>.ffn_{gate,up,down}.weight`.

## Policy decisions (step 1)

- **Precision order**: Q8_0 first for correctness, FP16 as oracle,
  Q4_K_M only after Q8_0 parity with the reference.
- **Initial context cap: 8192** (native is 262144). Raise only after
  KV-cache tests pass; sliding layers retain at most 1024 rows.
- **Engine scope**: dense text-only, single sequence, greedy-decodable.
  No MoE, PLE, KV sharing, vision, or audio.

## Open items for step 2 (engine)

- Sliding-window boundary convention (inclusive vs. exclusive) — pin
  against HF's `create_sliding_window_causal_mask` with a unit test.
- Q4_K_M kernel support for head_dim-512 projections and the Q6_K
  embedding lookup path.
- Whether the Q8_0 dequant path reuses the Granite kernels or needs a
  Gemma-specific GEMM (head_dim differs; hidden 5376 is not a multiple
  of the usual 256-tile expectations — verify, do not assume).

## Skeleton landed with this freeze

- `include/gemma4_config.h` — frozen constants + layer-geometry macros
  (C and Metal).
- `engines/gemma-4-31b/backend/gemma4_layer.h` — per-layer descriptors
  and RoPE inverse-frequency helpers (C).
- `tests/test_gemma4_config.py` — guards the freeze against the
  converter and the upstream config pattern.