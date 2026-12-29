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

- Q4_K_M kernel support for head_dim-512 projections and the Q6_K
  embedding lookup path.
- Whether the Q8_0 dequant path reuses the Granite kernels or needs a
  Gemma-specific GEMM (head_dim differs; hidden 5376 is not a multiple
  of the usual 256-tile expectations — verify, do not assume).

## Step 2a landed (FP16 CPU oracle)

- `include/gemma4_weights.h` + `backend/gemma4_weights.c` — FP16-only
  AOT mapper; validates magic, version, all 832 tensors exactly once,
  ggml_type, element count, 16 KB alignment and bounds against this
  spec. `lm_head` is the tied `token_embd`.
- `include/gemma4_forward.h` + `backend/gemma4_forward_cpu.c` —
  prefill-only forward pass, single sequence, fp32 accumulation, no
  KV cache. `include/gemma4_prefill.h` is the API.
- `backend/gemma4_prefill_cli.c` — mmap + prefill + binary dump of
  per-layer hidden states and last-position logits for parity checks.
- Tests: `tests/test_gemma4_forward.c` (math helpers),
  `tests/test_gemma4_weights.c` (synthetic 832-tensor manifest),
  `tests/test_gemma4_hf_parity.py` (real-AOT smoke + HF parity when a
  capture exists). `make test_gemma4` runs all of them.
- Sliding-window convention pinned (HF `sliding_window_overlay`):
  `kv_idx > q_idx - sliding_window` — exclusive lower bound, so a
  sliding query sees exactly 1024 keys. Encoded in
  `gemma4_attention_allowed()` and unit-tested at the boundary.
## Step 3b landed (frontends and registry)

- `frontend/gemma_tokens.c` — control-token table generated from
  the checkpoint's tokenizer.json with the vocab converter's own
  renderer (turn/channel markers are `<|turn>` / `<turn|>` /
  `<|channel>` / `<channel|>`, no space after `<`).
- `MOIRAE_CHAT_TEMPLATE_GEMMA` in `ananke/include/moirae_chat_templates.h`
  — the canonical Gemma 4 template, thinking off, no system turn,
  generation prompt opening an empty thought channel. The shared BPE
  frontends gain a `MOIRAE_GEMMA_CHAT_TEMPLATE` branch and a
  `MOIRAE_VOCAB_AOT_FILE` macro (`gemma_vocab_aot.bin`).
- `gemma4_input_frontend`, `gemma4_output_frontend`,
  `gemma4_session_create`, `gemma4_session_status`, `gemma4_shutdown`.
- Registered as `gemma-4-31b` (precisions Q8_0 and Q4_K_M) in both
  `moirai/src/registry.c` and `moirai/moirai/model_registry.py`, with
  a `gemma` renderer in `moirai/moirai/chat_templates.py` and a
  `chat_templates.json` entry. The ananke installer now places the
  AOT under `bin/gemma-4-31b/<precision>/` to match.
- Tests: token-table unit test, exact canonical prompt tokenization
  via the input frontend, a Python/C macro cross-check, and an
  end-to-end frontend-backend-output reply.

## Step 3a landed (session backend)

- `backend/gemma4_backend.c` — a UDS session server on the shared
  QwenSession protocol: incremental chunked prefill, sampling from
  raw logits (temperature/top-p/top-k, repetition penalty via
  `moirae_sampler.c`), single-token decode, EOS stop (token 1),
  context cap 8192, and generation-limit handling. Sampling defaults
  to temperature 1.0/top-p 0.95; build greedy with
  `SAMPLING=-DMOIRAE_TEMPERATURE=0`. The engine gained
  `gemma4_metal_prefill_chunk` / `gemma4_metal_step_logits` /
  `gemma4_metal_last_logits_raw` / `gemma4_metal_argmax_logits` so
  the backend can sample instead of hard-argmaxing.
- `gemma4_backend` builds in both precisions
  (`gemma4_backend_q8_0`, `gemma4_backend_q4_k_m`); the shared
  `qwen_session.c` is compiled with `-DMOIRAE_MODEL_ID` and
  `-DMOIRAE_CONTEXT_LIMIT=8192u` to match the Gemma session format.
- `tests/test_gemma4_backend_session.c` (`make test_gemma4_backend`)
  drives the greedy Q4_K_M backend through the real protocol and
  checks the generated tokens against the known greedy chain.

## Step 2c landed (Q4_K_M Metal engine)

- `gemma4_map_weights_q4_k_m()` — same 832-tensor contract, matrices
  as Q4_K (144 bytes / 256 values) or Q6_K (210 bytes / 256 values)
  per the Q4_K_M tensor-type policy (`gemma4_q4_k_m_expected_type`,
  mirroring ananke's kquant: tied embedding Q6_K; wide tensors
  `ffn_down`/`attn_v` in more-bits layers Q6_K; all else Q4_K).
  The policy unit test reproduces the real artifact's 353 Q4_K /
  58 Q6_K histogram.
- `kernels/q4_k_m/gemma4_gemm.metal` — the generic Qwen/Granite
  Q4_K_M GEMM/embed kernels carry over unchanged (every Gemma
  dimension is divisible by 256); embed takes the `sqrt(hidden)`
  scale. The engine/bridge are precision-selected through
  `gemma4_precision_{q8_0,q4_k_m}.c` (kernel names + type-arg flag),
  and each GEMM/embed dispatch passes the tensor's ggml_type.
- `tests/test_gemma4_q4_k_m_parity.py` (`make test_gemma4_q4_k_m`) —
  prefill and greedy decode parity against the Q8_0 Metal engine.
  Gates separate structure from quantization noise: every slice
  finite, layers 0..10 within 3% relative-L2, all slices within 25%,
  logits within 10%, top-1 and decode chains identical. Q4_K_M
  divergence grows smoothly with depth (1% early, ~20% at layer 59)
  because Gemma's late-layer outliers amplify per-group quantization
  error; both higher-precision references agree with each other at
  <=2%, so this is quantization, not a misread tensor type.

## Step 2b landed (Q8_0 Metal engine)

- `gemma4_map_weights_q8_0()` — same 832-tensor contract as the FP16
  mapper, matrices as GGML Q8_0 (34 bytes per 32 values).
- `kernels/q8_0/gemma4_gemm.metal` — the generic Qwen/Granite Q8_0
  GEMM/GEMV/embed kernels carry over unchanged (every Gemma dimension
  is divisible by 32); embed kernels take the `sqrt(hidden)` scale.
- `kernels/common/gemma4_attention.metal` — Gemma-parameterized
  RMSNorm, per-head q/k/v norms, RoPE (default and proportional with
  NoPE tail), KV append, causal GQA with the pinned sliding window
  and score scale 1.0, GELU-tanh MLP activation, residual/scale/softcap.
  The GELU tanh argument is clamped to ±10: Metal's `tanh` returns
  NaN for |x| ≈ 47 (found by parity debugging; CPU `tanhf` saturates).
- `backend/metal_bridge_gemma4.m` + `backend/gemma4_engine.c` +
  `backend/gemma4_metal_cli.c` — Q8_0-only Metal engine: chunked
  prefill (2048-token chunks) and single-token greedy decode through
  the same batched forward, per-layer KV caches (sliding layers keep
  1024 rows, full layers keep up to the 8192 cap).
- `tests/test_gemma4_q8_0_parity.py` (`make test_gemma4_q8_0`) —
  prefill parity vs. the Step 2a FP16 CPU oracle (per-layer relative-L2
  ≤3%; observed max 1.76%) and greedy decode agreement with the CPU
  oracle's argmax chain. A full 60-layer Metal prefill runs in ~2.4 s.

## Step 2a HF parity

- HF parity passes. The reference dump
  (`tests/fixtures/gemma4_hf_oracle.npz`, 13 tokens) was captured with
  `ananke/tools/gemma4_export/capture_hf_oracle.py` on a torch 2.15 /
  transformers 5.24.1 / MPS environment against the pinned checkpoint.
  Parity is judged by per-layer relative-L2 (≤3%; observed ≤2.0% over
  all 61 slices, including after applying `output_norm` to slice 60)
  and logits relative-L2 plus top-1 agreement, because the BF16
  reference is too noisy for elementwise allclose at near-zero
  magnitudes. HF's `hidden_states[60]` is the post-final-norm state;
  slices 0..59 are the pre-norm decoder outputs.

## Skeleton landed with this freeze

- `include/gemma4_config.h` — frozen constants + layer-geometry macros
  (C and Metal).
- `engines/gemma-4-31b/backend/gemma4_layer.h` — per-layer descriptors
  and RoPE inverse-frequency helpers (C).
- `tests/test_gemma4_config.py` — guards the freeze against the
  converter and the upstream config pattern.