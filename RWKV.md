# RWKV-7 Moirae support plan

## Phase 1 implementation status

Phase 1 work is implemented under `ananke/tools/rwkv7_export/`. The product checkpoint is
pinned by revision and SHA-256, and the converter now validates the complete
798-tensor native Transformers layout before emitting a deterministic FP16
`RWKVAOT7` file. The RWKV AOT has its own versioned JSON metadata prelude for
model dimensions, tensor names/shapes/offsets, state layout, converter version,
and source fingerprint; it does not reuse the transformer weight header.

The RWKV World tokenizer is compiled from the official 65,536-entry
`tokenizer.json` into a separate versioned sparse-trie `RWKT` AOT. The official
tokenizer passes exact encode/decode fixtures, including CJK, emoji, control
token, and greedy multi-byte matches. The format is documented under Ananke.

`aot_install.py` supports the monolithic RWKV checkpoint by validating its
license and pinned checksums, range-streaming Safetensors payloads, and
installing both weight and tokenizer AOTs. Two independent full 3 GB source
conversions completed successfully and were byte-identical:

- 798-tensor FP16 weight AOT SHA-256:
  `d81ea32b86f664b8251da727d326e39840cf49c867be988e2c8fae8055e51c24`
- tokenizer trie AOT SHA-256:
  `0e58a635ba93b43e374982cfb7c67a64c0946ac180000e9ac5687ef5f3ff2b15`

Phase 1 is complete: its converter, metadata ABI, tokenizer, pinned installer,
full checkpoint conversion, and reproducibility checks all pass independently
of Moirae. Phase 2 reference inference is now unblocked.

## Phase 2 implementation status

An mmap-backed NumPy reference decoder now reads `RWKVAOT7` directly and
implements token-shift mixing, low-rank decay/value/A/G controls, FP32
generalized WKV state updates, GroupNorm, SQReLU channel mixing, output
projection, greedy sampling, reset, and exact continuation state. Synthetic
tests cover one-block WKV arithmetic, reset, multi-token recurrence,
continuation, and generation.

The installed release runtime is retained only as the independent PyTorch eager
oracle. For a full one-token 1.5B pass, NumPy and the official runtime produced
the same greedy token (`45`); maximum selected-logit difference was `6.49e-5`,
and selected state differences were below `4.2e-5`. A two-token prompt plus one
greedy token also matched exact token IDs. The documented FP16/reference policy
is exact greedy IDs with `rtol=2e-3` and `atol=2e-3` for state, hidden, and
selected-logit tolerance.

The Phase 2 capture/compare tools now validate full event streams, including
prefill IDs, selected layer hidden values, selected recurrent-state values,
selected logits, generated IDs, and text. A three-event 1.5B oracle comparison
passed with exact greedy IDs. Phase 2 is complete; the next work is the
dedicated Metal FP32 state-update kernel and matrix-vector projections.

## Goal

Add a dedicated native RWKV-7 "Goose" engine to Moirae while preserving the
stack boundary:

- Ananke owns model conversion, the AOT ABI, shared tokenizer/runtime
  utilities, and prompt templates.
- Moirae owns recurrent inference, Metal kernels, state persistence, and
  input/output frontends.
- Moirai selects and orchestrates the model through the existing wire
  protocol; no RWKV-specific tool or memory logic belongs in the engine.

RWKV is not an extension of the Mamba, Granite-H, or transformer attention
paths. It requires its own recurrent-state engine because model state is
updated by a generalized delta rule rather than an attention KV cache.

## Initial model targets

Use official Apache-2.0 RWKV-7 checkpoints:

1. **Correctness fixture:** an official 0.1B or 0.4B Goose checkpoint.
2. **First supported product target:** `RWKV/RWKV7-1.5B-20260805`.
3. **Follow-up scale:** `RWKV/RWKV7-2.9B-20260805`.

The 1.5B target has 24 layers, hidden/intermediate sizes 2048/8192, 32 heads
with head dimension 64, a 65,536-token vocabulary, and BF16 source weights.
The source weights are approximately 3.1 GB; the initial supported runtime
should prioritize FP16 and Q8_0 before Q4_K_M.

Licenses and checksums must be pinned and explicitly accepted by the
installer. Do not infer license compatibility from a model name or repository
description.

## Architecture requirements

Each block needs:

- embedding and token-shift preparation;
- receptance, key, value, and output projections;
- low-rank A/G/value and decay controls;
- the RWKV-7 recurrent WKV/state update;
- group/layer normalization paths from the checkpoint;
- channel-mixing key/value projections and activation;
- output head and greedy sampling.

The recurrent state must:

- remain constant in token count;
- be resumable with the same session;
- separate per-layer WKV state from ephemeral token buffers;
- use FP32 state where required by the reference even when weights are
  quantized;
- never grow with training-context length.

## Phase 1: format and tokenizer contract

### Ananke

- Add a pinned RWKV checkpoint manifest with license, file, and SHA-256
  metadata.
- Add `tools/rwkv7_export/convert_safetensors_aot.py`.
- Validate every tensor name and shape against a versioned RWKV-7 contract.
- Stream large shards and preserve deterministic tensor order.
- Convert the RWKV World tokenizer into a supported shared AOT tokenizer
  format or document a separate RWKV trie ABI under Ananke.
- Add a deterministic tokenization fixture from `tokenizer.json`.

### AOT ABI

The RWKV model AOT must identify:

- tensor names, quantization type, shape, and offsets;
- hidden size, layer count, head count/head dimension, FFN width;
- low-rank dimensions for A/G/value;
- vocabulary/EOS/BOS behavior;
- expected recurrent-state dtypes and byte sizes;
- converter version and source-model fingerprint.

Do not reuse a transformer-specific weight header solely for convenience;
add an explicit RWKV header or versioned extension.

**Exit:** the converter produces a deterministic FP16 AOT for the smallest
official fixture and validates its tensor contract independently of Moirae.

## Phase 2: reference inference and parity

- Add a Python reference harness in Ananke for one block and full greedy
  generation.
- Capture:
  - prefill token IDs;
  - hidden states at a selected layer;
  - recurrent-state updates;
  - logits for selected positions;
  - final generated IDs and text.
- Normalize BF16/FP16 accumulation only through a documented tolerance;
  greedy token IDs must remain exact for accepted precision.

**Exit:** a small official RWKV-7 checkpoint passes one-block, one-token,
multi-token recurrence, reset, and continuation oracles.

## Phase 3: Metal kernel implementation

Implement and benchmark a dedicated RWKV-7 Metal path:

1. FP32 recurrent-state update correctness kernel.
2. Matrix-vector projections for embedding/output and FFN/attention weights.
3. Optimized time-state update with exact numerical policy.
4. FP16 weight path.
5. Q8_0 and Q4_K_M weight paths after FP16 correctness.
6. Batched prefill only if the recurrence preserves deterministic state
   semantics; single-stream recurrence is the first target.

Record:

- TTFT and prefill token rate;
- recurrent decode tokens/second;
- state bytes and peak RSS;
- kernel dispatch count;
- FP16/Q8_0/Q4_K_M greedy parity.

**Exit:** the 1.5B model completes a deterministic greedy generation with
stable state and no allocation/thread growth; FP16 is at least parity-correct
before quantized paths are enabled.

## Phase 4: Moirae frontends and session lifecycle

- Add RWKV-specific `session_create`, `session_status`, input, output, and
  shutdown frontends.
- Tokenize through the shared Ananke tokenizer runtime.
- Add a catalog chat template and control-token handling.
- Persist recurrent state per Moirae session and restore it on continuation.
- Use the existing prompt/reply wire protocol without changing Ananke wire
  framing.
- Reject raw state from mismatched model/config fingerprints.

**Exit:** a managed Moirai session can reuse the same RWKV engine state across
multiple turns and continue after a clean gateway handoff.

## Phase 5: product integration

- Add installer support for 1.5B first, with 0.1B/0.4B research fixtures
  optional.
- Add Makefile targets:
  - `rwkv7_all`
  - `rwkv7_fp16`
  - `rwkv7_q8_0`
  - `rwkv7_q4_k_m`
  - `test_rwkv7_oracle`
- Add Moirai example model configuration and compatibility matrix entry.
- Benchmark against Qwen 32B/Granite-H on equivalent local workloads,
  separating model quality, memory, TTFT, and decode throughput.

**Exit:** one documented RWKV-7 checkpoint is installable, builds from pinned
sources, passes native oracles, and completes a real Moirai/Continue chat and
read-only tool round trip.

## Quantization policy

RWKV has recurrent state and many non-standard small/low-rank tensors.
Initially:

- quantize only large dense projection matrices;
- keep embeddings/output, normalization, low-rank controls, decay parameters,
  and recurrent state in supported higher-precision formats unless oracle
  evidence permits otherwise;
- record per-tensor precision rules in the converter contract;
- never silently apply a transformer quantization layout to RWKV tensors.

## Risks and non-goals

- RWKV's 65,536-token trie is distinct from the current BPE-oriented runtime.
- Constant memory does not imply that prefill is constant work; benchmark it
  separately from decode.
- The recurrent state update is numerically sensitive; premature FP16 state
  use can invalidate greedy generation.
- The model's chat template is not a safety guarantee.
- Do not claim transformer, Granite-H, Mamba, or KV-cache compatibility.
- Do not move tool orchestration or client workspace action policy into the
  RWKV model engine.

## Decision checkpoints

Proceed to the next phase only if:

1. conversion is deterministic and shape-complete;
2. the tokenizer is exact;
3. greedy oracle tests pass;
4. recurrent continuation is state-stable;
5. memory pressure and session cleanup are bounded;
6. measured performance justifies another supported precision/model.

If the RWKV-7 operators cannot be made stable on Metal at the required
precision, stop after the converter/reference phase and keep RWKV unsupported
rather than adding an approximate or behaviorally divergent engine.
