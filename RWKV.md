# RWKV-7 Moirae support plan

## Status summary

Phases 1 to 4 are complete and Phase 5 is complete for its exit criterion; the sections below keep
the history of each phase, followed by the original plan. Only the 1.5B checkpoint
(`RWKV/RWKV7-1.5B-20260805`, the only entry in `../ananke/tools/rwkv7_export/models.json`) is
supported, in FP16 and Q8_0, on Apple silicon only (Intel Macs are not supported).

- Gateways: RWKV-7 is served by both Moirai gateways (managed client tools and MCP orchestration are in both). From the
  umbrella root, `make install` installs this engine and the C gateway; a `make -C moirae install` invocation installs
  only Moirae artifacts. The Python gateway stays in the repository as the reference and the test oracle
  (the Phase 5 Continue CLI evidence below was gathered through it; the C gateway ran the seven-turn reset check).
- Done: converter, `RWKVAOT7` and `RWKT` formats, pinned installer, NumPy reference and oracles,
  Metal decoder, GPU forward pass and batched prefill, session tools, backend, frontends,
  state snapshots (`RWKVST03`), history reset, Makefile targets, Moirai configuration, and a Continue CLI
  read-only tool round trip.
- Not done: Q4_K_M (`make rwkv7_q4_k_m` exits with an error on purpose), the 0.1B/0.4B research
  fixtures and the 2.9B follow-up model (no installer entry), a separate benchmark against Qwen 32B
  and Granite-H on equivalent workloads (PERFORMANCE.md has RWKV-7's own numbers), and, with a real
  client, Q8_0 through the Continue CLI, multi-step tool use and the Continue IDE extension.

## Phase 1 implementation status

Phase 1 work is implemented under `../ananke/tools/rwkv7_export/`. The product checkpoint is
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

## Phase 3 implementation status

The first correctness slice is complete on Apple Metal:

- `rwkv7_wkv_update` computes the generalized delta-rule recurrence directly
  in FP32, including the anti-update matrix and value/key outer product.
- `rwkv7_fp16_gemv` reads FP16 row-major weights and FP16 inputs, accumulates
  each projection in FP32, and emits FP32 vectors.
- The native test validates repeated recurrence, reset, serialized-state
  continuation, and GEMV against independent C reference calculations.
- `make test_rwkv7_state` builds the Metal library and runs 100 measured state
  dispatches after correctness checks.

This slice intentionally does not yet claim a complete RWKV block, quantized
weights, batched prefill, or product performance. The next checkpoint is to
compose the verified state/GEMV primitives into one time-mix block and compare
its intermediate hidden/state values with the Phase 2 oracle.

That composition is now validated against a real layer-6, one-token 1.5B AOT
fixture. The time-mix bridge preserves FP32 activations, projects FP16 weights
through Metal with FP32 accumulation, performs the Metal FP32 WKV update, and
validates attention output, next first-value propagation, and recurrent state
within `2e-3`. `export_time_mix_fixture.py` records the exact Phase 2 inputs and
expected values; `make test_rwkv7_time_mix RWKV7_FIXTURE=<directory>` replays
them natively. The next checkpoint is one full RWKV block including channel
mixing and residual updates.

The full-block checkpoint is complete for the real 1.5B layer-6 fixture.
Moirae now performs attention LayerNorm, time mixing, the residual addition,
FFN LayerNorm/token shifting, SQReLU channel mixing, the FFN output projection,
and the final residual addition. It validates attention output, first-value
propagation, FP32 WKV state, channel state, and final block output within
`2e-3`. Both input and output recurrent buffers are explicit in the native API,
so they remain serializable and do not grow with context length. The next
checkpoint is a complete single-token forward pass across all 24 blocks and
the output head.

That end-to-end checkpoint is complete. The new mmap-backed
`RWKVAOT7` reader runs all 24 blocks directly from the converted file, including
pre-normalization, embedding lookup, persistent channel/time/FP32-WKV state,
output LayerNorm, and the 65,536-token head. For token `33155` the Metal decoder
matches the Phase 2 oracle:

- greedy token: `45`
- logit 0: `-4.75268269` versus `-4.75265884`
- logit 45: `2.04606009` versus `2.04608393`

The test also executes a fresh two-token continuation (`33155`, `40213`) and
reports constant recurrent state bytes (`12,976,128`). Feeding the exact
next greedy token (`45`) produces the next oracle token (`40213`) with selected
logits inside the same tolerance. The next Phase 3 work
is multi-step generation parity and performance profiling; Q8/Q4 paths remain
out of scope until FP16 full-model correctness is complete.

The first measured eight-token generation passed exact greedy parity:
`45, 40213, 363, 11, 6884, 261, 24242, 57260`. On the current development
Metal path it measured approximately `3.55` decode tokens/second, `359`
dispatches per generated token, and constant `12,976,128` recurrent state
bytes. The counters deliberately include the current temporary Metal buffers:
`1,173` ephemeral buffer objects per token. That count is now bounded and
asserted, while future optimization must reuse buffers/dispatch groups rather
than change model semantics. Prefill duration and token rate are reported
separately from recurrent decode. Phase 3 correctness is established; the next
checkpoint is reducing dispatch/allocation overhead before quantized paths.

The first optimization checkpoint binds the complete mmap-backed AOT as one
read-only Metal buffer and reuses projection input/output buffers. Eight-token
greedy generation remains exact while decode throughput increased from
approximately `3.49` to `9.33` tokens/second on the same machine. Ephemeral
allocations dropped from `9,384` to `2,864` for the eight tokens; dispatches
remain `2,872`, so command scheduling—not weight copying—is now the dominant
overhead.

A subsequent optimization removes per-layer low-rank weight transposition and
reuses the recurrent-update buffers and CPU workspaces. After prefill, the
eight-token decode test now records zero new Metal buffers (previously 2,864)
while retaining 2,872 dispatches. FP16 and Q8_0 retain the same eight greedy
IDs and the FP16 selected-logit tolerances. The per-token autorelease pool
also bounds temporary Objective-C objects. See `PERFORMANCE.md` for the
short-run measurements; no broader memory or throughput claim is implied.

Phase 3 is complete for the supported FP16 and Q8_0 paths:

- FP16 remains within the Phase 2 numeric tolerance and retains exact greedy
  IDs across all captured cases.
- Q8_0 is available only for the six large dense projection families
  (`receptance`, `key`, `value`, attention output, FFN key, FFN value). The
  embedding, output head, normalization parameters, token-shift parameters,
  low-rank controls, decay/gate vectors, and recurrent state remain FP16/FP32.
- The full Q8_0 1.5B conversion completed and matched the exact eight-token
  sequence `45, 40213, 363, 11, 6884, 261, 24242, 57260`.
- Q8_0 measured approximately `9.29` decode tokens/second and faster prefill;
  dispatches and state/allocation bounds remained unchanged.
- TTFT, prefill rate, decode rate, state bytes, and dispatch/allocation counts
  are recorded by `test_rwkv7_decode`.
- Thread count remains bounded: the implementation has no worker threads,
  background allocators, or growing per-token structures.

Q4_K_M is deliberately not enabled. The repository has no pinned RWKV-specific
Q4_K_M converter/precision contract or independent oracle, and the quantization
policy forbids silently reusing a transformer layout. Q4_K_M therefore remains
a separate future checkpoint after a verified RWKV converter exists. (Batched
prefill, deferred at this point, was added later; see the next section.)

### GPU forward pass and batched prefill

Decode and prefill no longer run the layer's elementwise work on the CPU. The whole model is one
command buffer per token (`rwkv7_forward.m`; the kernels are in `rwkv7_state.metal`), the
recurrent state is shared with the GPU and updated in place, and `rwkv7_model_prefill` runs a
prompt up to `RWKV7_FORWARD_BATCH` (16) tokens at a time, so the recurrent update and each weight
read are shared by the batch. The WKV update walks the batch's tokens in order, as the recurrence
requires; everything else is parallel over tokens, and the FP16 projections of a batch run on the
matrix units. FP16 decode went from 35 to about 142 tokens/second and prefill from 35 to about
1,490; see `PERFORMANCE.md`. Exact greedy IDs, the Phase 2
logit tolerances, and agreement between batched and one-token-at-a-time runs are asserted by
`test_rwkv7_decode`, which also asserts one command buffer per token, at most 21 dispatches per
layer (plus 3) and no new Metal buffers after start-up; the dispatch and buffer counts quoted in
the Phase 3 paragraphs above describe the earlier CPU-orchestrated path. That path remains in the
bridge for `test_rwkv7_state`.

## Phase 4 implementation status

RWKV now has dedicated managed-session executables while retaining the existing
Moirae session/history ownership and UDS prompt/reply protocol:

- `rwkv7_session_create` and `rwkv7_session_status` (target `rwkv7_session_tools`),
  `rwkv7_backend`, `rwkv7_input` and `rwkv7_output` (target `rwkv7_frontends`), and
  `rwkv7_shutdown`, built into `build/rwkv7/`; `rwkv7_send_stop` is a test helper.
- A native Ananke `RWKT` trie tokenizer runtime with C parity fixtures.
- A catalogued `rwkv` prompt style using the official 1.5B template shape and
  automatic BOS insertion for the first turn.
- A versioned snapshot (`RWKVST02` when this phase was written, now `RWKVST03`; see "History
  reset") containing seen-token count, fixed channel, time-shift, FP32 WKV, and first-value state.
- Snapshot saves are atomic; loads verify dimensions, FP32 dtype, the SHA-256
  of the complete converted AOT, and trailing length before mutating state.
  FP16 and Q8 snapshots cannot be interchanged, even when their source is the
  same. The snapshot payload itself has no checksum to detect same-length
  corruption.
- Legacy `RWKVST01` snapshots are rejected because they do not identify the
  converted AOT. They cannot be safely upgraded automatically; retain them for
  use with the previous backend and start a new session with this backend.
  `RWKVST02` snapshots still load.
- AOT hashing reads the entire file once per backend process on first snapshot
  save or load, adding disk I/O and startup or first-turn latency. The digest is
  cached for that process; AOT files must remain unchanged while it is running.
  Hashing first used a temporary 256 KiB read buffer; the backend no longer allocates, so it
  now reads through a 16 KiB stack buffer (the 64 KiB and 256 KiB figures in `PERFORMANCE.md` were
  measured on a separate benchmark).
- A managed two-turn test stops the backend between turns and proves restored
  recurrent state, unchanged snapshot size, model ownership, and output
  delivery.

The backend restores state from a clean gateway/backend handoff, rejects state
that is ahead of persisted history, and clears backend identity during normal
shutdown. The snapshot remains constant at `12,984,472` bytes for the 1.5B
model (`152`-byte `RWKVST03` header plus `12,984,320` bytes of recurrent state;
`12,984,464` bytes with the `144`-byte `RWKVST02` header). This
completes the Phase 4 session/lifecycle exit. Tool calls and workspace action
policy remain outside the engine in Moirai, as required.

## Phase 5 implementation status

Product integration has started:

- `rwkv7_all`, `rwkv7_fp16`, `rwkv7_q8_0`, `rwkv7_q4_k_m`,
  `test_rwkv7_oracle`, and `rwkv7_weights` targets are available. `rwkv7_fp16` and
  `rwkv7_q8_0` are the same build (the precision is the AOT weight file the backend opens: by
  default `<moirae root>/weights/rwkv7-1.5b-20260805-fp16.aot`, or `MOIRAE_RWKV7_WEIGHTS`,
  converted with `--precision fp16|q8_0`; `make rwkv7_weights RWKV7_PRECISION=q8_0` installs the
  Q8_0 one).
  `rwkv7_q4_k_m` exits explicitly until a pinned RWKV-specific converter and
  oracle exist.
- `rwkv7_all` is part of `models_all`, and `make install` picks up the
  RWKV backend, frontends, kernels, and session tools through the existing
  build-tree installer.
- `../ananke/chat_templates.json` includes the native RWKV catalog entry, and
  Moirai renders system/user/assistant/tool history in the official
  role-labelled form.
- `../moirai/moirai.rwkv7.json` configures the managed `rwkv7-1.5b-fp16` model without
  moving tokenizer, tool, or workspace ownership into Moirae.
- The compatibility matrix identifies RWKV/Continue Chat as an integration
  target; the live client evidence is at the end of this section.

Installed-path configuration, live Moirai chat, and the read-only tool
round-trip infrastructure are validated. The base model's voluntary
tool-emission quality is not claimed.

The consolidated build and the actual Python Moirai Coordinator now pass
against the native RWKV executables. A live coordinator session emits ready,
streams the real generated text (`>Hello` for the bounded smoke prompt), and
shuts down cleanly through the RWKV-specific lifecycle. The canonical
configuration passes strict Moirai validation when installed-path commands are
resolved to local build artifacts. Client-owned tool prompt support is enabled
for the RWKV template in Moirai while execution remains in the existing
orchestrator. The deterministic `Read` path now covers RWKV-formatted prompt
injection, strict JSON parsing, `<tool_call>` protocol conversion, client
suspension, untrusted result framing, and continuation tests. A live 32-token
native attempt did not voluntarily emit a call, so Phase 5 records the
read-only round trip as infrastructure-supported rather than a model-quality
guarantee.

Live Moirai Coordinator testing exposed and fixed several defects that the
mocked and restart-based tests could not see:

- The input frontend rejected (rather than NAK'd) a prompt arriving while the
  backend saved state.
- The output frontend exited after one reply instead of serving the stream
  until shutdown, and the backend did not forward shutdown to it.
- Follow-up turns reached the model as bare text without `User:`/`Assistant:`
  framing or a separator after the previous reply.
- Replies began with the `>` the model emits to close the official
  `<think></think` prompt suffix (and usually a newline), which also broke
  tool-call framing. The prompt itself is the official form and is unchanged;
  the output frontend now drops that leading `>` and whitespace.
- Tool results were framed with Granite role tokens. RWKV now receives
  `User: The tool returned this output:` plus an instruction to answer in plain
  text; without it the base model repeats the call indefinitely.
- The Q8_0 model emitted a correct call and then invented a tool response and
  further turns. The output frontend now asks the backend to stop the reply
  once `</tool_call>` closes a call (`RWKV7_CMD_STOP_REPLY`, outside the shared
  wire protocol and ignored when idle) and discards trailing tokens, so the
  engine learns only a generic "end this reply" command and no tool semantics.

Back-to-back turns and the stop request are covered by
`test_rwkv7_session_e2e`.

Phase 5 evidence for the read-only round trip, recorded before the gateways'
HTTP surface was removed: a real Moirai HTTP gateway
(`python -m moirai`) running the FP16 and Q8_0 1.5B models received an
OpenAI-style request with a `Read` function tool; the model emitted
`{"name": "Read", "arguments": {"filepath": "README.md"}}`, the gateway
returned `finish_reason: tool_calls`, the client read the file and posted the
result, and the model answered with the correct first line (`# myth-of-er`).
Limits of that evidence: it is one prompt and one tool on a base checkpoint, so
reliability across prompts is unmeasured; the client was a script using the
same request shape as Continue, not the Continue application itself; and the
model keeps generating after its answer until the token limit.

Follow-up evidence with the real client, from the same historical HTTP setup:
the Continue CLI 1.5.47 (headless,
read-only, `Read` allowed) ran against the FP16 1.5B model through the Python
gateway with `../moirai/tests/e2e_continue.py`. Two file-reading prompts, three runs each,
passed 6 of 6: the model emitted a `Read` call with the right `filepath`, the
client executed it, and the answer contained the file's value. A control prompt
that needs no tool ("What is 2 plus 2? Answer with just the number.") made no
tool call, as intended, but the model answered "2" in 3 of 3 runs, so arithmetic
is wrong on this 1.5B checkpoint. Raw results are in
`../moirai/benchmarks/results/e2e-continue-rwkv.jsonl`. Still unmeasured: Q8_0
through the Continue CLI, multi-step tool use, and the Continue IDE extension.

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

*Status: only the 1.5B checkpoint is pinned and installable (`../ananke/tools/rwkv7_export/models.json`,
`aot_install.py`); the oracles and fixtures were captured from it. The 0.1B/0.4B fixtures and the
2.9B model were not added.*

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
- Add `../ananke/tools/rwkv7_export/convert_safetensors_aot.py`.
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
5. Q8_0 and Q4_K_M weight paths after FP16 correctness. *(Q8_0 done; Q4_K_M not started.)*
6. Batched prefill only if the recurrence preserves deterministic state
   semantics; single-stream recurrence is the first target. *(Done later: up to 16 tokens
   per batch, `rwkv7_model_prefill`.)*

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
  optional. *(1.5B done; the fixtures were not added.)*
- Add Makefile targets: *(all exist; `rwkv7_q4_k_m` only reports that it is blocked)*
  - `rwkv7_all`
  - `rwkv7_fp16`
  - `rwkv7_q8_0`
  - `rwkv7_q4_k_m`
  - `test_rwkv7_oracle`
- Add Moirai example model configuration and compatibility matrix entry. *(Done:
  `../moirai/moirai.rwkv7.json`, `../moirai/COMPATIBILITY.md`.)*
- Benchmark against Qwen 32B/Granite-H on equivalent local workloads,
  separating model quality, memory, TTFT, and decode throughput. *(Not done as a comparison;
  RWKV-7's prefill and decode numbers are in `PERFORMANCE.md`.)*

**Exit:** one documented RWKV-7 checkpoint is installable, builds from pinned
sources, passes native oracles, and completes a real Moirai/Continue chat and
read-only tool round trip. *(Met for the FP16 1.5B model with the Continue CLI, see above.)*

## Quantization policy

RWKV has recurrent state and many non-standard small/low-rank tensors.
Initially:

- quantize only large dense projection matrices;
- keep embeddings/output, normalization, low-rank controls, decay parameters,
  and recurrent state in supported higher-precision formats unless oracle
  evidence permits otherwise;
- record per-tensor precision rules in the converter contract;
- never silently apply a transformer quantization layout to RWKV tensors.

## History reset

The backend writes `rwkv.state` (about 13 MB for the 1.5B model) after every
reply, so the state always covers every token in `history.tokens`; the tokens
are a transcript, not an input. A context that never ends therefore needs no
compaction. When the history holds at least half its capacity at the next
prompt, `rwkv7_input` writes that prompt at offset 0 instead of appending and
increments `history_epoch` in the session metadata. The backend compares it with
the epoch in its state, moves `history_base` up to `seen_tokens` (every token it
absorbed now precedes the history) and continues from offset 0.

- The next history offset to process is `start_offset + seen_tokens -
  history_base`; `rwkv7_session_position` computes and checks it at start-up and
  before every prompt.
- Only the input frontend resets, only when the backend is idle (status `READY`
  or `HISTORY_FULL`), and the state is not touched, so a crash at any point
  leaves a state that matches the tokens it covers. A state whose epoch is more
  than one behind, or missing after a reset, stops the backend with an error.
- `MOIRAE_RWKV7_HISTORY_RESET_TOKENS` sets the threshold for the input
  frontend; the default is half the capacity. Tests use 40.
- A single reply is not reset in the middle: one that outgrows the free history
  still ends with `HISTORY_FULL`.
- State files are version 3 (`RWKVST03`, adds `history_base`); version 2 files
  load with a base of zero.
- The RWKV-7 build compiles in a 16,384-token context limit (`MOIRAE_CONTEXT_LIMIT=16384u` in
  the Makefile), which is also the history capacity, so the default threshold is 8,192 tokens.
- Verified: replies are byte-identical with and without resets, with a backend
  restarted every turn and with one persistent backend
  (`tests/test_rwkv7_session_e2e.sh`), and through the C gateway over seven
  turns with three resets.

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
