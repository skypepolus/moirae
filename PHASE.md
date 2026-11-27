## Development Phases & Implementation Roadmap



The engine is built bottom-up. Each milestone proves a critical system property—IPC, virtual memory alignment, zero-copy buffer bindings, and Metal compute—before moving to the next.

```text
+-------------------------------------------------------------------------------+
| Phase 1: Foundation & IPC Harness (The "Echo" Pipeline)                       |
| - Verify UDS latency (< 3 us) and POSIX SHM ring buffers                      |
| - Build end-to-end Tokenizer -> Echo Engine -> De-tokenizer data path         |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 2: AOT Model Compiler & Memory-Mapped Weights                           |
| - Write Python converter for Qwen 2.5 32B FP16 to 16 KB page-aligned binary   |
| - Implement C zero-allocation mmap weight loader                              |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 3: Session-Aware Linear KV Cache & Context Resets                       |
| - Implement MRU (Size 1) session tracking in the C backend                    |
| - Implement O(1) logical sequence wipes for sub-millisecond context switching |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 4: Native Metal Compute Backend & Standard GQA                          |
| - Write MSL kernels optimized for native FP16 Apple Silicon SIMDgroups        |
| - Integrate standard linear GQA, RoPE, RMSNorm, and GEMM/GEMV in C            |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 5: Frontend Multiplexing & Stateless Concurrency                        |
| - Shift multi-tenant state persistence entirely to the Input Frontend         |
| - Concatenate historical contexts with new prompts during session handoffs    |
+-------------------------------------------------------------------------------+

```

## Phase 1: Foundation & IPC Harness (The "Echo" Pipeline)



Goal: Validate complete multi-process IPC framing, zero-copy SHM ring buffers, and zero-allocation AOT tokenization before introducing model execution.

* [X] **AOT Vocabulary Generator**:


* Script in Python to process `tokenizer.json` for Qwen 2.5 ($152,064$ tokens).


* Export `qwen_vocab_aot.bin` with 16 KB aligned headers, string offset table, string data pool, and array-backed Radix Trie.




* [X] **Input Frontend Process**:


* Implement `mmap` wrapper for `qwen_vocab_aot.bin`.


* Implement zero-allocation BPE encoding via the mapped Radix Trie.


* Write token IDs into the POSIX SHM Input Ring Buffer and send `UDSControlFrame` over UDS.




* [X] **Echo Backend Engine**:


* Receive `UDSControlFrame` over UDS in $< 3\ \mu\text{s}$.


* Read token IDs from SHM ring buffer without allocation.


* Simulate generation by writing input token IDs directly into the SHM Output Ring Buffer.




* [X] **Output Frontend Process**:


* Receive output signal from UDS.


* Look up string pool byte offset directly from mapped vocabulary file.


* Stream string bytes directly to stdout.




* **Milestone Target**: End-to-end token round-trip latency $< 15\ \mu\text{s}$.



## Phase 2: AOT Model Compiler & Memory-Mapped Weights



*Goal: Achieve microsecond model load times using 16 KB page-aligned read-only FP16 binaries.*

* [X] **AOT FP16 Layout Compiler**:
* Build Python compiler to export Qwen 2.5 32B ($32.76\text{B}$ parameter) weights into contiguous IEEE 754 FP16 (`half`) tensors.
* Pad each tensor start byte offset to exact 16 KB boundaries (`0x4000`).


* Re-order FP16 weight matrices into SIMDgroup-friendly execution tiles ($8 \times 8$ or $16 \times 16$), eliminating quantization block-scale metadata.


* [X] **C Model Mapper**:


* Implement C parser using struct pointer casts directly against the mapped file header.


* Validate zero-copy buffer creation via `newBufferWithBytesNoCopy`.




* **Milestone Target**: Complete $61.03\text{ GiB}$ ($65.53\text{ GB}$) model binding time $< 1\text{ ms}$.

## Phase 3: Session-Aware Linear KV Cache & Context Resets



Goal: Build a high-throughput, fragmentation-free KV cache that optimizes for single-stream decode while supporting rapid multi-tenant switching.

* [X] **Monolithic Linear KV Allocator**:


* Allocate the current contiguous $8.00\text{ GiB}$ POSIX SHM pool (supporting up to $32,768$ tokens in FP16 at $256\text{ KiB/token}$) bound directly via `newBufferWithBytesNoCopy`.
* Remove complex Paged Block Table abstractions to allow direct sequential memory access by the GPU.




* [X] **MRU (Size 1) Session Tracking**:


* Track `active_session_id` and `current_seq_len` inside the backend engine loop.


* Implement differential logic: bypass pre-fill for continuous identical-session tokens; trigger $O(1)$ index reset and full pre-fill when a new session ID is detected over UDS.




* **Milestone Target**: Zero-allocation context reset overhead $< 10\ \mu\text{s}$ during session handoff.



## Phase 4: Native Metal Compute Backend & Standard GQA



Goal: Implement high-throughput inference kernels written in Metal Shading Language (MSL), with precision-specific builds and a legacy fallback.

* [X] **Core Operator Kernels**:


* Fused RMSNorm and Rotary Position Embeddings (RoPE) MSL kernels.


* Native FP16 GEMV/GEMM kernels and Q8_0 GEMV/GEMM kernels with block dequantization, using Metal SIMD-group matrix operations.
* [X] **Linear Grouped-Query Attention (GQA)**:

* MSL compute shader reading sequentially from the monolithic zero-copy KV SHM buffer.

* GQA 5:1 kernels for Qwen 2.5 32B geometry, using a SIMD group per query head and avoiding per-key threadgroup reductions.

* [X] **Precision-Specialized Builds**:

* Build separate FP16 and Q8_0 executables with precision-specific AOT weight formats and kernel providers.

* [X] **Metal 4 Prefill GEMM**:

* Dispatch MPP `matmul2d` for prefill batches of at least 64 tokens on supported devices, retaining the legacy SIMD-group path.

* Use direct device-memory FP16 weight reads by default; retain staged FP16 as an A/B override. Q8_0 stages dequantized weights.




* [X] **Objective-C Metal Bridge**:


* Construct and dispatch Metal command buffers through the Objective-C bridge in `metal_bridge_qwen.m`.




* **Milestone Target (not yet met)**: Achieve $> 80\%$ of theoretical DRAM memory bandwidth (approximately $9.37\text{ tokens/sec}$ at $614\text{ GB/s}$) during single-stream FP16 decode ($> 7.5\text{ tokens/sec}$ for $61.03\text{ GiB}$ weights). Recent runs measured approximately 7.1–7.3 tokens/sec; see [PERFORMANCE.md](PERFORMANCE.md).

### Phase 4 Performance Follow-Up

* [X] **FP16 Direct-Read MPP Experiment**:

* On an M5 Max, a 418-token prompt measured a 306.36 tok/s median with direct MPP weight reads versus 205.88 tok/s with staged weights (1.49×). This is an exploratory result with a slow staged outlier; rerun under controlled thermal conditions before treating the exact gain as stable.

* [ ] **Tiled MPP Attention**:

* Replace serial per-query key traversal during prefill with tiled QKᵀ/PV products and online softmax, preserving causal masking and the legacy fallback.

* [ ] **Controlled Performance Suite**:

* Warm up the GPU, alternate variants, use at least five repetitions at multiple prompt lengths, fix decode length, and report medians separately for prefill and decode.



## Phase 5: Frontend Multiplexing & Stateless Concurrency



Goal: Enable massive agent concurrency and unbounded state retention by moving context management entirely out of the GPU backend.

* [ ] **Frontend State Orchestrator**:


* Update the Input Frontend process to persist chat histories and tool-use contexts for all dormant agents.


* Implement automatic token concatenation (Context + New Prompt) when waking a dormant agent.




* [ ] **Bulk Context Transfer Pipeline**:


* Wire the frontend to stream full concatenated sequences into the POSIX SHM Input Ring Buffer upon session switch.


* Validate stability of continuous, full-sequence parallel pre-fills on the backend Metal engine without memory fragmentation.




* **Milestone Target**: Support unlimited persistent dormant agent contexts managed by the host filesystem, with backend re-prefill functioning as the sole gating latency.

## Follow-up: reliability and verification (proposed)

These items come from live runs of the Moirai C gateway against real models and
are not yet scheduled. They keep inference in Moirae and leave orchestration in Moirai.

* [ ] **Recurrent models: state checkpoint instead of compaction (decided
  direction, not started)**: transformers keep memory compaction. For the
  recurrent engines (RWKV-7 and Mamba) the backend writes the model state when
  the session history reaches half its capacity, then resets the history, instead
  of compacting. This is exact, not lossy, because a recurrent state already
  summarises every earlier token: state(checkpoint) plus the tokens after it
  reproduces the state bit for bit. Requirements: write the state next to the
  history with a temporary file and `rename`, after the turn that crossed half
  capacity and before the next prompt is accepted; record the checkpoint's
  token count in the session metadata (a version bump) and start the history
  empty after it, because history offsets are absolute; load a checkpoint only
  when its model fingerprint and precision match (`rwkv7_session_state_load`
  already checks a fingerprint); keep the previous checkpoint until the new one
  is complete. Replay after a crash is then checkpoint plus tail; if the
  checkpoint is missing or mismatched, Moirai re-primes from its own transcript
  (`conversation.json`), because the history no longer holds the whole
  conversation. Granite-H is not pure: its 4 attention layers keep a KV cache that
  grows, so it needs compaction or a KV dump too. This also bounds a runaway
  reply, but does not fix end-token leakage itself.
* [ ] **End-token leakage**: Granite 4.2 and Mamba-Codestral keep generating
  past `<|im_end|>` / `</s>` into invented turns, including on single-turn
  prompts. Decide whether the engine stops on the template's end token or the
  output frontend must truncate, and add a fixture that fails when text follows
  the end token.
* [ ] **Unterminated tool calls (watch)**: Granite ended a reply inside
  `<tool_call>` without `</tool_call>` (valid JSON followed by `[]}`), but only
  while the Moirai gateway was feeding a "new" session another conversation's
  transcript (fixed in Moirai). It has not recurred in 28 clean runs. Keep the
  evaluation in `moirai/tests/e2e_granite.py` running and only investigate the
  engine or output frontend if it returns with a clean prompt.
* [ ] **ThreadSanitizer and fuzzing**: run the frontends and backends' shared
  state paths under TSan, and fuzz the wire parser and AOT header readers.
* [ ] **Warm embedding process**: the MiniLM process is started for every
  history search. Evaluate a long-lived embedding session with the same
  weight-identity checks.
* [ ] **Test hygiene**: stale `fake_moirae.py` backend and output-frontend
  processes from interrupted test runs were found still running after many
  hours. Make the fixture reap its children on abnormal exit.

