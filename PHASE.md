## Development Phases & Implementation Roadmap



The engine is built bottom-up. Each milestone proves a critical system property—IPC, virtual memory alignment, zero-copy buffer bindings, and Metal compute—before moving to the next.

Phases 1 to 5 are the original plan, written for Qwen 2.5 32B; the later engines (see the README) reuse the same three-process layout. The diagram below is the original plan, and the notes under each phase say where the code differs from it. Moirae runs on Apple silicon only: Intel Macs are not supported (the engines bind file mappings into Metal buffers with `newBufferWithBytesNoCopy`, which relies on Apple silicon's unified memory; the root `make` refuses to run on an Intel Mac).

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




* [ ] **Historical echo backend (abandoned)**:


* Receive `UDSControlFrame` over UDS in $< 3\ \mu\text{s}$.


* Read token IDs from SHM ring buffer without allocation.


* Simulate generation by writing input token IDs directly into the SHM Output Ring Buffer.




* [X] **Output Frontend Process**:


* Receive output signal from UDS.


* Look up string pool byte offset directly from mapped vocabulary file.


* Stream string bytes directly to stdout.




* **Milestone Target**: End-to-end token round-trip latency $< 15\ \mu\text{s}$.

**Abandoned (superseded).** *Status: the echo harness was superseded by the real engines. There is no echo backend and no SHM ring buffers: the input frontend appends token IDs to the session's file-backed `history.tokens` (with `context.meta`) under `~/.moirae/session/<id>/` and sends a `UDSControlFrame` (`include/shm_ipc_protocol.h`) over UDS; the backend streams `UDS_CMD_ECHO_TOKEN` frames to the output frontend. `tests/test_ipc_echo.c` is an empty file and no Makefile target builds it, and `create_shared_memory()` in `shared/shm_utils.c` has no callers. The vocabulary AOT (`qwen_vocab_aot.bin`) is still produced by `../ananke/tools/qwen_export/convert_vocab_aot.py` and mapped by the frontends. The latency figures were not re-measured.*



## Phase 2: AOT Model Compiler & Memory-Mapped Weights



*Goal: Achieve microsecond model load times using 16 KB page-aligned read-only FP16 binaries.*

* [X] **AOT FP16 Layout Compiler**:
* Build Python compiler to export Qwen 2.5 32B ($32.76\text{B}$ parameter) weights into contiguous IEEE 754 FP16 (`half`) tensors (`../ananke/tools/qwen_export/convert_deepseek_safetensors_aot.py`, from the Safetensors checkpoint; Q8_0 and Q4_K_M files come from GGUF shards through `convert_weights_aot.py`).
* Pad each tensor start byte offset to exact 16 KB boundaries (`0x4000`).


* Re-order FP16 weight matrices into SIMDgroup-friendly execution tiles ($8 \times 8$ or $16 \times 16$), eliminating quantization block-scale metadata. **Abandoned.** *Not done and no longer planned: the converters keep each tensor row-major (the quantized types keep their block scales), and the kernels read it that way.*


* [X] **C Model Mapper**:


* Implement C parser using struct pointer casts directly against the mapped file header.


* Validate zero-copy buffer creation via `newBufferWithBytesNoCopy`.




* **Milestone Target**: Complete $61.03\text{ GiB}$ ($65.53\text{ GB}$) model binding time $< 1\text{ ms}$.

## Phase 3: Session-Aware Linear KV Cache & Context Resets



Goal: Build a high-throughput, fragmentation-free KV cache that optimizes for single-stream decode while supporting rapid multi-tenant switching.

* [X] **Monolithic Linear KV Allocator**:


* Allocate the current contiguous $8.00\text{ GiB}$ pool (supporting up to $32,768$ tokens in FP16 at $256\text{ KiB/token}$) bound directly via `newBufferWithBytesNoCopy`. The pool is now a temporary file-backed `mmap` (`create_temp_kv_cache` in `shared/shm_utils.c`, under `$MOIRAE_TMP`), not POSIX SHM; the Qwen 2.5 32B default context is `MOIRAE_CONTEXT_LIMIT` = 32,768 tokens (131,072 for the DeepSeek-R1 build).
* Remove complex Paged Block Table abstractions to allow direct sequential memory access by the GPU.




* [X] **Single-session backend tracking**:


* Track the backend's bound `session_id` and `current_seq_len` inside the engine loop.


* Reuse the live session's offsets for its next prompt. Switching to another session is performed by the
  coordinator with a separate backend process, not inside this backend. **(The original in-process MRU plan is abandoned:
  see the status below.)**

*Status: the first half is as built (`processed_history_end` and `current_seq_len` in `qwen_engine.c`; only the tokens appended since the last reply are prefilled). The second half changed: a backend is started for one session (`--session-id`), claims it with a lock, and ignores frames for any other session id, so a new session gets its own backend (started by Moirai) that prefills the session's `history.tokens` when it starts, and there is no in-process session switch to reset. The $< 10\ \mu\text{s}$ figure was not measured.*




* **Milestone Target**: Zero-allocation context reset overhead $< 10\ \mu\text{s}$ during session handoff.



## Phase 4: Native Metal Compute Backend & Standard GQA



Goal: Implement high-throughput inference kernels written in Metal Shading Language (MSL), with precision-specific builds and a legacy fallback.

* [X] **Core Operator Kernels**:


* Fused RMSNorm and Rotary Position Embeddings (RoPE) MSL kernels.


* Native FP16 GEMV/GEMM kernels and Q8_0 GEMV/GEMM kernels with block dequantization, using Metal SIMD-group matrix operations.
* [X] **Linear Grouped-Query Attention (GQA)**:

* MSL compute shader reading sequentially from the monolithic zero-copy KV SHM buffer.

* GQA 5:1 kernels for Qwen 2.5 32B geometry, using a SIMD group per query head and avoiding per-key threadgroup reductions. (Decode attention is now three kernels, `qwen_gqa_decode_scores`, `_softmax` and `_values`; prefill uses `qwen_causal_gqa_batched`.)

* [X] **Precision-Specialized Builds**:

* Build separate FP16 and Q8_0 executables with precision-specific AOT weight formats and kernel providers. A Q4_K_M executable (Q4_K and Q6_K tensors, `qwen_backend_q4_k_m`) is built the same way; `make qwen_all` builds all three, and `make` with no target builds `qwen_all`. Q4_K_M prefill batches of 256 tokens or more are predecoded to FP16 (`MOIRAE_QWEN_Q4_PREDECODE`, `0` turns it off).

* [X] **Metal 4 Prefill GEMM**:

* Dispatch MPP `matmul2d` for prefill batches of at least 64 tokens on supported devices, retaining the legacy SIMD-group path.

* Use direct device-memory FP16 weight reads by default; retain staged FP16 as an A/B override. Q8_0 stages dequantized weights.




* [X] **Objective-C Metal Bridge**:


* Construct and dispatch Metal command buffers through the Objective-C bridge in `metal_bridge_qwen.m`.




* **Milestone Target (met only at short context)**: Achieve $> 80\%$ of theoretical DRAM memory bandwidth (approximately $9.37\text{ tokens/sec}$ at $614\text{ GB/s}$) during single-stream FP16 decode ($> 7.5\text{ tokens/sec}$ for $61.03\text{ GiB}$ weights). Earlier runs measured approximately 7.1–7.3 tokens/sec; after the decode kernel rework, FP16 measured 7.7 tokens/sec with short prompts and 7.12–7.52 with a 1,452-token context (single runs, M5 Max); see [PERFORMANCE.md](PERFORMANCE.md).

### Phase 4 Performance Follow-Up

* [X] **FP16 Direct-Read MPP Experiment**:

* On an M5 Max, a 418-token prompt measured a 306.36 tok/s median with direct MPP weight reads versus 205.88 tok/s with staged weights (1.49×). This is an exploratory result with a slow staged outlier; rerun under controlled thermal conditions before treating the exact gain as stable.

* [X] **Tiled MPP Attention (Granite default, experimental elsewhere)**:

* Replace serial per-query key traversal during prefill with tiled QKᵀ/PV products and online softmax, preserving causal masking and the legacy fallback. Implemented as `qwen_causal_gqa_batched_metal4`. It is now the default for Granite 4.2 on supporting Metal 4 devices, for prefill batches of at least 64 tokens; other dense engines retain the explicit `MOIRAE_QWEN_MPP_ATTENTION=1` opt-in.

* [ ] **Controlled Performance Suite**:

* Warm up the GPU, alternate variants, use at least five repetitions at multiple prompt lengths, fix decode length, and report medians separately for prefill and decode. *Partly in place: `tests/decode_regression.py` (fixed prompts, greedy-token comparison and decode tok/s) and `tests/benchmark_log.py` (one 1.4K-token prompt, one trial per row, appended to `BENCHMARK.md`); neither does the warm-up, alternation and five repetitions, and the PERFORMANCE.md comparisons were run by hand.*



## Phase 5: Frontend Multiplexing & Stateless Concurrency



Goal: Retain dormant session state in files and let the coordinator start or resume the owning backend.

*Status: built, but not in the form planned. Session state lives in files under `~/.moirae/session/<16-hex-id>/` (`context.meta`, `history.tokens`; `shared/qwen_session.c`, `tools/qwen_session_create.c`), every backend serves one session, and Moirai starts and stops backends per session.*

* [X] **Frontend State Orchestrator**:


* Update the Input Frontend process to persist chat histories and tool-use contexts for all dormant agents. *The input frontend appends each prompt's tokens to the session's `history.tokens`; tool-use context and conversation records stay in Moirai, by design.*


* Implement automatic token concatenation (Context + New Prompt) when waking a dormant agent. *The history file is the concatenation: a prompt is appended, and a backend started for a dormant session prefills the stored history (or resumes from a checkpoint, see below).*




* [X] **Bulk Context Transfer Pipeline**:


* Wire the frontend to stream full concatenated sequences into the POSIX SHM Input Ring Buffer upon session switch. **Abandoned (replaced).** *Replaced: there are no ring buffers; the backend reads the token IDs in place from the mapped history file (`history_buffer` in `qwen_engine.c`) and prefills them in chunks of up to 2,048 tokens.*


* Validate stability of continuous, full-sequence parallel pre-fills on the backend Metal engine without memory fragmentation. *Every engine reserves its worst-case memory once at start-up (see "Fixed memory in every engine" below); no separate stability test exists.*




* **Milestone Target**: Support unlimited persistent dormant agent contexts managed by the host filesystem, with backend re-prefill as the sole gating latency. *Met up to the context window: a session's history file holds `MOIRAE_CONTEXT_LIMIT` tokens. Beyond that Moirai compacts (transformers) or the history starts over (RWKV-7, Mamba-Codestral), see below.*

## Follow-up: reliability and verification

These items come from live runs of the Moirai C gateway against real models. Most are done; the unchecked ones are still open. They keep inference in Moirae and leave orchestration in Moirai.

* [x] **Recurrent models: history reset instead of compaction**: transformers
  keep memory compaction; recurrent models rewind their history once a saved
  state covers it. Both are done for **RWKV-7** and **Mamba-Codestral**
  (pure Mamba2). Granite-H, Zamba2 and Jamba also keep an attention cache the
  size of the context window, so a reset would gain nothing for them; they get
  compaction and a restart checkpoint instead (next item).
* [x] **Hybrids (Granite-H, Zamba2, Jamba): compaction and a restart checkpoint**: their few
  attention layers keep a key/value cache as large as the context window (about 16 KB a token
  for Granite-H and Jamba, about 370 KB for Zamba2, whose window is only 4,096 tokens), and the
  session history is created at that same size, so starting the history over cannot extend
  a chat. What they get instead:
  - *Compaction* is the gateway's, as for transformers. It already covered ChatML and
    Granite-H templates; Zamba2's template (`chatml_no_system`, which renders a system message
    like ChatML) now qualifies too, and so does Kanana's. Jamba is a base model with no chat
    turns, and Codestral's template folds a system message into the user turn, so neither
    qualifies. A live Zamba2 chat with a 512-token budget compacted at turn 6 and still
    answered a question about turn 1 from the summary.
  - *A restart checkpoint*, built with `-DMOIRAE_STATE_CHECKPOINT=1` (backends of the three
    hybrids only; their frontends never reset a history). The backend keeps its cache in
    `<session>/attention.kv` and, once the history has grown by an interval since the last
    checkpoint (`MOIRAE_HISTORY_CHECKPOINT_TOKENS`; by default a quarter of the context
    window, clamped to 512–8,192 tokens), flushes that file and then writes `mamba.state`
    (`MAMBA_CHECKPOINT_HAS_KV` in its `flags`). A restarted backend that finds both, with a
    matching fingerprint and a cache of the right size, resumes at `covers_end` and prefills
    only what came after; otherwise it replays the history as before. The cache only grows,
    so positions below `covers_end` stay valid, and the order (cache first, state second)
    makes a crash between them harmless. The file is removed when a backend exits with no
    checkpoint, and a leftover one after a crash is accepted by the session layer (it still
    refuses any other stale cache).
  - Exact: `tests/test_hybrid_checkpoint.py` gives each hybrid a restart before every turn,
    with a graceful exit and with `SIGKILL`, and the token history equals that of one backend
    that never restarts. A replay is deliberately not the reference: it batches the earlier
    tokens differently, and on Granite-H a near-tied logit then changes a greedy token.
  - Cost: a checkpoint writes the Mamba state (151 MB for Granite-H, 148 MB for Zamba2, 15 MB
    for Jamba) plus the cache pages written since the last one, a fraction of a second every
    interval.
  - The checkpoint code lives in `granite_h_engine.c`, one copy for these three and for Codestral
    (`checkpoint_save`/`checkpoint_load`, `MOIRAE_STATE_CHECKPOINT` or `MOIRAE_HISTORY_CHECKPOINT`).
    The Qwen3.5/3.8 engine has its own copy (next item); only the file format,
    `include/mamba_checkpoint.h`, is shared.
* [x] **Qwen3.5/3.8 (27B, Gated DeltaNet plus gated attention): KV cache and state checkpoint, and a
  context limit per precision**: this engine (`engines/qwen3.5/`, `make qwen3_5_all`; `make
  qwen3_5_v35_all` builds Qwen3.5-27B under its own name into `build/qwen3.5-27b`) is a hybrid
  too, so it gets a restart checkpoint rather than a history reset.
  - *Context limit.* It is compiled into the backend, the session tools and both frontends of a
    precision, which are built together in `build/qwen3.8-27b/<precision>/` so they agree.
    `tools/qwen_context.py` picks the largest of 16K, 32K, 64K, 128K and 256K tokens whose KV
    cache (64 KiB a token, a sparse file) fits in 75% of the Mac's memory beside that precision's
    weights, so FP16 gets less than Q4_K_M on the same Mac. Override with `QWEN35_27B_CONTEXT=N`
    (all precisions) or `QWEN35_27B_CONTEXT_fp16`, `_q8_0`, `_q4_k_m` in the Makefile;
    `tests/test_qwen_context.py` (`make test_qwen_context`) checks the arithmetic.
  - *Checkpoint.* On by default (`MOIRAE_QWEN_CHECKPOINT=0` turns it off). The backend keeps the
    cache in `<session>/attention.kv` and, every `MOIRAE_HISTORY_CHECKPOINT_TOKENS` tokens (default
    8,192) and when it stops, writes `mamba.state` once the cache is on disk; a restarted backend
    that finds both for this history resumes there. The cache rows are written with `write` and
    `fsync`, because pages the GPU wrote are not dirty to `msync`. Conversations with pictures are
    not checkpointed. A restart was measured at 2.2 s against 65 s for 22,068 tokens (commit
    `b942bbf`; not re-measured).
  - *Disk limit.* The kept caches are only a backup of what the history can rebuild, so those over
    `MOIRAE_KV_CACHE_LIMIT_BYTES` (default 32 GiB, `0` for no limit) are removed least recently
    used first, never the running session's (`shared/kv_cache_limit.c`, `make test_kv_cache_limit`).
    At each checkpoint and resume, the Qwen3.5/3.8 backend also punches holes in
    each cache block beyond the positions covered by the checkpoint
    (`moirae_kv_release_tail`), so an inflated sparse file's apparent tail does
    not remain allocated on disk.
  - Exact: `tests/test_qwen3_5_checkpoint.py` (`make test_qwen3_5_checkpoint`, greedy build, needs
    the Q4_K_M weights) restarts or kills the backend before every turn and requires the history of
    one uninterrupted backend.
* [x] **Recurrent models: details of the reset**
  - *RWKV-7* saves its state (about 13 MB) after every reply. When the history
    holds at least half its capacity (`MOIRAE_RWKV7_HISTORY_RESET_TOKENS`
    overrides the threshold) the input frontend writes the next prompt at
    offset 0 and bumps `history_epoch` in the session metadata (the old padding
    word); the backend adopts the epoch and keeps its state. See `RWKV.md`.
  - *Mamba-Codestral* keeps its state only in memory (268 MB), so the backend
    writes `mamba.state` (`include/mamba_checkpoint.h`) after the reply that
    takes the history to half of `min(history capacity, context limit)`
    (`MOIRAE_HISTORY_CHECKPOINT_TOKENS` overrides it), before it releases the
    session. The input frontend starts the history over only while that file
    covers the whole history of the current epoch, and increments
    `history_epoch`; the running backend adopts it. A restarted backend resumes
    from the checkpoint instead of replaying the history (up to 131,072 tokens
    at about 150 tokens/s), and after a reset it must, because the tokens are
    gone. The checkpoint carries a fingerprint of the model, precision and
    weights, and a backend refuses to start on a reset history whose checkpoint
    is missing or does not match. Enabled by `-DMOIRAE_HISTORY_CHECKPOINT=1`,
    which only the Codestral build sets, so no other engine's frontend changes.
  - Exact, not approximate: replies are byte-identical with and without resets
    (`tests/test_rwkv7_session_e2e.sh`; `tests/test_mamba_history_reset.py`,
    where later turns ask for facts from before a reset), with a backend
    restarted every turn and with one persistent backend.
  - Limits: the reset happens between replies, so one reply that outgrows the
    free history still ends with `HISTORY_FULL`/`CONTEXT_FULL`. A frontend that
    crashes between moving the end offset and bumping the epoch leaves a session
    the backend refuses to start; delete it, since its prompt was never sent.
* [x] **Tokenizer regression for SentencePiece-style models (fixed)**: the
  shared C tokenizer (`../ananke/src/ananke_bpe.c`, since `d6735ee`) found a
  character's token with a binary search whose upper bound moved one too far
  (`high = mid - 1` on a half-open range). It skipped entries, and could read
  before the table, so Mamba-Codestral, Jamba and Zamba2 text fell back to byte
  tokens that no merge applies to: `" Hello"` gave six IDs instead of
  `[23325]`, and Codestral answered "your message is unclear" to every prompt
  tokenized by the frontends or the Moirai gateway. The other 13 tokenizers do
  not use that lookup. Now `tests/test_bpe_tokenizer.py` passes for all 16
  installed tokenizers (0 mismatches over about 8,500 texts each; it covers every
  `$MOIRAE_PATH/models/*/tokenizer.json`, so the count follows what is installed) and also
  always runs a synthetic SentencePiece tokenizer, so it fails without any model
  installed. Binaries and installed vocabularies from before the bug are
  unaffected; those built since need rebuilding.
* [x] **Frontends follow PROTOCOL.md (done)**: the input side is one implementation
  (`include/input_protocol.h`: parsing, ACK/NAK/CAN, appending to the history, starting
  it over) that each frontend completes with its tokenizer, control tokens, template and history
  policy, and `tests/test_input_protocol.py` runs the same cases against Granite 4.2,
  Mamba-Codestral and RWKV-7 (input and output). That brought RWKV-7 in line: `--prompt`, SOH
  streams, `GS`/`US` in `--raw` (which now adds nothing), CAN with nothing appended when no
  backend runs, a history-full reply ending ETB, valid UTF-8 and escaped bytes, `--once`,
  `--color`, and EOT only with `--stream`. RWKV's tokenizer no longer turns the text
  `<|endoftext|>` into token 0. A prompt sent with `--raw` for a new RWKV session now begins with
  `GS <|endoftext|>`.
  **Review of all 14 built frontends** (the suite covered 3 of them): it now runs 24 cases (22 when
  this review was written; two more came with the full-session and raw-prompt phrases below) against
  every family: Qwen 32B and 72B, DeepSeek-R1 (Qwen and Llama), DeepSeek-V2, Kanana, BitNet,
  Falcon3, Granite-H, Zamba2 and Jamba as well. The Qwen3.5/3.8 frontend (`qwen3_5_input_frontend`,
  the same `input_qwen.c` with picture and video input) is not in that suite; `make
  test_qwen3_5_input_images` and `test_qwen3_5_input_video` cover its extra input. All passed, and the output frontend's escaping
  matches the protocol (a held incomplete character is written as `US \xXX` before a control
  token or the end, bytes that are not text are escaped). It found two defects, both fixed:
  * **Out-of-bounds write.** In the template path of `input_qwen.c` the template's own control
    tokens after the user's text were written without a bounds check, so a message that filled the
    token array exactly wrote one `uint32_t` past it (confirmed with AddressSanitizer:
    `global-buffer-overflow`, WRITE of size 4, at `submit_prompt.token_ids`), and the room left
    for the following text then went negative. It affected ten of the families, and a gateway
    client could trigger it just by choosing a message length. The frontend now refuses such a
    prompt with CAN ("Prompt exceeds the context window"). **Installed copies of the frontends
    under `~/.moirae/bin` need rebuilding and reinstalling.**
  * **Exit status.** `--raw --prompt ""` wrote CAN but exited 0; the protocol says 0 only after
    ACK.
  * **Full sessions and raw prompts.** A session marked full said "Session is not ready (status 4)",
  and a raw prompt that filled the window said it "names a control token the model does not have";
  both now say the prompt exceeds the context window. The RWKV tokenizer prints its size phrase too.
  The phrases a CAN uses for a prompt that is too large are now part of the protocol, because the
  gateways map them to HTTP 400 `context_length_exceeded`; every frontend's tests check them.
  * **Control-token tables.** Each frontend's `*_tokens.c` (the Qwen3.5/3.8 one included) is
    generated by `../ananke/tools/qwen_export/convert_vocab_aot.py`. `control_tokenize` returns at once
    for a text whose length no control token has (`control_token_lengths[]`), and `print_token`,
    which runs for every generated token, checks the table's id range and then searches the
    id-sorted table by halves instead of scanning it (Falcon3 has 2,022 entries).
    `../ananke/tests/test_control_tokens_source.py` compiles the generated C and compares it with a
    linear reference for every id and every text length. Commit `d73ef53` regenerated the 14
    frontend sources.
* [x] **Message length limit per model (done)**: the frontends refused any message or segment
  over 16 KB, so a file a coding client reads failed with HTTP 502. The limit is now four bytes of
  text per token of the model's context window, 16 KB to 1 MB, and is a build setting of the
  tokenizer (`ANANKE_BPE_MAX_TEXT` from `MOIRAE_CONTEXT_LIMIT`); the frontends use static buffers
  sized from the same rule (`INPUT_MAX_TEXT`) for text, and an anonymous mapping for the
  tokenizer's working memory. The tokenizer allocates nothing: the caller passes a work buffer
  (`ANANKE_BPE_WORK_SIZE`, 130 bytes per byte of text) and text that does not fit it fails. Its
  merge step is a heap, not a quadratic scan. A frontend measured 6.5 MB resident for a 1 KB
  message and 19 MB for a 300 KB one.
  Done since: a message over the limit is refused by the frontend and both gateways now answer
  HTTP 400 `context_length_exceeded` instead of 502 (see `../moirai/CHANGELOG.md`).
* [x] **Fixed memory in every engine (done)**: a backend works out its worst case from the
  model and reserves it once, so nothing allocates while it runs. `include/moirae_memory.h`
  has `moirae_reserve()` (anonymous, zeroed, page-aligned `mmap`) and `moirae_budget_check()`.
  A reservation succeeds even beyond physical memory (measured: 4× RAM of `mmap`, 1.3 TB of
  Metal buffers on a 128 GB machine), so the check compares the budget with `hw.memsize` and
  each backend logs `Memory budget: … mapped weights + … reserved = … of … physical` and
  refuses to start when it does not fit. Untouched reservations cost nothing: every engine
  sits at 14–18 MB resident right after reserving up to 41 GB. The budget adds the mapped
  weights, the key/value cache and every Metal buffer the bridge created (`allocatedSize`).
  * **RWKV-7 decodes and prefills on the GPU.** Decode ran the layer's elementwise work on the
    CPU between five GPU submissions per layer (121 command buffers per token) and copied the
    recurrent state in and out every time; it did 35 tokens/s, and prefill ran one token at a
    time. A token is now one command buffer: every operation is a Metal kernel
    (`rwkv7_state.metal`, `rwkv7_forward.m`), the state lives in shared memory the GPU updates
    in place (the state arrays start on a page; `rwkv7_metal_wrap_state`), and a prompt goes
    through up to 16 tokens at a time (`rwkv7_model_prefill`), reading each weight once for the
    batch, on the matrix units for FP16. On an M5 Max, FP16: decode 35 to 142 tokens/s, prefill 35 to
    about 1,490 tokens/s (Q8_0: decode 205, prefill 1,360). Greedy IDs and logits match the earlier path (at most 1e-4 over 300
    tokens), batched prefill matches one-token-at-a-time (`test_rwkv7_decode`), and a Continue
    case takes 6 s instead of 54 s. Details and the benchmark (`tests/bench_rwkv7.c`, which has no
    Makefile target) are in
    `PERFORMANCE.md`. Two things found on the way: the Metal fast-math `tanh` returns NaN for
    large inputs, which greedy decoding reads as token 0 (an empty reply) - a real tool prompt
    triggered it, so the kernel clamps its input, the forward pass refuses non-finite logits, and
    `tests/fixtures/rwkv7_tool_prompt_tokens.txt` is a regression test; and the first-stage
    low-rank matrices are kept transposed (50 MB) because reading them as stored took 1.5 ms of
    every 8 ms token.
  * **RWKV-7** no longer calls `malloc`, `calloc`, `realloc` or `free`: the model, tensor table,
    metadata copy and residual are one reservation with fixed limits (`RWKV7_MAX_*` in
    `rwkv7_metal.h`; a model beyond them is refused when opened), the state and its arrays are
    one reservation, the Metal context carries its own workspaces, the fingerprint hash uses a
    16 KB stack buffer, the logits are a static array, and the session state is read straight
    into the arrays (after the file size is checked, so a short or long file still leaves the
    state untouched). `rwkv7_metal_reserve()` creates every Metal scratch buffer when the model
    opens; `test_rwkv7_decode` asserts that the first token allocates none. Same tokens per
    second as before (34.5 against 34.7, within the run-to-run spread).
  * **Qwen, DeepSeek-R1 and Granite 4.2** (one bridge, three copies): `metal_reserve()` creates
    the decode attention scores for `MOIRAE_CONTEXT_LIMIT` and the two Q4 predecode buffers
    when the CPU-predecode build is used, instead of on first use; a call that exceeds the
    reservation stops the backend.
  * **Kanana and DeepSeek-V2** create their prefill score, probability and latent buffers with
    the other batch buffers, sized from `BATCH_SCORE_BUDGET` and the context (about 1.5 GiB of
    scores each), and no longer free and recreate them while prefilling.
  * **Granite-H family, BitNet family**: they already created everything at start-up, so they
    only gained the budget.
  * **Qwen3.5/3.8**: it also gained the budget check (`moirae_budget_check` over the mapped
    weights, the KV pool and the Metal buffers); its context limit is chosen per precision so
    that the budget fits (see the Qwen3.5/3.8 item above). It does not use `moirae_reserve`.
  Alignment: the reservations are only wrapped in Metal buffers where they already were (the
  mapped weights and key/value cache); the scratch buffers come from `newBufferWithLength`. The
  RWKV arena slots keep their 16-byte alignment, which is enough because the kernels read them
  as `device` buffers and take parameters through `setBytes`.
  Not changed: MiniLM and TinyRoBERTa, which are small stand-alone tools with fixed buffers.
* [x] **Oracle runs differed on every run because the backends sampled (not an engine bug)**:
  the default builds sample with each model's recommended temperature and a new seed on every
  start (Qwen 0.7, DeepSeek-R1 0.6, Kanana 0.6, BitNet 0.6, DeepSeek-V2 0.3, Devstral 0.15,
  Qwen3.5/3.8 1.0 or 0.6 for the Qwen3.5-27B build, Granite 4.2 its own default); the Granite-H
  family, Mamba-Codestral and the other Mamba builds default to greedy, and RWKV-7 is hard-coded greedy.
  `tests/test_greedy_oracle.py`
  compares tokens with a greedy reference, so it needs `SAMPLING=-DMOIRAE_TEMPERATURE=0`,
  which every `make test_*_oracle` target sets except `test_qwen3_5_oracle` and
  `test_qwen3_5_v35_oracle` (they are not in the Makefile's override list, so pass
  `SAMPLING=-DMOIRAE_TEMPERATURE=0` by hand). The individual commands also need
  that explicit override. Running the script by hand against the default
  builds gave different tokens each run, which I first took for non-determinism in the
  engines. Built greedy, every engine with captured oracle evidence passes
  with this change in place (Granite 4.2 8B,
  Qwen, DeepSeek-R1, DeepSeek-V2, Kanana, BitNet, Falcon3, Granite-H, Codestral and Zamba2;
  46 of 51 cases match exactly and the other five are near-ties). The script now stops with a
  message when the backend log shows it is sampling.
* [x] **End-token leakage (fixed in Moirai; the engines were right)**: Granite 4.2
  and Mamba-Codestral ran on into invented turns only when driven through the
  Moirai gateway. Their backends stop at the template's end token, and the
  frontends' own templates stop cleanly (`What is the capital of France?` ends
  with EOS in 7 tokens). The gateway, however, sent the special tokens of every
  non-ChatML template (`<|im_start|>`, `<|im_end|>`, `<think>`, `<s>`, `[INST]`,
  `</s>`, the Granite-H and DeepSeek markers) as ordinary text, so Granite saw
  96 tokens of `<`, `|`, `im`, `_start` where the frontend makes 26, and
  Codestral never saw `[INST]` as a token. A model that has never seen its end of
  turn as one token does not reliably produce it. The gateways now send those
  tokens as control tokens and keep message text as text; see `../moirai/CHANGELOG.md`.
* [ ] **Unterminated tool calls (watch)**: Granite ended a reply inside
  `<tool_call>` without `</tool_call>` (valid JSON followed by `[]}`), but only
  while the Moirai gateway was feeding a "new" session another conversation's
  transcript (fixed in Moirai). It has not recurred in 28 clean runs. Keep the
  evaluation in `../moirai/tests/e2e_granite.py` running and only investigate the
  engine or output frontend if it returns with a clean prompt.
* [ ] **ThreadSanitizer and fuzzing**: run the frontends and backends' shared
  state paths under TSan, and fuzz the wire parser and AOT header readers.
  (Nothing of this exists in Moirae yet. Moirai has `make tsan` and `make fuzz`, with libFuzzer
  harnesses in `../moirai/tests/fuzz/` for the BPE, RWKV and WordPiece tokenizers among others; they
  do not cover Moirae's frontends, backends, wire parser or AOT header readers.)
* [ ] **Warm embedding process**: the MiniLM process is started for every
  history search. Evaluate a long-lived embedding session with the same
  weight-identity checks.
* [x] **Test hygiene**: `fake_moirae.py` backend and output-frontend processes
  now exit when their gateway parent disappears, including when adoption by
  PID 1 happens before fixture initialization. A regression test deliberately
  orphans both roles and verifies that they terminate.

