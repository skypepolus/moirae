## Development Phases & Implementation Roadmap

The engine is built bottom-up. Each milestone proves a critical system property—IPC, virtual memory alignment, zero-copy buffer bindings, and Metal compute—before moving to the next.

```text
+-------------------------------------------------------------------------------+
| Phase 1: Foundation & IPC Harness (The "Echo" Pipeline)                       |
| - Verify UDS latency (< 3 us) and POSIX SHM ring buffers                      |[cite: 1]
| - Build end-to-end Tokenizer -> Echo Engine -> De-tokenizer data path         |[cite: 1]
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 2: AOT Model Compiler & Memory-Mapped Weights                           |
| - Write Python converter for Qwen 2.5 32B 8-bit to 16 KB page-aligned binary  |[cite: 1]
| - Implement C zero-allocation mmap weight loader                              |[cite: 1]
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
| - Write MSL kernels optimized for Apple Silicon SIMDgroups                    |[cite: 1]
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

*Goal: Validate complete multi-process IPC framing, zero-copy SHM ring buffers, and zero-allocation AOT tokenization before introducing model execution.*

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

*Goal: Achieve microsecond model load times using 16 KB page-aligned read-only binaries.*

* [X] **AOT Quantization & Layout Compiler**:
* Build Python compiler to convert Qwen 2.5 32B weights into 8-bit quantized tensors.


* Pad each tensor start byte offset to exact 16 KB boundaries (`0x4000`).


* Re-order quantized weight blocks into SIMDgroup-friendly execution matrices ($8 \times 8$ or $16 \times 16$).




* [X] **C Model Mapper**:
* Implement C parser using struct pointer casts directly against the mapped file header.


* Validate zero-copy buffer creation via `newBufferWithBytesNoCopy`.




* **Milestone Target**: Complete 35 GB model binding time $< 1\text{ ms}$.



## Phase 3: Session-Aware Linear KV Cache & Context Resets

*Goal: Build a high-throughput, fragmentation-free KV cache that optimizes for single-stream decode while supporting rapid multi-tenant switching.*

* [X] **Monolithic Linear KV Allocator**:
* Allocate a contiguous POSIX SHM pool for the maximum sequence length bound directly via `newBufferWithBytesNoCopy`.


* Remove complex Paged Block Table abstractions to allow direct sequential memory access by the GPU.


* [X] **MRU (Size 1) Session Tracking**:
* Track `active_session_id` and `current_seq_len` inside the backend engine loop.
* Implement differential logic: bypass pre-fill for continuous identical-session tokens; trigger $O(1)$ index reset and full pre-fill when a new session ID is detected over UDS.


* **Milestone Target**: Zero-allocation context reset overhead $< 10\ \mu\text{s}$ during session handoff.

## Phase 4: Native Metal Compute Backend & Standard GQA

*Goal: Implement high-throughput inference kernels written in Metal Shading Language (MSL) optimized for linear memory.*

* [X] **Core Operator Kernels**:
* Fused RMSNorm and Rotary Position Embeddings (RoPE) MSL kernels.


* FP16 $\times$ INT8 Quantized GEMV / GEMM kernels utilizing Metal SIMDgroup matrix functions.




* [X] **Linear Grouped-Query Attention (GQA)**:
* MSL compute shader reading sequentially from the monolithic zero-copy KV SHM buffer.
* Optimized GQA 5:1 kernel for Qwen 2.5 32B geometry, removing indirect physical page pointer resolution overhead.




* [X] **C Metal Command Encoder**:
* Construct dynamic Metal command buffers in pure C using the `objc_msgSend` runtime interface.




* **Milestone Target**: Achieve $> 80\%$ of theoretical DRAM memory bandwidth during single-stream decode ($> 7.5\text{ tokens/sec}$ for 61.03 GiB weights).



## Phase 5: Frontend Multiplexing & Stateless Concurrency

*Goal: Enable massive agent concurrency and unbounded state retention by moving context management entirely out of the GPU backend.*

* [ ] **Frontend State Orchestrator**:
* Update the Input Frontend process to persist chat histories and tool-use contexts for all dormant agents.
* Implement automatic token concatenation (Context + New Prompt) when waking a dormant agent.


* [ ] **Bulk Context Transfer Pipeline**:
* Wire the frontend to stream full concatenated sequences into the POSIX SHM Input Ring Buffer upon session switch.
* Validate stability of continuous, full-sequence parallel pre-fills on the backend Metal engine without memory fragmentation.


* **Milestone Target**: Support unlimited persistent dormant agent contexts managed by the host filesystem, with backend re-prefill functioning as the sole gating latency.
