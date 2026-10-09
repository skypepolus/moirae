## Development Phases & Implementation Roadmap

The engine is built bottom-up. Each milestone proves a critical system property—IPC, virtual memory alignment, zero-copy buffer bindings, and Metal compute—before moving to the next.

```
+-------------------------------------------------------------------------------+
| Phase 1: Foundation & IPC Harness (The "Echo" Pipeline)                       |
| - Verify UDS latency (< 3 µs) and POSIX SHM ring buffers                      |
| - Build end-to-end Tokenizer -> Echo Engine -> De-tokenizer data path         |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 2: AOT Model Compiler & Memory-Mapped Weights                           |
| - Write Python converter for Qwen 2.5 32B 8-bit to 16 KB page-aligned binary  |
| - Implement C zero-allocation mmap weight loader                              |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 3: Paged KV Allocator & CoW Branching Engine                            |
| - Implement C-based 16 KB SHM Paged KV Block Manager                          |
| - Implement structural Copy-on-Write block table fork/clone for multi-agent   |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 4: Native Metal Compute Backend & PagedAttention Shaders                |
| - Write MSL kernels optimized for Apple Silicon SIMDgroups                    |
| - Integrate GQA, RoPE, RMSNorm, GEMM/GEMV, and PagedAttention in C            |
+-------------------------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------------------------+
| Phase 5: Multi-Agent Lifecycle & Memory Tiering                               |
| - Integrate dynamic LoRA adapter swapping in SHM                              |
| - Wire mlock/munlock state management for active/dormant agent SSD swapping   |
+-------------------------------------------------------------------------------+

```

---

## Phase 1: Foundation & IPC Harness (The "Echo" Pipeline)

*Goal: Validate complete multi-process IPC framing, zero-copy SHM ring buffers, and zero-allocation AOT tokenization before introducing model execution.*

* [ ] **AOT Vocabulary Generator**:
* Script in Python to process `tokenizer.json` for Qwen 2.5 ($152,064$ tokens).
* Export `qwen_vocab_aot.bin` with 16 KB aligned headers, string offset table, string data pool, and array-backed Radix Trie.


* [ ] **Input Frontend Process**:
* Implement `mmap` wrapper for `qwen_vocab_aot.bin`.
* Implement zero-allocation BPE encoding via the mapped Radix Trie.
* Write token IDs into the POSIX SHM Input Ring Buffer and send `UDSControlFrame` over UDS.


* [ ] **Echo Backend Engine**:
* Receive `UDSControlFrame` over UDS in $< 3\ \mu\text{s}$.
* Read token IDs from SHM ring buffer without allocation.
* Simulate generation by writing input token IDs directly into the SHM Output Ring Buffer.


* [ ] **Output Frontend Process**:
* Receive output signal from UDS.
* Look up string pool byte offset directly from mapped vocabulary file.
* Stream string bytes directly to stdout.


* [ ] **Milestone Target**: End-to-end token round-trip latency $< 15\ \mu\text{s}$.

---

## Phase 2: AOT Model Compiler & Memory-Mapped Weights

*Goal: Achieve microsecond model load times using 16 KB page-aligned read-only binaries.*

* [ ] **AOT Quantization & Layout Compiler**:
* Build Python compiler to convert Qwen 2.5 32B weights into 8-bit quantized tensors.
* Pad each tensor start byte offset to exact 16 KB boundaries (`0x4000`).
* Re-order quantized weight blocks into SIMDgroup-friendly execution matrices ($8 \times 8$ or $16 \times 16$).


* [ ] **C Model Mapper**:
* Implement C parser using struct pointer casts directly against the mapped file header.
* Validate zero-copy buffer creation via `newBufferWithBytesNoCopy`.


* [ ] **Milestone Target**: Complete 35 GB model binding time $< 1\text{ ms}$.

---

## Phase 3: Paged KV Allocator & CoW Branching Engine

*Goal: Build high-density, zero-fragmentation KV storage with microsecond agent fork speeds.*

* [ ] **POSIX SHM Paged Block Allocator**:
* Divide POSIX SHM pool (`/qwen_kv_pool`) into fixed 16 KB physical blocks.
* Build lock-free C allocation bitmaps and reference-counting structures.


* [ ] **Copy-on-Write Block Table Manager**:
* Implement per-agent `BlockTable` structures mapping virtual sequence blocks to physical SHM indices.
* Implement `fork_agent_context()`: duplicate the `BlockTable` and increment reference counts without copying KV data bytes.
* Implement write-trigger CoW logic: allocate a new 16 KB block when a child agent modifies a shared block.


* [ ] **Milestone Target**: Sub-agent context cloning latency $< 10\ \mu\text{s}$.

---

## Phase 4: Native Metal Compute Backend & PagedAttention

*Goal: Implement high-throughput inference kernels written in Metal Shading Language (MSL).*

* [ ] **Core Operator Kernels**:
* Fused RMSNorm and Rotary Position Embeddings (RoPE) MSL kernels.
* FP16 $\times$ INT8 Quantized GEMV / GEMM kernels utilizing Metal SIMDgroup matrix functions.


* [ ] **PagedAttention Shader**:
* MSL compute shader accepting indirect physical page pointers from the SHM Block Table.
* Optimized Grouped-Query Attention (GQA 5:1) kernel for Qwen 2.5 32B geometry.


* [ ] **C Metal Command Encoder**:
* Construct dynamic Metal command buffers in pure C using the `objc_msgSend` runtime interface.
* Implement sequence batching across concurrent agent requests.


* [ ] **Milestone Target**: Achieve $> 85\%$ of theoretical DRAM memory bandwidth during single-stream decode ($> 15\text{ tokens/sec}$ for 35 GB weights).

---

## Phase 5: Multi-Agent Lifecycle & Memory Tiering

*Goal: Enable massive agent concurrency via dynamic LoRA binding and Mach VM memory paging.*

* [ ] **Dynamic LoRA Multiplexing**:
* Implement read-only SHM slots for specialized agent LoRA adapters.
* Update Metal command buffer bindings per turn to apply distinct LoRA weights without re-binding the base model.


* [ ] **Virtual Memory Tiering**:
* Wire `mlock()` to active agent execution queues.
* Implement background worker process to invoke `munlock()` and `msync(..., MS_ASYNC)` on dormant agent KV contexts.
* Validate page-fault recovery when re-activating dormant agents swapped to the 8 TB NVMe SSD.


* [ ] **Milestone Target**: Support $10+$ active concurrent agents and $100+$ persistent dormant agent context trees on a single 128 GB system.
