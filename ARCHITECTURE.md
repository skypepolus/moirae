# High-Performance Bare-Metal LLM Engine for Apple Silicon UMA



A multi-process, low-latency LLM inference engine written in C and Metal, designed specifically for rapid sequential execution and frontend-multiplexed orchestration on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD).

## 1. System Overview



The engine decouples tokenization, execution, and de-tokenization into distinct processes. Inter-process control signaling uses Unix Domain Sockets (UDS) with Plain Old Data (POD) structs, while heavy tensor payloads (tokens and Key-Value caches) reside in zero-copy POSIX Shared Memory (SHM).

```text
+-----------------------------------------------------------------------------------+
|                                 INPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |
|  - Zero-allocation AOT Radix-Trie Tokenizer                                       |
|  - Tokenizes each submitted prompt and writes Token IDs to SHM                    |
|  - Writes Token IDs to SHM Input Ring Buffer                                      |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (POD Control Frame: < 3 us)
                                   v
+-----------------------------------------------------------------------------------+
|                            INFERENCE KERNEL BACKEND                               |
|  - C Engine + Native Metal Compute Pipelines                                      |
|  - Binds 16 KB Page-Aligned AOT FP16 or Q8_0 Weights via mmap                     |
|  - Binds POSIX SHM KV Cache directly to MTLBuffer (Zero-Copy)                     |
|  - Implements MRU (Size 1) Session Tracking for O(1) Context Resets               |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (Stream Token Ready)
                                   v
+-----------------------------------------------------------------------------------+
|                                OUTPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |
|  - Direct String Pool Offset Lookup De-tokenizer                                  |
|  - Streams UTF-8 output to stdout / clients                                       |
+-----------------------------------------------------------------------------------+

```

## 2. Target Hardware & Model Configuration



### Hardware Target



* **Platform**: Apple Silicon M5 Max


* **Unified Memory (UMA)**: 128 GB LPDDR5X / LPDDR6


* **Memory Bandwidth**: $\approx 614\text{ GB/s}$


* **Storage**: 8 TB NVMe SSD ($\approx 7\text{ GB/s}$ sequential bandwidth)


* **VM Page Size**: 16 KB (`0x4000` bytes)



### Model Target: Qwen 2.5 32B

* **Parameters**: 32.76 Billion (including untied embeddings)
* **Precision Builds**: Separate FP16 and Q8_0 backend binaries, selected at link time
* **FP16 Weights**: IEEE 754 FP16 (`half`, exactly 2 bytes per parameter)
* **Q8_0 Weights**: Block-quantized weights dequantized by the Q8_0 kernels
* **Layers ($L$)**: 64


* **Query Heads ($H_q$)**: 40 | **KV Heads ($H_{kv}$)**: 8 (Grouped-Query Attention 5:1)


* **Head Dimension ($d_h$)**: 128


* **Vocabulary ($V$)**: 152,064 tokens (BPE)



### Memory Footprint Breakdown (Binary Exact Alignment)

*Weight tensor offsets are aligned to 16 KB page boundaries. Footprints below
are estimates where marked; the KV allocation reflects the current 32K-token
backend configuration.*

| Memory Segment | Allocation Strategy | Exact Footprint |
| --- | --- | --- |
| **FP16 Model Weights** | AOT Binary (`mmap`, Read-Only) | **61.03 GiB** |
| **Q8_0 Model Weights** | AOT Binary (`mmap`, Read-Only) | **~31 GiB** |
| **AOT Vocabulary & Trie** | AOT Binary (`mmap`, Read-Only) | **~0.008 GiB** (~8.1 MiB) |
| **OS & Host Overhead** | System Reserved DRAM | **~11.18 GiB** (~12.0 GB) |
| **32K KV Cache (FP16)** | POSIX SHM, bound to Metal | **8.00 GiB** (32,768 tokens) |
| **Total FP16 Footprint** | **Weights + vocabulary + KV + OS allowance** | **~80.22 GiB / 119.20 GiB** |

## 3. Key Architectural Innovations


### A. Precision-Specialized Builds and AOT Weights

The Qwen backend is compiled separately for FP16 and Q8_0, with precision-
specific kernel names and AOT formats selected at link time. The binaries are
`build/qwen2.5/32b/fp16/qwen_backend` and
`build/qwen2.5/32b/q8_0/qwen_backend`. Both map their matching AOT weight file;
the vocabulary AOT file is shared.

### B. Zero-Copy POSIX SHM to Metal Buffer Binding

Rather than moving tensors between host RAM and GPU VRAM, physical memory mapped via `mmap` is bound directly into Metal buffers using `newBufferWithBytesNoCopy`. This bypasses the CPU-to-GPU data bus entirely, maximizing hardware and software synergy:

```c
// Zero-Copy Binding on Apple Silicon UMA
id<MTLBuffer> kv_metal_buffer = [device newBufferWithBytesNoCopy:shm_kv_ptr
                                                         length:kv_pool_size_bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil]; //

```

### C. Precision-Aware Metal Compute

FP16 kernels use native half weights. Q8_0 kernels dequantize their block
weights during compute. Both variants retain legacy SIMD-group GEMM kernels.
On Metal 4-capable devices, prefill batches of at least 64 tokens use MPP
`matmul2d`. FP16 uses direct device-memory weight reads by default; its staged
MPP variant remains available with `MOIRAE_QWEN_METAL4_STAGE_WEIGHTS=1`. Q8_0
continues to stage dequantized weights. Set `MOIRAE_QWEN_DISABLE_METAL4=1` to
force the legacy GEMM path.

The direct-read FP16 path measured a median of 306.36 tokens/s versus 205.88
tokens/s for staged MPP weights on one 418-token prompt. This is a preliminary
result, not a universal throughput guarantee. Decode remains bandwidth-bound;
recent full-run measurements were about 7.1–7.3 tokens/s. See
[PERFORMANCE.md](PERFORMANCE.md) for measurements and caveats.

### D. Session-Aware Linear Execution (MRU Cache Size 1)



To eliminate the friction of Paged KV Block Tables and Copy-on-Write (CoW) allocation logic, the engine tracks a single active execution session:

* **Continuous Interaction:** If an incoming UDS control signal matches the `active_session_id`, the backend bypasses the pre-fill phase, appends only the new tokens to the existing KV cache, and achieves near-instant Time-to-First-Token (TTFT).


* **Context Switching:** If a new `session_id` is detected, the engine performs an $O(1)$ wipe of the logical KV sequence index and triggers a full parallel pre-fill for the new sequence.



### E. Frontend-Orchestrated Multiplexing (Design Goal)



The current frontend tokenizes and submits each prompt through the shared-memory
ring and UDS control frame. Persisting multi-tenant conversation histories and
concatenating prior turns when switching sessions remain future work.

### F. Grouped-Query Attention

The Qwen 2.5 32B configuration uses 40 query heads, 8 KV heads, and a head
dimension of 128. Decode and batched attention use one 32-thread SIMD group per
query head, with each lane handling four dimensions. This avoids shared-memory
reductions and per-key threadgroup barriers. The batched kernel still traverses
visible keys serially; tiled MPP attention is a future optimization.

## 4. IPC Framing Protocol (`shm_ipc_protocol.h`)



*(Note: To eliminate branching friction, the `parent_id` field previously used for CoW tracking has been structurally removed.)*

```c
#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h> //

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary

typedef enum {
    UDS_CMD_SUBMIT_PROMPT = 0x01, //
    UDS_CMD_ECHO_TOKEN    = 0x02, //
    UDS_CMD_FREE_SESSION  = 0x04  //
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType
    uint32_t session_id;    // Agent / Session identifier
    uint32_t token_count;   // Token count in ring buffer
    uint32_t shm_offset;    // Offset in SHM token ring
} UDSControlFrame; //

typedef struct {
    uint64_t session_id; //
    uint32_t seq_index;  //
    uint32_t token_id;   //
} SHMTokenSlot; //

#endif //

```
