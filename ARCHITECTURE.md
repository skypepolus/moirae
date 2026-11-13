# High-Performance Bare-Metal LLM Engine for Apple Silicon UMA



A multi-process, low-latency LLM inference engine written in C and Metal, designed specifically for rapid sequential execution and frontend-multiplexed orchestration on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD).

## 1. System Overview



The engine decouples tokenization, execution, and de-tokenization into distinct processes. Inter-process control signaling uses Unix Domain Sockets (UDS) with Plain Old Data (POD) structs, while heavy tensor payloads (tokens and Key-Value caches) reside in zero-copy POSIX Shared Memory (SHM).

```text
+-----------------------------------------------------------------------------------+
|                                 INPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |
|  - Zero-allocation AOT Radix-Trie Tokenizer                                       |
|  - Manages tenant context histories & concatenates prompts upon session switch    |
|  - Writes Token IDs to SHM Input Ring Buffer                                      |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (POD Control Frame: < 3 us)
                                   v
+-----------------------------------------------------------------------------------+
|                            INFERENCE KERNEL BACKEND                               |
|  - C Engine + Native Metal Compute Pipelines                                      |
|  - Binds 16 KB Page-Aligned AOT FP16 Weights via mmap                             |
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



### Model Target: Qwen 2.5 32B (Native FP16)

* **Parameters**: 32.76 Billion (including untied embeddings)
* **Precision**: IEEE 754 FP16 (`half`, exactly 2 bytes per parameter)
* **Layers ($L$)**: 64


* **Query Heads ($H_q$)**: 40 | **KV Heads ($H_{kv}$)**: 8 (Grouped-Query Attention 5:1)


* **Head Dimension ($d_h$)**: 128


* **Vocabulary ($V$)**: 152,064 tokens (BPE)



### Memory Footprint Breakdown (Binary Exact Alignment)

*To eliminate Virtual Memory (VM) fragmentation and copy overhead, all memory allocations are mathematically aligned to binary Gibibytes (GiB) and 16 KB page boundaries.*

| Memory Segment | Allocation Strategy | Exact Footprint |
| --- | --- | --- |
| **FP16 Model Weights** | AOT Binary (`mmap`, Read-Only) | **61.03 GiB** |
| **AOT Vocabulary & Trie** | AOT Binary (`mmap`, Read-Only) | **0.02 GiB** ($\approx 25.0\text{ MB}$)

 |
| **OS & Host Overhead** | System Reserved DRAM | **$\approx 11.18\text{ GiB}$** ($\approx 12.0\text{ GB}$)

 |
| **128K KV Cache (FP16)** | POSIX SHM (`mlock` pinned DRAM) | **32.00 GiB** (131,072 tokens) |
| **Total Resident Footprint** | **Combined UMA Allocation** | **104.23 GiB / 119.20 GiB** |

## 3. Key Architectural Innovations



### A. Zero-Copy POSIX SHM to Metal Buffer Binding



Rather than moving tensors between host RAM and GPU VRAM, physical memory mapped via `mmap` is bound directly into Metal buffers using `newBufferWithBytesNoCopy`. This bypasses the CPU-to-GPU data bus entirely, maximizing hardware and software synergy:

```c
// Zero-Copy Binding on Apple Silicon UMA
id<MTLBuffer> kv_metal_buffer = [device newBufferWithBytesNoCopy:shm_kv_ptr
                                                         length:kv_pool_size_bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil]; //

```

### B. Zero-Friction Native FP16 Execution

By eliminating 8-bit quantization, the backend sheds computational friction. Storing weights as contiguous 16 KB page-aligned FP16 tensors removes the need for block-scale metadata and runtime dequantization in the compute shaders. Metal directly executes `half` matrix-multiply accumulation, achieving a bandwidth-bound decode rate of **9.37 tokens/s** with zero ALU dequantization penalties.

### C. Session-Aware Linear Execution (MRU Cache Size 1)



To eliminate the friction of Paged KV Block Tables and Copy-on-Write (CoW) allocation logic, the engine tracks a single active execution session:

* **Continuous Interaction:** If an incoming UDS control signal matches the `active_session_id`, the backend bypasses the pre-fill phase, appends only the new tokens to the existing KV cache, and achieves near-instant Time-to-First-Token (TTFT).


* **Context Switching:** If a new `session_id` is detected, the engine performs an $O(1)$ wipe of the logical KV sequence index and triggers a full parallel pre-fill for the new sequence.



### D. Frontend Multiplexing & Stateless Execution



Multi-tenant concurrency and agent state persistence are delegated entirely to the Input Frontend process. When a dormant agent becomes active, the frontend concatenates its full contextual history with the new prompt and transmits it to the backend. This purifies the Metal backend into a highly optimized, stateless linear execution engine that avoids complex memory fragmentation while maximizing standard Grouped-Query Attention (GQA) performance.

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
