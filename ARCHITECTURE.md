## High-Performance Bare-Metal LLM Engine for Apple Silicon UMA

A multi-process, low-latency LLM inference engine written in C and Metal, designed specifically for rapid sequential execution and frontend-multiplexed orchestration on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD).

## 1. System Overview

The engine decouples tokenization, execution, and de-tokenization into distinct processes. Inter-process control signaling uses Unix Domain Sockets (UDS) with Plain Old Data (POD) structs, while heavy tensor payloads (tokens and Key-Value caches) reside in zero-copy POSIX Shared Memory (SHM).

```text
+-----------------------------------------------------------------------------------+
|                                 INPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |[cite: 1]
|  - Zero-allocation AOT Radix-Trie Tokenizer                                       |[cite: 1]
|  - Manages tenant context histories & concatenates prompts upon session switch    |
|  - Writes Token IDs to SHM Input Ring Buffer                                      |[cite: 1]
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (POD Control Frame: < 3 us)
                                   v
+-----------------------------------------------------------------------------------+
|                            INFERENCE KERNEL BACKEND                               |
|  - C Engine + Native Metal Compute Pipelines                                      |[cite: 1]
|  - Binds 16 KB Page-Aligned AOT Weights via mmap                                  |[cite: 1]
|  - Binds POSIX SHM KV Cache directly to MTLBuffer (Zero-Copy)                     |[cite: 1]
|  - Implements MRU (Size 1) Session Tracking for O(1) Context Resets               |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (Stream Token Ready)
                                   v
+-----------------------------------------------------------------------------------+
|                                OUTPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |[cite: 1]
|  - Direct String Pool Offset Lookup De-tokenizer                                  |[cite: 1]
|  - Streams UTF-8 output to stdout / clients                                       |[cite: 1]
+-----------------------------------------------------------------------------------+

```

## 2. Target Hardware & Model Configuration

### Hardware Target

* **Platform**: Apple Silicon M5 Max


* **Unified Memory (UMA)**: 128 GB LPDDR5X / LPDDR6


* **Memory Bandwidth**: $\approx 614\text{ GB/s}$

* **Storage**: 8 TB NVMe SSD ($\approx 7\text{ GB/s}$ sequential bandwidth)


* **VM Page Size**: 16 KB (`0x4000` bytes)



### Model Target: Qwen 2.5 32B (8-bit Quantized)

* **Parameters**: 32.5 Billion


* **Layers ($L$)**: 64


* **Query Heads ($H_q$)**: 40 | **KV Heads ($H_{kv}$)**: 8 (Grouped-Query Attention 5:1)


* **Head Dimension ($d_h$)**: 128


* **Vocabulary ($V$)**: 152,064 tokens (BPE)



### Memory Footprint Breakdown

| Memory Segment | Allocation Strategy | Memory Footprint |
| --- | --- | --- |
| **8-bit Base Model Weights** | AOT Binary (`mmap`, Read-Only)

 | $\approx 35.0\text{ GB}$<br> |
| **AOT Vocabulary & Trie** | AOT Binary (`mmap`, Read-Only)

 | $\approx 25.0\text{ MB}$<br> |
| **OS & Host Process Overhead** | System Reserved DRAM

 | $\approx 12.0\text{ GB}$<br> |
| **Active Session KV Cache** | POSIX SHM (`mlock` pinned DRAM) | $\approx 4.0\text{ GB} - 8.0\text{ GB}$ |

(Note: The Dormant Agent KV Context paging to SSD has been removed to prioritize linear execution speed and eliminate CoW memory fragmentation.)

## 3. Key Architectural Innovations

### A. Zero-Copy POSIX SHM to Metal Buffer Binding

Rather than moving tensors between host RAM and GPU VRAM, physical memory mapped via `mmap` is bound directly into Metal buffers using `newBufferWithBytesNoCopy`:

```c
// Zero-Copy Binding on Apple Silicon UMA
id<MTLBuffer> kv_metal_buffer = [device newBufferWithBytesNoCopy:shm_kv_ptr
                                                         length:kv_pool_size_bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil]; //[cite: 1]

```

### B. Session-Aware Linear Execution (MRU Cache Size 1)

To eliminate the overhead of Paged KV Block Tables and Copy-on-Write (CoW) allocation logic, the engine tracks a single active execution session.

* **Continuous Interaction:** If an incoming UDS control signal matches the `active_session_id`, the backend bypasses the pre-fill phase, appends only the new tokens to the existing KV cache, and achieves near-instant Time-to-First-Token (TTFT).
* **Context Switching:** If a new `session_id` is detected, the engine performs an $O(1)$ wipe of the logical KV sequence index and triggers a full parallel pre-fill for the new sequence.

### C. Frontend Multiplexing & Stateless Execution

Multi-tenant concurrency and agent state persistence are delegated entirely to the Input Frontend process.
When a dormant agent becomes active, the frontend concatenates its full contextual history with the new prompt and transmits it to the backend. This transforms the Metal backend into a highly optimized, linear execution engine that avoids complex memory fragmentation while maximizing standard Grouped-Query Attention (GQA) performance.

## 4. IPC Framing Protocol (`shm_ipc_protocol.h`)

(Note: The `parent_id` field used for CoW branching has been eliminated from the struct to reflect the linear architecture.)

```c
#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h> //[cite: 1]

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary[cite: 1]

typedef enum {
    UDS_CMD_SUBMIT_PROMPT = 0x01, //[cite: 1]
    UDS_CMD_ECHO_TOKEN    = 0x02, //[cite: 1]
    UDS_CMD_FREE_SESSION  = 0x04  //[cite: 1]
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType[cite: 1]
    uint32_t session_id;    // Agent / Session identifier[cite: 1]
    uint32_t token_count;   // Token count in ring buffer[cite: 1]
    uint32_t shm_offset;    // Offset in SHM token ring[cite: 1]
} UDSControlFrame; //[cite: 1]

typedef struct {
    uint64_t session_id; //[cite: 1]
    uint32_t seq_index;  //[cite: 1]
    uint32_t token_id;   //[cite: 1]
} SHMTokenSlot; //[cite: 1]

#endif //[cite: 1]

```
