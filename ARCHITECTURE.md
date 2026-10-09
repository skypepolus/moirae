## High-Performance Bare-Metal LLM Engine for Apple Silicon UMA

A multi-process, low-latency LLM inference engine written in C and Metal, designed specifically for **multi-agent orchestration** on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD).

---

## 1. System Overview

The engine decouples tokenization, execution, and de-tokenization into distinct processes. Inter-process control signaling uses Unix Domain Sockets (UDS) with Plain Old Data (POD) structs, while heavy tensor payloads (tokens and Key-Value caches) reside in zero-copy POSIX Shared Memory (SHM).

```
+-----------------------------------------------------------------------------------+
|                                 INPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |
|  - Zero-allocation AOT Radix-Trie Tokenizer                                      |
|  - Writes Token IDs to SHM Input Ring Buffer                                      |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (POD Control Frame: < 3 µs)
                                   v
+-----------------------------------------------------------------------------------+
|                            INFERENCE KERNEL BACKEND                               |
|  - C Engine + Native Metal Compute Pipelines                                      |
|  - Binds 16 KB Page-Aligned AOT Weights via mmap                                  |
|  - Binds POSIX SHM KV Cache directly to MTLBuffer (Zero-Copy)                     |
|  - Manages CoW Paged KV Block Tables for Microsecond Agent Branching              |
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

---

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
| **8-bit Base Model Weights** | AOT Binary (`mmap`, Read-Only) | $\approx 35.0\text{ GB}$ |
| **AOT Vocabulary & Trie** | AOT Binary (`mmap`, Read-Only) | $\approx 25.0\text{ MB}$ |
| **OS & Host Process Overhead** | System Reserved DRAM | $\approx 12.0\text{ GB}$ |
| **Active Paged KV Cache Pool** | POSIX SHM (`mlock` pinned DRAM) | $\approx 40.0\text{ GB} - 70.0\text{ GB}$ |
| **Dormant Agent KV Contexts** | File-backed SHM (`munlock`, Mach VM SSD Paging) | **Up to 8 TB** |

---

## 3. Key Architectural Innovations

### A. Zero-Copy POSIX SHM to Metal Buffer Binding

Rather than moving tensors between host RAM and GPU VRAM, physical memory mapped via `mmap` is bound directly into Metal buffers using `newBufferWithBytesNoCopy`:

```c
// Zero-Copy Binding on Apple Silicon UMA
id<MTLBuffer> kv_metal_buffer = [device newBufferWithBytesNoCopy:shm_kv_ptr
                                                         length:kv_pool_size_bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];

```

### B. Microsecond Copy-on-Write (CoW) Multi-Agent Branching

When an agent forks worker agents or branches execution paths, context is duplicated structurally by copying the **Block Table** (an array of 64-bit block indices and reference counts) rather than duplicating KV tensor bytes.

$$\text{Branching Cost} = \mathcal{O}(N_{\text{blocks}}) \text{ array copy } \approx < 10\ \mu\text{s}$$

Physical 16 KB SHM blocks are cloned on demand only when a child agent generates a new, unique token.

### C. Tiered Memory Lifecycle (`mlock` / `munlock`)

* **Active Queue**: High-priority executing agents have their SHM blocks pinned into physical DRAM via `mlock()` to prevent page faults during execution.
* **Dormant Queue**: Agents awaiting tool responses, human feedback, or worker completions are unpinned via `munlock()`. High DRAM pressure causes the Mach VM kernel to push these clean, file-backed SHM pages to the 8 TB SSD automatically.

---

## 4. IPC Framing Protocol (`shm_ipc_protocol.h`)

```c
#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h>

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary

typedef enum {
    UDS_CMD_SUBMIT_PROMPT = 0x01,
    UDS_CMD_ECHO_TOKEN    = 0x02,
    UDS_CMD_FORK_AGENT    = 0x03,
    UDS_CMD_FREE_SESSION  = 0x04
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType
    uint32_t session_id;    // Agent / Session identifier
    uint32_t parent_id;     // Parent session ID (for CoW branching)
    uint32_t token_count;   // Token count in ring buffer
    uint32_t shm_offset;    // Offset in SHM token ring
} UDSControlFrame;

typedef struct {
    uint64_t session_id;
    uint32_t seq_index;
    uint32_t token_id;
} SHMTokenSlot;

#endif

```
