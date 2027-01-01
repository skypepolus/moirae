# High-Performance Bare-Metal LLM Engine for Apple Silicon UMA

This document covers Moirae's engine implementation. The
[umbrella architecture](https://github.com/skypepolus/myth-of-er/blob/main/ARCHITECTURE.md)
defines the cross-project boundaries.


A multi-process, low-latency LLM inference engine written in C and Metal,
designed for rapid sequential execution on Apple Silicon (M5 Max, 128 GB UMA,
8 TB NVMe SSD). The coordinator starts one backend per engine session; a
backend does not multiplex unrelated sessions.

This document describes the design through its first engine, Qwen 2.5 32B.
The later generation engines reuse the same three-process layout and session
IPC, with model-specific AOT formats and state strategies; the
[README](README.md#supported-models) lists them, and
[PROTOCOL.md](https://github.com/skypepolus/ananke/blob/main/docs/PROTOCOL.md)
specifies how prompts and replies are framed and what the processes send each
other.

## 1. System Overview



The engine decouples tokenization, execution, and de-tokenization into distinct processes. UDS POD frames carry control notifications; each session's token history and context metadata are stored in file-backed shared mappings under `~/.moirae/session/<16-hex-session-id>/`. The Qwen 2.5 engine uses a temporary file-backed KV mapping for its 32,768-token context; checkpoint-capable hybrid engines can instead keep `attention.kv` in the session.

```text
+-----------------------------------------------------------------------------------+
|                                 INPUT FRONTEND                                    |
|  - C/POSIX Process                                                                |
|  - Zero-allocation AOT Radix-Trie Tokenizer                                       |
|  - Tokenizes each submitted prompt and appends token IDs to session history       |
|  - Publishes the absolute history offset through a UDS control frame             |
+-----------------------------------------------------------------------------------+
                                   |
                                   | UDS Signal (POD Control Frame)
                                   v
+-----------------------------------------------------------------------------------+
|                            INFERENCE KERNEL BACKEND                               |
|  - C Engine + Native Metal Compute Pipelines                                      |
|  - Binds page-aligned AOT weights via mmap                                      |
|  - Binds temporary file-backed KV cache directly to MTLBuffer (Zero-Copy)          |
|  - Replays history from metadata start offset into a local, bounded KV context    |
|  - Stops and records status at the context or history-storage limit               |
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
* **Precision Builds**: Separate FP16, Q8_0 and Q4_K_M backend binaries, selected at link time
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
| **32K KV Cache (FP16)** | Temporary file-backed `mmap`, bound to Metal | **8.00 GiB** (32,768 tokens) |
| **Total FP16 Footprint** | **Weights + vocabulary + KV + OS allowance** | **~80.22 GiB** |

## 3. Key Architectural Innovations


### A. Precision-Specialized Builds and AOT Weights

The Qwen backend is compiled separately for FP16, Q8_0 and Q4_K_M, with
precision-specific kernel providers and AOT formats selected at link time. The
binaries are under `build/qwen2.5/32b/{fp16,q8_0,q4_k_m}/qwen_backend`. Each
maps its matching AOT weight file; the vocabulary AOT file is shared.

### B. Zero-copy file-backed mappings into Metal

Rather than moving tensors between host RAM and GPU VRAM, physical memory
mapped via `mmap` is bound directly into Metal buffers using
`newBufferWithBytesNoCopy`. For Qwen 2.5 the KV mapping is a uniquely named
temporary file, not POSIX shared memory. Apple Silicon unified memory makes
that host-to-Metal binding zero-copy:

```c
// Zero-Copy Binding on Apple Silicon UMA
id<MTLBuffer> kv_metal_buffer = [device newBufferWithBytesNoCopy:kv_ptr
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
tokens/s for staged MPP weights on one 418-token prompt. These are historical,
run-specific figures, not universal throughput guarantees. Historical decode
runs were about 7.1–7.3 tokens/s. See
[PERFORMANCE.md](PERFORMANCE.md) for measurements and caveats.

### D. Coordinator-Managed Session Execution

Each backend is bound to one `--session-id`, takes that session's lock, and
retains its local state between prompts. The coordinator starts or resumes the
matching backend; session switching is a process-level operation. The input
frontend appends tokens to that session's history and submits a UDS control
frame. Qwen3.5/3.8 may resume validated attention/recurrent checkpoints; other
engines replay the required history.

### F. Grouped-Query Attention

The dense Granite 4.2 configurations use 8 KV heads and a head dimension of
128. Decode uses one 32-thread SIMD group per KV head and four output
dimensions. Each group reads a V-cache entry once, then applies it to every
query head in that GQA group before reducing. This avoids re-reading the same
V head for every Granite query head; other dense engines retain their existing
per-query-head value path. The legacy batched kernel still traverses visible
keys serially; Granite 4.2 defaults to the tiled Metal 4 implementation
`qwen_causal_gqa_batched_metal4` for batches of at least 64 tokens when the
device supports it. `MOIRAE_QWEN_MPP_ATTENTION=0` forces the legacy path.

### G. Qwen3.8 512K YaRN profile

The Qwen3.5 hybrid engine can be built as a separate
`qwen3.8-27b-512k` profile without changing the weights. Its static YaRN
factor is 2, the original context is 262,144 tokens, and the Metal rotary
kernel blends extrapolation into interpolation over pairs 14–22 with a
1.069314718 attention multiplier. This is deliberately a separate profile:
the published configuration warns that static YaRN also affects short prompts,
so ordinary Qwen3.8 remains plain RoPE.

Only 16 of Qwen3.8's 64 layers keep full-attention K/V state. At 64 KiB/token,
524,288 tokens reserve 32 GiB in a sparse file-backed mapping; Q4_K_M weights
and the other buffers bring the worst-case 128 GiB-machine budget to about
48 GiB. Moirai caps the managed prompt/summary reserve at 262,144 tokens and
checkpoints a completed turn or tool continuation at that safe boundary.

## 4. Session History and IPC Protocol

The session directory contains `context.meta` and `history.tokens`. The metadata
layout and status values are defined in `include/qwen_session.h`; token IDs are
stored as `uint32_t` values in `history.tokens`. `start_offset` and `end_offset`
are absolute token indexes, with the end exclusive. The input frontend appends
at `end_offset`. On a request or restart, the backend replays the selected
history range beginning at `start_offset`, limited to the compiled model
context. KV slots
are packed from zero while RoPE uses the absolute history position.
A recurrent engine does not need old tokens to continue: RWKV-7 saves its whole
state after every reply, so when the history reaches half its capacity the input
frontend starts it over at offset 0 with the next prompt and increments
`history_epoch`; the backend keeps the state it has (`RWKV.md`, "History reset").
A pure Mamba2 model (Mamba-Codestral) does the same once its backend has saved
`mamba.state`, which the frontend checks before it rewinds (`include/mamba_checkpoint.h`).
A Qwen3.5/3.8 backend resumes instead: it keeps the KV cache in `attention.kv` and writes its recurrent state to
`mamba.state` every few thousand tokens and when it stops (README, "Checkpoints of a Qwen3.8 session").
For coordinator-validated client turns, Qwen and Muse inputs marked
`--rollback-checkpoint` ask the backend to hold one in-process pre-prompt
checkpoint. Qwen copies its recurrent state, cursor and sampler; Muse copies its
sliding-attention rings and sampler. Muse KIVI also copies the global FP16
tails, the still-growing packed V block and the incremental digest state.
Sealed global groups are append-only: at the end of group `g`, the compact
`MUSKV801` stream gains `K[g]` and, for `g > 0`, `V[g-1]` for each global
layer. The backend syncs these bytes before publishing `mamba.state`. Restarts
read only the sealed prefix named by the marker, verifying its digest without
including the session ID. Rollback across a save trims the rejected suffix.
If validation rejects the
reply, `UDS_CMD_ROLLBACK` restores that state, truncates `end_offset`, and
continues on the same backend; a replay is then only the new turn plus the
correction. A visual prompt invalidates the shortcut because its image state is
not copied, and the fallback remains a canonical full prompt when the checkpoint
is unavailable.
The atomic owner field packs the current writer role and PID. Input claims it
while appending; the backend atomically takes it before inference. A coordinator
recovering a crashed process must clear a stale owner while the backend is
stopped.
Backend PID and KV-cache path are stored in the metadata under its file lock.
The history model and latest successfully started backend precision are also
protected by this lock. New histories are labeled `qwen2.5-32b` with precision
unset; same-model precision changes are permitted, while a different model
requires explicit history conversion and relabeling while all session processes
are stopped. Qwen processes reject histories labeled for another model.
The backend holds `backend.lock` for its lifetime; status checks use this lock
for liveness rather than trusting a potentially stale or reused PID. A crash
can leave the recorded PID and cache path behind. The backend refuses to
overwrite a remaining stale cache. Metadata versions 2 and 3 are upgraded to
the current version 4 when opened after older session processes are stopped;
history, offsets and recovery data are preserved. Upgraded histories are
labeled `qwen2.5-32b` with unknown precision until the next successful backend
startup.
Each running backend also links
`~/.moirae/session/qwen/32b/<precision>/<pid>` to its session directory. The
link is removed on clean exit, but can remain after a crash; consult session
metadata and `backend.lock` before treating an entry as live.
The `qwen_session_create` helper reserves a new session directory atomically,
initializes its metadata and token-history mapping, and prints its unique
16-digit hexadecimal ID.

The backend exits after setting a terminal context-full or storage-full status.
An external coordinator can enlarge `history.tokens`, advance `start_offset`,
and restart the backend. Coordinator changes must be made while the backend is
stopped.

UDS frames notify the backend and output frontend that shared history changed;
they no longer refer to ring-buffer slots. The backend brackets each reply with
a begin frame and an end frame that says how it ended (the model's EOS token,
truncation, or a backend error); the output frontend writes these as STX and
ETX, ETB or CAN. The EOS token is not appended to history and is not printed.
Each session has its own `backend.sock` and `output.sock`, owned by its backend
and output frontend. The input frontend checks both endpoints before appending
a prompt and notifying the backend.
`UDS_CMD_SHUTDOWN` is sent to the backend after prompt submission stops. Once
any active request finishes, the backend synchronously flushes its active token
history and metadata mappings with `msync(MS_SYNC)`, then sends the shutdown
command to the session's output socket. The output frontend flushes its session
mapping before exiting. The backend deletes its uniquely named temporary KV
file on clean exit. The path is under `MOIRAE_TMP` when set and otherwise under
the system temporary directory. Crashes can leave stale temporary files and
socket paths. The live caches of the Qwen and Muse KIVI profiles are files
there without a name, which leave nothing.



*(Note: To eliminate branching friction, the `parent_id` field previously used for CoW tracking has been structurally removed.)*

```c
#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h> //

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary

typedef enum {
    UDS_CMD_SUBMIT_PROMPT  = 0x01, //
    UDS_CMD_ECHO_TOKEN     = 0x02, //
    UDS_CMD_FREE_SESSION   = 0x04, //
    UDS_CMD_SHUTDOWN       = 0x08,
    UDS_CMD_ECHO_EOS       = 0x10, // reply ended by the model
    UDS_CMD_ECHO_BEGIN     = 0x20, // reply starts
    UDS_CMD_ECHO_TRUNCATED = 0x40, // reply cut off
    UDS_CMD_ECHO_ERROR     = 0x80  // backend failed mid-reply
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType
    uint64_t session_id;    // Session identifier
    union {
        uint32_t token_count; // Newly appended token count
        uint32_t token_id;    // EOS token for UDS_CMD_ECHO_EOS
    };
    uint64_t history_offset;// Absolute token offset in session history
} UDSControlFrame; //

#endif //

```
