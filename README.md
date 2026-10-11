# Bare-Metal Multi-Tenant LLM Engine for Apple Silicon UMA

A high-performance, multi-process LLM inference engine written in C and Metal. Engineered specifically for **low-latency sequential execution and frontend-multiplexed orchestration** on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD) using zero-copy POSIX Shared Memory (SHM) and Unix Domain Socket (UDS) IPC.

## Architectural Philosophy: Simplicity and Raw Throughput

To achieve absolute maximum memory bandwidth utilization and microsecond-level latency, this project adopts a **specialized, per-model engine architecture**. By eliminating complex Copy-on-Write (CoW) memory fragmentation and delegating multi-tenant state management to the frontend, the Metal backend operates as an ultra-fast, linear execution engine.

1. **Shared IPC & Memory Primitives**: We share the zero-copy POSIX SHM ring buffers and UDS control protocol across all models.


2. **Dedicated Backend Engines**: Each model family (starting with Qwen, followed by DeepSeek) gets its own bespoke C backend and Metal MSL kernels.


3. **Acceptable Duplication**: We aggressively duplicate C code and Metal shaders between model engines if abstracting them would cost a single microsecond of dispatch overhead or cause suboptimal memory alignment.



## Key Features

* **Zero-Copy Memory Pipeline**: Binds POSIX Shared Memory directly to Metal GPU buffers (`newBufferWithBytesNoCopy`) on Apple Silicon Unified Memory Architecture (UMA) for zero host-to-device memory transfers.


* **Session-Aware Linear Execution (MRU Size 1)**: Tracks the active session to bypass pre-filling for continuous interactions, achieving near-instant Time-to-First-Token (TTFT). Context switches trigger an O(1) wipe of the logical sequence index.
* **Frontend Multiplexing**: Shifts multi-tenant concurrency and agent state persistence entirely to the Input Frontend process, allowing for unbounded state retention managed by the host filesystem.
* **Zero-Allocation AOT Binaries**: Pre-compiled 16 KB page-aligned (`0x4000`) weight and vocabulary files loaded via `mmap` for instant process startup and clean OS memory page management.


* **Multi-Process Isolation**: Split-process architecture (Input Tokenizer -> Backend Engine -> Output De-tokenizer) communicating over Unix Domain Sockets using 16-byte POD struct signals.



## Target Workload & Hardware Profile

* **Primary System**: Apple Silicon M5 Max (128 GB Unified Memory, 8 TB SSD)


* **Current Target**: Qwen 2.5 32B (8-bit Quantized, ~35 GB base weight footprint)


* **Future Targets**: DeepSeek series, Llama 3 series (each with dedicated engines)


* **Virtual Memory Page Size**: 16 KB (`sysconf(_SC_PAGESIZE)`)



## Directory Structure

The repository is structured to isolate model-specific execution logic while sharing core system primitives.

(Note: `paged_kv_core.h` and `test_cow_branching.c` have been removed as they are deprecated in this linear architecture).

```text
 ARCHITECTURE.md          # Architectural specification & POSIX SHM layout
 PHASE.md                 # Development roadmap & milestone checklists
 README.md                # Project landing page & quick start guide
 Makefile                 # Clang + Metal compilation build scripts (per engine)
 include/                 # Shared System Headers (Strictly performance-neutral)
     shm_ipc_protocol.h   # UDS control frames & SHM ring slot structures
     metal_bridge.h       # C interface to Metal compute pipelines
 shared/                  # Core IPC & VM Utilities (Shared across all engines)
     shm_utils.c          # shm_open, mmap, and VM alignment helpers
     uds_client.c         # Frontend UDS communication routines
     uds_server.c         # Backend UDS listening loop
 engines/                 # Dedicated Per-Model Implementations
     qwen2.5/             # Qwen-specific Tokenization, C Backend, and MSL
         frontend/
             input_qwen.c     # Zero-allocation AOT Radix-Trie Tokenizer with State Multiplexing
             output_qwen.c    # Direct String Pool Offset Lookup De-tokenizer
         backend/
             qwen_engine.c    # Qwen-specific MRU session logic and metal dispatch
             metal_bridge_qwen.m # Objective-C Runtime bindings for Qwen buffers
         kernels/
             qwen_attention.metal # Standard Linear GQA (40:8) MSL
             qwen_gemm.metal      # FP16 x INT8 GEMM tuned for Qwen dims
 tools/                   # Offline AOT binary conversion tools
 tests/                   # Verification harness
     test_ipc_echo.c      # Phase 1 Echo data-path harness
     benchmark_bandwidth.c# Memory bandwidth utilization benchmark

```

## Quick Start (Phase 1: Qwen Echo Data Path Test)

The Phase 1 pipeline verifies the end-to-end data path (Tokenizer -> IPC -> Echo Backend -> De-tokenizer) specifically for the Qwen architecture, without firing GPU shaders.

### 1. Build the Qwen Engine

```bash
git clone https://github.com/skypepolus/moirae.git
cd baremetal-llm-apple
make qwen_all

```

### 2. Generate Qwen AOT Vocabulary

Convert the Qwen 2.5 tokenizer into the zero-allocation 16 KB page-aligned AOT binary format:

```bash
python3 tools/qwen_export/convert_vocab_aot.py \
    --input models/qwen2.5-32b/tokenizer.json \
    --output build/qwen2.5/qwen_vocab_aot.bin

```

### 3. Run the Qwen Echo Pipeline Test

In three separate terminal instances:

```bash
# Terminal 1: Launch Qwen Backend Engine (Echo Mode for Phase 1)
./build/qwen2.5/qwen_backend

# Terminal 2: Launch Qwen Output Frontend Process
./build/qwen2.5/qwen_output_frontend

# Terminal 3: Launch Qwen Input Frontend Process & Send Prompt
./build/qwen2.5/qwen_input_frontend --prompt "Explain quantum computing in three sentences."

```

## Expected Performance Benchmarks

| Metric | Baseline (PyTorch/gRPC) | Bare-Metal Engine Target |
| --- | --- | --- |
| **UDS Signal Transit** | 2.0 ms - 5.0 ms | **< 3.0 µs**<br> |
| **Same-Session TTFT** | N/A | **< 5.0 ms** |
| **Context Switch (Re-Prefill)** | N/A | **Bound by memory bandwidth** |
| **Tokenizer Boot Time** | 1.5 s - 3.0 s | **< 500 µs**<br> |
| **Single-Stream Decode** | ~11 t/s | **> 15 t/s** (>85% DRAM BW)

 |

## Documentation

* [ARCHITECTURE.md](https://www.google.com/search?q=https://github.com/skypepolus/moirae/blob/main/ARCHITECTURE.md) Detailed technical specification, MRU caching, and linear UMA allocation strategy.


* [PHASE.md](https://www.google.com/search?q=https://github.com/skypepolus/moirae/blob/main/PHASE.md) 5-Phase implementation roadmap, milestone goals, and test criteria.



## License

Apache License Version 2.0. See [LICENSE](http://www.apache.org/licenses/) for details.
