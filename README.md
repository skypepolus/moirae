# Bare-Metal Multi-Tenant LLM Engine for Apple Silicon UMA

A high-performance, multi-process LLM inference engine written in C and Metal. Engineered specifically for **low-latency sequential execution and frontend-multiplexed orchestration** on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD) using zero-copy POSIX Shared Memory (SHM) and Unix Domain Socket (UDS) IPC.

## Architectural Philosophy: Simplicity and Raw Throughput

To pursue high memory bandwidth utilization and low latency, this project adopts a **specialized, per-model engine architecture** with a linear KV cache. The backend currently tracks one active context; persistent multi-tenant histories and frontend orchestration remain planned work.

1. **Shared IPC & Memory Primitives**: We share the zero-copy POSIX SHM ring buffers and UDS control protocol across all models.


2. **Dedicated Backend Engines**: Each model family (starting with Qwen, followed by DeepSeek) gets its own bespoke C backend and Metal MSL kernels.


3. **Acceptable Duplication**: We aggressively duplicate C code and Metal shaders between model engines if abstracting them would cost a single microsecond of dispatch overhead or cause suboptimal memory alignment.



## Key Features

* **Zero-Copy Memory Pipeline**: Binds POSIX Shared Memory directly to Metal GPU buffers (`newBufferWithBytesNoCopy`) on Apple Silicon Unified Memory Architecture (UMA) for zero host-to-device memory transfers.


* **Session-Aware Linear Execution (MRU Size 1)**: Tracks the active session to bypass pre-filling for continuous interactions, achieving near-instant Time-to-First-Token (TTFT). Context switches trigger an O(1) wipe of the logical sequence index.
* **Frontend Tokenization**: Keeps prompt tokenization outside the inference backend; persistent multi-tenant history orchestration remains planned work.
* **Zero-Allocation AOT Binaries**: Pre-compiled, 16 KB page-aligned (`0x4000`) weight and vocabulary files loaded via `mmap` to avoid runtime parsing and tensor copies.
* **Precision-Specialized Backends**: Build separate FP16 and Q8_0 executables, each linked to its matching AOT weight format.
* **Metal 4 Prefill GEMM**: Use MPP tensor operations for batches of at least 64 tokens when supported; FP16 defaults to direct device-memory weight reads, with staged and legacy fallbacks.


* **Multi-Process Isolation**: Split-process architecture (Input Tokenizer -> Backend Engine -> Output De-tokenizer) communicating over Unix Domain Sockets using 16-byte POD struct signals.



## Target Workload & Hardware Profile

* **Primary System**: Apple Silicon M5 Max (128 GB Unified Memory, 8 TB SSD)


* **Current Target**: Qwen 2.5 32B with separate FP16 (~61 GiB) and Q8_0 (~31 GiB) AOT weight builds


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
             common/
                 qwen_attention.metal   # Shared attention and transformer kernels
                 qwen_gemm_common.metal # Shared GEMM utilities
                 qwen_gemm_types.metal  # Shared GEMM data types
             fp16/qwen_gemm.metal       # FP16 GEMM kernels
             q8_0/qwen_gemm.metal       # Q8_0 GEMM kernels
             q4_k_m/qwen_gemm.metal     # Q4_K_M GEMM kernels
 tools/                   # Offline AOT binary conversion tools
 tests/                   # Verification harness
     test_ipc_echo.c      # Phase 1 Echo data-path harness
     benchmark_bandwidth.c# Memory bandwidth utilization benchmark

```

## Quick Start (Qwen Inference)

The quick start runs the Qwen tokenizer, IPC pipeline, Metal inference backend, and output detokenizer. The backend requires the AOT vocabulary and matching FP16, Q8_0, or Q4_K_M weights.

### 1. Build Qwen Backends

```bash
git clone https://github.com/skypepolus/moirae.git
cd moirae
make qwen_all
# Or build either backend independently:
make qwen_backend_fp16
make qwen_backend_q8_0
make qwen_backend_q4_k_m
```

The standalone executables and matching Metal libraries are built separately:

```text
build/qwen2.5/32b/fp16/qwen_backend
build/qwen2.5/32b/q8_0/qwen_backend
build/qwen2.5/32b/q4_k_m/qwen_backend
```

The backend's precision implementation is selected at link time. Set
`MOIRAE_QWEN_WEIGHTS` to the matching AOT weight file when it is not at the
default path; the backend rejects files whose matrix-weight format does not
match the executable.

The default AOT paths are `~/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin`,
`~/.moirae/bin/qwen2.5/32b/fp16/qwen_weights_aot.bin`, and
`~/.moirae/bin/qwen2.5/32b/q8_0/qwen_weights_aot.bin`. Q4_K_M uses
`~/.moirae/bin/qwen2.5/32b/q4_k_m/qwen_weights_aot.bin`.

Convert the five Q4_K_M GGUF shards (with the `gguf` Python package installed)
using the existing AOT converter:

```bash
python3 tools/qwen_export/convert_weights_aot.py \
    --inputs "$HOME/Models/downloads/huggingface/Qwen2.5-32B-Instruct/qwen2.5-32b-instruct-q4_k_m-000??-of-00005.gguf" \
    --output ~/.moirae/bin/qwen2.5/32b/q4_k_m/qwen_weights_aot.bin
```

Set `MOIRAE_QWEN_WEIGHTS` to this file when launching the Q4_K_M backend.
Q4_K_M mixes Q4_K and Q6_K matrix tensors; both are read directly by the
backend. On Metal 4 devices, prefill batches of at least 64 tokens use staged
MPP GEMM; smaller batches and unsupported devices use the legacy SIMD-group
path.

On Metal 4 devices, prefill batches of at least 64 tokens use MPP GEMM.
FP16 defaults to direct device-memory weight reads; set
`MOIRAE_QWEN_METAL4_STAGE_WEIGHTS=1` to use the staged-weight variant for A/B
testing. Q8_0 keeps staging because its weights must be dequantized.
`MOIRAE_QWEN_DISABLE_METAL4=1` forces the legacy GEMM path.
Tiled MPP attention is experimental and opt-in with
`MOIRAE_QWEN_MPP_ATTENTION=1`; it is used only for prefill batches of at least
64 tokens when Metal 4 and its threadgroup-memory requirements are available.
The experimental Q4_K_M 128-token MPP tile can be selected with
`MOIRAE_QWEN_Q4_WEIGHT_STATIONARY=1`; the default 64×64 tile remains unchanged.
`MOIRAE_QWEN_MAX_GEN_TOKENS` can cap generated tokens to 1-512 (default 512),
useful for paired throughput measurements.

For the separate CPU-predecoded Q4_K_M pipeline experiment, build and launch
`build/qwen2.5/32b/q4_k_m_cpu_pipeline/qwen_backend` with
`make qwen_backend_q4_cpu_weight_pipeline`. It uses double-buffered shared
FP16 weights on Metal 4 for batches of at least 64 tokens; smaller batches and
unsupported devices fall back to the standard Q4 path. It is excluded from
`qwen_all`, so the normal Q4_K_M backend remains unchanged.

The separate Q4_K_M K-tile experiment uses a 64-value MPP K tile. Build it with
`make qwen_backend_q4_k_m_k64`; its binary is
`build/qwen2.5/32b/q4_k_m_k64/qwen_backend`. The default Q4_K_M backend is
unchanged.

### 2. Generate Qwen AOT Vocabulary

Convert the Qwen 2.5 tokenizer into the zero-allocation 16 KB page-aligned AOT binary format:

```bash
python3 tools/qwen_export/convert_vocab_aot.py \
    --input models/qwen2.5-32b/tokenizer.json \
    --output ~/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin

```

### 3. Run the Qwen Inference Pipeline

In three separate terminal instances:

```bash
# Terminal 1: Launch the FP16 Qwen inference backend
./build/qwen2.5/32b/fp16/qwen_backend

# Terminal 2: Launch Qwen Output Frontend Process
./build/qwen2.5/qwen_output_frontend

# Terminal 3: Launch Qwen Input Frontend Process & Send Prompt
./build/qwen2.5/qwen_input_frontend --prompt "Explain quantum computing in three sentences."

```

## Measured Performance

On an M5 Max, a 418-token FP16 prefill measured a median of **306.36 tok/s**
with direct MPP weight reads versus **205.88 tok/s** with staged weights
(1.49×). A separate 269-token comparison found approximate MPP-versus-legacy
prefill gains of 24% for FP16 and 134% for Q8_0. Recent FP16 decode runs were
about 7.1–7.3 tok/s; direct MPP reads improve prefill, not decode.

These are exploratory measurements, not hardware-independent guarantees. See
[PERFORMANCE.md](PERFORMANCE.md) for run details, caveats, and optimization
priorities.

## Documentation

* [ARCHITECTURE.md](ARCHITECTURE.md) — System design, precision variants, and Metal execution paths.
* [PHASE.md](PHASE.md) — Development roadmap and current performance follow-up.
* [PERFORMANCE.md](PERFORMANCE.md) — Benchmark results, lessons, and optimization priorities.



## License

Apache License Version 2.0. See [LICENSE](http://www.apache.org/licenses/) for details.
