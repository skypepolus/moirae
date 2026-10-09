# Bare-Metal Multi-Agent LLM Engine for Apple Silicon UMA

A high-performance, multi-process LLM inference engine written in C and Metal. Engineered specifically for **low-latency multi-agent orchestration** on Apple Silicon (M5 Max, 128 GB UMA, 8 TB NVMe SSD) using zero-copy POSIX Shared Memory (SHM) and Unix Domain Socket (UDS) IPC.

## Architectural Philosophy: Performance over DRY (Don't Repeat Yourself)

To achieve absolute maximum memory bandwidth utilization and microsecond-level latency, this project adopts a **specialized, per-model engine architecture**.

Frameworks that abstract multiple architectures (like `llama.cpp` or MLX) inherently introduce branching, dynamic memory allocations, and generalized compute shaders that fail to perfectly align with specific hardware SIMDgroups.

In this project:

1. **Shared IPC & Memory Primitives**: We share the zero-copy POSIX SHM ring buffers, UDS control protocol, and `mlock`/Mach VM tiering logic across all models.
2. **Dedicated Backend Engines**: Each model family (starting with Qwen, followed by DeepSeek) gets its own bespoke C backend and Metal MSL kernels.
3. **Acceptable Duplication**: We will aggressively duplicate C code and Metal shaders between model engines if abstracting them would cost even a single microsecond of dispatch overhead or cause suboptimal memory alignment.

---

## Key Features

* **Zero-Copy Memory Pipeline**: Binds POSIX Shared Memory directly to Metal GPU buffers (`newBufferWithBytesNoCopy`) on Apple Silicon Unified Memory Architecture (UMA)—zero host-to-device memory transfers.
* **Microsecond Agent Branching**: Implements Copy-on-Write (CoW) Paged KV Block Tables in SHM. Sub-agents and tree-of-thought execution paths branch in $< 10\ \mu\text{s}$ without duplicating KV tensor data.
* **Zero-Allocation AOT Binaries**: Pre-compiled 16 KB page-aligned (`0x4000`) weight and vocabulary files loaded via `mmap` for instant process startup and clean OS memory page management.
* **Multi-Process Isolation**: Split-process architecture (Input Tokenizer $\rightarrow$ Backend Engine $\rightarrow$ Output De-tokenizer) communicating over Unix Domain Sockets using 16-byte POD struct signals.
* **Tiered Context Lifecycle**: Uses `mlock()` for active DRAM agent queues and unpins idle contexts (`munlock()`) to let the macOS Mach VM naturally page dormant states to NVMe SSD storage.

---

## Target Workload & Hardware Profile

* **Primary System**: Apple Silicon M5 Max (128 GB Unified Memory, 8 TB SSD)
* **Current Target**: Qwen 2.5 32B (8-bit Quantized, $\approx 35\text{ GB}$ base weight footprint)
* **Future Targets**: DeepSeek series, Llama 3 series (each with dedicated engines)
* **Virtual Memory Page Size**: 16 KB (`sysconf(_SC_PAGESIZE)`)

---

## Directory Structure

The repository is structured to isolate model-specific execution logic while sharing core system primitives.

```text
.
├── ARCHITECTURE.md          # Architectural specification & POSIX SHM layout
├── PHASE.md                 # Development roadmap & milestone checklists
├── README.md                # Project landing page & quick start guide
├── Makefile                 # Clang + Metal compilation build scripts (per engine)
│
├── include/                 # Shared System Headers (Strictly performance-neutral)
│   ├── shm_ipc_protocol.h   # UDS control frames & SHM ring slot structures
│   ├── paged_kv_core.h      # Paged KV block table allocator definitions
│   └── metal_bridge.h       # C interface to Metal compute pipelines
│
├── shared/                  # Core IPC & VM Utilities (Shared across all engines)
│   ├── shm_utils.c          # shm_open, mmap, mlock, and VM alignment helpers
│   ├── uds_client.c         # Frontend UDS communication routines
│   └── uds_server.c         # Backend UDS listening loop
│
├── engines/                 # Dedicated Per-Model Implementations
│   │
│   ├── qwen2.5/             # Qwen-specific Tokenization, C Backend, and MSL
│   │   ├── frontend/
│   │   │   ├── input_qwen.c     # Zero-allocation AOT Radix-Trie Tokenizer
│   │   │   └── output_qwen.c    # Direct String Pool Offset Lookup De-tokenizer
│   │   ├── backend/
│   │   │   ├── qwen_engine.c    # Qwen-specific graph, CoW branch logic, metal dispatch
│   │   │   └── metal_bridge_qwen.m # Objective-C Runtime bindings for Qwen buffers
│   │   └── kernels/
│   │       ├── qwen_attention.metal # MSL tuned specifically for Qwen GQA (40:8)
│   │       └── qwen_gemm.metal      # FP16 x INT8 GEMM tuned for Qwen dims
│   │
│   └── deepseek/            # (Future) DeepSeek-specific Implementation
│       ├── frontend/        # DeepSeek specific tokenizer logic
│       ├── backend/         # DeepSeek MoE routing & execution logic
│       └── kernels/         # MSL tuned for DeepSeek MLA/MoE architectures
│
├── tools/                   # Offline AOT binary conversion tools
│   ├── qwen_export/
│   │   ├── convert_vocab_aot.py # Converts Qwen tokenizer.json -> 16 KB aligned binary
│   │   └── convert_weights_aot.py# Packs Qwen Safetensors -> 16 KB AOT weights
│   └── deepseek_export/     # (Future)
│
└── tests/                   # Verification harness
    ├── test_ipc_echo.c      # Phase 1 Echo data-path harness
    ├── test_cow_branching.c # Paged KV block table fork performance test
    └── benchmark_bandwidth.c# Memory bandwidth utilization benchmark

```

---

## Quick Start (Phase 1: Qwen Echo Data Path Test)

The Phase 1 pipeline verifies the end-to-end data path (Tokenizer $\rightarrow$ IPC $\rightarrow$ Echo Backend $\rightarrow$ De-tokenizer) specifically for the Qwen architecture, without firing GPU shaders.

### Prerequisites

* macOS 15.0 or later on Apple Silicon
* Xcode Command Line Tools (`xcode-select --install`)
* Python 3.10+ (for AOT vocabulary conversion tool)

### 1. Build the Qwen Engine

Clone the repository and compile the binaries targeting the Qwen engine:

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

---

## Expected Performance Benchmarks

| Metric | Baseline (PyTorch/gRPC) | Bare-Metal Engine Target |
| --- | --- | --- |
| **UDS Signal Transit** | $2.0\text{ ms} - 5.0\text{ ms}$ | **$< 3.0\ \mu\text{s}$** |
| **Agent Branching TTFT** | $200\text{ ms} - 2,000\text{ ms}$ | **$< 1.0\text{ ms}$** |
| **Tokenizer Boot Time** | $1.5\text{ s} - 3.0\text{ s}$ | **$< 500\ \mu\text{s}$** |
| **Single-Stream Decode** | $\sim 11\text{ t/s}$ | **$> 15\text{ t/s}$** ($>85\%$ DRAM BW) |

---

## Documentation

* [ARCHITECTURE.md](https://github.com/skypepolus/moirae/blob/main/ARCHITECTURE.md) — Detailed technical specification, POSIX SHM layout, and UMA memory allocation strategy.
* [PHASE.md](https://github.com/skypepolus/moirae/blob/main/PHASE.md) — 5-Phase implementation roadmap, milestone goals, and test criteria.

---

## License

Apache License Version 2.0. See [LICENSE](http://www.apache.org/licenses/) for details.
