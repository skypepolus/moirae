# Bare-Metal Multi-Tenant LLM Engine for Apple Silicon UMA

A high-performance, multi-process LLM inference engine written in C and Metal. Engineered for low-latency sequential
execution on Apple Silicon using coordinator-managed, one-backend-per-session file-backed token histories and Unix
Domain Socket (UDS) notifications.

See [RWKV.md](RWKV.md) for the implemented RWKV-7 recurrent-state engine.

## Architectural Philosophy: Simplicity and Raw Throughput

To pursue high memory bandwidth utilization and low latency, this project adopts a **specialized, per-model engine architecture**. Transformer and hybrid engines use a bounded attention cache when their architecture needs one; RWKV uses fixed recurrent state, and pure Mamba has no attention cache. Each session's token history and context offsets persist for coordinator-managed restart and replay.

1. **Shared IPC & Memory Primitives**: UDS carries control notifications; session-specific, memory-mapped token histories carry prompt and generated tokens.


2. **Dedicated Backend Engines**: Each model family gets its own bespoke C backend and Metal MSL kernels. Moirae has nine generation-engine source trees; closely related models are builds of one engine with different compile-time dimensions. MiniLM and TinyRoBERTa are separate auxiliary native processes rather than generation engines.


3. **Acceptable Duplication**: We aggressively duplicate C code and Metal shaders between model engines if abstracting them would cost a single microsecond of dispatch overhead or cause suboptimal memory alignment.



## Key Features

* **Zero-Copy Memory Pipeline**: Binds shared mappings directly to Metal GPU buffers (`newBufferWithBytesNoCopy`) on Apple Silicon Unified Memory Architecture (UMA) for zero host-to-device memory transfers.


* **One Backend Per Session**: A backend is bound to one session ID. The coordinator starts or resumes the matching
  backend; it does not multiplex several sessions through one engine process.
* **Frontend Tokenization**: Keeps prompt tokenization outside the inference backend; transformer/hybrid generation
  frontends use Ananke's shared BPE runtime, while RWKV-7 uses the dedicated `ananke_rwkv` sparse-trie tokenizer.
* **Zero-Allocation AOT Binaries**: Pre-compiled, 16 KB page-aligned (`0x4000`) weight and vocabulary files loaded via `mmap` to avoid runtime parsing and tensor copies.
* **Precision-Specialized Backends**: Transformer engines generally build separate FP16, Q8_0, and Q4_K_M executables; some families instead reuse one backend across weight formats, and the ternary and RWKV engines have their own supported precision sets.
* **Metal 4 Prefill GEMM**: Use MPP tensor operations for batches of at least 64 tokens when supported; FP16 defaults to direct device-memory weight reads, with staged and legacy fallbacks.


* **Multi-Process Isolation**: Input tokenizer, backend engine, and output detokenizer communicate with session metadata and UDS POD notifications.
* **Framed Transport**: Prompts and replies are framed with ASCII control characters (STX/ETX, ACK/NAK/CAN), so a program can drive a session through pipes; see [PROTOCOL.md](../ananke/docs/PROTOCOL.md).



## Target Workload & Hardware Profile

* **Primary System**: Apple Silicon M5 Max (128 GB Unified Memory, 8 TB SSD)

* **Current Targets**: the generation profiles listed under [Supported models](#supported-models)

* **Virtual Memory Page Size**: 16 KB (`sysconf(_SC_PAGESIZE)`)

### Build prerequisite: Xcode Metal toolchain

Building Moirae requires the full Xcode application and its downloadable
`MetalToolchain` component; the command-line tools alone do not supply the
shader compiler and `metallib` linker. Recent Xcode versions can expose a
`metal` shim while the component payload is absent. If a build reports that the
Metal compiler is missing:

```bash
xcodebuild -downloadComponent MetalToolchain
xcrun --sdk macosx metal --version
xcrun --sdk macosx --find metallib
```

Run the same download command again after upgrading Xcode when the tools stop
launching. The root repository's `make check` includes this prerequisite check.



## Supported models

Moirae also provides a separate `all-MiniLM-L6-v2` FP32 Metal embedding
backend. It is not a text-generation engine and does not use the framed
generation protocol. Build it with `make minilm`; convert its weights with
`../ananke/tools/minilm_export/convert_safetensors_aot.py`. The command
`build/minilm/minilm --weights WEIGHTS --library build/minilm/minilm.metallib`
reads repeated little-endian frames of a `uint32` token count followed by that
many `uint32` token IDs (1–256 IDs, each below 30522). Each response is 384
little-endian FP32 L2-normalized values. EOF ends the process; invalid frames,
weights, or Metal failures are reported on stderr with a nonzero exit status.
The AOT header binds the source Safetensors hash and includes a truncated
SHA-256 checksum of the converted payload.
Tokenization remains the caller's responsibility. See Moirai's semantic
search instructions for an integrated example. The backend copies FP32
weights into a Metal buffer and is not covered by the generation-engine
zero-copy or quantization claims below.

To run the native parity and protocol tests, set `MOIRAE_MINILM_MODEL` to the
local model directory and `MOIRAE_MINILM_WEIGHTS` to its converted AOT file,
then run `tests/test_minilm.py` with the optional Sentence Transformers
dependencies installed.

Moirai additionally uses `deepset/tinyroberta-squad2` as an optional local
extractive question-answering model to verify semantic history answers. Moirae
owns the local asset layout for both auxiliary models. Moirae and Moirai do
not bundle or commit third-party model weights; review the model cards and
licenses before using them. Runtime inference loads local tokenizer metadata
and AOT weights without network access. Build both native inference processes
and install the converted assets with:

```bash
make auxiliary_native PYTHON=../.venv/bin/python \
  AOT_ACCEPT_FLAGS='--accept-license apache-2.0 --accept-license cc-by-4.0'
make install
```

MiniLM accepts legacy single-sequence frames and batched frames: a zero count,
then the batch size (1–16), then that many `(count, token IDs)` records. Batch
requests use padded Metal dispatch while attention and pooling mask padded
tokens per sequence. Moirai's native embedder submits indexing batches in one
request instead of one process round trip per chunk. On the M5 Max development
machine, one recorded 16-item short-sequence run improved from about 136 to
177 embeddings/second; that is not a universal speed claim, and long-sequence
throughput is compute-bound and improves more modestly.

`~/.moirae/bin/tinyroberta/tinyroberta` accepts framed token IDs and writes
start/end QA logits. It uses the same isolated Metal process pattern as MiniLM. Moirai
uses these processes for managed-memory embedding and extractive verification;
it performs tokenizer and span-offset handling but no model forward pass.

For the small auxiliary checkpoints, `aot_install.py` resumes interrupted downloads with HTTP range requests,
shows byte and tensor progress, verifies every pinned file SHA-256, converts in
a private `.aot-downloads` cache, atomically installs the AOT and runtime
tokenizer metadata, and then deletes the downloaded model sources. A failed
run retains only the cache needed to resume. Review and accept the
Apache-2.0 and CC-BY-4.0 licenses explicitly as shown above. Without
`AOT_ACCEPT_FLAGS`, an interactive terminal prompts for each required license;
non-interactive automation fails without acceptance. Peak temporary disk usage
still includes the source Safetensors plus the AOT output.
For the supported sharded Granite-H models, source shards are read tensor by
tensor over verified ranges and never stored locally. A full Codestral FP16
stream produced 579 tensors byte-identical to the local conversion and passed
all five native greedy oracle cases.

| Model | Architecture | Engine (`engines/`) | Build target | Precisions | Context |
| --- | --- | --- | --- | --- | ---: |
| Qwen 2.5 32B | dense, grouped-query attention | `qwen2.5` | `qwen_all` | FP16, Q8_0, Q4_K_M | 32K |
| DeepSeek-R1-Distill-Qwen-32B | dense GQA | `deepseek-r1-distill-qwen-32b` | `deepseek_all` | FP16, Q8_0, Q4_K_M | 131K |
| Granite 4.2 8B | dense GQA | `granite-4.2` | `granite_8b_all` | FP16, Q8_0, Q4_K_M | 131K |
| Granite 4.2 30B | dense GQA | `granite-4.2` | `granite_30b_all` | FP16, Q8_0, Q4_K_M | 131K |
| Granite 4.2 30B Extended | dense GQA, split file-backed K/V | `granite-4.2` | `granite_30b_512k_q4_k_m` | Q4_K_M | 512K managed; 278,528 active |
| Granite 4.2 30B Extended KIVI-8 G128 | dense GQA, asymmetric 8-bit K/V | `granite-4.2` | `granite_30b_512k_kivi8_g128_q4_k_m` | Q4_K_M | 512K active; 256K managed compaction |
| DeepSeek-R1-Distill-Llama-70B | dense GQA | `granite-4.2` | `r1_llama_70b_all` | Q4_K_M (Q8_0 with a smaller context) | 131K |
| Qwen 2.5 72B | dense GQA | `granite-4.2` | `qwen_72b_all` | Q8_0, Q4_K_M | 32K |
| Devstral 2 123B | dense GQA, YaRN | `granite-4.2` | `devstral_123b_all` | Q4_K_M | 64K (build option) |
| DeepSeek-V2-Lite-Chat | latent attention (MLA), experts | `deepseek-v2-lite-chat` | `deepseek_v2_all` | FP16, Q8_0, Q4_K_M | 131K |
| Kanana-2 30B | MLA, experts | `kanana-2-30b-a3b` | `kanana_all` | FP16, Q8_0, Q4_K_M | 32K |
| Granite 4.0 H Small | Mamba 2 + attention, experts | `granite-4.0-h-small` | `granite_h_all` | FP16, Q8_0, Q4_K_M | 131K |
| Mamba-Codestral-7B | Mamba 2 only | `granite-4.0-h-small` | `codestral_all` | FP16, Q8_0, Q4_K_M | 131K |
| Zamba2-7B-Instruct | Mamba 2 + shared attention blocks | `granite-4.0-h-small` | `zamba2_all` | FP16, Q8_0, Q4_K_M | 4K |
| Jamba v0.1 | Mamba 1 + attention, experts | `granite-4.0-h-small` | `jamba_all` | Q8_0, Q4_K_M | 256K |
| BitNet b1.58 2B | dense GQA, ternary weights | `bitnet` | `bitnet_all` | ternary | 4K |
| Falcon3 10B 1.58bit | dense GQA, ternary weights | `bitnet` | `falcon3_all` | ternary | 32K |
| RWKV-7 1.5B (2026-08-05) | recurrent Goose state | `rwkv7` | `rwkv7_all` | FP16, Q8_0 | 16K |
| Qwen3.8-27B | Gated DeltaNet + gated attention (Qwen3.5 architecture), pictures and videos | `qwen3.5` | `qwen3_5_all` | FP16, Q4_K_M (Q8_0 builds, no weights installed) | 16K to 256K, per precision, from the Mac's memory (build option) |
| Qwen3.8-27B YaRN 512K | the same engine with static YaRN factor 2, reusing Qwen3.8 assets | `qwen3.5` | `qwen3_5_512k_q4_k_m` | Q4_K_M | 512K |
| Qwen3.8-27B YaRN 512K KIVI-8 G128 | experimental packed full-attention K/V; unchanged DeltaNet and shared Qwen3.8 assets | `qwen3.5` | `qwen3_5_512k_kivi8_g128_q4_k_m` | Q4_K_M | 512K active; 256K managed compaction |
| Qwen3.5-27B | the same engine, built under its own name | `qwen3.5` | `qwen3_5_v35_all` | FP16, Q4_K_M (Q8_0 builds, no weights installed) | 16K to 256K, per precision, from the Mac's memory (build option) |
| Muse Glimmer 1.5 30B | dense GQA, 3 sliding + 1 global; gated attention; pictures and videos | `muse-glimmer` | `muse_all` | Q4_K | 1M prompt history |
| Muse Glimmer 1.5 30B KIVI-8 G128 | packed global K/V, FP16 sliding attention; same multimodal assets | `muse-glimmer` | `muse_kivi8_g128_q4_k` | Q4_K | 1M prompt history |
| Muse Glimmer 1.5 30B W4A8 | INT8 activations on the INT4 weights, as Meta's engine multiplies them; FP16 K/V; faster prompts, further from the reference | `muse-glimmer` | `muse_w4a8_q4_k` | Q4_K | 1M prompt history |

Where FP16 is missing, the FP16 weights do not fit this machine's memory.
Each model has its own section below with conversion and run commands, and
[PERFORMANCE.md](PERFORMANCE.md) has the measurements. `make models_all`
builds the default model identities; build Qwen3.5-27B separately with
`make qwen3_5_v35_all`.

`make muse_all` builds the text/vision backend, Metal libraries, and session
frontends under `build/muse-glimmer-1.5-30b/q4_k/`. `make muse_frontends`
builds just `muse_session_create`, `muse_session_status`,
`muse_input_frontend`, `muse_output_frontend`, and `muse_shutdown`. The input side emits the official Spark Open
controls and o200k tokens from `muse_vocab_aot.bin`; the output side consumes
`assistant to=self` as the normal `<think>` reasoning channel and emits
`user`/`commentary` text without leaking channel headers. Muse tool recipients
are exposed to Moirai as bounded `<tool_call>` message boundaries around the
model's ATEM body, while ordinary text that happens to contain ATEM markup stays
user-visible. A truncated or failed call is not closed as if it had succeeded.
Run
`make test_muse_frontends` for framing, picture, and video sidecar contracts,
`make test_muse_image_prep` for Muse image/video preprocessing, and
`make test_muse_forward` for split-K/flash attention and prompt-scoped visual
feature lifetime.

The ordinary backend retains FP16 K/V for both cache classes: the 13 global layers
grow to 1M positions and the 39 local layers remain 2,048-position rings.
The GGUF interleaves Q/K projection rows within a head. Local text attention
rotates adjacent pairs; global attention does not rotate. The vision tower
restores split halves before the shared vision RoPE and packs each 2x2 merge
in channel-major order. Update the backend, both Metal libraries and the
[Ananke projector](../ananke/README.md) together.

A prompt of nine tokens or more attends on the Metal 4 tensor products where
the cache is FP16 (`muse_attention_flash_tensor`): 32 queries of a head take
S = Q Kᵀ 64 keys at a time and P V into one cooperative accumulator, with the
online softmax in the 16-key steps of the kernel it replaces. Keys and values
are read in place, from the cache and from the chunk's own rows. Against a
double-precision reference its error is that of the SIMD-group kernel
(`muse_attention_flash`), but a product adds its terms in another order, so
the two differ in the last place of a few outputs in a hundred and a reply
can part at a close call. Its softmax steps start at multiples of 16
positions whatever the chunk, and a step that a chunk boundary cuts is
gathered first, so a prompt gives the same bits however turns and chunks cut
it. `MOIRAE_MUSE_FLASH=simd` selects the SIMD-group kernel, which also runs
where Metal 4 is missing; the backend's log names the one in use. Shorter
prompts and decoding take the split kernels, which are unchanged.
`make test_muse_flash_tensor` compares the kernel with the reference, and a
prompt taken whole with the same prompt cut anywhere. See
[the measurements](PERFORMANCE.md#muse-glimmer-15-prompt-attention-on-the-metal-4-tensor-products).

Muse restarts from a persistent checkpoint by default. In the ordinary profile the 13 global K/V
blocks live in the session's sparse `attention.kv`; `mamba.state` atomically
names the covered history and holds an immutable snapshot of the 39
2,048-position sliding rings. The latter is important because a later turn
overwrites ring slots: the previous marker must remain able to restore its
own checkpoint after a crash. The backend flushes global rows with explicit
writes and `fsync`, verifies the model, precision, weights, context, history
epoch, start offset and token-prefix SHA-256, then renames the marker. A
mismatch is not fatal; the session history is replayed as before.

A checkpoint is written after a completed reply when at least 8,192 tokens
have passed since the last one and on a clean stop after 256 new tokens.
`MOIRAE_MUSE_CHECKPOINT=0` disables it, and
`MOIRAE_HISTORY_CHECKPOINT_TOKENS` changes the interval. During replay and
long prefills, both Muse profiles report completed layer work within each
batch without changing attention chunk boundaries. The persistent
files participate in the ordinary 32 GiB `MOIRAE_KV_CACHE_LIMIT_BYTES` LRU
policy. `make test_muse_checkpoint` compares an uninterrupted greedy history
with clean and killed restarts, and exercises an invalid-marker full replay.

With neither `MOIRAE_MUSE_MAX_GEN_TOKENS` nor its `MOIRAE_QWEN_MAX_GEN_TOKENS`
fallback set, a reply's ceiling defaults to a quarter of the system-imposed
context limit (1,048,576 positions, so 262,144 tokens); the effective limit
still keeps any reply inside three quarters of the context and history
headroom that remains.

`make test_muse_oracle` builds greedy and runs **offline** with NumPy and the
installed Q4_K, vocabulary and vision assets (`MOIRAE_PATH`, default
`~/.moirae`). It uses temporary sessions and the [captured HF
references](tests/fixtures/muse/), not a second copy of the model. Run
`make muse_all` afterwards to restore normal sampling in the ordinary profile.
Muse prefill uses 4,096-token chunks by default; the benchmark and oracle can
select smaller values with `MOIRAE_MUSE_PREFILL_CHUNK`.

- The seven cases cover BOS, Hello, arithmetic, a complete ATEM call through
  EOS, a picture, a two-group video, and a 2,166-token prompt. The long case
  fixes its chunk at 2,048 tokens to retain an explicit boundary check. Set
  `MOIRAE_MUSE_PREFILL_CHUNK=64` to stress buffer reuse on other cases.
  Hello and arithmetic use the native template; the other cases submit the
  captured controls and text through the tokenizer, not a gateway.
- Every prompt ID must match. A first generation difference is a **near-tie**,
  not an exact match, only if the native token is in the HF top five and less
  than 0.25 logits below the winner (1.5 for the W4A8 profile, whose INT8
  rounding moves the logits further: see
  [its fidelity](PERFORMANCE.md#fidelity)). The media cases compare 16 generated
  tokens each and require finite projected features with cosine at least
  0.995 against the full FP32 CPU vectors. The tool case also requires one
  ordered pair of tool boundaries, even on a near-tie.
- Capture: Transformers 5.24.1 `MuseGlimmerForConditionalGeneration`, PyTorch
  2.15.0, [Meta's trained INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf)
  with the [base configuration, tokenizer and processor](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
  The weights were unpacked through BF16, not taken from a separately trained
  BF16 model. Generation used eager attention, FP16 text and KV, FP32 vision,
  cached argmax and no dynamic date. The video uses source frames 0, 15, 31
  and 47 at 24 fps.

#### Muse KIVI-8 G128

`make muse_kivi8_g128_q4_k` builds the experimental profile under
`build/muse-glimmer-1.5-30b-kivi8-g128/q4_k/`. The gateway ID is
`muse-glimmer-1.5-30b-kivi8-g128-q4_k`. It has its own session tools, backend
and Metal libraries but reads the ordinary Muse Q4_K text, vocabulary and
vision assets. No additional model conversion is needed. Both profiles keep
1,048,576 active positions and compact managed conversations at 524,288.
Use the same profile for a session and its forks.

Only the 13 global layers use KIVI. Keys are quantized after per-head
normalization, one channel over 128 positions at a time. Values are quantized
per position across each head's 128 channels. Incomplete key groups and the
newest 128 values stay FP16. Split and flash attention read packed history
directly, retaining Muse's scaling and sigmoid output gate. Each incoming
chunk attends to its own FP16 rows before packing, so earlier chunks can be
quantized without staging the full prompt. The 39 local layers keep their
FP16 sliding windows and rotary positions. Their prompt attention stays on
the SIMD-group kernel, so the profile's output is what it was;
`MOIRAE_MUSE_FLASH=tensor` selects the tensor kernel for them. The packed
global layers have no tensor kernel.

Each KV head still serves 16 query heads. For single-token decode, this
profile splits those queries into two groups of eight in local layers.
Global layers keep all 16 together and split the history into up to 256
ranges instead of 128. Both use the existing scratch buffer. The Q4_K
matrix-vector kernel unpacks weights a word at a time. The default
FP16-cache profile and both checkpoint formats are unchanged.

The full K/V reservation falls from **13.08 to 6.78 GiB**, including the
78 MiB local rings. This is not an RSS estimate. The compact checkpoint is
separate from the live GPU buffer. `attention.kv` starts with `MUSKV801` and
stores only sealed blocks. `mamba.state` covers the packed prefix, the token
history and a snapshot of all mutable rings and the partial V block. A restart
verifies that prefix, ignoring any unfinished append beyond the marker. The
format is not interchangeable with ordinary Muse. See [measurements and
limitations](PERFORMANCE.md#muse-glimmer-15-kivi-8-g128).

```sh
make test_muse_kivi                         # both Metal paths, no model assets
make MUSE_KIVI8_G128=1 test_muse_checkpoint test_muse_oracle
make muse_kivi8_g128_q4_k                  # restore normal sampling after greedy tests
```

#### Muse W4A8

`make muse_w4a8_q4_k` builds a third profile under
`build/muse-glimmer-1.5-30b-w4a8/q4_k/`: the ordinary backend and FP16 K/V
cache, with the arithmetic of Meta's Metal engine in the linear layers. It
exists to compare that arithmetic with Moirae's on the same machine and the
same weights. The gateway ID is `muse-glimmer-1.5-30b-w4a8-q4_k`. It reads
the ordinary Muse text, vocabulary and vision assets, so nothing more is
converted, and has its own session tools, backend and Metal libraries. It
keeps 1,048,576 active positions and compacts managed conversations at
524,288, as the other two profiles do. It does not include Meta's DFlash-2
decoding.

Muse's Q4_K weights are Meta's INT4 weights. Every 256-weight block has
eight sub-block scales of 1 and one minimum, so a weight is `d q - dmin m`
with a 4-bit code `q`. Meta trained the model, by quantization-aware
distillation, to have the input of every linear layer rounded to INT8 with
one scale per token, and its engine multiplies those codes by the weight
codes in integers. The other Moirae profiles multiply FP16 activations by
the weights expanded to FP16. W4A8 does what Meta's engine does, in every
projection of the text model and in the output head:

```text
scale = FP16(max(amax * FP32(1/127), 2^-24))  amax: the largest magnitude in the token's row
code  = clamp(rint(x / scale), -127, 127)     IEEE division, ties to even
y[r]  = FP16(scale * sum over blocks g of (d[r][g] * sum_k code[k] q[r][k] - dmin[r][g] m[r][g] * sum_k code[k]))
```

- **A prompt** takes the sums of each 256-weight block in integers on the
  Metal 4 tensor product (INT8 by packed INT4 to INT32, 128 tokens by 32
  outputs to a threadgroup) and folds them into FP32 with the block's two
  factors. A matrix is repacked once per chunk into signed nibbles in weight
  order, a quarter of the bytes of the FP16 expansion it replaces. Every
  step is defined to the bit, and `make test_muse_w4a8_kernels` compares the
  kernels with NumPy exactly.
- **A single token** multiplies its codes by the weights in FP32. That
  agrees with the prompt's product to the rounding of an FP32 sum: 99.9% of
  outputs are equal and the rest differ in the last place.
- The vision tower, attention, normalization, K/V cache and checkpoint
  format are the ordinary profile's. A session belongs to the profile that
  made it.

It differs from Meta's engine in three ways. Activations between layers are
FP16 here and BF16 there, so Meta's correction of the scale for the BF16
rounding of `code * scale` has no counterpart. Projections that share an
input are separate products on the same codes, where Meta fuses them. And a
single token's weights stay in FP32, where Meta rounds them to FP16.

The backend needs the Metal 4 tensor products and stops without them. At
start it checks every block of the linear layers and refuses weights that
are not one scale and one minimum per block.

INT8 rounding makes the output depend on the path. The prompt and
single-token kernels of attention and normalization differ in the last
place; rounding to INT8 turns some of those differences into whole code
steps, and after 52 layers a history that was decoded a token at a time and
the same history replayed as a prompt give logits as far apart as W4A8 and
FP16 activations are. A replay, after an invalid checkpoint or in a fresh
session, can therefore continue differently at a close call. Restoring a
checkpoint does not replay and continues as the uninterrupted session
would. See [the measurements](PERFORMANCE.md#muse-glimmer-15-w4a8-int8-activations-on-the-int4-weights).

```sh
make test_muse_w4a8_kernels                 # bit-exact against NumPy, no model assets
make test_muse_flash_tensor                 # prompt attention against a reference, no model assets
make MUSE_W4A8=1 test_muse_checkpoint test_muse_oracle
make muse_w4a8_q4_k                         # restore normal sampling after greedy tests
python3 tests/benchmark_muse_w4a8.py        # paired prefill and decode against FP16 activations
make muse_logits && make MUSE_W4A8=1 muse_logits
python3 tests/compare_muse_logits.py        # next-token logits against FP16 activations
```

Reference coverage differs by model and is documented in each section.
`make test_all_oracles` runs the entries in `tests/test_greedy_oracle.py`'s
aggregate suite at their configured precisions and reports missing backends,
weights, or captures as skipped. It does not cover RWKV-7; use
`make test_rwkv7_oracle` for its native reference checks. The aggregate target
rebuilds its dependencies for greedy decoding, but Qwen3.5/Qwen3.8's individual
oracle targets require `SAMPLING=-DMOIRAE_TEMPERATURE=0` explicitly. Rebuild
the desired sampling configuration afterwards.

## Directory Structure

The repository is structured to isolate model-specific execution logic while sharing core system primitives.
The commands below assume the current directory is the Moirae repository and
Ananke is checked out beside it as `../ananke`.

```text
 ARCHITECTURE.md          # Architectural specification & session layout
 (PROTOCOL.md and the AOT converters now live in ../ananke)
 PERFORMANCE.md           # Measurements and lessons
 PHASE.md                 # Development roadmap & milestone checklists
 README.md                # Project landing page & per-model instructions
 Makefile                 # Clang + Metal build rules (per engine and model)
 include/                 # Shared headers and each engine's configuration
     shm_ipc_protocol.h   # UDS control frames and AOT file headers
     qwen_session.h       # Session metadata, history and ownership
     moirae_sampler.h     # Compile-time sampling settings
     *_config.h           # Per-engine dimensions, shared by C and Metal
 shared/                  # Code shared across all engines
     shm_utils.c          # mmap and VM alignment helpers
     uds_client.c, uds_server.c  # Datagram control frames
     qwen_session.c       # Session files
     # Tokenizer runtime is linked from ../ananke/src/ananke_bpe.c
     moirae_sampler.c     # Temperature, top-k, top-p, repetition penalty
     kernels/             # Metal code shared by engines (K-quant decoding)
 engines/                 # Dedicated per-model implementations
     qwen2.5/             # Qwen 2.5 and shared transformer-family frontends
         frontend/
             input_qwen.c     # Chat templates, tokenization, prompt transport
             output_qwen.c    # Detokenizer and reply framing
         backend/             # Engine and Objective-C Metal bridge
         kernels/             # common/, fp16/, q8_0/, q4_k_m/
     deepseek-r1-distill-qwen-32b/   # DeepSeek-R1-Distill-Qwen-32B
     granite-4.2/             # Dense GQA: Granite 4.2, R1-Distill-Llama-70B, Qwen 2.5 72B, Devstral 2 123B
     deepseek-v2-lite-chat/   # MLA + experts
     kanana-2-30b-a3b/        # MLA + experts
     granite-4.0-h-small/     # Mamba: Granite 4.0 H, Codestral, Zamba2, Jamba
     bitnet/                  # Ternary weights: BitNet b1.58, Falcon3 1.58bit
     qwen3.5/              # Qwen3.5/Qwen3.8 hybrids, vision and checkpoint state
     rwkv7/                # RWKV-7 recurrent engine and session state
     minilm/               # MiniLM embedding process
     tinyroberta/          # TinyRoBERTa evidence process
 tools/                   # Converters to AOT files, quantizer, session tools
     moirae_quantize.c    # FP16 AOT -> Q4_K_M
     (converters: ../ananke/tools/*_export)
 tests/                   # Verification
     test_greedy_oracle.py    # Every engine against reference token IDs
     test_bpe_tokenizer.py    # Tokenizer against the reference library
     test_qwen_output.py      # Frontends and the transport protocol
     test_sampler.c           # Sampling

```

## Installing under `~/.moirae`

`make install` copies what is already built (it never builds) from
`build/<model>/...` to `~/.moirae/bin/<model>/...`, next to the AOT weights:
backends, frontends, session tools and `.metallib` kernels. Backends load their
kernels from the directory of their own executable, so installed programs run
from any directory.

```sh
make qwen_session_create qwen_shutdown qwen_backend_q4_k_m qwen_input_frontend qwen_output_frontend
make install                # PREFIX defaults to $(HOME)/.moirae
make uninstall              # removes only those files; weights stay
```

Use `PREFIX=/some/dir` to install elsewhere (files go under `$(PREFIX)/bin`).

### Moving the tree: `MOIRAE_PATH`

Everything above lives under `~/.moirae`: `bin/` (backends, frontends, AOT weights and vocabularies),
`models/`, `weights/` and `session/`. Set `MOIRAE_PATH` to an absolute path to use another tree for debugging,
a sandbox or a test that must not touch the real one. The backends, frontends and session tools, the session
sockets and state files, the Python and C gateways (`--discover`, `--list-models` and the default
`session_root`), `make install` (its `PREFIX`) and ananke's `aot_install.py` all read it. A missing parent
directory is created. An empty value means the default; a value that is not absolute is an error, and is
never replaced by `~/.moirae`. The gateways start the engines with their own environment, so one setting
covers them. Unix socket paths are short (104 bytes on macOS), so keep the tree's path short too.

```sh
MOIRAE_PATH=/tmp/sandbox/moirae make install
MOIRAE_PATH=/tmp/sandbox/moirae MOIRAI_PATH=/tmp/sandbox/moirai python3 -m moirai --config sandbox.json
```

`MYTH_OF_ER_HOME` (an absolute path) moves all of the suite's trees at once, as a stand-in for `$HOME`: without
`MOIRAE_PATH`, the tree is `$MYTH_OF_ER_HOME/.moirae` (`MOIRAE_PATH` wins). It lets the quick start be rehearsed in one
directory; see [the umbrella quickstart](../QUICKSTART.md). The absolute-path rule in this section is enforced by the
runtime tools and the umbrella Makefile; this component's standalone Makefile does not validate it.

`MOIRAI_PATH` does the same for Moirai's own records (default `~/.moirai`, with `session/` below it); see
the Moirai README. A `session_root` or `ownership_root` in a gateway configuration still wins over both.

`MOIRAE_TMP` (default `/tmp`) is where the backends put their large scratch files, which would otherwise
be the one thing a sandbox writes outside its tree: the memory-mapped KV cache
(`moirae-kv-<session-id>-<random>`, gigabytes) and, in the Qwen3.8 and Muse KIVI profiles, the live cache
beside a checkpoint and the dense copy of Qwen's prefill attention. Those two have no name once they are
mapped, so nothing of them is left behind. Each file needs its size and 1 GiB free on that volume when it
is created. The path must be absolute too, and is created when missing. Moirai needs no such
variable: its atomic-write temporary files sit next to their targets, under `MOIRAI_PATH`, and its few
scratch files follow the standard `TMPDIR`.

## Quick Start (Qwen Inference)

This section is the standalone developer path for Qwen 2.5. For the current
end-user suite build (Qwen3.8/3.5, gateway, client and dashboard), start with
the [umbrella quickstart](../QUICKSTART.md).

The quick start runs the Qwen tokenizer, IPC pipeline, Metal inference backend, and output detokenizer. The backend requires the AOT vocabulary and matching FP16, Q8_0, or Q4_K_M weights.

### 1. Build Qwen Backends

```bash
git clone --recurse-submodules https://github.com/skypepolus/myth-of-er.git
cd myth-of-er/moirae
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
python3 ../ananke/tools/qwen_export/convert_weights_aot.py \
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
testing. Q8_0 stages dequantized weights by default; set
`MOIRAE_QWEN_Q8_WEIGHT_STATIONARY=1` to use the experimental 128-token ×
32-output-column prefill tile.
`MOIRAE_QWEN_DISABLE_METAL4=1` forces the legacy GEMM path.
Granite 4.2 uses tiled MPP attention by default for prefill batches of at least
64 tokens when Metal 4 and its threadgroup-memory requirements are available.
Set `MOIRAE_QWEN_MPP_ATTENTION=0` to force the legacy SIMD attention path;
other dense models may opt in with `MOIRAE_QWEN_MPP_ATTENTION=1`.
Q4_K_M uses the 128-token × 32-output-column MPP tile by default. Set
`MOIRAE_QWEN_Q4_WEIGHT_STATIONARY=0` to use the 64×64 fallback.
`MOIRAE_QWEN_MAX_GEN_TOKENS` sets a positive 32-bit generation ceiling
(default 8192). Every backend applying it uses the smaller of that ceiling and
75% of the remaining model context/history capacity, leaving headroom for tool
results and the next turn. Set a lower ceiling for paired throughput
measurements. A model's reasoning counts toward the ceiling, and a reply that
reaches it ends with `ETB` in place of the model's own end (Moirai's
`finish: length`), so a long deliberation can use all of it before the answer
begins. Only the backend reads the variable, from the environment it inherits
from the process that starts it (a gateway, and whatever started that); RWKV-7
reads `MOIRAE_RWKV7_MAX_GEN_TOKENS` instead.

### Session history and context offsets

Each session uses `~/.moirae/session/<16-hex-session-id>/context.meta` and
`history.tokens`; its UDS sockets are `backend.sock` and `output.sock` in the
same directory. Run one backend and one output frontend per active session.
The token file is a file-backed shared array of `uint32_t` token IDs. Metadata
fields and status values are defined in `include/qwen_session.h`.
`start_offset` and `end_offset` are absolute token indexes; `end_offset` is
exclusive. The input frontend appends at the end, while the backend pre-fills
from the configured start through the end. RoPE uses absolute history positions,
but KV slots are local to the restarted context.
The atomic `owner` packs the owning role and PID. The input frontend claims
ownership while appending, and the backend takes ownership before inference;
an input frontend exits with an owner-specific message instead of writing
during backend inference.

`context.meta` also records the token-history model, the latest successfully
started backend precision, the backend PID and its temporary KV-cache path.
New Qwen sessions use model `qwen2.5-32b` and have no precision until a backend
starts. Different precisions of the same model can share the history. A
different model requires an explicit history conversion and metadata update;
stop all session processes before converting. The Qwen frontends and backend
refuse histories labeled for another model.
Check the backend's current state with:

```bash
./build/qwen2.5/qwen_session_status --session-id "$SESSION_ID"
```

The status command uses a per-session `backend.lock`, not the stored PID alone,
to detect a running backend. After a crash it reports the recorded PID and path
as stale. A stale KV file must be removed after confirming the old backend has
stopped; a new backend will not overwrite it. Do not remove `backend.lock`.

Each backend also creates a PID-named symlink under
`~/.moirae/session/qwen/32b/<precision>/<pid>` pointing to its session
directory, and removes it on clean exit. A crash can leave a stale link; check
the target session with `qwen_session_status` before removing it. Existing PID
links are never overwritten, including when a PID is reused.

Metadata versions 2 and 3 are upgraded to version 4 when a stopped session is
opened. Stop all older backend and frontend binaries before upgrading; existing
session socket files must be removed after their processes stop. Session
history, offsets and recovery data are preserved. Upgraded sessions are
labeled `qwen2.5-32b`; their previous precision is unknown until a backend
starts successfully.

Create an empty, unique session before sending prompts. The helper creates the
session directory and initializes both files, then prints the 16-digit
hexadecimal session ID to stdout:

```bash
SESSION_ID=$(./build/qwen2.5/qwen_session_create)
echo "$SESSION_ID"
```

The backend's active KV context is limited to 32,768 tokens. When it reaches
that limit (or the current history-file capacity), it records the terminal
status and exits. A coordinator can stop the backend, enlarge `history.tokens`
with `ftruncate` to a multiple of four bytes, advance `start_offset` so the
selected replay range fits the context limit, then restart the backend. The
input frontend refreshes the capacity from the file size and appends the next
prompt at `end_offset`. If recovering after a backend crash, clear the stale
owner and set status to ready while the backend is stopped. All coordinator
edits must happen while the backend is stopped.

For a clean shutdown, stop submitting new prompts and run:

```bash
./build/qwen2.5/qwen_shutdown --session-id "$SESSION_ID"
```

The backend finishes any in-flight prompt, synchronously flushes its active
`history.tokens` and `context.meta` mappings with `msync(MS_SYNC)`, then signals
the output frontend through the session's `output.sock` to flush and exit.
The command waits for both socket files to be removed. Most backends use a uniquely named `/tmp/moirae-kv-<session-id>-*` file (under
`$MOIRAE_TMP` instead, when it is set); the file is discarded on clean exit
and rebuilt from history on restart. Qwen3.5/3.8 and Muse keep their cache in
the session directory with a checkpoint instead; their KIVI profiles keep the
packed checkpoint there and the live cache in an unnamed file under
`$MOIRAE_TMP`.
An abrupt crash or forced termination may leave the temporary file and socket
files behind: after confirming the corresponding processes have stopped, remove
those stale files before restarting. Unix socket paths have a platform length
limit; on macOS, a long `HOME` path may prevent session socket creation.

Specify the session ID in hexadecimal to append to the same history:

```bash
./build/qwen2.5/qwen_input_frontend \
    --session-id 00000000000003E9 \
    --prompt "Explain quantum computing in three sentences."
```

The default session ID is `00000000000003E9` (decimal 1001).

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
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
    --input models/qwen2.5-32b/tokenizer.json \
    --output ~/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin \
    --control-tokens-output engines/qwen2.5/frontend/qwen_tokens.c

```

The vocabulary file also carries the tokenizer's splitting rules and merge
table (format version 2), so the input frontend reproduces the reference
Hugging Face tokenization. Vocabulary files written by earlier versions are
rejected with a message asking for regeneration; rerun the command above for
each model. Always pass `--control-tokens-output` for the model being
converted, since the default path is the Qwen source file. Strings that look
like control tokens (for example `<think>` or `<|im_end|>`) are deliberately
tokenized as plain text when they appear in user input.

`make test_bpe_tokenizer` compares the C tokenizer with the reference
`tokenizers` library on every `~/.moirae/models/*/tokenizer.json`; pass other
files with `python3 tests/test_bpe_tokenizer.py --tokenizer <path>`. Splitting
uses the Unicode tables of the Python that ran the converter.

### 3. Run the Qwen Inference Pipeline

Create a session ID as above, then set `SESSION_ID` to that printed value in each
of three terminal instances:

```bash
# Terminal 1: Launch the FP16 Qwen inference backend
./build/qwen2.5/32b/fp16/qwen_backend --session-id "$SESSION_ID"

# Terminal 2: Launch Qwen Output Frontend Process
./build/qwen2.5/qwen_output_frontend --session-id "$SESSION_ID"

# Terminal 3: Launch Qwen Input Frontend Process & Send Prompt
./build/qwen2.5/qwen_input_frontend --session-id "$SESSION_ID" \
    --prompt "Explain quantum computing in three sentences."

```

### Transport protocol

The frontends of every model frame prompts and replies with ASCII control
characters, so a program can drive a session through pipes;
[PROTOCOL.md](../ananke/docs/PROTOCOL.md) is the specification. In short:

- **Prompts.** `--prompt "<text>"`, or without it `STX text ETX` on standard
  input: one message, or several after a leading SOH until EOT. Each prompt
  is answered with ACK (submitted), NAK (the session history is in use, try
  again) or CAN (rejected) on standard output.
- **Replies.** The output frontend writes STX, the text, then ETX (the model
  ended the reply), ETB (it was cut off) or CAN (the backend failed). The
  end-of-sequence token is not printed. Other control tokens the model
  generates, such as `<think>`, are written as GS name SUB. For a developer
  reading a reply in a terminal they are coloured text instead (`--color`
  forces it, `--no-color` prevents it); programs, the gateways included, always
  use `--no-color` and the GS form.
- **Progress.** Before STX the frontend can send `SO current/total SUB`
  (history replay) or `SI current/total SUB` (prompt prefill). Counts are
  token-equivalents of completed work, updated about once per second at
  GPU completion boundaries. They are neither generated text nor durable
  checkpoint offsets. The gateway can recognize a fresh prompt containing
  an earlier conversation as replay. Increasing counts keep the gateway's
  10-second inactivity timer alive even on a long wait for the first token.
- **Text.** `RS text SUB` is UTF-8 text; bytes that are not text are
  `US \xXX SUB`. `--raw` on the input frontend sends the whole prompt without
  the chat template and allows `GS name SUB` and `US digits SUB`. The output
  frontend's `--stream` brackets replies with SOH ... EOT.

```bash
printf '\x01\x02Hello\x03\x04' | ./build/qwen2.5/qwen_input_frontend --session-id "$SESSION_ID"
```

## DeepSeek-R1-Distill-Qwen-32B (FP16, Q8_0, Q4_K_M; 131K context)

Moirae supports the Hugging Face BF16 Safetensors release through a dedicated
DeepSeek frontend, C backend, and Metal kernels. It uses the model's Qwen2 dimensions and
its `1e-5` RMSNorm epsilon, but has a separate session model ID and
conversation template. A 131,072-token context creates a 32 GiB FP16 KV
cache. FP16, Q8_0, and Q4_K_M use dedicated backend binaries and AOT
directories.

Install the export dependencies, build the DeepSeek targets, then convert the
downloaded checkpoint:

```bash
python3 -m pip install -r ../ananke/tools/qwen_export/requirements.txt
make deepseek_all
make deepseek_backend_q8_0
make deepseek_backend_q4_k_m

python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
    --input ~/.moirae/models/deepseek-r1-distill-qwen-32b/tokenizer.json \
    --output ~/.moirae/bin/deepseek-r1-distill-qwen-32b/qwen_vocab_aot.bin \
    --control-tokens-output engines/deepseek-r1-distill-qwen-32b/frontend/deepseek_tokens.c

python3 ../ananke/tools/qwen_export/convert_deepseek_safetensors_aot.py \
    --input-dir ~/.moirae/models/deepseek-r1-distill-qwen-32b \
    --output ~/.moirae/bin/deepseek-r1-distill-qwen-32b/fp16/qwen_weights_aot.bin
```

The vocabulary command regenerates the committed DeepSeek control-token source;
rebuild `make deepseek_all` if it changes. Create and run a DeepSeek session:

```bash
SESSION_ID=$(./build/deepseek-r1-distill-qwen-32b/deepseek_session_create)

./build/deepseek-r1-distill-qwen-32b/fp16/deepseek_backend --session-id "$SESSION_ID"
./build/deepseek-r1-distill-qwen-32b/deepseek_output_frontend --session-id "$SESSION_ID"
./build/deepseek-r1-distill-qwen-32b/deepseek_input_frontend --session-id "$SESSION_ID" \
    --prompt "Explain the relationship between recursion and induction."
```

For trusted GGUF Q8_0 or Q4_K_M weights, convert the selected file into its
matching AOT directory and launch the matching backend:

```bash
python3 ../ananke/tools/qwen_export/convert_weights_aot.py \
    --inputs ~/.moirae/models/deepseek-r1-distill-qwen-32b/gguf-q8_0/DeepSeek-R1-Distill-Qwen-32B-Q8_0.gguf \
    --output ~/.moirae/bin/deepseek-r1-distill-qwen-32b/q8_0/qwen_weights_aot.bin

./build/deepseek-r1-distill-qwen-32b/q8_0/deepseek_backend --session-id "$SESSION_ID"
# Or: build/deepseek-r1-distill-qwen-32b/q4_k_m/deepseek_backend
```

The FP16 backend can be checked end to end against the original checkpoint.
Capture Hugging Face greedy oracles, then run the real frontends and backend
against all of them:

```bash
python3 ../ananke/tools/qwen_export/capture_hf_oracle.py --engine deepseek-r1 \
    --model-dir ~/.moirae/models/deepseek-r1-distill-qwen-32b \
    --output ~/.moirae/bin/deepseek-r1-distill-qwen-32b/oracles/hello.npz \
    --prompt 'Hello' --max-new-tokens 24
make test_deepseek_oracle
```

The same script and `make test_qwen_oracle` cover Qwen 2.5 (`--engine qwen`,
oracles under `~/.moirae/bin/qwen2.5/32b/oracles`). The Qwen FP16 weights
should be converted from the original Safetensors checkpoint, not from GGUF:

```bash
python3 ../ananke/tools/qwen_export/convert_deepseek_safetensors_aot.py --rms-norm-eps 1e-6 \
    --input-dir ~/.moirae/models/qwen2.5-32b-instruct \
    --output ~/.moirae/bin/qwen2.5/32b/fp16/qwen_weights_aot.bin
```

The published Qwen 2.5 FP16 GGUF is not a plain conversion of that checkpoint.
Normalization gains and the projections after them are rescaled per channel,
and the result is not just a rescaling: run in double precision on the same
input, layers 0 and 1 produce updates that differ by 2-4% between the two
weight sets, against about 0.1% for rounding-sized noise. With GGUF-derived
FP16 weights the backend matched the reference on two of five oracle prompts
and diverged on the other three where the reference's top candidates were
within 0.4 logits; pass such a file with `--weights` to reproduce that. The
Q8_0 and Q4_K_M weights still come from the published GGUF files.
The capture stops if the model's chat
template renders differently from the Moirae frontend. Oracles are FP16:
`tests/test_greedy_oracle.py --precision q8_0` runs a quantized
backend against them, but quantized output is expected to diverge.

Set `MOIRAE_DEEPSEEK_WEIGHTS` to use an AOT weight file outside the default
location. Use `deepseek_session_status` and `deepseek_shutdown` for DeepSeek
sessions; Qwen session tools intentionally reject the DeepSeek model ID.

All Qwen and DeepSeek backends accept `--shutdown-on-eos` to exit after EOS,
or `--shutdown-on-complete` to exit after any completed generation. The latter
is useful for capped benchmark runs.

### Sampling

Sampling is chosen when a backend is built, not when it is started. Each
engine source defines its model's recommended settings with `#ifndef`, so a
plain `make` uses them:

| Model | `MOIRAE_TEMPERATURE` | `MOIRAE_TOP_P` | `MOIRAE_TOP_K` |
| --- | --- | --- | --- |
| Qwen 2.5 32B and 72B | 0.7 | 0.8 | 20 |
| DeepSeek-R1-Distill-Qwen-32B and -Llama-70B | 0.6 | 0.95 | off |
| DeepSeek-V2-Lite-Chat | 0.3 | off | off |
| Kanana-2 30B | 0.6 | 0.95 | 20 |
| Granite 4.2 8B and 30B | 1.0 | 0.95 | off |
| Qwen3.8-27B | 1.0 | 0.95 | 20 |
| Qwen3.5-27B | 0.6 | 0.95 | 20 |
| Devstral 2 123B | 0.15 | 1 (off) | 0 (off) |
| Granite 4.0 H Small | 0 (greedy; its model card recommends no settings) | off | off |
| Mamba-Codestral | 0 (greedy) | off | off |
| Zamba2 / Jamba | 0 (greedy through the Granite-H engine) | off | off |
| BitNet b1.58 2B | 0.6 | 0.9 | off |
| Falcon3 10B 1.58bit | 0 (greedy; it publishes no settings) | off | off |
| RWKV-7 | 0 (hard-coded greedy) | N/A | N/A |

Override any sampler-based value through `make`; the rest keep their defaults.
RWKV-7 remains hard-coded greedy:

```sh
make kanana_all SAMPLING="-DMOIRAE_TEMPERATURE=0.8 -DMOIRAE_SEED=7"
make kanana_all SAMPLING=-DMOIRAE_TEMPERATURE=0     # greedy
```

Temperature is applied first, then top-k (0 is off), then top-p (1 is off; the
smallest set of most likely tokens whose probability reaches `p`). Temperature
0 is greedy decoding and ignores the other settings. `MOIRAE_SEED` has no
default: without it a new seed is chosen and printed at each start; with it,
the same prompt reproduces the same tokens. Changing `SAMPLING` rebuilds the
backends. Sampling runs on the CPU over the logits and costs under 1% of decode
speed.

The aggregate `test_all_oracles` target and the older per-model oracle targets
rebuild their dependencies greedy. The Qwen3.5/Qwen3.8 targets are exceptions:
run `make test_qwen3_5_oracle SAMPLING=-DMOIRAE_TEMPERATURE=0` or
`make test_qwen3_5_v35_oracle SAMPLING=-DMOIRAE_TEMPERATURE=0`. Rebuild without
that override afterwards to restore a sampling build. Benchmarks in
[PERFORMANCE.md](PERFORMANCE.md) were measured with greedy decoding.

`MOIRAE_REPETITION_PENALTY` (1 is off) is applied before temperature, as in
Hugging Face Transformers: the logit of every token already in the context,
prompt included, is divided by it if positive and multiplied by it otherwise.
Only the Qwen 32B, DeepSeek-R1 32B and dense (Granite 4.2, 70B, 72B) engines
implement it; the others ignore the setting. Qwen 2.5 32B and 72B default to
their recommended 1.05 and the rest to 1. It applies only when sampling, so
greedy builds still match the reference oracles. Its effect on output quality
has not been measured.

Kanana's model card advises against greedy decoding because it can loop.

## DeepSeek-V2-Lite-Chat (FP16, Q8_0, Q4_K_M; 131K)

The DeepSeek-V2-Lite target is separate from the Qwen and DeepSeek-R1 engines:
it validates the `DeepseekV2ForCausalLM` contract, has the V2 conversation
template (`<BOS>User: …\n\nAssistant:`), and compiles MLA/MoE-specific Metal
kernels. Convert the selected BF16 checkpoint to FP16 AOT:

```bash
python3 -m pip install -r ../ananke/tools/deepseek_v2_export/requirements.txt
python3 ../ananke/tools/deepseek_v2_export/convert_safetensors_aot.py \
  --input-dir ~/.moirae/models/deepseek-v2-lite-chat \
  --output ~/.moirae/bin/deepseek-v2-lite-chat/fp16/deepseek_v2_weights_aot.bin
# Keep V2 controls in its dedicated source instead of overwriting Qwen controls.
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/deepseek-v2-lite-chat/tokenizer.json \
  --output ~/.moirae/bin/deepseek-v2-lite-chat/fp16/qwen_vocab_aot.bin \
  --control-tokens-output engines/deepseek-v2-lite-chat/frontend/deepseek_v2_tokens.c
make deepseek_v2_all test_deepseek_v2_contract
./build/deepseek-v2-lite-chat/deepseek_v2_contract \
  ~/.moirae/bin/deepseek-v2-lite-chat/fp16/deepseek_v2_weights_aot.bin
```

Correctness is checked end to end against Hugging Face greedy decoding. Capture
one oracle per prompt, then run the real frontends and backend against all of
them:

```bash
python3 ../ananke/tools/deepseek_v2_export/capture_hf_oracle.py \
  --model-dir ~/.moirae/models/deepseek-v2-lite-chat \
  --output ~/.moirae/bin/deepseek-v2-lite-chat/oracles/hello.npz \
  --prompt 'Hello' --max-new-tokens 16
make test_deepseek_v2_oracle
```

Prompts are prefilled in chunks of up to 512 tokens with the Metal 4 tensor
GEMM when the device supports it; otherwise, and whenever a tensor dump is
requested, the backend runs one forward pass per prompt token. Set
`MOIRAE_DEEPSEEK_V2_DISABLE_BATCHED_PREFILL=1` to force the per-token path,
`MOIRAE_DEEPSEEK_V2_PREFILL_CHUNK=<2..512>` to change the chunk size, or
`MOIRAE_DEEPSEEK_V2_DISABLE_METAL4=1` to load the non-Metal-4 kernel library.

The test compares prompt tokenization and every generated token ID. A mismatch
passes only as a near-tie, when the oracle's own top-two logit margin at that
step is below 0.25. `tests/test_deepseek_v2_yarn_reference.py` separately
checks the YaRN reference math against the checkpoint's own module.

The V2 cache is MLA compressed KV plus the RoPE key: 576 FP16 values per
layer/token. At 131,072 tokens it is exactly 4,076,863,488 bytes (3.80 GiB);
all cache offsets are `uint64_t`. The Metal library includes latent-cache
append, MLA reconstruction/causal attention, and FP32 softmax top-6 routing
without selected-probability normalization. The
converter rejects non-BF16 shards and every architecture/config/tensor-contract
mismatch before writing an AOT artifact.

## Kanana-2 30B (FP16, Q8_0, Q4_K_M; 32K)

`engines/kanana-2-30b-a3b` is a dedicated engine for
`kakaocorp/kanana-2-30b-a3b-instruct-2601`, a DeepSeek-V3-style model: MLA
attention with the same per-head sizes as DeepSeek-V2-Lite, but 48 layers, 32
heads, 128 routed experts of width 768 (6 active, plus 2 shared), plain RoPE
with base 1,000,000, and sigmoid routing in which a per-expert bias affects
only which experts are chosen and the chosen scores are normalized and
multiplied by 2.448. The chat format is ChatML without a default system
message. The weights are under Kakao's Kanana License, not an open-source
licence; read it before redistributing or deploying.

```bash
python3 -m pip install -r ../ananke/tools/kanana_export/requirements.txt
python3 ../ananke/tools/kanana_export/convert_safetensors_aot.py \
  --input-dir ~/.moirae/models/kanana-2-30b-a3b-instruct \
  --output ~/.moirae/bin/kanana-2-30b-a3b/fp16/kanana_weights_aot.bin
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/kanana-2-30b-a3b-instruct/tokenizer.json \
  --output ~/.moirae/bin/kanana-2-30b-a3b/fp16/qwen_vocab_aot.bin \
  --control-tokens-output engines/kanana-2-30b-a3b/frontend/kanana_tokens.c
make kanana_all test_kanana_contract

SESSION_ID=$(./build/kanana-2-30b-a3b/kanana_session_create)
./build/kanana-2-30b-a3b/kanana_output_frontend --session-id "$SESSION_ID" &
./build/kanana-2-30b-a3b/fp16/kanana_backend --session-id "$SESSION_ID" &
./build/kanana-2-30b-a3b/kanana_input_frontend --session-id "$SESSION_ID" --prompt "안녕하세요"
```

The converter checks 34 config fields and all 18,625 tensors before writing
the 61 GB AOT file. The latent KV cache is 576 FP16 values per layer and token,
1.69 GiB at the 32,768-token context. Set `MOIRAE_KANANA_WEIGHTS` to use a
weight file elsewhere; `MOIRAE_KANANA_DISABLE_BATCHED_PREFILL`,
`MOIRAE_KANANA_PREFILL_CHUNK` and `MOIRAE_KANANA_DISABLE_METAL4` behave as their
DeepSeek-V2 counterparts do.

Correctness is checked against Hugging Face greedy decoding:

```bash
python3 ../ananke/tools/kanana_export/capture_hf_oracle.py \
  --model-dir ~/.moirae/models/kanana-2-30b-a3b-instruct \
  --output ~/.moirae/bin/kanana-2-30b-a3b/oracles/hello.npz \
  --prompt 'Hello' --max-new-tokens 24
make test_kanana_oracle
```

The capture uses the reference's plain ("eager") attention, because its default
attention path fails on this model with Transformers 4.57.6. The model card
advises against greedy decoding; see [Sampling](#sampling) for its recommended
settings.

## Granite 4.2 8B and 30B (FP16, Q8_0, Q4_K_M; 131K)

`engines/granite-4.2` is a dedicated engine for `ibm-granite/granite-4.2-8b`
and `ibm-granite/granite-4.2-30b` (Apache 2.0), dense transformers close to
Qwen 2.5: hidden size 4096, 32 query heads sharing 8 key/value heads and a
100,352-token vocabulary. They differ from Qwen in having no attention biases
and in scaling attention scores by 1/128 (the checkpoint's
`attention_multiplier`) instead of 1/sqrt(128). The engine is a copy of the
DeepSeek-R1 FP16 engine; the per-size dimensions are in
`include/granite_config.h` and one binary is built per size:

| Size | Layers | MLP width | RoPE base | AOT weights |
| --- | ---: | ---: | ---: | ---: |
| 8B | 40 | 12,800 | 10,000,000 | 17.6 GB |
| 30B | 64 | 32,768 | 50,000,000 | 58.6 GB |

The 30B model card gives a RoPE base of 10,000,000, but its `config.json` says
50,000,000. The engine uses the configuration value: with it the engine agrees
with the reference on all five oracle prompts, and with the card's value it
does not.

```bash
python3 ../ananke/tools/granite_export/convert_safetensors_aot.py --size 8b \
  --input-dir ~/.moirae/models/granite-4.2-8b \
  --output ~/.moirae/bin/granite-4.2/8b/fp16/qwen_weights_aot.bin
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/granite-4.2-8b/tokenizer.json \
  --output ~/.moirae/bin/granite-4.2/8b/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.2/frontend/granite_tokens.c
make granite_8b_all

SESSION_ID=$(./build/granite-4.2/8b/granite_session_create)
./build/granite-4.2/8b/granite_output_frontend --session-id "$SESSION_ID" &
./build/granite-4.2/8b/fp16/granite_backend --session-id "$SESSION_ID" &
./build/granite-4.2/8b/granite_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

For the 30B, replace `8b` with `30b` throughout; both sizes ship the same
tokenizer, so the vocabulary file and control-token source are identical.
`make granite_all` builds both ordinary sizes and both 30B Extended Q4 profiles.
The converter checks the configuration
and every tensor before writing. Set `MOIRAE_GRANITE_WEIGHTS` to use a weight
file elsewhere.

The prompt follows the model's chat template: an empty system block, the user
turn, then an assistant turn that opens a `<think>` block, so the model reasons
before it answers. Build with `GRANITE_THINKING=0` (for example
`make granite_8b_all GRANITE_THINKING=0`) to have it answer directly; that
prompt matches the template's `enable_thinking=False` rendering token for
token, but its output has not been oracle-tested. The template's low-effort
mode, tools, and its removal of earlier turns' reasoning from the history are
not implemented.

Correctness is checked against Hugging Face greedy decoding in thinking mode:

```bash
python3 ../ananke/tools/qwen_export/capture_hf_oracle.py --engine granite \
  --model-dir ~/.moirae/models/granite-4.2-8b \
  --output ~/.moirae/bin/granite-4.2/8b/oracles/hello.npz \
  --prompt 'Hello' --max-new-tokens 24
make test_granite_8b_oracle    # or test_granite_30b_oracle
```

IBM asks for temperature 1.0 and top-p 0.95 in every mode, which are this
engine's [sampling](#sampling) defaults. The steps above make FP16;
see [Q8_0 weights](#q8_0-weights) and [Q4_K_M weights](#q4_k_m-weights) for the others.

### Granite 4.2 8B TransMLA (experimental, 50% K/V cache)

All three improved CARE-E builds keep the **model weights in FP16**. The cache
format determines how many key and value coordinates fit beside the 128
FP16 RoPE coordinates. Each row takes 2,048 bytes instead of 4,096: 10 GiB
at 131,072 tokens across 40 layers instead of 20 GiB. This is the cache
mapping, not total memory or a claim of 131K retrieval quality.

| Build | Latents per layer/token | RoPE | Cache bytes |
| --- | ---: | ---: | ---: |
| `granite_8b_transmla_fp16` | 896 FP16 | 128 FP16 | 1,792 + 256 |
| `granite_8b_transmla_int8_fp16` | 1,792 INT8 | 128 FP16 | 1,792 + 256 |
| `granite_8b_transmla_int4_fp16` | 1,792 INT4 + 448 FP16 scales | 128 FP16 | 896 + 896 + 256 |

`--improved-care-e` selects K/V ranks by marginal spectral energy and projects
the original weights onto the calibrated bases without fine-tuning. For INT8,
each latent channel's calibration peak sets its scale. The converter folds
the scale into the two projections; the cache stores signed bytes rounded
and clipped to [-127, 127], with no per-token scales. The INT8 build requires
its own export, not an FP16-cache AOT or Q8_0 model weights.

The INT4 build **reuses the INT8 profile's normalized FP16 AOT and
vocabulary**. It quantizes the projection output directly, not already
rounded INT8 codes. Each group of four consecutive latent coordinates
stores four signed nibbles and one FP16 scale. Grouping the combined K/V
row avoids padding when a group straddles an odd K rank. This spends the
saved bytes on finer scale granularity, not a smaller cache than INT8.

From `moirae`, use a local Granite 8B checkpoint, the ordinary vocabulary,
the [export dependencies](../ananke/tools/granite_export/requirements-transmla.txt)
and a representative UTF-8 corpus with at least 16 chunks of 256 tokens:

```bash
python3 ../ananke/tools/granite_export/convert_transmla_safetensors_aot.py \
  --input-dir ~/.moirae/models/granite-4.2-8b \
  --calibration-file calibration.txt \
  --improved-care-e int8 --stats granite-8b-care-e-int8.json \
  --output ~/.moirae/bin/granite-4.2/8b-transmla-int8/fp16/qwen_weights_aot.bin
cp ~/.moirae/bin/granite-4.2/8b/qwen_vocab_aot.bin \
  ~/.moirae/bin/granite-4.2/8b-transmla-int8/
make granite_8b_transmla_int8_fp16 granite_8b_transmla_int4_fp16
make test_granite_8b_transmla_int8_contract test_granite_8b_transmla_int8_kernels
make test_granite_8b_transmla_int4_contract test_granite_8b_transmla_int4_kernels
```

For the FP16-cache control use `--improved-care-e fp16` with the
`8b-transmla` directory and `granite_8b_transmla_fp16`. The original
ridge-fit CARE-U and CARE-E exports remain available by omitting
`--improved-care-e` and optionally adding `--care-adaptive-ranks`.

All three use 64-token Metal 4 prefill and a temporary cache. The INT8 and
INT4 variants are standalone experiments, not gateway defaults. All three
retrieved the code at 8K and 32K, but none reproduced a full greedy
continuation. See [measurements and commands](PERFORMANCE.md#granite-42-8b-transmla-experimental-50-kv-cache).

### Granite 4.2 30B Extended (512K managed context)

`granite-4.2-30b-512k-q4_k_m` uses the same 30B checkpoint, tokenizer,
vocabulary and AOT weights as the ordinary 30B profile. It has a 512K session
history and compaction budget, but a managed conversation is compacted at
262,144 tokens. This FP16-cache backend enforces a 278,528-token active ceiling so a live
summary and one last reply have room before the model session is replaced.
Its split K and V mappings are 34 GiB each; direct sessions that do not use the
managed compaction configuration cannot claim a full 512K active prompt.

Build the Q4 profile and install the streamed 30B assets with:

```bash
make -C moirae moirae_quantize
~/.moirai/bin/ananke-aot-install granite-4.2-30b-512k-q4_k_m \
  --precision q4_k_m --accept-license apache-2.0 --prefix ~/.moirae
make -C moirae granite_30b_512k_q4_k_m
make -C moirae install
```

`moirai --discover` gives the installed profile this compaction configuration
automatically when the shared 30B tokenizer and vocabulary are present. The
engine's K/V cache is split into separate 34 GiB Metal buffers, so neither
buffer reaches the device's single-buffer limit. `make
test_granite_30b_512k_oracle` compares the extended Q4 output token for token
with the ordinary 30B Q4 build on every installed Granite oracle.

#### KIVI-8 G128 (optional compressed cache)

Select `granite-4.2-30b-512k-kivi8-g128-q4_k_m` for **524,288 active tokens**
(prompt and generation together). The K/V mapping is **66.03125 GiB**,
versus 128 GiB for FP16 at the same length. No conversion, calibration or fine-tuning
is needed if the 30B Q4_K_M assets are already installed. The backend and
frontends live under `granite-4.2/30b-512k-kivi8-g128`, not the shared
`granite-4.2/30b` asset directory.

Moirai discovery keeps the managed compaction threshold at **262,144 tokens**
(50%). At a safe turn or tool boundary, Moirai asks the live session to
summarize from its in-memory K/V and preserves the canonical history. The
threshold is not a second engine limit: standalone sessions can use the
full window, and the backend does not truncate an in-progress reply at 50%.

After RoPE, each key channel is quantized across 128 consecutive positions.
Each value is quantized across the 128 channels of one head at one position.
Both store unsigned bytes with an FP16 step and minimum. Unfinished key
groups and the most recent 128 values stay in FP16. Decode reads compressed
history directly and includes the current token before evicting any value.
Quantization is lossy and can change replies.

Prefill expands prior history one layer at a time. New tokens in the same
prompt attend to each other in FP16, including across chunk boundaries.
The backend reserves 2 GiB for one layer of K/V and 8 GiB for multi-chunk
activations in addition to the cache and ordinary engine buffers. The
dashboard estimates 95.5 GiB including weights. This is more total memory
than the smaller active window of the FP16-cache profile.

```bash
make -C moirae granite_30b_512k_kivi8_g128_q4_k_m
make -C moirae test_granite_kivi          # Metal vs CPU; no model assets needed
make -C moirae test_granite_kivi_oracle   # greedy vs Extended using installed 30B oracles
```

The oracle target builds both backends greedy. Rebuild the sampled targets
before installing or [measuring decode bandwidth](PERFORMANCE.md#granite-42-30b-extended-kivi-8-g128).

#### Suspending at the prefill boundary

Both 30B Extended backends support an opt-in, one-shot checkpoint. This
is for separating prefill from decode, not an automatic delay between
prompts. The ordinary launch and the gateway's turn/idle policies are unchanged.

1. Start `granite_output_frontend` and `q4_k_m/granite_backend` for the
   same `--session-id` as usual, adding `--suspend-after-prefill` to the
   backend. Submit the prompt **once**. After prefill the backend saves the
   pending first token, sampler position, generation cap and live K/V
   prefixes, then both processes exit without emitting a reply.
2. After the desired idle period, start the output frontend again. Run
   the same backend with `--session-id ID --resume-prefill` instead. It
   restores the saved state and starts decoding without another submission.
   Add `--shutdown-on-complete` to exit after this reply.

The backend writes a compact `<session>/attention.kv` atomically, not the
entire sparse mapping. It includes the FP16 residual rings for KIVI.
Restore checks the session, history, model, precision, local weights file
identity, sampler configuration and snapshot digest. A missing, stale or
damaged checkpoint fails explicitly rather than replaying a prompt or
silently changing the continuation. Successful replay-free generation
consumes the checkpoint. While stopped, the file counts against the
normal `MOIRAE_KV_CACHE_LIMIT_BYTES` eviction policy.

Separately, a clean shutdown after a completed reply writes `GRNTUR02` to
the same path. This completed-turn checkpoint has no pending token or
generation cap: the next ordinary backend start restores its K/V prefix and
sampler state, then reads only the newly appended prompt. Its digest binds the
model, build, weights, history and sampler configuration without binding the
engine session ID. Moirai's `maintenance fork` can therefore APFS-clone it to
a new session ID, rewrite only `context.meta`, and resume each branch from the
same state. A stale or damaged completed-turn checkpoint falls back to replay;
the `GRNPFL01` one-shot prefill checkpoint never qualifies as a fork point.
The active capacity is part of the checkpoint identity. Resume any pending
278,528-slot KIVI checkpoint with the old build before upgrading to 512K.

`make -C moirae test_granite_checkpoint` compares uninterrupted and restarted
sampled replies in isolated sessions using the installed Q4_K_M assets,
then checks for stale, corrupted and already-consumed checkpoints. The
target builds with seed 21; rebuild with the default sampler before installing.

## DeepSeek-R1-Distill-Llama-70B (Q4_K_M, 131K)

`deepseek-ai/DeepSeek-R1-Distill-Llama-70B` (MIT) runs on the Granite 4.2
engine, which is a generic dense grouped-query-attention transformer whose
dimensions come from `include/granite_config.h`. The model has 80 layers,
hidden size 8192, 64 query heads sharing 8 key/value heads, MLP width 28,672
and a 128,256-token Llama 3 vocabulary. It adds one thing the engine did not
have: Llama 3.1 RoPE scaling (`rope_type: llama3`), which stretches the
long-wavelength rotation frequencies by 8. The kernels' frequencies agree
with Transformers' to 5e-7.

Its FP16 weights are 141 GB, more than this machine's memory, so FP16 is only
an intermediate file for the quantizer:

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/deepseek-r1-distill-llama-70b/tokenizer.json \
  --output ~/.moirae/bin/deepseek-r1-distill-llama-70b/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.2/frontend/r1_llama_tokens.c
python3 ../ananke/tools/granite_export/convert_large_aot.py --model r1-llama-70b \
  --input-dir ~/.moirae/models/deepseek-r1-distill-llama-70b \
  --output ~/.moirae/bin/deepseek-r1-distill-llama-70b/fp16/qwen_weights_aot.bin
make moirae_quantize r1_llama_70b_all
./build/moirae_quantize \
  --input ~/.moirae/bin/deepseek-r1-distill-llama-70b/fp16/qwen_weights_aot.bin \
  --output ~/.moirae/bin/deepseek-r1-distill-llama-70b/q4_k_m/qwen_weights_aot.bin

B=build/deepseek-r1-distill-llama-70b
SESSION_ID=$($B/r1_llama_session_create)
$B/r1_llama_output_frontend --session-id "$SESSION_ID" &
$B/q4_k_m/r1_llama_backend --session-id "$SESSION_ID" &
$B/r1_llama_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

Conversion takes about two minutes and quantization three; the Q4_K_M file is
42.5 GB and the FP16 file can be deleted afterwards. The prompt is the R1
layout (`<｜begin▁of▁sentence｜><｜User｜>…<｜Assistant｜><think>\n`), generation
stops at token 128001 or 128009, and the sampling defaults are DeepSeek's
temperature 0.6 and top-p 0.95.

The KV cache for the full 131,072-token context is reserved up front and is
40 GB. With the 75 GB Q8_0 weights (`--precision q8_0` in the converter) that
is more than the GPU will bind, and the backend exits with an
insufficient-memory error; Q8_0 needs a smaller context, for example
`make -B r1_llama_70b_all R1_LLAMA_70B_CONTEXT=16384` (`-B` because the build
does not track that variable).

Checked against Hugging Face FP16 greedy decoding, captured with half of the
layers read from disk on every pass (`--engine r1-llama --resident-layers 40`,
about 23 seconds per token), on three short prompts of 16 to 24 new tokens:

- Q8_0 (16K context): two prompts match in full; the third matches 19 tokens
  and then differs where the reference's top two logits are 0.125 apart.
- Q4_K_M: 9, 5 and 19 tokens match, each then differing at a near-tie
  (margins 0.047, 0.000 and 0.125).

That is all the reference evidence there is: no long prompt, no FP16 run of
the engine, and batched prefill beyond 41 tokens is unverified for this model
(the same code is verified on Granite 4.2). `make test_bpe_tokenizer` covers
the tokenizer.

## Qwen 2.5 72B (Q4_K_M and Q8_0, 32K)

`Qwen/Qwen2.5-72B-Instruct` (Qwen licence, not Apache 2.0) runs on the same
engine: 80 layers, hidden size 8192, 64 query heads sharing 8 key/value
heads, with q/k/v biases. It uses the Qwen 32B tokenizer, chat template and
sampling defaults (0.7, top-p 0.8, top-k 20, repetition penalty 1.05).

Its MLP width, 29,568, is 115.5 K-quant blocks of 256 values, and the K-quant
kernels need whole blocks per matrix row. The converter therefore pads the
MLP to 29,696 with 128 zero neurons (zero rows in the gate and up
projections, zero columns in the down projection), which leaves the model's
output unchanged, and the engine is built for that width.

```bash
mkdir -p ~/.moirae/bin/qwen2.5/72b
cp ~/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin ~/.moirae/bin/qwen2.5/72b/
python3 ../ananke/tools/granite_export/convert_large_aot.py --model qwen-72b \
  --input-dir ~/.moirae/models/qwen2.5-72b-instruct \
  --output ~/.moirae/bin/qwen2.5/72b/fp16/qwen_weights_aot.bin
make moirae_quantize qwen_72b_all
./build/moirae_quantize \
  --input ~/.moirae/bin/qwen2.5/72b/fp16/qwen_weights_aot.bin \
  --output ~/.moirae/bin/qwen2.5/72b/q4_k_m/qwen_weights_aot.bin

B=build/qwen2.5/72b
SESSION_ID=$($B/qwen72_session_create)
$B/qwen72_output_frontend --session-id "$SESSION_ID" &
$B/q4_k_m/qwen72_backend --session-id "$SESSION_ID" &
$B/qwen72_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

The FP16 file (146 GB) is only the quantizer's input. Q4_K_M is 44.0 GB.
Q8_0 (`--precision q8_0`, 77.5 GB) also runs here, because the 32K context's
KV cache is 10.7 GB.

Checked against Hugging Face FP16 greedy decoding (`--engine qwen
--resident-layers 40`) on three short prompts: Q8_0 matches all three in
full (9 tokens through EOS, 24 and 24); Q4_K_M matches two in full and 23 of
24 tokens on the third, where the reference's margin is 0.25. As for the
70B, there is no long-prompt reference and no FP16 run of the engine.

## Devstral 2 123B (Q4_K_M, 64K)

`mistralai/Devstral-2-123B-Instruct-2512` (Mistral's "Modified MIT" licence, which withholds the
rights from companies with over $20 million in monthly revenue) runs on the same dense engine: 88 layers, hidden size 12,288, 96 query heads sharing 8
key/value heads, MLP width 28,672 and a 131,072-token Tekken vocabulary. It needs two things the
engine did not have:

- **YaRN RoPE** (factor 64, original context 4,096, beta 4 and 1): pairs 23 and below keep their
  frequency, pairs 31 and above are divided by 64, those between are blended, and cos and sin are
  multiplied by 0.1 ln 64 + 1 = 1.4159. The frequencies agree with Transformers'
  `Ministral3RotaryEmbedding` to 1e-7.
- **FP8 weights.** The checkpoint stores `F8_E4M3` matrices with one BF16 `weight_scale_inv` each
  (despite the name it multiplies: weight = FP8 value × scale). The converter dequantizes with it.

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/devstral-2-123b-instruct-2512/tokenizer.json \
  --output ~/.moirae/bin/devstral-2-123b-instruct-2512/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.2/frontend/devstral_tokens.c
python3 ../ananke/tools/granite_export/convert_large_aot.py --model devstral-123b \
  --input-dir ~/.moirae/models/devstral-2-123b-instruct-2512 \
  --output ~/.moirae/bin/devstral-2-123b-instruct-2512/fp16/qwen_weights_aot.bin
make moirae_quantize devstral_123b_all
./build/moirae_quantize \
  --input ~/.moirae/bin/devstral-2-123b-instruct-2512/fp16/qwen_weights_aot.bin \
  --output ~/.moirae/bin/devstral-2-123b-instruct-2512/q4_k_m/qwen_weights_aot.bin
```

Download the Hugging Face `model-*.safetensors` files (about 125 GB; the `consolidated-*` copy is not
needed). Conversion takes about four minutes and needs 250 GB of disk for the FP16 intermediate, which
can be deleted after quantizing (about six minutes). The Q4_K_M file is 74.9 GB (71.4 GiB mapped).

The KV cache is reserved up front and costs 0.34 MiB per token, so the context is a build option:
the default `DEVSTRAL_123B_CONTEXT=65536` reserves 22 GB, for 94.6 GiB in all on a 128 GB Mac. The
full 262,144 tokens would need 88 GB of KV cache and does not fit; use
`make -B devstral_123b_all DEVSTRAL_123B_CONTEXT=...` to change it.

The prompt is `<s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST]user[/INST]` with the chat template's long
default system prompt (a coding-agent prompt) unless a system message replaces it. Generation stops
at `</s>` (2), and the sampling default is the model's temperature 0.15.

Checked against Hugging Face with the FP8 weights dequantized (`--engine devstral`, 20 of 88 layers on
the GPU and the rest read from disk, about two minutes per token): the 408 prompt tokens and the
first three generated tokens match. That is all the reference evidence there is: three tokens, one
prompt, and no long-context reference. The tokenizer (`make test_bpe_tokenizer`, 8,622 texts) and the
chat template (against the model's own Jinja template) are checked separately.

## Qwen3.8-27B (FP16, Q4_K_M; 16K to 256K, or 512K with YaRN; pictures and videos)

`Qwen/Qwen3.8-27B` has the Qwen3.5 architecture, which the `qwen3.5` engine implements: 64 layers, hidden size 5,120,
three Gated DeltaNet layers (16 query/key heads and 48 value heads of 128, a 4-tap convolution) to every gated
full-attention layer (24 query and 4 key/value heads of 256, rotary on 64 of them with the three sections of the
multimodal rotary embedding 11, 11 and 10, theta 10^7, an output gate), MLP width 17,408 and a 248,320-token vocabulary.
Only 16 layers keep a KV cache, 64 KiB a token; the DeltaNet state is fixed, while the sparse attention cache grows
linearly with context length. The sizes are compile-time constants (`include/qwen3_5_config.h`) and the converter checks
a checkpoint against them.

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/qwen3.8-27b/tokenizer.json \
  --output ~/.moirae/bin/qwen3.8-27b/qwen_vocab_aot.bin \
  --control-tokens-output engines/qwen3.5/frontend/qwen3_5_tokens.c
python3 ../ananke/tools/qwen35_export/convert_safetensors_aot.py \
  --input-dir ~/.moirae/models/qwen3.8-27b \
  --output ~/.moirae/bin/qwen3.8-27b/fp16/qwen3_5_weights_aot.bin
python3 ../ananke/tools/qwen35_export/convert_vision_aot.py \
  --input-dir ~/.moirae/models/qwen3.8-27b \
  --output ~/.moirae/bin/qwen3.8-27b/qwen3_5_vision_aot.bin
make moirae_quantize qwen3_5_all
./build/moirae_quantize \
  --input ~/.moirae/bin/qwen3.8-27b/fp16/qwen3_5_weights_aot.bin \
  --output ~/.moirae/bin/qwen3.8-27b/q4_k_m/qwen3_5_weights_aot.bin
```

The separately named 512K profile is `qwen3_5_512k_q4_k_m`. It uses the same
checkpoint, Q4_K_M weights, vocabulary and vision tower, but compiles
`qwen3.8-27b-512k` with the official static YaRN factor 2, correction range
14–22, and attention multiplier 1.069314718:

```bash
make qwen3_5_512k_q4_k_m
```

Its full-attention KV cache is 32 GiB (64 KiB per token), with about 48 GiB
worst-case mapped weight/cache/buffer use in Q4_K_M. Qwen3.8's published note
warns that static YaRN remains active for short requests too, so the ordinary
256K non-YaRN profile remains the default.

The experimental `qwen3_5_512k_kivi8_g128_q4_k_m` target keeps the same
YaRN settings and 512K limit but compresses only the 16 full-attention
layers' K/V. It reserves 16.5078125 GiB including 8 MiB of FP16 tails,
48.4% less K/V than the ordinary 512K profile; DeltaNet state is unchanged.
Its binaries and session tools live under
`build/qwen3.8-27b-512k-kivi8-g128/q4_k_m/`, sharing ordinary Qwen3.8
weights, vocabulary and vision assets. Gateway discovery exposes
`qwen3.8-27b-512k-kivi8-g128-q4_k_m` after the FP16-cache profile, with
the same 262,144-token managed compaction threshold.
The initial 96-token M5 Max comparison at 8.7K and 34.8K matched token IDs
and early-fact recall but decoded 3.2% and 7.4% slower than FP16 K/V.
Subsequent KIVI-only tuning uses
[exact, cooled 32K runs](../KIVI-8BIT.md#cooled-32k-bandwidth-benchmark);
it is not a new paired FP16 comparison. Full-model 512K quality is not
validated. See [the KIVI guide](../KIVI-8BIT.md#qwen38-27b-yarn-512k)
for layout, measurements and reproducible commands.

The FP16 file is 53.8 GB, Q4_K_M 16.3 GB and the vision tower 0.9 GB. The language model, the vision tower and the
tokenizer are the three files the engine reads; the checkpoint's multi-token-prediction head (`mtp.*`) is not used.
Without downloading the 54 GB checkpoint first, `../ananke/build/ananke-aot-install qwen3.8-27b
--prefix ~/.moirae --precision fp16 --precision q4_k_m --accept-license apache-2.0
--quantizer build/moirae_quantize` streams and converts the same files with no Python process
(`~/.moirai/bin/ananke-aot-install` is the installed command)
(also from the dashboard's Models tab, which shows the license first).
**The context limit** is fixed when the engine is built, and each precision has its own. The Makefile's shell-native
calculation (kept in parity with the reference `tools/qwen_context.py`) picks
the largest of 16K, 32K, 64K, 128K and 256K tokens whose KV cache (64 KiB a token) fits 75% of this Mac's memory beside
that precision's weights and the engine's other buffers (about 0.75 GiB): on a 128 GB Mac both FP16 and Q4_K_M get 256K,
on a 64 GB Mac Q4_K_M gets 256K and FP16 16K (it does not fit at all), on a 32 GB Mac Q4_K_M gets 128K. The KV cache is
a sparse file, so a limit that a conversation does not reach costs nothing. Because the limit is compiled into the
backend, the session tools and the frontends alike, a precision's tools are built beside its backend
(`build/qwen3.8-27b/<precision>/qwen3_5_session_create`, `..._input_frontend` and the rest) and installed there; the
gateways use them in place of the shared set an older install has in `bin/qwen3.8-27b/`, which they still use for a
precision that has none of its own. The build log prints each limit. `make QWEN35_27B_CONTEXT=65536` sets one for every
precision and `QWEN35_27B_CONTEXT_fp16`, `_q8_0` or `_q4_k_m` one precision's (the tools are not rebuilt when only the
limit changes: remove them, or `make -B`). The model's own limit is 262,144: a 204,605-token prompt with a passphrase
placed early in it was answered correctly, after a prefill of 35 minutes at 99 tok/s (8.8 tok/s decoding), and an
91,335-token prompt through the gateway took 451 s at 203 tok/s. Sampling defaults are the model's
`generation_config.json` (temperature 1, top-p 0.95, top-k 20); generation stops at `<|im_end|>` (248046) or
`<|endoftext|>` (248044).

The 512K profile's binaries and per-precision session tools are under
`build/qwen3.8-27b-512k/q4_k_m/`; Moirai discovery points them at
`bin/qwen3.8-27b/q4_k_m/` for weights and at the same model directory for the
tokenizer and vision assets. Its managed conversation configuration has a
524,288-token canonical budget and a 262,144-token reserve, so completed
turns/tool continuations checkpoint at the next safe boundary once usage reaches
262,144 tokens.

**FP16-cache checkpoints of a Qwen3.8 session.** A restarted backend used to read the whole history again: 65 s for 22,000
tokens, about 8 minutes near 64K. Now it keeps what it would rebuild. The KV cache of the attention layers is
`<session>/attention.kv` (64 KiB a token, the file is sparse), and the state of the Gated DeltaNet layers (151 MB, however
long the conversation) is written to `<session>/mamba.state`, the file and header (`include/mamba_checkpoint.h`) that the
hybrid Mamba engines use. The backend writes a checkpoint after a reply once 8,192 tokens have passed since the last
one (`MOIRAE_HISTORY_CHECKPOINT_TOKENS` sets the number) and when it stops with at least 256 tokens beyond the last. It
writes the KV rows since the last checkpoint with write calls and `fsync` (the GPU wrote them: msync writes nothing for
pages that only the GPU touched, and the file stayed empty on disk), then the state, to a temporary file that it renames,
so a reader sees a whole checkpoint or the old one. A restarted backend that finds both resumes at the tokens they cover
and prefills only what followed: it checks that the state names this cache (the file's size is that of the build's
context limit), that the model, precision, weights and context limit are the same, and that the history it covers is
unchanged (a SHA-256 over it), and otherwise reads the history again as before. Measured on Qwen3.8-27B Q4_K_M: a
22,068-token conversation resumed in 2.2 s (60 tokens prefilled in 1.3 s) against 65.5 s for a restart without the
checkpoint, and a checkpoint of 22,068 tokens took 0.18 s to write; the history after a restart that was killed
before every turn equals that of one backend that served the whole conversation (`make test_qwen3_5_checkpoint`).

The KIVI profile instead appends sealed packed groups to `attention.kv`
(`Q35KV801`) and saves the mutable FP16 tails and partial V block with the
recurrent state in `mamba.state`. Both files are required for checkpoint
resume and copy-on-write forks. Their digest includes packed and recurrent
state; corruption falls back to replay. Switching between FP16 and KIVI
profiles cannot reuse the other format's engine checkpoint.
`make test_qwen3_5_kivi_checkpoint` checks cold resume, rollback and APFS
fork isolation with the installed Q4_K_M weights.

For a prompt a coordinator may reject after generation (currently client-owned
tool output), the Qwen and Muse input frontends also accept
`--rollback-checkpoint`. The backend copies the state needed to restore the
pre-prompt position: about 150 MB of Qwen recurrent state, cursor and sampler
state, or up to 78 MiB of Muse sliding-attention rings and sampler state.
Qwen and Muse KIVI also snapshot the global tails and partial packed V blocks
(up to another 10.0625 MiB and 2.05 MiB respectively) and the incremental checkpoint digest. The model's
`*_shutdown --session-id ID --rollback-to OFFSET` tool sends a rollback
datagram: the backend restores the in-process checkpoint, truncates generated
history to `OFFSET`, and stays active. Muse also rewrites a later persisted
checkpoint to the restored offset, so a restart can resume from the repaired
boundary. The coordinator then resends only that turn with its correction.
Prompts that add pictures or videos cannot use this shortcut; they take the
canonical replay fallback. The in-process copy is allocated only after the
coordinator requests a rollback checkpoint.

- **Limits.** A conversation with a picture or a video is not checkpointed (the walk that finds the rotary position of the
  next token needs the pictures); it is read again as before. Nothing is kept for a session whose context is full.
- **Disk.** The caches are a backup of what the session's token history can rebuild, so when they take more than
  `MOIRAE_KV_CACHE_LIMIT_BYTES` (32 GiB by default; 0 for no limit) of disk, at the start of a backend and after each
  checkpoint, the least recently used ones go first (the cache and the checkpoint, never the session; one that a running
  backend holds, or that is the session in use, stays), and that session is read again when it next runs
  (`include/kv_cache_limit.h`, `make test_kv_cache_limit`). The cache file is sparse: about 64 KiB a position on disk
  (1.3 GiB for 22,000 tokens) in a file that is 16 GiB long. The limit counts the blocks on disk, so a file that a file
  system allocated ahead of its writes would count as 16 GiB; the backend therefore gives back what lies beyond the
  positions of its checkpoint (`moirae_kv_release_tail`: a hole is punched in the unused tail of each of the 32 blocks) at
  each checkpoint and when it resumes, and says so (`Gave back N MiB of the cache file ...`).
- **Switch.** `MOIRAE_QWEN_CHECKPOINT=0` turns it off: the cache is then a temporary file that goes with the backend.

**Pictures and videos.** The input frontend reads a picture with ImageIO and a video with AVFoundation, resizes like the
Hugging Face processors do (Pillow's bicubic byte for byte), and the backend runs the vision tower on the patches; see
`FS name SUB` in [PROTOCOL.md](../ananke/docs/PROTOCOL.md). Prefill and decode speeds are in
[PERFORMANCE.md](PERFORMANCE.md) (Q4_K_M prefill is 470 to 600 tok/s, decoding 30 tok/s with a short context and 20 at
121K tokens for the first seconds; as the machine heats, a long reply is 15% slower after two minutes and more than
a third slower after half an hour).

**Checked against Hugging Face** (`make test_qwen3_5_oracle SAMPLING=-DMOIRAE_TEMPERATURE=0`, FP16, 32 generated tokens each): text prompts in
English, Korean and code, a picture, and a video all match token for token; the Q4_K_M build follows within the
quantization's usual drift. Tokenization matches the reference over 8,642 texts (`tests/test_bpe_tokenizer.py`).

**Compatibility notes.**

- The checkpoint's `config.json` says `output_gate_type: "swish"`, but Transformers computes the attention output
  gate as `sigmoid`, and so does the engine. The weights agree with that: the mean next-token loss on 1,274 tokens of
  text is 2.39 nats with the sigmoid gate and 13.7 with a swish gate.
- **Qwen3.5-27B runs on the same engine** (`make qwen3_5_v35_all` builds it into `build/qwen3.5-27b`, so that its
  vocabulary, vision weights and AOT weights are looked for under `~/.moirae/bin/qwen3.5-27b`). Its published
  `config.json` has the same dimensions as Qwen3.8's, and its checkpoint converts with the same converters to files of
  the same size. Against Hugging Face (`make test_qwen3_5_v35_oracle`, oracles in `~/.moirae/bin/qwen3.5-27b/oracles`),
  all seven cases (text in English, Korean and code, a picture and a video) match token for token in FP16, and in
  Q4_K_M (one near-tie); use `SAMPLING=-DMOIRAE_TEMPERATURE=0` with the
  oracle target to force greedy decoding. Its chat template differs from Qwen3.8's: no reasoning-effort line, and an earlier reply keeps
  its reasoning only after the last user message. The Qwen3.5 build's input frontend renders `--prompt` with its
  template (`QWEN35_27B_TEMPLATE=2`, the layout in `moirae_chat_templates.h`), which matches the oracles' prompts; the
  oracles are submitted as raw prompts all the same, and the gateways render the right template for each model
  (`qwen3.5-27b` in `../ananke/chat_templates.json`). Sampling defaults are its `generation_config.json` (temperature
  0.6, top-p 0.95, top-k 20).
- The other Qwen3.5 models are not built in. The smaller dense sizes (0.8B, 2B, 4B, 9B) need their own dimensions and
  vision towers, and the three mixture-of-experts models (35B-A3B, 122B-A10B, 397B-A17B) need an expert layer, which
  the engine does not have.
- A Q8_0 backend builds, but no Q8_0 weights or oracle exist for this model.

## Granite 4.0 H Small (Mamba2 hybrid; FP16, Q8_0, Q4_K_M; 131K)

`engines/granite-4.0-h-small` is a dedicated engine for
`ibm-granite/granite-4.0-h-small` (Apache 2.0, about 32B parameters). Of its 40
layers, 36 are Mamba2 state-space layers and 4 (layers 5, 15, 25 and 35) are
grouped-query attention without positional encoding. Every layer is followed by
a mixture of 72 experts (10 active, weighted by a softmax over the chosen
router logits) plus a shared MLP. The embedding is scaled by 12, both residual
branches by 0.22, and the logits are divided by 16; the output projection is
the embedding matrix.

A Mamba2 layer keeps a fixed-size state instead of a per-token cache: 8192
channels of 128 FP32 values plus the last three convolution inputs. For all 36
layers that is 151 MB per session however long the context is. Only the four
attention layers keep keys and values, 16 KB per token.

```bash
python3 ../ananke/tools/granite_h_export/convert_safetensors_aot.py \
  --input-dir ~/.moirae/models/granite-4.0-h-small \
  --output ~/.moirae/bin/granite-4.0-h-small/fp16/granite_h_weights_aot.bin
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/granite-4.0-h-small/tokenizer.json \
  --output ~/.moirae/bin/granite-4.0-h-small/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.0-h-small/frontend/granite_h_tokens.c
make granite_h_all

SESSION_ID=$(./build/granite-4.0-h-small/granite_h_session_create)
./build/granite-4.0-h-small/granite_h_output_frontend --session-id "$SESSION_ID" &
./build/granite-4.0-h-small/fp16/granite_h_backend --session-id "$SESSION_ID" &
./build/granite-4.0-h-small/granite_h_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

The converter checks the configuration and all 586 tensors before writing the
64.4 GB AOT file. Matrices and norm gains are FP16; the Mamba convolution and
per-head vectors are FP32. The prompt uses the model's role markers and the
default system message from its chat template; tools and documents are not
implemented.

Prompts are prefilled in chunks of up to 512 tokens. Matrix products run over
the whole chunk with the Metal 4 tensor API, and the state-space recurrence
runs in token order inside one kernel. Without Metal 4, or with
`MOIRAE_GRANITE_H_DISABLE_BATCHED_PREFILL=1`, prompts are processed one token
at a time. `MOIRAE_GRANITE_H_PREFILL_CHUNK` (2-512) shrinks the chunks,
`MOIRAE_GRANITE_H_WEIGHTS` selects another weight file, and
`MOIRAE_GRANITE_H_DUMP` writes the hidden state after every mixer and layer
for comparison with a reference.

Correctness is checked against Hugging Face greedy decoding:

```bash
python3 ../ananke/tools/qwen_export/capture_hf_oracle.py --engine granite-h \
  --model-dir ~/.moirae/models/granite-4.0-h-small \
  --output ~/.moirae/bin/granite-4.0-h-small/oracles/hello.npz \
  --prompt 'Hello' --max-new-tokens 24
make test_granite_h_oracle
```

The capture uses the reference's plain ("eager") attention. With Transformers
4.57.6 on MPS its default attention path is wrong for this model: the first
token, which can only attend to itself, comes out 66% away from its own value
projection, against 0.03% for the eager path. The reference recomputes the
whole prefix with a memory-heavy Mamba formulation, so captures are slow and
no oracle was captured for the 1.4K-token benchmark prompt.

## Mamba-Codestral-7B (pure Mamba2; FP16, Q8_0, Q4_K_M)

`mistralai/Mamba-Codestral-7B-v0.1` (Apache 2.0) has no attention at all: 64
Mamba2 layers and nothing else, so its per-session state is a fixed 268 MB
whatever the length of the conversation. It runs on the Granite 4.0 H engine
built with `-DGH_MODEL_CODESTRAL_MAMBA` (`include/granite_h_config.h`), which
drops the attention and feed-forward blocks and uses a separate output
projection. Its Mamba2 layers have Granite's shape except that the B and C
projections, and the gated norm, are split into 8 groups.

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/mamba-codestral-7b/tokenizer.json \
  --output ~/.moirae/bin/mamba-codestral-7b/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.0-h-small/frontend/codestral_tokens.c
python3 ../ananke/tools/granite_h_export/convert_safetensors_aot.py --model codestral-mamba \
  --input-dir ~/.moirae/models/mamba-codestral-7b \
  --output ~/.moirae/bin/mamba-codestral-7b/fp16/granite_h_weights_aot.bin
make codestral_all

B=build/mamba-codestral-7b
SESSION_ID=$($B/codestral_session_create)
$B/codestral_output_frontend --session-id "$SESSION_ID" &
$B/fp16/codestral_backend --session-id "$SESSION_ID" &
$B/codestral_input_frontend --session-id "$SESSION_ID" --prompt "Write a function that reverses a string."
```

Add `--precision q8_0` to the converter for Q8_0, or run `moirae_quantize` on
the FP16 file for Q4_K_M; the weight file keeps its name in the `q8_0` and
`q4_k_m` directories, each with its own backend. The prompt is Mistral's
instruct layout, `<s>[INST] text[/INST]`, generation stops at `</s>`, and
decoding is greedy unless built otherwise (the model publishes no sampling
settings). The `MOIRAE_GRANITE_H_*` environment variables apply.

**The gated norm.** Transformers 4.57.6 normalizes each Mamba2 layer's gated
output across the whole inner width. The `mamba_ssm` code this model was
trained with normalizes within each of its 8 groups. On a 549-token code
sample the model's loss is 0.97 with the grouped norm and 1.83 with
Transformers' (2.74 against 2.88 on prose), so the engine uses the grouped
norm and `capture_hf_oracle.py --engine codestral` patches the reference to
do the same. The reference is therefore Transformers with that one change,
not Transformers as shipped, and it has not been compared with `mamba_ssm`
itself.

**The tokenizer** is SentencePiece-style rather than byte-level: spaces become
`▁`, the whole text is merged as one piece, and a character without a token
becomes the byte tokens of its UTF-8 encoding. `../ananke/src/ananke_bpe.c` supports
this, including the variants that never or always prepend `▁` (Jamba, Zamba2).

Against that reference (`make test_codestral_oracle`), FP16 and Q8_0 match all
five prompts, including a 2,344-token one, with both prefill paths and with
7-token chunks. Q4_K_M matches two and leaves the reference on the other
three after 10 to 12 tokens, at margins of 0.07, 0.13 and 0.51.

## Zamba2-7B-Instruct (Mamba2 with shared attention blocks; FP16, Q8_0, Q4_K_M; 4K context)

`Zyphra/Zamba2-7B-Instruct` (Apache 2.0) is 81 Mamba2 layers. Before 13 of
them a transformer block computes a correction that is added to that layer's
input: attention over the hidden state joined with the token's own embedding
(so 7,168 wide, 32 heads of 224, rotary positions), then a GELU MLP. The 13
uses share just two sets of block weights, alternately; each use has its own
low-rank adapter on the MLP and its own final linear map. The block has no
residual connections of its own, and the residual stream only ever receives
the Mamba layers' outputs.

It is the third model on the Granite 4.0 H engine (`-DGH_MODEL_ZAMBA2`). Its
Mamba2 layers differ from the others only in size (hidden 3584, 112 heads,
state 64, 2 groups) and in clamping the step size from below.

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/zamba2-7b-instruct/tokenizer.json \
  --output ~/.moirae/bin/zamba2-7b-instruct/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.0-h-small/frontend/zamba2_tokens.c
python3 ../ananke/tools/granite_h_export/convert_safetensors_aot.py --model zamba2-7b \
  --input-dir ~/.moirae/models/zamba2-7b-instruct \
  --output ~/.moirae/bin/zamba2-7b-instruct/fp16/granite_h_weights_aot.bin
make zamba2_all

B=build/zamba2-7b-instruct
SESSION_ID=$($B/zamba2_session_create)
$B/zamba2_output_frontend --session-id "$SESSION_ID" &
$B/fp16/zamba2_backend --session-id "$SESSION_ID" &
$B/zamba2_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

Q8_0 and Q4_K_M are made as for Codestral. The prompt is the model's ChatML
template without a system turn; generation stops at `<|im_end|>`; decoding is
greedy unless built otherwise, as the model publishes no sampling settings.
The context is 4,096 tokens (the checkpoint's `use_long_context` variant is
not implemented), and the 13 key/value caches take 1.5 GB of it.

**The reference.** Given a whole sequence, Transformers 4.57.6 evaluates
Zamba2's Mamba layers in chunks of 256 tokens, and from the second chunk on
its results differ from the recurrence: on a 315-token prompt the hidden
state five layers in is 13% off from token 256 onwards, and the first
generated token changes. Run with one chunk spanning the prompt, or one token
at a time through its cache, Transformers agrees with itself and with this
engine to about 0.1%. `capture_hf_oracle.py --engine zamba2` therefore feeds
the reference one token at a time. Prompts under 256 tokens are unaffected.

Against that reference (`make test_zamba2_oracle`), FP16 matches all five
prompts, including a 2,351-token one, with both prefill paths and with
7-token chunks. Q8_0 matches four and leaves the fifth at a 0.03 near-tie
after 43 tokens. Q4_K_M matches two, leaves two at near-ties after 18 and 19
tokens, and on the fifth ends its reply after 9 of the reference's 23 tokens.

## Jamba v0.1 (Mamba + attention with MoE; Q8_0, Q4_K_M; 256K context)

`ai21labs/Jamba-v0.1` (Apache 2.0, 51.6B parameters) is a base model: it
continues text and has no chat template. Its 32 layers are 28 Mamba layers
and 4 attention layers (grouped-query, no positional encoding), each followed
by a feed-forward block: sixteen experts with two chosen per token in odd
layers, and a single MLP in even layers. It is the fourth model on the
Granite 4.0 H engine (`-DGH_MODEL_JAMBA`), and the first with **Mamba 1**:
every channel has 16 states with their own decay, and the step size, B and C
come from a second projection of the convolution's output, each through an
RMSNorm that Jamba adds. There are no heads and no gated norm.

Two details differ from Granite's mixture of experts: a layer has experts or
an MLP, not both, and the two chosen experts are weighted by their share of a
softmax over all sixteen, so the weights sum to less than one. The converter
stacks each layer's 48 expert matrices into the two tensors the kernels use.

Its FP16 weights are 103 GB, which this machine cannot run, so FP16 is an
intermediate for the quantized files:

```bash
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/jamba-v0.1/tokenizer.json \
  --output ~/.moirae/bin/jamba-v0.1/qwen_vocab_aot.bin \
  --control-tokens-output engines/granite-4.0-h-small/frontend/jamba_tokens.c
python3 ../ananke/tools/granite_h_export/convert_safetensors_aot.py --model jamba-v0.1 \
  --input-dir ~/.moirae/models/jamba-v0.1 \
  --output ~/.moirae/bin/jamba-v0.1/fp16/granite_h_weights_aot.bin
make moirae_quantize jamba_all
./build/moirae_quantize \
  --input ~/.moirae/bin/jamba-v0.1/fp16/granite_h_weights_aot.bin \
  --output ~/.moirae/bin/jamba-v0.1/q4_k_m/granite_h_weights_aot.bin

B=build/jamba-v0.1
SESSION_ID=$($B/jamba_session_create)
$B/jamba_output_frontend --session-id "$SESSION_ID" &
$B/q4_k_m/jamba_backend --session-id "$SESSION_ID" &
$B/jamba_input_frontend --session-id "$SESSION_ID" --prompt "The capital of France is"
```

The Q4_K_M file is 31.3 GB and the Q8_0 file (`--precision q8_0` in the
converter) 54.8 GB. The prompt is the text after `<|startoftext|>`,
generation stops at `<|endoftext|>`, and decoding is greedy unless built
otherwise. The FP16 backend exits at start: the GPU will not bind a 103 GB
weight buffer on a 128 GB machine.

The reference is Transformers in FP16 with ten of the 32 layers read from
disk on every pass (`capture_hf_oracle.py --engine jamba --resident-layers
22`, about ten seconds per token), so the oracles are short: five prompts of
2 to 279 tokens with 8 to 24 new tokens each. Against them
(`python3 tests/test_greedy_oracle.py --engine jamba --precision q8_0`),
Q8_0 matches all five, with both prefill paths and with 7-token chunks.
Q4_K_M matches two, leaves two at near-ties after 2 and 12 tokens, and
leaves the fifth after 12 tokens where the reference's margin is 0.58.
There is no FP16 run of the engine and no long-prompt reference.


`engines/bitnet` is a dedicated engine for models whose linear layers have
weights of -1, 0 or +1 times one scale per matrix, and whose linear-layer
inputs are quantized to 8 bits, scaled by that token's largest magnitude. One
binary is built per model from `include/bitnet_config.h`:

| | BitNet b1.58 2B | Falcon3 10B 1.58bit |
| --- | --- | --- |
| Checkpoint | `microsoft/bitnet-b1.58-2B-4T` | `tiiuae/Falcon3-10B-Instruct-1.58bit` |
| Licence | MIT | TII Falcon License 2.0 (not open source) |
| Origin | trained as ternary from scratch | Falcon3 10B fine-tuned to ternary weights |
| Layers, hidden size | 30, 2560 | 40, 3072 |
| Query / key-value heads, head width | 20 / 5, 128 | 12 / 4, 256 |
| MLP | width 6912, `relu(gate)^2 * up` | width 23040, `silu(gate) * up` |
| Extra RMSNorm before the attention output and MLP down projections | yes | no |
| Output projection | the FP16 embedding | separate FP16 matrix |
| Context | 4,096 | 32,768 |
| AOT file | 1.18 GB | 3.99 GB |
| Make targets | `bitnet_all`, `test_bitnet_oracle` | `falcon3_all`, `test_falcon3_oracle` |

The engine keeps activations in FP32 and computes the ternary products in
exact integer arithmetic. A matrix is stored as two bit masks per 32 columns
(the +1 and the -1 weights), the quantized input as eight bit planes, and each
product is a sum of popcounts.

```bash
python3 ../ananke/tools/bitnet_export/convert_safetensors_aot.py --model bitnet-2b \
  --input-dir ~/.moirae/models/bitnet-b1.58-2b-4t \
  --output ~/.moirae/bin/bitnet-b1.58-2b-4t/fp16/bitnet_weights_aot.bin
python3 ../ananke/tools/qwen_export/convert_vocab_aot.py \
  --input ~/.moirae/models/bitnet-b1.58-2b-4t/tokenizer.json \
  --output ~/.moirae/bin/bitnet-b1.58-2b-4t/qwen_vocab_aot.bin \
  --control-tokens-output engines/bitnet/frontend/bitnet_tokens.c
make bitnet_all

SESSION_ID=$(./build/bitnet-b1.58-2b-4t/bitnet_session_create)
./build/bitnet-b1.58-2b-4t/bitnet_output_frontend --session-id "$SESSION_ID" &
./build/bitnet-b1.58-2b-4t/fp16/bitnet_backend --session-id "$SESSION_ID" &
./build/bitnet-b1.58-2b-4t/bitnet_input_frontend --session-id "$SESSION_ID" --prompt "Hello"
```

For Falcon3 use `--model falcon3-10b`, the directory
`falcon3-10b-instruct-1.58bit`, the binary prefix `falcon3_` and
`engines/bitnet/frontend/falcon3_tokens.c`; the weight file is still named
`bitnet_weights_aot.bin`. The converter reads the packed checkpoint (for
BitNet, not the `-bf16` master weights), checks the configuration and every
tensor, and repacks the ternary matrices. The two references apply the stored
scale differently (BitNet multiplies by it, Falcon3 divides); the AOT file
always stores the multiplier. Set `MOIRAE_BITNET_WEIGHTS` to use a weight file
elsewhere.

Prompts follow each model's chat template without a system message:

- BitNet: `<BOS>User: …<|eot_id|>Assistant: `. Its template trims whitespace
  around the message and the frontend does not, so a prompt with leading or
  trailing whitespace is tokenized differently from the reference.
- Falcon3: `<|user|>\n…\n<|assistant|>\n`, without BOS. The role markers are
  ordinary text in this tokenizer, not control tokens.

Falcon3's tokenizer splits punctuation runs and then isolates digits *after*
the byte-level step, so a digit-like byte is split off even inside a
multi-byte character; `../ananke/src/ananke_bpe.c` reproduces this.

Prompts are processed in chunks of up to 128 tokens
(`MOIRAE_BITNET_PREFILL_CHUNK` lowers it; 1 is token by token) by the same
kernels that decode, with results that do not depend on the chunk size. The
kernels are built with `-fno-fast-math` so that they do not depend on how the
compiler orders floating-point sums either.

Correctness is checked against Hugging Face greedy decoding. The reference
needs `accelerate`, and the capture runs it in FP32 with `torch.compile`
disabled:

```bash
python3 -m pip install accelerate
python3 ../ananke/tools/qwen_export/capture_hf_oracle.py --engine bitnet --device cpu \
  --model-dir ~/.moirae/models/bitnet-b1.58-2b-4t \
  --output ~/.moirae/bin/bitnet-b1.58-2b-4t/oracles/hello.npz \
  --prompt 'Hello' --max-new-tokens 24
make test_bitnet_oracle    # or --engine falcon3 and test_falcon3_oracle
```

## Q8_0 weights

Besides the Qwen 2.5 and DeepSeek-R1 Q8_0 builds made from GGUF files, these
engines can run GGML Q8_0 weights quantized directly from the original
checkpoint (blocks of 32 values: an FP16 scale and 32 signed bytes):

| Engine | Convert with | Backend | Kept in FP16 |
| --- | --- | --- | --- |
| Granite 4.2 8B, 30B | `../ananke/tools/granite_export/convert_safetensors_aot.py --precision q8_0` | `build/granite-4.2/<size>/q8_0/granite_backend` | nothing (norm gains are FP32) |
| Granite 4.0 H Small | `../ananke/tools/granite_h_export/convert_safetensors_aot.py --precision q8_0` | `build/granite-4.0-h-small/q8_0/granite_h_backend` | norm gains, expert router (Mamba vectors stay FP32) |
| Kanana-2 30B | `../ananke/tools/kanana_export/convert_safetensors_aot.py --precision q8_0` | `build/kanana-2-30b-a3b/q8_0/kanana_backend` | norm gains, KV-B, expert router |
| DeepSeek-V2-Lite | `../ananke/tools/deepseek_v2_export/convert_safetensors_aot.py --precision q8_0` | `build/deepseek-v2-lite-chat/q8_0/deepseek_v2_backend` | norm gains, KV-B, expert router |

Write the output to the model's `q8_0` directory, next to `fp16`, with the same
file name, for example:

```bash
python3 ../ananke/tools/kanana_export/convert_safetensors_aot.py --precision q8_0 \
  --input-dir ~/.moirae/models/kanana-2-30b-a3b-instruct \
  --output ~/.moirae/bin/kanana-2-30b-a3b/q8_0/kanana_weights_aot.bin
make kanana_all
./build/kanana-2-30b-a3b/q8_0/kanana_backend --session-id "$SESSION_ID" &
```

The frontends, session tools and vocabulary are shared with the FP16 build.
For Granite 4.2 the Q8_0 backend has its own kernels (copied from
DeepSeek-R1). For the other three it is the same program as the FP16 backend
with a different default weight directory: every tensor records how it is
stored, decoding uses Q8_0 kernels that multiply scale and bytes directly, and
batched prefill first writes each Q8_0 matrix out as FP16 for the Metal 4
matrix product. Q8_0 does not apply to the ternary engines.

`tests/test_greedy_oracle.py --engine <name> --precision q8_0`
compares a Q8_0 backend with the FP16 oracles; quantized output may diverge
from them. `--precision q8_0-as-fp16` in the same converters writes the
quantized values back as FP16, so the FP16 backend can serve as a reference
for the Q8_0 kernels.

## Q4_K_M weights

The same five engines also run a Q4_K_M-style mix of GGML Q4_K and Q6_K
blocks. `tools/moirae_quantize.c` makes it from a model's FP16 AOT file, so it
needs neither llama.cpp nor a GGUF file:

```bash
make moirae_quantize kanana_all
./build/moirae_quantize \
  --input ~/.moirae/bin/kanana-2-30b-a3b/fp16/kanana_weights_aot.bin \
  --output ~/.moirae/bin/kanana-2-30b-a3b/q4_k_m/kanana_weights_aot.bin
./build/kanana-2-30b-a3b/q4_k_m/kanana_backend --session-id "$SESSION_ID" &
```

Streaming converters can send one or more complete 256-value FP16 blocks on
standard input and write the corresponding packed blocks without an
intermediate tensor:

```bash
./build/moirae_quantize --stream q4_k --values 65536 \
  < matrix.fp16 > matrix.q4_k
```

Ananke uses the same shared encoder directly in its native Qwen and Granite
installers, while its Python converters use this stream mode as a worker.

The output goes in the model's `q4_k_m` directory with the same file name as
the FP16 file, and each engine has a `q4_k_m` backend next to `fp16` and
`q8_0` (for Granite 4.2, `build/granite-4.2/<size>/q4_k_m/granite_backend`).
DeepSeek-R1-Distill-Llama-70B is quantized the same way.

The quantizer follows llama.cpp's reference block formats and scale searches,
and its choice of which tensors get more bits:

- Q6_K for the output projection (the embedding where the two are tied) and,
  in the layers llama.cpp's `use_more_bits` rule selects, for attention value
  projections and the MLP, expert and Mamba output projections;
- FP16 for norm gains, expert routers, the MLA KV-B matrix and any tensor
  whose size is not a multiple of 256 values;
- Q4_K for everything else.

It is a separate implementation, so its files are not bit-identical to
llama.cpp's and its output quality has not been compared with them. The Qwen
2.5 and DeepSeek-R1 Q4_K_M builds still come from GGUF files.

Granite 4.2 uses the DeepSeek-R1 Q4_K_M kernels. The other three decode with
`shared/kernels/moirae_kquant.metal`, 32 weights at a time, and batched
prefill writes each quantized matrix out as FP16 first, as for Q8_0.
`--as-fp16` makes the quantizer write the quantized values back as FP16, so
the FP16 backend can serve as a reference for the K-quant kernels.

## Selected historical measurements

On an M5 Max, a 418-token FP16 prefill measured a median of **306.36 tok/s**
with direct MPP weight reads versus **205.88 tok/s** with staged weights
(1.49×). A separate 269-token comparison found approximate MPP-versus-legacy
prefill gains of 24% for FP16 and 134% for Q8_0. Recent FP16 decode runs were
about 7.1–7.3 tok/s; direct MPP reads improve prefill, not decode.

These are exploratory measurements from the runs described here, not current
hardware-independent guarantees or a promise that later code has the same
figures. See
[PERFORMANCE.md](PERFORMANCE.md) for run details, caveats, and optimization
priorities.

## Documentation

* [ARCHITECTURE.md](ARCHITECTURE.md) — System design, precision variants, and Metal execution paths.
* [PHASE.md](PHASE.md) — Development roadmap and current performance follow-up.
* [PERFORMANCE.md](PERFORMANCE.md) — Benchmark results, lessons, and optimization priorities.
* [PROTOCOL.md](../ananke/docs/PROTOCOL.md) — Prompt and reply framing, ACK/NAK/CAN, and the frames between the processes.



## License

Apache License Version 2.0. See [LICENSE](http://www.apache.org/licenses/) for details.
